// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bitset>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include "common/table_flush.h"
#include "common/cityhash.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/profile_dir.h"
#include "common/table_fsync.h"
#include "common/thread.h"
#include "common/zstd_compression.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/renderer_vulkan/pipeline_build.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/vk_file_stages.h"
#include "video_core/renderer_vulkan/vk_pipeline_library.h"
#include "video_core/shader_warm/shader_warm_builder.h"
#include "video_core/vulkan_common/vulkan_device.h"

#include <dlfcn.h>
#include <sys/resource.h>

namespace Vulkan {
namespace {

std::mutex fmz_mutex;
std::unordered_set<u64> fmz_programs;
u64 fmz_multiplies{};

constexpr u32 StageFileMagic = 0x31534745;  // "EGS1"
constexpr u32 StageFileVersion = 2;
constexpr u32 BuiltFileMagic = 0x31424745;  // "EGB1"
constexpr u32 UsedFileMagic = 0x31554745;   // "EGU1"
constexpr u32 UsedFileVersion = 1;
constexpr u32 BuiltFileVersion = 5;
// Before the game starts no draw names the bank; T-129's draws read their textures from bank 2,
// NVN's texture-handle buffer.
constexpr u32 BeforeStartTextureBank = 2;
constexpr size_t MaxDrawFields = size_t{1} << 16;
constexpr u64 ObservedBeforeBuilding = 24;
constexpr auto LearnTimeout = std::chrono::seconds{120};
constexpr auto DemandQuiet = std::chrono::milliseconds{300};
constexpr u64 MinAvailableMiB = 1200;
constexpr auto ReportInterval = std::chrono::seconds{10};
constexpr auto SaveInterval = std::chrono::seconds{60};
constexpr u32 MaxDiffersLogged = 32;
constexpr u32 MaxDiffersExplained = 256;
constexpr size_t MaxDrawInfos = 1024;
constexpr u32 MaxSkipsLogged = 8;

void Mix(u64& hash, u64 value) {
    hash = (hash ^ value) * 0x100000001b3ULL;
}

template <size_t N>
void MixBits(u64& hash, const std::bitset<N>& bits) {
    for (size_t index = 0; index < N; index += 64) {
        u64 word{};
        for (size_t bit = 0; bit < 64 && index + bit < N; ++bit) {
            word |= bits[index + bit] ? u64{1} << bit : 0;
        }
        Mix(hash, word);
    }
}

const char* TextureTypeName(u32 type) {
    static constexpr std::array names{"1D",   "1DArray",   "2D",     "2DArray", "3D",
                                      "Cube", "CubeArray", "Buffer", "2DRect"};
    return type < names.size() ? names[type] : "unknown";
}

std::string TextureKind(u16 kind) {
    return fmt::format("{}{}{}{}", TextureTypeName(kind & 0xFF), kind & 0x100 ? " depth" : "",
                       kind & 0x200 ? " multisample" : "", kind & 0x400 ? " integer" : "");
}

template <typename T>
void Write(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

template <typename T>
bool Read(std::ifstream& in, T& value) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&value), sizeof(value)));
}

s64 NowTicks() {
    return std::chrono::steady_clock::now().time_since_epoch().count();
}

double Milliseconds(u64 ns) {
    return static_cast<double>(ns) / 1e6;
}

/// Sleeps up to `duration`, false if `stop` came first.
bool SleepFor(std::stop_token stop, const std::atomic<bool>& stopping,
              std::chrono::milliseconds duration) {
    const auto end = std::chrono::steady_clock::now() + duration;
    while (std::chrono::steady_clock::now() < end) {
        if (stop.stop_requested() || stopping.load(std::memory_order_relaxed)) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{50});
    }
    return !stop.stop_requested() && !stopping.load(std::memory_order_relaxed);
}

/// AThermal status (0 none ... 6 shutdown), read at most once a second; 0 without the API.
int ThermalStatus() {
    using Acquire = void* (*)();
    using GetStatus = int (*)(void*);
    struct Api {
        void* manager{};
        GetStatus get{};
    };
    static const Api api = [] {
        Api result;
        if (void* const library = dlopen("libandroid.so", RTLD_NOW)) {
            const auto acquire =
                reinterpret_cast<Acquire>(dlsym(library, "AThermal_acquireManager"));
            result.get =
                reinterpret_cast<GetStatus>(dlsym(library, "AThermal_getCurrentThermalStatus"));
            if (acquire != nullptr && result.get != nullptr) {
                result.manager = acquire();
            }
        }
        return result;
    }();
    if (api.manager == nullptr) {
        return 0;
    }
    static std::atomic<s64> last_read{};
    static std::atomic<int> last_status{};
    const s64 now = NowTicks();
    const s64 second = std::chrono::steady_clock::duration{std::chrono::seconds{1}}.count();
    if (now - last_read.load(std::memory_order_relaxed) >= second) {
        last_read.store(now, std::memory_order_relaxed);
        last_status.store(api.get(api.manager), std::memory_order_relaxed);
    }
    return last_status.load(std::memory_order_relaxed);
}

// DUFOLIUM_TEST_PRECACHE_HOLD=1 (a test): the workers pace as if the thermal status were 5, to
// reproduce a pre-cache that makes no progress.
bool TestHold() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PRECACHE_HOLD");
        const bool on = value != nullptr && std::strcmp(value, "1") == 0;
        LOG_INFO(Render_Vulkan,
                 "Graphics stages from the files: workers held as at thermal status 5: {} "
                 "(DUFOLIUM_TEST_PRECACHE_HOLD)",
                 on ? "on (a test)" : "off (default)");
        return on;
    }();
    return enabled;
}

// The start waits for the workers only while they make progress: held by the thermal status or
// by free memory with no program built for this long, the wait ends, the game starts and the
// workers go on behind play. DUFOLIUM_PRECACHE_STALL_S=N sets the seconds, 0 waits without limit.
u32 StallSeconds() {
    static const u32 seconds = [] {
        u32 value = 30;
        if (const char* const text = std::getenv("DUFOLIUM_PRECACHE_STALL_S");
            text != nullptr && *text != '\0') {
            value = static_cast<u32>(std::strtoul(text, nullptr, 10));
        }
        LOG_INFO(Render_Vulkan,
                 "Graphics stages from the files: the start stops waiting for held workers "
                 "after {} s without progress ({}; DUFOLIUM_PRECACHE_STALL_S, 0 = never)",
                 value, value == 30 ? "default" : "from the environment");
        return value;
    }();
    return seconds;
}

std::array<u8, 16> Signature(const StageFields& fields) {
    std::array<u8, 16> signature{};
    u32 reference{};
    std::memcpy(&reference, &fields.alpha_reference, sizeof(reference));
    signature[0] = static_cast<u8>(fields.alpha_test);
    std::memcpy(&signature[1], &reference, sizeof(reference));
    signature[5] = static_cast<u8>(fields.input_topology);
    signature[6] = static_cast<u8>((fields.convert_depth_mode ? 1 : 0) | (fields.y_negate ? 2 : 0) |
                                   (fields.point_size ? 4 : 0) | (fields.xfb ? 8 : 0) |
                                   (fields.dual_source_blend ? 16 : 0) |
                                   (fields.force_early_z ? 32 : 0));
    return signature;
}

const char* SetName(size_t set) {
    return set == 0 ? "vertex" : "fragment";
}

} // Anonymous namespace

GraphicsPrecacheMode GetGraphicsPrecacheMode() {
    static const GraphicsPrecacheMode mode = [] {
        // Default (unset or empty): answers. DUFOLIUM_GRAPHICS_PRECACHE=0 turns it off.
        const char* const value = std::getenv("DUFOLIUM_GRAPHICS_PRECACHE");
        if (value == nullptr || value[0] == '\0') {
            return GraphicsPrecacheMode::Answers;
        }
        if (std::strcmp(value, "0") == 0) {
            return GraphicsPrecacheMode::Off;
        }
        if (std::strcmp(value, "all") == 0) {
            return GraphicsPrecacheMode::All;
        }
        if (std::strcmp(value, "answers") == 0) {
            return GraphicsPrecacheMode::Answers;
        }
        return GraphicsPrecacheMode::On;
    }();
    return mode;
}

namespace {
int GuessAuditLevel() {
    static const int level = [] {
        const char* const value = std::getenv("DUFOLIUM_GUESS_AUDIT");
        if (value == nullptr) {
            return 0;
        }
        return std::strcmp(value, "1") == 0 ? 1 : std::strcmp(value, "2") == 0 ? 2 : 0;
    }();
    return level;
}
} // Anonymous namespace

// DUFOLIUM_GRAPHICS_USED_FIRST (default on; =0 turns it off): programs a draw used
// (graphics-used.bin in the answers folder, hashes only) build before the game starts with the
// answered ones, even without answers.
bool UsedFirst() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_GRAPHICS_USED_FIRST");
        const bool on = value == nullptr || std::strcmp(value, "0") != 0;
        LOG_INFO(Render_Vulkan, "Used programs build first: {} (DUFOLIUM_GRAPHICS_USED_FIRST)",
                 !on ? "off (=0)" : value == nullptr ? "on (default)" : "on");
        return on;
    }();
    return enabled;
}

// DUFOLIUM_GRAPHICS_REST_BEFORE_START=1: the programs without answers build on the loading screen
// too, on every thread, so a first run starts with all of them built.
bool RestBeforeStart() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_GRAPHICS_REST_BEFORE_START");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// DUFOLIUM_GRAPHICS_RECORDS_OVERLAP=1 (with REST_BEFORE_START): Start returns once the answered
// programs are built, so the recorded pipelines link while the rest still builds, and
// FinishBeforeStart waits for the rest before the game starts.
bool RecordsOverlap() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_GRAPHICS_RECORDS_OVERLAP");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled && RestBeforeStart();
}

bool GuessAuditEnabled() {
    return GuessAuditLevel() != 0;
}

bool GuessAuditReads() {
    return GuessAuditLevel() == 2;
}

namespace SplitStages {

const char* Misfit(const Shader::Info& info, Shader::Stage stage) {
    // Each stage's textures and images get their own run of rescaling bits.
    if (info.texture_descriptors.size() > FRAGMENT_TEXTURE_SCALING_INDEX) {
        return "too many texture descriptors";
    }
    if (info.image_descriptors.size() > FRAGMENT_IMAGE_SCALING_INDEX) {
        return "too many image descriptors";
    }
    if (info.is_mesh || info.is_task) {
        return "mesh or task stage";
    }
    if (stage == Shader::Stage::VertexB) {
        return info.requires_layer_emulation ? "layer emulation" : nullptr;
    }
    if (stage != Shader::Stage::Fragment) {
        return "not a vertex or fragment stage";
    }
    if (info.loads.Legacy()) {
        return "legacy varyings";
    }
    // Screen-linear inputs keep the scaled interpolation (RuntimeInfo::noperspective_outputs),
    // which takes the vertex stage's outputs.
    for (size_t index = 0; index < info.interpolation.size(); ++index) {
        if (info.loads.Generic(index) &&
            info.interpolation[index] == Shader::Interpolation::NoPerspective) {
            return "screen-linear input";
        }
    }
    return nullptr;
}

bool StageFits(const Shader::Info& info, Shader::Stage stage) {
    return Misfit(info, stage) == nullptr;
}

Shader::Backend::Bindings StageBindings(Shader::Stage stage) {
    Shader::Backend::Bindings bindings{};
    if (stage == Shader::Stage::Fragment) {
        bindings.descriptor_set = 1;
        bindings.texture_scaling_index = FRAGMENT_TEXTURE_SCALING_INDEX;
        bindings.image_scaling_index = FRAGMENT_IMAGE_SCALING_INDEX;
    }
    return bindings;
}

void Normalize(Shader::RuntimeInfo& info, Shader::Stage stage) {
    // A split vertex stage has no previous stage, so the emitter must see every generic stored;
    // RuntimeInfo's default (none stored) drops its attribute inputs.
    info.previous_stage_stores.mask.set();
    info.previous_stage_legacy_stores_mapping.clear();
    if (stage == Shader::Stage::Fragment) {
        info.scaled_noperspective_inputs = false;
    } else {
        info.noperspective_outputs.reset();
        info.input_topology = {};
    }
}

VkShaderStageFlagBits StageFlag(size_t set) {
    return set == 0 ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_FRAGMENT_BIT;
}

u64 SetLayoutHash(const DescriptorLayoutBuilder& builder, size_t set) {
    return builder.LayoutHash(false, false, true) ^ (set == 0 ? 0x5650'4C49'4230ULL
                                                              : 0x4650'4C49'4231ULL);
}

u64 StandaloneHash(std::span<const u32> spirv, u64 set_layout_hash, size_t set) {
    return Common::CityHash64WithSeed(reinterpret_cast<const char*>(spirv.data()),
                                      spirv.size_bytes(),
                                      set_layout_hash ^ ((set + 1) * 0x9E3779B97F4A7C15ULL));
}

VkPipelineLayout LibraryLayout(PipelineLibraries& libraries, const Device& device,
                               const Shader::Info& info, size_t set, u64 set_layout_hash) {
    return libraries.Layout(set_layout_hash ^ 0x5350'4C49'5453ULL, [&] {
        DescriptorLayoutBuilder builder{device};
        builder.Add(info, StageFlag(set));
        vk::DescriptorSetLayout set_layout = builder.CreateDescriptorSetLayout(false);
        std::array<VkDescriptorSetLayout, 2> handles{};
        handles[set] = *set_layout;
        vk::PipelineLayout layout = builder.CreateSplitPipelineLayout(handles);
        return std::make_pair(std::move(set_layout), std::move(layout));
    });
}

} // namespace SplitStages

StageFields StageFields::From(const Shader::RuntimeInfo& info, size_t set,
                              const Shader::VaryingState& loads) {
    StageFields fields{};
    if (set == 0) {
        for (size_t index = 0; index < fields.attribute_types.size(); ++index) {
            fields.attribute_types[index] =
                loads.Generic(index) ? info.generic_input_types[index] : Shader::AttributeType::Float;
        }
        fields.convert_depth_mode = info.convert_depth_mode;
        fields.point_size = info.fixed_state_point_size.has_value();
        fields.xfb = info.xfb_count != 0;
    } else {
        fields.alpha_test = info.alpha_test_func.value_or(Shader::CompareFunction::Always);
        if (fields.alpha_test != Shader::CompareFunction::Always &&
            fields.alpha_test != Shader::CompareFunction::Never) {
            fields.alpha_reference = info.alpha_test_reference;
        }
        fields.dual_source_blend = info.dual_source_blend;
        fields.force_early_z = info.force_early_z;
    }
    fields.y_negate = info.y_negate;
    return fields;
}

const char* StageFields::DiffersAt(const StageFields& other) const {
    if (attribute_types != other.attribute_types) {
        return "attribute types";
    }
    if (convert_depth_mode != other.convert_depth_mode) {
        return "depth mode";
    }
    if (y_negate != other.y_negate) {
        return "y direction";
    }
    if (point_size != other.point_size) {
        return "point size";
    }
    if (xfb != other.xfb) {
        return "transform feedback";
    }
    if (alpha_test != other.alpha_test || alpha_reference != other.alpha_reference) {
        return "alpha test";
    }
    if (dual_source_blend != other.dual_source_blend) {
        return "dual source blend";
    }
    if (force_early_z != other.force_early_z) {
        return "early depth";
    }
    return "program";
}

StageDigest StageDigest::From(const Shader::Info& info, const Shader::RuntimeInfo& runtime_info,
                              u32 texture_bound) {
    constexpr u64 Basis = 0xcbf29ce484222325ULL;
    StageDigest digest{};
    digest.texture_bound = texture_bound;
    digest.texture_count = static_cast<u32>(info.texture_descriptors.size());
    u64 hash = Basis;
    for (size_t index = 0; index < info.texture_descriptors.size(); ++index) {
        const auto& texture = info.texture_descriptors[index];
        const u16 kind = static_cast<u16>(static_cast<u32>(texture.type) |
                                          (texture.is_depth ? 0x100 : 0) |
                                          (texture.is_multisample ? 0x200 : 0) |
                                          (texture.is_integer ? 0x400 : 0));
        if (index < digest.texture_kinds.size()) {
            digest.texture_kinds[index] = kind;
        }
        for (const u64 value :
             {u64{kind}, u64{texture.has_secondary}, u64{texture.cbuf_index},
              u64{texture.cbuf_offset}, u64{texture.shift_left}, u64{texture.secondary_cbuf_index},
              u64{texture.secondary_cbuf_offset}, u64{texture.secondary_shift_left},
              u64{texture.count}, u64{texture.size_shift}, u64{texture.handle_program}}) {
            Mix(hash, value);
        }
    }
    digest.textures = hash;
    hash = Basis;
    for (const auto& image : info.image_descriptors) {
        for (const u64 value :
             {u64{static_cast<u32>(image.type)}, u64{static_cast<u32>(image.format)},
              u64{image.is_written}, u64{image.is_read}, u64{image.is_integer},
              u64{image.cbuf_index}, u64{image.cbuf_offset}, u64{image.count},
              u64{image.size_shift}, u64{image.is_byte_addressed}, u64{image.handle_program}}) {
            Mix(hash, value);
        }
    }
    for (const auto& image : info.image_buffer_descriptors) {
        for (const u64 value :
             {u64{static_cast<u32>(image.format)}, u64{image.is_written}, u64{image.is_read},
              u64{image.is_integer}, u64{image.cbuf_index}, u64{image.cbuf_offset},
              u64{image.count}, u64{image.size_shift}, u64{image.handle_program}}) {
            Mix(hash, value);
        }
    }
    digest.images = hash;
    hash = Basis;
    for (const auto& buffer : info.texture_buffer_descriptors) {
        for (const u64 value :
             {u64{buffer.has_secondary}, u64{buffer.cbuf_index}, u64{buffer.cbuf_offset},
              u64{buffer.shift_left}, u64{buffer.count}, u64{buffer.size_shift},
              u64{buffer.handle_program}}) {
            Mix(hash, value);
        }
    }
    for (const auto& buffer : info.storage_buffers_descriptors) {
        for (const u64 value : {u64{buffer.cbuf_index}, u64{buffer.cbuf_offset}, u64{buffer.count},
                                u64{buffer.is_written}, u64{buffer.indirect_offset}}) {
            Mix(hash, value);
        }
    }
    digest.buffers = hash;
    hash = Basis;
    Mix(hash, info.constant_buffer_mask);
    for (const u32 size : info.constant_buffer_used_sizes) {
        Mix(hash, size);
    }
    for (const auto& buffer : info.constant_buffer_descriptors) {
        Mix(hash, (u64{buffer.index} << 32) | buffer.count);
    }
    digest.constant_buffers = hash;
    hash = Basis;
    MixBits(hash, info.loads.mask);
    MixBits(hash, info.stores.mask);
    digest.varyings = hash;
    hash = Basis;
    for (const auto type : runtime_info.color_output_types) {
        Mix(hash, static_cast<u64>(type));
    }
    digest.color_outputs = hash;
    hash = Basis;
    for (size_t index = 0; index < runtime_info.generic_input_types.size(); ++index) {
        if (info.loads.Generic(index)) {
            Mix(hash, static_cast<u64>(runtime_info.generic_input_types[index]));
        }
    }
    MixBits(hash, runtime_info.previous_stage_stores.mask);
    MixBits(hash, runtime_info.per_primitive_generics);
    MixBits(hash, runtime_info.noperspective_outputs);
    u32 point_size{};
    if (runtime_info.fixed_state_point_size) {
        std::memcpy(&point_size, &*runtime_info.fixed_state_point_size, sizeof(point_size));
    }
    u32 reference{};
    std::memcpy(&reference, &runtime_info.alpha_test_reference, sizeof(reference));
    for (const u64 value :
         {u64{runtime_info.scaled_noperspective_inputs},
          u64{runtime_info.previous_stage_legacy_stores_mapping.size()},
          u64{runtime_info.convert_depth_mode}, u64{runtime_info.force_early_z},
          u64{runtime_info.fixed_state_point_size.has_value()}, u64{point_size},
          static_cast<u64>(runtime_info.alpha_test_func.value_or(Shader::CompareFunction::Always)),
          u64{reference}, u64{runtime_info.y_negate}, u64{runtime_info.xfb_count},
          u64{runtime_info.dual_source_blend}}) {
        Mix(hash, value);
    }
    digest.runtime = hash;
    return digest;
}

std::string StageDigest::DiffersAt(const StageDigest& other) const {
    std::string parts;
    const auto add = [&parts](std::string_view part) {
        if (!parts.empty()) {
            parts += ", ";
        }
        parts += part;
    };
    if (textures != other.textures) {
        std::string texture = "textures";
        if (texture_count != other.texture_count) {
            texture += fmt::format(" ({} vs {})", texture_count, other.texture_count);
        } else if (texture_kinds != other.texture_kinds) {
            for (size_t index = 0; index < texture_kinds.size(); ++index) {
                if (texture_kinds[index] != other.texture_kinds[index]) {
                    texture += fmt::format(" ({}: {} vs {})", index, TextureKind(texture_kinds[index]),
                                           TextureKind(other.texture_kinds[index]));
                    break;
                }
            }
        } else {
            texture += " (handles)";
        }
        add(texture);
    }
    if (images != other.images) {
        add("images");
    }
    if (buffers != other.buffers) {
        add("buffers");
    }
    if (constant_buffers != other.constant_buffers) {
        add("constant buffers");
    }
    if (varyings != other.varyings) {
        add("varyings");
    }
    if (color_outputs != other.color_outputs) {
        add("color output types");
    }
    if (runtime != other.runtime) {
        add("other runtime info");
    }
    return parts.empty() ? std::string{"nothing"} : parts;
}

/// The runtime info parts `draw` differs in; `detail` adds attribute slots and values.
static std::string RuntimeDiffers(const Shader::RuntimeInfo& built,
                                  const Shader::RuntimeInfo& draw,
                                  const Shader::VaryingState& loads, bool detail) {
    std::string parts;
    const auto add = [&parts](std::string_view part) {
        if (!parts.empty()) {
            parts += ", ";
        }
        parts += part;
    };
    for (size_t index = 0; index < built.generic_input_types.size(); ++index) {
        if (loads.Generic(index) &&
            built.generic_input_types[index] != draw.generic_input_types[index]) {
            if (!detail) {
                add("attribute types");
                break;
            }
            add(fmt::format("attribute {} type {} vs {}", index,
                            static_cast<u32>(built.generic_input_types[index]),
                            static_cast<u32>(draw.generic_input_types[index])));
        }
    }
    if (built.previous_stage_stores.mask != draw.previous_stage_stores.mask) {
        add("previous stage stores");
    }
    if (built.previous_stage_legacy_stores_mapping != draw.previous_stage_legacy_stores_mapping) {
        add("legacy stores");
    }
    if (built.per_primitive_generics != draw.per_primitive_generics) {
        add("per-primitive generics");
    }
    if (built.noperspective_outputs != draw.noperspective_outputs ||
        built.scaled_noperspective_inputs != draw.scaled_noperspective_inputs) {
        add("noperspective");
    }
    if (built.convert_depth_mode != draw.convert_depth_mode) {
        add("depth mode");
    }
    if (built.force_early_z != draw.force_early_z) {
        add("early depth");
    }
    if (built.fixed_state_point_size != draw.fixed_state_point_size) {
        add("point size");
    }
    if (built.alpha_test_func != draw.alpha_test_func ||
        built.alpha_test_reference != draw.alpha_test_reference) {
        add("alpha test");
    }
    if (built.y_negate != draw.y_negate) {
        add("y direction");
    }
    if (built.xfb_count != draw.xfb_count) {
        add(detail ? fmt::format("transform feedback {} vs {}", built.xfb_count, draw.xfb_count)
                   : std::string{"transform feedback"});
    }
    if (built.color_output_types != draw.color_output_types) {
        add("color output types");
    }
    if (built.dual_source_blend != draw.dual_source_blend) {
        add("dual source blend");
    }
    if (built.input_topology != draw.input_topology) {
        add("input topology");
    }
    return parts.empty() ? std::string{"nothing"} : parts;
}

/// `built` with one runtime info part of `draw` each, for the parts that differ.
static std::vector<std::pair<const char*, Shader::RuntimeInfo>> RuntimeParts(
    const Shader::RuntimeInfo& built, const Shader::RuntimeInfo& draw) {
    std::vector<std::pair<const char*, Shader::RuntimeInfo>> parts;
    const auto part = [&](const char* name, bool differs, auto&& copy) {
        if (differs) {
            Shader::RuntimeInfo info = built;
            copy(info);
            parts.emplace_back(name, std::move(info));
        }
    };
    part("attribute types", built.generic_input_types != draw.generic_input_types,
         [&](auto& info) { info.generic_input_types = draw.generic_input_types; });
    part("previous stage stores", built.previous_stage_stores.mask != draw.previous_stage_stores.mask,
         [&](auto& info) { info.previous_stage_stores = draw.previous_stage_stores; });
    part("legacy stores",
         built.previous_stage_legacy_stores_mapping != draw.previous_stage_legacy_stores_mapping,
         [&](auto& info) {
             info.previous_stage_legacy_stores_mapping = draw.previous_stage_legacy_stores_mapping;
         });
    part("per-primitive generics", built.per_primitive_generics != draw.per_primitive_generics,
         [&](auto& info) { info.per_primitive_generics = draw.per_primitive_generics; });
    part("noperspective",
         built.noperspective_outputs != draw.noperspective_outputs ||
             built.scaled_noperspective_inputs != draw.scaled_noperspective_inputs,
         [&](auto& info) {
             info.noperspective_outputs = draw.noperspective_outputs;
             info.scaled_noperspective_inputs = draw.scaled_noperspective_inputs;
         });
    part("depth mode", built.convert_depth_mode != draw.convert_depth_mode,
         [&](auto& info) { info.convert_depth_mode = draw.convert_depth_mode; });
    part("early depth", built.force_early_z != draw.force_early_z,
         [&](auto& info) { info.force_early_z = draw.force_early_z; });
    part("point size", built.fixed_state_point_size != draw.fixed_state_point_size,
         [&](auto& info) { info.fixed_state_point_size = draw.fixed_state_point_size; });
    part("alpha test",
         built.alpha_test_func != draw.alpha_test_func ||
             built.alpha_test_reference != draw.alpha_test_reference,
         [&](auto& info) {
             info.alpha_test_func = draw.alpha_test_func;
             info.alpha_test_reference = draw.alpha_test_reference;
         });
    part("y direction", built.y_negate != draw.y_negate,
         [&](auto& info) { info.y_negate = draw.y_negate; });
    part("transform feedback", built.xfb_count != draw.xfb_count, [&](auto& info) {
        info.xfb_count = draw.xfb_count;
        info.xfb_varyings = draw.xfb_varyings;
    });
    part("color output types", built.color_output_types != draw.color_output_types,
         [&](auto& info) { info.color_output_types = draw.color_output_types; });
    part("dual source blend", built.dual_source_blend != draw.dual_source_blend,
         [&](auto& info) { info.dual_source_blend = draw.dual_source_blend; });
    part("input topology", built.input_topology != draw.input_topology,
         [&](auto& info) { info.input_topology = draw.input_topology; });
    return parts;
}

FileStages::FileStages(GraphicsPrecacheMode mode_) : mode{mode_} {}

FileStages::~FileStages() {
    Stop();
}

u64 FileStages::SetKey(size_t set, u64 native_key) noexcept {
    return native_key ^ (set == 0 ? 0 : 0xF7A6'0000'0000'0001ULL);
}

bool FileStages::MissesVariant(const PipelineRecord& record) const {
    if (record.full_path) {
        for (size_t slot = 0; slot < record.full_keys.size(); ++slot) {
            if (record.full_keys[slot] == 0) {
                continue;
            }
            const size_t set = TranslationAnswers::FullPathSet(
                static_cast<Shader::Stage>(record.full_stages[slot]));
            if (set == 0 ||
                !answers.HasVariant(set, record.full_keys[slot], record.full_variants[slot])) {
                return true;
            }
        }
        return false;
    }
    for (size_t set = 0; set < 2; ++set) {
        if (record.native_keys[set] != 0 &&
            !answers.HasVariant(set, record.native_keys[set], record.variants[set])) {
            return true;
        }
    }
    return false;
}

void FileStages::SaveRecords() {
    records.Prune([this](const PipelineRecord& record) { return MissesVariant(record); });
    records.Save();
}

bool FileStages::LoadIndex(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    u32 magic{};
    u32 version{};
    u64 count{};
    if (!Read(in, magic) || !Read(in, version) || !Read(in, count) || magic != StageFileMagic ||
        version != StageFileVersion) {
        return false;
    }
    entries.reserve(static_cast<size_t>(std::min<u64>(count, 1U << 20)));
    for (u64 index = 0; index < count; ++index) {
        Entry entry;
        std::array<u8, 4> set_and_padding{};
        if (!Read(in, entry.native_key) || !Read(in, entry.archive) || !Read(in, entry.raw_size) ||
            !Read(in, entry.packed_size) || !Read(in, set_and_padding)) {
            break;
        }
        entry.set = set_and_padding[0];
        entry.flags = set_and_padding[1];
        entry.offset = static_cast<u64>(in.tellg());
        if (!in.seekg(entry.packed_size, std::ios::cur)) {
            break;
        }
        if (entry.set > 1) {
            other_by_key.emplace(entry.native_key, static_cast<u32>(other_entries.size()));
            other_entries.push_back(entry);
            continue;
        }
        entries.push_back(entry);
    }
    entry_state.assign(entries.size(), 0);
    for (u32 index = 0; index < entries.size(); ++index) {
        const Entry& entry = entries[index];
        entry_by_key.emplace(entry.native_key, index);
        if (entry.archive >= archive_entries.size()) {
            archive_entries.resize(entry.archive + 1);
        }
        archive_entries[entry.archive].push_back(index);
    }
    archive_touched.assign(archive_entries.size(), false);
    return true;
}

void FileStages::LoadUsed() {
    std::ifstream in(used_path, std::ios::binary);
    u32 magic{};
    u32 version{};
    u64 count{};
    if (!Read(in, magic) || !Read(in, version) || !Read(in, count) || magic != UsedFileMagic ||
        version != UsedFileVersion) {
        return;
    }
    for (u64 index = 0; index < count; ++index) {
        u64 key{};
        if (!Read(in, key)) {
            break;
        }
        if (used_keys.insert(key)) {
            used_order.push_back(key);
        }
    }
}

void FileStages::SaveUsed() {
    std::vector<u64> copy;
    {
        std::scoped_lock lock{mutex};
        if (!used_dirty || used_path.empty()) {
            return;
        }
        used_dirty = false;
        copy = used_order;
    }
    auto tmp = used_path;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        Write(out, UsedFileMagic);
        Write(out, UsedFileVersion);
        Write(out, static_cast<u64>(copy.size()));
        for (const u64 key : copy) {
            Write(out, key);
        }
        if (!out) {
            return;
        }
    }
    static_cast<void>(Common::TableFsync::SyncBeforeRename(tmp));
    std::error_code ec;
    std::filesystem::rename(tmp, used_path, ec);
}

void FileStages::LoadBuilt() {
    std::ifstream in(built_path, std::ios::binary);
    u32 magic{};
    u32 version{};
    u32 driver{};
    u32 device{};
    u64 extra{};
    u32 fields_size{};
    u64 count{};
    if (!Read(in, magic) || !Read(in, version) || !Read(in, driver) || !Read(in, device) ||
        !Read(in, extra) || !Read(in, fields_size) || !Read(in, count) ||
        magic != BuiltFileMagic || version != BuiltFileVersion || driver != driver_version ||
        device != device_id || extra != stamp_extra || fields_size != sizeof(StageFields)) {
        return;
    }
    for (u64 index = 0; index < count; ++index) {
        u64 key{};
        Built entry;
        u8 flags{};
        u16 hash_count{};
        if (!Read(in, key) || !Read(in, flags) || !Read(in, entry.fields) ||
            !Read(in, hash_count) || hash_count == 0 ||
            hash_count > TranslationAnswers::MaxKeptVariants) {
            break;
        }
        entry.from_files = (flags & 1) != 0;
        entry.from_answers = (flags & 2) != 0;
        bool complete = true;
        for (u16 hash = 0; hash < hash_count && complete; ++hash) {
            u64 standalone_hash{};
            u64 variant{};
            complete = Read(in, standalone_hash) && Read(in, variant);
            entry.hashes.push_back(standalone_hash);
            if (variant != 0) {
                entry.variants.push_back(variant);
            }
            built_hashes.insert(standalone_hash);
        }
        if (!complete) {
            break;
        }
        built.insert_or_assign(key, std::move(entry));
    }
}

bool FileStages::Built::Matches(u64 standalone_hash) const {
    return std::ranges::find(hashes, standalone_hash) != hashes.end();
}

void FileStages::SaveBuilt() {
    std::vector<std::pair<u64, Built>> copy;
    {
        std::scoped_lock lock{mutex};
        if (!built_dirty || built_path.empty()) {
            return;
        }
        built_dirty = false;
        copy.assign(built.begin(), built.end());
    }
    auto tmp = built_path;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        Write(out, BuiltFileMagic);
        Write(out, BuiltFileVersion);
        Write(out, driver_version);
        Write(out, device_id);
        Write(out, stamp_extra);
        Write(out, static_cast<u32>(sizeof(StageFields)));
        Write(out, static_cast<u64>(copy.size()));
        for (const auto& [key, entry] : copy) {
            Write(out, key);
            Write(out, static_cast<u8>((entry.from_files ? 1 : 0) | (entry.from_answers ? 2 : 0)));
            Write(out, entry.fields);
            Write(out, static_cast<u16>(entry.hashes.size()));
            for (size_t index = 0; index < entry.hashes.size(); ++index) {
                Write(out, entry.hashes[index]);
                Write(out, index < entry.variants.size() ? entry.variants[index] : u64{});
            }
        }
        if (!out) {
            return;
        }
    }
    static_cast<void>(Common::TableFsync::SyncBeforeRename(tmp));
    std::error_code ec;
    std::filesystem::rename(tmp, built_path, ec);
}

void FileStages::Start(u64 title_id, u32 driver_version_, u32 device_id_, u64 key_features,
                       size_t threads, BuildFunc build_, std::stop_token stop_loading,
                       const std::function<void(size_t, size_t)>& progress,
                       std::string answers_header) {
    if (started.exchange(true)) {
        return;
    }
    static_cast<void>(Common::TableFsync::Enabled()); // echo at game start, not first save
    // One folder per game: tables never mix titles, and files left at the root are ignored.
    const auto answers_dir = Common::Profiles::Dir(title_id);
    for (FlatIndexSet* const set :
         {&used_keys, &built_hashes, &recorded_pipelines, &wanted_stages, &wanted_programs}) {
        set->SetFlat(FlatIndexesOn());
    }
    used_path = answers_dir / Common::Profiles::FileName(answers_dir, Common::Profiles::Table::Used,
                                                          false);
    LoadUsed();
    records.Load(answers_dir, key_features);
    LOG_INFO(Render_Vulkan, "Graphics stages from the files: {} programs draws used before{}",
             used_keys.size(), UsedFirst() ? ", built first" : "");
    for (const PipelineRecord& record : records.Entries()) {
        if (record.full_path) {
            for (size_t slot = 0; slot < record.full_keys.size(); ++slot) {
                const size_t set = TranslationAnswers::FullPathSet(
                    static_cast<Shader::Stage>(record.full_stages[slot]));
                if (record.full_keys[slot] != 0 && set != 0) {
                    answers.Pin(set, record.full_keys[slot], record.full_variants[slot]);
                }
            }
            continue;
        }
        for (size_t set = 0; set < 2; ++set) {
            if (record.native_keys[set] != 0) {
                answers.Pin(set, record.native_keys[set], record.variants[set]);
            }
        }
    }
    answers.Load(answers_dir,
                 fmt::format("{} {}", Common::Profiles::LogName(title_id), answers_header));
    // A record naming a variant the table lacks is never built: dropped, a draw records it again.
    records.LogLoadDrops(records.Prune(
        [this](const PipelineRecord& record) { return MissesVariant(record); }));
    {
        std::scoped_lock lock{mutex};
        for (const PipelineRecord& record : records.Entries()) {
            recorded_pipelines.insert(
                PipelineRecord::PipelineKey(record.unique_hashes, record.state));
        }
    }
    // Only a build before the game starts hands its stages to the pipelines' step.
    if (BuildsBeforeStart(mode)) {
        for (const PipelineRecord& record : records.Entries()) {
            for (size_t set = 0; set < 2 && !record.full_path; ++set) {
                const u64 native_key = record.native_keys[set];
                if (native_key != 0) {
                    wanted_stages.insert(StageKey(set, native_key, record.variants[set]));
                    wanted_programs.insert(SetKey(set, native_key));
                }
            }
        }
    }
    build = std::move(build_);
    stage_path = VideoCommon::ShaderWarm::GraphicsStagesPath(title_id);
    built_path = VideoCommon::ShaderWarm::GraphicsStagesBuiltPath(title_id);
    driver_version = driver_version_;
    device_id = device_id_;
    if (const char* const mesa = std::getenv("MESA_SHADER_CACHE_DIR")) {
        stamp_extra = Common::CityHash64(mesa, std::strlen(mesa));
    }
    start_time = std::chrono::steady_clock::now();
    const bool have_index = LoadIndex(stage_path);
    LoadBuilt();
    if (built_hashes.Flat()) {
        LOG_INFO(Render_Vulkan,
                 "Graphics stages from the files: flat lookups (DUFOLIUM_TEST_FLAT_INDEXES): {} "
                 "used, {} built hashes, {} recorded pipelines, {} wanted stages, {} wanted "
                 "programs",
                 used_keys.size(), built_hashes.size(), recorded_pipelines.size(),
                 wanted_stages.size(), wanted_programs.size());
    }
    {
        // Both states, so a control lap reads the node kind's bytes for the same sets.
        u64 entries = 0;
        u64 bytes = 0;
        for (const FlatIndexSet* const set :
             {&used_keys, &built_hashes, &recorded_pipelines, &wanted_stages, &wanted_programs}) {
            entries += set->size();
            bytes += set->HeldBytes();
        }
        LOG_INFO(Render_Vulkan,
                 "Flat index memory, graphics stages (DUFOLIUM_TEST_FLAT_INDEXES={}): {} entries "
                 "hold {} KiB",
                 built_hashes.Flat() ? "1" : "off", entries, bytes / 1024);
    }
    size_t pending{};
    size_t with_answers{};
    std::array<size_t, 2> programs{};
    for (u32 index = 0; index < entries.size(); ++index) {
        ++programs[entries[index].set];
        // A recorded pipeline's program built before is translated again for its SPIR-V.
        const u64 key = SetKey(entries[index].set, entries[index].native_key);
        if (built.contains(key) && !wanted_programs.contains(key)) {
            entry_state[index] = 2;
        } else {
            ++pending;
            // Programs with answers build first: their stages are the ones draws use.
            if (answers.Has(entries[index].set, entries[index].native_key) ||
                (UsedFirst() && used_keys.contains(key))) {
                entry_state[index] = 1;
                first.push_back(index);
                ++with_answers;
            }
        }
    }
    // Programs without answers would build from guesses, which few draws match (DUF-119).
    const size_t guessed_skipped =
        mode == GraphicsPrecacheMode::Answers && !(RestBeforeStart() && BuildsBeforeStart(mode))
            ? pending - with_answers
            : 0;
    pending -= guessed_skipped;
    threads = std::max<size_t>(threads, 1);
    if (!have_index) {
        LOG_INFO(Render_Vulkan,
                 "Graphics stages from the files: no stage file at {} (the walk that makes the "
                 "warm file writes it)",
                 stage_path.string());
    } else {
        LOG_INFO(Render_Vulkan,
                 "Graphics stages from the files: {} vertex and {} fragment programs ({} others "
                 "for full pipelines), {} built before, {} to build ({} from answers first), {} "
                 "without answers not built, on {} threads{}",
                 programs[0], programs[1], other_entries.size(),
                 entries.size() - pending - guessed_skipped, pending,
                 with_answers, guessed_skipped, threads,
                 BuildsBeforeStart(mode) ? " before the game starts" : " behind play");
    }
    reporter = std::jthread([this](std::stop_token stop) { Reporter(stop); });
    if (pending == 0) {
        return;
    }
    before_start = BuildsBeforeStart(mode);
    active_workers = threads;
    for (size_t index = 0; index < threads; ++index) {
        workers.emplace_back([this, index](std::stop_token stop) { Worker(stop, index); });
    }
    if (!BuildsBeforeStart(mode)) {
        return;
    }
    start_pending = pending;
    start_begin = std::chrono::steady_clock::now();
    start_gave_up = false;
    WaitBeforeStart(stop_loading, progress, RecordsOverlap());
    if (RecordsOverlap() && active_workers.load(std::memory_order_acquire) != 0 &&
        !stop_loading.stop_requested() && !start_gave_up.load(std::memory_order_relaxed)) {
        overlapping = true;
        LOG_INFO(Render_Vulkan,
                 "Graphics stages from the files: answered programs built, {:.1f} s; the rest "
                 "builds while the recorded pipelines link",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - start_begin)
                     .count());
        return;
    }
    FinishStart(stop_loading);
}

void FileStages::WaitBeforeStart(std::stop_token stop_loading,
                                 const std::function<void(size_t, size_t)>& progress,
                                 bool until_answered) {
    if (start_gave_up.load(std::memory_order_relaxed)) {
        return;
    }
    const u32 stall_seconds = StallSeconds();
    auto next_line = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    auto last_progress = std::chrono::steady_clock::now();
    size_t last_done = std::numeric_limits<size_t>::max();
    while (active_workers.load(std::memory_order_acquire) != 0 &&
           !stop_loading.stop_requested()) {
        const size_t done =
            static_cast<size_t>(files_from_answers + files_guessed + files_skipped);
        if (done != last_done) {
            last_done = done;
            last_progress = std::chrono::steady_clock::now();
        } else if (const s32 held = paced_workers.load(std::memory_order_relaxed);
                   stall_seconds != 0 && held != 0 &&
                   std::chrono::steady_clock::now() - last_progress >=
                       std::chrono::seconds{stall_seconds}) {
            static std::atomic<u32> gave_up_count{};
            start_gave_up = true;
            LOG_INFO(Render_Vulkan,
                     "Graphics stages from the files: start wait ended, no program built for {} "
                     "s while {} of {} workers were held (thermal status {}); {} of {} programs "
                     "built, the others build behind play or on use ({} such starts in this "
                     "process)",
                     stall_seconds, held, active_workers.load(std::memory_order_relaxed),
                     TestHold() ? 5 : ThermalStatus(), done, start_pending, ++gave_up_count);
            return;
        }
        if (progress) {
            // One per program: built and present count each answer variant.
            progress(done, start_pending);
        }
        if (const auto now = std::chrono::steady_clock::now(); now >= next_line) {
            next_line = now + std::chrono::seconds{10};
            LOG_INFO(Render_Vulkan,
                     "Graphics stages from the files: waiting before the game starts, {} of {} "
                     "programs, {} of {} workers held, {:.1f} s held in all before this hold",
                     done, start_pending, paced_workers.load(std::memory_order_relaxed),
                     active_workers.load(std::memory_order_relaxed),
                     static_cast<double>(pace_hold_total_ms.load()) / 1000.0);
        }
        if (until_answered) {
            // Under the lock: NextEntry takes from `first` and counts it in flight together.
            std::scoped_lock lock{mutex};
            if (first.empty() && first_inflight.load(std::memory_order_acquire) == 0) {
                return;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{100});
    }
}

void FileStages::FinishBeforeStart(std::stop_token stop_loading,
                                   const std::function<void(size_t, size_t)>& progress) {
    if (!overlapping.exchange(false)) {
        return;
    }
    WaitBeforeStart(stop_loading, progress, false);
    FinishStart(stop_loading);
}

void FileStages::FinishStart([[maybe_unused]] std::stop_token stop_loading) {
    const auto begin = start_begin;
    before_start = false;
    const bool all_built = active_workers.load() == 0;
    LOG_INFO(Render_Vulkan, "Graphics stages from the files: {} before the game started, {:.1f} s",
             all_built ? "all built" : "stopped",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
}

void FileStages::Stop() {
    if (!started.load() || stopping.exchange(true)) {
        return;
    }
    for (auto& worker : workers) {
        worker.request_stop();
    }
    workers.clear();
    reporter.request_stop();
    if (reporter.joinable()) {
        reporter.join();
    }
    Report(true);
    SaveBuilt();
    SaveUsed();
    answers.Save(true);
    SaveRecords();
}

std::vector<FileStages::RecordedBuild> FileStages::TakeRecordedBuilds() {
    enum Cause : size_t {
        NotInFiles,
        NoAnswers,
        VariantMissing,
        OtherHash,
        NotBuilt,
        Causes
    };
    std::array<u64, Causes> causes{};
    std::vector<RecordedBuild> builds;
    std::vector<PipelineRecord> recorded = records.Entries();
    std::erase_if(recorded, [](const PipelineRecord& record) { return record.full_path; });
    std::scoped_lock lock{mutex};
    for (const PipelineRecord& record : recorded) {
        RecordedBuild build_entry{.record = record};
        std::optional<Cause> cause;
        for (size_t set = 0; set < 2 && !cause; ++set) {
            const u64 native_key = record.native_keys[set];
            if (native_key == 0) {
                continue;
            }
            const auto entry = entry_by_key.find(native_key);
            if (entry == entry_by_key.end() || entries[entry->second].set != set) {
                cause = NotInFiles;
            } else if (!answers.Has(set, native_key)) {
                cause = NoAnswers;
            } else if (const auto kept =
                           kept_stages.find(StageKey(set, native_key, record.variants[set]));
                       kept != kept_stages.end()) {
                if (kept->second->standalone_hash != record.standalone_hashes[set]) {
                    cause = OtherHash;
                }
                build_entry.stages[set] = kept->second;
            } else {
                cause = answers.HasVariant(set, native_key, record.variants[set]) ? NotBuilt
                                                                                  : VariantMissing;
            }
        }
        if (!cause && build_entry.stages[1]) {
            const std::array<u64, 2> layouts{build_entry.stages[0]->set_layout_hash,
                                             build_entry.stages[1]->set_layout_hash};
            if (Common::CityHash64(reinterpret_cast<const char*>(layouts.data()),
                                   sizeof(layouts)) != record.layout_hash) {
                cause = OtherHash;
            }
        }
        if (cause) {
            ++causes[*cause];
        } else {
            builds.push_back(std::move(build_entry));
        }
    }
    kept_stages.clear();
    LOG_INFO(Render_Vulkan,
             "Pipeline records: {} recorded, {} with every stage built from the files; not "
             "built: {} program not in the game files, {} program without answers, {} variant "
             "missing, {} variant built with another hash (reads missing), {} stage not built",
             recorded.size(), builds.size(), causes[NotInFiles], causes[NoAnswers],
             causes[VariantMissing], causes[OtherHash], causes[NotBuilt]);
    return builds;
}

std::vector<FileStages::FullBuild> FileStages::TakeFullBuilds() {
    std::vector<FullBuild> builds;
    size_t recorded{};
    size_t mesh{};
    size_t task{};
    size_t not_in_files{};
    size_t variant_missing{};
    for (const PipelineRecord& record : records.Entries()) {
        if (!record.full_path) {
            continue;
        }
        ++recorded;
        FullBuild build_entry{.record = record};
        bool missing_program = false;
        bool missing_variant = false;
        for (size_t slot = 0; slot < record.full_keys.size(); ++slot) {
            const u64 native_key = record.full_keys[slot];
            if (native_key == 0) {
                continue;
            }
            const auto stage = static_cast<Shader::Stage>(record.full_stages[slot]);
            if (!entry_by_key.contains(native_key) && !other_by_key.contains(native_key)) {
                missing_program = true;
                continue;
            }
            const auto variants =
                answers.VariantsFor(TranslationAnswers::FullPathSet(stage), native_key);
            const auto variant = std::ranges::find(variants, record.full_variants[slot],
                                                   &TranslationAnswers::Variant::hash);
            if (variant == variants.end()) {
                missing_variant = true;
                continue;
            }
            build_entry.stages[slot] = FullStage{
                .stage = stage,
                .native_key = native_key,
                .texture_bank = variant->texture_bank,
                .reads = variant->reads,
            };
        }
        if (missing_program) {
            ++not_in_files;
        } else if (missing_variant) {
            ++variant_missing;
        } else {
            const auto has = [&](Shader::Stage stage) {
                return std::ranges::find(record.full_stages, static_cast<u8>(stage)) !=
                       record.full_stages.end();
            };
            mesh += has(Shader::Stage::Mesh) ? 1 : 0;
            task += has(Shader::Stage::Task) ? 1 : 0;
            builds.push_back(std::move(build_entry));
        }
    }
    LOG_INFO(Render_Vulkan,
             "Pipeline records: {} full-path recorded, {} with every program in the files ({} "
             "mesh, {} task); not built: {} program not in the game files, {} variant missing",
             recorded, builds.size(), mesh, task, not_in_files, variant_missing);
    return builds;
}

bool FileStages::IsRecordedPipeline(const std::array<u64, 6>& unique_hashes,
                                    const FixedPipelineState& state) {
    const u64 key = PipelineRecord::PipelineKey(unique_hashes, state);
    std::scoped_lock lock{mutex};
    return recorded_pipelines.contains(key);
}

void FileStages::AddRecordedPipeline(const std::array<u64, 6>& unique_hashes,
                                     const FixedPipelineState& state) {
    const u64 key = PipelineRecord::PipelineKey(unique_hashes, state);
    std::scoped_lock lock{mutex};
    recorded_pipelines.insert(key);
}

std::optional<std::vector<u8>> FileStages::ReadProgram(u64 native_key) const {
    const Entry* entry{};
    if (const auto found = entry_by_key.find(native_key); found != entry_by_key.end()) {
        entry = &entries[found->second];
    } else if (const auto other = other_by_key.find(native_key); other != other_by_key.end()) {
        entry = &other_entries[other->second];
    } else {
        return std::nullopt;
    }
    std::ifstream file(stage_path, std::ios::binary);
    std::vector<u8> packed(entry->packed_size);
    if (!file.seekg(static_cast<std::streamoff>(entry->offset)) ||
        !file.read(reinterpret_cast<char*>(packed.data()),
                   static_cast<std::streamsize>(packed.size()))) {
        return std::nullopt;
    }
    std::vector<u8> program = Common::Compression::DecompressDataZSTD(packed);
    if (program.size() != entry->raw_size) {
        return std::nullopt;
    }
    return program;
}

std::optional<FileStages::FullBuild> FileStages::FullBuildFor(const PipelineRecord& record) const {
    // As TakeFullBuilds does for one record.
    FullBuild build_entry{.record = record};
    for (size_t slot = 0; slot < record.full_keys.size(); ++slot) {
        const u64 native_key = record.full_keys[slot];
        if (native_key == 0) {
            continue;
        }
        const auto stage = static_cast<Shader::Stage>(record.full_stages[slot]);
        if (!entry_by_key.contains(native_key) && !other_by_key.contains(native_key)) {
            return std::nullopt;
        }
        const auto variants =
            answers.VariantsFor(TranslationAnswers::FullPathSet(stage), native_key);
        const auto variant = std::ranges::find(variants, record.full_variants[slot],
                                               &TranslationAnswers::Variant::hash);
        if (variant == variants.end()) {
            return std::nullopt;
        }
        build_entry.stages[slot] = FullStage{
            .stage = stage,
            .native_key = native_key,
            .texture_bank = variant->texture_bank,
            .reads = variant->reads,
        };
    }
    return build_entry;
}

u64 FileStages::FullVariantHash(Shader::Stage stage, u32 texture_bank,
                                std::span<const VideoCommon::EnvRead> reads) {
    const size_t set = TranslationAnswers::FullPathSet(stage);
    if (set == 0) {
        return 0;
    }
    return TranslationAnswers::HashOf(set, Shader::RuntimeInfo{}, Shader::VaryingState{},
                                      texture_bank, reads);
}

u64 FileStages::ObserveFull(Shader::Stage stage, u64 native_key, u32 texture_bank,
                            std::span<const VideoCommon::EnvRead> reads) {
    const size_t set = TranslationAnswers::FullPathSet(stage);
    if (set == 0 || native_key == 0) {
        return 0;
    }
    return answers.Record(set, native_key, Shader::RuntimeInfo{}, Shader::VaryingState{},
                          texture_bank, reads);
}

void FileStages::RecordPipeline(const PipelineRecord& record) {
    if (!started.load(std::memory_order_relaxed)) {
        return;
    }
    for (size_t set = 0; set < 2; ++set) {
        if (record.native_keys[set] != 0 && record.variants[set] == 0) {
            ++records_unrecordable;
            return;
        }
    }
    for (size_t slot = 0; slot < record.full_keys.size() && record.full_path; ++slot) {
        if (record.unique_hashes[slot] != 0 &&
            (record.full_keys[slot] == 0 || record.full_variants[slot] == 0)) {
            ++records_unrecordable;
            return;
        }
    }
    {
        std::scoped_lock lock{mutex};
        if (!known_stage_hashes_seeded) {
            known_stage_hashes_seeded = true;
            for (const auto& [key, stage] : built) {
                if (stage.from_files) {
                    known_stage_hashes.insert(stage.hashes.begin(), stage.hashes.end());
                }
            }
            for (const PipelineRecord& recorded : records.Entries()) {
                known_stage_hashes.insert(recorded.standalone_hashes.begin(),
                                          recorded.standalone_hashes.end());
            }
        }
        for (size_t set = 0; set < 2; ++set) {
            const u64 native_key = record.native_keys[set];
            if (native_key == 0) {
                continue;
            }
            const u64 hash = record.standalone_hashes[set];
            if (new_variant_stages.erase(StageKey(set, native_key, record.variants[set])) != 0) {
                ++(known_stage_hashes.contains(hash) ? variants_matched : variants_compiled);
            }
            known_stage_hashes.insert(hash);
        }
    }
    records.Add(record);
}

u64 FileStages::Observe(size_t set, u64 native_key, const Shader::RuntimeInfo& info,
                        const Shader::Info& program, std::optional<u32> texture_bound,
                        u32 texture_bank, std::span<const VideoCommon::EnvRead> reads) {
    const Shader::VaryingState& loads = program.loads;
    const StageFields fields = StageFields::From(info, set, loads);
    const StageDigest digest = StageDigest::From(program, info, texture_bank);
    bool added{};
    const u64 variant = answers.Record(set, native_key, info, loads, texture_bank, reads, &added);
    std::scoped_lock lock{mutex};
    if (added && started.load(std::memory_order_relaxed) && native_key != 0) {
        ++variants_new;
        if (new_variant_stages.size() < MaxDrawFields) {
            new_variant_stages.insert(StageKey(set, native_key, variant));
        }
    }
    if (native_key != 0 && (draw_variants.size() < MaxDrawFields ||
                            draw_variants.contains(SetKey(set, native_key)))) {
        draw_variants.insert_or_assign(SetKey(set, native_key), variant);
    }
    Learned& state = learned[set];
    ++state.observed;
    auto& configuration = state.configurations[Signature(fields)];
    if (configuration.first++ == 0) {
        configuration.second = info;
    }
    if (set == 0) {
        for (size_t index = 0; index < state.attribute_counts.size(); ++index) {
            const auto type = static_cast<size_t>(info.generic_input_types[index]);
            if (loads.Generic(index) && type < state.attribute_counts[index].size()) {
                ++state.attribute_counts[index][type];
            }
        }
    }
    if (texture_bound) {
        ++state.texture_bounds[*texture_bound];
    }
    if (native_key != 0) {
        const u64 key = SetKey(set, native_key);
        if (draw_fields.size() < MaxDrawFields || draw_fields.contains(key)) {
            draw_fields.insert_or_assign(key, fields);
            draw_digests.insert_or_assign(key, digest);
        }
        if (const auto found = built.find(key); found != built.end() && found->second.from_files &&
                                                draw_infos.size() < MaxDrawInfos) {
            draw_infos.try_emplace(key, DrawInfo{info, texture_bound});
        }
    }
    return variant;
}

bool FileStages::GuessFor(size_t set, Shader::RuntimeInfo& info, u32& texture_bound) {
    std::scoped_lock lock{mutex};
    const Learned& state = learned[set];
    if (state.observed == 0) {
        return false;
    }
    const auto best = std::ranges::max_element(
        state.configurations, {}, [](const auto& entry) { return entry.second.first; });
    info = best->second.second;
    if (set == 0) {
        for (size_t index = 0; index < state.attribute_counts.size(); ++index) {
            const auto& counts = state.attribute_counts[index];
            const auto most = std::ranges::max_element(counts);
            info.generic_input_types[index] =
                *most == 0 ? Shader::AttributeType::Float
                           : static_cast<Shader::AttributeType>(most - counts.begin());
        }
    }
    texture_bound = BeforeStartTextureBank;
    u64 most{};
    for (const auto& [bank, count] : state.texture_bounds) {
        if (count > most) {
            most = count;
            texture_bound = bank;
        }
    }
    return true;
}

void FileStages::AuditGuess(const Entry& entry, std::span<const u8> program,
                            const TranslationAnswers::Variant& first, const BuildResult& top,
                            std::span<const u64> answer_hashes) {
    const size_t set = entry.set;
    // The guess a program without answers gets here (the Worker's guessed branch).
    Shader::RuntimeInfo guess_info{};
    u32 guess_bank{BeforeStartTextureBank};
    const bool learned_guess = GuessFor(set, guess_info, guess_bank);
    if (!learned_guess) {
        guess_info = Shader::RuntimeInfo{};
        guess_bank = BeforeStartTextureBank;
        SplitStages::Normalize(guess_info,
                               set == 0 ? Shader::Stage::VertexB : Shader::Stage::Fragment);
        guess_info.convert_depth_mode = set == 0;
    }
    // Translation only: `known` says the library exists, so nothing reaches the driver.
    const auto translate = [&](const Shader::RuntimeInfo& info, u32 bank,
                               std::span<const VideoCommon::EnvRead> reads) {
        std::string unused;
        return build(BuildInput{.entry = &entry,
                                .program = program,
                                .runtime_info = &info,
                                .texture_bound = bank,
                                .known = [](u64) { return true; },
                                .reads = reads},
                     unused);
    };
    const auto same = [&](const std::optional<BuildResult>& probe) {
        return probe && std::ranges::find(answer_hashes, probe->standalone_hash) !=
                            answer_hashes.end();
    };
    const auto guessed = translate(guess_info, guess_bank, {});
    const auto answer_runtime = translate(first.info, first.texture_bank, {});
    const auto answer_reads = translate(guess_info, guess_bank, first.reads);

    GuessAudit& audit = guess_audit;
    ++audit.programs[set];
    audit.learned[set] += learned_guess ? 1 : 0;
    audit.variants_one[set] += answer_hashes.size() == 1 ? 1 : 0;
    audit.failed[set] += (!guessed || !answer_runtime || !answer_reads) ? 1 : 0;
    audit.guess_same[set] += same(guessed) ? 1 : 0;
    audit.runtime_same[set] += same(answer_runtime) ? 1 : 0;
    audit.reads_same[set] += same(answer_reads) ? 1 : 0;
    if (GuessAuditReads() && same(answer_reads)) {
        const std::span<const VideoCommon::EnvRead> reads = first.reads;
        const auto without = [&](auto&& drop) {
            std::vector<VideoCommon::EnvRead> kept;
            kept.reserve(reads.size());
            for (const VideoCommon::EnvRead& read : reads) {
                if (!drop(read)) {
                    kept.push_back(read);
                }
            }
            return same(translate(guess_info, guess_bank, kept));
        };
        bool cbuf_matters = false;
        for (size_t kind = 0; kind < audit.kind_read[set].size(); ++kind) {
            const auto of_kind = [kind](const VideoCommon::EnvRead& read) {
                return static_cast<size_t>(read.kind) == kind;
            };
            if (std::ranges::none_of(reads, of_kind)) {
                continue;
            }
            ++audit.kind_read[set][kind];
            if (!without(of_kind)) {
                ++audit.kind_needed[set][kind];
                cbuf_matters |= kind == static_cast<size_t>(VideoCommon::EnvReadKind::CbufValue);
            }
        }
        // Word by word, for fragment programs only (vertex programs follow their runtime info).
        constexpr size_t MaxWordsDropped = 64;
        if (set == 1 && cbuf_matters) {
            ++audit.cbuf_probed;
            size_t dropped{};
            size_t needed{};
            for (const VideoCommon::EnvRead& read : reads) {
                if (read.kind != VideoCommon::EnvReadKind::CbufValue ||
                    dropped == MaxWordsDropped) {
                    continue;
                }
                ++dropped;
                if (!without([&read](const VideoCommon::EnvRead& other) {
                        return other.kind == read.kind && other.key == read.key;
                    })) {
                    ++needed;
                    std::scoped_lock lock{mutex};
                    ++guess_audit_words[read.key];
                }
            }
            audit.cbuf_words += dropped;
            audit.cbuf_needed += needed;
            audit.cbuf_none_alone += needed == 0 ? 1 : 0;
        }
    }
    if (!guessed || same(guessed)) {
        return;
    }
    std::string part = guessed->fields.DiffersAt(top.fields);
    if (part == "program") {
        part = guessed->digest.DiffersAt(top.digest);
    }
    {
        std::scoped_lock lock{mutex};
        ++guess_audit_parts[fmt::format("{} {}", SetName(set),
                                        part.substr(0, part.find_first_of(";(")))];
    }
    if (audit.logged.fetch_add(1, std::memory_order_relaxed) < MaxDiffersLogged) {
        LOG_INFO(Render_Vulkan,
                 "Guess audit: {} {:016x} guessed ({}) differs from its answers at: {}; answers' "
                 "runtime with guessed reads {}, guessed runtime with answers' reads {}",
                 SetName(set), entry.native_key, learned_guess ? "from draws" : "defaults", part,
                 same(answer_runtime) ? "same" : "differs",
                 same(answer_reads) ? "same" : "differs");
    }
}

void FileStages::ReportGuessAudit(bool at_exit) {
    GuessAudit& audit = guess_audit;
    const u64 programs = audit.programs[0] + audit.programs[1];
    if (programs == 0 || (!at_exit && programs == audit.last_programs)) {
        return;
    }
    audit.last_programs = programs;
    std::string parts;
    {
        std::scoped_lock lock{mutex};
        std::vector<std::pair<std::string, u64>> sorted(guess_audit_parts.begin(),
                                                        guess_audit_parts.end());
        std::ranges::sort(sorted, std::greater{}, &std::pair<std::string, u64>::second);
        for (const auto& [name, count] : sorted) {
            parts += fmt::format("{}{} {}", parts.empty() ? "" : ", ", name, count);
        }
    }
    for (size_t set = 0; set < 2; ++set) {
        LOG_INFO(Render_Vulkan,
                 "Guess audit{}: {} {} programs with answers; same SPIR-V as an answers variant: "
                 "guessed {}, answers' runtime with guessed reads {}, guessed runtime with "
                 "answers' reads {}; all variants one SPIR-V {}; guessed from draws {}; probes "
                 "failed {}",
                 at_exit ? " at exit" : "", SetName(set), audit.programs[set].load(),
                 audit.guess_same[set].load(), audit.runtime_same[set].load(),
                 audit.reads_same[set].load(), audit.variants_one[set].load(),
                 audit.learned[set].load(), audit.failed[set].load());
    }
    LOG_INFO(Render_Vulkan, "Guess audit{}: guessed stages differ first at: {}",
             at_exit ? " at exit" : "", parts.empty() ? "nothing" : parts);
    if (!GuessAuditReads()) {
        return;
    }
    static constexpr std::array kind_names{"cbuf values", "storage pointers", "texture types",
                                           "texture formats", "viewport", "replace constants",
                                           "stage state"};
    for (size_t set = 0; set < 2; ++set) {
        std::string kinds;
        for (size_t kind = 0; kind < kind_names.size(); ++kind) {
            if (const u64 read = audit.kind_read[set][kind].load(); read != 0) {
                kinds += fmt::format("{}{} {} of {}", kinds.empty() ? "" : ", ",
                                     kind_names[kind], audit.kind_needed[set][kind].load(), read);
            }
        }
        LOG_INFO(Render_Vulkan,
                 "Guess audit reads{}: {} programs whose SPIR-V changes without the kind, of "
                 "those reading it: {}",
                 at_exit ? " at exit" : "", SetName(set), kinds.empty() ? "none" : kinds);
    }
    std::string words;
    size_t word_count{};
    {
        std::scoped_lock lock{mutex};
        std::vector<std::pair<u64, u64>> sorted(guess_audit_words.begin(),
                                                guess_audit_words.end());
        std::ranges::sort(sorted, std::greater{}, &std::pair<u64, u64>::second);
        word_count = sorted.size();
        for (size_t index = 0; index < std::min<size_t>(sorted.size(), 24); ++index) {
            const auto [key, count] = sorted[index];
            words += fmt::format("{}{}:{:#x} {}", words.empty() ? "" : ", ",
                                 static_cast<u32>(key >> 32) & 0xFF, static_cast<u32>(key),
                                 count);
        }
    }
    LOG_INFO(Render_Vulkan,
             "Guess audit words{}: fragment {} programs probed word by word, {} words dropped, {} "
             "needed, {} programs with no single needed word; {} distinct needed words, most "
             "common (bank:offset programs): {}",
             at_exit ? " at exit" : "", audit.cbuf_probed.load(), audit.cbuf_words.load(),
             audit.cbuf_needed.load(), audit.cbuf_none_alone.load(), word_count,
             words.empty() ? "none" : words);
}

void FileStages::NoteRuntimeKey(u64 native_key) {
    if (native_key == 0) {
        return;
    }
    std::scoped_lock lock{mutex};
    const auto it = entry_by_key.find(native_key);
    if (it == entry_by_key.end()) {
        return;
    }
    const u32 archive = entries[it->second].archive;
    if (archive >= archive_touched.size() || archive_touched[archive]) {
        return;
    }
    archive_touched[archive] = true;
    for (const u32 index : archive_entries[archive]) {
        if (entry_state[index] == 0) {
            entry_state[index] = 1;
            first.push_back(index);
        }
    }
}

void FileStages::NoteDemand() noexcept {
    demand_ticks.store(NowTicks(), std::memory_order_relaxed);
}

bool FileStages::KnownHash(u64 standalone_hash) {
    std::scoped_lock lock{mutex};
    return built_hashes.contains(standalone_hash);
}

FileStages::HeapCensus FileStages::ApproxHeapCensus() {
    HeapCensus census;
    {
        std::scoped_lock lock{mutex};
        census.kept_stages = kept_stages.size();
        for (const auto& [key, kept] : kept_stages) {
            census.kept_spirv_bytes += sizeof(KeptStage) + kept->spirv.capacity() +
                                       (kept->info ? sizeof(Shader::Info) : 0);
        }
        u64 tables = (entries.capacity() + other_entries.capacity()) * sizeof(Entry) +
                     entry_state.capacity() +
                     (entry_by_key.size() + other_by_key.size()) *
                         sizeof(std::pair<const u64, u32>) +
                     archive_entries.capacity() * sizeof(std::vector<u32>) +
                     (used_keys.size() + built_hashes.size() + recorded_pipelines.size() +
                      wanted_stages.size() + wanted_programs.size() + new_variant_stages.size() +
                      known_stage_hashes.size()) *
                         sizeof(u64) +
                     used_order.capacity() * sizeof(u64) +
                     built.size() * sizeof(std::pair<const u64, Built>) +
                     draw_fields.size() * sizeof(std::pair<const u64, StageFields>) +
                     draw_digests.size() * sizeof(std::pair<const u64, StageDigest>) +
                     draw_infos.size() * sizeof(std::pair<const u64, DrawInfo>) +
                     draw_variants.size() * sizeof(std::pair<const u64, u64>);
        for (const std::vector<u32>& archive : archive_entries) {
            tables += archive.capacity() * sizeof(u32);
        }
        for (const auto& [key, stage] : built) {
            tables += (stage.hashes.capacity() + stage.variants.capacity()) * sizeof(u64);
        }
        for (const Learned& state : learned) {
            tables += state.configurations.size() *
                          sizeof(std::pair<const std::array<u8, 16>,
                                           std::pair<u64, Shader::RuntimeInfo>>) +
                      state.texture_bounds.size() * sizeof(std::pair<const u32, u64>);
        }
        census.tables_bytes = tables;
        census.built = built.size();
    }
    census.answers_bytes =
        answers.ApproxHeapBytes(census.answer_programs, census.answer_variants);
    census.records_bytes = records.ApproxHeapBytes(census.records);
    return census;
}

void FileStages::RecordDrawLibrary(size_t set, u64 native_key, u64 standalone_hash,
                                   std::chrono::steady_clock::duration elapsed) {
    const u64 ns = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    std::optional<std::vector<u64>> table_miss;
    bool guess_miss{};
    u64 draw_variant{};
    {
        std::scoped_lock lock{mutex};
        const u64 key = SetKey(set, native_key);
        const auto found = built.find(key);
        if (const auto variant = draw_variants.find(key); variant != draw_variants.end()) {
            draw_variant = variant->second;
        }
        const bool in_files = native_key != 0 && entry_by_key.contains(native_key);
        if (in_files && used_keys.insert(key)) {
            used_order.push_back(key);
            used_dirty = true;
        }
        if (!in_files) {
            ++draw_not_in_files;
            draw_other_ns += ns;
        } else if (found == built.end()) {
            ++draw_not_built;
            draw_not_built_ns += ns;
            const auto fields = draw_fields.find(key);
            built.insert_or_assign(
                key, Built{.hashes = {standalone_hash},
                           .fields = fields != draw_fields.end() ? fields->second : StageFields{}});
            built_hashes.insert(standalone_hash);
            built_dirty = true;
        } else if (!found->second.from_files) {
            ++draw_again;
            draw_other_ns += ns;
        } else if (found->second.Matches(standalone_hash)) {
            ++draw_from_files;
            if (!found->second.from_answers) {
                ++draw_from_guessed;
            }
            draw_from_files_ns += ns;
        } else {
            ++draw_differs;
            draw_other_ns += ns;
            if (found->second.from_answers) {
                table_miss = found->second.variants;
            } else {
                guess_miss = true;
                if (differs_queued < MaxDiffersExplained) {
                    ++differs_queued;
                    const auto fields = draw_fields.find(key);
                    differs.push_back(Differ{
                        .set = static_cast<u8>(set),
                        .native_key = native_key,
                        .built_hash = found->second.hashes.front(),
                        .draw_hash = standalone_hash,
                        .fields_part = fields != draw_fields.end()
                                           ? found->second.fields.DiffersAt(fields->second)
                                           : nullptr,
                    });
                }
            }
        }
    }
    if (table_miss) {
        answers.NoteTableMiss(set, native_key, *table_miss, draw_variant);
    } else if (guess_miss) {
        answers.NoteGuessCorrected(set, native_key);
    }
}

// Rebuilds a missed stage the way the files' build did before the game started (the defaults,
// BeforeStartTextureBank), without compiling, and compares what it was translated with to the
// draw's.
void FileStages::ExplainDiffers(std::stop_token stop) {
    std::deque<Differ> work;
    {
        std::scoped_lock lock{mutex};
        work.swap(differs);
    }
    if (work.empty()) {
        return;
    }
    std::ifstream file(stage_path, std::ios::binary);
    std::vector<u8> packed;
    for (const Differ& differ : work) {
        if (stop.stop_requested() || stopping.load(std::memory_order_relaxed)) {
            return;
        }
        Entry entry;
        std::optional<StageDigest> draw;
        std::optional<DrawInfo> draw_info;
        {
            std::scoped_lock lock{mutex};
            const auto index = entry_by_key.find(differ.native_key);
            if (index == entry_by_key.end()) {
                continue;
            }
            entry = entries[index->second];
            const u64 key = SetKey(differ.set, differ.native_key);
            if (const auto found = draw_digests.find(key); found != draw_digests.end()) {
                draw = found->second;
            }
            if (const auto found = draw_infos.find(key); found != draw_infos.end()) {
                draw_info = found->second;
            }
        }
        std::string cause;
        std::string detail;
        packed.resize(entry.packed_size);
        if (!file.seekg(static_cast<std::streamoff>(entry.offset)) ||
            !file.read(reinterpret_cast<char*>(packed.data()),
                       static_cast<std::streamsize>(packed.size()))) {
            file.clear();
            cause = "stage file unreadable";
        } else {
            const std::vector<u8> program = Common::Compression::DecompressDataZSTD(packed);
            const Shader::Stage stage =
                entry.set == 0 ? Shader::Stage::VertexB : Shader::Stage::Fragment;
            Shader::RuntimeInfo info{};
            SplitStages::Normalize(info, stage);
            info.convert_depth_mode = entry.set == 0;
            std::string reason;
            const auto result = build(BuildInput{.entry = &entry,
                                                 .program = program,
                                                 .runtime_info = &info,
                                                 .texture_bound = BeforeStartTextureBank,
                                                 .known = [](u64) { return true; },
                                                 .audit = true},
                                      reason);
            if (!result) {
                cause = "rebuild failed: " + reason;
            } else if (result->standalone_hash != differ.built_hash) {
                cause = "built with other state than the defaults";
            } else if (!draw_info) {
                cause = fmt::format("fields: {}; translated: {}; no draw info",
                                    differ.fields_part ? differ.fields_part : "no draw seen",
                                    draw ? result->digest.DiffersAt(*draw) : "no draw seen");
            } else {
                // Rebuilt with the draw's bank alone, its runtime info alone, then both: the
                // first match names the cause; none puts it in what the files' translation reads.
                const u32 draw_bank = draw_info->texture_bound.value_or(BeforeStartTextureBank);
                const auto matches = [&](const Shader::RuntimeInfo& with, u32 bank,
                                         std::string& failed) {
                    std::string rebuild_reason;
                    const auto again = build(BuildInput{.entry = &entry,
                                                        .program = program,
                                                        .runtime_info = &with,
                                                        .texture_bound = bank,
                                                        .known = [](u64) { return true; }},
                                             rebuild_reason);
                    if (!again && failed.empty()) {
                        failed = rebuild_reason;
                    }
                    return again && again->standalone_hash == differ.draw_hash;
                };
                std::string failed;
                const bool bank_differs = draw_bank != BeforeStartTextureBank;
                const std::string bank_part = fmt::format("texture bank {} vs {}", draw_bank,
                                                          BeforeStartTextureBank);
                if (bank_differs && matches(info, draw_bank, failed)) {
                    cause = bank_part;
                } else if (matches(draw_info->info, BeforeStartTextureBank, failed)) {
                    cause = "runtime info: " +
                            RuntimeDiffers(info, draw_info->info, result->loads, false);
                    detail = RuntimeDiffers(info, draw_info->info, result->loads, true);
                    std::string alone;
                    for (const auto& [name, with] : RuntimeParts(info, draw_info->info)) {
                        if (matches(with, BeforeStartTextureBank, failed)) {
                            alone = name;
                            break;
                        }
                    }
                    detail += alone.empty() ? std::string{"; no part alone"}
                                            : "; " + alone + " alone";
                } else if (bank_differs && matches(draw_info->info, draw_bank, failed)) {
                    cause = "both: " + bank_part + " and runtime info " +
                            RuntimeDiffers(info, draw_info->info, result->loads, false);
                    detail = RuntimeDiffers(info, draw_info->info, result->loads, true);
                } else if (!failed.empty()) {
                    cause = "rebuild with the draw's state failed: " + failed;
                } else {
                    cause = fmt::format("translated unlike the draw; guessed {}",
                                        result->guessed.empty() ? "nothing" : result->guessed);
                    detail = fmt::format(
                        "runtime info {}",
                        RuntimeDiffers(info, draw_info->info, result->loads, true));
                }
            }
        }
        {
            std::scoped_lock lock{mutex};
            ++differ_causes[cause];
            ++differs_explained;
        }
        if (differs_logged.fetch_add(1, std::memory_order_relaxed) < MaxDiffersLogged) {
            LOG_INFO(Render_Vulkan,
                     "Graphics stages: {} {:016x} built from the files differs at draw time: "
                     "{}{}{}",
                     SetName(differ.set), differ.native_key, cause, detail.empty() ? "" : "; ",
                     detail);
        }
    }
}

std::optional<u32> FileStages::NextEntry(bool& from_first) {
    std::scoped_lock lock{mutex};
    from_first = false;
    while (!first.empty()) {
        const u32 index = first.front();
        first.pop_front();
        if (entry_state[index] == 1) {
            entry_state[index] = 2;
            from_first = true;
            first_inflight.fetch_add(1, std::memory_order_acq_rel);
            return index;
        }
    }
    while ((mode != GraphicsPrecacheMode::Answers ||
            (RestBeforeStart() && before_start.load(std::memory_order_relaxed))) &&
           next_rest < entries.size()) {
        const u32 index = static_cast<u32>(next_rest++);
        if (entry_state[index] == 0) {
            entry_state[index] = 2;
            return index;
        }
    }
    return std::nullopt;
}

bool FileStages::Pace(std::stop_token stop) {
    // Log only: when the first worker is held by the thermal status or by free memory, and when
    // the last one goes on.
    struct Hold {
        FileStages& stages;
        bool held{};
        void Begin(int thermal, std::optional<u64> available_mib) {
            if (held) {
                return;
            }
            held = true;
            if (stages.paced_workers.fetch_add(1, std::memory_order_acq_rel) == 0) {
                stages.pace_hold_begin.store(NowTicks(), std::memory_order_relaxed);
                LOG_INFO(Render_Vulkan,
                         "Graphics stages from the files: workers held, {}{}",
                         thermal >= 5 ? fmt::format("thermal status {}", thermal)
                                      : std::string{"free memory under the floor"},
                         available_mib ? fmt::format(", MemAvailable {} MiB", *available_mib)
                                       : std::string{});
            }
        }
        ~Hold() {
            if (!held || stages.paced_workers.fetch_sub(1, std::memory_order_acq_rel) != 1) {
                return;
            }
            const auto ticks = std::chrono::steady_clock::duration{
                NowTicks() - stages.pace_hold_begin.load(std::memory_order_relaxed)};
            const u64 ms = static_cast<u64>(
                std::chrono::duration_cast<std::chrono::milliseconds>(ticks).count());
            const u64 total = stages.pace_hold_total_ms.fetch_add(ms) + ms;
            LOG_INFO(Render_Vulkan,
                     "Graphics stages from the files: workers go on after {:.1f} s held ({:.1f} s "
                     "held in all)",
                     static_cast<double>(ms) / 1000.0, static_cast<double>(total) / 1000.0);
        }
    } hold{*this};
    for (;;) {
        if (stop.stop_requested() || stopping.load(std::memory_order_relaxed)) {
            return false;
        }
        const int thermal = TestHold() ? 5 : ThermalStatus();
        bool wait = thermal >= 5;
        if (!before_start.load(std::memory_order_relaxed)) {
            const s64 quiet = std::chrono::steady_clock::duration{DemandQuiet}.count();
            wait |= NowTicks() - demand_ticks.load(std::memory_order_relaxed) < quiet;
        }
        bool memory_wait = false;
        std::optional<u64> available_mib;
        if (const auto available = DriverBuildGate::ReadRecentMemAvailableBytes();
            available && (*available >> 20) < MinAvailableMiB) {
            wait = true;
            memory_wait = true;
            available_mib = *available >> 20;
        }
        if (!wait) {
            return thermal < 4 || SleepFor(stop, stopping, std::chrono::milliseconds{1000});
        }
        if (thermal >= 5 || memory_wait) {
            hold.Begin(thermal, available_mib);
        }
        const u64 sleep_ms = thermal >= 5 ? 5000 : 200;
        if (!SleepFor(stop, stopping, std::chrono::milliseconds{sleep_ms})) {
            return false;
        }
    }
}

void FileStages::Worker(std::stop_token stop, size_t index) {
    struct Done {
        std::atomic<size_t>& count;
        ~Done() {
            count.fetch_sub(1, std::memory_order_acq_rel);
        }
    } done{active_workers};
    setpriority(PRIO_PROCESS, 0, 19);
    Common::SetCurrentThreadName(fmt::format("FileStages{}", index).c_str());
    // The stages are emitted with the state most draws use, so wait for draws to show it.
    while (!before_start.load(std::memory_order_relaxed)) {
        {
            std::scoped_lock lock{mutex};
            const u64 observed = learned[0].observed + learned[1].observed;
            if (observed >= ObservedBeforeBuilding ||
                (std::chrono::steady_clock::now() - start_time >= LearnTimeout &&
                 learned[0].observed != 0 && learned[1].observed != 0)) {
                break;
            }
        }
        if (!SleepFor(stop, stopping, std::chrono::milliseconds{500})) {
            return;
        }
    }
    std::ifstream file(stage_path, std::ios::binary);
    std::vector<u8> packed;
    auto last_save = std::chrono::steady_clock::now();
    while (Pace(stop)) {
        bool from_first{};
        const auto next = NextEntry(from_first);
        if (!next) {
            break;
        }
        struct FirstDone {
            std::atomic<size_t>& inflight;
            bool active;
            ~FirstDone() {
                if (active) {
                    inflight.fetch_sub(1, std::memory_order_acq_rel);
                }
            }
        } first_done{first_inflight, from_first};
        const Entry& entry = entries[*next];
        std::string reason;
        std::optional<BuildResult> result;
        Built built_entry;
        packed.resize(entry.packed_size);
        const auto variants = answers.VariantsFor(entry.set, entry.native_key);
        const auto timed_build = [&](const BuildInput& input) {
            const auto begin = std::chrono::steady_clock::now();
            auto built_result = build(input, reason);
            const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                std::chrono::steady_clock::now() - begin)
                                                .count());
            if (built_result && built_result->compiled) {
                ++files_built;
                files_ns += ns;
                u64 longest = files_longest_ns.load(std::memory_order_relaxed);
                while (ns > longest && !files_longest_ns.compare_exchange_weak(longest, ns)) {
                }
            } else if (built_result) {
                ++files_present;
            }
            return built_result;
        };
        if (!file.seekg(static_cast<std::streamoff>(entry.offset)) ||
            !file.read(reinterpret_cast<char*>(packed.data()),
                       static_cast<std::streamsize>(packed.size()))) {
            file.clear();
            reason = "unreadable";
        } else if (!variants.empty()) {
            const std::vector<u8> program = Common::Compression::DecompressDataZSTD(packed);
            if (program.size() != entry.raw_size) {
                reason = "damaged";
            } else {
                // One stage per variant, most draws first; a draw uses one only when its own
                // translation gives the same SPIR-V.
                for (const TranslationAnswers::Variant& variant : variants) {
                    const u64 stage_key = StageKey(entry.set, entry.native_key, variant.hash);
                    const bool keep = wanted_stages.contains(stage_key);
                    auto variant_result = timed_build(BuildInput{
                        .entry = &entry,
                        .program = program,
                        .runtime_info = &variant.info,
                        .texture_bound = variant.texture_bank,
                        .known = [this](u64 hash) { return KnownHash(hash); },
                        .audit = true,
                        .reads = variant.reads,
                        .keep = keep});
                    if (!variant_result) {
                        continue;
                    }
                    if (keep && variant_result->info) {
                        const std::vector<u32> spirv = std::move(variant_result->spirv);
                        auto kept = std::make_shared<KeptStage>(KeptStage{
                            .spirv = Common::Compression::CompressDataZSTD(
                                reinterpret_cast<const u8*>(spirv.data()),
                                spirv.size() * sizeof(u32), 1),
                            .info = std::move(variant_result->info),
                            .standalone_hash = variant_result->standalone_hash,
                            .set_layout_hash = variant_result->set_layout_hash,
                        });
                        std::scoped_lock lock{mutex};
                        kept_stages.insert_or_assign(stage_key, std::move(kept));
                    }
                    ++files_variants;
                    if (variant_result->guessed_reads != 0) {
                        answers.NoteMissingReads(entry.set, entry.native_key, variant.hash,
                                                 variant.origin, variant_result->guessed_kinds);
                    }
                    if (!result) {
                        result = variant_result;
                    }
                    if (!built_entry.Matches(variant_result->standalone_hash)) {
                        built_entry.hashes.push_back(variant_result->standalone_hash);
                        built_entry.variants.push_back(variant.hash);
                    }
                }
                if (result) {
                    ++files_from_answers;
                    built_entry.from_answers = true;
                    if (GuessAuditEnabled()) {
                        AuditGuess(entry, program, variants.front(), *result,
                                   built_entry.hashes);
                    }
                }
            }
        } else {
            const std::vector<u8> program = Common::Compression::DecompressDataZSTD(packed);
            Shader::RuntimeInfo info{};
            u32 texture_bound{BeforeStartTextureBank};
            if (program.size() != entry.raw_size) {
                reason = "damaged";
            } else if (!GuessFor(entry.set, info, texture_bound) && !before_start) {
                reason = "no draw seen";
            } else {
                if (learned[entry.set].observed == 0) {
                    SplitStages::Normalize(info, entry.set == 0 ? Shader::Stage::VertexB
                                                                : Shader::Stage::Fragment);
                    info.convert_depth_mode = entry.set == 0;
                }
                result = timed_build(BuildInput{
                    .entry = &entry,
                    .program = program,
                    .runtime_info = &info,
                    .texture_bound = texture_bound,
                    .known = [this](u64 hash) { return KnownHash(hash); }});
                if (result) {
                    ++files_guessed;
                    built_entry.hashes.push_back(result->standalone_hash);
                }
            }
        }
        if (!result) {
            ++files_skipped;
            if (skips_logged.fetch_add(1, std::memory_order_relaxed) < MaxSkipsLogged) {
                LOG_INFO(Render_Vulkan, "Graphics stages: {} {:016x} not built from the files: {}",
                         SetName(entry.set), entry.native_key, reason);
            }
            continue;
        }
        built_entry.fields = result->fields;
        built_entry.from_files = true;
        {
            std::scoped_lock lock{mutex};
            for (const u64 hash : built_entry.hashes) {
                built_hashes.insert(hash);
            }
            built.insert_or_assign(SetKey(entry.set, entry.native_key), std::move(built_entry));
            built_dirty = true;
        }
        if (index == 0 && std::chrono::steady_clock::now() - last_save >= SaveInterval) {
            last_save = std::chrono::steady_clock::now();
            SaveBuilt();
            SaveUsed();
        }
    }
}

void FileStages::Reporter(std::stop_token stop) {
    Common::SetCurrentThreadName("FileStagesReport");
    auto last_save = std::chrono::steady_clock::now();
    // DUFOLIUM_TABLES_SAVE_AT_PAUSE=0 turns the save at a pause off (default on): the tables
    // then reach storage at the minute's save and at exit only.
    const bool save_at_pause = [] {
        const char* const value = std::getenv("DUFOLIUM_TABLES_SAVE_AT_PAUSE");
        const bool on = value == nullptr || std::strcmp(value, "0") != 0;
        LOG_INFO(Render_Vulkan,
                 "Tables saved at a pause: {} (DUFOLIUM_TABLES_SAVE_AT_PAUSE{}; they are also "
                 "saved every {} s when something is new, and at exit)",
                 on ? "on" : "off", value == nullptr ? " unset" : fmt::format("={}", value),
                 std::chrono::duration_cast<std::chrono::seconds>(SaveInterval).count());
        return on;
    }();
    u32 pauses_seen = Common::TableFlush::Requests();
    const auto save_all = [this] {
        SaveBuilt();
        SaveUsed();
        answers.Save(false);
        SaveRecords();
    };
    for (;;) {
        // As SleepFor, and a pause ends the wait.
        bool paused{};
        const auto end = std::chrono::steady_clock::now() + ReportInterval;
        while (std::chrono::steady_clock::now() < end) {
            if (stop.stop_requested() || stopping.load(std::memory_order_relaxed)) {
                return;
            }
            if (save_at_pause && Common::TableFlush::Requests() != pauses_seen) {
                paused = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds{50});
        }
        if (stop.stop_requested() || stopping.load(std::memory_order_relaxed)) {
            return;
        }
        if (paused) {
            pauses_seen = Common::TableFlush::Requests();
            const auto begin = std::chrono::steady_clock::now();
            save_all();
            last_save = std::chrono::steady_clock::now();
            LOG_INFO(Render_Vulkan,
                     "Tables saved at a pause: what was new in the answers table, the pipeline "
                     "records and the built and used lists; {} ms",
                     std::chrono::duration_cast<std::chrono::milliseconds>(last_save - begin)
                         .count());
            continue;
        }
        ExplainDiffers(stop);
        Report(false);
        if (std::chrono::steady_clock::now() - last_save >= SaveInterval) {
            last_save = std::chrono::steady_clock::now();
            save_all();
        }
        records.PackIfDue();
    }
}

// Before the game starts no draw has shown its state, so those stages use RuntimeInfo's defaults.
void FileStages::CompareDefaults() {
    std::scoped_lock lock{mutex};
    for (size_t set = 0; set < learned.size(); ++set) {
        const Learned& state = learned[set];
        if (defaults_compared[set] || state.observed < ObservedBeforeBuilding) {
            continue;
        }
        defaults_compared[set] = true;
        const auto best = std::ranges::max_element(
            state.configurations, {}, [](const auto& entry) { return entry.second.first; });
        Shader::RuntimeInfo defaults{};
        SplitStages::Normalize(defaults,
                               set == 0 ? Shader::Stage::VertexB : Shader::Stage::Fragment);
        if (set == 0) {
            defaults.convert_depth_mode = true;
        }
        const StageFields draws = StageFields::From(best->second.second, set, {});
        const StageFields assumed = StageFields::From(defaults, set, {});
        std::string attributes;
        if (set == 0) {
            for (size_t index = 0; index < state.attribute_counts.size(); ++index) {
                const auto& counts = state.attribute_counts[index];
                const auto most = std::ranges::max_element(counts);
                if (*most != 0 && most != counts.begin()) {
                    attributes += fmt::format(" {}:{}", index, most - counts.begin());
                }
            }
        }
        const char* const part = assumed.DiffersAt(draws);
        LOG_INFO(Render_Vulkan,
                 "Graphics stages: {} draws' most common state ({} of {}) {} the defaults built "
                 "before start{}; attribute types not float:{}",
                 SetName(set), best->second.first, state.observed,
                 std::strcmp(part, "program") == 0 ? "matches" : "differs from",
                 std::strcmp(part, "program") == 0 ? "" : fmt::format(" in {}", part),
                 attributes.empty() ? " none" : attributes);
    }
}

void FileStages::Report(bool at_exit) {
    CompareDefaults();
    if (GuessAuditEnabled()) {
        ReportGuessAudit(at_exit);
    }
    if (const u64 variants_sum = variants_new + variants_matched + variants_compiled;
        at_exit || variants_sum != last_variants_sum) {
        last_variants_sum = variants_sum;
        size_t waiting{};
        {
            std::scoped_lock lock{mutex};
            waiting = new_variant_stages.size();
        }
        LOG_INFO(Render_Vulkan,
                 "Answers variants in play{}: {} new, {} matched a stage built before, {} "
                 "compiled, {} not recorded yet",
                 at_exit ? " at exit" : "", variants_new.load(), variants_matched.load(),
                 variants_compiled.load(), waiting);
    }
    const u64 sum = files_built + files_present + files_skipped + draw_from_files +
                    draw_not_built + draw_again + draw_differs + draw_not_in_files;
    if (!at_exit && sum == last_report_sum) {
        return;
    }
    last_report_sum = sum;
    size_t left{};
    size_t first_left{};
    {
        std::scoped_lock lock{mutex};
        left = static_cast<size_t>(
            std::ranges::count_if(entry_state, [](u8 state) { return state != 2; }));
        first_left = static_cast<size_t>(
            std::ranges::count(entry_state, u8{1}));
    }
    const u64 others = draw_again + draw_differs + draw_not_in_files;
    const auto each = [](u64 ns, u64 count) {
        return count == 0 ? 0.0 : Milliseconds(ns) / static_cast<double>(count);
    };
    LOG_INFO(Render_Vulkan,
             "Graphics stages from the files{}: {} built ({:.0f} ms in the driver, longest "
             "{:.0f} ms), {} already built, {} skipped, {} left ({} first); draws built {} "
             "stage libraries from the files ({:.1f} ms each), {} not built yet ({:.1f} ms "
             "each), {} again, {} key differs, {} not in the files ({:.1f} ms each)",
             at_exit ? " at exit" : "", files_built.load(), Milliseconds(files_ns),
             Milliseconds(files_longest_ns), files_present.load(), files_skipped.load(), left,
             first_left, draw_from_files.load(), each(draw_from_files_ns, draw_from_files),
             draw_not_built.load(), each(draw_not_built_ns, draw_not_built), draw_again.load(),
             draw_differs.load(), draw_not_in_files.load(), each(draw_other_ns, others));
    LOG_INFO(Render_Vulkan,
             "Graphics stages{}: file builds from answers {} ({} variant stages), guessed {}; "
             "draws used {} stage libraries built from guesses",
             at_exit ? " at exit" : "", files_from_answers.load(), files_variants.load(),
             files_guessed.load(), draw_from_guessed.load());
    LOG_INFO(Render_Vulkan, "{}{}", answers.Summary(), at_exit ? " (at exit)" : "");
    LOG_INFO(Render_Vulkan, "{}, not recorded (a stage without an answers variant) {}{}",
             records.Summary(), records_unrecordable.load(), at_exit ? " (at exit)" : "");
    std::string causes;
    u64 explained{};
    {
        std::scoped_lock lock{mutex};
        explained = differs_explained;
        std::vector<std::pair<u64, std::string>> sorted;
        for (const auto& [cause, count] : differ_causes) {
            sorted.emplace_back(count, cause);
        }
        std::ranges::sort(sorted, std::greater{});
        for (size_t index = 0; index < sorted.size() && index < 12; ++index) {
            causes += fmt::format(" [{}] {};", sorted[index].first, sorted[index].second);
        }
    }
    if (explained != 0 || split_uncovered != 0) {
        LOG_INFO(Render_Vulkan,
                 "Graphics stages{}: {} draws used a full pipeline for generics their vertex "
                 "stage doesn't write; key differs explained {}:{}",
                 at_exit ? " at exit" : "", split_uncovered.load(), explained,
                 causes.empty() ? " none" : causes);
    }
    std::scoped_lock lock{fmz_mutex};
    LOG_INFO(Render_Vulkan, "Graphics stages{}: FMZ multiplies: {} in {} programs",
             at_exit ? " at exit" : "", fmz_multiplies, fmz_programs.size());
}

void NoteFmzMultiplies(u64 program_hash, u32 count) {
    if (count == 0) {
        return;
    }
    std::scoped_lock lock{fmz_mutex};
    if (!fmz_programs.insert(program_hash).second) {
        return;
    }
    fmz_multiplies += count;
    LOG_INFO(Render_Vulkan, "FMZ multiplies: program {:016x} has {}", program_hash, count);
}

} // namespace Vulkan
