// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include "common/switch_use.h"
#include "common/title_key.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iterator>
#include <functional>
#include <limits>
#include <string_view>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <unordered_map>

#if defined(__ANDROID__)
#include <malloc.h>
#endif
#include <unordered_set>
#include <vector>
#include <bit>
#include <numeric>
#include <random>
#include "common/cityhash.h"
#include "common/hitch_meter.h"
#include "common/title_defaults.h"
#include "common/memory_detect.h"
#include "common/memory_holders_meter.h"
#include "common/profile_dir.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/nx2_profile.h"
#include "video_core/texture_cache/host_memory_limit.h"
#include "common/scm_rev.h"
#include "common/settings.h"
#include "common/scope_exit.h"
#include "common/zstd_compression.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/thread.h"
#include "common/thread_worker.h"
#include "common/title_path_log.h"
#include "core/core.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/program_header.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_perf.h"
#include "video_core/pipeline_cache_files.h"
#include "video_core/renderer_vulkan/async_draw_policy.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/mesh_fallback_limits.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/pipeline_shader_emission.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/renderer_vulkan/vertex_repack.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_cooperative_hmma_test.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_indirect_readback.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache_records.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_cache.h"
#include "video_core/shader_environment.h"
#include "video_core/shader_notify.h"
#include "video_core/shader_warm/shader_warm_builder.h"
#include "video_core/shader_warm/warm_records.h"
#include "video_core/surface.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/gpu_logging/gpu_logging.h"

#include "../../android/app/src/main/jni/android_settings.h"

namespace Vulkan {

namespace {

/// DUFOLIUM_SPIRV_SHAPE=1 (log only, restart, shader): one line per compute program with the
/// shape of its SPIR-V, to see what makes a driver compile slow (loops, branches, big private or
/// function-local arrays the compiler may spill, barriers, atomics, subgroup ops, local size).
/// Counts only: nothing of the program is written out.
void LogSpirvShape(u64 hash, std::span<const u32> code) {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_SPIRV_SHAPE");
        return value != nullptr && value[0] == '1';
    }();
    if (!on || code.size() < 5) {
        return;
    }
    std::unordered_map<u32, u32> constants;        // id -> 32-bit value
    std::unordered_map<u32, u32> array_lengths;    // array type id -> length
    std::unordered_map<u32, std::pair<u32, u32>> pointers; // pointer type id -> storage, pointee
    struct Var {
        u32 type;
        u32 storage;
    };
    std::vector<Var> variables;
    u32 instructions = 0, functions = 0, loops = 0, selections = 0, conditionals = 0,
        switches = 0, phis = 0, barriers = 0, atomics = 0, subgroup = 0, images = 0, calls = 0;
    u32 local_size[3]{};
    for (size_t at = 5; at < code.size();) {
        const u32 count = code[at] >> 16;
        const u32 op = code[at] & 0xffff;
        if (count == 0 || at + count > code.size()) {
            break;
        }
        const u32* const w = &code[at];
        ++instructions;
        switch (op) {
        case 16: // OpExecutionMode
            if (count >= 6 && w[2] == 17) { // LocalSize
                local_size[0] = w[3];
                local_size[1] = w[4];
                local_size[2] = w[5];
            }
            break;
        case 28: // OpTypeArray
            if (count >= 4) {
                array_lengths[w[1]] = w[3];
            }
            break;
        case 32: // OpTypePointer
            if (count >= 4) {
                pointers[w[1]] = {w[2], w[3]};
            }
            break;
        case 43: // OpConstant
            if (count >= 4) {
                constants[w[2]] = w[3];
            }
            break;
        case 54: ++functions; break;
        case 57: ++calls; break;
        case 59: // OpVariable
            if (count >= 4) {
                variables.push_back({w[1], w[3]});
            }
            break;
        case 224: case 225: ++barriers; break;
        case 245: ++phis; break;
        case 246: ++loops; break;
        case 247: ++selections; break;
        case 250: ++conditionals; break;
        case 251: ++switches; break;
        default:
            if (op >= 227 && op <= 242) {
                ++atomics;
            } else if (op >= 333 && op <= 366) {
                ++subgroup;
            } else if (op >= 87 && op <= 107) {
                ++images;
            }
            break;
        }
        at += count;
    }
    // Arrays in Function (7), Private (6) and Workgroup (4) storage: count and largest length.
    u32 local_arrays = 0, local_max = 0, shared_arrays = 0, shared_max = 0;
    for (const Var& var : variables) {
        const auto pointer = pointers.find(var.type);
        if (pointer == pointers.end()) {
            continue;
        }
        const auto array = array_lengths.find(pointer->second.second);
        if (array == array_lengths.end()) {
            continue;
        }
        const auto length_it = constants.find(array->second);
        const u32 length = length_it != constants.end() ? length_it->second : 0;
        if (var.storage == 7 || var.storage == 6) {
            ++local_arrays;
            local_max = std::max(local_max, length);
        } else if (var.storage == 4) {
            ++shared_arrays;
            shared_max = std::max(shared_max, length);
        }
    }
    LOG_INFO(Render_Vulkan,
             "SPIR-V shape {:016x}: {} words, {} instructions, {} functions ({} calls), {} loops, "
             "{} selections, {} conditional branches, {} switches, {} phis, {} barriers, "
             "{} atomics, {} subgroup ops, {} image ops, local arrays {} (largest {}), shared "
             "arrays {} (largest {}), local size {}x{}x{}",
             hash, code.size(), instructions, functions, calls, loops, selections, conditionals,
             switches, phis, barriers, atomics, subgroup, images, local_arrays, local_max,
             shared_arrays, shared_max, local_size[0], local_size[1], local_size[2]);
}
/// A driver verified to draw clean with compute taking per-access candidates (PERF-56 off): the
/// driver ID and the exact driverVersion it reports, and the device ID (0 matches any device).
struct CleanComputeRouteDriver {
    VkDriverIdKHR driver_id;
    u32 driver_version;
    u32 device_id;
};

/// Drivers on which PERF-56 is off by default. A version of 0 never matches.
/// Everything not listed keeps PERF-56 on (the safe path).
constexpr std::array<CleanComputeRouteDriver, 1> CleanComputeRouteDrivers{{
    // Turnip 27.0.0-devel (git-c5ef4bdfab), verified clean with PERF-56 off (2026-11-29).
    {VK_DRIVER_ID_MESA_TURNIP, 0x06863063, 0},
}};

/// True when the device's driver is on CleanComputeRouteDrivers. DUFOLIUM_PERF56_ALLOW=<hex
/// driverVersion> adds one Turnip version for a test.
bool DriverSkipsComputeFullRoute(const Device& device) {
    const VkDriverIdKHR id = device.GetDriverID();
    const u32 version = device.GetDriverVersion();
    const u32 device_id = device.GetDeviceID();
    for (const CleanComputeRouteDriver& entry : CleanComputeRouteDrivers) {
        if (entry.driver_version != 0 && entry.driver_id == id &&
            entry.driver_version == version &&
            (entry.device_id == 0 || entry.device_id == device_id)) {
            return true;
        }
    }
    if (const char* const allow = std::getenv("DUFOLIUM_PERF56_ALLOW"); allow != nullptr) {
        char* end{};
        const unsigned long long value = std::strtoull(allow, &end, 16);
        return end != allow && value != 0 && id == VK_DRIVER_ID_MESA_TURNIP &&
               static_cast<u32>(value) == version;
    }
    return false;
}

/// DUFOLIUM_COMPUTE_KEEP_POINTERS (default on; it never fired on the tested route; =0 turns it
/// off): the storage pointer slots a compute program's rebuild
/// found
/// bound (a slot unbound at its first translation that later pointed to memory), by program hash.
/// A first build in a later run keeps them as pointers from the start, so the program is not
/// translated without them and rebuilt. Learned in the answers folder (kept.bin); a shipped
/// builtin-kept.bin is read first. Only cbuf slot keys, nothing from the program's code.
class KeptPointers {
public:
    static constexpr std::array<char, 8> Magic{'D', 'U', 'F', 'K', 'E', 'P', 'T', '1'};
    static constexpr size_t MaxKeys = 256;

    static bool Enabled() {
        static const bool on = [] {
            const char* const value = std::getenv("DUFOLIUM_COMPUTE_KEEP_POINTERS");
            const bool result = value == nullptr || value[0] != '0';
            LOG_INFO(Render_Vulkan, "Compute kept pointers (DUFOLIUM_COMPUTE_KEEP_POINTERS): {}",
                     result ? "on (default)" : "off (=0)");
            return result;
        }();
        return on;
    }

    void Load(const std::filesystem::path& dir_) {
        std::scoped_lock lock{mutex};
        dir = dir_;
        entries.clear();
        const size_t shipped = LoadFile(dir / "builtin-kept.bin");
        const size_t learned = LoadFile(dir / "kept.bin");
        LOG_INFO(Render_Vulkan,
                 "Compute kept pointers (COMPUTE_KEEP_POINTERS): {} programs ({} shipped, {} "
                 "learned entries)",
                 entries.size(), shipped, learned);
    }

    [[nodiscard]] std::vector<u64> Get(u64 program) const {
        std::scoped_lock lock{mutex};
        const auto it = entries.find(program);
        return it != entries.end() ? it->second : std::vector<u64>{};
    }

    /// Merges `keys` into the program's entry and saves when it grew.
    void Learn(u64 program, std::span<const u64> keys) {
        std::vector<u8> bytes;
        std::filesystem::path path;
        {
            std::scoped_lock lock{mutex};
            if (dir.empty() || keys.empty()) {
                return;
            }
            auto& list = entries[program];
            const size_t before = list.size();
            for (const u64 key : keys) {
                if (list.size() < MaxKeys && std::ranges::find(list, key) == list.end()) {
                    list.push_back(key);
                }
            }
            if (list.size() == before) {
                return;
            }
            std::ranges::sort(list);
            LOG_INFO(Render_Vulkan,
                     "Compute kept pointers: program {:016x} keeps {} slots from now on", program,
                     list.size());
            path = dir / "kept.bin";
            const auto put = [&bytes](const auto& value) {
                const auto* data = reinterpret_cast<const u8*>(&value);
                bytes.insert(bytes.end(), data, data + sizeof(value));
            };
            bytes.insert(bytes.end(), Magic.begin(), Magic.end());
            put(static_cast<u32>(entries.size()));
            for (const auto& [key, slots] : entries) {
                put(key);
                put(static_cast<u32>(slots.size()));
                for (const u64 slot : slots) {
                    put(slot);
                }
            }
        }
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        const auto temp = std::filesystem::path{path}.concat(".tmp");
        {
            std::ofstream file(temp, std::ios::binary | std::ios::trunc);
            file.write(reinterpret_cast<const char*>(bytes.data()),
                       static_cast<std::streamsize>(bytes.size()));
            if (!file) {
                return;
            }
        }
        std::filesystem::rename(temp, path, ec);
    }

private:
    size_t LoadFile(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        if (!file) {
            return 0;
        }
        std::array<char, 8> magic{};
        u32 count{};
        if (!file.read(magic.data(), magic.size()) || magic != Magic ||
            !file.read(reinterpret_cast<char*>(&count), sizeof(count))) {
            return 0;
        }
        size_t loaded = 0;
        for (u32 i = 0; i < count; ++i) {
            u64 program{};
            u32 n{};
            if (!file.read(reinterpret_cast<char*>(&program), sizeof(program)) ||
                !file.read(reinterpret_cast<char*>(&n), sizeof(n)) || n > MaxKeys) {
                break;
            }
            std::vector<u64> keys(n);
            if (!file.read(reinterpret_cast<char*>(keys.data()),
                           static_cast<std::streamsize>(n * sizeof(u64)))) {
                break;
            }
            auto& list = entries[program];
            for (const u64 key : keys) {
                if (std::ranges::find(list, key) == list.end()) {
                    list.push_back(key);
                }
            }
            ++loaded;
        }
        return loaded;
    }

    mutable std::mutex mutex;
    std::filesystem::path dir;
    std::unordered_map<u64, std::vector<u64>> entries;
};

KeptPointers& GetKeptPointers() {
    static KeptPointers kept;
    return kept;
}

// DUFOLIUM_PERF_ATTR_TYPE_MASK=1 (restart; on by default for the titles whose row in
// title_defaults.cpp names it, where =0 turns it off): with dynamic vertex input the key holds a
// type (float, signed, unsigned) for each of the 32 vertex attributes, taken from the registers. A
// vertex program declares no input for an attribute it never loads, so the type of such an
// attribute changes nothing in the pipeline, yet gave each combination its own pipeline. The
// types of the attributes a vertex program doesn't load are zeroed in the key, once the program
// was translated or a boot record brought its stage.
struct AttrTypeMasks {
    static bool On() {
        // Resolved at each game start (env, else the title's default, else off); echoed there.
        return Common::TitleDefaults::Get().attr_type_mask;
    }
    static u64 Program(const std::array<u64, 6>& hashes) noexcept {
        return hashes[1] ^ (hashes[0] * 0x9E3779B97F4A7C15ULL);
    }
    /// The key bits to keep for a vertex program that loads `loads`.
    static u64 KeepBits(const Shader::Info& info) noexcept {
        if (info.loads_indexed_attributes || info.loads.Legacy()) {
            return ~u64{0};
        }
        u64 keep{};
        for (size_t index = 0; index < 32; ++index) {
            keep |= info.loads.Generic(index) ? u64{3} << (index * 2) : 0;
        }
        return keep;
    }
    /// A translation or a stored stage of the vertex program. Any thread.
    /// Returns the bits to keep when this call made the program known.
    std::optional<u64> Note(const std::array<u64, 6>& hashes, const Shader::Info& info) {
        const u64 keep = KeepBits(info);
        std::scoped_lock lock{mutex};
        const auto [it, inserted] = keeps.try_emplace(Program(hashes), keep);
        if (inserted) {
            generation.fetch_add(1, std::memory_order_release);
            return keep;
        } else if ((keep & ~it->second) != 0) {
            // It loads an attribute an earlier translation didn't: keep it from now on.
            it->second |= keep;
            late_loads.fetch_add(1, std::memory_order_relaxed);
            generation.fetch_add(1, std::memory_order_release);
        }
        return std::nullopt;
    }
    [[nodiscard]] std::optional<u64> Find(const std::array<u64, 6>& hashes) {
        std::scoped_lock lock{mutex};
        const auto it = keeps.find(Program(hashes));
        return it != keeps.end() ? std::optional<u64>{it->second} : std::nullopt;
    }

    std::mutex mutex;
    std::unordered_map<u64, u64> keeps;
    std::atomic<u64> generation{1};
    std::atomic<u64> late_loads{}; ///< must be 0
    /// Pipelines built under an unmasked key because their vertex program was not known yet;
    /// the program's next draw asks for the masked key and builds it again.
    std::atomic<u64> unmasked_first_builds{};
    std::atomic<u64> boot_merged{};
};
AttrTypeMasks g_attr_type_masks;

// a game's task/mesh pipelines are built for the compute emulation on every device, so
// it draws the same way with and without VK_EXT_mesh_shader. DUFOLIUM_NATIVE_MESH=1 keeps native
// mesh shaders where the driver has them.
// DUFOLIUM_TEST_MESH_COMPUTE_ALL=1 (off by default, read once; restart): on Turnip the same holds
// for every title. The driver's VK_EXT_mesh_shader is itself a compute emulation (a dispatch and
// several waits per draw, 256 vertices and primitives at most, the whole pass forced to direct
// rendering, a 64 MiB ring), so the switch uses our own path there too.
bool ForceMeshEmulation(const Device& device) {
    static constexpr Common::TitleKey TargetTitleId{0x17ab3805a57ee2e5ULL};
    static const bool native_mesh = std::getenv("DUFOLIUM_NATIVE_MESH") != nullptr;
    if (!native_mesh && Settings::GetCurrentProgramID() == TargetTitleId) {
        DUFOLIUM_TITLE_PATH_ENGAGED("mesh emulation");
        return true;
    }
    static const bool compute_all = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_MESH_COMPUTE_ALL");
        const bool on = value != nullptr && value[0] == '1';
        if (value != nullptr) {
            LOG_INFO(Render_Vulkan,
                     "Mesh compute all: {} (DUFOLIUM_TEST_MESH_COMPUTE_ALL={}), task/mesh draws "
                     "of every title use our compute path on Turnip",
                     on ? "on" : "off", value);
        }
        return on;
    }();
    return !native_mesh && compute_all && device.GetDriverID() == VK_DRIVER_ID_MESA_TURNIP;
}

using Shader::Backend::SPIRV::EmitSPIRV;
using Shader::Maxwell::ConvertLegacyToGeneric;
using Shader::Maxwell::GenerateGeometryPassthrough;
using Shader::Maxwell::MergeDualVertexPrograms;
using Shader::Maxwell::TranslateProgram;
using VideoCommon::ComputeEnvironment;
using VideoCommon::FileEnvironment;
using VideoCommon::GenericEnvironment;
using VideoCommon::GuessMissing;
using VideoCommon::GraphicsEnvironment;

constexpr u32 BASE_CACHE_VERSION = VideoCommon::VulkanPipelineCacheVersion;
constexpr size_t VULKAN_CACHE_FLUSH_PIPELINES = 128;
constexpr size_t VULKAN_CACHE_FLUSH_MIN_SECONDS = 30;
constexpr auto& VULKAN_CACHE_MAGIC_NUMBER = VideoCommon::VulkanDriverPipelineCacheMagic;
std::atomic_size_t g_driver_pipeline_cache_size{};

std::optional<bool> GlobalMemorySelectOverride() {
    const char* value = std::getenv("DUFOLIUM_GMEM_SELECT");
    if (value == nullptr) {
        return std::nullopt;
    }
    if (value[0] == '0') {
        return false;
    }
    if (value[0] == '1') {
        return true;
    }
    return std::nullopt;
}

/// DUFOLIUM_HANDLE_TABLE_ARRAYS=1 (default off): bindless handles read from a table at a
/// per-invocation index (clustered-light shadow maps) bind the table's first 64 entries as a
/// descriptor array the shader indexes, instead of the constant buffer word behind the table.
/// Logged once.
/// Set while a boot worker translates a cached graphics record: CreateGraphicsPipeline drops one
/// that binds a pointer word its capture saw unmapped (Shader::Info::binds_unmapped_pointer_word)
/// before it constructs the pipeline, and sets the flag.
thread_local bool* t_dropped_unmapped_pointer_word{};

bool HandleTableArraysRequested() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_HANDLE_TABLE_ARRAYS");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan, "Bindless handle tables as descriptor arrays: {}",
                 enabled ? "requested (DUFOLIUM_HANDLE_TABLE_ARRAYS=1)" : "off (default)");
        return enabled;
    }();
    return on;
}

u32 CacheVersionForRoutingMode(bool select_global_memory_buffer) {
    return BASE_CACHE_VERSION + (select_global_memory_buffer ? 1000u : 0u);
}

/// The precached pipelines list: its stamp holds the cache version, so a PERF mode (a cache version
/// of its own) keeps a list of its own instead of overwriting the one without it (PERF-19b).
std::filesystem::path PrecachedPipelinesFile(u64 title_id, u32 version, u32 base_version) {
    auto path = VideoCommon::ShaderWarm::PrecachedPipelinesPath(title_id);
    if (version != base_version) {
        path.replace_extension(fmt::format("v{}.bin", version));
    }
    return path;
}

template <typename Container>
auto MakeSpan(Container& container) {
    return std::span(container.data(), container.size());
}

Shader::OutputTopology MaxwellToOutputTopology(Maxwell::PrimitiveTopology topology) {
    switch (topology) {
    case Maxwell::PrimitiveTopology::Points:
        return Shader::OutputTopology::PointList;
    case Maxwell::PrimitiveTopology::LineStrip:
        return Shader::OutputTopology::LineStrip;
    default:
        return Shader::OutputTopology::TriangleStrip;
    }
}

Shader::CompareFunction MaxwellToCompareFunction(Maxwell::ComparisonOp comparison) {
    switch (comparison) {
    case Maxwell::ComparisonOp::Never_D3D:
    case Maxwell::ComparisonOp::Never_GL:
        return Shader::CompareFunction::Never;
    case Maxwell::ComparisonOp::Less_D3D:
    case Maxwell::ComparisonOp::Less_GL:
        return Shader::CompareFunction::Less;
    case Maxwell::ComparisonOp::Equal_D3D:
    case Maxwell::ComparisonOp::Equal_GL:
        return Shader::CompareFunction::Equal;
    case Maxwell::ComparisonOp::LessEqual_D3D:
    case Maxwell::ComparisonOp::LessEqual_GL:
        return Shader::CompareFunction::LessThanEqual;
    case Maxwell::ComparisonOp::Greater_D3D:
    case Maxwell::ComparisonOp::Greater_GL:
        return Shader::CompareFunction::Greater;
    case Maxwell::ComparisonOp::NotEqual_D3D:
    case Maxwell::ComparisonOp::NotEqual_GL:
        return Shader::CompareFunction::NotEqual;
    case Maxwell::ComparisonOp::GreaterEqual_D3D:
    case Maxwell::ComparisonOp::GreaterEqual_GL:
        return Shader::CompareFunction::GreaterThanEqual;
    case Maxwell::ComparisonOp::Always_D3D:
    case Maxwell::ComparisonOp::Always_GL:
        return Shader::CompareFunction::Always;
    }
    UNIMPLEMENTED_MSG("Unimplemented comparison op={}", comparison);
    return {};
}

Shader::AttributeType CastAttributeType(const FixedPipelineState::VertexAttribute& attr) {
    if (attr.enabled == 0) {
        return Shader::AttributeType::Disabled;
    }
    switch (attr.Type()) {
    case Maxwell::VertexAttribute::Type::UnusedEnumDoNotUseBecauseItWillGoAway:
        ASSERT_MSG(false, "Invalid vertex attribute type!");
        return Shader::AttributeType::Disabled;
    case Maxwell::VertexAttribute::Type::SNorm:
    case Maxwell::VertexAttribute::Type::UNorm:
    case Maxwell::VertexAttribute::Type::Float:
        return Shader::AttributeType::Float;
    case Maxwell::VertexAttribute::Type::SInt:
        return Shader::AttributeType::SignedInt;
    case Maxwell::VertexAttribute::Type::UInt:
        return Shader::AttributeType::UnsignedInt;
    case Maxwell::VertexAttribute::Type::UScaled:
        return Shader::AttributeType::UnsignedScaled;
    case Maxwell::VertexAttribute::Type::SScaled:
        return Shader::AttributeType::SignedScaled;
    }
    return Shader::AttributeType::Float;
}

Shader::AttributeType AttributeType(const FixedPipelineState& state, size_t index) {
    switch (state.DynamicAttributeType(index)) {
    case 0:
        return Shader::AttributeType::Disabled;
    case 1:
        return Shader::AttributeType::Float;
    case 2:
        return Shader::AttributeType::SignedInt;
    case 3:
        return Shader::AttributeType::UnsignedInt;
    }
    return Shader::AttributeType::Disabled;
}

Shader::RuntimeInfo MakeRuntimeInfo(std::span<const Shader::IR::Program> programs,
                                    const GraphicsPipelineCacheKey& key,
                                    const Shader::IR::Program& program,
                                    const Shader::IR::Program* previous_program,
                                    const Vulkan::Device& device) {
    Shader::RuntimeInfo info;
    if (previous_program) {
        info.previous_stage_stores = previous_program->info.stores;
        info.previous_stage_legacy_stores_mapping = previous_program->info.legacy_stores_mapping;
        if (previous_program->is_geometry_passthrough) {
            info.previous_stage_stores.mask |= previous_program->info.passthrough.mask;
        }
    } else {
        info.previous_stage_stores.mask.set();
    }
    if (previous_program && previous_program->stage == Shader::Stage::Mesh) {
        for (const u32 line : previous_program->mesh.primitive_lines) {
            const auto attribute{static_cast<Shader::IR::Attribute>(line)};
            if (Shader::IR::IsGeneric(attribute)) {
                info.per_primitive_generics.set(Shader::IR::GenericAttributeIndex(attribute));
            }
        }
    }
    const Shader::Stage stage{program.stage};
    const bool has_geometry{key.unique_hashes[4] != 0 && !programs[4].is_geometry_passthrough};
    const bool gl_ndc{key.state.ndc_minus_one_to_one != 0};
    const float point_size{std::bit_cast<float>(key.state.point_size)};
    switch (stage) {
    case Shader::Stage::VertexB:
        if (!has_geometry) {
            if (key.state.topology == Maxwell::PrimitiveTopology::Points) {
                info.fixed_state_point_size = point_size;
            }
            if (key.state.xfb_enabled) {
                if (device.IsExtTransformFeedbackSupported()) {
                    auto [varyings, count] =
                        VideoCommon::MakeTransformFeedbackVaryings(key.state.xfb_state);
                    info.xfb_varyings = varyings;
                    info.xfb_count = count;
                } else {
                    LOG_WARNING(Render_Vulkan, "XFB requested in pipeline key but device lacks VK_EXT_transform_feedback; ignoring XFB decorations");
                }
            }
            info.convert_depth_mode = gl_ndc;
        }
        if (key.state.dynamic_vertex_input) {
            for (size_t index = 0; index < Maxwell::NumVertexAttributes; ++index) {
                info.generic_input_types[index] = AttributeType(key.state, index);
            }
        } else {
            std::ranges::transform(key.state.attributes, info.generic_input_types.begin(),
                                   &CastAttributeType);
        }
        break;
    case Shader::Stage::TessellationEval:
        info.tess_clockwise = key.state.tessellation_clockwise != 0;
        info.tess_primitive = [&key] {
            const u32 raw{key.state.tessellation_primitive.Value()};
            switch (static_cast<Maxwell::Tessellation::DomainType>(raw)) {
            case Maxwell::Tessellation::DomainType::Isolines:
                return Shader::TessPrimitive::Isolines;
            case Maxwell::Tessellation::DomainType::Triangles:
                return Shader::TessPrimitive::Triangles;
            case Maxwell::Tessellation::DomainType::Quads:
                return Shader::TessPrimitive::Quads;
            }
            ASSERT(false);
            return Shader::TessPrimitive::Triangles;
        }();
        info.tess_spacing = [&] {
            const u32 raw{key.state.tessellation_spacing};
            switch (static_cast<Maxwell::Tessellation::Spacing>(raw)) {
            case Maxwell::Tessellation::Spacing::Integer:
                return Shader::TessSpacing::Equal;
            case Maxwell::Tessellation::Spacing::FractionalOdd:
                return Shader::TessSpacing::FractionalOdd;
            case Maxwell::Tessellation::Spacing::FractionalEven:
                return Shader::TessSpacing::FractionalEven;
            }
            ASSERT(false);
            return Shader::TessSpacing::Equal;
        }();
        break;
    case Shader::Stage::Mesh:
        info.convert_depth_mode = gl_ndc;
        if (program.mesh.topology == 0) {
            info.fixed_state_point_size = point_size;
        }
        break;
    case Shader::Stage::Geometry:
        if (program.output_topology == Shader::OutputTopology::PointList) {
            info.fixed_state_point_size = point_size;
        }
        if (key.state.xfb_enabled != 0) {
            if (device.IsExtTransformFeedbackSupported()) {
                auto [varyings, count] =
                    VideoCommon::MakeTransformFeedbackVaryings(key.state.xfb_state);
                info.xfb_varyings = varyings;
                info.xfb_count = count;
            } else {
                LOG_WARNING(Render_Vulkan, "XFB requested in pipeline key but device lacks VK_EXT_transform_feedback; ignoring XFB decorations");
            }
        }
        info.convert_depth_mode = gl_ndc;
        break;
    case Shader::Stage::Fragment: {
        info.alpha_test_func = MaxwellToCompareFunction(
            key.state.UnpackComparisonOp(key.state.alpha_test_func.Value()));
        info.alpha_test_reference = std::bit_cast<float>(key.state.alpha_test_ref);
        // PERF-60: dither alpha in place of single-sample alpha-to-coverage, unless the draw
        // alpha-tests already.
        if (ReplacesAlphaToCoverage(key) && AlphaToCoverageSingleSampleMode() == 2 &&
            (!info.alpha_test_func || *info.alpha_test_func == Shader::CompareFunction::Always)) {
            info.alpha_test_func = Shader::CompareFunction::Greater;
            info.alpha_test_reference = Shader::AlphaToCoverageDitherReference;
        }

        info.dual_source_blend = key.state.attachment0_dual_source_blend != 0;

        if (device.IsMoltenVK()) {
            for (size_t i = 0; i < 8; ++i) {
                const auto format = static_cast<Tegra::RenderTargetFormat>(key.state.color_formats[i]);
                if (format == Tegra::RenderTargetFormat::NONE) {
                    info.color_output_types[i] = Shader::AttributeType::Float;
                    continue;
                }
                const auto pixel_format = VideoCore::Surface::PixelFormatFromRenderTargetFormat(format);
                if (VideoCore::Surface::IsPixelFormatInteger(pixel_format)) {
                    if (VideoCore::Surface::IsPixelFormatSignedInteger(pixel_format)) {
                        info.color_output_types[i] = Shader::AttributeType::SignedInt;
                    } else {
                        info.color_output_types[i] = Shader::AttributeType::UnsignedInt;
                    }
                } else {
                    info.color_output_types[i] = Shader::AttributeType::Float;
                }
            }
        }
        break;
    }
    default:
        break;
    }
    switch (key.state.topology) {
    case Maxwell::PrimitiveTopology::Points:
        info.input_topology = Shader::InputTopology::Points;
        break;
    case Maxwell::PrimitiveTopology::Lines:
    case Maxwell::PrimitiveTopology::LineLoop:
    case Maxwell::PrimitiveTopology::LineStrip:
        info.input_topology = Shader::InputTopology::Lines;
        break;
    case Maxwell::PrimitiveTopology::Triangles:
    case Maxwell::PrimitiveTopology::TriangleStrip:
    case Maxwell::PrimitiveTopology::TriangleFan:
    case Maxwell::PrimitiveTopology::Quads:
    case Maxwell::PrimitiveTopology::QuadStrip:
    case Maxwell::PrimitiveTopology::Polygon:
    case Maxwell::PrimitiveTopology::Patches:
        info.input_topology = Shader::InputTopology::Triangles;
        break;
    case Maxwell::PrimitiveTopology::LinesAdjacency:
    case Maxwell::PrimitiveTopology::LineStripAdjacency:
        info.input_topology = Shader::InputTopology::LinesAdjacency;
        break;
    case Maxwell::PrimitiveTopology::TrianglesAdjacency:
    case Maxwell::PrimitiveTopology::TriangleStripAdjacency:
        info.input_topology = Shader::InputTopology::TrianglesAdjacency;
        break;
    }
    info.force_early_z = key.state.early_z != 0;
    info.y_negate = key.state.y_negate != 0;
    // Transform feedback would capture the scaled values, a passthrough geometry shader doesn't
    // scale the outputs it writes itself, and indexed attribute reads in the fragment stage don't
    // undo the scaling, so all three keep native noperspective interpolation.
    const bool geometry_passthrough{key.unique_hashes[4] != 0 &&
                                    programs[4].is_geometry_passthrough};
    // PERF-62 (DUFOLIUM_PERF_NATIVE_NOPERSPECTIVE=1, a test): native noperspective interpolation
    // everywhere, no scaling by Position.w.
    static const bool native_noperspective = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_NATIVE_NOPERSPECTIVE");
        const bool on = value != nullptr && value[0] == '1';
        if (on) {
            LOG_INFO(Render_Vulkan, "Native noperspective interpolation (PERF-62, a test)");
        }
        return on;
    }();
    if (!native_noperspective && key.unique_hashes[5] != 0 && !geometry_passthrough &&
        key.state.xfb_enabled == 0 && !programs[5].info.loads_indexed_attributes) {
        const bool has_tess{key.unique_hashes[3] != 0};
        const bool last_pre_raster{
            (stage == Shader::Stage::VertexB && !has_tess && !has_geometry) ||
            (stage == Shader::Stage::TessellationEval && !has_geometry) ||
            (stage == Shader::Stage::Geometry && has_geometry)};
        if (stage == Shader::Stage::Fragment) {
            info.scaled_noperspective_inputs =
                previous_program && (previous_program->stage == Shader::Stage::VertexB ||
                                     previous_program->stage == Shader::Stage::TessellationEval ||
                                     previous_program->stage == Shader::Stage::Geometry);
        }
        if (last_pre_raster) {
            const auto& fragment_info{programs[5].info};
            for (size_t index = 0; index < 32; ++index) {
                if (fragment_info.interpolation[index] == Shader::Interpolation::NoPerspective) {
                    info.noperspective_outputs.set(index);
                }
            }
        }
    }
    return info;
}

std::array<std::atomic<std::chrono::nanoseconds::rep>, 2> runtime_spirv_ns{};

void AddRuntimeSpirvTime(size_t thread, std::chrono::steady_clock::time_point begin) {
    const auto elapsed = std::chrono::steady_clock::now() - begin;
    runtime_spirv_ns[thread].fetch_add(
        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count(),
        std::memory_order::relaxed);
}

// The GPU thread's split of its own runtime graphics builds: environments (GetGraphicsEnvironments)
// and translation (control flow, TranslateProgram and the IR passes, with the environment's lazy
// reads). Written and read on the GPU thread only.
struct RuntimeBuildSplit {
    std::chrono::steady_clock::duration environments{};
    std::chrono::steady_clock::duration translation{};
};
thread_local bool t_runtime_build{};
thread_local RuntimeBuildSplit t_build_split{};

// What the GPU thread spent on pipelines in the current frame, for the worst frame line
// (ReportWorstFrame). GPU thread only.
struct FrameTally {
    std::chrono::steady_clock::duration builds{};
    RuntimeBuildSplit split{};
    u32 count{};
};
FrameTally frame_tally;
/// Pipeline lookups skipped for unbuilt pipelines this session (BuiltPipeline).
std::atomic<u64> skipped_lookups{};

/// Parses a comma-separated list of 16-digit stage hashes from an environment variable.
std::vector<u64> StageHashList(const char* name) {
    std::vector<u64> hashes;
    const char* value = std::getenv(name);
    while (value != nullptr && *value != '\0') {
        char* end{};
        const u64 hash = std::strtoull(value, &end, 16);
        if (end == value) {
            break;
        }
        hashes.push_back(hash);
        value = *end == ',' ? end + 1 : end;
    }
    return hashes;
}

/// DUFOLIUM_NAN_CLAMP_STAGES=<hash>[,<hash>] (DUF-160 B): these fragment stages store 0 in place
/// of a NaN color. Unset (DUF-162 A): a game's bloom fragment stage c72b6ea746c00433
/// (pipeline 540d424a7d07aeed, NaN by the forest tunnel, T-152 to T-161), for that title only.
/// =0: none.
bool ClampNanStage(u64 shader_hash) {
    constexpr Common::TitleKey TargetTitleId{0x17ab3805a57ee2e5ULL};
    constexpr u64 BloomFragment = 0xc72b6ea746c00433;
    static const bool from_env = std::getenv("DUFOLIUM_NAN_CLAMP_STAGES") != nullptr;
    static const std::vector<u64> hashes = [] {
        auto list = from_env ? StageHashList("DUFOLIUM_NAN_CLAMP_STAGES")
                             : std::vector<u64>{BloomFragment};
        for (const u64 hash : list) {
            if (hash != 0) {
                LOG_INFO(Render_Vulkan, "NaN clamp: fragment {:016x} color outputs{}", hash,
                         from_env ? " (DUFOLIUM_NAN_CLAMP_STAGES)" : " (default, one title)");
            }
        }
        return list;
    }();
    if (std::ranges::find(hashes, shader_hash) == hashes.end()) {
        return false;
    }
    if (from_env) {
        return true;
    }
    if (Settings::GetCurrentProgramID() == TargetTitleId) {
        DUFOLIUM_TITLE_PATH_ENGAGED("NaN clamp stage");
        return true;
    }
    return false;
}

/// DUFOLIUM_DUMP_STAGE=<hash>[,<hash>] (DUF-160 C): the first emission of these stages writes
/// their IR (`stage_<hash>.ir.txt`, before any clamp) and the SPIR-V used (`stage_<hash>.spv`) to
/// the dump folder.
void DumpNamedStage(const Shader::IR::Program& program, u64 shader_hash,
                    std::span<const u32> code) {
    static const std::vector<u64> hashes = StageHashList("DUFOLIUM_DUMP_STAGE");
    static std::mutex mutex;
    static std::vector<u64> written;
    if (std::ranges::find(hashes, shader_hash) == hashes.end()) {
        return;
    }
    std::scoped_lock lock{mutex};
    if (std::ranges::find(written, shader_hash) != written.end()) {
        return;
    }
    written.push_back(shader_hash);
    const auto dir = Common::FS::GetDufoliumPath(Common::FS::DufoliumPath::DumpDir);
    [[maybe_unused]] const bool created = Common::FS::CreateDirs(dir);
    const auto base = dir / fmt::format("stage_{:016x}", shader_hash);
    {
        std::ofstream ir{base.string() + ".ir.txt"};
        ir << Shader::IR::DumpProgram(program);
    }
    {
        std::ofstream spv{base.string() + ".spv", std::ios::binary};
        spv.write(reinterpret_cast<const char*>(code.data()),
                  static_cast<std::streamsize>(code.size() * sizeof(u32)));
    }
    LOG_INFO(Render_Vulkan, "Stage dump: {:016x} written to {}.ir.txt and .spv ({} words)",
             shader_hash, base.string(), code.size());
}

std::vector<u32> EmitStageSpirv(const Device& device, const Shader::Profile& profile,
                                const Shader::RuntimeInfo& runtime_info,
                                Shader::IR::Program& program, Shader::Backend::Bindings& binding,
                                u64 shader_hash, size_t stage_index,
                                std::span<const u32> reference = {}) {
    std::vector<u32> code;
    if (stage_index == 4 && ClampNanStage(shader_hash)) {
        Shader::RuntimeInfo clamped_info = runtime_info;
        clamped_info.clamp_nan_colors = true;
        // The verify reference was emitted without the clamp, so it is not compared.
        code = EmitPipelineShader(profile, clamped_info, program, binding, shader_hash);
        LOG_INFO(Render_Vulkan, "NaN clamp: emitted fragment {:016x} with its colors clamped",
                 shader_hash);
        DumpNamedStage(program, shader_hash, code);
    } else {
        code = EmitPipelineShader(profile, runtime_info, program, binding, shader_hash, reference);
        DumpNamedStage(program, shader_hash, code);
    }
    device.SaveShader(code);

    // Text log + .spv dump. Text log is gated by gpu_log_level != Off; .spv dump
    // is independent and gated only by gpu_log_shader_dumps.
    const bool should_log = GPU::Logging::IsActive();
    const bool should_dump = Settings::values.gpu_log_shader_dumps.GetValue() ||
                             std::getenv("DUFOLIUM_SPIRV_DUMP") != nullptr;
    if (should_log || should_dump) {
        static constexpr std::array stage_names{"vertex", "tess_control", "tess_eval", "geometry",
                                               "fragment"};
        const std::string shader_name =
            fmt::format("shader_{:016x}_{}", shader_hash, stage_names[stage_index]);
        if (should_log) {
            const std::string shader_info = fmt::format(
                "SPIR-V size: {} bytes, hash: {:016x}", code.size() * sizeof(u32), shader_hash);
            GPU::Logging::GPULogger::GetInstance().LogShaderCompilation(shader_name, shader_info);
        }
        if (should_dump) {
            GPU::Logging::DumpSpirvShader(shader_hash,
                                         std::span<const u32>(code.data(), code.size()));
        }
    }
    return code;
}

struct DeferredStages {
    std::unique_ptr<EmissionBudget::Reservation> reservation;
    std::shared_ptr<ShaderPools> pools;
    std::array<Shader::IR::Program, Maxwell::MaxShaderProgram> programs;
    std::array<std::optional<Shader::RuntimeInfo>, Maxwell::MaxShaderStage> runtime_infos;
    std::array<std::vector<u32>, Maxwell::MaxShaderStage> reference_spirv;
};

size_t GetTotalPipelineWorkers() {
    const size_t max_core_threads =
        std::max<size_t>(static_cast<size_t>(std::thread::hardware_concurrency()), 2ULL) - 1ULL;
    const int configured = AndroidSettings::values.pipeline_worker_count.GetValue();
    const int clamped = std::clamp(configured, 2, 8);
    const size_t desired = static_cast<size_t>(clamped);
    if (desired == 0) {
        return 1ULL;
    }
    return std::min(max_core_threads, desired);
}

} // Anonymous namespace

namespace {
/// DUFOLIUM_TEST_BACKGROUND_WARM=1 (restart; on by default for the titles whose row in
/// title_defaults.cpp names it, where =0 turns it off): the cached graphics pipelines the boot
/// skips are translated and built on the background workers after the boot, each held finished
/// until its first draw takes it. Without it 64 pipelines with at most 16 MiB of captured state
/// are admitted, in the file's order. With it the limit is 2000 pipelines
/// (DUFOLIUM_TEST_BACKGROUND_WARM_MAX=<n>) and 128 MiB of captured state
/// (DUFOLIUM_TEST_BACKGROUND_WARM_MIB=<n>), the pipelines older sessions drew go first, most
/// recent session first, then the newest records, and a build is left to its draw while the
/// host is short of memory.
struct BackgroundWarm {
    // Resolved at each game start (env, else the title's default, else off); echoed there.
    static bool On() {
        return Common::TitleDefaults::Get().background_warm;
    }
    static size_t MaxPipelines() {
        return On() ? static_cast<size_t>(Common::TitleDefaults::Get().background_warm_max) : 64;
    }
    static size_t CaptureLimit() {
        return On() ? static_cast<size_t>(Common::TitleDefaults::Get().background_warm_mib) << 20
                    : size_t{16} << 20;
    }
    /// Whether the host is short of memory now: MemAvailable under the room line, or free memory
    /// under the free-memory floor where that applies. Reads /proc/meminfo.
    static bool LowMemory(u64* available_mib = nullptr) {
        const Common::HostRoomRead read = Common::ReadHostRoom();
        if (available_mib != nullptr) {
            *available_mib = read.has_available ? read.available >> 20 : 0;
        }
        if (read.has_available && read.available < VideoCommon::HostRoomLine()) {
            return true;
        }
        return VideoCommon::FreeFloorApplies(read) && read.free < VideoCommon::HostFreeFloor();
    }
    static inline std::atomic<u64> built{}, failed{}, low_memory{}, taken{};
    static inline std::atomic<u64> start_available_mib{};
    /// Use counter: at each power of two of the jobs done, and every 100th.
    static void Note(u64 available_mib) {
        const u64 done = built.load(std::memory_order_relaxed) +
                         failed.load(std::memory_order_relaxed) +
                         low_memory.load(std::memory_order_relaxed);
        if ((done & (done - 1)) != 0 && done % 100 != 0) {
            return;
        }
        LOG_INFO(Render_Vulkan,
                 "Background warm-up: {} pipelines built, {} failed, {} left to their draw for "
                 "low memory, {} taken by a first draw; {} MiB available now, {} MiB when the "
                 "first job began",
                 built.load(std::memory_order_relaxed), failed.load(std::memory_order_relaxed),
                 low_memory.load(std::memory_order_relaxed),
                 taken.load(std::memory_order_relaxed), available_mib,
                 start_available_mib.load(std::memory_order_relaxed));
    }
};
} // Anonymous namespace

size_t ReadDriverPipelineCacheSizeForCensus() {
    return g_driver_pipeline_cache_size.load(std::memory_order_relaxed);
}

size_t ComputePipelineCacheKey::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), sizeof *this);
    return static_cast<size_t>(hash);
}

bool ComputePipelineCacheKey::operator==(const ComputePipelineCacheKey& rhs) const noexcept {
    return std::memcmp(&rhs, this, sizeof *this) == 0;
}

size_t GraphicsPipelineCacheKey::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), Size());
    return static_cast<size_t>(hash);
}

bool GraphicsPipelineCacheKey::operator==(const GraphicsPipelineCacheKey& rhs) const noexcept {
    if (unique_hashes != rhs.unique_hashes) {
        return false;
    }
    return std::memcmp(reinterpret_cast<const char*>(this) + sizeof(unique_hashes),
                       reinterpret_cast<const char*>(&rhs) + sizeof(unique_hashes),
                       state.Size()) == 0;
}

namespace {
// DUFOLIUM_RECORDS_NEUTRAL (restart; unset or 1: on, 2 = verify). Every new pipeline key also
// gets the device-neutral key from the same registers (FixedPipelineState::RefreshNeutral), and
// the key this device would derive from it (FromNeutral) is compared with the draw's key. On: an
// equal one is noted, and only noted pipelines are recorded (records are neutral only). Verify:
// log only, nothing is recorded.
u32 RecordsNeutralMode() {
    static const u32 mode = [] {
        const char* const value = std::getenv("DUFOLIUM_RECORDS_NEUTRAL");
        const u32 parsed = value != nullptr && value[0] == '2' ? 2 : 1;
        LOG_INFO(Render_Vulkan, "Neutral pipeline keys: {}",
                 parsed == 2 ? "verify (DUFOLIUM_RECORDS_NEUTRAL=2): each new key is compared "
                               "with the key derived from its neutral key"
                 : value != nullptr
                     ? "on (DUFOLIUM_RECORDS_NEUTRAL=1): each new key is compared with the key "
                       "derived from its neutral key, and an equal one records neutral"
                     : "on (default): each new key is compared with the key derived from its "
                       "neutral key, and an equal one records neutral");
        return parsed;
    }();
    return mode;
}

struct NeutralKeyStats {
    u64 equal{};
    u64 differ{};
    u64 reported{};
    std::array<u64, FixedPipelineState::NeutralBranchCount> by_branch{};
    std::array<bool, FixedPipelineState::NeutralBranchCount> example_logged{};
    std::unordered_set<u64> neutral_keys;
    std::unordered_set<u64> device_keys;
    std::chrono::steady_clock::time_point last{};
};

// GPU thread (CurrentGraphicsPipelineSlowPath), for each new key.
// Returns true when the derived key equals the draw's; `neutral` then holds the neutral key.
bool CheckNeutralKey(const Tegra::Engines::Maxwell3D& maxwell3d,
                     const GraphicsPipelineCacheKey& key, const DynamicFeatures& features,
                     u64 attr_keep, FixedPipelineState& neutral) {
    static NeutralKeyStats stats;
    neutral.RefreshNeutral(maxwell3d);
    FixedPipelineState derived = FixedPipelineState::FromNeutral(neutral, features);
    if (derived.dynamic_vertex_input) {
        // DUFOLIUM_PERF_ATTR_TYPE_MASK: the draw's key had the same mask applied.
        derived.attribute_types &= attr_keep;
    }
    const u32 diff = FixedPipelineState::NeutralDiff(key.state, derived);
    const u64 unique = Common::CityHash64(reinterpret_cast<const char*>(key.unique_hashes.data()),
                                          sizeof(key.unique_hashes));
    stats.neutral_keys.insert(unique ^ (static_cast<u64>(neutral.Hash()) * 0x9e3779b97f4a7c15ULL));
    stats.device_keys.insert(static_cast<u64>(key.Hash()));
    if (diff == 0) {
        ++stats.equal;
    } else {
        ++stats.differ;
        for (u32 index = 0; index < FixedPipelineState::NeutralBranchCount; ++index) {
            if ((diff & (1U << index)) == 0) {
                continue;
            }
            ++stats.by_branch[index];
            if (!stats.example_logged[index]) {
                stats.example_logged[index] = true;
                LOG_INFO(Render_Vulkan,
                         "Neutral pipeline keys: first key differing in {}: key {:016x}, raw1 "
                         "{:08x}/{:08x} raw2 {:08x}/{:08x} dyn {:08x}{:08x}/{:08x}{:08x} (draw/derived)",
                         FixedPipelineState::NeutralBranchName(index), key.Hash(), key.state.raw1,
                         derived.raw1, key.state.raw2, derived.raw2, key.state.dynamic_state.raw1,
                         key.state.dynamic_state.raw2, derived.dynamic_state.raw1,
                         derived.dynamic_state.raw2);
            }
        }
    }
    const auto now = std::chrono::steady_clock::now();
    const u64 checked = stats.equal + stats.differ;
    if (checked != stats.reported && now - stats.last >= std::chrono::seconds{10}) {
        stats.last = now;
        stats.reported = checked;
        std::string branches;
        for (u32 index = 0; index < FixedPipelineState::NeutralBranchCount; ++index) {
            if (stats.by_branch[index] != 0) {
                branches += fmt::format("; {} {}", FixedPipelineState::NeutralBranchName(index),
                                        stats.by_branch[index]);
            }
        }
        LOG_INFO(Render_Vulkan,
                 "Neutral pipeline keys: {} new keys checked, {} derived keys equal to the draw's "
                 "key, {} differ{}; distinct keys this session: {} neutral, {} device",
                 checked, stats.equal, stats.differ, branches, stats.neutral_keys.size(),
                 stats.device_keys.size());
    }
    return diff == 0;
}
} // Anonymous namespace

namespace {
// NVIDIA's and AMD's drivers keep a disk cache of built pipelines of their own. Dufolium's copy on top
// only kept every pipeline the title ever built in host memory (title 1: a 245 MB file, ~0.35 GB
// of RAM for the session) and copied it whole at each save, which stalled frames; pipelines built
// no slower without it.
bool DriverCachesPipelines(const Device& device) {
    switch (device.GetDriverID()) {
    case VK_DRIVER_ID_NVIDIA_PROPRIETARY:
    case VK_DRIVER_ID_AMD_PROPRIETARY:
        return true;
    default:
        return false;
    }
}

// The features FixedPipelineState::Refresh reads to choose which state the key holds; the driver
// doesn't shape the key, so a driver update keeps the records.
u64 KeyFeaturesStamp(const DynamicFeatures& features) {
    const std::array<bool, 16> flags{
        features.has_extended_dynamic_state,
        features.has_extended_dynamic_state_2,
        features.has_extended_dynamic_state_2_logic_op,
        features.has_extended_dynamic_state_2_patch_control_points,
        features.has_extended_dynamic_state_3_blend,
        features.has_extended_dynamic_state_3_enables,
        features.has_dynamic_state3_depth_clamp_enable,
        features.has_dynamic_state3_logic_op_enable,
        features.has_dynamic_state3_line_stipple_enable,
        features.has_dynamic_vertex_input,
        features.has_static_vertex_repack,
        features.has_color_write_enable,
        features.has_provoking_vertex,
        features.has_provoking_vertex_first_mode,
        features.has_provoking_vertex_last_mode,
        features.has_provoking_vertex_tf_preserve,
    };
    return Common::CityHash64(reinterpret_cast<const char*>(flags.data()), flags.size());
}
} // Anonymous namespace

PipelineCache::PipelineCache(Tegra::MaxwellDeviceMemoryManager& device_memory_,
                             const Device& device_, Scheduler& scheduler_,
                             DescriptorPool& descriptor_pool_,
                             GuestDescriptorQueue& guest_descriptor_queue_,
                             DescriptorBufferRing& descriptor_buffer_ring_,
                             RenderPassCache& render_pass_cache_, BufferCache& buffer_cache_,
                             TextureCache& texture_cache_, VideoCore::ShaderNotify& shader_notify_)
    : VideoCommon::ShaderCache{device_memory_}, device{device_}, scheduler{scheduler_},
      descriptor_pool{descriptor_pool_}, guest_descriptor_queue{guest_descriptor_queue_},
      descriptor_buffer_ring{descriptor_buffer_ring_}, render_pass_cache{render_pass_cache_},
      buffer_cache{buffer_cache_}, texture_cache{texture_cache_}, shader_notify{shader_notify_},
      use_asynchronous_shaders{Settings::values.use_asynchronous_shaders.GetValue()},
      use_vulkan_pipeline_cache{Settings::values.use_vulkan_driver_pipeline_cache.GetValue() &&
                                !DriverCachesPipelines(device_)},
      num_pipeline_workers{device.HasBrokenParallelShaderCompiling() ? 1ULL
                                                                     : GetTotalPipelineWorkers()},
      emission_budget{num_pipeline_workers}, pipeline_libraries{device_, &library_workers},
      workers(num_pipeline_workers, "VkPipelineBuilder"),
      library_workers(pipeline_libraries.Enabled() ? 1 : 0, "VkPipelineLibrary"),
      serialization_thread(1, "VkPipelineSerialization", {}, Common::ThreadPlacement::Background),
      background_pipelines{BackgroundWarm::MaxPipelines(), BackgroundWarm::CaptureLimit(),
                           device.HasBrokenParallelShaderCompiling()} {
    GetDriverBuildGate().SetMaxBuildsCap(num_pipeline_workers + 1);
    LOG_INFO(Render_Vulkan, "Pipeline workers: {}", num_pipeline_workers);
    if (pipeline_libraries.Enabled()) {
        LOG_INFO(Render_Vulkan, "Pipeline libraries: on");
    } else {
        LOG_INFO(Render_Vulkan, "Pipeline libraries: off ({})",
                 device.GraphicsPipelineLibraryOffReason());
    }
    const auto& float_control{device.FloatControlProperties()};
    const VkDriverId driver_id{device.GetDriverID()};
    const VkShaderStageFlags subgroup_stages{device.GetSubgroupSupportedStages()};
    const auto subgroup_stage_bit{[subgroup_stages](VkShaderStageFlags flag, Shader::Stage stage) {
        return (subgroup_stages & flag) != 0 ? (1u << static_cast<u32>(stage)) : 0u;
    }};
    u32 supported_subgroup_stages{
        subgroup_stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexA) |
        subgroup_stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexB) |
        subgroup_stage_bit(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                           Shader::Stage::TessellationControl) |
        subgroup_stage_bit(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                           Shader::Stage::TessellationEval) |
        subgroup_stage_bit(VK_SHADER_STAGE_GEOMETRY_BIT, Shader::Stage::Geometry) |
        subgroup_stage_bit(VK_SHADER_STAGE_FRAGMENT_BIT, Shader::Stage::Fragment) |
        subgroup_stage_bit(VK_SHADER_STAGE_COMPUTE_BIT, Shader::Stage::Compute) |
        subgroup_stage_bit(VK_SHADER_STAGE_TASK_BIT_EXT, Shader::Stage::Task) |
        subgroup_stage_bit(VK_SHADER_STAGE_MESH_BIT_EXT, Shader::Stage::Mesh)};
    if (driver_id == VK_DRIVER_ID_MESA_TURNIP) {
        supported_subgroup_stages &= ~(1u << static_cast<u32>(Shader::Stage::Geometry));
    }
    profile = Shader::Profile{
        .supported_spirv = device.SupportedSpirvVersion(),
        .unified_descriptor_binding = true,
        .support_descriptor_aliasing = device.IsDescriptorAliasingSupported(),
        .support_int8 = device.IsInt8Supported(),
        .support_uniform_and_storage_buffer_8bit =
            device.IsUniformAndStorageBuffer8BitAccessSupported(),
        .support_storage_buffer_8bit = device.IsStorageBuffer8BitAccessSupported(),
        .support_int16 = device.IsShaderInt16Supported(),
        .support_uniform_and_storage_buffer_16bit =
            device.IsUniformAndStorageBuffer16BitAccessSupported(),
        .support_storage_buffer_16bit = device.IsStorageBuffer16BitAccessSupported(),
        .support_int64 = device.IsShaderInt64Supported(),
        .support_vertex_instance_id = false,
        .support_float_controls = device.IsKhrShaderFloatControlsSupported(),
        .support_separate_denorm_behavior =
            float_control.denormBehaviorIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
        .support_separate_rounding_mode =
            float_control.roundingModeIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
        .support_fp16_denorm_preserve = float_control.shaderDenormPreserveFloat16 != VK_FALSE,
        .support_fp32_denorm_preserve = float_control.shaderDenormPreserveFloat32 != VK_FALSE,
        .support_fp16_denorm_flush = float_control.shaderDenormFlushToZeroFloat16 != VK_FALSE,
        .support_fp32_denorm_flush = float_control.shaderDenormFlushToZeroFloat32 != VK_FALSE,
        .support_fp16_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat16 != VK_FALSE,
        .support_fp32_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat32 != VK_FALSE,
        .support_fp64_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat64 != VK_FALSE,
        .support_explicit_workgroup_layout = device.IsKhrWorkgroupMemoryExplicitLayoutSupported(),
        .support_workgroup_layout_8bit_access =
            device.IsWorkgroupMemoryExplicitLayout8BitAccessSupported(),
        .support_workgroup_layout_16bit_access =
            device.IsWorkgroupMemoryExplicitLayout16BitAccessSupported(),
        .support_shader_quad_control = device.IsKhrShaderQuadControlSupported(),
        .support_quad_shuffles = device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_QUAD_BIT),
        .support_vote = device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_VOTE_BIT),
        .support_shuffle_relative =
            device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT),
        .supported_subgroup_stages = supported_subgroup_stages,
        .support_viewport_index_layer_non_geometry =
            device.IsExtShaderViewportIndexLayerSupported(),
        .support_viewport_mask = device.IsNvViewportArray2Supported(),
        .support_typeless_image_loads = device.IsFormatlessImageLoadSupported(),
        .support_demote_to_helper_invocation =
            device.IsExtShaderDemoteToHelperInvocationSupported(),
        .support_int64_atomics = device.IsExtShaderAtomicInt64Supported(),
        .support_shared_int64_atomics = device.IsSharedInt64AtomicsSupported(),
        .support_derivative_control = true,
        .support_geometry_shader_passthrough = device.IsNvGeometryShaderPassthroughSupported(),
        .support_native_ndc = device.IsExtDepthClipControlSupported(),
        .support_scaled_attributes = !device.MustEmulateScaledFormats(),
        .support_multi_viewport = device.SupportsMultiViewport(),
        .support_geometry_streams = device.AreTransformFeedbackGeometryStreamsSupported(),
        .support_sampled_image_array_nonuniform_indexing =
            device.IsSampledImageArrayNonUniformIndexingSupported(),
        .support_storage_image_array_nonuniform_indexing =
            device.IsStorageImageArrayNonUniformIndexingSupported(),
        .support_uniform_texel_buffer_array_nonuniform_indexing =
            device.IsUniformTexelBufferArrayNonUniformIndexingSupported(),
        .support_storage_texel_buffer_array_nonuniform_indexing =
            device.IsStorageTexelBufferArrayNonUniformIndexingSupported(),
        .select_global_memory_buffer =
            (driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY ||
             driver_id == VK_DRIVER_ID_MESA_TURNIP) &&
            device.IsNonUniformStorageBufferPointerSupported(),

        .warp_size_potentially_larger_than_guest = device.IsWarpSizePotentiallyBiggerThanGuest(),

        .lower_left_origin_mode = false,
        .need_declared_frag_colors = false,
        .need_gather_subpixel_offset = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                       driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                                       driver_id == VK_DRIVER_ID_MESA_RADV ||
                                       driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS ||
                                       driver_id == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA ||
                                       driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ||
                                       driver_id == VK_DRIVER_ID_MESA_TURNIP,

        .has_broken_spirv_clamp = driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS,
        .has_broken_spirv_position_input = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .has_broken_unsigned_image_offsets = false,
        .has_broken_signed_operations = false,
        .has_broken_fp16_float_controls = driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY,
        .max_compute_shared_memory_size = device.GetMaxComputeSharedMemorySize(),
        .has_broken_fp32_denorm_flush = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .ignore_nan_fp_comparisons = false,
        .has_broken_spirv_subgroup_mask_vector_extract_dynamic =
            driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY &&
            device.GetDriverVersion() < VK_MAKE_VERSION(512, 672, 0),
        // Subgroup shuffles return correct values on Adreno 8xx driver 512.800 (checked lane
        // by lane); the software HMMA path that DLSS titles need (another game) refuses
        // to build with this flag set.
        .has_broken_spirv_subgroup_shuffle =
            driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY &&
            device.GetDriverVersion() < VK_MAKE_VERSION(512, 800, 0),
        .has_broken_spirv_fragment_shuffle = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY,
        .max_subgroup_size = device.GetMaxSubgroupSize(),
        .has_broken_robust =
            device.IsNvidia() && device.GetNvidiaArch() <= NvidiaArchitecture::Arch_Pascal,
        .min_ssbo_alignment = device.GetStorageBufferAlignment(),
        .max_user_clip_distances = device.GetMaxUserClipDistances()
    };
    profile.support_cooperative_hmma =
        device.IsCooperativeHmmaSupported() && TestCooperativeHmma(device);
    profile.support_cooperative_hmma_16x16x16 =
        !profile.support_cooperative_hmma && device.IsCooperativeHmma16x16x16Supported();
    if (profile.support_cooperative_hmma_16x16x16) {
        LOG_INFO(Render_Vulkan, "Guest tensor operations run on 16x16x16 cooperative matrices");
    }
    if (const auto force = GlobalMemorySelectOverride(); force.has_value()) {
        profile.select_global_memory_buffer =
            *force && device.IsNonUniformStorageBufferPointerSupported();
    }
    LOG_INFO(Render_Vulkan, "Global memory routing: select={}",
             profile.select_global_memory_buffer ? 1 : 0);
    // PERF-19b: the switch is a mode. 1: the subgroup test (PERF-19). 2: only single-candidate
    // accesses change; multi-candidate ones are today's. 3: mode 2, and multi-candidate selects
    // drop NonUniform (a test: spec-unsafe).
    u32 uniform_mode{};
    // Default mode 1 (speed group SPD-3, flat = win); =0 turns it off. A cache key term: the
    // first boot after this default builds its pipelines, carrying from the base version's cache.
    if (const char* const uniform = std::getenv("DUFOLIUM_PERF_UNIFORM_GMEM");
        (uniform == nullptr || (uniform[0] >= '1' && uniform[0] <= '3')) &&
        profile.select_global_memory_buffer) {
        uniform_mode = uniform == nullptr ? 1u : static_cast<u32>(uniform[0] - '0');
        profile.uniform_global_memory_routes = true;
        profile.uniform_global_memory_vote =
            uniform_mode == 1 && device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_VOTE_BIT) &&
            device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_BALLOT_BIT);
        profile.uniform_global_memory_drop_nonuniform = uniform_mode == 3;
        LOG_INFO(Render_Vulkan,
                 "Uniform global memory routes (PERF-19b): mode {}, single candidate direct, "
                 "multi-candidate {}{}",
                 uniform_mode,
                 uniform_mode == 3 ? "without NonUniform"
                 : profile.uniform_global_memory_vote ? "subgroup test"
                                                      : "unchanged",
                 uniform == nullptr ? " (default)" : "");
        // Use count: routed accesses emitted uniform or subgroup-tested.
        Common::SwitchUse::Arm(Common::SwitchUse::Id::UniformGmem);
    } else {
        LOG_INFO(Render_Vulkan, "Uniform global memory routes (DUFOLIUM_PERF_UNIFORM_GMEM): off{}",
                 uniform != nullptr && uniform[0] == '0' ? " (=0)"
                 : uniform != nullptr ? " (set; needs routing select=1 and mode 1-3)"
                                      : " (needs routing select=1)");
    }
    // PERF-20, DUFOLIUM_PERF_HOIST_GMEM_ROUTES=1: the candidate bases of routed accesses are
    // computed once per invocation in the prologue.
    if (const char* const hoist = std::getenv("DUFOLIUM_PERF_HOIST_GMEM_ROUTES");
        hoist != nullptr && (hoist[0] == '1' || hoist[0] == '2')) {
        profile.hoist_global_memory_routes = true;
        // PERF-20c, =2: whether a program writes memory comes from its instructions.
        profile.hoist_global_memory_by_instructions = hoist[0] == '2';
        LOG_INFO(Render_Vulkan, "Hoisted global memory routes (PERF-20{}): on, indirect pointers "
                                "in programs that {}",
                 hoist[0] == '2' ? "c" : "b",
                 hoist[0] == '2' ? "store nothing" : "have no written descriptor");
    }
    // PERF-21, DUFOLIUM_PERF_SHARE_GMEM_ROUTES=1: the sorted route. It reads the hoisted bases, so
    // it turns the hoist on (mode 1) when DUFOLIUM_PERF_HOIST_GMEM_ROUTES isn't set.
    if (const char* const share = std::getenv("DUFOLIUM_PERF_SHARE_GMEM_ROUTES");
        share != nullptr && (share[0] == '1' || share[0] == '2')) {
        profile.share_global_memory_routes = true;
        profile.hoist_global_memory_routes = true;
        // =2: accesses built from a candidate's own pointer test its interval first.
        profile.share_global_memory_fast_path = share[0] == '2';
        LOG_INFO(Render_Vulkan, "Shared global memory routes (PERF-21): on, sorted bases{}",
                 profile.share_global_memory_fast_path ? ", interval fast path" : "");
    }
    // PERF-22, DUFOLIUM_PERF_GMEM_ACCESS_CANDIDATES=1: per-access candidates. PERF-22c: =2 adds
    // the holders of loaded pointers to each set, =3 takes the own route only where the full
    // route agrees (else the full route). PERF-22d: =4 is =2 with branches for 2-4 candidates,
    // PERF-22e: =5 is =4 with loads reading every candidate (no branch).
    if (const char* const own = std::getenv("DUFOLIUM_PERF_GMEM_ACCESS_CANDIDATES");
        own != nullptr && own[0] >= '1' && own[0] <= '5') {
        profile.global_memory_access_candidates = true;
        profile.global_memory_access_candidates_holders =
            own[0] == '2' || own[0] == '4' || own[0] == '5';
        profile.global_memory_access_candidates_branches = own[0] == '4' || own[0] == '5';
        profile.global_memory_access_candidates_dual = own[0] == '5';
        profile.global_memory_access_candidates_exact = own[0] == '3';
        LOG_INFO(Render_Vulkan, "Global memory access candidates (PERF-22): on{}",
                 own[0] == '5'   ? ", with the holders, few-candidate loads read each (PERF-22e)"
                 : own[0] == '4' ? ", with the holders, few-candidate accesses branch (PERF-22d)"
                 : own[0] == '2' ? ", with the holders of loaded pointers (PERF-22c)"
                 : own[0] == '3' ? ", own route only where the full route agrees (PERF-22c)"
                                 : "");
    }
    // PERF-57, DUFOLIUM_PERF_GMEM_FULL_HASHES=<hex>,...: those shaders keep the full route.
    if (const char* const value = std::getenv("DUFOLIUM_PERF_GMEM_FULL_HASHES");
        value != nullptr && profile.global_memory_access_candidates) {
        for (const char* cursor = value; *cursor != '\0';) {
            char* end{};
            const u64 hash = std::strtoull(cursor, &end, 16);
            if (end == cursor) {
                break;
            }
            profile.global_memory_full_route_hashes.push_back(hash);
            cursor = *end == ',' ? end + 1 : end;
        }
        LOG_INFO(Render_Vulkan, "Global memory full route for {} listed shaders (PERF-57, a test)",
                 profile.global_memory_full_route_hashes.size());
    }
    // PERF-56, on by default: per-access candidates skip compute, which keeps the full route (the
    // foliage flicker, T-173). DUFOLIUM_PERF_GMEM_CANDIDATES_GRAPHICS=0 forces it off and =1 on.
    // Unset, it is off only for drivers on the clean-driver allowlist (DriverSkipsComputeFullRoute).
    const char* const graphics_only = std::getenv("DUFOLIUM_PERF_GMEM_CANDIDATES_GRAPHICS");
    if (profile.global_memory_access_candidates) {
        const char* why{};
        bool keep_full_route{};
        if (graphics_only != nullptr && graphics_only[0] == '0') {
            why = "forced off";
        } else if (graphics_only != nullptr && graphics_only[0] == '1') {
            keep_full_route = true;
            why = "forced on";
        } else if (DriverSkipsComputeFullRoute(device)) {
            why = "driver allowlisted";
        } else {
            keep_full_route = true;
            why = "default";
        }
        profile.global_memory_access_candidates_graphics_only = keep_full_route;
        LOG_INFO(Render_Vulkan,
                 "PERF-56: {} ({}), driver id {} version {:#x} device {:#x}",
                 keep_full_route ? "on, compute keeps the full route" : "off", why,
                 static_cast<u32>(device.GetDriverID()), device.GetDriverVersion(),
                 device.GetDeviceID());
    }
    // PERF-39, DUFOLIUM_PERF_GMEM_POISON_MISS=1 (a test): misses show as all-ones values.
    if (const char* const value = std::getenv("DUFOLIUM_PERF_GMEM_POISON_MISS");
        value != nullptr && value[0] == '1') {
        profile.global_memory_poison_miss = true;
        LOG_INFO(Render_Vulkan, "Global memory miss poison (PERF-39, a test): on");
    }
    // PERF-40, DUFOLIUM_PERF_GMEM_LEAN=1: one-candidate loads without a route.
    if (const char* const value = std::getenv("DUFOLIUM_PERF_GMEM_LEAN");
        value != nullptr && value[0] == '1') {
        // The lean loads rely on robust buffer access for out of range offsets.
        profile.global_memory_lean = device.IsRobustBufferAccessEnabled();
        LOG_INFO(Render_Vulkan, "Global memory lean one-candidate loads (PERF-40): {}",
                 profile.global_memory_lean ? "on" : "off (no robust buffer access)");
    }
    // DUFOLIUM_ROUTE_MISS_FULL=1: compute accesses with their own candidates fall back to the full
    // route where it picks a buffer outside their set. DUFOLIUM_ROUTE_MISS_LOG=1 counts those.
    if (const char* const value = std::getenv("DUFOLIUM_ROUTE_MISS_FULL");
        value != nullptr && value[0] == '1') {
        profile.global_memory_route_miss_full = true;
        if (const char* const log = std::getenv("DUFOLIUM_ROUTE_MISS_LOG");
            log != nullptr && log[0] == '1') {
            profile.global_memory_route_miss_log = true;
        }
        profile.route_miss_storage_buffer_limit =
            (std::min)(device.GetMaxPerStageDescriptorStorageBuffers(),
                       device.GetMaxDescriptorSetStorageBuffers());
        LOG_INFO(Render_Vulkan,
                 "Global memory route miss fallback (ROUTE_MISS_FULL): compute, counter {}",
                 profile.global_memory_route_miss_log ? "on" : "off");
    }
    {
        // Android sets it on by default (android_env_file.cpp); =0 turns it off.
        const char* const value = std::getenv("DUFOLIUM_TEST_SSBO_NONWRITABLE");
        profile.ssbo_nonwritable = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan,
                 "DUFOLIUM_TEST_SSBO_NONWRITABLE: graphics storage buffers the program never "
                 "writes are NonWritable: {}",
                 profile.ssbo_nonwritable ? "on" : "off (=0 or unset)");
    }
    cache_version = CacheVersionForRoutingMode(profile.select_global_memory_buffer) +
                    (uniform_mode == 1 ? 4000u : uniform_mode == 2 ? 16000u
                                             : uniform_mode == 3 ? 32000u
                                                                 : 0u) +
                    (profile.hoist_global_memory_by_instructions ? 64000u
                     : profile.hoist_global_memory_routes        ? 8000u
                                                                 : 0u) +
                    (profile.share_global_memory_fast_path ? 256000u
                     : profile.share_global_memory_routes  ? 128000u
                                                           : 0u) +
                    (profile.global_memory_poison_miss ? 65536000u : 0u) +
                    (profile.global_memory_lean ? 131072000u : 0u) +
                    (profile.global_memory_access_candidates_graphics_only ? 262144000u : 0u) +
                    (profile.global_memory_full_route_hashes.empty() ? 0u : 1048576000u) +
                    ([] {
                        const char* const value = std::getenv("DUFOLIUM_PERF_NATIVE_NOPERSPECTIVE");
                        return value != nullptr && value[0] == '1';
                    }() ? 1024000u : 0u) +
                    (AlphaToCoverageSingleSampleMode() == 2 ? 2097152000u : 0u) +
                    // DUFOLIUM_HANDLE_TABLE_ARRAYS: other descriptors and SPIR-V (an odd term).
                    (HandleTableArraysRequested() ? 1597334677u : 0u) +
                    // DUFOLIUM_TEST_SSBO_NONWRITABLE: other SPIR-V, its own cache (odd term).
                    (profile.ssbo_nonwritable ? 3266489917u : 0u) +
                    (profile.global_memory_access_candidates_dual      ? 16384000u
                     : profile.global_memory_access_candidates_branches ? 8192000u
                     : profile.global_memory_access_candidates_exact   ? 4096000u
                     : profile.global_memory_access_candidates_holders ? 2048000u
                     : profile.global_memory_access_candidates         ? 512000u
                                                                       : 0u) +
                    // DUFOLIUM_PERF_GMEM_ROUTE_GUARDS=1 (read by the storage buffer pass): the
                    // guarded per-access routes are other SPIR-V, so they get their own cache.
                    (profile.global_memory_access_candidates ? [] {
                        const char* const guards = std::getenv("DUFOLIUM_PERF_GMEM_ROUTE_GUARDS");
                        return guards == nullptr ? 0u
                               : guards[0] == '1' ? 262144000u
                               : guards[0] == '2' ? 524288000u
                                                  : 0u;
                    }()
                                                             : 0u) +
                    // ROUTE_MISS_FULL / ROUTE_MISS_LOG: other SPIR-V. The power-of-two terms
                    // are all taken, so these add one odd mixed term.
                    (profile.global_memory_route_miss_full
                         ? ((profile.global_memory_route_miss_log ? 2u : 1u) * 2654435761u) | 1u
                         : 0u);
    // The guest environment cache holds no SPIR-V (pipeline_cache_files.h), so a PERF mode's cache
    // can start from this build's cache without the mode instead of empty; the driver cache keys
    // its own entries by SPIR-V. Each mode still saves to its own files.
    {
        const u32 base_version = CacheVersionForRoutingMode(profile.select_global_memory_buffer);
        base_cache_version = base_version;
        carry_versions.clear();
        if (cache_version != base_version) {
            carry_versions.push_back(base_version);
        }
        // Older builds' caches of the same routing mode, then as named.
        for (const u32 older : VideoCommon::CompatibleVulkanPipelineCacheVersions) {
            if (base_version != BASE_CACHE_VERSION) {
                carry_versions.push_back(base_version - BASE_CACHE_VERSION + older);
            }
            carry_versions.push_back(older);
        }
    }

    // DUFOLIUM_LRZ_WORKAROUND=0 disables writing fragment depth on Qualcomm to turn LRZ off.
    static const bool lrz_workaround = [] {
        const char* value = std::getenv("DUFOLIUM_LRZ_WORKAROUND");
        return value == nullptr || value[0] != '0';
    }();
    LOG_INFO(Render_Vulkan, "LRZ workaround: {}",
             !lrz_workaround                                   ? "off"
             : driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ? "fragment depth"
             : driver_id == VK_DRIVER_ID_MESA_TURNIP          ? "TU_DEBUG nolrz"
                                                              : "not needed");
    host_info = Shader::HostTranslateInfo{
        .min_ssbo_alignment = device.GetStorageBufferAlignment(),
        .max_per_stage_descriptor_sampled_images = device.GetMaxPerStageDescriptorSampledImages(),
        .max_per_stage_resources = device.GetMaxPerStageResources(),
        .max_per_stage_descriptor_storage_buffers = device.GetMaxPerStageDescriptorStorageBuffers(),
        .max_descriptor_set_samplers = device.GetMaxDescriptorSetSamplers(),
        .max_descriptor_set_uniform_buffers = device.GetMaxDescriptorSetUniformBuffers(),
        .max_descriptor_set_uniform_buffers_dynamic = device.GetMaxDescriptorSetUniformBuffersDynamic(),
        .max_descriptor_set_storage_buffers = device.GetMaxDescriptorSetStorageBuffers(),
        .max_descriptor_set_storage_buffers_dynamic = device.GetMaxDescriptorSetStorageBuffersDynamic(),
        .max_descriptor_set_sampled_images = device.GetMaxDescriptorSetSampledImages(),
        .max_descriptor_set_storage_images = device.GetMaxDescriptorSetStorageImages(),
        .max_descriptor_set_input_attachements = device.GetMaxDescriptorSetInputAttachments(),
        .support_float64 = device.IsFloat64Supported(),
        .support_float16 = device.IsFloat16Supported(),
        .support_int64 = device.IsShaderInt64Supported(),
        .needs_demote_reorder = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                                driver_id == VK_DRIVER_ID_SAMSUNG_PROPRIETARY,
        .support_snorm_render_buffer = true,
        .support_viewport_index_layer = device.IsExtShaderViewportIndexLayerSupported(),
        .support_viewport_mask = device.IsNvViewportArray2Supported(),
        .support_geometry_shader_passthrough = device.IsNvGeometryShaderPassthroughSupported(),
        .support_conditional_barrier = device.SupportsConditionalBarriers(),
        .single_lane_geometry_subgroups = !profile.SupportsSubgroupStage(Shader::Stage::Geometry),
        .support_byte_addressed_r16 = true,
        .needs_lrz_disable = lrz_workaround &&
                             driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        // The arrays are indexed per invocation, which needs nonuniform indexing to be defined.
        .support_handle_table_arrays =
            HandleTableArraysRequested() && device.IsSampledImageArrayNonUniformIndexingSupported(),
    };
    host_info.ApplyDescriptorLimitPolicy();
    if (HandleTableArraysRequested()) {
        LOG_INFO(Render_Vulkan,
                 "Bindless handle tables: sampled image arrays indexed per invocation {}, up to {} "
                 "sampled images per stage; handle table arrays {}",
                 device.IsSampledImageArrayNonUniformIndexingSupported() ? "supported"
                                                                         : "unsupported",
                 device.GetMaxPerStageDescriptorSampledImages(),
                 host_info.support_handle_table_arrays ? "on" : "off");
    }

    if (device.GetMaxVertexInputAttributes() < Maxwell::NumVertexAttributes) {
        LOG_WARNING(Render_Vulkan, "maxVertexInputAttributes is too low: {} < {}",
                    device.GetMaxVertexInputAttributes(), Maxwell::NumVertexAttributes);
    }
    if (device.GetMaxVertexInputBindings() < Maxwell::NumVertexArrays) {
        LOG_WARNING(Render_Vulkan, "maxVertexInputBindings is too low: {} < {}",
                    device.GetMaxVertexInputBindings(), Maxwell::NumVertexArrays);
    }

    LOG_INFO(Render_Vulkan, "DynamicState setting value: {}", u32(Settings::values.dyna_state.GetValue()));

    dynamic_features = {};
    dynamic_features.driver_id = device.GetDriverID();
    dynamic_features.driver_version = device.GetDriverVersion();

    // User granularity enforced in vulkan_device.cpp switch statement:
    //   Level 0: Core Dynamic States only
    //   Level 1: Core + EDS1
    //   Level 2: Core + EDS1 + EDS2 (accumulative)
    //   Level 3: Core + EDS1 + EDS2 + EDS3 (accumulative)
    // Here we only verify if extensions were successfully loaded by the device

    dynamic_features.has_extended_dynamic_state =
        device.IsExtExtendedDynamicStateSupported();
    // PERF-31: vertex strides are dynamic state (FixedPipelineState leaves them out of the key).
    VideoCommon::Nx2FastDraw::g_dynamic_vertex_strides = dynamic_features.has_extended_dynamic_state;

    dynamic_features.has_extended_dynamic_state_2 =
        device.IsExtExtendedDynamicState2Supported();
    dynamic_features.has_extended_dynamic_state_2_logic_op =
        device.IsExtExtendedDynamicState2ExtrasSupported();
    dynamic_features.has_extended_dynamic_state_2_patch_control_points = false;

    dynamic_features.has_extended_dynamic_state_3_blend =
        device.IsExtExtendedDynamicState3BlendingSupported();
    dynamic_features.has_extended_dynamic_state_3_enables =
        device.IsExtExtendedDynamicState3EnablesSupported();
    dynamic_features.has_color_write_enable =
        device.IsExtColorWriteEnableSupported();
    dynamic_features.has_dynamic_state3_depth_clamp_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3DepthClampEnable();
    dynamic_features.has_dynamic_state3_logic_op_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3LogicOpEnable();
    dynamic_features.has_dynamic_state3_line_stipple_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3LineStippleEnable();

    // VIDS: Independent toggle (not affected by dyna_state levels)
    dynamic_features.has_dynamic_vertex_input =
        device.IsExtVertexInputDynamicStateSupported() &&
        Settings::values.vertex_input_dynamic_state.GetValue();
    // PERF-51: attribute formats are dynamic state (FixedPipelineState keeps only their types).
    VideoCommon::Nx2FastDraw::g_dynamic_vertex_input = dynamic_features.has_dynamic_vertex_input;
    dynamic_features.has_static_vertex_repack =
        StaticVertexRepackEnabled(device.GetMinVertexInputBindingStrideAlignment());

    dynamic_features.has_provoking_vertex = device.IsExtProvokingVertexSupported();
    dynamic_features.has_provoking_vertex_first_mode =
        device.SupportsProvokingVertexFirstMode();
    dynamic_features.has_provoking_vertex_last_mode =
        device.SupportsProvokingVertexLastMode();
    dynamic_features.has_provoking_vertex_tf_preserve =
        device.SupportsTransformFeedbackProvokingVertexPreservation();
}

namespace {
// A compute program with a workgroup barrier, named before it goes to the driver: Mesa's Adreno
// compiler exits the process when such a program cannot have all waves of a workgroup running
// at once (shared memory over the limit, or a large workgroup with deep branching), so this is
// the last line of ours in the log when that happens.
void NoteBarrierComputeProgram(const Device& device, u64 hash, const Shader::IR::Program& program) {
    u32 barriers = 0;
    for (const Shader::IR::Block* const block : program.blocks) {
        for (const Shader::IR::Inst& inst : block->Instructions()) {
            barriers += inst.GetOpcode() == Shader::IR::Opcode::Barrier ? 1 : 0;
        }
    }
    if (barriers == 0) {
        return;
    }
    const auto& size = program.workgroup_size;
    const u32 max_shared = device.GetMaxComputeSharedMemorySize();
    LOG_WARNING(Render_Vulkan,
                "Compute program {:016x} has {} workgroup barriers: workgroup {}x{}x{} ({} "
                "invocations), shared memory {} bytes (device limit {}){}",
                hash, barriers, size[0], size[1], size[2], size[0] * size[1] * size[2],
                program.shared_memory_size, max_shared,
                max_shared != 0 && program.shared_memory_size > max_shared
                    ? ": over the limit, clamped"
                    : "");
}

/// Cuts a compute program's shared memory to the device's limit. More than the limit is invalid
/// on every driver (Mesa's Adreno compiler ends the process on it when the program has a
/// barrier), so this is not per driver. `audit`: the precache audit's translation of a program.
///
/// DUFOLIUM_TEST_SHARED_MEMORY_BOUNDS=1 (a test, restart; off by default): the cut program's
/// shared memory accesses that do not fit go to the array's last 16 bytes
/// (Shader::Optimization::SharedMemoryBoundsPass) instead of past its end.
void ClampSharedMemory(const Device& device, u64 hash, Shader::IR::Program& program, bool audit) {
    static const bool bounds = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_SHARED_MEMORY_BOUNDS");
        const bool on = value != nullptr && value[0] == '1' && value[1] == '\0';
        LOG_INFO(Render_Vulkan,
                 "Clamped compute shared memory: accesses past the clamp {} "
                 "(DUFOLIUM_TEST_SHARED_MEMORY_BOUNDS, a test)",
                 on ? "go to the last 16 bytes of the array" : "are left as they are");
        return on;
    }();
    const u32 max_shared_memory = device.GetMaxComputeSharedMemorySize();
    if (max_shared_memory == 0 || program.shared_memory_size <= max_shared_memory) {
        return;
    }
    const u32 requested = program.shared_memory_size;
    program.shared_memory_size = max_shared_memory;
    if (!bounds) {
        if (audit) {
            LOG_INFO(Render_Vulkan,
                     "Precache audit: compute shader {:#016x} requests {}KB shared memory but "
                     "device max is {}KB - clamping",
                     hash, requested / 1024, max_shared_memory / 1024);
        } else {
            LOG_WARNING(Render_Vulkan,
                        "Compute shader {:#016x} requests {}KB shared memory but device max is {}KB - clamping",
                        hash, requested / 1024, max_shared_memory / 1024);
        }
        return;
    }
    const Shader::Optimization::SharedMemoryBounds changed{
        Shader::Optimization::SharedMemoryBoundsPass(program)};
    static std::atomic<u32> programs{};
    static std::atomic<u64> accesses{};
    const u32 programs_now = audit ? programs.load() : programs.fetch_add(1) + 1;
    const u64 accesses_now =
        audit ? accesses.load() : accesses.fetch_add(changed.guarded + changed.fixed_redirected) +
                                      changed.guarded + changed.fixed_redirected;
    LOG_WARNING(Render_Vulkan,
                "{}ompute shader {:#016x} requests {}KB shared memory but device max is {}KB - "
                "clamping, bounded: {} accesses checked at run time, {} with a fixed offset past "
                "the clamp sent to the last 16 bytes ({} programs and {} accesses bounded so far)",
                audit ? "Precache audit: c" : "C", hash, requested / 1024,
                max_shared_memory / 1024, changed.guarded, changed.fixed_redirected,
                programs_now, accesses_now);
}

// <title>/vulkan_used.bin: the graphics pipelines recent sessions used, as key hash + sessions
// since the last use.
constexpr u32 UsedPipelinesMagic = 0x31505545; // "EUP1"
// Pipelines the last two sessions used are built at boot. Each holds ~0.45 MB of driver memory:
// title 1 built 4,800 from eight sessions, 1.5 GB more than building them on first use (but that
// stalled frames 4x as often), while one session of its title screen uses ~1,500.
// MoltenVK keeps the previous eight sessions: a pipeline built while playing goes through
// SPIR-V -> MSL -> Metal, far more than the 2-3 ms the shorter window assumes, so each one
// built at boot is a stutter avoided.
// a game still built pipelines for 1-2 s of every 10 s early in play with two sessions kept:
// keep sixteen (#161).
constexpr u8 UsedPipelinesMaxAge = 16;
constexpr u8 UsedPipelinesMaxAgeMoltenVK = 8;

// DUFOLIUM_TEST_USED_SESSIONS=N (1..16): build at boot only what the last N sessions used. The
// saved list keeps its full window, so turning the switch off restores the old boot set.
u8 BootUsedAge() {
    static const int test_age = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_USED_SESSIONS");
        const int age = value != nullptr ? std::atoi(value) : 0;
        if (age > 0) {
            LOG_INFO(Render_Vulkan,
                     "Boot pipelines: only those used in the last {} sessions "
                     "(DUFOLIUM_TEST_USED_SESSIONS)",
                     std::min(age, 16));
        }
        return age;
    }();
    return test_age > 0 ? static_cast<u8>(std::min(test_age, 16)) : u8{255};
}

u8 MaxUsedPipelineAge(const Device& device) {
    if (device.IsMoltenVK()) {
        return UsedPipelinesMaxAgeMoltenVK;
    }
    return UsedPipelinesMaxAge;
}

std::unordered_map<u64, u8> LoadUsedPipelines(const std::filesystem::path& path, u8 max_age) {
    std::unordered_map<u64, u8> used;
    std::ifstream file{path, std::ios::binary};
    u32 magic{}, count{};
    if (!file.read(reinterpret_cast<char*>(&magic), sizeof(magic)) || magic != UsedPipelinesMagic ||
        !file.read(reinterpret_cast<char*>(&count), sizeof(count))) {
        return used;
    }
    used.reserve(count);
    for (u32 i = 0; i < count; ++i) {
        u64 hash{};
        u8 age{};
        if (!file.read(reinterpret_cast<char*>(&hash), sizeof(hash)) ||
            !file.read(reinterpret_cast<char*>(&age), sizeof(age))) {
            break;
        }
        if (age < max_age) { // lists saved with a longer window
            used.emplace(hash, age);
        }
    }
    return used;
}

// Without a list of the pipelines recent sessions used (the first boot with this cache, or a session
// that ended before saving it), this many cached graphics pipelines at most are built at boot and the
// rest when first needed. A cache that grew over many builds held 48k pipelines, ~21 GB of driver
// memory built before the game started; the list is only saved at exit or after two minutes, so a
// boot that ran out of memory never saved one and the next boot did the same.
constexpr size_t MaxPipelinesWithoutUsedList = 3000;

// Each built graphics pipeline costs about four memory mappings in the driver, and the game's
// memory needs about 20,000 more; Android stops a process at 65,530. A used list that grew to
// 8,272 pipelines filled the limit within minutes of play. DUFOLIUM_BOOT_PIPELINES sets how many
// boot builds.
size_t PipelineLimit(const char* name, size_t fallback) {
    if (const char* const value = std::getenv(name)) {
        if (const size_t limit = std::strtoull(value, nullptr, 10); limit != 0) {
            return limit;
        }
    }
    return fallback;
}

/// DUFOLIUM_STALE_REBUILD_MIN_MIB=<MiB> (DUF-160 A): a compute program whose null pointer slot
/// filled is rebuilt in play only with at least this much memory available; under it the rebuild
/// is saved for the next boot. Unset: 0, always rebuild in play (DUF-162 A; T-161 fixed the near
/// bushes with it). DUF-047's line was 6144.
u64 StaleRebuildMinAvailableBytes() {
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_STALE_REBUILD_MIN_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        LOG_INFO(Render_Vulkan,
                 "Stale-slot rebuild in play: under {} MiB available saved for the next boot{}",
                 mib, value != nullptr ? " (DUFOLIUM_STALE_REBUILD_MIN_MIB)" : " (default)");
        return mib << 20;
    }();
    return bytes;
}

size_t MaxBootPipelines() {
    static const size_t limit = PipelineLimit("DUFOLIUM_BOOT_PIPELINES", 4000);
    return limit;
}

// Captured environments the shader precache holds for skipped graphics pipelines; the rest wait
// for a later precache.
constexpr size_t PrecacheCaptureLimit = size_t{1} << 30;

// DUFOLIUM_PRELOAD_ALL_PIPELINES=1 builds every cached pipeline at boot, as before.
bool PreloadAllPipelines() {
    static const bool all = [] {
        const char* value = std::getenv("DUFOLIUM_PRELOAD_ALL_PIPELINES");
        return value != nullptr && value[0] == '1';
    }();
    return all;
}
} // Anonymous namespace

void PipelineCache::LogBootLinks() const {
    LOG_INFO(Render_Vulkan,
             "Pipeline records: {} linked at first draw from boot hashes ({} from the stage map), "
             "{} full-path kept from boot ({} drawn)",
             pipeline_libraries.BootLinked(), pipeline_libraries.ComposedLinked(), boot_kept_total,
             boot_kept_drawn);
}

PipelineCache::~PipelineCache() {
    if (file_stages) {
        LogBootLinks();
        file_stages->Stop();
    }
    serialization_stop.request_stop();
    background_pipelines.Stop();
    workers.WaitForRequests();
    serialization_thread.WaitForRequests();
    SaveUsedPipelines();
    if (use_vulkan_pipeline_cache && !vulkan_pipeline_cache_filename.empty()) {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     cache_version);
    }
    graphics_cache.clear();
    evicted_pipelines.clear();
}

void PipelineCache::SaveUsedPipelines() {
    used_pipelines_saved = std::chrono::steady_clock::now();
    // A session too short to say what the game uses (a boot to the menu) keeps the old list.
    constexpr size_t MinimumUsed = 64;
    if (used_pipelines_filename.empty() ||
        used_this_session.size() + used_and_evicted.size() < MinimumUsed) {
        return;
    }
    std::unordered_map<u64, u8> next;
    next.reserve(used_pipelines.size() + used_this_session.size());
    for (const auto& [key, pipeline] : graphics_cache) {
        if (used_this_session.contains(pipeline.get())) {
            next.emplace(key.Hash(), u8{0});
        }
    }
    for (const u64 hash : used_and_evicted) {
        next.emplace(hash, u8{0});
    }
    for (const auto& [hash, age] : used_pipelines) {
        if (age + 1 < MaxUsedPipelineAge(device)) {
            next.try_emplace(hash, static_cast<u8>(age + 1));
        }
    }
    std::ofstream file{used_pipelines_filename, std::ios::binary | std::ios::trunc};
    const u32 count = static_cast<u32>(next.size());
    file.write(reinterpret_cast<const char*>(&UsedPipelinesMagic), sizeof(UsedPipelinesMagic));
    file.write(reinterpret_cast<const char*>(&count), sizeof(count));
    for (const auto& [hash, age] : next) {
        file.write(reinterpret_cast<const char*>(&hash), sizeof(hash));
        file.write(reinterpret_cast<const char*>(&age), sizeof(age));
    }
}

GraphicsPipeline* PipelineCache::CurrentGraphicsPipeline() {

    if (!RefreshStages(graphics_key.unique_hashes)) {
        current_pipeline = nullptr;
        return nullptr;
    }
    if (attr_masked) {
        // DUFOLIUM_PERF_ATTR_TYPE_MASK: Refresh only rewrites the types when the vertex input is
        // dirty, so it gets back what the registers gave.
        graphics_key.state.attribute_types = attr_raw;
        attr_masked = false;
    }
    if (VideoCommon::Nx2Profile::Enabled()) [[unlikely]] {
        // DUFOLIUM_GPU_PROFILE (log only): Refresh calls that give back the key they started
        // with, and their time (sizes skipping Refresh when nothing it reads changed).
        static FixedPipelineState before;
        static u64 calls{}, same{}, ns{}, same_ns{}, window{};
        before = graphics_key.state;
        const u64 start = VideoCommon::Nx2Profile::Now();
        graphics_key.state.Refresh(*maxwell3d, dynamic_features);
        const u64 end = VideoCommon::Nx2Profile::Now();
        const bool unchanged = before == graphics_key.state;
        ++calls;
        ns += end - start;
        same += unchanged ? 1 : 0;
        same_ns += unchanged ? end - start : 0;
        if (window == 0) {
            window = end;
        } else if (end - window >= 10'000'000'000ULL) {
            const double seconds = static_cast<double>(end - window) / 1e9;
            LOG_INFO(Render_Vulkan,
                     "Pipeline key refresh per second: {:.0f} calls, {:.2f} ms/s ({:.2f} us "
                     "each); {:.0f} gave back the same key ({:.1f}%, {:.2f} ms/s)",
                     static_cast<double>(calls) / seconds, static_cast<double>(ns) / 1e6 / seconds,
                     calls == 0 ? 0.0 : static_cast<double>(ns) / 1e3 / static_cast<double>(calls),
                     static_cast<double>(same) / seconds,
                     calls == 0 ? 0.0 : 100.0 * static_cast<double>(same) / static_cast<double>(calls),
                     static_cast<double>(same_ns) / 1e6 / seconds);
            calls = same = ns = same_ns = 0;
            window = end;
        }
    } else {
        graphics_key.state.Refresh(*maxwell3d, dynamic_features);
    }

    if (AttrTypeMasks::On() && graphics_key.state.dynamic_vertex_input != 0 &&
        !maxwell3d->regs.IsMeshEnabled()) {
        const u64 program = AttrTypeMasks::Program(graphics_key.unique_hashes);
        const u64 generation = g_attr_type_masks.generation.load(std::memory_order_acquire);
        if (program != attr_program || generation != attr_generation) {
            attr_program = program;
            attr_generation = generation;
            attr_keep = g_attr_type_masks.Find(graphics_key.unique_hashes).value_or(~u64{0});
        }
        const u64 raw = graphics_key.state.attribute_types;
        if ((raw & ~attr_keep) != 0) {
            attr_raw = raw;
            attr_masked = true;
            graphics_key.state.attribute_types = raw & attr_keep;
            ++attr_masked_draws;
        }
        if ((++attr_draws & 0xffff) == 0) {
            LOG_INFO(Render_Vulkan,
                     "Attribute type mask: {} of the last 65536 draws had a type left out of "
                     "their key; {} vertex programs known; {} boot records merged into another; "
                     "{} programs later loaded an attribute left out (must be 0); {} pipelines "
                     "built under an unmasked key before their vertex program was known (each "
                     "is built once more under the masked key)",
                     attr_masked_draws, g_attr_type_masks.generation.load() - 1,
                     g_attr_type_masks.boot_merged.load(), g_attr_type_masks.late_loads.load(),
                     g_attr_type_masks.unmasked_first_builds.load());
            attr_masked_draws = 0;
        }
    }

    if (current_pipeline) {
        GraphicsPipeline* const next{current_pipeline->Next(graphics_key)};
        if (next) {
            current_pipeline = next;
            current_pipeline->MarkUsed(frame_count);
            return BuiltPipeline(current_pipeline);
        }
    }
    if (VideoCommon::Nx2Profile::BackSplitMeter()) [[unlikely]] {
        ++VideoCommon::Nx2Profile::g_split_slow_lookups;
    }
    return CurrentGraphicsPipelineSlowPath();
}

ComputePipeline* ComputePipelineCacheEntry::Get(bool native, GPUVAddr address,
                                                const ComputePipelineCacheKey& key) const {
    if (!pipeline && native) {
        throw Shader::RuntimeError(
            "Native compute pipeline unavailable: address={:#x} shader={:#016x} pipeline={:#016x}: {}",
            address, key.unique_hash, key.Hash(),
            failure.empty() ? "No compiler diagnostic was recorded" : failure);
    }
    return pipeline.get();
}

constexpr u32 MaxComputeRebuilds = 4;

namespace {
const char* GuessReadKindName(VideoCommon::GuessReadKind kind) {
    switch (kind) {
    case VideoCommon::GuessReadKind::CbufValue:
        return "cbuf_value";
    case VideoCommon::GuessReadKind::BranchTable:
        return "branch_table";
    case VideoCommon::GuessReadKind::StoragePointer:
        return "storage_pointer";
    case VideoCommon::GuessReadKind::IndirectStoragePointer:
        return "indirect_storage_pointer";
    case VideoCommon::GuessReadKind::TextureType:
        return "texture_type";
    case VideoCommon::GuessReadKind::TexturePixelFormat:
        return "texture_pixel_format";
    }
    return "unknown";
}

u64 HashWords(std::span<const u32> words) {
    return Common::CityHash64(reinterpret_cast<const char*>(words.data()),
                              words.size() * sizeof(u32));
}

/// Which pointer slots a native program's arguments fill depends on the area (a game's
/// foliage culling fills different list slots in an open field and a town), so a translation
/// rebuilt in one area may lack pointers the first cached one binds. Try first the translations
/// that bind every pointer the first one binds, those binding the most first, then the others in
/// cache order.
void OrderComputeTranslations(std::vector<CachedComputeTranslation>& candidates) {
    if (candidates.size() < 2) {
        return;
    }
    std::vector<std::vector<u64>> keys;
    keys.reserve(candidates.size());
    for (const CachedComputeTranslation& candidate : candidates) {
        keys.push_back(candidate.env.MappedStoragePointerKeys());
    }
    std::vector<size_t> order(candidates.size());
    std::iota(order.begin(), order.end(), size_t{0});
    const auto keeps_first = [&](size_t index) {
        return std::ranges::includes(keys[index], keys.front());
    };
    std::ranges::stable_sort(order, [&](size_t lhs, size_t rhs) {
        const bool lhs_keeps{keeps_first(lhs)};
        if (lhs_keeps != keeps_first(rhs)) {
            return lhs_keeps;
        }
        return lhs_keeps && keys[lhs].size() > keys[rhs].size();
    });
    std::vector<CachedComputeTranslation> ordered;
    ordered.reserve(candidates.size());
    for (const size_t index : order) {
        ordered.push_back(std::move(candidates[index]));
    }
    candidates = std::move(ordered);
}
} // Anonymous namespace

std::optional<PipelineCache::FilledNullPointerSlot> PipelineCache::StaleNullPointerSlot(
    const ComputePipelineCacheEntry& entry) const {
    const auto& qmd{kepler_compute->launch_description};
    const auto mapped = [this](GPUVAddr address) {
        return address != 0 && gpu_memory->IsWithinGPUAddressRange(address) &&
               gpu_memory->IsFullyMappedRange(address, 1);
    };
    for (const Shader::StoragePointerSlot& unbound : entry.null_pointer_slots) {
        const u32 index = unbound.index;
        const u32 offset = unbound.offset;
        if (index >= qmd.const_buffer_config.size() ||
            ((qmd.const_buffer_enable_mask >> index) & 1) == 0) {
            continue;
        }
        const auto& cbuf{qmd.const_buffer_config[index]};
        if (offset + sizeof(u64) > cbuf.size) {
            continue; // The translator reads past the bound size as zero, too
        }
        const GPUVAddr slot{cbuf.Address() + offset};
        if (!gpu_memory->IsFullyMappedRange(slot, sizeof(u64))) {
            continue;
        }
        GPUVAddr address{gpu_memory->Read<u64>(slot)};
        if (unbound.indirect) {
            // A pointer-table entry: the table must be mapped before its entry can be read.
            const u32 indirect = *unbound.indirect;
            if (!mapped(address) ||
                !gpu_memory->IsFullyMappedRange(address + indirect, sizeof(u64))) {
                continue;
            }
            address = gpu_memory->Read<u64>(address + indirect);
        }
        if (mapped(address)) {
            return FilledNullPointerSlot{index, offset, address, unbound.indirect};
        }
    }
    return std::nullopt;
}

namespace {
/// The tick a replaced compute pipeline is kept until.
u64 RetireTick(const Scheduler& scheduler) {
    return scheduler.CurrentTick();
}
} // Anonymous namespace

ComputePipeline* PipelineCache::CurrentComputePipeline(u64& native_key) {

    const ShaderInfo* const shader{ComputeShader()};
    if (!shader) {
        return nullptr;
    }
    native_key = shader->lowered_native ? shader->lowered_native->native_program_key : 0;
    const auto& qmd{kepler_compute->launch_description};
    const ComputePipelineCacheKey key{
        .unique_hash = shader->unique_hash,
        .shared_memory_size = qmd.shared_alloc,
        .workgroup_size{qmd.block_dim_x, qmd.block_dim_y, qmd.block_dim_z},
    };
    const auto [pair, is_new]{compute_cache.try_emplace(key)};
    auto& entry{pair->second};
    if (is_new) {
        if (KeptPointers::Enabled()) {
            const std::vector<u64> kept = GetKeptPointers().Get(key.unique_hash);
            entry = CreateComputePipeline(key, shader, kept);
        } else {
            entry = CreateComputePipeline(key, shader);
        }
    } else {
        if (entry.pending_rebuild) {
            auto& pending = *entry.pending_rebuild;
            if (pending.pipeline && pending.pipeline->IsBuilt()) {
                if (pending.pipeline->IsBound()) {
                    auto pending_rebuild = std::move(entry.pending_rebuild);
                    auto swapped = std::move(*pending_rebuild);
                    if (entry.pipeline) {
                        retired_compute_pipelines.emplace_back(RetireTick(scheduler),
                                                               std::move(entry.pipeline));
                    }
                    swapped.rebuilds = entry.rebuilds + 1;
                    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - entry.pending_rebuild_started);
                    LOG_INFO(Render_Vulkan,
                             "Rebuilt compute program {:016x} swapped in after {} ms in the "
                             "background",
                             key.unique_hash, elapsed.count());
                    entry = std::move(swapped);
                } else {
                    retired_compute_pipelines.emplace_back(RetireTick(scheduler),
                                                           std::move(pending.pipeline));
                    // Keep the working translation when the rebuilt one cannot be built.
                    LOG_WARNING(Render_Vulkan, "Keeping compute shader {:016x}: rebuild failed: {}",
                                key.unique_hash, pending.failure);
                    entry.pending_rebuild.reset();
                    entry.rebuilds = MaxComputeRebuilds;
                }
            }
        }
        if (entry.pending_rebuild) {
            return entry.Get(kepler_compute->IsNativeMode(),
                             kepler_compute->regs.code_loc.Address() + qmd.program_start, key);
        }
        if (!entry.null_pointer_slots.empty() && entry.rebuilds < MaxComputeRebuilds) {
            const auto stale_slot = StaleNullPointerSlot(entry);
            if (!stale_slot) {
                return entry.Get(kepler_compute->IsNativeMode(),
                                 kepler_compute->regs.code_loc.Address() + qmd.program_start,
                                 key);
            }
            // The translation dropped accesses through a pointer that was null back then. Which
            // slots the game fills depends on the area, so the new one keeps binding every pointer
            // this one binds, null now or not: a null pointer binds nothing.
            const u64 rebuild_min_available = StaleRebuildMinAvailableBytes();
            const auto available = DriverBuildGate::ReadRecentMemAvailableBytes();
            if (rebuild_min_available == 0 || !available ||
                *available >= rebuild_min_available) {
                LOG_INFO(Render_Vulkan,
                         "Rebuilding compute program {:#x}: {} was unbound at translation "
                         "and now points to {:#x}",
                         kepler_compute->regs.code_loc.Address() + qmd.program_start,
                         stale_slot->Name(), stale_slot->address);
                auto rebuilt{CreateComputePipeline(key, shader, entry.mapped_pointers)};
                if (rebuilt.pipeline && KeptPointers::Enabled()) {
                    GetKeptPointers().Learn(key.unique_hash, rebuilt.mapped_pointers);
                }
                if (rebuilt.pipeline) {
                    entry.pending_rebuild =
                        std::make_unique<ComputePipelineCacheEntry>(std::move(rebuilt));
                    entry.pending_rebuild_started = std::chrono::steady_clock::now();
                } else {
                    // Keep the working translation when the new one cannot be built (for example
                    // a narrow access that now stays global across two buffers), and stop retrying.
                    LOG_WARNING(Render_Vulkan, "Keeping compute shader {:016x}: rebuild failed: {}",
                                key.unique_hash, rebuilt.failure);
                    entry.rebuilds = MaxComputeRebuilds;
                }
            } else {
                auto rebuilt{
                    CreateComputePipeline(key, shader, entry.mapped_pointers, false)};
                if (!rebuilt.failure.empty()) {
                    LOG_WARNING(Render_Vulkan, "Keeping compute shader {:016x}: rebuild failed: {}",
                                key.unique_hash, rebuilt.failure);
                    entry.rebuilds = MaxComputeRebuilds;
                } else {
                    if (KeptPointers::Enabled()) {
                        GetKeptPointers().Learn(key.unique_hash, rebuilt.mapped_pointers);
                    }
                    entry.null_pointer_slots = std::move(rebuilt.null_pointer_slots);
                    entry.mapped_pointers = std::move(rebuilt.mapped_pointers);
                    entry.rebuilds += 1;
                    LOG_INFO(
                        Render_Vulkan,
                        "Saved the rebuild of compute program {:016x} for the next boot: "
                        "{} now points to {:#x}, {} MiB available (under {} MiB)",
                        key.unique_hash, stale_slot->Name(), stale_slot->address, *available >> 20, rebuild_min_available >> 20);
                }
            }
        }
    }
    return entry.Get(kepler_compute->IsNativeMode(),
                     kepler_compute->regs.code_loc.Address() + qmd.program_start, key);
}

namespace {
/// DUFOLIUM_COMPUTE_PRECACHE_ANSWERS (boot, default on, =0 off): native compute programs remember the
/// reads of each translation built in play (up to 8 per pipeline key) in
/// answers/<title>/compute.bin, and the shader precache translates the game files' compute
/// programs with those reads, so its SPIR-V matches what play builds and the driver's cache
/// answers the play-time build. Programs without remembered reads keep the guess.
/// answers/<title>/builtin-compute.bin, if present, is read first (a table to ship).
bool ComputePrecacheAnswersEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_COMPUTE_PRECACHE_ANSWERS");
        const bool on = value == nullptr || value[0] != '0';
        if (on) {
            LOG_INFO(Render_Vulkan, "DUFOLIUM_COMPUTE_PRECACHE_ANSWERS on: compute precache "
                                    "translates with the reads play recorded");
        }
        return on;
    }();
    return enabled;
}

/// DUFOLIUM_PRECACHE_LOCAL_COMPUTE=1 (restart, shader; needs DUFOLIUM_COMPUTE_PRECACHE_ANSWERS):
/// answered compute programs the precache file doesn't hold (the scanner missed them) get their
/// unbuilt variants built at boot from this device's own disk cache record of the program, so a
/// wiped or reset driver cache doesn't bring back their first-dispatch stalls. Local records
/// only: nothing new is written or shipped.
bool PrecacheLocalComputeEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_PRECACHE_LOCAL_COMPUTE");
        const bool on = value != nullptr && value[0] == '1';
        if (on) {
            LOG_INFO(Render_Vulkan, "DUFOLIUM_PRECACHE_LOCAL_COMPUTE=1: answered compute programs "
                                    "missing from the precache file are built from the disk "
                                    "cache's records");
        }
        return on;
    }();
    return enabled;
}

/// DUFOLIUM_COMPUTE_FINGERPRINT=1 (log only, restart, shader): for each compute translation, a
/// line with its SPIR-V hash and dispatch shape, saying whether play or the precache built it,
/// plus the reads hash of play's build and of each precache variant. A precache build the driver
/// cache doesn't answer at play shows up as two different SPIR-V hashes for the same key.
bool ComputeFingerprintOn() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_COMPUTE_FINGERPRINT");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

class ComputeAnswers {
public:
    static constexpr size_t MaxVariants = 8;
    static constexpr size_t MaxReads = 4096;
    static constexpr std::array<char, 8> Magic{'D', 'U', 'F', 'C', 'A', 'N', 'S', '1'};
    /// Version 2 keys entries by program hash and keeps each variant's dispatch shape. Version 3:
    /// built flags only from the precache (version 2 also set them for play's builds, whose
    /// driver cache entry a cold start does not keep; they load as unbuilt). Version 4: the
    /// built flags carry the generation of the driver cache that holds the builds (see Load).
    static constexpr u32 FileVersion = 4;

    struct Shape {
        u32 local_memory_size{};
        u32 shared_memory_size{};
        std::array<u32, 3> workgroup_size{};
        bool operator==(const Shape&) const = default;
    };

    struct Variant {
        std::vector<VideoCommon::EnvRead> reads;
        Shape shape{};
        u64 hash{};
        u64 uses{};
        bool built{}; ///< Built for this stamp (driver, device, cache version): in its cache
    };

    /// `generation_files`: one per place the driver keeps its pipeline cache (the title's shader
    /// cache folder, and Mesa's disk cache when it has one). They hold the generation of those
    /// caches: when one is missing or they differ (a cleared, rebuilt or moved-aside cache), a new
    /// generation starts and the table's built flags from the old one load as unbuilt.
    void Load(const std::filesystem::path& dir_, std::array<u32, 3> stamp_,
              const std::vector<std::filesystem::path>& generation_files) {
        std::scoped_lock lock{mutex};
        dir = dir_;
        stamp = stamp_;
        entries.clear();
        generation = ReadGeneration(generation_files);
        const bool new_generation = generation == 0;
        if (new_generation) {
            std::random_device device;
            while (generation == 0) {
                generation = (u64{device()} << 32) | device();
            }
            WriteGeneration(generation_files, generation);
        }
        LoadFile(dir / Common::Profiles::FileName(dir, Common::Profiles::Table::Compute, true),
                 true);
        LoadFile(dir / Common::Profiles::FileName(dir, Common::Profiles::Table::Compute, false),
                 false);
        size_t variants = 0;
        size_t built = 0;
        for (const auto& [key, list] : entries) {
            variants += list.size();
            built += static_cast<size_t>(std::ranges::count(list, true, &Variant::built));
        }
        LOG_INFO(Render_Vulkan,
                 "Compute answers: {} programs, {} variants ({} built for this driver cache{}) "
                 "from {}",
                 entries.size(), variants, built,
                 new_generation ? ", a new one: earlier builds count as unbuilt" : "",
                 Common::FS::PathToUTF8String(dir));
    }

    /// A translation built in play (`built`: its pipeline went through the driver). True when
    /// the table changed.
    /// The hash Record gives these reads and shape (for DUFOLIUM_COMPUTE_FINGERPRINT).
    static u64 VariantHash(std::vector<VideoCommon::EnvRead> reads, const Shape& shape) {
        std::ranges::sort(reads);
        reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
        return HashOf(reads, shape);
    }

    bool Record(u64 key_hash, std::vector<VideoCommon::EnvRead> reads, const Shape& shape,
                bool built) {
        if (reads.size() > MaxReads) {
            return false;
        }
        std::ranges::sort(reads);
        reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
        const u64 hash = HashOf(reads, shape);
        std::scoped_lock lock{mutex};
        if (dir.empty()) {
            return false;
        }
        auto& list = entries[key_hash];
        if (const auto it = std::ranges::find(list, hash, &Variant::hash); it != list.end()) {
            ++it->uses;
            const bool changed = built && !it->built;
            it->built |= built;
            dirty |= changed;
            return changed;
        }
        if (list.size() >= MaxVariants) {
            // Replaces the least used one.
            const auto least = std::ranges::min_element(list, {}, &Variant::uses);
            *least = Variant{};
            least->reads = std::move(reads);
            least->shape = shape;
            least->hash = hash;
            least->uses = 1;
            least->built = built;
        } else {
            list.push_back({std::move(reads), shape, hash, 1, built});
        }
        dirty = true;
        return true;
    }

    /// DUFOLIUM_COMPUTE_FINGERPRINT: how play's reads and shape differ from the table's closest
    /// variant of the program (fewest differing reads): its hash, whether it is built, the shape
    /// fields that differ and up to 12 reads as kind:key play=value table=value ("-" absent).
    /// Empty when the program has no variant or play's matches one exactly.
    [[nodiscard]] std::string DescribeNearest(u64 key_hash, std::vector<VideoCommon::EnvRead> reads,
                                              const Shape& shape) const {
        std::ranges::sort(reads);
        reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
        const u64 hash = HashOf(reads, shape);
        std::scoped_lock lock{mutex};
        const auto it = entries.find(key_hash);
        if (it == entries.end() || it->second.empty() ||
            std::ranges::find(it->second, hash, &Variant::hash) != it->second.end()) {
            return {};
        }
        using Slot = std::pair<VideoCommon::EnvReadKind, u64>;
        struct Diff {
            Slot slot;
            std::optional<u32> play;
            std::optional<u32> table;
        };
        const auto diff_of = [&](const Variant& variant) {
            std::map<Slot, std::pair<std::optional<u32>, std::optional<u32>>> slots;
            for (const auto& read : reads) {
                slots[{read.kind, read.key}].first = read.value;
            }
            for (const auto& read : variant.reads) {
                slots[{read.kind, read.key}].second = read.value;
            }
            std::vector<Diff> diffs;
            for (const auto& [slot, values] : slots) {
                if (values.first != values.second) {
                    diffs.push_back({slot, values.first, values.second});
                }
            }
            return diffs;
        };
        const Variant* nearest = nullptr;
        std::vector<Diff> nearest_diffs;
        for (const Variant& variant : it->second) {
            auto diffs = diff_of(variant);
            if (nearest == nullptr || diffs.size() < nearest_diffs.size()) {
                nearest = &variant;
                nearest_diffs = std::move(diffs);
            }
        }
        const auto value = [](const std::optional<u32>& v) {
            return v ? fmt::format("{:x}", *v) : std::string{"-"};
        };
        std::string text = fmt::format(
            "nearest of {} variants {:016x} ({}), {} reads differ", it->second.size(),
            nearest->hash, nearest->built ? "built" : "unbuilt", nearest_diffs.size());
        if (nearest->shape.local_memory_size != shape.local_memory_size) {
            text += fmt::format(", local memory play {} table {}", shape.local_memory_size,
                                nearest->shape.local_memory_size);
        }
        if (nearest->shape.shared_memory_size != shape.shared_memory_size) {
            text += fmt::format(", shared memory play {} table {}", shape.shared_memory_size,
                                nearest->shape.shared_memory_size);
        }
        if (nearest->shape.workgroup_size != shape.workgroup_size) {
            text += fmt::format(", workgroup play {}x{}x{} table {}x{}x{}", shape.workgroup_size[0],
                                shape.workgroup_size[1], shape.workgroup_size[2],
                                nearest->shape.workgroup_size[0], nearest->shape.workgroup_size[1],
                                nearest->shape.workgroup_size[2]);
        }
        for (size_t i = 0; i < (std::min)(nearest_diffs.size(), size_t{12}); ++i) {
            const Diff& diff = nearest_diffs[i];
            text += fmt::format("{}{}:{:x} play={} table={}", i == 0 ? ": " : ", ",
                                static_cast<u32>(diff.slot.first), diff.slot.second,
                                value(diff.play), value(diff.table));
        }
        return text;
    }

    [[nodiscard]] std::vector<Variant> Unbuilt(u64 key_hash) const {
        std::scoped_lock lock{mutex};
        std::vector<Variant> result;
        if (const auto it = entries.find(key_hash); it != entries.end()) {
            for (const Variant& variant : it->second) {
                if (!variant.built) {
                    result.push_back(variant);
                }
            }
        }
        return result;
    }

    /// Up to `count` program hashes of the table, for the precache's match log.
    [[nodiscard]] std::vector<u64> SampleKeys(size_t count) const {
        std::scoped_lock lock{mutex};
        std::vector<u64> keys;
        for (const auto& [key, list] : entries) {
            if (keys.size() >= count) {
                break;
            }
            keys.push_back(key);
        }
        return keys;
    }

    /// Programs with answers that `present` lacks: their variants have no code to build from.
    [[nodiscard]] std::vector<u64> ProgramsNotIn(const std::unordered_set<u64>& present) const {
        std::scoped_lock lock{mutex};
        std::vector<u64> missing;
        for (const auto& [key, list] : entries) {
            if (!present.contains(key)) {
                missing.push_back(key);
            }
        }
        return missing;
    }

    [[nodiscard]] bool HasProgram(u64 key_hash) const {
        std::scoped_lock lock{mutex};
        return entries.contains(key_hash);
    }

    [[nodiscard]] bool AnyUnbuilt() const {
        std::scoped_lock lock{mutex};
        for (const auto& [key, list] : entries) {
            if (std::ranges::any_of(list, [](const Variant& v) { return !v.built; })) {
                return true;
            }
        }
        return false;
    }

    void MarkBuilt(u64 key_hash, u64 variant_hash) {
        std::scoped_lock lock{mutex};
        if (const auto it = entries.find(key_hash); it != entries.end()) {
            for (Variant& variant : it->second) {
                if (variant.hash == variant_hash && !variant.built) {
                    variant.built = true;
                    dirty = true;
                }
            }
        }
    }

    void SaveIfDirty() {
        std::vector<u8> bytes;
        std::filesystem::path path;
        {
            std::scoped_lock lock{mutex};
            if (!dirty || dir.empty()) {
                return;
            }
            dirty = false;
            path = dir / Common::Profiles::FileName(dir, Common::Profiles::Table::Compute, false);
            const auto put = [&bytes](const auto& value) {
                const auto* data = reinterpret_cast<const u8*>(&value);
                bytes.insert(bytes.end(), data, data + sizeof(value));
            };
            bytes.insert(bytes.end(), Magic.begin(), Magic.end());
            put(FileVersion);
            put(stamp);
            put(generation);
            put(static_cast<u32>(entries.size()));
            for (const auto& [key, list] : entries) {
                put(key);
                put(static_cast<u8>(list.size()));
                for (const Variant& variant : list) {
                    put(variant.uses);
                    put(static_cast<u8>(variant.built ? 1 : 0));
                    put(variant.shape.local_memory_size);
                    put(variant.shape.shared_memory_size);
                    put(variant.shape.workgroup_size);
                    put(static_cast<u32>(variant.reads.size()));
                    for (const VideoCommon::EnvRead& read : variant.reads) {
                        put(static_cast<u8>(read.kind));
                        put(read.key);
                        put(read.value);
                    }
                }
            }
        }
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        const auto temp = std::filesystem::path{path}.concat(".tmp");
        {
            std::ofstream file{temp, std::ios::binary | std::ios::trunc};
            if (!file.write(reinterpret_cast<const char*>(bytes.data()),
                            static_cast<std::streamsize>(bytes.size()))) {
                LOG_WARNING(Render_Vulkan, "Compute answers: writing {} failed",
                            Common::FS::PathToUTF8String(temp));
                return;
            }
        }
        std::filesystem::rename(temp, path, ec);
        if (ec) {
            LOG_WARNING(Render_Vulkan, "Compute answers: saving {} failed: {}",
                        Common::FS::PathToUTF8String(path), ec.message());
        }
    }

private:
    static u64 HashOf(const std::vector<VideoCommon::EnvRead>& reads,
                      const Shape& shape) noexcept {
        u64 hash = 0xcbf29ce484222325ULL;
        const auto mix = [&hash](u64 value) {
            hash ^= value;
            hash *= 0x100000001b3ULL;
        };
        mix(shape.local_memory_size);
        mix(shape.shared_memory_size);
        for (const u32 size : shape.workgroup_size) {
            mix(size);
        }
        for (const VideoCommon::EnvRead& read : reads) {
            mix(static_cast<u64>(read.kind));
            mix(read.key);
            mix(read.value);
        }
        return hash == 0 ? 1 : hash;
    }

    /// The generation all `files` hold, or 0 when one is missing, unreadable or different.
    static u64 ReadGeneration(const std::vector<std::filesystem::path>& files) {
        u64 result = 0;
        for (const auto& path : files) {
            std::ifstream file{path, std::ios::binary};
            u64 value{};
            if (!file || !file.read(reinterpret_cast<char*>(&value), sizeof(value)) ||
                value == 0 || (result != 0 && value != result)) {
                return 0;
            }
            result = value;
        }
        return result;
    }

    static void WriteGeneration(const std::vector<std::filesystem::path>& files, u64 value) {
        for (const auto& path : files) {
            std::error_code ec;
            std::filesystem::create_directories(path.parent_path(), ec);
            std::ofstream file{path, std::ios::binary | std::ios::trunc};
            if (!file.write(reinterpret_cast<const char*>(&value), sizeof(value))) {
                LOG_WARNING(Render_Vulkan, "Compute answers: writing {} failed",
                            Common::FS::PathToUTF8String(path));
            }
        }
    }

    void LoadFile(const std::filesystem::path& path, bool builtin) {
        std::ifstream file{path, std::ios::binary};
        if (!file) {
            return;
        }
        const auto get = [&file](auto& value) {
            return static_cast<bool>(
                file.read(reinterpret_cast<char*>(&value), sizeof(value)));
        };
        std::array<char, 8> magic{};
        u32 version{};
        std::array<u32, 3> file_stamp{};
        u64 file_generation{};
        u32 count{};
        if (!get(magic) || magic != Magic || !get(version) ||
            (version != FileVersion && version != 3 && version != 2) || !get(file_stamp) ||
            (version == FileVersion && !get(file_generation)) || !get(count)) {
            LOG_WARNING(Render_Vulkan, "Compute answers: {} is not a version {} table",
                        Common::FS::PathToUTF8String(path), FileVersion);
            return;
        }
        // Built flags hold only for the driver, device, cache version and driver cache generation
        // that built them (versions 2 and 3 had no generation: their flags load as unbuilt).
        const bool same_stamp = !builtin && file_stamp == stamp && version == FileVersion &&
                                file_generation == generation;
        for (u32 entry = 0; entry < count; ++entry) {
            u64 key{};
            u8 variant_count{};
            if (!get(key) || !get(variant_count)) {
                return;
            }
            for (u8 index = 0; index < variant_count; ++index) {
                Variant variant;
                u8 built{};
                u32 read_count{};
                if (!get(variant.uses) || !get(built) ||
                    !get(variant.shape.local_memory_size) ||
                    !get(variant.shape.shared_memory_size) ||
                    !get(variant.shape.workgroup_size) || !get(read_count) ||
                    read_count > MaxReads) {
                    return;
                }
                variant.reads.resize(read_count);
                bool valid = true;
                for (VideoCommon::EnvRead& read : variant.reads) {
                    u8 kind{};
                    if (!get(kind) || !get(read.key) || !get(read.value)) {
                        return;
                    }
                    valid &= kind <= static_cast<u8>(VideoCommon::EnvReadKind::StageState);
                    read.kind = static_cast<VideoCommon::EnvReadKind>(kind);
                }
                if (!valid) {
                    continue;
                }
                std::ranges::sort(variant.reads);
                variant.hash = HashOf(variant.reads, variant.shape);
                variant.built = same_stamp && built != 0;
                auto& list = entries[key];
                if (const auto it = std::ranges::find(list, variant.hash, &Variant::hash);
                    it != list.end()) {
                    it->uses = std::max(it->uses, variant.uses);
                    it->built |= variant.built;
                } else if (list.size() < MaxVariants) {
                    list.push_back(std::move(variant));
                }
            }
        }
    }

    mutable std::mutex mutex;
    std::filesystem::path dir;
    std::array<u32, 3> stamp{};
    u64 generation{}; ///< The driver cache's generation (see Load)
    std::unordered_map<u64, std::vector<Variant>> entries;
    bool dirty{};
};

ComputeAnswers& GetComputeAnswers() {
    static ComputeAnswers answers;
    return answers;
}

} // Anonymous namespace

void PipelineCache::LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                                      const VideoCore::DiskResourceLoadCallback& callback) {
    if (title_id == 0) {
        return;
    }
    if (ComputePrecacheAnswersEnabled()) {
        // Where the driver keeps the pipelines the precache built: the title's shader cache
        // folder, and Mesa's disk cache when one is set.
        std::vector<std::filesystem::path> generation_files{
            Common::FS::GetDufoliumPath(Common::FS::DufoliumPath::ShaderDir) /
            fmt::format("{:016x}", title_id) / "compute-answers.gen"};
        if (const char* const mesa_dir = std::getenv("MESA_SHADER_CACHE_DIR");
            mesa_dir != nullptr && mesa_dir[0] != '\0') {
            generation_files.push_back(std::filesystem::path{mesa_dir} /
                                       fmt::format("dufolium-compute-answers-{:016x}.gen",
                                                   title_id));
        }
        GetComputeAnswers().Load(Common::Profiles::Dir(title_id),
                                 {device.GetDriverVersion(), device.GetDeviceID(), cache_version},
                                 generation_files);
    }
    if (KeptPointers::Enabled()) {
        GetKeptPointers().Load(Common::Profiles::Dir(title_id));
    }
    if (!file_stages && GetGraphicsPrecacheMode() != GraphicsPrecacheMode::Off &&
        pipeline_libraries.Enabled()) {
        file_stages = std::make_unique<FileStages>(GetGraphicsPrecacheMode());
        pipeline_libraries.SetFileStages(file_stages.get());
    }
    const char* const precache_audit_env = std::getenv("DUFOLIUM_PRECACHE_AUDIT");
    const bool precache_audit = precache_audit_env != nullptr && precache_audit_env[0] != '\0' &&
                                std::string_view{precache_audit_env} != "0";
    if (!pipeline_cache_filename.empty()) {
        background_pipelines.Stop();
        workers.WaitForRequests();
        serialization_thread.WaitForRequests();
        if (use_vulkan_pipeline_cache && !vulkan_pipeline_cache_filename.empty()) {
            SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                         cache_version);
        }
    }

    const auto shader_dir{Common::FS::GetDufoliumPath(Common::FS::DufoliumPath::ShaderDir)};
    const auto base_dir{shader_dir / fmt::format("{:016x}", title_id)};
    if (!Common::FS::CreateDir(shader_dir) || !Common::FS::CreateDir(base_dir)) {
        LOG_ERROR(Common_Filesystem, "Failed to create pipeline cache directories");
        return;
    }
    pipeline_cache_filename =
        VideoCommon::VersionedPipelineCachePath(base_dir, "vulkan", cache_version);
    used_pipelines_filename =
        VideoCommon::VersionedPipelineCachePath(base_dir, "vulkan_used", cache_version);
    const auto carried = VideoCommon::CarryOverPipelineCache(
        base_dir, "vulkan", VideoCommon::PipelineCacheMagic,
        carry_versions, cache_version);
    if (carried.version) {
        // The used list goes with the pipelines it was saved beside, never one this version kept
        // after its own cache was removed.
        const auto carried_used =
            VideoCommon::VersionedPipelineCachePath(base_dir, "vulkan_used", *carried.version);
        std::error_code migration_error;
        if (std::filesystem::exists(carried_used, migration_error)) {
            std::filesystem::copy_file(carried_used, used_pipelines_filename,
                                       std::filesystem::copy_options::overwrite_existing,
                                       migration_error);
        } else {
            std::filesystem::remove(used_pipelines_filename, migration_error);
        }
        LOG_INFO(Render_Vulkan, "Pipeline cache started from the version {} cache",
                 *carried.version);
    } else if (carried.failed) {
        LOG_WARNING(Render_Vulkan, "Couldn't copy the older pipeline cache; this one starts empty");
    }
    used_pipelines = LoadUsedPipelines(used_pipelines_filename, MaxUsedPipelineAge(device));
    used_pipelines_saved = std::chrono::steady_clock::now();
    {
        // What DUFOLIUM_BOOT_LINK_USED=<n> would select from, without building anything.
        std::array<size_t, 4> within{};
        for (const auto& [hash, age] : used_pipelines) {
            for (size_t sessions = 0; sessions < within.size(); ++sessions) {
                within[sessions] += age <= sessions ? 1 : 0;
            }
        }
        LOG_INFO(Render_Vulkan,
                 "Used list: {} pipelines, drawn in the last 1 / 2 / 3 / 4 sessions: {} / {} / {} "
                 "/ {}",
                 used_pipelines.size(), within[0], within[1], within[2], within[3]);
    }
    size_t skipped_pipelines = 0;
    const u8 boot_used_age = BootUsedAge();
    const auto UsedAtBoot = [this, boot_used_age](u64 hash) {
        const auto it = used_pipelines.find(hash);
        return it != used_pipelines.end() && it->second < boot_used_age;
    };
    size_t deferred_pipelines = 0;
    size_t queued_graphics = 0;

    // With the shader precache this boot, the cached graphics pipelines skipped below are built
    // on the loading screen too, unless an earlier precache built them for this driver.
    namespace ShaderWarm = VideoCommon::ShaderWarm;
    const bool precache = ShaderWarm::PrecacheBeforeStart(
        Settings::values.precache_shaders.GetValue(), ShaderWarm::TakeWarmBeforeStart());
    std::unordered_set<u64> precached_pipelines;
    if (precache) {
        precached_pipelines = ShaderWarm::ReadPrecachedPipelines(
            PrecachedPipelinesFile(title_id, cache_version, base_cache_version),
            {device.GetDriverVersion(), device.GetDeviceID(), cache_version,
             ShaderWarm::DriverCacheToken(title_id)});
    }
    std::vector<PrecacheJob> precache_graphics;
    size_t precache_capture_bytes = 0;

    if (use_vulkan_pipeline_cache) {
        bool leave_to_mesa_disk_cache = false;
        const char* const mesa_cache_dir = std::getenv("MESA_SHADER_CACHE_DIR");
        const char* const mesa_cache_disable = std::getenv("MESA_SHADER_CACHE_DISABLE");
        const bool mesa_cache_enabled = mesa_cache_disable == nullptr ||
                                        (std::strcmp(mesa_cache_disable, "true") != 0 &&
                                         std::strcmp(mesa_cache_disable, "1") != 0);
        const bool force_driver_cache_file =
            std::getenv("DUFOLIUM_DRIVER_CACHE_FILE") != nullptr;
        leave_to_mesa_disk_cache = device.GetDriverID() == VK_DRIVER_ID_MESA_TURNIP &&
                                   mesa_cache_dir != nullptr && mesa_cache_dir[0] != '\0' &&
                                   mesa_cache_enabled && !force_driver_cache_file;
        if (leave_to_mesa_disk_cache) {
            // A VkPipelineCache holds every shader object it saw, including each disk-cache hit's
            // data, for the whole session: with thousands of cached pipelines that is one large
            // block per stage, enough to reach the process's mapping limit. Without one, Mesa uses
            // the device's cache, which holds weak references. DUFOLIUM_DRIVER_CACHE_OBJECT=1
            // creates one anyway. So does DUFOLIUM_TEST_PIPELINE_CACHE_REBASE: programs then sit
            // in an object it can replace, and the disk cache backs every lookup after that.
            if (std::getenv("DUFOLIUM_DRIVER_CACHE_OBJECT") != nullptr ||
                PipelineCacheRebaseMode() != 0) {
                const VkPipelineCacheCreateInfo pipeline_cache_ci{
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .initialDataSize = 0,
                    .pInitialData = nullptr,
                };
                vulkan_pipeline_cache = device.GetLogical().CreatePipelineCache(pipeline_cache_ci);
            }
            vulkan_pipeline_cache_filename.clear();
            LOG_INFO(Render_Vulkan,
                     "Driver pipeline cache: left to Mesa's disk cache, not loaded or saved ({})",
                     vulkan_pipeline_cache ? "session cache object" : "device cache");
        } else {
            vulkan_pipeline_cache_filename =
                VideoCommon::VersionedPipelineCachePath(base_dir, "vulkan_pipelines", cache_version);
            if (VideoCommon::CarryOverPipelineCache(
                    base_dir, "vulkan_pipelines", VULKAN_CACHE_MAGIC_NUMBER,
                    carry_versions, cache_version)
                    .failed) {
                LOG_WARNING(Render_Vulkan,
                            "Couldn't copy the older driver pipeline cache; this one starts empty");
            }
            vulkan_pipeline_cache =
                LoadVulkanPipelineCache(vulkan_pipeline_cache_filename, cache_version);
        }
    }
    {
        // After both carry-overs (guest environment cache above, driver cache here), so an older
        // version this one starts from is copied before its file can be pruned.
        static constexpr std::array<std::string_view, 3> CacheStems{"vulkan", "vulkan_used",
                                                                   "vulkan_pipelines"};
        VideoCommon::PruneOldPipelineCaches(base_dir, CacheStems, cache_version);
    }

    struct {
        std::mutex mutex;
        size_t total{};
        size_t built{};
        bool has_loaded{};
        std::unique_ptr<PipelineStatistics> statistics;
        /// Records the load never chooses: those lacking a value the translator reads (graphics
        /// ones with their key hash), and copies of a compute translation that stays
        std::vector<VideoCommon::PipelineRecord> incomplete;
        std::vector<std::pair<u64, VideoCommon::PipelineRecord>> incomplete_graphics;
        std::vector<VideoCommon::PipelineRecord> copies;
    } state;
    // A rebuilt translation is cached beside the stale one. Choose between them before building, so
    // loading only ever adds entries (see OrderComputeTranslations), and take the next when a
    // translation fails.
    ::Common::unordered_map<ComputePipelineCacheKey, std::vector<CachedComputeTranslation>>
        compute_envs;
    std::optional<::Common::unordered_map<ComputePipelineCacheKey,
                                          std::vector<CachedComputeTranslation>>>
        compute_envs_for_audit;
    // Where each record read begins and ends, to remove those the load never chooses.
    u64 record_begin{VideoCommon::PipelineCacheMagic.size() + sizeof(cache_version)};
    const auto read_record{[&](std::ifstream& file) {
        const auto record{VideoCommon::ReadPipelineRecord(file, record_begin)};
        record_begin = record.end;
        return record;
    }};
    /// For each graphics key hash read, where the first record's key is and its stages
    std::unordered_map<u64, std::pair<u64, u64>> first_graphics;
    std::vector<DuplicateGraphicsRecord> graphics_duplicates;

    if (device.IsKhrPipelineExecutablePropertiesEnabled()) {
        state.statistics = std::make_unique<PipelineStatistics>(device);
    }
    const auto load_compute{[&](std::ifstream& file, FileEnvironment env) {
        ComputePipelineCacheKey key;
        file.read(reinterpret_cast<char*>(&key), sizeof(key));
        VideoCommon::CheckComputeRecord(env, key.shared_memory_size, key.workgroup_size);
        compute_envs[key].push_back({std::move(env), read_record(file)});
    }};
    const auto queue_compute{[&](const ComputePipelineCacheKey& key,
                                 std::vector<CachedComputeTranslation> candidates) {
        workers.QueueWork([this, key, candidates_ = std::move(candidates), &state,
                           &callback]() mutable {
            ShaderPools pools;
            ComputePipelineCacheEntry entry;
            size_t chosen{};
            for (; chosen < candidates_.size(); ++chosen) {
                pools.ReleaseContents();
                entry = CreateComputePipeline(pools, key, candidates_[chosen].env,
                                              state.statistics.get(), false);
                if (entry.pipeline) {
                    break;
                }
            }
            std::scoped_lock lock{state.mutex};
            if (entry.pipeline) {
                compute_cache.emplace(key, std::move(entry));
            }
            AddUnchosenComputeTranslations(candidates_, chosen,
                                           host_info.EnvironmentReadProperties(), state.incomplete,
                                           state.copies);
            ++state.built;
            if (state.has_loaded) {
                callback(VideoCore::LoadCallbackStage::Build, state.built, state.total);
            }
        });
        ++state.total;
    }};
    // DUFOLIUM_TEST_BACKGROUND_WARM: the skipped pipelines, best first, never more than the
    // limits hold. The rank is the sessions since a draw last used it (256: not on the used list)
    // and then the place in the file, later records first.
    struct WarmCandidate {
        GraphicsPipelineCacheKey key;
        size_t capture_bytes;
        std::vector<FileEnvironment> envs;
    };
    std::multimap<std::pair<u32, u64>, WarmCandidate> warm_candidates;
    size_t warm_candidate_bytes{};
    u64 warm_seen{};
    const auto load_graphics{[&](std::ifstream& file, std::vector<FileEnvironment> envs) {
        GraphicsPipelineCacheKey key;
        file.read(reinterpret_cast<char*>(&key), sizeof(key));
        VideoCommon::CheckGraphicsRecord(key.unique_hashes, envs.size());
        const auto record{read_record(file)};
        u64 stages{};
        for (const FileEnvironment& env : envs) {
            stages = (stages << 8) | static_cast<u32>(env.ShaderStage());
        }
        // The checks below and disk_pipelines take the first record of a key: a later one with the
        // same key and stages is never built, whatever the device.
        if (const auto [first, inserted] =
                first_graphics.try_emplace(key.Hash(), record.end - sizeof(key), stages);
            !inserted && first->second.second == stages) {
            graphics_duplicates.push_back({record, first->second.first});
        }

        if ((key.state.extended_dynamic_state != 0) !=
                dynamic_features.has_extended_dynamic_state ||
            (key.state.extended_dynamic_state_2 != 0) !=
                dynamic_features.has_extended_dynamic_state_2 ||
            (key.state.extended_dynamic_state_2_logic_op != 0) !=
                dynamic_features.has_extended_dynamic_state_2_logic_op ||
            (key.state.extended_dynamic_state_3_blend != 0) !=
                dynamic_features.has_extended_dynamic_state_3_blend ||
            (key.state.extended_dynamic_state_3_enables != 0) !=
                dynamic_features.has_extended_dynamic_state_3_enables ||
            (key.state.color_write_enable_dynamic != 0) !=
                dynamic_features.has_color_write_enable ||
            (key.state.dynamic_vertex_input != 0) !=
                dynamic_features.has_dynamic_vertex_input) {
            return;
        }

        const bool key_requests_provoking_last = key.state.provoking_vertex_last != 0;
        if (key_requests_provoking_last && !dynamic_features.has_provoking_vertex_last_mode) {
            return;
        }

        const bool key_uses_transform_feedback = key.state.xfb_enabled != 0;
        if (key_uses_transform_feedback && key_requests_provoking_last &&
            !dynamic_features.has_provoking_vertex_tf_preserve) {
            return;
        }

        const u64 hash = key.Hash();
        if (!disk_pipelines.insert(hash).second) {
            return;
        }
        if (!PreloadAllPipelines() &&
            (queued_graphics >= MaxBootPipelines() ||
             (used_pipelines.empty() ? queued_graphics >= MaxPipelinesWithoutUsedList
                                     : !UsedAtBoot(hash)))) {
            ++skipped_pipelines;
            size_t capture_bytes = (envs.capacity() - envs.size()) * sizeof(FileEnvironment);
            for (const auto& env : envs) {
                capture_bytes += env.MemorySize();
            }
            if (precache && !precached_pipelines.contains(hash) &&
                capture_bytes <= PrecacheCaptureLimit - precache_capture_bytes) {
                precache_capture_bytes += capture_bytes;
                precache_graphics.push_back({hash, [this, key, envs = std::move(envs)]() mutable {
                    ShaderPools pools;
                    boost::container::static_vector<Shader::Environment*,
                                                    Maxwell::MaxShaderProgram>
                        env_ptrs;
                    for (auto& env : envs) {
                        env_ptrs.push_back(&env);
                    }
                    const auto pipeline =
                        CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs), nullptr, false);
                    return pipeline != nullptr && !pipeline->Failed();
                }});
                return;
            }
            if (BackgroundWarm::On()) {
                const auto used = used_pipelines.find(hash);
                const u32 age = used != used_pipelines.end() ? u32{used->second} : 256;
                warm_candidate_bytes += capture_bytes;
                warm_candidates.emplace(std::pair{age, ~warm_seen++},
                                        WarmCandidate{key, capture_bytes, std::move(envs)});
                while (warm_candidates.size() > BackgroundWarm::MaxPipelines() ||
                       warm_candidate_bytes > BackgroundWarm::CaptureLimit()) {
                    const auto worst = std::prev(warm_candidates.end());
                    warm_candidate_bytes -= worst->second.capture_bytes;
                    warm_candidates.erase(worst);
                }
                return;
            }
            if (background_pipelines.Add(
                    key, capture_bytes, [this, key, envs = std::move(envs)]() mutable {
                        ShaderPools pools;
                        boost::container::static_vector<Shader::Environment*,
                                                        Maxwell::MaxShaderProgram>
                            env_ptrs;
                        for (auto& env : envs) {
                            env_ptrs.push_back(&env);
                        }
                        auto pipeline =
                            CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs), nullptr, false);
                        if (pipeline && pipeline->Failed()) {
                            return std::unique_ptr<GraphicsPipeline>{};
                        }
                        return pipeline;
                    })) {
                ++deferred_pipelines;
            }
            return;
        }
        ++queued_graphics;

        workers.QueueWork([this, key, envs_ = std::move(envs), record, &state,
                           &callback]() mutable {
            ShaderPools pools;
            boost::container::static_vector<Shader::Environment*, Maxwell::MaxShaderProgram>
                env_ptrs;
            for (auto& env : envs_) {
                env_ptrs.push_back(&env);
            }
            bool dropped_pointer_word{};
            t_dropped_unmapped_pointer_word = &dropped_pointer_word;
            auto pipeline{CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs),
                                                 state.statistics.get(), false)};
            t_dropped_unmapped_pointer_word = nullptr;
            if (dropped_pointer_word) {
                // DUFOLIUM_HANDLE_TABLE_ARRAYS: the record froze a storage pointer its capture
                // saw null (graphics translations aren't rebuilt when it fills): captured again
                // when the game draws it.
                static std::atomic<u32> logged{};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 64) {
                    LOG_INFO(Render_Vulkan,
                             "Pipeline record {:016x} binds a pointer as a texture handle; "
                             "capturing it again",
                             key.Hash());
                }
                pipeline.reset();
            }
            // DUFOLIUM_DISCARD_INCOMPLETE_RECORDS=1: a record lacking a value its translator
            // reads is dropped even when a pipeline was built from it, since that pipeline was
            // translated without the game's value; the live draw builds and records it again.
            static const bool discard_incomplete = [] {
                const char* const value = std::getenv("DUFOLIUM_DISCARD_INCOMPLETE_RECORDS");
                return value != nullptr && value[0] == '1';
            }();
            const bool incomplete{dropped_pointer_word ||
                                  ((discard_incomplete || !pipeline) &&
                                   std::ranges::any_of(envs_, [this](const auto& env) {
                                       return env.LacksRecordedValue(
                                           host_info.EnvironmentReadProperties());
                                   }))};
            if (incomplete && pipeline) {
                pipeline.reset();
            }

            std::scoped_lock lock{state.mutex};
            if (pipeline) {
                graphics_cache.emplace(key, std::move(pipeline));
            }
            if (incomplete) {
                state.incomplete_graphics.emplace_back(key.Hash(), record);
            }
            ++state.built;
            if (state.has_loaded) {
                callback(VideoCore::LoadCallbackStage::Build, state.built, state.total);
            }
        });
        ++state.total;
    }};
    VideoCommon::LoadPipelines(stop_loading, pipeline_cache_filename, cache_version, load_compute,
                               load_graphics);
    if (precache_audit) {
        compute_envs_for_audit = compute_envs;
    }
    const bool keep_local_compute =
        precache && PrecacheLocalComputeEnabled() && ComputePrecacheAnswersEnabled();
    local_answered_compute.clear();
    for (auto& [key, candidates] : compute_envs) {
        OrderComputeTranslations(candidates);
        if (keep_local_compute && !candidates.empty() &&
            GetComputeAnswers().HasProgram(key.unique_hash)) {
            local_answered_compute.try_emplace(key.unique_hash, key, candidates.front().env);
        }
        queue_compute(key, std::move(candidates));
    }
    compute_envs.clear();

    if (BackgroundWarm::On()) {
        size_t older_sessions{};
        size_t held_bytes{};
        for (auto& [rank, candidate] : warm_candidates) {
            const bool admitted = background_pipelines.Add(
                candidate.key, candidate.capture_bytes,
                [this, key = candidate.key, envs = std::move(candidate.envs)]() mutable {
                    u64 available_mib{};
                    bool low = BackgroundWarm::LowMemory(&available_mib);
                    u64 no_start{};
                    BackgroundWarm::start_available_mib.compare_exchange_strong(no_start,
                                                                                available_mib);
                    if (low) {
                        // Once more after half a second, so a short dip doesn't drop the list.
                        std::this_thread::sleep_for(std::chrono::milliseconds{500});
                        low = BackgroundWarm::LowMemory(&available_mib);
                    }
                    if (low) {
                        BackgroundWarm::low_memory.fetch_add(1, std::memory_order_relaxed);
                        BackgroundWarm::Note(available_mib);
                        return std::unique_ptr<GraphicsPipeline>{};
                    }
                    ShaderPools pools;
                    boost::container::static_vector<Shader::Environment*,
                                                    Maxwell::MaxShaderProgram>
                        env_ptrs;
                    for (auto& env : envs) {
                        env_ptrs.push_back(&env);
                    }
                    auto pipeline =
                        CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs), nullptr, false);
                    const bool ok = pipeline != nullptr && !pipeline->Failed();
                    (ok ? BackgroundWarm::built : BackgroundWarm::failed)
                        .fetch_add(1, std::memory_order_relaxed);
                    BackgroundWarm::Note(available_mib);
                    if (!ok) {
                        return std::unique_ptr<GraphicsPipeline>{};
                    }
                    return pipeline;
                });
            if (admitted) {
                ++deferred_pipelines;
                older_sessions += rank.first < 256 ? 1 : 0;
                held_bytes += candidate.capture_bytes;
            }
        }
        LOG_INFO(Render_Vulkan,
                 "Background warm-up: {} pipelines admitted of {} skipped ({} drawn by older "
                 "sessions, most recent first, then the newest records), {} MiB of captured "
                 "state held for them",
                 deferred_pipelines, skipped_pipelines, older_sessions, held_bytes >> 20);
        warm_candidates.clear();
    }
    LOG_INFO(Render_Vulkan, "Total Pipeline Count: {}", state.total);
    if (skipped_pipelines != 0) {
        LOG_INFO(
            Render_Vulkan,
            "{} cached graphics pipelines skipped at boot, {} admitted for background prebuild",
            skipped_pipelines, deferred_pipelines);
    }

    std::unique_lock lock{state.mutex};
    callback(VideoCore::LoadCallbackStage::Build, 0, state.total);
    state.has_loaded = true;
    lock.unlock();

    workers.WaitForRequests(stop_loading);

    if (precache_audit && !stop_loading.stop_requested()) {
        namespace ShaderWarm = VideoCommon::ShaderWarm;
        struct AuditKindBank {
            VideoCommon::GuessReadKind kind{};
            u32 bank_or_handle{};
            bool operator<(const AuditKindBank& other) const noexcept {
                if (kind != other.kind) {
                    return kind < other.kind;
                }
                return bank_or_handle < other.bank_or_handle;
            }
        };
        struct AuditKindCounts {
            size_t matched{};
            size_t differed{};
            size_t not_recorded{};
        };
        struct PointerProgramMixCounts {
            size_t identical_all_pointer{};
            size_t identical_all_not_pointer{};
            size_t identical_mixed{};
            size_t different_all_pointer{};
            size_t different_all_not_pointer{};
            size_t different_mixed{};
        };
        struct NotPointerValueCounts {
            size_t direct_null{};
            size_t direct_number{};
            size_t direct_unrecorded{};
            size_t indirect_holder_null{};
            size_t indirect_holder_set{};
            size_t indirect_holder_unrecorded{};
            size_t identical_with_null{};
            size_t identical_with_number{};
            size_t different_with_null{};
            size_t different_with_number{};
        };

        const std::filesystem::path warm_file = ShaderWarm::ComputeWarmPath(title_id);
        const std::string path = Common::FS::PathToUTF8String(warm_file);
        const auto translate_to_spirv = [&](ShaderPools& pools, const ComputePipelineCacheKey& key,
                                            Shader::Environment& env, FileEnvironment* audit_env,
                                            std::vector<u32>& words,
                                            std::string& failure) -> bool {
            try {
                pools.ReleaseContents();
                if (audit_env != nullptr) {
                    audit_env->SetGuessReadPhase(VideoCommon::GuessReadPhase::CfgBuild);
                }
                Shader::Maxwell::Flow::CFG cfg{env, pools.flow_block, env.StartAddress()};
                if (audit_env != nullptr) {
                    audit_env->SetGuessReadPhase(VideoCommon::GuessReadPhase::Translate);
                }
                auto program{TranslateProgram(pools.inst, pools.block, env, cfg, host_info)};
                if (env.IsNativeProgram() && Settings::values.native_write_extents.GetValue()) {
                    Shader::Optimization::AddWriteExtentsPass(program, host_info);
                }
                NoteBarrierComputeProgram(device, key.unique_hash, program);
                ClampSharedMemory(device, key.unique_hash, program, true);
                Shader::g_log_shader_hash = key.unique_hash; // PERF-22c: for the emitter's logs
                words = EmitSPIRV(profile, program);
                Shader::g_log_shader_hash = 0;
                return true;
            } catch (const Shader::Exception& exception) {
                failure = exception.what();
            } catch (const std::exception& exception) {
                failure = exception.what();
            }
            return false;
        };

        size_t file_entries{};
        size_t with_recorded{};
        size_t identical{};
        size_t different{};
        size_t translation_failures{};
        std::map<AuditKindBank, AuditKindCounts> kind_counts;
        std::array<PointerProgramMixCounts, 4> direct_pointer_mix{};
        std::array<PointerProgramMixCounts, 4> indirect_pointer_mix{};
        std::map<u32, NotPointerValueCounts> not_pointer_value_counts;
        size_t pointer_slots_if_null_max{};
        size_t pointer_slots_if_null_now{};
        u64 pointer_slots_if_null_program{};
        size_t pointer_slots_if_null_over_limit{};
        bool audit_completed = false;

        std::error_code exists_error;
        if (!std::filesystem::exists(warm_file, exists_error)) {
            LOG_INFO(Render_Vulkan,
                     "Shader precache audit: warm file missing at {}, audit skipped", path);
        } else if (exists_error) {
            LOG_INFO(Render_Vulkan,
                     "Shader precache audit: warm file status failed at {}: {}, audit skipped",
                     path, exists_error.message());
        } else {
            try {
                std::ifstream file(warm_file, std::ios::binary | std::ios::ate);
                file.exceptions(std::ifstream::failbit);
                const auto end{file.tellg()};
                file.seekg(0, std::ios::beg);
                std::array<char, 8> magic{};
                u32 version{};
                file.read(magic.data(), magic.size())
                    .read(reinterpret_cast<char*>(&version), sizeof(version));
                constexpr std::array<char, 8> expected_magic{'y', 'u', 'z', 'u', 'c', 'a', 'c',
                                                             'h'};
                // The warm file header is WarmCacheVersion (the base), written by the
                // precache builder. The routing mode is not in that file; it is in the
                // marker and in cache_version for the pipeline caches.
                if (magic != expected_magic || version != BASE_CACHE_VERSION) {
                    throw std::runtime_error(
                        fmt::format("not a version {} warm file", BASE_CACHE_VERSION));
                }

                while (file.tellg() != end) {
                    u32 num_envs{};
                    file.read(reinterpret_cast<char*>(&num_envs), sizeof(num_envs));
                    FileEnvironment precache_env;
                    precache_env.Deserialize(file, end);
                    if (num_envs != 1 || precache_env.ShaderStage() != Shader::Stage::Compute) {
                        throw std::runtime_error("unexpected entry");
                    }
                    ComputePipelineCacheKey key{};
                    file.read(reinterpret_cast<char*>(&key), sizeof(key));
                    ++file_entries;

                    if (!compute_envs_for_audit) {
                        continue;
                    }
                    const auto cached = compute_envs_for_audit->find(key);
                    if (cached == compute_envs_for_audit->end() || cached->second.empty()) {
                        continue;
                    }
                    ++with_recorded;

                    auto ordered = cached->second;
                    OrderComputeTranslations(ordered);
                    FileEnvironment recorded_env = ordered.front().env;

                    static const GuessMissing guess{};
                    precache_env.SetGuessMissing(&guess);
                    precache_env.EnableGuessReadAudit(true);
                    precache_env.ClearGuessReads();

                    ShaderPools pools;
                    std::vector<u32> precache_words;
                    std::vector<u32> recorded_words;
                    std::string precache_error;
                    std::string recorded_error;
                    const bool precache_ok = translate_to_spirv(pools, key, precache_env,
                                                                &precache_env,
                                                                precache_words, precache_error);
                    const bool recorded_ok = translate_to_spirv(pools, key, recorded_env,
                                                                nullptr,
                                                                recorded_words, recorded_error);
                    if (!precache_ok || !recorded_ok) {
                        ++translation_failures;
                        LOG_INFO(Render_Vulkan,
                                 "Shader precache audit: translation failed key={:016x} "
                                 "program={:016x} precache_ok={} recorded_ok={} "
                                 "precache_error=\"{}\" recorded_error=\"{}\"",
                                 key.Hash(), key.unique_hash, precache_ok, recorded_ok,
                                 precache_error, recorded_error);
                        continue;
                    }

                    const bool same = precache_words.size() == recorded_words.size() &&
                                      HashWords(precache_words) == HashWords(recorded_words);
                    if (same) {
                        ++identical;
                    } else {
                        ++different;
                    }

                    size_t differing_reads{};
                    std::string details;
                    std::string program_kind_counts_text;
                    size_t listed{};
                    std::map<AuditKindBank, AuditKindCounts> program_kind_counts;
                    for (const auto& read : precache_env.GuessReads()) {
                        auto& counts = kind_counts[{read.kind, read.bank_or_handle}];
                        auto& program_counts = program_kind_counts[{read.kind, read.bank_or_handle}];
                        const auto recorded_value = recorded_env.RecordedValueFor(read);
                        if (!recorded_value) {
                            ++counts.not_recorded;
                            ++program_counts.not_recorded;
                            ++differing_reads;
                            if (listed < 16) {
                                details +=
                                    details.empty() ? "" : " | ";
                                details += fmt::format(
                                    "{} bank_or_handle={} offset={:#x} indirect={:#x} guessed={:#x} "
                                    "recorded=not recorded",
                                    GuessReadKindName(read.kind), read.bank_or_handle, read.offset,
                                    read.indirect, read.guessed_value);
                                ++listed;
                            }
                            continue;
                        }
                        if (*recorded_value == read.guessed_value) {
                            ++counts.matched;
                            ++program_counts.matched;
                            continue;
                        }
                        ++counts.differed;
                        ++program_counts.differed;
                        ++differing_reads;
                        if (listed < 16) {
                            details += details.empty() ? "" : " | ";
                            details += fmt::format(
                                "{} bank_or_handle={} offset={:#x} indirect={:#x} guessed={:#x} "
                                "recorded={:#x}",
                                GuessReadKindName(read.kind), read.bank_or_handle, read.offset,
                                read.indirect, read.guessed_value, *recorded_value);
                            ++listed;
                        }
                    }
                    for (const auto& [kind_bank, counts] : program_kind_counts) {
                        program_kind_counts_text +=
                            program_kind_counts_text.empty() ? "" : " | ";
                        program_kind_counts_text += fmt::format(
                            "{} bank_or_handle={} matched={} differed={} not_recorded={}",
                            GuessReadKindName(kind_bank.kind), kind_bank.bank_or_handle,
                            counts.matched, counts.differed, counts.not_recorded);
                    }

                    const auto update_pointer_mix = [&](bool indirect) {
                        for (u32 bank = 1; bank <= 4; ++bank) {
                            bool saw_value = false;
                            bool saw_pointer = false;
                            bool saw_not_pointer = false;
                            for (const auto& read : precache_env.GuessReads()) {
                                if (read.kind != (indirect ? VideoCommon::GuessReadKind::IndirectStoragePointer
                                                           : VideoCommon::GuessReadKind::StoragePointer) ||
                                    read.bank_or_handle != bank) {
                                    continue;
                                }
                                const auto recorded_value = recorded_env.RecordedValueFor(read);
                                if (!recorded_value) {
                                    continue;
                                }
                                saw_value = true;
                                if (*recorded_value != 0) {
                                    saw_pointer = true;
                                } else {
                                    saw_not_pointer = true;
                                }
                            }
                            if (!saw_value) {
                                continue;
                            }
                            auto& mix = (indirect ? indirect_pointer_mix : direct_pointer_mix)[bank - 1];
                            const bool mixed = saw_pointer && saw_not_pointer;
                            if (same) {
                                if (mixed) {
                                    ++mix.identical_mixed;
                                } else if (saw_pointer) {
                                    ++mix.identical_all_pointer;
                                } else {
                                    ++mix.identical_all_not_pointer;
                                }
                            } else {
                                if (mixed) {
                                    ++mix.different_mixed;
                                } else if (saw_pointer) {
                                    ++mix.different_all_pointer;
                                } else {
                                    ++mix.different_all_not_pointer;
                                }
                            }
                        }
                    };
                    update_pointer_mix(false);
                    update_pointer_mix(true);

                    struct ProgramNotPointerFlags {
                        bool has_null_direct{};
                        bool has_number_direct{};
                    };
                    std::map<u32, ProgramNotPointerFlags> not_pointer_flags;
                    size_t pointer_slots_now{};
                    size_t null_direct_slots{};
                    const auto pointer_slots = recorded_env.StoragePointerSlots();
                    for (const auto& slot : pointer_slots) {
                        if (slot.is_pointer) {
                            ++pointer_slots_now;
                            continue;
                        }
                        auto& counts = not_pointer_value_counts[slot.bank];
                        auto& flags = not_pointer_flags[slot.bank];
                        if (!slot.is_indirect) {
                            const auto value =
                                recorded_env.RecordedStoragePointerSlotValue(slot.bank, slot.offset);
                            if (!value) {
                                ++counts.direct_unrecorded;
                            } else if (*value == 0) {
                                ++counts.direct_null;
                                flags.has_null_direct = true;
                                ++null_direct_slots;
                            } else {
                                ++counts.direct_number;
                                flags.has_number_direct = true;
                            }
                        } else {
                            const auto holder =
                                recorded_env.RecordedStoragePointerSlotValue(slot.bank, slot.offset);
                            if (!holder) {
                                ++counts.indirect_holder_unrecorded;
                            } else if (*holder == 0) {
                                ++counts.indirect_holder_null;
                            } else {
                                ++counts.indirect_holder_set;
                            }
                        }
                    }
                    for (const auto& [bank, flags] : not_pointer_flags) {
                        auto& counts = not_pointer_value_counts[bank];
                        if (same) {
                            if (flags.has_null_direct) {
                                ++counts.identical_with_null;
                            }
                            if (flags.has_number_direct) {
                                ++counts.identical_with_number;
                            }
                        } else {
                            if (flags.has_null_direct) {
                                ++counts.different_with_null;
                            }
                            if (flags.has_number_direct) {
                                ++counts.different_with_number;
                            }
                        }
                    }
                    const size_t pointer_slots_if_null = pointer_slots_now + null_direct_slots;
                    if (pointer_slots_if_null > pointer_slots_if_null_max) {
                        pointer_slots_if_null_max = pointer_slots_if_null;
                        pointer_slots_if_null_now = pointer_slots_now;
                        pointer_slots_if_null_program = key.unique_hash;
                    }
                    if (pointer_slots_if_null > Shader::Info::MAX_SSBOS) {
                        ++pointer_slots_if_null_over_limit;
                    }

                    if (!same) {
                        LOG_INFO(Render_Vulkan,
                                 "Shader precache audit: different key={:016x} program={:016x} "
                                 "precache_words={} recorded_words={} precache_hash={:016x} "
                                 "recorded_hash={:016x} differing_guess_reads={} "
                                 "program_kind_counts=[{}] first16=[{}]",
                                 key.Hash(), key.unique_hash, precache_words.size(),
                                 recorded_words.size(), HashWords(precache_words),
                                 HashWords(recorded_words), differing_reads,
                                 program_kind_counts_text, details);

                        struct PointerSlotLists {
                            std::vector<std::string> direct_pointer;
                            std::vector<std::string> direct_not_pointer;
                            std::vector<std::string> indirect_pointer;
                            std::vector<std::string> indirect_not_pointer;
                        };
                        std::map<u32, PointerSlotLists> pointer_slots_by_bank;
                        for (const auto& slot : pointer_slots) {
                            auto& lists = pointer_slots_by_bank[slot.bank];
                            if (slot.is_indirect) {
                                if (slot.is_pointer) {
                                    lists.indirect_pointer.push_back(
                                        fmt::format("{:#x}+{:#x}", slot.offset, slot.indirect));
                                } else {
                                    const auto holder = recorded_env.RecordedStoragePointerSlotValue(
                                        slot.bank, slot.offset);
                                    const std::string holder_text =
                                        !holder     ? "unrecorded"
                                        : *holder == 0
                                            ? "null"
                                            : fmt::format("{:#x}", *holder);
                                    lists.indirect_not_pointer.push_back(fmt::format(
                                        "{:#x}+{:#x} holder={}", slot.offset, slot.indirect,
                                        holder_text));
                                }
                            } else {
                                if (slot.is_pointer) {
                                    lists.direct_pointer.push_back(fmt::format("{:#x}", slot.offset));
                                } else {
                                    const auto value = recorded_env.RecordedStoragePointerSlotValue(
                                        slot.bank, slot.offset);
                                    const std::string value_text =
                                        !value    ? "unrecorded"
                                        : *value == 0
                                            ? "null"
                                            : fmt::format("{:#x}", *value);
                                    lists.direct_not_pointer.push_back(
                                        fmt::format("{:#x}={}", slot.offset, value_text));
                                }
                            }
                        }
                        const auto format_list = [](const std::vector<std::string>& values) {
                            std::string text = "[";
                            for (size_t i = 0; i < values.size(); ++i) {
                                if (i != 0) {
                                    text += ", ";
                                }
                                text += values[i];
                            }
                            text += "]";
                            return text;
                        };
                        for (const auto& [bank, lists] : pointer_slots_by_bank) {
                            LOG_INFO(
                                Render_Vulkan,
                                "Shader precache audit: pointer slots program={:016x} bank={} "
                                "direct pointer={} not_pointer={} indirect pointer={} "
                                "not_pointer={}",
                                key.unique_hash, bank, format_list(lists.direct_pointer),
                                format_list(lists.direct_not_pointer),
                                format_list(lists.indirect_pointer),
                                format_list(lists.indirect_not_pointer));
                        }
                    }
                }
                audit_completed = true;
            } catch (const std::exception& exception) {
                LOG_INFO(Render_Vulkan,
                         "Shader precache audit: reading {} failed: {}, audit ended", path,
                         exception.what());
            }
        }

        if (audit_completed) {
            LOG_INFO(Render_Vulkan,
                     "Shader precache audit summary: file_entries={} with_recorded={} identical={} "
                     "different={} translation_failures={}",
                     file_entries, with_recorded, identical, different, translation_failures);
            for (const auto& [kind_bank, counts] : kind_counts) {
                LOG_INFO(Render_Vulkan,
                         "Shader precache audit guesses: kind={} bank_or_handle={} matched={} "
                         "differed={} not_recorded={}",
                         GuessReadKindName(kind_bank.kind), kind_bank.bank_or_handle, counts.matched,
                         counts.differed, counts.not_recorded);
            }
            for (u32 bank = 1; bank <= 4; ++bank) {
                const auto& direct = direct_pointer_mix[bank - 1];
                LOG_INFO(
                    Render_Vulkan,
                    "Shader precache audit pointer mix: direct bank={} identical(all_pointer={}, "
                    "all_not_pointer={}, mixed={}) different(all_pointer={}, all_not_pointer={}, "
                    "mixed={})",
                    bank, direct.identical_all_pointer, direct.identical_all_not_pointer,
                    direct.identical_mixed, direct.different_all_pointer,
                    direct.different_all_not_pointer, direct.different_mixed);
                const auto& indirect = indirect_pointer_mix[bank - 1];
                LOG_INFO(
                    Render_Vulkan,
                    "Shader precache audit pointer mix: indirect bank={} identical(all_pointer={}, "
                    "all_not_pointer={}, mixed={}) different(all_pointer={}, all_not_pointer={}, "
                    "mixed={})",
                    bank, indirect.identical_all_pointer, indirect.identical_all_not_pointer,
                    indirect.identical_mixed, indirect.different_all_pointer,
                    indirect.different_all_not_pointer, indirect.different_mixed);
            }
            for (const auto& [bank, counts] : not_pointer_value_counts) {
                if (counts.direct_null == 0 && counts.direct_number == 0 &&
                    counts.direct_unrecorded == 0 && counts.indirect_holder_null == 0 &&
                    counts.indirect_holder_set == 0 && counts.indirect_holder_unrecorded == 0) {
                    continue;
                }
                LOG_INFO(
                    Render_Vulkan,
                    "Shader precache audit: not_pointer values bank={} direct(null={}, number={}, "
                    "unrecorded={}) indirect_holder(null={}, set={}, unrecorded={}) "
                    "identical_programs(with_null={}, with_number={}) "
                    "different_programs(with_null={}, with_number={})",
                    bank, counts.direct_null, counts.direct_number, counts.direct_unrecorded,
                    counts.indirect_holder_null, counts.indirect_holder_set,
                    counts.indirect_holder_unrecorded, counts.identical_with_null,
                    counts.identical_with_number, counts.different_with_null,
                    counts.different_with_number);
            }
            LOG_INFO(Render_Vulkan,
                     "Shader precache audit: pointer slots if null counts: max={} program={:016x} "
                     "now={} over_limit={} limit={}",
                     pointer_slots_if_null_max, pointer_slots_if_null_program,
                     pointer_slots_if_null_now, pointer_slots_if_null_over_limit,
                     Shader::Info::MAX_SSBOS);
        }
    }

    AddIncompleteGraphics(state.incomplete_graphics, graphics_duplicates, disk_pipelines,
                          state.incomplete);
    // Records the load never chooses are read again at every boot. The serialization thread
    // rewrites the file without them, before it appends the pipelines built from now on: at once
    // for incomplete ones, else once the superseded ones take up an eighth of the file.
    u64 superseded_bytes{};
    for (const auto& record : state.copies) {
        superseded_bytes += record.end - record.begin;
    }
    for (const auto& duplicate : graphics_duplicates) {
        superseded_bytes += duplicate.record.end - duplicate.record.begin;
    }
    if (!stop_loading.stop_requested() &&
        (!state.incomplete.empty() ||
         (superseded_bytes != 0 && superseded_bytes >= record_begin / 8))) {
        auto removed{std::move(state.incomplete)};
        removed.insert(removed.end(), state.copies.begin(), state.copies.end());
        serialization_thread.QueueWork([filename = pipeline_cache_filename,
                                        version = cache_version,
                                        loaded_size = record_begin, records = std::move(removed),
                                        duplicates = std::move(graphics_duplicates), stop_loading,
                                        destroyed = serialization_stop.get_token()]() mutable {
            // Stopped by a cancelled load, or by the cache's destruction.
            std::stop_source stop;
            const std::stop_callback on_cancel{stop_loading, [&stop] { stop.request_stop(); }};
            const std::stop_callback on_destroy{destroyed, [&stop] { stop.request_stop(); }};
            if (stop.stop_requested()) {
                return;
            }
            AddEqualGraphicsKeys(filename, duplicates, records);
            VideoCommon::RemovePipelines(stop.get_token(), filename, version, loaded_size,
                                         std::move(records));
        });
    }

    // A cancelled load can leave build workers writing the driver cache while it is read; the
    // destructor saves it after they stop.
    if (use_vulkan_pipeline_cache && !stop_loading.stop_requested()) {
        if (!vulkan_pipeline_cache_filename.empty()) {
            SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                         cache_version);
        }
        size_t size = 0;
        if (const auto cache_hold = HoldMainPipelineCache(); vulkan_pipeline_cache) {
            vulkan_pipeline_cache.Read(&size, nullptr);
        }
        last_cache_size.store(size, std::memory_order_relaxed);
        g_driver_pipeline_cache_size.store(size, std::memory_order_relaxed);
        last_flush = std::chrono::steady_clock::now();
    }

    if (state.statistics) {
        state.statistics->Report();
    }
    if (precache && !stop_loading.stop_requested()) {
        PrecacheShaders(title_id, std::move(precache_graphics), std::move(precached_pipelines),
                        stop_loading, callback);
    }
    if (file_stages && !stop_loading.stop_requested()) {
        const bool before_start = BuildsBeforeStart(file_stages->Mode());
        file_stages->SetRecordNeutral(dynamic_features);
        file_stages->Start(
            title_id, device.GetDriverVersion(), device.GetDeviceID(),
            KeyFeaturesStamp(dynamic_features),
            before_start ? std::max<size_t>({num_pipeline_workers, 2,
                                             std::thread::hardware_concurrency() > 2
                                                 ? std::thread::hardware_concurrency() - 2
                                                 : 0})
                         : 2,
            [this](const FileStages::BuildInput& input, std::string& reason) {
                return BuildFileStage(input, reason);
            },
            stop_loading,
            [&callback](size_t done, size_t total) {
                if (callback) {
                    callback(VideoCore::LoadCallbackStage::Graphics, done, total);
                }
            },
            fmt::format("{} {} {}/{:#x} {}", Common::g_scm_desc, device.GetModelName(),
                        device.GetDriverName(), device.GetDriverVersion(),
                        Settings::IsDockedMode() ? "docked" : "handheld"));
        if (before_start && !stop_loading.stop_requested()) {
            BuildRecordedPipelines(stop_loading, callback);
        }
        // DUFOLIUM_GRAPHICS_RECORDS_OVERLAP: the rest built while the records linked.
        file_stages->FinishBeforeStart(stop_loading, [&callback](size_t done, size_t total) {
            if (callback) {
                callback(VideoCore::LoadCallbackStage::Graphics, done, total);
            }
        });
    }
    if (stop_loading.stop_requested()) {
        background_pipelines.Stop();
    } else {
        background_pipelines.Start(std::clamp<size_t>(num_pipeline_workers / 4, 1, 2));
    }
}

void PipelineCache::ProbeDriverWarm(const std::filesystem::path& warm_file) {
    constexpr size_t MaxProbes = 8;
    size_t hits = 0;
    size_t misses = 0;
    size_t errors = 0;
    size_t read = 0;
    const auto begin = std::chrono::steady_clock::now();
    try {
        std::ifstream file(warm_file, std::ios::binary | std::ios::ate);
        if (!file) {
            LOG_INFO(Render_Vulkan, "Shader precache driver probe: no precache file");
            return;
        }
        file.exceptions(std::ifstream::failbit);
        const auto end{file.tellg()};
        file.seekg(0, std::ios::beg);
        std::array<char, 8> magic;
        u32 version{};
        file.read(magic.data(), magic.size())
            .read(reinterpret_cast<char*>(&version), sizeof(version));
        constexpr std::array<char, 8> expected_magic{'y', 'u', 'z', 'u', 'c', 'a', 'c', 'h'};
        if (magic != expected_magic || version != BASE_CACHE_VERSION) {
            LOG_INFO(Render_Vulkan, "Shader precache driver probe: precache file of another "
                                    "version");
            return;
        }
        while (file.tellg() != end && hits + misses + errors < MaxProbes) {
            u32 num_envs{};
            file.read(reinterpret_cast<char*>(&num_envs), sizeof(num_envs));
            FileEnvironment env;
            env.Deserialize(file, end);
            ComputePipelineCacheKey key;
            file.read(reinterpret_cast<char*>(&key), sizeof(key));
            ++read;
            if (num_envs != 1 || env.ShaderStage() != Shader::Stage::Compute ||
                compute_cache.contains(key)) {
                continue; // a program built this boot hits whatever the cache had before
            }
            static const GuessMissing guess{};
            env.SetGuessMissing(&guess);
            ShaderPools pools;
            ComputePipeline::probe = ComputePipeline::Probe::Probing;
            (void)CreateComputePipeline(pools, key, env, nullptr, false);
            switch (ComputePipeline::probe) {
            case ComputePipeline::Probe::Hit:
                ++hits;
                break;
            case ComputePipeline::Probe::Miss:
                ++misses;
                break;
            default:
                ++errors; // translation failed, or the driver said something else
                break;
            }
            ComputePipeline::probe = ComputePipeline::Probe::Off;
        }
    } catch (const std::exception& e) {
        ComputePipeline::probe = ComputePipeline::Probe::Off;
        LOG_INFO(Render_Vulkan, "Shader precache driver probe: reading failed: {}", e.what());
    }
    LOG_INFO(Render_Vulkan,
             "Shader precache driver probe: {} hits, {} misses, {} other of {} probed ({} "
             "entries read), {:.1f} ms",
             hits, misses, errors, hits + misses + errors, read,
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                 .count());
}

namespace {
/// DUFOLIUM_TEST_PRECACHE_SIDE_DEVICE=1 (off when unset or 0): the precache's compute builds run
/// on a second logical device, whose pipeline cache is merged into the main one and which is
/// destroyed when the precache ends, so what the driver keeps of each built-and-destroyed
/// pipeline goes back with it.
bool PrecacheSideDeviceOn() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PRECACHE_SIDE_DEVICE");
        const bool result = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(Render_Vulkan,
                 "Precache side device: {} (DUFOLIUM_TEST_PRECACHE_SIDE_DEVICE={})",
                 result ? "on, compute precache builds on a second device destroyed after"
                        : "off",
                 value != nullptr ? value : "unset");
        return result;
    }();
    return on;
}

/// The side device's pipeline cache while this thread builds a precache job on it.
thread_local vk::PipelineCache* precache_side_cache{};

/// Puts this thread on the side device for one job, and back whatever the job does.
class PrecacheSideScope {
public:
    PrecacheSideScope(const vk::Device* side, vk::PipelineCache* cache) : on{side != nullptr} {
        if (on) {
            Device::SetThreadSideLogical(side);
            precache_side_cache = cache;
        }
    }
    ~PrecacheSideScope() {
        if (on) {
            precache_side_cache = nullptr;
            Device::SetThreadSideLogical(nullptr);
        }
    }
    PrecacheSideScope(const PrecacheSideScope&) = delete;
    PrecacheSideScope& operator=(const PrecacheSideScope&) = delete;

private:
    bool on;
};

std::vector<char> ReadPipelineCacheData(const vk::PipelineCache& cache) {
    std::vector<char> data;
    if (!cache) {
        return data;
    }
    size_t size = 0;
    if (cache.Read(&size, nullptr) != VK_SUCCESS || size == 0) {
        return data;
    }
    data.resize(size);
    if (cache.Read(&size, data.data()) != VK_SUCCESS) {
        data.clear();
        return data;
    }
    data.resize(size);
    return data;
}
} // Anonymous namespace

void PipelineCache::PrecacheShaders(u64 title_id, std::vector<PrecacheJob> jobs,
                                    std::unordered_set<u64> precached, std::stop_token stop_loading,
                                    const VideoCore::DiskResourceLoadCallback& callback) {
    static_cast<void>(PrecacheSideDeviceOn()); // the echo, whether or not jobs come
    static_cast<void>(PipelineCacheRebaseMode());
    namespace ShaderWarm = VideoCommon::ShaderWarm;
    const size_t graphics_jobs = jobs.size();
    const std::filesystem::path warm_file = ShaderWarm::ComputeWarmPath(title_id);
    const std::string path = Common::FS::PathToUTF8String(warm_file);
    // The compute marker also follows the shipped compute table: a new one translates programs
    // differently, so its builds are new to the driver cache.
    const u64 compute_token = [&] {
        u64 token = ShaderWarm::DriverCacheToken(title_id);
        if (token == 0) {
            return token; // DUFOLIUM_WARM_MARKER_DRIVER_ONLY
        }
        const auto dir = Common::Profiles::Dir(title_id);
        std::ifstream table(dir / Common::Profiles::FileName(dir, Common::Profiles::Table::Compute,
                                                             true),
                            std::ios::binary);
        if (table) {
            const std::string bytes{std::istreambuf_iterator<char>(table),
                                    std::istreambuf_iterator<char>()};
            token ^= Common::CityHash64(bytes.data(), bytes.size());
        }
        return token == 0 ? u64{1} : token;
    }();
    const auto stamp = [&](u64 entries) {
        return ShaderWarm::CurrentWarmStamp(warm_file, entries, device.GetDriverVersion(),
                                            device.GetDeviceID(), cache_version, compute_token);
    };
    // DUFOLIUM_PRECACHE_DRIVER_PROBE=1 (log only): up to 8 programs of the precache file not in
    // the emulator's disk cache are asked of the driver's cache alone (FAIL_ON_PIPELINE_COMPILE_
    // REQUIRED). Misses mean the driver no longer has the precache's builds (a wiped or evicted
    // Mesa cache) whatever the marker says.
    if (const char* const value = std::getenv("DUFOLIUM_PRECACHE_DRIVER_PROBE");
        value != nullptr && value[0] == '1') {
        ProbeDriverWarm(warm_file);
    }
    // Compute programs of the precache file, unless a matching marker says they were built.
    size_t file_entries = 0;
    bool compute_pending = false;
    std::error_code ec;
    const auto current = stamp(0);
    const auto marker = ShaderWarm::ReadWarmMarker(warm_file);
    const bool marker_done = current && marker && marker->Matches(*current);
    // DUFOLIUM_COMPUTE_PRECACHE_ANSWERS: variants play recorded since are built even when the
    // guessed programs are done.
    const bool answers_on = ComputePrecacheAnswersEnabled();
    const bool answers_pending = answers_on && GetComputeAnswers().AnyUnbuilt();
    size_t answer_jobs = 0;
    size_t answered_programs = 0;
    size_t answer_shape_changes = 0;
    size_t answers_in_file = 0;
    size_t answers_in_disk_cache = 0;
    std::vector<u64> warm_sample;
    std::unordered_set<u64> file_programs;
    // Queues the unbuilt answered variants of one program, built from `base` (a precache file
    // entry, or with clear_reads a disk cache record whose own reads are play's last variant).
    const auto queue_answered_variants = [&](const ComputePipelineCacheKey& key,
                                             const FileEnvironment& base, bool clear_reads) {
        auto variants = GetComputeAnswers().Unbuilt(key.unique_hash);
        answered_programs += variants.empty() ? 0 : 1;
        for (auto& variant : variants) {
            // Play's dispatch shape, which keys its pipeline and sizes its SPIR-V.
            ComputePipelineCacheKey variant_key = key;
            variant_key.shared_memory_size = variant.shape.shared_memory_size;
            variant_key.workgroup_size = variant.shape.workgroup_size;
            if (variant_key != key) {
                if (compute_cache.contains(variant_key)) {
                    continue; // built above from the disk cache
                }
                ++answer_shape_changes;
            }
            ++answer_jobs;
            jobs.push_back(
                {0, [this, variant_key, variant_env = base, clear_reads,
                     reads = std::move(variant.reads), shape = variant.shape,
                     variant_hash = variant.hash]() mutable {
                     static const GuessMissing guess{};
                     if (clear_reads) {
                         variant_env.ClearRecordedReads();
                     }
                     variant_env.SetComputeShape(shape.local_memory_size,
                                                 shape.shared_memory_size, shape.workgroup_size);
                     variant_env.AddReads(reads);
                     variant_env.SetGuessMissing(&guess);
                     if (ComputeFingerprintOn()) {
                         LOG_INFO(Render_Vulkan,
                                  "Compute fingerprint {:016x}: precache variant reads {:016x}{}",
                                  variant_key.unique_hash, variant_hash,
                                  clear_reads ? " (from the disk cache record)" : "");
                     }
                     ShaderPools pools;
                     const bool built =
                         CreateComputePipeline(pools, variant_key, variant_env, nullptr, false)
                             .pipeline != nullptr;
                     if (built) {
                         GetComputeAnswers().MarkBuilt(variant_key.unique_hash, variant_hash);
                     }
                     return built;
                 }});
        }
    };
    if (!std::filesystem::exists(warm_file, ec)) {
        LOG_INFO(Render_Vulkan, "Shader precache: no precache file at {}", path);
    } else if (marker_done && !answers_pending) {
        LOG_INFO(Render_Vulkan, "Shader precache: compute programs already done for this driver");
    } else {
        // Read the whole file here (its own reader: the disk cache loader deletes files it rejects).
        try {
            std::ifstream file(warm_file, std::ios::binary | std::ios::ate);
            file.exceptions(std::ifstream::failbit);
            const auto end{file.tellg()};
            file.seekg(0, std::ios::beg);
            std::array<char, 8> magic;
            u32 version{};
            file.read(magic.data(), magic.size())
                .read(reinterpret_cast<char*>(&version), sizeof(version));
            constexpr std::array<char, 8> expected_magic{'y', 'u', 'z', 'u', 'c', 'a', 'c', 'h'};
            // Same header as the audit path: the builder writes the base version.
            if (magic != expected_magic || version != BASE_CACHE_VERSION) {
                LOG_WARNING(Render_Vulkan, "Shader precache: {} is not a version {} file", path,
                            BASE_CACHE_VERSION);
                throw std::runtime_error("wrong version");
            }
            while (file.tellg() != end) {
                u32 num_envs{};
                file.read(reinterpret_cast<char*>(&num_envs), sizeof(num_envs));
                FileEnvironment env;
                env.Deserialize(file, end);
                if (num_envs != 1 || env.ShaderStage() != Shader::Stage::Compute) {
                    LOG_WARNING(Render_Vulkan, "Shader precache: unexpected entry in {}", path);
                    throw std::runtime_error("unexpected entry");
                }
                ComputePipelineCacheKey key;
                file.read(reinterpret_cast<char*>(&key), sizeof(key));
                ++file_entries;
                if (answers_on) {
                    file_programs.insert(key.unique_hash);
                    if (warm_sample.size() < 5) {
                        warm_sample.push_back(key.unique_hash);
                    }
                    answers_in_file += GetComputeAnswers().HasProgram(key.unique_hash) ? 1 : 0;
                }
                // Programs already in the disk cache were built above; leave them out.
                if (compute_cache.contains(key)) {
                    if (ComputeFingerprintOn()) {
                        LOG_INFO(Render_Vulkan,
                                 "Compute fingerprint {:016x}: precache file entry already built "
                                 "from the disk cache",
                                 key.unique_hash);
                    }
                    answers_in_disk_cache +=
                        answers_on && GetComputeAnswers().HasProgram(key.unique_hash) ? 1 : 0;
                    continue;
                }
                if (answers_on) {
                    if (ComputeFingerprintOn()) {
                        LOG_INFO(Render_Vulkan,
                                 "Compute fingerprint {:016x}: precache file entry, shared {} "
                                 "workgroup {}x{}x{}, in answers {}, {} unbuilt variants",
                                 key.unique_hash, key.shared_memory_size, key.workgroup_size[0],
                                 key.workgroup_size[1], key.workgroup_size[2],
                                 GetComputeAnswers().HasProgram(key.unique_hash),
                                 GetComputeAnswers().Unbuilt(key.unique_hash).size());
                    }
                    queue_answered_variants(key, env, false);
                }
                if (marker_done) {
                    continue; // the guessed translation was built by an earlier boot
                }
                jobs.push_back({0, [this, key, env = std::move(env)]() mutable {
                                    static const GuessMissing guess{};
                                    env.SetGuessMissing(&guess);
                                    ShaderPools pools;
                                    return CreateComputePipeline(pools, key, env, nullptr, false)
                                               .pipeline != nullptr;
                                }});
            }
            compute_pending = !marker_done;
            if (answers_on) {
                LOG_INFO(Render_Vulkan,
                         "Shader precache: {} compute variants from play's answers for {} "
                         "programs ({} with play's dispatch shape instead of the file's); "
                         "{} answered programs in the file, {} of them in the disk cache",
                         answer_jobs, answered_programs, answer_shape_changes, answers_in_file,
                         answers_in_disk_cache);
                // Answered programs the precache file doesn't hold: none of their variants can
                // be built here (no code), so play builds them at their first dispatch.
                if (const auto missing = GetComputeAnswers().ProgramsNotIn(file_programs);
                    !missing.empty()) {
                    LOG_INFO(Render_Vulkan,
                             "Shader precache: {} answered compute programs are not in the "
                             "precache file and are not built here: {:016x}",
                             missing.size(),
                             fmt::join(missing.begin(),
                                       missing.begin() +
                                           static_cast<std::ptrdiff_t>(
                                               (std::min)(missing.size(), size_t{40})),
                                       " "));
                }
                if (answers_in_file == 0) {
                    const auto table_sample = GetComputeAnswers().SampleKeys(5);
                    LOG_INFO(Render_Vulkan,
                             "Shader precache: no answered program in the file; file keys "
                             "{:016x}, table keys {:016x}",
                             fmt::join(warm_sample, " "), fmt::join(table_sample, " "));
                }
            }
        } catch (const std::exception& e) {
            LOG_WARNING(Render_Vulkan, "Shader precache: reading {} failed: {}", path, e.what());
            jobs.resize(graphics_jobs);
            file_entries = 0;
        }
    }
    // Answered programs the file lacks, from this device's own disk cache records.
    if (answers_on && answers_pending && !local_answered_compute.empty()) {
        const size_t jobs_before = jobs.size();
        size_t local_programs = 0;
        for (const auto& [hash, record] : local_answered_compute) {
            if (file_programs.contains(hash)) {
                continue;
            }
            const size_t before = jobs.size();
            queue_answered_variants(record.first, record.second, true);
            local_programs += jobs.size() != before ? 1 : 0;
        }
        LOG_INFO(Render_Vulkan,
                 "Shader precache: {} answered variants of {} programs not in the precache file, "
                 "from the disk cache's records",
                 jobs.size() - jobs_before, local_programs);
    }
    local_answered_compute.clear();
    if (jobs.empty() && !compute_pending) {
        LOG_INFO(Render_Vulkan, "Shader precache: nothing to precache");
        return;
    }

    const auto begin = std::chrono::steady_clock::now();
    // Q13 of DUFOLIUM_TEST_MEMORY_HOLDERS_METER: what the build-and-destroy precache leaves in
    // the driver's GPU memory.
    const bool meter_on = Common::MemoryHoldersMeter::Enabled();
    const std::optional<u64> kgsl_begin =
        meter_on ? Common::GetProcessKgslBytes() : std::nullopt;
    const u64 pipelines_begin = meter_on ? vk::ReadObjectCensusTotals().pipelines : 0;
    const size_t num_threads = 4;
    // DUFOLIUM_TEST_PRECACHE_SIDE_DEVICE: compute jobs (after the graphics ones) build on a side
    // device. Graphics jobs stay on the main one: their libraries and render passes are shared.
    std::unique_ptr<Device::SideLogical> side;
    vk::PipelineCache side_cache;
    const std::optional<u64> kgsl_side_begin =
        jobs.size() > graphics_jobs && PrecacheSideDeviceOn() ? Common::GetProcessKgslBytes()
                                                              : std::nullopt;
    if (jobs.size() > graphics_jobs && PrecacheSideDeviceOn()) {
        side = device.CreateSideLogical();
        if (side) {
            // Starts from the main cache, so a program the main cache holds is a hit here too.
            const std::vector<char> initial = [this] {
                const auto cache_hold = HoldMainPipelineCache();
                return ReadPipelineCacheData(vulkan_pipeline_cache);
            }();
            try {
                side_cache = side->logical.CreatePipelineCache({
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .initialDataSize = initial.size(),
                    .pInitialData = initial.empty() ? nullptr : initial.data(),
                });
            } catch (const vk::Exception& exception) {
                LOG_WARNING(Render_Vulkan, "Precache side device: no pipeline cache ({})",
                            exception.what());
                side.reset();
            }
        }
        LOG_INFO(Render_Vulkan,
                 "Precache side device: {} for {} compute jobs (main cache {} bytes in)",
                 side ? "made" : "not made, the main device builds them",
                 jobs.size() - graphics_jobs,
                 side ? [this] {
                     const auto cache_hold = HoldMainPipelineCache();
                     size_t size = 0;
                     if (vulkan_pipeline_cache) { // none where Mesa's disk cache is used
                         vulkan_pipeline_cache.Read(&size, nullptr);
                     }
                     return size;
                 }()
                      : size_t{0});
    }
    const vk::Device* const side_logical = side ? &side->logical : nullptr;
    vk::PipelineCache* const side_cache_ptr = side ? &side_cache : nullptr;
    std::vector<u8> built(jobs.size());
    std::atomic<size_t> next{};
    std::atomic<size_t> done{};
    std::atomic<bool> cancel{false};
    bool skipped = false;
    LOG_INFO(Render_Vulkan,
             "Shader precache: {} cached graphics pipelines and {} of {} compute programs to "
             "build on {} threads",
             graphics_jobs, jobs.size() - graphics_jobs, file_entries, num_threads);
    if (!jobs.empty()) {
        std::vector<std::jthread> threads;
        for (size_t thread = 0; thread < num_threads; ++thread) {
            threads.emplace_back([&jobs, &built, &next, &done, &cancel, graphics_jobs,
                                  side_logical, side_cache_ptr] {
                Common::SetCurrentThreadName("VkShaderPrecache");
                while (!cancel.load(std::memory_order_relaxed)) {
                    const size_t index = next.fetch_add(1);
                    if (index >= jobs.size()) {
                        break;
                    }
                    try {
                        const bool on_side = side_logical != nullptr && index >= graphics_jobs;
                        const PrecacheSideScope scope{on_side ? side_logical : nullptr,
                                                      on_side ? side_cache_ptr : nullptr};
                        // Built and destroyed here: only the driver's cache keeps it.
                        built[index] = jobs[index].build();
                    } catch (const std::exception& e) {
                        LOG_DEBUG(Render_Vulkan, "Shader precache: {}", e.what());
                    }
                    jobs[index].build = {};
                    done.fetch_add(1);
                }
            });
        }
        auto next_report = std::chrono::steady_clock::now() + std::chrono::seconds{10};
        while (done < jobs.size()) {
            if (stop_loading.stop_requested() || ShaderWarm::TakeSkipWarm()) {
                // Every thread stops after its current build; the scope end joins them.
                cancel = true;
                skipped = true;
                break;
            }
            if (std::chrono::steady_clock::now() >= next_report) {
                const size_t completed = done.load(std::memory_order_relaxed);
                LOG_INFO(Render_Vulkan, "Shader precache progress: {} built, {} attempted, {} left",
                         std::count(built.begin(), built.end(), u8{1}), completed,
                         jobs.size() - std::min(jobs.size(), completed));
                next_report += std::chrono::seconds{10};
            }
            if (callback) {
                callback(VideoCore::LoadCallbackStage::Compute, done, jobs.size());
            }
            std::this_thread::sleep_for(std::chrono::milliseconds{100});
        }
    }
    if (side) {
        // Every precache thread has joined: nothing uses the side device any more.
        const std::vector<char> side_data = ReadPipelineCacheData(side_cache);
        bool merged = false;
        bool main_cache = false;
        // With Mesa's disk cache (no cache file), the main cache object exists only for
        // DUFOLIUM_DRIVER_CACHE_OBJECT or PIPELINE_CACHE_REBASE, and the side device's builds are
        // already in the disk cache: a merge would load every compute program into the main
        // device for its whole life. Dropped, as with no main cache.
        const bool disk_backed = vulkan_pipeline_cache_filename.empty();
        if (const auto cache_hold = HoldMainPipelineCache(); vulkan_pipeline_cache) {
            main_cache = !disk_backed;
            if (!disk_backed && !side_data.empty()) {
                try {
                    const vk::PipelineCache carrier = device.GetLogical().CreatePipelineCache({
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                        .pNext = nullptr,
                        .flags = 0,
                        .initialDataSize = side_data.size(),
                        .pInitialData = side_data.data(),
                    });
                    merged = vulkan_pipeline_cache.Merge(*carrier) == VK_SUCCESS;
                } catch (const vk::Exception& exception) {
                    LOG_WARNING(Render_Vulkan, "Precache side device: merge failed ({})",
                                exception.what());
                }
            }
        }
        const std::optional<u64> kgsl_before_destroy = Common::GetProcessKgslBytes();
        side_cache.reset();
        side.reset();
        const std::optional<u64> kgsl_after_destroy = Common::GetProcessKgslBytes();
        const auto mib = [](std::optional<u64> bytes) { return bytes.value_or(0) >> 20; };
        LOG_INFO(Render_Vulkan,
                 "Precache side device: destroyed; its cache {} bytes {} the main cache; kgsl "
                 "{} MiB at the start, {} MiB before the destroy, {} MiB after",
                 side_data.size(),
                 merged ? "merged into"
                        : (main_cache ? "NOT merged into"
                                      : (disk_backed ? "dropped (Mesa's disk cache has it), not "
                                                       "merged into"
                                                     : "dropped, no")),
                 mib(kgsl_side_begin), mib(kgsl_before_destroy), mib(kgsl_after_destroy));
    }
    const size_t total_built = static_cast<size_t>(std::count(built.begin(), built.end(), u8{1}));
    if (compute_pending && !skipped) {
        if (const auto stamp_done = stamp(file_entries)) {
            ShaderWarm::WriteWarmMarker(warm_file, *stamp_done);
        }
    }
    if (answers_on) {
        GetComputeAnswers().SaveIfDirty();
    }
    const size_t precached_before = precached.size();
    for (size_t index = 0; index < graphics_jobs; ++index) {
        if (built[index]) {
            precached.insert(jobs[index].graphics_hash);
        }
    }
    if (precached.size() != precached_before) {
        ShaderWarm::WritePrecachedPipelines(
            PrecachedPipelinesFile(title_id, cache_version, base_cache_version),
            {device.GetDriverVersion(), device.GetDeviceID(), cache_version,
             ShaderWarm::DriverCacheToken(title_id)},
            precached);
    }
    if (!stop_loading.stop_requested() && total_built != 0) {
        // Without this, the builds reach the file only at the next boot, game change or clean
        // close, and are lost if the app ends otherwise.
        QueueVulkanPipelineCacheSave();
    }
    if (!stop_loading.stop_requested()) {
        QueueVulkanPipelineCacheRebase("after the shader precache");
    }
    if (meter_on) {
        const std::optional<u64> kgsl_end = Common::GetProcessKgslBytes();
        LOG_INFO(Render_Vulkan,
                 "Memory holders Q13: shader precache kgsl {} MiB before, {} MiB after ({:+} "
                 "MiB); live pipelines {} before, {} after; {} jobs run",
                 kgsl_begin.value_or(0) >> 20, kgsl_end.value_or(0) >> 20,
                 (static_cast<s64>(kgsl_end.value_or(0)) - static_cast<s64>(kgsl_begin.value_or(0))) /
                     (s64{1} << 20),
                 pipelines_begin, vk::ReadObjectCensusTotals().pipelines, done.load());
    }
    LOG_INFO(Render_Vulkan, "Shader precache: {}, {} built, {} failed, {} not reached, {:.1f} s",
             stop_loading.stop_requested() ? "stopped" : (skipped ? "skipped" : "finished"),
             total_built, done - total_built, jobs.size() - std::min(jobs.size(), done.load()),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
}

void PipelineCache::QueueVulkanPipelineCacheFlush() {
    if (use_vulkan_pipeline_cache && vulkan_pipeline_cache_filename.empty() &&
        PipelineCacheRebaseMode() == 2) {
        // Mesa's disk cache mode has no timed flush: rebase at most once a minute instead.
        static std::atomic<s64> last_rebase_s{};
        const s64 now_s = std::chrono::duration_cast<std::chrono::seconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count();
        s64 last = last_rebase_s.load(std::memory_order_relaxed);
        if (now_s - last >= 60 &&
            last_rebase_s.compare_exchange_strong(last, now_s, std::memory_order_relaxed)) {
            QueueVulkanPipelineCacheRebase("a minute after the last");
        }
    }
    if (!use_vulkan_pipeline_cache || vulkan_pipeline_cache_filename.empty()) {
        return;
    }
    if (++pipelines_since_flush < VULKAN_CACHE_FLUSH_PIPELINES) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const auto megabytes = last_cache_size.load(std::memory_order_relaxed) / (1024 * 1024);
    const std::chrono::seconds interval{
        std::max<size_t>(VULKAN_CACHE_FLUSH_MIN_SECONDS, megabytes)};
    if (last_flush.time_since_epoch().count() != 0 && now - last_flush < interval) {
        return;
    }
    if (flush_in_flight.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    // DUFOLIUM_PCACHE_FLUSH_GATE=<MiB> (1 = 1024): a timed flush in play copies the whole
    // driver cache through RAM. It is skipped while MemAvailable is under twice the cache plus
    // the margin, and when the cache size did not change since it was last written. The exit
    // and precache saves still run.
    static const u64 flush_gate_margin = [] {
        const char* const value = std::getenv("DUFOLIUM_PCACHE_FLUSH_GATE");
        if (value == nullptr || value[0] == '\0' || value[0] == '0') {
            return u64{0};
        }
        const u64 mib = std::strtoull(value, nullptr, 10);
        return (mib <= 1 ? u64{1024} : mib) << 20;
    }();
    if (flush_gate_margin != 0) {
        static std::atomic<u32> gate_skips{};
        const u64 cache_bytes = last_cache_size.load(std::memory_order_relaxed);
        const auto available = DriverBuildGate::ReadRecentMemAvailableBytes();
        if (available && *available < cache_bytes * 2 + flush_gate_margin) {
            const u32 skips = gate_skips.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((skips & (skips - 1)) == 0) {
                LOG_INFO(Render_Vulkan,
                         "Driver pipeline cache flush put off: {} MiB available, cache {} MiB "
                         "(DUFOLIUM_PCACHE_FLUSH_GATE, {} times)",
                         *available >> 20, cache_bytes >> 20, skips);
            }
            return;
        }
    }
    pipelines_since_flush = 0;
    last_flush = now;
    serialization_thread.QueueWork([this] {
        if (flush_gate_margin != 0) {
            size_t current = 0;
            vulkan_pipeline_cache.Read(&current, nullptr);
            if (current != 0 && current == last_cache_size.load(std::memory_order_relaxed)) {
                flush_in_flight.store(false, std::memory_order_release);
                return;
            }
        }
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     cache_version);
        size_t size = 0;
        vulkan_pipeline_cache.Read(&size, nullptr);
        last_cache_size.store(size, std::memory_order_relaxed);
        g_driver_pipeline_cache_size.store(size, std::memory_order_relaxed);
        if (PipelineCacheRebaseMode() == 2) {
            RebaseVulkanPipelineCache("after a timed cache flush");
        }
        flush_in_flight.store(false, std::memory_order_release);
    });
}

void PipelineCache::QueueVulkanPipelineCacheRebase(const char* when) {
    if (PipelineCacheRebaseMode() == 0 || !use_vulkan_pipeline_cache) {
        return;
    }
    serialization_thread.QueueWork([this, when] { RebaseVulkanPipelineCache(when); });
}

void PipelineCache::RebaseVulkanPipelineCache(const char* when) {
    if (PipelineCacheRebaseMode() == 0 || serialization_stop.stop_requested()) {
        return;
    }
    const auto resident_mib = [] { // VmRSS, 0 where /proc/self/status can't be read
        std::ifstream status("/proc/self/status");
        std::string line;
        while (std::getline(status, line)) {
            if (line.starts_with("VmRSS:")) {
                return std::strtoull(line.c_str() + 6, nullptr, 10) >> 10;
            }
        }
        return 0ULL;
    };
    const auto mib = [](std::optional<u64> bytes) { return bytes.value_or(0) >> 20; };
    const auto begin = std::chrono::steady_clock::now();
    const std::optional<u64> kgsl_before = Common::GetProcessKgslBytes();
    const u64 resident_before = resident_mib();
    // Read under a shared hold: builds go on meanwhile. What they add after this read stays only
    // in the old object and is built again on its next use. With no cache file, Mesa's disk cache
    // backs every lookup, so the new object starts empty.
    const bool disk_backed = vulkan_pipeline_cache_filename.empty();
    std::vector<char> data;
    if (!disk_backed) {
        const auto cache_hold = HoldMainPipelineCache();
        data = ReadPipelineCacheData(vulkan_pipeline_cache);
    }
    if (!vulkan_pipeline_cache || (!disk_backed && data.empty())) {
        LOG_WARNING(Render_Vulkan, "Pipeline cache rebase ({}): no cache data, kept as it was",
                    when);
        return;
    }
    vk::PipelineCache fresh;
    try {
        fresh = device.GetLogical().CreatePipelineCache({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .initialDataSize = data.size(),
            .pInitialData = data.data(),
        });
    } catch (const vk::Exception& exception) {
        LOG_WARNING(Render_Vulkan, "Pipeline cache rebase ({}): new cache failed ({}), kept as "
                    "it was", when, exception.what());
        return;
    }
    const size_t data_bytes = data.size();
    data = {};
    const auto swap_begin = std::chrono::steady_clock::now();
    {
        // Waits for builds in the driver to finish; new ones wait here for the swap only.
        std::unique_lock swap_lock{MainPipelineCacheMutex()};
        std::swap(vulkan_pipeline_cache, fresh);
    }
    Common::SwitchUse::Add(Common::SwitchUse::Id::PipelineCacheRebase);
    const auto swap_end = std::chrono::steady_clock::now();
    const std::optional<u64> kgsl_before_destroy = Common::GetProcessKgslBytes();
    fresh.reset(); // the old cache object: its programs go unless a live pipeline holds them
    GraphicsPipeline::NotePvtmemCacheRebased(); // DUFOLIUM_TEST_PVTMEM_REMAKE
    const std::optional<u64> kgsl_after = Common::GetProcessKgslBytes();
    const u64 resident_after = resident_mib();
    const auto ms = [](auto duration) {
        return std::chrono::duration<double, std::milli>(duration).count();
    };
    LOG_INFO(Render_Vulkan,
             "Pipeline cache rebase ({}): {} MiB of cache data{}; kgsl {} MiB before, {} MiB "
             "before the old cache went, {} MiB after ({:+} MiB); resident {} -> {} MiB ({:+} "
             "MiB); swap waited {:.1f} ms, {:.1f} ms in all",
             when, data_bytes >> 20, disk_backed ? " (empty, Mesa's disk cache backs it)" : "",
             mib(kgsl_before), mib(kgsl_before_destroy), mib(kgsl_after),
             (static_cast<s64>(kgsl_after.value_or(0)) -
              static_cast<s64>(kgsl_before_destroy.value_or(0))) /
                 (s64{1} << 20),
             resident_before, resident_after,
             static_cast<s64>(resident_after) - static_cast<s64>(resident_before),
             ms(swap_end - swap_begin), ms(std::chrono::steady_clock::now() - begin));
}

void PipelineCache::QueueVulkanPipelineCacheSave() {
    if (!use_vulkan_pipeline_cache || vulkan_pipeline_cache_filename.empty()) {
        return;
    }
    // Not skipped when a timed flush is in flight: that one may have read the cache before the
    // stage's last builds. The serialization thread runs the two one after the other.
    serialization_thread.QueueWork([this] {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     cache_version);
        size_t size = 0;
        vulkan_pipeline_cache.Read(&size, nullptr);
        last_cache_size.store(size, std::memory_order_relaxed);
        g_driver_pipeline_cache_size.store(size, std::memory_order_relaxed);
        LOG_INFO(Render_Vulkan, "Driver pipeline cache saved after the shader precache, {} bytes",
                 size);
    });
}

namespace {
// DUFOLIUM_PIPELINE_DIFF=1: for a new graphics pipeline whose shaders an earlier one uses too,
// log which parts of the fixed state differ from that one (finds state that splits the same
// draws into many pipelines, each translated on the GPU thread).
void ReportNewPipelineKey(const GraphicsPipelineCacheKey& key) {
    static const bool enabled = std::getenv("DUFOLIUM_PIPELINE_DIFF") != nullptr;
    if (!enabled) {
        return;
    }
    static std::unordered_map<u64, GraphicsPipelineCacheKey> last_by_shaders;
    static u32 logged{};
    const u64 shaders = Common::CityHash64(reinterpret_cast<const char*>(key.unique_hashes.data()),
                                           sizeof(key.unique_hashes));
    const auto [it, first] = last_by_shaders.try_emplace(shaders, key);
    if (first) {
        return;
    }
    const FixedPipelineState& now = key.state;
    const FixedPipelineState& before = it->second.state;
    std::string diffs;
    if (now.raw1 != before.raw1) diffs += fmt::format(" raw1^{:#x}", now.raw1 ^ before.raw1);
    if (now.raw2 != before.raw2) diffs += fmt::format(" raw2^{:#x}", now.raw2 ^ before.raw2);
    if (now.color_formats != before.color_formats) {
        diffs += fmt::format(" color_formats {:02x} -> {:02x}", fmt::join(before.color_formats, ""),
                             fmt::join(now.color_formats, ""));
    }
    if (now.alpha_test_ref != before.alpha_test_ref) {
        diffs += fmt::format(" alpha_test_ref {:#x} -> {:#x} (func {})", before.alpha_test_ref,
                             now.alpha_test_ref, now.alpha_test_func.Value());
    }
    if (now.point_size != before.point_size) {
        diffs += fmt::format(" point_size {:#x} -> {:#x}", before.point_size, now.point_size);
    }
    if (now.viewport_swizzles != before.viewport_swizzles) diffs += " viewport_swizzles";
    if (now.attribute_types != before.attribute_types) {
        diffs += fmt::format(" attribute_types^{:#x}", now.attribute_types ^ before.attribute_types);
    }
    if (std::memcmp(&now.dynamic_state, &before.dynamic_state, sizeof(now.dynamic_state)) != 0) {
        diffs += " dynamic_state";
    }
    if (now.driver_id != before.driver_id || now.driver_version != before.driver_version) {
        diffs += " driver";
    }
    const size_t size = now.Size();
    if (diffs.empty() && size > offsetof(FixedPipelineState, attachments)) {
        diffs = fmt::format(" past attachments (key size {})", size);
    }
    it->second = key;
    if (logged++ < 400) {
        LOG_INFO(Render_Vulkan, "New pipeline for known shaders {:016x} differs in:{}", shaders,
                 diffs.empty() ? std::string{" nothing in the key prefix"} : diffs);
    }
}

// Without VK_EXT_mesh_shader: logs, once per shader set, what a skipped task/mesh pipeline would
// need from an emulation (task stage, per-primitive outputs, topology, output sizes).
template <typename Programs>
void ReportUnsupportedMeshPipeline(const GraphicsPipelineCacheKey& key, const Programs& programs) {
    static std::mutex mutex;
    static std::unordered_set<u64> seen;
    static u32 with_task{}, per_primitive{}, non_triangle{}, total{};
    u64 shaders{};
    for (const u64 hash : key.unique_hashes) {
        shaders = shaders * 31 + hash;
    }
    std::scoped_lock lock{mutex};
    if (!seen.insert(shaders).second) {
        return;
    }
    const Shader::IR::Program* task{};
    const Shader::IR::Program* mesh{};
    bool has_pixel{};
    for (size_t index = 0; index < programs.size(); ++index) {
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        const auto& program{programs[index]};
        if (program.stage == Shader::Stage::Task) {
            task = &program;
        } else if (program.stage == Shader::Stage::Mesh) {
            mesh = &program;
        } else if (program.stage == Shader::Stage::Fragment) {
            has_pixel = true;
        }
    }
    ++total;
    if (mesh == nullptr) {
        LOG_WARNING(Render_Vulkan, "Mesh emulation survey: pipeline {:016x} without a mesh stage",
                    shaders);
        return;
    }
    const auto& info{mesh->mesh};
    u32 position{}, generic{}, other{};
    std::string others;
    for (const u32 line : info.vertex_lines) {
        const auto attribute{static_cast<Shader::IR::Attribute>(line)};
        if (attribute >= Shader::IR::Attribute::PositionX &&
            attribute <= Shader::IR::Attribute::PositionW) {
            ++position;
        } else if (Shader::IR::IsGeneric(attribute)) {
            ++generic;
        } else {
            ++other;
            others += fmt::format(" {}", line);
        }
    }
    with_task += task != nullptr;
    per_primitive += !info.primitive_lines.empty();
    non_triangle += info.topology != 4;
    LOG_WARNING(Render_Vulkan,
                "Mesh emulation survey #{}: task={} (payload {} words, wg {}x{}x{}) mesh wg "
                "{}x{}x{} max_vertices={} max_primitives={} topology={} vertex_lines={} "
                "(position {} generic {} other {}:{}) primitive_lines={} pixel={} | totals: "
                "task {} per-primitive {} non-triangle {}",
                total, task != nullptr, info.payload_words, task ? task->workgroup_size[0] : 0,
                task ? task->workgroup_size[1] : 0, task ? task->workgroup_size[2] : 0,
                mesh->workgroup_size[0], mesh->workgroup_size[1], mesh->workgroup_size[2],
                info.max_vertices, info.max_primitives, info.topology, info.vertex_lines.size(),
                position, generic, other, others, info.primitive_lines.size(), has_pixel,
                with_task, per_primitive, non_triangle);
}
} // Anonymous namespace

GraphicsPipeline* PipelineCache::CurrentGraphicsPipelineSlowPath() {
    const auto [pair, is_new]{graphics_cache.try_emplace(graphics_key)};
    auto& pipeline{pair->second};
    if (is_new) {
        // DUFOLIUM_TEST_IDLE_PIPELINES_S: a pipeline evicted for idleness is made again.
        const bool drawn_again =
            !idle_evicted.empty() && idle_evicted.erase(graphics_key.Hash()) != 0;
        const auto again_begin = drawn_again ? std::chrono::steady_clock::now()
                                             : std::chrono::steady_clock::time_point{};
        ReportNewPipelineKey(graphics_key);
        if (const u32 neutral_mode = RecordsNeutralMode(); neutral_mode != 0) [[unlikely]] {
            FixedPipelineState neutral;
            if (CheckNeutralKey(*maxwell3d, graphics_key, dynamic_features,
                                attr_masked ? attr_keep : ~u64{0}, neutral) &&
                neutral_mode == 1 && file_stages) {
                file_stages->NoteRecordNeutral(
                    PipelineRecord::PipelineKey(graphics_key.unique_hashes, graphics_key.state),
                    neutral);
            }
        }
        pipeline = background_pipelines.Take(graphics_key);
        if (pipeline && BackgroundWarm::On()) {
            BackgroundWarm::taken.fetch_add(1, std::memory_order_relaxed);
        }
        if (drawn_again && kept_stages.Size() != 0) [[unlikely]] {
            // Taken either way: a background build that won leaves no stale entry behind.
            auto kept = kept_stages.Take(graphics_key);
            if (!pipeline && kept) {
                pipeline = RebuildGraphicsPipeline(std::move(*kept));
                ++rebuilt_from_kept;
                ++rebuilt_from_kept_total;
            }
        }
        if (!pipeline) {
            pipeline = CreateGraphicsPipeline(nullptr);
        }
        if (drawn_again) {
            const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                std::chrono::steady_clock::now() - again_begin)
                                                .count());
            ++idle_drawn_again;
            idle_again_ns += ns;
            idle_again_longest_ns = (std::max)(idle_again_longest_ns, ns);
        }
    }
    if (!pipeline) {
        return nullptr;
    }
    if (!is_new && !boot_kept.empty() && boot_kept.erase(pipeline.get()) != 0) {
        ++boot_kept_drawn;
        const auto entry = boot_kept_entries.find(graphics_key.Hash());
        const BootKeptEntry* const kept_entry =
            entry != boot_kept_entries.end() ? &entry->second : nullptr;
        if (kept_entry != nullptr && kept_entry->records > 1) {
            BootVerifyStats::Get().multi_record_taken.fetch_add(1, std::memory_order_relaxed);
        }
        // PERF-4 verify: a boot pipeline whose SPIR-V isn't the draw's is replaced by the build
        // play makes, and never taken again.
        if (BootPipelinesMode() == 2 && !VerifyBootKept(*pipeline, kept_entry)) {
            pipeline = CreateGraphicsPipeline(nullptr);
            if (!pipeline) {
                return nullptr;
            }
            pipeline->SetBootVerify(2); // Dumps name it "boot-mismatch": play built it instead
        }
    }
    constexpr auto save_interval = std::chrono::seconds{15};
    if (used_this_session.insert(pipeline.get()).second &&
        std::chrono::steady_clock::now() - used_pipelines_saved > save_interval) {
        SaveUsedPipelines();
    }
    if (current_pipeline) {
        current_pipeline->AddTransition(pipeline.get());
    }
    current_pipeline = pipeline.get();
    current_pipeline->MarkUsed(frame_count);
    return BuiltPipeline(current_pipeline);
}

namespace {
// The worst frame of the last 10 s (TickFrame runs once per presented frame, on the GPU thread)
// and what the GPU thread spent on pipelines in it, so a hitch reads as "2 builds, 14 ms
// translation, 0 held" without a profiler. Held draws are counted when the worker waited for them
// (they belong to the frame being recorded, close enough). Log only, off by default:
// DUFOLIUM_PIPELINE_TIMING=1 prints the 10 s line, =2 also every frame over 33 ms.
void ReportWorstFrame() {
    static const int timing_mode = [] {
        const char* const value = std::getenv("DUFOLIUM_PIPELINE_TIMING");
        const int mode = value == nullptr ? 0 : value[0] == '2' ? 2 : value[0] == '1' ? 1 : 0;
        if (value != nullptr) {
            LOG_INFO(Render_Vulkan,
                     "Pipeline timing: {} (DUFOLIUM_PIPELINE_TIMING={}): worst frame of each 10 s "
                     "with the game thread's pipeline build time split into environments and "
                     "translation{}",
                     mode != 0 ? "on" : "off", value,
                     mode == 2 ? ", and every frame over 33 ms" : "");
        }
        return mode;
    }();
    if (timing_mode == 0) [[likely]] {
        frame_tally = {};
        return;
    }
    struct Frame {
        std::chrono::steady_clock::duration time{};
        FrameTally tally{};
        std::chrono::nanoseconds held{};
        u64 skipped{};
    };
    const bool every_slow_frame = timing_mode == 2;
    static std::chrono::steady_clock::time_point last_tick{};
    static std::chrono::steady_clock::time_point window{};
    static std::chrono::nanoseconds last_held{};
    static u64 last_skipped{};
    static Frame worst{};
    static u32 frames{};
    static u32 slow_frames{};
    static u32 logged_slow{};
    const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    const auto describe = [&](const Frame& frame) {
        return fmt::format("{} pipelines built on the GPU thread in {:.1f} ms ({:.1f} ms "
                           "environments, {:.1f} ms translation), {:.1f} ms of draws held, {} "
                           "lookups skipped",
                           frame.tally.count, ms(frame.tally.builds),
                           ms(frame.tally.split.environments), ms(frame.tally.split.translation),
                           ms(frame.held), frame.skipped);
    };
    const auto now = std::chrono::steady_clock::now();
    const auto held_total = GraphicsPipeline::HoldTimeTotal();
    const u64 skipped_total = skipped_lookups.load(std::memory_order_relaxed);
    if (last_tick == std::chrono::steady_clock::time_point{}) {
        window = now;
    } else {
        const Frame frame{now - last_tick, frame_tally, held_total - last_held,
                          skipped_total - last_skipped};
        ++frames;
        if (frame.time > std::chrono::milliseconds{33}) {
            ++slow_frames;
            if (every_slow_frame && logged_slow < 2000) {
                ++logged_slow;
                LOG_INFO(Render_Vulkan, "Slow frame: {:.1f} ms; {}", ms(frame.time),
                         describe(frame));
            }
        }
        if (frame.time > worst.time) {
            worst = frame;
        }
    }
    last_tick = now;
    last_held = held_total;
    last_skipped = skipped_total;
    frame_tally = {};
    if (now - window >= std::chrono::seconds{10}) {
        LOG_INFO(Render_Vulkan,
                 "Worst frame in the last 10 s: {:.1f} ms ({} of {} frames over 33 ms); in it {}",
                 ms(worst.time), slow_frames, frames, describe(worst));
        worst = {};
        frames = 0;
        slow_frames = 0;
        window = now;
    }
}
} // Anonymous namespace

s64 SceneDrawsFrameUs();

namespace {
/// DUFOLIUM_TEST_PIPELINE_HEAP_METER=1 (log only, off by default): every 600 frames, the bytes
/// of the live graphics pipelines by part (sizeof and list capacities), and the process's
/// malloc total where it can be read. 200 lines at most. GPU thread.
bool PipelineHeapMeter() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PIPELINE_HEAP_METER");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan, "Pipeline heap meter: {} (DUFOLIUM_TEST_PIPELINE_HEAP_METER)",
                 enabled ? "on, log only" : "off");
        return enabled;
    }();
    return on;
}
constexpr u32 PipelineHeapMeterLines = 200;

/// Bytes malloc has handed out and not taken back, or -1 where it cannot be read.
s64 MallocInUse() {
#if defined(__ANDROID__)
    return static_cast<s64>(mallinfo().uordblks);
#else
    return -1;
#endif
}
} // Anonymous namespace

PipelineCache::HostHeapCensus PipelineCache::ReadHostHeapCensus() {
    HostHeapCensus census{
        .kept_live_spirv = GraphicsPipeline::KeptLiveBytes(),
        .kept_evicted_spirv = kept_stages.Bytes(),
        .kept_evicted = kept_stages.Size(),
        .graphics = graphics_cache.size(),
        .compute = compute_cache.size(),
        .evicted_waiting = evicted_pipelines.size() + retired_compute_pipelines.size(),
    };
    u64 objects{};
    for (const auto& [key, pipeline] : graphics_cache) {
        objects += pipeline ? sizeof(GraphicsPipeline) : 0;
    }
    for (const auto& [key, entry] : evicted_pipelines) {
        objects += entry ? sizeof(GraphicsPipeline) : 0;
    }
    for (const auto& [key, entry] : compute_cache) {
        objects += sizeof(ComputePipelineCacheEntry) + (entry.pipeline ? sizeof(ComputePipeline) : 0);
    }
    for (const auto& [tick, pipeline] : retired_compute_pipelines) {
        objects += pipeline ? sizeof(ComputePipeline) : 0;
    }
    census.pipeline_objects = objects;
    if (file_stages) {
        census.has_file_stages = true;
        census.file_stages = file_stages->ApproxHeapCensus();
    }
    return census;
}

void PipelineCache::LogPipelineHeap() {
    static u32 lines{};
    if (lines >= PipelineHeapMeterLines) {
        return;
    }
    ++lines;
    PipelineHeapParts parts;
    for (const auto& [graphics_key_, pipeline] : graphics_cache) {
        if (pipeline) {
            pipeline->AddHeapParts(parts);
        }
    }
    const u64 count = (std::max)(parts.pipelines, u64{1});
    const auto per = [count](u64 bytes) { return bytes / count; };
    const s64 in_use = MallocInUse();
    LOG_INFO(Render_Vulkan,
             "Pipeline heap {}/{} at frame {}: {} graphics pipelines ({} building, {} stages "
             "present, {} with a fast-linked twin), sizeof {} B; bytes per pipeline: stage infos "
             "{} inline + {} heap ({} map entries), descriptor lists {}, binding memos {}, "
             "texture memo {}, transitions {}, allocators {}, SPIR-V {} (built ones), pointer "
             "slots {}; malloc in use {}",
             lines, PipelineHeapMeterLines, frame_count, parts.pipelines, parts.building,
             parts.present_stages, parts.fast_twins, sizeof(GraphicsPipeline),
             per(parts.stage_infos_inline), per(parts.stage_infos_heap),
             per(parts.info_map_entries),
             per(parts.descriptor_vectors), per(parts.binding_memos), per(parts.texture_memo),
             per(parts.transitions), per(parts.allocators),
             parts.spirv / (std::max)(parts.pipelines - parts.building, u64{1}),
             per(parts.pointer_slots),
             in_use >= 0 ? fmt::format("{} MiB", in_use >> 20) : std::string{"not readable"});
}

void PipelineCache::TickFrame() {
    ReportWorstFrame();
    ++frame_count;
    if (PipelineHeapMeter() && frame_count % 600 == 0) [[unlikely]] {
        LogPipelineHeap();
    }
    StageInfos::TickShared();
    if (const s64 scene_frame_us = SceneDrawsFrameUs(); scene_frame_us != 0) [[unlikely]] {
        scene_frame_left_us = scene_frame_us;
        auto& stats = scene_frame_stats;
        const auto now = std::chrono::steady_clock::now();
        if (stats.window == std::chrono::steady_clock::time_point{}) {
            stats.window = now;
        } else if (now - stats.window >= std::chrono::seconds{10}) {
            LOG_INFO(Render_Vulkan,
                     "Scene draw frame budget ({} ms) in the last 10 s: {} waits ({:.1f} ms, {} "
                     "ran out), {} scene draws skipped because the frame's budget was spent "
                     "(DUFOLIUM_SCENE_DRAWS_WAIT_FRAME_MS)",
                     scene_frame_us / 1000, stats.waits, static_cast<double>(stats.spent_us) / 1e3,
                     stats.ran_out, stats.skipped);
            stats = {};
            stats.window = now;
        }
    }
    if (GraphicsPipeline::FreeFastLink() && (frame_count & 255) == 0) {
        // DUFOLIUM_TEST_FREE_FAST_LINK: every 256 frames, free the fast-linked pipelines whose
        // optimized pipeline took over and whose last use the GPU finished.
        static u64 total{};
        u64 freed{};
        for (const auto& [key, pipeline] : graphics_cache) {
            freed += pipeline && pipeline->ReleaseFastLink() ? 1 : 0;
        }
        if (freed != 0) {
            total += freed;
            LOG_INFO(Render_Vulkan,
                     "Fast-linked pipelines freed after their optimized pipeline drew: {} now, {} "
                     "so far, {} graphics pipelines in the cache",
                     freed, total, graphics_cache.size());
        }
    }
    native_wait_budget_us =
        static_cast<s64>(Settings::values.native_pipeline_wait_ms.GetValue()) * 1000;
    if (pipeline_libraries.Enabled()) {
        pipeline_libraries.Report();
    }
    if (BootPipelinesForPlay()) {
        BootVerifyStats::Get().Report(); // PERF-4, every 10 s when anything was counted
    }
    // The exit line every 60 s when it changed: a kill skips the exit (T-142).
    if (file_stages) {
        const auto now = std::chrono::steady_clock::now();
        const std::array<u64, 2> counts{pipeline_libraries.BootLinked(), boot_kept_drawn};
        if (now - boot_link_logged >= std::chrono::seconds{60} && counts != boot_link_counts) {
            boot_link_logged = now;
            boot_link_counts = counts;
            LogBootLinks();
        }
    }
    while (!retired_compute_pipelines.empty() &&
           scheduler.IsFree(retired_compute_pipelines.front().first) &&
           retired_compute_pipelines.front().second->IsBuildTaskDone()) {
        retired_compute_pipelines.pop_front();
    }
    if (GraphicsPipeline::PvtmemRemakeCap() != 0) [[unlikely]] {
        if (pvtmem_rebase_frame == 0 && GraphicsPipeline::PvtmemCacheRebased()) {
            pvtmem_rebase_frame = frame_count + 1;
        }
        DestroyFreePvtmemPipelines();
    }
    if (const u64 idle_seconds = GraphicsPipeline::IdlePipelineSeconds(); idle_seconds != 0) {
        pipeline_libraries.SetFrame(frame_count);
        DestroyFreeEvictedPipelines();
        if (frame_count % 600 == 0) {
            EvictIdlePipelines(idle_seconds);
        }
    }
    if (const u64 trim_seconds = DescriptorAllocator::IdleTrimSeconds();
        trim_seconds != 0 && frame_count % 600 == 0) {
        TrimIdleDescriptorSets(trim_seconds);
    }
}

void PipelineCache::TrimIdleDescriptorSets(u64 idle_seconds) {
    // Cutoff: the frame count of the newest earlier pass at least idle_seconds old.
    const auto now = std::chrono::steady_clock::now();
    const auto age = std::chrono::seconds{idle_seconds};
    while (trim_passes.size() >= 2 && now - trim_passes[1].second >= age) {
        trim_passes.pop_front();
    }
    const bool have_cutoff = !trim_passes.empty() && now - trim_passes.front().second >= age;
    const u64 cutoff = have_cutoff ? trim_passes.front().first : 0;
    trim_passes.emplace_back(frame_count, now);
    if (!have_cutoff) {
        return;
    }
    std::vector<GraphicsPipeline*> idle;
    for (const auto& [key, pipeline] : graphics_cache) {
        if (pipeline && pipeline.get() != current_pipeline && pipeline->IsBuilt() &&
            pipeline->LastUse() != 0 && pipeline->LastUse() < cutoff) {
            idle.push_back(pipeline.get());
        }
    }
    if (idle.empty()) {
        return;
    }
    // The allocators have no lock: the trim runs on the worker, the only thread that calls
    // Commit, after every command recorded so far. An evicted pipeline is destroyed only once
    // the GPU passed its eviction tick, so after this command ran.
    scheduler.Record([idle = std::move(idle)](vk::CommandBuffer) {
        for (GraphicsPipeline* const pipeline : idle) {
            pipeline->TrimDescriptorSets();
        }
    });
}

void PipelineCache::DestroyFreeEvictedPipelines() {
    size_t count = 0;
    while (count < evicted_pipelines.size() &&
           scheduler.IsFree(evicted_pipelines[count].first)) {
        ++count;
    }
    if (count == 0) {
        return;
    }
    // DUFOLIUM_TEST_MEMORY_HOLDERS_METER: the driver keeps no per-pipeline memory figure, so the
    // kgsl total is read around batches of 8 or more (other threads' allocations land in it too).
    const bool measure = Common::MemoryHoldersMeter::Enabled() && count >= 8;
    const std::optional<u64> before = measure ? Common::GetProcessKgslBytes() : std::nullopt;
    evicted_pipelines.erase(evicted_pipelines.begin(),
                            evicted_pipelines.begin() + static_cast<std::ptrdiff_t>(count));
    if (before) [[unlikely]] {
        if (const std::optional<u64> after = Common::GetProcessKgslBytes()) {
            pipeline_destroyed_bytes += *before > *after ? *before - *after : 0;
            pipeline_destroys_measured += count;
        }
    }
}

void PipelineCache::DestroyFreePvtmemPipelines() {
    if (pvtmem_evicted.empty() || !scheduler.IsFree(pvtmem_evicted.back().first)) {
        return;
    }
    // All at once, so the GPU memory read around it shows what the window's programs held
    // (other threads' allocations land in it too).
    const size_t count = pvtmem_evicted.size();
    const std::optional<u64> before = Common::GetProcessKgslBytes();
    pvtmem_evicted.clear();
    const std::optional<u64> after = Common::GetProcessKgslBytes();
    const s64 delta = before && after ? (static_cast<s64>(*after) - static_cast<s64>(*before)) /
                                            (s64{1} << 20)
                                      : 0;
    LOG_INFO(Render_Vulkan,
             "Private-memory remake: destroyed {} pipelines of the growth window ({} so far); GPU "
             "memory {} -> {} MiB ({:+} MiB)",
             count, pvtmem_evicted_total, before.value_or(0) >> 20, after.value_or(0) >> 20,
             delta);
}

void PipelineCache::EvictIdlePipelines(u64 idle_seconds) {
    // The age is in seconds and last uses are stamped in frames (presents, up to 240 a second on
    // a loading screen): the cutoff is the frame count of the newest earlier pass at least
    // `idle_seconds` old. Anything last used before that frame has been idle that long.
    // The seconds are seconds of presenting: the time between two passes counts up to 60 s, so
    // a pause or a stall of any length ages nothing by more than that.
    const auto now = std::chrono::steady_clock::now();
    if (idle_last_pass != std::chrono::steady_clock::time_point{}) {
        constexpr u64 MaxStepNs = 60'000'000'000ULL;
        const u64 step_ns = static_cast<u64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - idle_last_pass).count());
        idle_active_ns += (std::min)(step_ns, MaxStepNs);
    }
    idle_last_pass = now;
    const u64 idle_age_ns = idle_seconds * 1'000'000'000ULL;
    while (idle_passes.size() >= 2 && idle_active_ns - idle_passes[1].second >= idle_age_ns) {
        idle_passes.pop_front();
    }
    const bool have_cutoff =
        !idle_passes.empty() && idle_active_ns - idle_passes.front().second >= idle_age_ns;
    const u64 cutoff = have_cutoff ? idle_passes.front().first : 0;
    const double cutoff_age_s =
        have_cutoff ? static_cast<double>(idle_active_ns - idle_passes.front().second) / 1e9 : 0.0;
    idle_passes.emplace_back(frame_count, idle_active_ns);
    if (!have_cutoff) {
        return;
    }
    if (GraphicsPipeline::IdlePipelineCountOnly()) {
        // Counts what the pass would take and takes nothing; a line every 30 s of presenting.
        constexpr u64 LineEveryNs = 30'000'000'000ULL;
        if (idle_count_line_ns != 0 && idle_active_ns - idle_count_line_ns < LineEveryNs) {
            return;
        }
        idle_count_line_ns = idle_active_ns;
        size_t idle = 0, recent = 0, never = 0, building = 0, boot_full = 0;
        for (const auto& [key, pipeline] : graphics_cache) {
            if (!pipeline || pipeline.get() == current_pipeline) {
                continue;
            }
            const u64 last_use = pipeline->LastUse();
            if (!pipeline->IsBuilt()) {
                ++building;
            } else if (last_use == 0) {
                ++never;
            } else if (last_use >= cutoff) {
                ++recent;
            } else if (!boot_full_built.empty() && boot_full_built.contains(key.Hash())) {
                ++boot_full;
            } else {
                ++idle;
            }
        }
        const PipelineLibraries::IdleDrop libraries = pipeline_libraries.DropIdle(cutoff, true);
        LOG_INFO(Render_Vulkan,
                 "Idle pipelines, counted only, nothing evicted ({} s; this pass: idle for {:.0f} "
                 "s or more, last used before frame {} of {}): of {} graphics pipelines {} would "
                 "be evicted, {} were drawn since, {} never drawn, {} still building, {} "
                 "full-path from the boot; libraries: {} unpinned and idle, {} pinned by live "
                 "pipelines (those of the idle pipelines among them), {} recently used",
                 idle_seconds, cutoff_age_s, cutoff, frame_count, graphics_cache.size(), idle,
                 recent, never, building, boot_full, libraries.dropped, libraries.pinned,
                 libraries.recent);
        return;
    }
    // Never the current pipeline, one still building, or a full-path pipeline the boot built. An
    // evicted pipeline is destroyed once the GPU passed the tick it was evicted in, and made again
    // from scratch (translation, library builds, link) at its next draw.
    // A pipeline never drawn stays too: one a worker just built has no draw yet, and its first
    // draw would otherwise find it gone.
    // DUFOLIUM_TEST_PVTMEM_REMAKE: open once the rebase is in and this pass's cutoff is a pass
    // made after it, while the window is no wider than the cap.
    const GraphicsPipeline::PvtmemWindow pvtmem = GraphicsPipeline::PvtmemRemakeCap() != 0
                                                      ? GraphicsPipeline::ReadPvtmemWindow()
                                                      : GraphicsPipeline::PvtmemWindow{};
    const u64 pvtmem_cap = GraphicsPipeline::PvtmemRemakeCap();
    const bool pvtmem_ready = pvtmem_cap != 0 && pvtmem_rebase_frame != 0 &&
                              cutoff >= pvtmem_rebase_frame;
    if (pvtmem_ready && !pvtmem_window_logged) [[unlikely]] {
        pvtmem_window_logged = true;
        LOG_INFO(Render_Vulkan,
                 "Private-memory remake: {} growths seen (+{} MiB in all); window creates {} to "
                 "{} ({}){}",
                 pvtmem.growths, pvtmem.grown_bytes >> 20, pvtmem.first, pvtmem.end,
                 pvtmem.end - pvtmem.first,
                 pvtmem.first == pvtmem.end           ? ": no older size to free, nothing evicted"
                 : pvtmem.end - pvtmem.first > pvtmem_cap ? ": wider than the cap, nothing evicted"
                                                          : "");
    }
    bool pvtmem_open = pvtmem_ready && pvtmem.first != pvtmem.end &&
                       pvtmem.end - pvtmem.first <= pvtmem_cap &&
                       pvtmem_evicted_total < pvtmem_cap;
    size_t pvtmem_this_pass = 0;
    size_t evicted = 0;
    size_t never_drawn = 0;
    const size_t before = graphics_cache.size();
    {
        const u64 tick = scheduler.CurrentTick();
        for (auto it = graphics_cache.begin(); it != graphics_cache.end();) {
            GraphicsPipeline* const pipeline = it->second.get();
            const u64 last_use = pipeline != nullptr ? pipeline->LastUse() : 0;
            if (pipeline != nullptr && pipeline != current_pipeline && last_use == 0) {
                ++never_drawn;
            }
            // DUFOLIUM_TEST_PVTMEM_REMAKE: a pipeline of the growth window also goes when never
            // drawn or built at boot, once idle since a pass made after the cache rebase.
            const bool pvtmem_window =
                pvtmem_open && pipeline != nullptr && pipeline != current_pipeline &&
                pipeline->IsBuilt() && pipeline->PvtmemSeq() >= pvtmem.first &&
                pipeline->PvtmemSeq() < pvtmem.end && last_use < cutoff;
            if (!pvtmem_window &&
                (pipeline == nullptr || pipeline == current_pipeline || !pipeline->IsBuilt() ||
                 last_use == 0 || last_use >= cutoff ||
                 (!boot_full_built.empty() && boot_full_built.contains(it->first.Hash())))) {
                ++it;
                continue;
            }
            if (used_this_session.erase(pipeline) != 0) {
                used_and_evicted.insert(it->first.Hash());
            }
            boot_kept.erase(pipeline);
            idle_evicted.insert(it->first.Hash());
            Common::SwitchUse::Add(Common::SwitchUse::Id::IdlePipelinesS);
            if (pvtmem_window) {
                ++pvtmem_evicted_total;
                pvtmem_evicted.emplace_back(tick, std::move(it->second));
                it = graphics_cache.erase(it);
                ++evicted;
                ++pvtmem_this_pass;
                pvtmem_open = pvtmem_evicted_total < GraphicsPipeline::PvtmemRemakeCap();
                continue;
            }
            if (GraphicsPipeline::KeepEvictedSpirvBytes() != 0) [[unlikely]] {
                KeptGraphicsStages kept = pipeline->TakeKeptStages();
                if (std::ranges::any_of(kept.spirv, [](const auto& code) { return !code.empty(); })) {
                    const u64 bytes = kept.Bytes();
                    kept_stages.Add(it->first, std::move(kept), bytes);
                    ++kept_added;
                } else {
                    ++kept_without_spirv;
                }
            }
            evicted_pipelines.emplace_back(tick, std::move(it->second));
            it = graphics_cache.erase(it);
            ++evicted;
        }
    }
    if (pvtmem_this_pass != 0) [[unlikely]] {
        LOG_INFO(Render_Vulkan,
                 "Private-memory remake: evicted {} idle pipelines of the growth window ({} so "
                 "far, cap {}); destroyed once the GPU is done with them",
                 pvtmem_this_pass, pvtmem_evicted_total, pvtmem_cap);
    }
    if (evicted != 0) {
        idle_evicted_total += evicted;
        // Other pipelines' transitions and the rasterizer's reused draw may point at them.
        for (auto& [key, pipeline] : graphics_cache) {
            if (pipeline) {
                pipeline->ClearTransitions();
            }
        }
        VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::Invalidation);
    }
    // A library loses its pins when its pipelines are destroyed, a tick after their eviction: the
    // libraries of this pass's pipelines go at a later pass.
    const PipelineLibraries::IdleDrop libraries = pipeline_libraries.DropIdle(cutoff);
    if (evicted != 0 || libraries.dropped != 0) {
        LOG_INFO(Render_Vulkan,
                 "Idle pipelines ({} s; this pass: idle for {:.0f} s or more, last used before "
                 "frame {}): evicted {} graphics pipelines, {} to {} live ({} never drawn, kept), "
                 "{} waiting for the GPU; libraries: {} dropped, {} kept for live pipelines, {} "
                 "kept as recently used; so far {} pipelines evicted, {} of them drawn again, making "
                 "those took {:.1f} ms on the GPU thread (longest {:.1f}; their library builds "
                 "and links are not in it)",
                 idle_seconds, cutoff_age_s, cutoff, evicted, before, graphics_cache.size(),
                 never_drawn,
                 evicted_pipelines.size(), libraries.dropped, libraries.pinned, libraries.recent,
                 idle_evicted_total, idle_drawn_again, static_cast<double>(idle_again_ns) / 1e6,
                 static_cast<double>(idle_again_longest_ns) / 1e6);
        if (GraphicsPipeline::KeepEvictedSpirvBytes() != 0) [[unlikely]] {
            LOG_INFO(Render_Vulkan,
                     "Evicted pipelines' SPIR-V since the last line: {} kept, {} evicted with "
                     "none to keep, {} drawn again and rebuilt from it without translating ({} "
                     "so far); held now {} pipelines, {} KiB of {} MiB; live pipelines keep {} "
                     "KiB (DUFOLIUM_TEST_KEEP_EVICTED_SPIRV)",
                     kept_added, kept_without_spirv, rebuilt_from_kept, rebuilt_from_kept_total,
                     kept_stages.Size(), kept_stages.Bytes() >> 10,
                     GraphicsPipeline::KeepEvictedSpirvBytes() >> 20,
                     GraphicsPipeline::KeptLiveBytes() >> 10);
            kept_added = kept_without_spirv = rebuilt_from_kept = 0;
        }
    }
}

namespace {
/// Reads DUFOLIUM_DEPTH_DRAWS_WAIT once (default on) and logs the mode.
bool DepthDrawsWaitEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("DUFOLIUM_DEPTH_DRAWS_WAIT");
        const bool wait = value == nullptr || value[0] != '0';
        LOG_INFO(Render_Vulkan, "Depth-only draws: {}", wait ? "wait" : "skip as before");
        return wait;
    }();
    return enabled;
}

/// Whether the current draw only writes depth (shadow maps, depth prepasses). Read from the live
/// registers: with extended dynamic state the key holds no depth state, and with dynamic blending
/// its color masks are zero.
bool IsDepthOnlyDraw(const Tegra::Engines::Maxwell3D::Regs& regs,
                     const GraphicsPipelineCacheKey& key) {
    if (regs.zeta_enable == 0 || (regs.depth_test_enable == 0 && regs.depth_write_enabled == 0)) {
        return false;
    }
    if (key.unique_hashes.back() == 0) {
        return true;
    }
    for (size_t index = 0; index < Maxwell::NumRenderTargets; ++index) {
        if (static_cast<Tegra::RenderTargetFormat>(key.state.color_formats[index]) ==
            Tegra::RenderTargetFormat::NONE) {
            continue;
        }
        const auto& mask = regs.color_mask[regs.color_mask_common ? 0 : index];
        if ((mask.raw & 0x1111) != 0) {
            return false;
        }
    }
    return true;
}
} // Anonymous namespace

/// Returns `pipeline` when it is built or the current draw must wait for it, and nullptr when the
/// draw may be skipped while it builds (asynchronous shaders; native draws only with
/// DUFOLIUM_ASYNC_DISCARD=1). Each nullptr returned for an unbuilt pipeline is counted for the log.
/// DUFOLIUM_SCENE_DRAWS_WAIT_MS=<n> (DUF-163 B): a native draw into the largest color target (the
/// scene) whose pipeline isn't built yet raises its build and waits up to n ms before it may be
/// skipped (T-162: foliage pop-in from scene draws skipped while their pipelines build; only
/// depth-only and small-target draws waited). 0 or unset: off.
s64 SceneDrawsWaitUs() {
    // Resolved at each game start (env, else the title's default, else 0); echoed there.
    return Common::TitleDefaults::Get().scene_draws_wait_us;
}

/// DUFOLIUM_SCENE_DRAWS_WAIT_FRAME_MS=<n> (off by default): the scene-draw waits of one frame
/// spend at most n ms in total; once spent, later scene draws of that frame are skipped at once,
/// as when a wait runs out. Unset or 0: each wait has its own limit only, as before.
s64 SceneDrawsFrameUs() {
    static const s64 us = [] {
        const char* const value = std::getenv("DUFOLIUM_SCENE_DRAWS_WAIT_FRAME_MS");
        const s64 ms = value != nullptr ? std::clamp<s64>(std::atoll(value), 0, 1000) : 0;
        LOG_INFO(Render_Vulkan,
                 "Scene draw wait frame budget: {} (DUFOLIUM_SCENE_DRAWS_WAIT_FRAME_MS)",
                 ms != 0 ? fmt::format("{} ms", ms) : std::string{"off"});
        return ms * 1000;
    }();
    return us;
}

/// DUFOLIUM_SCENE_DRAWS_WAIT_HALF=1 (DUF-164 D): the scene-draw wait also covers targets of at
/// least a quarter of the scene's area (the 960x540 half-size passes; T-165: foliage pipelines
/// skipped there while the scene's own draws waited). Unset: the largest target only.
bool SceneDrawsWaitHalf() {
    // Resolved at each game start (env, else the title's default, else off); echoed there.
    return Common::TitleDefaults::Get().scene_draws_wait_half;
}

bool PipelineCache::AsyncComputeSkipEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_ASYNC_COMPUTE_SKIP");
        const bool on = value != nullptr && value[0] == '1';
        if (on) {
            LOG_INFO(Render_Vulkan, "DUFOLIUM_ASYNC_COMPUTE_SKIP=1: native dispatches whose "
                                    "outputs hold shader results skip unbuilt pipelines");
        }
        return on;
    }();
    return enabled;
}

bool PipelineCache::SkipUnbuiltDispatch(ComputePipeline& pipeline,
                                        bool outputs_hold_shader_results) {
    struct Counts {
        u64 waited_unbounded{};
        u64 waited_built{};
        u64 skipped{};
        s64 wait_us{};
        std::chrono::steady_clock::time_point window{std::chrono::steady_clock::now()};
    };
    static Counts counts;
    const auto log_window = [] {
        const auto now = std::chrono::steady_clock::now();
        if (now - counts.window < std::chrono::seconds{10}) {
            return;
        }
        if (counts.waited_unbounded + counts.waited_built + counts.skipped != 0) {
            LOG_INFO(Render_Vulkan,
                     "Async compute skip last 10 s: {} dispatches skipped, {} built within the "
                     "budget ({:.1f} ms waited), {} waited in full (outputs hold no shader "
                     "results)",
                     counts.skipped, counts.waited_built,
                     static_cast<double>(counts.wait_us) / 1000.0, counts.waited_unbounded);
        }
        counts = Counts{};
    };
    const bool skip_mode =
        Settings::values.native_async_draws.GetValue() == Settings::NativeAsyncDraws::Skip;
    const NativePendingMode mode = skip_mode ? NativePendingMode::Skip : NativePendingMode::Bounded;
    bool skip = false;
    switch (DecideNativePending(mode, outputs_hold_shader_results, native_wait_budget_us, false)) {
    case NativeDrawAction::Wait:
        ++counts.waited_unbounded;
        if (pipeline.FirstWaitForBuild()) {
            LOG_INFO(Render_Vulkan,
                     "Compute pipeline {:016x} is still building: its dispatch waits, its outputs "
                     "hold no earlier shader results",
                     pipeline.ShaderHash());
        }
        break;
    case NativeDrawAction::WaitTimed: {
        const auto begin = std::chrono::steady_clock::now();
        const bool built =
            pipeline.WaitBuilt(std::chrono::microseconds{native_wait_budget_us});
        const s64 spent = std::chrono::duration_cast<std::chrono::microseconds>(
                              std::chrono::steady_clock::now() - begin)
                              .count();
        native_wait_budget_us -= spent;
        native_wait_used_us += spent;
        counts.wait_us += spent;
        if (built) {
            ++counts.waited_built;
        } else {
            skip = true;
        }
        break;
    }
    case NativeDrawAction::Skip:
        skip = true;
        break;
    }
    if (skip) {
        // Moves the build to the front of its worker's queue without waiting.
        (void)pipeline.WaitBuilt(std::chrono::microseconds{0});
        ++counts.skipped;
        if (IndirectDiag::Enabled()) [[unlikely]] { // DIAG-1
            IndirectDiag::g_dispatches_skipped.fetch_add(1, std::memory_order_relaxed);
            IndirectDiag::g_last_skipped_dispatch.store(pipeline.ShaderHash(),
                                                        std::memory_order_relaxed);
        }
    }
    log_window();
    return skip;
}

GraphicsPipeline* PipelineCache::BuiltPipeline(GraphicsPipeline* pipeline) noexcept {
    static u64 depth_waited{}, depth_skipped{}, other_skipped{}, small_waited{};
    // DUF-163 B: scene draws waited for, and of those skipped after the wait ran out.
    static u64 scene_waited{}, scene_skipped_after_wait{};
    static std::chrono::nanoseconds scene_wait_ns{};
    // DUF-153 D: the first 8 pipelines skipped in the window, with their target size.
    static std::string skipped_names;
    static u32 skipped_named{};
    static std::chrono::nanoseconds depth_wait_ns{}, depth_wait_longest_ns{};
    static auto window = std::chrono::steady_clock::now();
    const auto log_depth_window = [&] {
        const auto now = std::chrono::steady_clock::now();
        if (now - window <= std::chrono::seconds{10}) {
            return;
        }
        if (depth_waited != 0 || depth_skipped != 0 || other_skipped != 0 || small_waited != 0 ||
            scene_waited != 0) {
            LOG_INFO(Render_Vulkan,
                     "Depth-only draws: {} waited ({:.1f} ms, longest {:.1f} ms), {} skipped; "
                     "other draws skipped: {}; small-target draws waited: {}; scene draws waited: "
                     "{} ({:.1f} ms), skipped after the wait: {}{}{}",
                     depth_waited,
                     std::chrono::duration<double, std::milli>(depth_wait_ns).count(),
                     std::chrono::duration<double, std::milli>(depth_wait_longest_ns).count(),
                     depth_skipped, other_skipped, small_waited, scene_waited,
                     std::chrono::duration<double, std::milli>(scene_wait_ns).count(),
                     scene_skipped_after_wait,
                     skipped_names.empty() ? "" : "; first skipped: ", skipped_names);
        }
        scene_waited = 0;
        scene_skipped_after_wait = 0;
        scene_wait_ns = {};
        skipped_names.clear();
        skipped_named = 0;
        depth_waited = 0;
        depth_skipped = 0;
        other_skipped = 0;
        small_waited = 0;
        depth_wait_ns = {};
        depth_wait_longest_ns = {};
        window = now;
    };
    if (pipeline->IsBuilt()) {
        return pipeline;
    }
    if (pipeline_libraries.Enabled()) {
        if (pipeline->UsesLibraries() && pipeline->LinkForDraw()) {
            return pipeline;
        }
        const GraphicsPipelineCacheKey& key = pipeline->Key();
        // DUF-140: a recorded pipeline whose stage variant the stage map lacks (T-145: 271 in 8
        // minutes, every one's SPIR-V matching a stage built before) has its library job queued
        // first by LinkForDraw: emitting the stages and linking takes milliseconds, so its
        // first draw waits for that once instead of skipping or taking the full path.
        constexpr std::chrono::milliseconds RecordedStageWait{20};
        if (pipeline->UsesLibraries() && file_stages &&
            stage_waited_pipelines.insert(key.Hash()).second &&
            file_stages->IsRecordedPipeline(key.unique_hashes, key.state)) {
            // DUFOLIUM_HITCH_METER (log only): the wait's time, also when it runs out.
            const bool meter = Common::HitchMeter::Enabled();
            const auto wait_begin = meter ? std::chrono::steady_clock::now()
                                          : std::chrono::steady_clock::time_point{};
            const bool linked =
                pipeline->WaitUsableFor(RecordedStageWait) && pipeline->FastLinked();
            if (meter) [[unlikely]] {
                Common::HitchMeter::NoteStageWait(
                    static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - wait_begin)
                                         .count()),
                    linked);
            }
            if (linked) {
                pipeline_libraries.CountStageBuiltForDraw();
                return pipeline;
            }
        }
        if (pipeline_libraries.CountFallback(pipeline->UsesLibraries(), key.Hash()) &&
            file_stages && file_stages->IsRecordedPipeline(key.unique_hashes, key.state)) {
            using Cause = PipelineLibraries::RecordedFallback;
            pipeline_libraries.CountRecordedFallback(
                pipeline->UsesLibraries()
                    ? pipeline_libraries.BootLinkCause(key.Hash(), pipeline->LinkStages())
                : boot_full_built.contains(key.Hash()) ? Cause::FullPathBuiltAtBoot
                                                       : Cause::FullPathNotBuilt);
        }
    }
    log_depth_window();
    if (!use_asynchronous_shaders) {
        return pipeline;
    }
    // DUFOLIUM_ASYNC_DISCARD=1: skip native draws whose pipeline is still building instead of
    // waiting for it (experimental; the draw may be missing for a frame or more).
    /// Reads DUFOLIUM_ASYNC_DISCARD once and logs when it is on.
    static const bool discard_native = [] {
        const char* value = std::getenv("DUFOLIUM_ASYNC_DISCARD");
        const bool enabled = value != nullptr && value[0] == '1';
        if (enabled) {
            LOG_INFO(Render_Vulkan, "DUFOLIUM_ASYNC_DISCARD: native draws skip unbuilt pipelines");
        }
        return enabled;
    }();
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    const bool depth_only = IsDepthOnlyDraw(maxwell3d->regs, pipeline->Key());
    if (depth_only && DepthDrawsWaitEnabled()) {
        const Common::HitchMeter::ScopedSpan span{Common::HitchMeter::Span::PipelineWait};
        const auto begin = std::chrono::steady_clock::now();
        if (pipeline->UsesLibraries()) {
            pipeline->WaitUsable();
        } else {
            pipeline->WaitBuilt(true);
        }
        const auto waited = std::chrono::steady_clock::now() - begin;
        ++depth_waited;
        depth_wait_ns += waited;
        depth_wait_longest_ns = std::max(depth_wait_longest_ns, waited);
        return pipeline;
    }
    // The environment variable wins over the setting; the setting is read per call.
    NativePendingMode mode = NativePendingMode::Wait;
    bool scene_draw = false;
    if (native) {
        switch (Settings::values.native_async_draws.GetValue()) {
        case Settings::NativeAsyncDraws::Bounded:
            mode = NativePendingMode::Bounded;
            break;
        case Settings::NativeAsyncDraws::Skip:
            mode = NativePendingMode::Skip;
            break;
        default:
            break;
        }
        if (discard_native) {
            mode = NativePendingMode::Skip;
        }
        static u64 largest_target = 1280 * 720;
        const u64 width = maxwell3d->regs.rt[0].width;
        const u64 height = maxwell3d->regs.rt[0].height;
        largest_target = std::max(largest_target, width * height);
        if (mode != NativePendingMode::Wait && IsSmallTarget(width, height, largest_target)) {
            mode = NativePendingMode::Wait;
            ++small_waited;
        }
        scene_draw = mode != NativePendingMode::Wait && SceneDrawsWaitUs() != 0 &&
                     (width * height >= largest_target ||
                      (SceneDrawsWaitHalf() && width * height * 4 >= largest_target));
    }
    // Native draws are judged by the heuristic only when a mode other than Wait is chosen.
    const bool can_discard = CanDiscardPendingDraw(
        native, maxwell3d->regs.zeta_enable != 0, false, draw_state.draw_element_count,
        draw_state.draw_element_count, native && mode != NativePendingMode::Wait);
    bool discard = can_discard;
    const s64 scene_frame_us = scene_draw && can_discard ? SceneDrawsFrameUs() : 0;
    if (scene_frame_us != 0 && scene_frame_left_us <= 0) [[unlikely]] {
        // DUFOLIUM_SCENE_DRAWS_WAIT_FRAME_MS: this frame's scene-draw waits are spent.
        ++scene_frame_stats.skipped;
        discard = true;
    } else if (scene_draw && can_discard) {
        // DUF-163 B: wait for this scene draw's own build (raised to the front) before skipping.
        if (!pipeline->UsesLibraries()) {
            pipeline->PrioritizeBuild();
        }
        const Common::HitchMeter::ScopedSpan span{Common::HitchMeter::Span::PipelineWait};
        const auto begin = std::chrono::steady_clock::now();
        const std::chrono::microseconds budget{
            scene_frame_us != 0 ? (std::min)(SceneDrawsWaitUs(), scene_frame_left_us)
                                : SceneDrawsWaitUs()};
        const bool built = pipeline->UsesLibraries() ? pipeline->WaitUsableFor(budget)
                                                     : pipeline->WaitBuilt(budget);
        ++scene_waited;
        const auto waited = std::chrono::steady_clock::now() - begin;
        scene_wait_ns += waited;
        if (scene_frame_us != 0) [[unlikely]] {
            const s64 spent =
                std::chrono::duration_cast<std::chrono::microseconds>(waited).count();
            scene_frame_left_us -= spent;
            ++scene_frame_stats.waits;
            scene_frame_stats.spent_us += spent;
            scene_frame_stats.ran_out += built ? 0 : 1;
        }
        if (built) {
            return pipeline;
        }
        ++scene_skipped_after_wait;
        discard = true;
    } else if (native) {
        switch (DecideNativePending(mode, can_discard, native_wait_budget_us, false)) {
        case NativeDrawAction::Wait:
            discard = false;
            break;
        case NativeDrawAction::Skip:
            discard = true;
            break;
        case NativeDrawAction::WaitTimed: {
            // The wait serves this draw's own build: a library job is queued at the front
            // already, a full-path build only once prioritized.
            if (!pipeline->UsesLibraries()) {
                pipeline->PrioritizeBuild();
            }
            const Common::HitchMeter::ScopedSpan span{Common::HitchMeter::Span::PipelineWait};
            const auto begin = std::chrono::steady_clock::now();
            const std::chrono::microseconds budget{native_wait_budget_us};
            const bool built = pipeline->UsesLibraries() ? pipeline->WaitUsableFor(budget)
                                                         : pipeline->WaitBuilt(budget);
            const auto spent = std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - begin)
                                   .count();
            native_wait_budget_us -= spent;
            native_wait_used_us += spent;
            static auto window = std::chrono::steady_clock::now();
            if (std::chrono::steady_clock::now() - window > std::chrono::seconds{10}) {
                LOG_INFO(Render_Vulkan,
                         "Bounded pipeline wait: {:.1f} ms spent in the last 10 s (budget {} ms "
                         "per frame)",
                         static_cast<double>(native_wait_used_us) / 1000.0,
                         Settings::values.native_pipeline_wait_ms.GetValue());
                native_wait_used_us = 0;
                window = std::chrono::steady_clock::now();
            }
            if (built) {
                return pipeline;
            }
            discard = true;
            break;
        }
        }
    }
    if (discard) {
        pipeline->PrioritizeBuild();
        if (depth_only) {
            ++depth_skipped;
        } else {
            ++other_skipped;
        }
        if (skipped_named < 8) {
            const std::string name =
                fmt::format("{:016x}@{}x{}", pipeline->Key().Hash(), maxwell3d->regs.rt[0].width,
                            maxwell3d->regs.rt[0].height);
            if (skipped_names.find(name) == std::string::npos) {
                skipped_names += fmt::format("{}{}{}", skipped_named == 0 ? "" : ", ", name,
                                             depth_only ? " depth" : "");
                ++skipped_named;
            }
        }
        log_depth_window();
    }
    if (discard) {
        skipped_lookups.fetch_add(1, std::memory_order_relaxed);
    }
    if (discard && IndirectDiag::Enabled()) [[unlikely]] {
        IndirectDiag::g_draws_discarded.fetch_add(1, std::memory_order_relaxed); // DIAG-1
    }
    return discard ? nullptr : pipeline;
}

namespace {
std::optional<std::vector<u64>> LowerFileProgram(std::span<const u8> program,
                                                 u32& texture_buffer, std::string& reason);
} // Anonymous namespace

void PipelineCache::BuildRecordedPipelines(std::stop_token stop_loading,
                                           const VideoCore::DiskResourceLoadCallback& callback) {
    std::vector<FileStages::RecordedBuild> builds = file_stages->TakeRecordedBuilds();
    std::vector<FileStages::FullBuild> all_full_builds = file_stages->TakeFullBuilds();
    if (AttrTypeMasks::On()) {
        // DUFOLIUM_PERF_ATTR_TYPE_MASK: the records' stored vertex stages say what each vertex
        // program loads. The types of the other attributes leave the records' keys, and the
        // records that then hold the same key as an earlier one are not built.
        for (const auto& build : builds) {
            if (build.stages[0] && build.stages[0]->info) {
                g_attr_type_masks.Note(build.record.unique_hashes, *build.stages[0]->info);
            }
        }
        std::unordered_set<u64> seen;
        const size_t before = builds.size();
        std::erase_if(builds, [&](FileStages::RecordedBuild& build) {
            if (build.record.state.dynamic_vertex_input != 0) {
                if (const auto keep = g_attr_type_masks.Find(build.record.unique_hashes)) {
                    build.record.state.attribute_types &= *keep;
                }
            }
            const bool repeated =
                !seen.insert(PipelineRecord::PipelineKey(build.record.unique_hashes,
                                                         build.record.state))
                     .second;
            if (!repeated) {
                file_stages->AddRecordedPipeline(build.record.unique_hashes, build.record.state);
            }
            return repeated;
        });
        // Full-path records of a vertex program a split record made known get the same key
        // their draws will ask for. Mesh and task records name no vertex program and stay.
        const size_t full_before = all_full_builds.size();
        std::erase_if(all_full_builds, [&](FileStages::FullBuild& build) {
            const auto keep = g_attr_type_masks.Find(build.record.unique_hashes);
            if (!keep || build.record.state.dynamic_vertex_input == 0) {
                return false;
            }
            build.record.state.attribute_types &= *keep;
            const bool repeated =
                !seen.insert(PipelineRecord::PipelineKey(build.record.unique_hashes,
                                                         build.record.state))
                     .second;
            if (!repeated) {
                file_stages->AddRecordedPipeline(build.record.unique_hashes, build.record.state);
            }
            return repeated;
        });
        LOG_INFO(Render_Vulkan, "Attribute type mask: {} full-path records merged of {}",
                 full_before - all_full_builds.size(), full_before);
        g_attr_type_masks.boot_merged.store(before - builds.size());
        LOG_INFO(Render_Vulkan,
                 "Attribute type mask: {} split records at boot, {} merged into a record with "
                 "the same key, {} left to build",
                 before, before - builds.size(), builds.size());
    }
    // DUFOLIUM_BOOT_LINK_MAX=<n> (resolved at game start: env, else the title's default; unset
    // or not a number: all): the boot
    // builds only the n newest split records, whose libraries stay for the session. Records
    // hold no use or date stamp; draws append them, so the newest are the list's tail. What the
    // boot leaves out is built at its first draw, as a pipeline never recorded is. O1 (B292,
    // MPL split): =0 drops ~8k never-used boot libraries, peak PSS -1.34 GB, boot -13 s, no
    // in-play stutter.
    if (const std::optional<u64> boot_link_max = Common::TitleDefaults::Get().boot_link_max) {
        const size_t limit = static_cast<size_t>(*boot_link_max);
        const size_t before = builds.size();
        if (before > limit) {
            builds.erase(builds.begin(), builds.end() - static_cast<std::ptrdiff_t>(limit));
        }
        LOG_INFO(Render_Vulkan,
                 "Pipeline records: DUFOLIUM_BOOT_LINK_MAX={}: the boot builds the newest {} of {}",
                 limit, builds.size(), before);
    }
    if (builds.empty() && all_full_builds.empty()) {
        return;
    }
    // A draw finds one pipeline per key: records with a key already queued aren't built (DUF-129).
    std::vector<const FileStages::FullBuild*> full_builds;
    std::unordered_map<u64, u32> records_per_key; ///< PERF-4, with boot pipelines for play only
    {
        std::unordered_set<GraphicsPipelineCacheKey> queued;
        for (const FileStages::FullBuild& full : all_full_builds) {
            GraphicsPipelineCacheKey key{};
            key.unique_hashes = full.record.unique_hashes;
            key.state = full.record.state;
            if (BootPipelinesForPlay()) {
                ++records_per_key[key.Hash()];
            }
            if (queued.insert(key).second) {
                full_builds.push_back(&full);
            }
        }
        boot_full_skipped = all_full_builds.size() - full_builds.size();
    }
    const size_t total = builds.size() + full_builds.size();
    std::atomic<size_t> next{};
    std::atomic<size_t> done{};
    std::atomic<size_t> built{};
    std::atomic<size_t> linked{};
    std::atomic<size_t> failed{};
    std::atomic<size_t> generics_unwritten{};
    std::atomic<size_t> full_built{};
    std::atomic<size_t> full_mesh{};
    std::atomic<size_t> full_task{};
    std::atomic<size_t> full_failed{};
    std::atomic<size_t> full_guessed{};
    std::atomic<u32> full_logged{};
    std::mutex full_kept_mutex;
    std::vector<std::pair<GraphicsPipelineCacheKey, std::unique_ptr<GraphicsPipeline>>> full_kept;
    // DUF-120: a full pipeline from the files' programs and its recorded reads, translated and
    // built like a draw's, so the driver's cache answers the draw's build.
    const auto build_full = [&](const FileStages::FullBuild& full) {
        GraphicsPipelineCacheKey key{};
        key.unique_hashes = full.record.unique_hashes;
        key.state = full.record.state;
        static const VideoCommon::GuessMissing guess{};
        std::array<FileEnvironment, Maxwell::MaxShaderProgram> envs;
        std::array<Shader::Environment*, Maxwell::MaxShaderProgram> env_ptrs{};
        size_t env_count{};
        std::string reason;
        for (size_t slot = 0; slot < Maxwell::MaxShaderProgram && reason.empty(); ++slot) {
            if (key.unique_hashes[slot] == 0) {
                continue;
            }
            const auto& stage = full.stages[slot];
            if (!stage) {
                reason = "a stage missing";
                break;
            }
            const std::optional<std::vector<u8>> program = file_stages->ReadProgram(stage->native_key);
            if (!program) {
                reason = "program unreadable";
                break;
            }
            u32 texture_buffer{};
            std::optional<std::vector<u64>> code = LowerFileProgram(*program, texture_buffer, reason);
            if (!code) {
                break;
            }
            envs[slot].InitializeLoweredGraphics(stage->stage, std::move(*code),
                                                 stage->texture_bank);
            envs[slot].AddReads(stage->reads);
            envs[slot].SetGuessMissing(&guess);
            envs[slot].EnableGuessReadAudit(true);
            env_ptrs[env_count++] = &envs[slot];
        }
        std::unique_ptr<GraphicsPipeline> pipeline;
        // PERF-4 verify: the SPIR-V hashes of what the boot built, for the first draw.
        StageSpirvOut spirv_out;
        const bool keep_hashes = BootPipelinesMode() == 2;
        if (reason.empty()) {
            thread_local ShaderPools pools;
            pools.ReleaseContents();
            try {
                pipeline = CreateGraphicsPipeline(
                    pools, key, std::span(env_ptrs.data(), env_count), nullptr, false, nullptr,
                    nullptr, keep_hashes ? &spirv_out : nullptr);
                if (!pipeline) {
                    reason = "not built (logged above)";
                } else if (pipeline->Failed()) {
                    reason = "the driver failed it";
                }
            } catch (const std::exception& exception) {
                reason = exception.what();
            }
        }
        if (!reason.empty()) {
            ++full_failed;
            if (full_logged.fetch_add(1) < 8) {
                LOG_WARNING(Render_Vulkan, "Pipeline records: full pipeline {:016x} not built: {}",
                            key.Hash(), reason);
            }
            return;
        }
        ++full_built;
        {
            std::scoped_lock lock{full_kept_mutex};
            boot_full_built.insert(key.Hash());
        }
        const auto has = [&](Shader::Stage stage) {
            return std::ranges::any_of(full.stages, [&](const auto& slot_stage) {
                return slot_stage && slot_stage->stage == stage;
            });
        };
        full_mesh += has(Shader::Stage::Mesh) ? 1 : 0;
        full_task += has(Shader::Stage::Task) ? 1 : 0;
        // DUF-123: kept for the first draw, unless a read was guessed and the draw's translation
        // may differ.
        if (std::ranges::any_of(envs, [](const FileEnvironment& env) {
                return !env.GuessReads().empty();
            })) {
            ++full_guessed;
            return;
        }
        std::scoped_lock lock{full_kept_mutex};
        if (BootPipelinesForPlay()) {
            // PERF-4: what the first draw checks (mode 2) and counts (modes 1 and 2).
            BootKeptEntry entry{
                .spirv_hashes = spirv_out.hashes,
                .full_stages = full.record.full_stages,
                .full_keys = full.record.full_keys,
                .full_variants = full.record.full_variants,
            };
            if (const auto count = records_per_key.find(key.Hash());
                count != records_per_key.end()) {
                entry.records = count->second;
            }
            boot_kept_entries.insert_or_assign(key.Hash(), entry);
        }
        full_kept.emplace_back(key, std::move(pipeline));
    };
    const auto build_one = [&](const FileStages::RecordedBuild& recorded) {
        GraphicsPipelineCacheKey key{};
        key.unique_hashes = recorded.record.unique_hashes;
        key.state = recorded.record.state;
        std::array<std::vector<u32>, Maxwell::MaxShaderStage> code;
        std::array<const Shader::Info*, Maxwell::MaxShaderStage> infos{};
        for (size_t set = 0; set < recorded.stages.size(); ++set) {
            if (!recorded.stages[set]) {
                continue;
            }
            const size_t stage = set == 0 ? 0 : Maxwell::MaxShaderStage - 1;
            const std::vector<u8> bytes =
                Common::Compression::DecompressDataZSTD(recorded.stages[set]->spirv);
            code[stage].resize(bytes.size() / sizeof(u32));
            std::memcpy(code[stage].data(), bytes.data(), code[stage].size() * sizeof(u32));
            infos[stage] = recorded.stages[set]->info.get();
        }
        // The draw-time guard for split stages: a fragment generic the vertex stage doesn't write
        // reads undefined values in a fast-linked pipeline, so the draw takes the full path.
        const Shader::Info* const vertex_info = infos[0];
        const Shader::Info* const fragment_info = infos[Maxwell::MaxShaderStage - 1];
        if (vertex_info != nullptr && fragment_info != nullptr) {
            u32 unwritten{};
            for (size_t index = 0; index < 32; ++index) {
                if (fragment_info->loads.Generic(index) && !vertex_info->stores.Generic(index)) {
                    unwritten |= 1U << index;
                }
            }
            if (unwritten != 0) {
                if (generics_unwritten.fetch_add(1) < 8) {
                    LOG_INFO(Render_Vulkan,
                             "Pipeline records: pipeline {:016x} not built: fragment reads "
                             "generics {:#010x} the vertex stage doesn't write",
                             key.Hash(), unwritten);
                }
                return;
            }
        }
        try {
            const auto pipeline = std::make_unique<GraphicsPipeline>(
                scheduler, buffer_cache, texture_cache, vulkan_pipeline_cache, nullptr, device,
                descriptor_pool, guest_descriptor_queue, descriptor_buffer_ring, nullptr, nullptr,
                render_pass_cache, key, std::move(code), infos,
                std::function<std::array<std::vector<u32>, Maxwell::MaxShaderStage>()>{},
                std::nullopt, false, pipeline_libraries.Enabled() ? &pipeline_libraries : nullptr,
                recorded.record.native_keys[0], recorded.record.native_keys[1], true,
                GraphicsPipeline::SplitBuild::Boot, recorded.record.variants);
            if (pipeline->Failed()) {
                ++failed;
            } else {
                ++built;
            }
            if (pipeline->FastLinked()) {
                ++linked;
            }
        } catch (const std::exception& exception) {
            if (failed.fetch_add(1) < 8) {
                LOG_WARNING(Render_Vulkan, "Pipeline records: pipeline {:016x} not built: {}",
                            key.Hash(), exception.what());
            }
        }
    };
    const size_t threads =
        std::max<size_t>({num_pipeline_workers, 2,
                          std::thread::hardware_concurrency() > 2
                              ? std::thread::hardware_concurrency() - 2
                              : 0});
    const auto begin = std::chrono::steady_clock::now();
    {
        std::vector<std::jthread> pool;
        for (size_t index = 0; index < threads; ++index) {
            pool.emplace_back([&, index] {
                Common::SetCurrentThreadName(fmt::format("RecordedPipe{}", index).c_str());
                while (!stop_loading.stop_requested()) {
                    const size_t job = next.fetch_add(1, std::memory_order_relaxed);
                    if (job >= total) {
                        break;
                    }
                    if (job < builds.size()) {
                        build_one(builds[job]);
                    } else {
                        build_full(*full_builds[job - builds.size()]);
                    }
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
        while (done.load(std::memory_order_acquire) < total && !stop_loading.stop_requested()) {
            if (callback) {
                callback(VideoCore::LoadCallbackStage::Pipelines, done.load(), total);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds{100});
        }
    }
    if (callback) {
        callback(VideoCore::LoadCallbackStage::Pipelines, done.load(), total);
    }
    LOG_INFO(Render_Vulkan,
             "Pipeline records: {} built at boot of {} ({} fast-linked from libraries, {} "
             "failed, {} not reached, {} with generics the vertex stage doesn't write), {:.1f} s "
             "on {} threads",
             built.load(), builds.size(), linked.load(), failed.load(), total - done.load(),
             generics_unwritten.load(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(),
             threads);
    size_t same_record{};
    size_t already_built{};
    if (!BootPipelinesForPlay()) {
        full_kept.clear();
    }
    for (auto& [key, pipeline] : full_kept) {
        const auto [it, inserted] = graphics_cache.try_emplace(key, std::move(pipeline));
        if (inserted) {
            it->second->MarkBootKept();
            boot_kept.insert(it->second.get());
        } else if (boot_kept.contains(it->second.get())) {
            ++same_record;
        } else {
            ++already_built;
        }
    }
    boot_kept_total = boot_kept.size();
    LOG_INFO(Render_Vulkan,
             "Pipeline records: {} full-path built at boot of {} ({} mesh, {} task), {} full-path "
             "failed, {} kept for play, {} not kept ({} reads guessed, {} same key as another "
             "record, {} key built already), {} not built (same key as another record)",
             full_built.load(), all_full_builds.size(), full_mesh.load(), full_task.load(),
             full_failed.load(), boot_kept_total,
             full_guessed.load() + same_record + already_built, full_guessed.load(), same_record,
             already_built, boot_full_skipped);
    QueueVulkanPipelineCacheSave();
    QueueVulkanPipelineCacheRebase("after the boot builds");
}

namespace {
/// PERF-4: writes a mismatch's SPIR-V to the dump folder (raw .spv, stays on the device).
void DumpVerifySpirv(u64 key_hash, size_t stage, const char* which, std::span<const u32> code) {
    const auto dir = Common::FS::GetDufoliumPath(Common::FS::DufoliumPath::DumpDir) / "boot-verify";
    if (code.empty() || !Common::FS::CreateDirs(dir)) {
        return;
    }
    std::ofstream file{dir / fmt::format("{:016x}_s{}_{}.spv", key_hash, stage, which),
                       std::ios::binary | std::ios::trunc};
    file.write(reinterpret_cast<const char*>(code.data()),
               static_cast<std::streamsize>(code.size_bytes()));
}
} // Anonymous namespace

bool PipelineCache::BootKeptSpirv(const BootKeptEntry& entry, StageSpirvOut& out) {
    if (!file_stages) {
        return false;
    }
    PipelineRecord record{
        .unique_hashes = graphics_key.unique_hashes,
        .state = graphics_key.state,
        .full_path = true,
        .full_stages = entry.full_stages,
        .full_keys = entry.full_keys,
        .full_variants = entry.full_variants,
    };
    const std::optional<FileStages::FullBuild> full = file_stages->FullBuildFor(record);
    if (!full) {
        return false;
    }
    // As BuildRecordedPipelines' build_full.
    static const VideoCommon::GuessMissing guess{};
    std::array<FileEnvironment, Maxwell::MaxShaderProgram> envs;
    std::array<Shader::Environment*, Maxwell::MaxShaderProgram> env_ptrs{};
    size_t env_count{};
    std::string reason;
    for (size_t slot = 0; slot < Maxwell::MaxShaderProgram; ++slot) {
        if (graphics_key.unique_hashes[slot] == 0) {
            continue;
        }
        const auto& stage = full->stages[slot];
        if (!stage) {
            return false;
        }
        const std::optional<std::vector<u8>> program = file_stages->ReadProgram(stage->native_key);
        if (!program) {
            return false;
        }
        u32 texture_buffer{};
        std::optional<std::vector<u64>> code = LowerFileProgram(*program, texture_buffer, reason);
        if (!code) {
            return false;
        }
        envs[slot].InitializeLoweredGraphics(stage->stage, std::move(*code), stage->texture_bank);
        envs[slot].AddReads(stage->reads);
        envs[slot].SetGuessMissing(&guess);
        env_ptrs[env_count++] = &envs[slot];
    }
    ShaderPools pools;
    try {
        out.only = true;
        CreateGraphicsPipeline(pools, graphics_key, std::span(env_ptrs.data(), env_count), nullptr,
                               false, nullptr, nullptr, &out);
    } catch (const std::exception&) {
        return false;
    }
    return out.translated;
}

bool PipelineCache::VerifyBootKept(GraphicsPipeline& pipeline, const BootKeptEntry* entry) {
    auto& stats = BootVerifyStats::Get();
    const u64 key_hash = graphics_key.Hash();
    const auto begin = std::chrono::steady_clock::now();
    const auto add_time = [&] {
        stats.verify_ns.fetch_add(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                       std::chrono::steady_clock::now() - begin)
                                                       .count()),
                                  std::memory_order_relaxed);
    };
    // The draw's stages, translated as play would, without a build.
    GraphicsEnvironments environments;
    GetGraphicsEnvironments(environments, graphics_key.unique_hashes);
    std::array<std::vector<u32>, StageSpirvOut::Stages> play_code;
    StageSpirvOut play{.only = true, .code = &play_code};
    main_pools.ReleaseContents();
    try {
        CreateGraphicsPipeline(main_pools, graphics_key, environments.Span(), nullptr, false,
                               nullptr, nullptr, &play);
    } catch (const std::exception&) {
        play.translated = false;
    }
    main_pools.ReleaseContents();
    if (entry == nullptr || !play.translated) {
        stats.verify_failed.fetch_add(1, std::memory_order_relaxed);
        add_time();
        return false;
    }
    // The fragment-variant gap: the draw's answers against the record the boot kept.
    if (entry->records > 1) {
        bool other_variant = false;
        for (size_t slot = 0; slot < Maxwell::MaxShaderProgram; ++slot) {
            if (graphics_key.unique_hashes[slot] == 0) {
                continue;
            }
            const GraphicsEnvironment& env = environments.envs[slot];
            std::vector<VideoCommon::EnvRead> reads = env.Reads();
            const auto state_reads = VideoCommon::StageStateReads(env);
            reads.insert(reads.end(), state_reads.begin(), state_reads.end());
            std::ranges::sort(reads);
            other_variant |= FileStages::FullVariantHash(env.ShaderStage(),
                                                         env.TextureBoundBuffer(), reads) !=
                             entry->full_variants[slot];
        }
        if (other_variant) {
            stats.multi_record_other_variant.fetch_add(1, std::memory_order_relaxed);
        }
    }
    std::optional<size_t> first_stage;
    for (size_t stage = 0; stage < StageSpirvOut::Stages; ++stage) {
        if (play.hashes[stage] == 0 && entry->spirv_hashes[stage] == 0) {
            continue;
        }
        if (play.hashes[stage] == entry->spirv_hashes[stage]) {
            stats.stage_matched[stage].fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        stats.stage_mismatched[stage].fetch_add(1, std::memory_order_relaxed);
        if (!first_stage) {
            first_stage = stage;
        }
    }
    if (!first_stage) {
        pipeline.SetBootVerify(1);
        stats.verified[BootVerifyStats::Keep].fetch_add(1, std::memory_order_relaxed);
        stats.reused_draws.fetch_add(1, std::memory_order_relaxed);
        add_time();
        return true;
    }
    stats.mismatched[BootVerifyStats::Keep].fetch_add(1, std::memory_order_relaxed);
    // Only the hashes were kept: the boot's SPIR-V is translated again from the game files to
    // name the first differing word.
    const size_t stage = *first_stage;
    std::array<std::vector<u32>, StageSpirvOut::Stages> boot_code;
    StageSpirvOut boot{.code = &boot_code};
    const bool rebuilt = BootKeptSpirv(*entry, boot);
    const std::span<const u32> boot_words = boot_code[stage];
    const std::span<const u32> play_words = play_code[stage];
    size_t word = 0;
    while (word < boot_words.size() && word < play_words.size() &&
           boot_words[word] == play_words[word]) {
        ++word;
    }
    const auto at = [word](std::span<const u32> words) {
        return word < words.size() ? fmt::format("{:#010x}", words[word]) : std::string{"end"};
    };
    LOG_WARNING(Render_Vulkan,
                "Boot pipeline verify: {:016x} stage {} differs at SPIR-V word {} (boot {}, play "
                "{}); origin boot-keep{}",
                key_hash, stage, word, rebuilt ? at(boot_words) : std::string{"not rebuilt"},
                at(play_words),
                !rebuilt ? ""
                : boot.hashes[stage] != entry->spirv_hashes[stage]
                    ? " (the boot SPIR-V rebuilt now differs from the boot's own)"
                    : "");
    if (rebuilt && stats.dumped.fetch_add(1, std::memory_order_relaxed) < 4) {
        DumpVerifySpirv(key_hash, stage, "boot", boot_words);
        DumpVerifySpirv(key_hash, stage, "play", play_words);
    }
    add_time();
    return false;
}

namespace {
/// A game-file program (header, then the native instructions) lowered like the runtime's code:
/// the program's header in place of the zero words. `texture_buffer` gets the bank the lowering
/// found, ~0U for none.
std::optional<std::vector<u64>> LowerFileProgram(std::span<const u8> program,
                                                 u32& texture_buffer, std::string& reason) {
    namespace ShaderWarm = VideoCommon::ShaderWarm;
    constexpr size_t HeaderSize = 128;
    if (program.size() <= HeaderSize) {
        reason = "too short";
        return std::nullopt;
    }
    Shader::ProgramHeader sph;
    std::memcpy(&sph, program.data(), sizeof(sph));
    ShaderWarm::LoweredCode lowered;
    if (auto error = ShaderWarm::LowerProgram(program.subspan(HeaderSize), lowered)) {
        reason = *error;
        return std::nullopt;
    }
    if (lowered.code.size() <= sizeof(sph) || lowered.code.size() % sizeof(u64) != 0) {
        reason = "lowering left no code";
        return std::nullopt;
    }
    std::vector<u64> code(lowered.code.size() / sizeof(u64));
    std::memcpy(code.data(), lowered.code.data(), lowered.code.size());
    std::memcpy(code.data(), &sph, sizeof(sph));
    texture_buffer = lowered.texture_buffer;
    return code;
}
} // Anonymous namespace

std::optional<FileStages::BuildResult> PipelineCache::BuildFileStage(
    const FileStages::BuildInput& input, std::string& reason) try {
    const FileStages::Entry& entry = *input.entry;
    const size_t set = entry.set;
    const Shader::Stage stage = set == 0 ? Shader::Stage::VertexB : Shader::Stage::Fragment;
    u32 texture_buffer{};
    std::optional<std::vector<u64>> code = LowerFileProgram(input.program, texture_buffer, reason);
    if (!code) {
        return std::nullopt;
    }
    FileEnvironment env;
    env.InitializeLoweredGraphics(stage, std::move(*code),
                                  texture_buffer != ~0U ? texture_buffer : input.texture_bound);
    env.AddReads(input.reads);
    if ((entry.flags & 1) != 0 &&
        input.program.size() >= VideoCommon::ShaderWarm::FileConstantsSize) {
        env.SetFileConstants(1, input.program.last(VideoCommon::ShaderWarm::FileConstantsSize));
    }
    static const VideoCommon::GuessMissing guess{};
    env.SetGuessMissing(&guess);
    env.EnableGuessReadAudit(input.audit);

    thread_local ShaderPools pools;
    pools.ReleaseContents();
    const u32 cfg_offset{static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
    Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, false);
    Shader::IR::Program program = TranslateProgram(pools.inst, pools.block, env, cfg, host_info);
    if (device.GetDriverID() != VK_DRIVER_ID_NVIDIA_PROPRIETARY &&
        Shader::Optimization::HasBrokenPattern(program)) {
        reason = "known issues";
        return std::nullopt;
    }
    if (Settings::values.native_write_extents.GetValue()) {
        Shader::Optimization::AddWriteExtentsPass(program, host_info);
    }
    if (program.stage != stage) {
        reason = "doesn't fit split stages (translated as another stage)";
        return std::nullopt;
    }
    if (const char* const misfit = SplitStages::Misfit(program.info, stage)) {
        reason = fmt::format("doesn't fit split stages ({})", misfit);
        return std::nullopt;
    }
    Shader::RuntimeInfo runtime_info = *input.runtime_info;
    ConvertLegacyToGeneric(program, runtime_info);
    Shader::Backend::Bindings binding = SplitStages::StageBindings(stage);
    const std::vector<u32> spirv = EmitStageSpirv(device, profile, runtime_info, program, binding,
                                                  entry.native_key, set == 0 ? 0 : 4);
    DescriptorLayoutBuilder builder{device};
    builder.Add(program.info, SplitStages::StageFlag(set));
    const u64 set_layout_hash = SplitStages::SetLayoutHash(builder, set);
    FileStages::BuildResult result{
        .standalone_hash = SplitStages::StandaloneHash(spirv, set_layout_hash, set),
        .fields = StageFields::From(runtime_info, set, program.info.loads),
        .digest = StageDigest::From(program.info, runtime_info,
                                    texture_buffer != ~0U ? texture_buffer : input.texture_bound),
        .loads = program.info.loads,
    };
    if (input.audit) {
        result.guessed_reads = static_cast<u32>(env.GuessReads().size());
        static constexpr std::array kind_names{"constant buffer values", "branch tables",
                                               "storage pointers", "indirect storage pointers",
                                               "texture types", "texture formats"};
        std::array<u32, kind_names.size()> kinds{};
        for (const VideoCommon::GuessRead& read : env.GuessReads()) {
            if (const auto kind = static_cast<size_t>(read.kind); kind < kinds.size()) {
                ++kinds[kind];
            }
        }
        for (size_t kind = 0; kind < kinds.size(); ++kind) {
            if (kinds[kind] != 0) {
                result.guessed += fmt::format("{}{}", result.guessed.empty() ? "" : ", ",
                                              kind_names[kind]);
            }
        }
        result.guessed_kinds = kinds;
    }
    if (input.keep) {
        result.spirv = spirv;
        result.info = std::make_shared<const Shader::Info>(program.info);
        result.set_layout_hash = set_layout_hash;
    }
    if (input.known && input.known(result.standalone_hash)) {
        return result;
    }

    // The stage library a draw builds, with the state the driver keys it by. It goes to the
    // driver's disk cache and is dropped here.
    const VkShaderStageFlagBits stage_flag = SplitStages::StageFlag(set);
    const vk::ShaderModule module = BuildShader(device, spirv);
    const Shader::Info& info = program.info;
    const bool uses_warp_ops = info.uses_subgroup_vote || info.uses_subgroup_invocation_id ||
                               info.uses_subgroup_shuffles || info.uses_subgroup_mask;
    const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup_size_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .requiredSubgroupSize = GuestWarpSize,
    };
    const bool force_warp_size = uses_warp_ops && device.IsExtSubgroupSizeControlSupported() &&
                                 device.IsGuestWarpSizeSupported(stage_flag);
    const VkPipelineShaderStageCreateInfo stage_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = force_warp_size ? &subgroup_size_ci : nullptr,
        .flags = 0,
        .stage = stage_flag,
        .module = *module,
        .pName = "main",
        .pSpecializationInfo = nullptr,
    };
    const VkPipelineViewportStateCreateInfo viewport_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .viewportCount = 1,
        .pViewports = nullptr,
        .scissorCount = 1,
        .pScissors = nullptr,
    };
    const VkPipelineRasterizationStateCreateInfo rasterization_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .depthClampEnable = VK_FALSE,
        .rasterizerDiscardEnable = VK_FALSE,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable = VK_FALSE,
        .depthBiasConstantFactor = 0.0f,
        .depthBiasClamp = 0.0f,
        .depthBiasSlopeFactor = 0.0f,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo multisample_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        .sampleShadingEnable = VK_FALSE,
        .minSampleShading = 0.0f,
        .pSampleMask = nullptr,
        .alphaToCoverageEnable = VK_FALSE,
        .alphaToOneEnable = VK_FALSE,
    };
    const VkPipelineDepthStencilStateCreateInfo depth_stencil_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
    };
    const std::array<VkDynamicState, 2> dynamic_states{VK_DYNAMIC_STATE_VIEWPORT,
                                                       VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dynamic_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .dynamicStateCount = static_cast<u32>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data(),
    };
    const VkGraphicsPipelineLibraryCreateInfoEXT library_ci{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
        .pNext = nullptr,
        .flags = set == 0 ? VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT
                          : VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
    };
    RenderPassKey pass_key{};
    pass_key.color_formats.fill(VideoCore::Surface::PixelFormat::Invalid);
    pass_key.color_formats[0] = VideoCore::Surface::PixelFormat::A8B8G8R8_UNORM;
    pass_key.depth_format = VideoCore::Surface::PixelFormat::D32_FLOAT;
    pass_key.samples = VK_SAMPLE_COUNT_1_BIT;
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.pNext = &library_ci;
    ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
    ci.stageCount = 1;
    ci.pStages = &stage_ci;
    if (set == 0) {
        ci.pViewportState = &viewport_ci;
        ci.pRasterizationState = &rasterization_ci;
        ci.pDynamicState = &dynamic_ci;
    } else {
        ci.pDepthStencilState = &depth_stencil_ci;
        ci.pMultisampleState = &multisample_ci;
    }
    ci.layout = SplitStages::LibraryLayout(pipeline_libraries, device, info, set, set_layout_hash);
    ci.renderPass = render_pass_cache.Get(pass_key);
    // A short-lived cache per thread: the driver keeps what a cache holds in memory.
    thread_local vk::PipelineCache cache;
    thread_local u32 cache_builds{};
    if (!cache || ++cache_builds >= 64) {
        cache = {};
        cache = device.GetLogical().CreatePipelineCache({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .initialDataSize = 0,
            .pInitialData = nullptr,
        });
        cache_builds = 0;
    }
    const vk::Pipeline library = device.GetLogical().CreateGraphicsPipeline(ci, *cache);
    if (!library) {
        reason = "the driver couldn't build it";
        return std::nullopt;
    }
    result.compiled = true;
    return result;
} catch (const std::exception& exception) {
    reason = exception.what();
    return std::nullopt;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipeline(
    ShaderPools& pools, const GraphicsPipelineCacheKey& key,
    std::span<Shader::Environment* const> envs, PipelineStatistics* statistics,
    bool build_in_parallel, std::shared_ptr<ShaderPools> emit_pools,
    std::unique_ptr<EmissionBudget::Reservation> reservation, StageSpirvOut* spirv_out) try {
    auto hash = key.Hash();
    LOG_DEBUG(Render_Vulkan, "{:#016x}", hash);
    size_t env_index{0};
    std::array<Shader::IR::Program, Maxwell::MaxShaderProgram> programs;
    const bool uses_vertex_a{key.unique_hashes[0] != 0};
    const bool uses_vertex_b{key.unique_hashes[1] != 0};

    // Layer passthrough generation for devices without VK_EXT_shader_viewport_index_layer
    Shader::IR::Program* layer_source_program{};
    bool mesh_unsupported{};

    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        const bool is_emulated_stage = layer_source_program != nullptr &&
                                       index == static_cast<u32>(Maxwell::ShaderType::Geometry);
        if (key.unique_hashes[index] == 0 && is_emulated_stage) {
            auto topology = MaxwellToOutputTopology(key.state.topology);
            programs[index] = GenerateGeometryPassthrough(pools.inst, pools.block, host_info,
                                                          *layer_source_program, topology);
            continue;
        }
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        Shader::Environment& env{*envs[env_index]};
        ++env_index;
        if (index == static_cast<size_t>(Maxwell::ShaderType::Geometry) &&
            !device.IsGeometryShaderSupported() && env.IsNativeProgram()) {
            // A native (Switch 2) geometry program on a device without geometry shaders: the
            // pipeline cannot run it, so its draws are skipped.
            static std::atomic<bool> logged{};
            if (!logged.exchange(true)) {
                LOG_WARNING(Render_Vulkan, "Skipping native geometry shader pipelines: the device has no geometry shaders");
            }
            return nullptr;
        }
        // Without VK_EXT_mesh_shader the driver cannot build a task/mesh pipeline; the draw is
        // skipped (see the pipeline check in the rasterizer). The stages are still translated
        // so the skipped pipeline's needs can be reported below.
        if ((env.ShaderStage() == Shader::Stage::Task ||
             env.ShaderStage() == Shader::Stage::Mesh) &&
            (!device.IsExtMeshShaderSupported() || ForceMeshEmulation(device))) {
            static std::atomic<bool> logged{};
            if (device.IsExtMeshShaderSupported()) {
                if (!logged.exchange(true, std::memory_order_relaxed)) {
                    LOG_INFO(Render_Vulkan, "Task/mesh draws run through compute "
                                            "on {}", device.GetModelName());
                }
            } else if (!logged.exchange(true, std::memory_order_relaxed)) {
                LOG_WARNING(Render_Vulkan,
                            "{} has no VK_EXT_mesh_shader: pipelines with task/mesh shaders are "
                            "skipped, so the geometry they draw (such as foliage and props) will "
                            "be missing",
                            device.GetModelName());
            }
            mesh_unsupported = true;
        }

        const auto translate_begin = t_runtime_build ? std::chrono::steady_clock::now()
                                                     : std::chrono::steady_clock::time_point{};
        const u32 cfg_offset{static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
        Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
        if (!uses_vertex_a || index != 1) {
            // Normal path
            programs[index] = TranslateProgram(pools.inst, pools.block, env, cfg, host_info);
            NoteFmzMultiplies(key.unique_hashes[index], programs[index].fmz_multiplies);
        } else {
            // VertexB path when VertexA is present.
            auto& program_va{programs[0]};
            auto program_vb{TranslateProgram(pools.inst, pools.block, env, cfg, host_info)};
            programs[index] = MergeDualVertexPrograms(program_va, program_vb, env, host_info);
            NoteFmzMultiplies(key.unique_hashes[index], programs[index].fmz_multiplies);
        }
        if (t_runtime_build) {
            t_build_split.translation += std::chrono::steady_clock::now() - translate_begin;
        }

        if (device.GetDriverID() != VK_DRIVER_ID_NVIDIA_PROPRIETARY && Shader::Optimization::HasBrokenPattern(programs[index])) {
            LOG_WARNING(Render_Vulkan, "0x{:016x}: Skipping shader with known issues", key.unique_hashes[index]);
            return nullptr;
        }

        if (env.IsNativeProgram() && Settings::values.native_write_extents.GetValue()) {
            Shader::Optimization::AddWriteExtentsPass(programs[index], host_info);
        }
        if (Settings::values.dump_guest_shaders) {
            env.Dump(hash, key.unique_hashes[index]);
        }

        if (programs[index].info.requires_layer_emulation) {
            layer_source_program = &programs[index];
        }
    }
    if (AttrTypeMasks::On() && key.unique_hashes[1] != 0 &&
        programs[1].stage == Shader::Stage::VertexB) {
        if (const auto keep = g_attr_type_masks.Note(key.unique_hashes, programs[1].info);
            keep && key.state.dynamic_vertex_input != 0 &&
            (key.state.attribute_types & ~*keep) != 0) {
            g_attr_type_masks.unmasked_first_builds.fetch_add(1, std::memory_order_relaxed);
        }
    }
    // Mesh emulation without VK_EXT_mesh_shader (prototype): a mesh program, after an optional
    // task program, drawing triangles without per-primitive outputs, before a pixel program only.
    std::optional<MeshEmulationSetup> mesh_emulation;
    size_t mesh_index{};
    if (mesh_unsupported) {
        ReportUnsupportedMeshPipeline(key, programs);
        const bool has_task{key.unique_hashes[1] != 0 &&
                            programs[1].stage == Shader::Stage::Task};
        for (size_t index = 1; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0 && programs[index].stage == Shader::Stage::Mesh) {
                mesh_index = index;
                break;
            }
        }
        bool eligible{mesh_index != 0 && (mesh_index == 1 || has_task) &&
                      layer_source_program == nullptr};
        const Shader::IR::Program& mesh{programs[mesh_index]};
        // Points (0), lines (1) and triangles (4).
        const u32 topology{mesh.mesh.topology};
        eligible = eligible && (topology == 0 || topology == 1 || topology == 4) &&
                   mesh.mesh.primitive_lines.empty() && !mesh.mesh.vertex_lines.empty() &&
                   mesh.mesh.max_vertices != 0 && mesh.mesh.max_primitives != 0;
        for (size_t index = 1; index < Maxwell::MaxShaderProgram && eligible; ++index) {
            const bool emulated{index == mesh_index || (has_task && index == 1)};
            eligible = emulated || key.unique_hashes[index] == 0 ||
                       programs[index].stage == Shader::Stage::Fragment;
        }
        if (!eligible) {
            return nullptr;
        }
        // The output buffer's binding follows every program's (unified bindings, one per
        // descriptor element, as the SPIR-V backend numbers them). The task and mesh programs
        // share the compute stage, so their descriptors and the emulation's own buffers count
        // against one set of per-stage limits.
        u32 output_binding{};
        u32 compute_storage_buffers{has_task ? 4U : 1U};
        u32 compute_sampled_images{};
        u32 compute_resources{compute_storage_buffers};
        for (size_t index = 1; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] == 0) {
                continue;
            }
            const Shader::Info& info{programs[index].info};
            const bool emulated{index == mesh_index || (has_task && index == 1)};
            const auto add = [&](const auto& descriptors, u32* category) {
                const u32 count{Shader::NumDescriptors(descriptors)};
                output_binding += count;
                if (emulated) {
                    compute_resources += count;
                    if (category) {
                        *category += count;
                    }
                }
            };
            add(info.constant_buffer_descriptors, nullptr);
            add(info.storage_buffers_descriptors, &compute_storage_buffers);
            add(info.texture_buffer_descriptors, &compute_sampled_images);
            add(info.image_buffer_descriptors, nullptr);
            add(info.texture_descriptors, &compute_sampled_images);
            add(info.image_descriptors, nullptr);
        }
        if (compute_storage_buffers > device.GetMaxPerStageDescriptorStorageBuffers() ||
            compute_sampled_images > device.GetMaxPerStageDescriptorSampledImages() ||
            compute_resources > device.GetMaxPerStageResources()) {
            LOG_WARNING(Render_Vulkan,
                        "Mesh emulation skipped: {} storage buffers, {} sampled images and {} "
                        "resources exceed the compute stage limits",
                        compute_storage_buffers, compute_sampled_images, compute_resources);
            return nullptr;
        }
        mesh_emulation.emplace();
        mesh_emulation->output_binding = output_binding;
        if (has_task) {
            // After the output: the task payload, offset and argument buffers.
            mesh_emulation->has_task = true;
            mesh_emulation->mesh_stage = static_cast<u32>(mesh_index - 1);
            mesh_emulation->payload_stride = (std::max)(programs[1].mesh.payload_words, 2U);
            mesh_emulation->payload_binding = output_binding + 1;
            mesh_emulation->offsets_binding = output_binding + 2;
            mesh_emulation->args_binding = output_binding + 3;
            mesh_emulation->distribution_spirv =
                Shader::Backend::SPIRV::EmitMeshEmulationDistribution(profile);
        }
        mesh_emulation->block_words = Shader::Backend::SPIRV::MeshEmulationBlockWords(mesh.mesh);
        mesh_emulation->max_primitives = mesh.mesh.max_primitives;
        mesh_emulation->primitive_vertices = mesh.mesh.PrimitiveVertices();
        mesh_emulation->max_vertices = mesh.mesh.max_vertices;
        mesh_emulation->vertex_lines = static_cast<u32>(mesh.mesh.vertex_lines.size());
        for (u32 line = 0; line < mesh.mesh.vertex_lines.size(); ++line) {
            const u32 attribute{mesh.mesh.vertex_lines[line]};
            const u32 position_x{static_cast<u32>(Shader::IR::Attribute::PositionX)};
            if (attribute >= position_x && attribute < position_x + 4) {
                mesh_emulation->position_lines[attribute - position_x] = line;
            }
        }
        static std::atomic<u32> emulated{};
        if (const u32 count{++emulated}; count <= 64) {
            // The input region addresses the mesh program reads (0 is its workgroup index).
            std::string reads;
            for (const Shader::IR::Block* block : mesh.blocks) {
                for (const Shader::IR::Inst& inst : block->Instructions()) {
                    if (inst.GetOpcode() != Shader::IR::Opcode::IsbeRead) {
                        continue;
                    }
                    const Shader::IR::Value address{inst.Arg(0)};
                    reads += address.IsImmediate() ? fmt::format(" {:#x}", address.U32())
                                                   : std::string{" dynamic"};
                }
            }
            LOG_INFO(Render_Vulkan,
                     "Mesh emulation #{}: pipeline {:016x}, {} vertices x {} lines, {} triangles "
                     "per workgroup, output binding {}, task {} (payload {} words), input "
                     "reads:{}",
                     count, hash, mesh.mesh.max_vertices, mesh.mesh.vertex_lines.size(),
                     mesh.mesh.max_primitives, output_binding, has_task,
                     mesh_emulation->payload_stride, reads.empty() ? " none" : reads);
        }
    }
    // A tessellation pipeline the driver would refuse is skipped like a missing mesh pipeline:
    // the draw is dropped (see the pipeline check in the rasterizer) instead of failing the build.
    {
        const Shader::IR::Program* control{};
        const Shader::IR::Program* evaluation{};
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] == 0) {
                continue;
            }
            if (programs[index].stage == Shader::Stage::TessellationControl) {
                control = &programs[index];
            } else if (programs[index].stage == Shader::Stage::TessellationEval) {
                evaluation = &programs[index];
            }
        }
        if (control != nullptr || evaluation != nullptr) {
            const u32 max_patch_size = device.GetMaxTessellationPatchSize();
            const char* reason = nullptr;
            if (!device.IsTessellationSupported()) {
                reason = "the device has no tessellation shaders";
            } else if (control == nullptr || evaluation == nullptr) {
                reason = "it has only one of the control and evaluation stages";
            } else if (control->invocations == 0 || control->invocations > max_patch_size) {
                reason = "the control shader's output vertex count is out of range";
            }
            if (reason != nullptr) {
                LOG_WARNING(Render_Vulkan,
                            "Skipping tessellation pipeline: {} (tcs={} tes={}, tcs output "
                            "vertices {}, patch control points {}, device max patch size {})",
                            reason, control != nullptr, evaluation != nullptr,
                            control != nullptr ? control->invocations : 0,
                            key.state.patch_control_points_minus_one.Value() + 1, max_patch_size);
                return nullptr;
            }
        }
    }
    // Each stage stays within the limit on its own; together they share one descriptor set.
    if (const u32 set_limit = host_info.max_descriptor_set_storage_buffers; set_limit != 0) {
        size_t storage_buffers{};
        for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0;
             index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0) {
                storage_buffers +=
                    Shader::NumDescriptors(programs[index].info.storage_buffers_descriptors);
            }
        }
        // The fallback binds its output buffer (and, for task draws, payload,
        // offsets and indirect arguments) into the same descriptor set.
        const size_t auxiliary_buffers{
            mesh_emulation ? (mesh_emulation->has_task ? 4U : 1U) : 0U};
        if (!FitsStorageBufferSetLimit(storage_buffers, auxiliary_buffers, set_limit)) {
            throw Shader::NotImplementedException(
                "Binding {} storage buffers ({} for mesh fallback) to a descriptor set limited to {}",
                storage_buffers + auxiliary_buffers, auxiliary_buffers, set_limit);
        }
    }
    // Split stages (FileStages): a draw-time vertex stage and optional fragment stage only.
    const size_t fragment_index = Maxwell::MaxShaderProgram - 1;
    const bool has_fragment = key.unique_hashes[fragment_index] != 0;
    const bool split_fits =
        file_stages != nullptr && build_in_parallel && !mesh_emulation && !mesh_unsupported &&
        !uses_vertex_a && uses_vertex_b && layer_source_program == nullptr &&
        key.unique_hashes[2] == 0 && key.unique_hashes[3] == 0 && key.unique_hashes[4] == 0 &&
        programs[1].stage == Shader::Stage::VertexB &&
        SplitStages::StageFits(programs[1].info, Shader::Stage::VertexB) &&
        (!has_fragment ||
         (programs[fragment_index].stage == Shader::Stage::Fragment &&
          SplitStages::StageFits(programs[fragment_index].info, Shader::Stage::Fragment)));
    // A split fragment stage takes every generic as written (SplitStages::Normalize), so one the
    // vertex stage doesn't write reads undefined values where a full pipeline reads the default.
    bool generics_written = true;
    if (split_fits && has_fragment) {
        u32 unwritten{};
        for (size_t index = 0; index < 32; ++index) {
            if (programs[fragment_index].info.loads.Generic(index) &&
                !programs[1].info.stores.Generic(index)) {
                unwritten |= 1U << index;
            }
        }
        if (unwritten != 0) {
            generics_written = false;
            file_stages->NoteUncoveredSplit();
            static std::atomic<u32> logged{};
            if (const u32 count = logged.fetch_add(1, std::memory_order_relaxed) + 1;
                count <= 4096) {
                LOG_INFO(Render_Vulkan,
                         "Split stages: fragment {:016x} reads generics {:#010x} vertex {:016x} "
                         "doesn't write, full pipeline (fallback {})",
                         key.unique_hashes[fragment_index], unwritten, key.unique_hashes[1],
                         count);
            }
        }
    }
    const bool split_stages = split_fits && generics_written;
    std::array<u64, Maxwell::MaxShaderProgram> native_keys{};
    std::array<std::optional<u32>, Maxwell::MaxShaderProgram> engine_texture_bounds{};
    std::array<u32, Maxwell::MaxShaderProgram> texture_banks{};
    std::array<const Shader::Environment*, Maxwell::MaxShaderProgram> program_envs{};
    for (size_t index = 0, env_index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (key.unique_hashes[index] != 0) {
            program_envs[index] = envs[env_index];
            native_keys[index] = envs[env_index]->NativeProgramKey();
            engine_texture_bounds[index] = envs[env_index]->EngineTextureBound();
            texture_banks[index] = envs[env_index]->TextureBoundBuffer();
            ++env_index;
        }
    }
    std::array<std::optional<Shader::RuntimeInfo>, 2> split_infos;

    std::array<const Shader::Info*, Maxwell::MaxShaderStage> infos{};
    std::array<std::vector<u32>, Maxwell::MaxShaderStage> stage_spirv;
    std::array<std::optional<Shader::RuntimeInfo>, Maxwell::MaxShaderStage> deferred_runtime_infos;
    std::array<std::vector<u32>, Maxwell::MaxShaderStage> reference_spirv;

    const Shader::IR::Program* previous_stage{};
    Shader::Backend::Bindings binding;
    for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0; index < Maxwell::MaxShaderProgram;
         ++index) {
        const bool is_emulated_stage = layer_source_program != nullptr &&
                                       index == static_cast<u32>(Maxwell::ShaderType::Geometry);
        if (key.unique_hashes[index] == 0 && !is_emulated_stage) {
            continue;
        }
        UNIMPLEMENTED_IF(index == 0);

        Shader::IR::Program& program{programs[index]};
        const size_t stage_index{index - 1};
        infos[stage_index] = &program.info;
        if (t_dropped_unmapped_pointer_word != nullptr &&
            program.info.binds_unmapped_pointer_word) {
            // Before the pipeline is constructed (a constructed one marks a shader building).
            *t_dropped_unmapped_pointer_word = true;
            return nullptr;
        }

        auto runtime_info{MakeRuntimeInfo(programs, key, program, previous_stage, device)};
        if (mesh_emulation && (program.stage == Shader::Stage::Mesh ||
                               program.stage == Shader::Stage::Task)) {
            runtime_info.mesh_as_compute = true;
            runtime_info.mesh_output_binding = mesh_emulation->output_binding;
            if (mesh_emulation->has_task) {
                runtime_info.mesh_task_payload_binding = mesh_emulation->payload_binding;
                runtime_info.mesh_task_offsets_binding = mesh_emulation->offsets_binding;
                runtime_info.mesh_task_args_binding = mesh_emulation->args_binding;
                runtime_info.mesh_task_payload_stride = mesh_emulation->payload_stride;
            }
            if (program.stage == Shader::Stage::Mesh) {
                mesh_emulation->vertex_spirv = Shader::Backend::SPIRV::EmitMeshEmulationVertex(
                    profile, program.mesh, mesh_emulation->output_binding,
                    mesh_emulation->has_task ? mesh_emulation->args_binding : ~0U,
                    runtime_info.convert_depth_mode && !profile.support_native_ndc,
                    runtime_info.fixed_state_point_size.value_or(1.0f));
            }
        }
        if (split_stages) {
            SplitStages::Normalize(runtime_info, program.stage);
            binding = SplitStages::StageBindings(program.stage);
            split_infos[index == 1 ? 0 : 1] = runtime_info;
        }
        ConvertLegacyToGeneric(program, runtime_info);
        // DUFOLIUM_MESH_EMULATION_DUMP=<dir>: write the emulation's vertex shader for spirv-val.
        // (Emitting the mesh program a second time here to dump its compute shader crashed the
        // build that followed, so only the vertex shader is written.)
        if (mesh_emulation && program.stage == Shader::Stage::Mesh) {
            if (const char* const dump{std::getenv("DUFOLIUM_MESH_EMULATION_DUMP")}) {
                const auto& code{mesh_emulation->vertex_spirv};
                std::ofstream file{fmt::format("{}/{:016x}.vert.spv", dump, hash),
                                   std::ios::binary};
                file.write(reinterpret_cast<const char*>(code.data()),
                           static_cast<std::streamsize>(code.size() * sizeof(u32)));
            }
        }
        if (emit_pools) {
            deferred_runtime_infos[stage_index] = runtime_info;
            if (VideoCommon::Nx2Perf::Verify()) {
                reference_spirv[stage_index] = EmitSPIRV(profile, runtime_info, program, binding);
            }
        } else {
            const auto begin = std::chrono::steady_clock::now();
            stage_spirv[stage_index] = EmitStageSpirv(device, profile, runtime_info, program, binding,
                                                      key.unique_hashes[index], stage_index);
            if (build_in_parallel) {
                AddRuntimeSpirvTime(0, begin);
            }
        }
        previous_stage = &program;
    }
    // PERF-4: the emitted SPIR-V (inline emission only), and with `only` nothing built.
    if (spirv_out != nullptr && !emit_pools) {
        const auto take = [&](size_t slot, const std::vector<u32>& code) {
            spirv_out->hashes[slot] =
                code.empty() ? 0
                             : Common::CityHash64(reinterpret_cast<const char*>(code.data()),
                                                  code.size() * sizeof(u32)) |
                                   1;
            if (spirv_out->code != nullptr) {
                (*spirv_out->code)[slot] = code;
            }
        };
        for (size_t stage = 0; stage < Maxwell::MaxShaderStage; ++stage) {
            take(stage, stage_spirv[stage]);
        }
        static_assert(Maxwell::MaxShaderStage + 1 == StageSpirvOut::Stages);
        take(Maxwell::MaxShaderStage,
             mesh_emulation ? mesh_emulation->vertex_spirv : std::vector<u32>{});
        spirv_out->translated = true;
        if (spirv_out->only) {
            return nullptr;
        }
    }
    std::function<std::array<std::vector<u32>, Maxwell::MaxShaderStage>()> emit_stages;
    if (emit_pools) {
        auto job = std::make_shared<DeferredStages>();
        job->reservation = std::move(reservation);
        job->pools = emit_pools;
        job->programs = std::move(programs);
        job->runtime_infos = std::move(deferred_runtime_infos);
        job->reference_spirv = std::move(reference_spirv);
        for (size_t stage = 0; stage < infos.size(); ++stage) {
            if (infos[stage]) {
                infos[stage] = &job->programs[stage + 1].info;
            }
        }
        emit_stages = [this, job = std::move(job), hashes = key.unique_hashes,
                       split_stages]() mutable {
            const auto begin = std::chrono::steady_clock::now();
            std::array<std::vector<u32>, Maxwell::MaxShaderStage> spirv;
            Shader::Backend::Bindings stage_binding;
            for (size_t stage = 0; stage < spirv.size(); ++stage) {
                if (job->runtime_infos[stage]) {
                    if (split_stages) {
                        stage_binding =
                            SplitStages::StageBindings(job->programs[stage + 1].stage);
                    }
                    spirv[stage] = EmitStageSpirv(device, profile, *job->runtime_infos[stage],
                                                  job->programs[stage + 1], stage_binding,
                                                  hashes[stage + 1], stage,
                                                  job->reference_spirv[stage]);
                }
            }
            auto completed_pools = std::move(job->pools);
            job.reset();
            completed_pools->ReleaseContents();
            {
                std::scoped_lock lock{spare_pools_mutex};
                if (spare_pools.size() < 4) {
                    spare_pools.push_back(std::move(completed_pools));
                }
            }
            AddRuntimeSpirvTime(1, begin);
            return spirv;
        };
    }
    Common::ThreadWorker* const thread_worker{build_in_parallel ? &workers : nullptr};
    const bool prioritize_build =
        build_in_parallel && DepthDrawsWaitEnabled() && IsDepthOnlyDraw(maxwell3d->regs, key);
    static_assert(VideoCommon::EvictedPointerSlots::NumPrograms == Maxwell::MaxShaderProgram);
    VideoCommon::EvictedPointerSlots::Slots mapped_pointers;
    for (size_t index = 0, env_index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (key.unique_hashes[index] != 0) {
            mapped_pointers[index] = envs[env_index++]->MappedStoragePointerKeys();
        }
    }
    std::array<u64, 2> record_variants{};
    if (file_stages && build_in_parallel) {
        file_stages->NoteDemand();
        file_stages->NoteRuntimeKey(native_keys[1]);
        file_stages->NoteRuntimeKey(native_keys[fragment_index]);
        const Shader::Info* const vertex_info = infos[0];
        const Shader::Info* const fragment_info = infos[fragment_index - 1];
        // Built in parallel only at play time, from GraphicsEnvironments.
        const auto reads_of = [&](size_t index) -> std::vector<VideoCommon::EnvRead> {
            if (program_envs[index] == nullptr) {
                return {};
            }
            return static_cast<const VideoCommon::GenericEnvironment*>(program_envs[index])
                ->Reads();
        };
        if (split_stages && split_infos[0] && vertex_info != nullptr) {
            record_variants[0] =
                file_stages->Observe(0, native_keys[1], *split_infos[0], *vertex_info,
                                     engine_texture_bounds[1], texture_banks[1], reads_of(1));
        }
        if (split_stages && split_infos[1] && fragment_info != nullptr) {
            record_variants[1] = file_stages->Observe(
                1, native_keys[fragment_index], *split_infos[1], *fragment_info,
                engine_texture_bounds[fragment_index], texture_banks[fragment_index],
                reads_of(fragment_index));
        }
        // DUF-120: a full pipeline (mesh, task, or stages that don't split) is recorded whole,
        // each stage's reads and the state the program doesn't hold in its full-path set.
        if (!split_stages && !uses_vertex_a) {
            Vulkan::PipelineRecord full_record{
                .unique_hashes = key.unique_hashes,
                .state = key.state,
                .full_path = true,
            };
            for (size_t index = 1; index < Maxwell::MaxShaderProgram; ++index) {
                if (key.unique_hashes[index] == 0) {
                    continue;
                }
                const Shader::Stage stage = program_envs[index]->ShaderStage();
                std::vector<VideoCommon::EnvRead> reads = reads_of(index);
                const auto state_reads = VideoCommon::StageStateReads(*program_envs[index]);
                reads.insert(reads.end(), state_reads.begin(), state_reads.end());
                std::ranges::sort(reads);
                full_record.full_stages[index] = static_cast<u8>(stage);
                full_record.full_keys[index] = native_keys[index];
                full_record.full_variants[index] = file_stages->ObserveFull(
                    stage, native_keys[index], texture_banks[index], reads);
            }
            file_stages->RecordPipeline(full_record);
        }
    }
    auto pipeline = std::make_unique<GraphicsPipeline>(
        scheduler, buffer_cache, texture_cache, vulkan_pipeline_cache, &shader_notify, device,
        descriptor_pool, guest_descriptor_queue, descriptor_buffer_ring, thread_worker, statistics,
        render_pass_cache, key, std::move(stage_spirv), infos, std::move(emit_stages),
        std::move(mesh_emulation), prioritize_build,
        pipeline_libraries.Enabled() ? &pipeline_libraries : nullptr, native_keys[1],
        native_keys[fragment_index], split_stages,
        split_stages ? GraphicsPipeline::SplitBuild::Record : GraphicsPipeline::SplitBuild::Draw,
        record_variants);
    pipeline->SetMappedPointers(std::move(mapped_pointers));
    return pipeline;

} catch (const Shader::Exception& exception) {
    auto hash = key.Hash();
    size_t env_index{0};
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        Shader::Environment& env{*envs[env_index]};
        ++env_index;

        const u32 cfg_offset{static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
        try {
            // Walks the program for the dump; the one that failed may fail here again, and an
            // exception leaving this handler would end the process.
            Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
        } catch (const Shader::Exception&) {
        }
        env.Dump(hash, key.unique_hashes[index]);
    }
    LOG_ERROR(Render_Vulkan, "{}", exception.what());
    return nullptr;
}

namespace {
// Pipelines built on the GPU thread at run time (shader translation, and the SPIR-V unless a worker
// emits it; the driver compile is on workers): the first 400 over 2 ms and every one over 100 ms
// are logged, and the totals every 10 s, to tell how much of the stutter on new content is
// translation.
void ReportRuntimePipeline(const char* kind, std::chrono::steady_clock::time_point begin,
                           const std::string& shaders, const RuntimeBuildSplit& split = {}) {
    static std::chrono::steady_clock::duration total{};
    static RuntimeBuildSplit split_total{};
    static u32 count{}, logged{};
    static auto window = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    const auto elapsed = now - begin;
    total += elapsed;
    split_total.environments += split.environments;
    split_total.translation += split.translation;
    ++count;
    frame_tally.builds += elapsed;
    frame_tally.split.environments += split.environments;
    frame_tally.split.translation += split.translation;
    ++frame_tally.count;
    const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    // Slow builds are always logged with their shaders, to find the programs that are slow to
    // translate.
    if (elapsed > std::chrono::milliseconds{100} ||
        (elapsed > std::chrono::milliseconds{2} && logged < 400)) {
        ++logged;
        // Graphics builds name their environments and translation time too, after the shaders
        // so readers of the older line keep their fields.
        const std::string parts =
            split.environments.count() != 0 || split.translation.count() != 0
                ? fmt::format(" ({:.1f} ms environments, {:.1f} ms translation)",
                              ms(split.environments), ms(split.translation))
                : std::string{};
        LOG_INFO(Render_Vulkan, "{} pipeline built on the GPU thread in {:.1f} ms: {}{}", kind,
                 ms(elapsed), shaders, parts);
    }
    if (now - window > std::chrono::seconds{10}) {
        const auto take = [](auto& counter) {
            return std::chrono::nanoseconds{counter.exchange(0, std::memory_order::relaxed)};
        };
        LOG_INFO(Render_Vulkan,
                 "Runtime pipelines in the last 10 s: {} built, {:.1f} ms on the GPU thread "
                 "({:.1f} ms of it graphics SPIR-V), {:.1f} ms graphics SPIR-V on workers, "
                 "{:.1f} ms of draws held for unbuilt pipelines; graphics on the GPU thread: "
                 "{:.1f} ms environments, {:.1f} ms translation",
                 count, ms(total), ms(take(runtime_spirv_ns[0])), ms(take(runtime_spirv_ns[1])),
                 ms(GraphicsPipeline::TakeHoldTime()), ms(split_total.environments),
                 ms(split_total.translation));
        total = {};
        split_total = {};
        count = 0;
        window = now;
    }
}
} // Anonymous namespace

void PipelineCache::WarnKeptPointer(size_t program, u64 slot) const {
    if ((slot >> 63) != 0) {
        return;
    }
    const u32 index = static_cast<u32>(slot >> 32);
    const u32 offset = static_cast<u32>(slot);
    const size_t stage = program == 0 ? 0 : program - 1;
    const auto& cbufs = maxwell3d->state.shader_stages[stage].const_buffers;
    GPUVAddr value = 0;
    const char* reason = nullptr;
    if (index >= cbufs.size() || !cbufs[index].enabled ||
        offset + sizeof(u64) > cbufs[index].size ||
        !gpu_memory->IsFullyMappedRange(cbufs[index].address + offset, sizeof(u64))) {
        reason = "constant buffer not bound";
    } else {
        value = gpu_memory->Read<u64>(cbufs[index].address + offset);
        if (value == 0) {
            reason = "null";
        } else if (!gpu_memory->IsWithinGPUAddressRange(value)) {
            reason = "outside the GPU address range";
        } else if (!gpu_memory->IsFullyMappedRange(value, 1)) {
            reason = "unmapped";
        }
    }
    if (!reason) {
        return;
    }
    static std::atomic<u64> kept{};
    const u64 count = kept.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count <= 32 || count % 1000 == 0) {
        LOG_WARNING(Render_Vulkan,
                    "Graphics pipeline {:016x} translated again after eviction: s{}:c{}[{:#x}] "
                    "holds {:#x} ({}), kept as the storage buffer pointer it was ({} so far)",
                    graphics_key.Hash(), program, index, offset, value, reason, count);
    }
}

std::unique_ptr<GraphicsPipeline> PipelineCache::RebuildGraphicsPipeline(KeptGraphicsStages kept) {
    std::array<const Shader::Info*, Maxwell::MaxShaderStage> infos{};
    for (size_t stage = 0; stage < infos.size(); ++stage) {
        infos[stage] = kept.infos[stage].get();
    }
    // The pipeline copies the infos it is given; the SPIR-V is unpacked on the worker that builds
    // it. No libraries: the kept SPIR-V builds the whole pipeline, with the same split bindings.
    auto emit = [spirv = std::move(kept.spirv)] {
        std::array<std::vector<u32>, Maxwell::MaxShaderStage> code;
        for (size_t stage = 0; stage < code.size(); ++stage) {
            if (spirv[stage].empty()) {
                continue;
            }
            const std::vector<u8> data = Common::Compression::DecompressDataZSTD(spirv[stage]);
            code[stage].resize(data.size() / sizeof(u32));
            std::memcpy(code[stage].data(), data.data(), code[stage].size() * sizeof(u32));
        }
        return code;
    };
    auto pipeline = std::make_unique<GraphicsPipeline>(
        scheduler, buffer_cache, texture_cache, vulkan_pipeline_cache, &shader_notify, device,
        descriptor_pool, guest_descriptor_queue, descriptor_buffer_ring, &workers, nullptr,
        render_pass_cache, graphics_key, std::array<std::vector<u32>, Maxwell::MaxShaderStage>{},
        infos, std::move(emit), std::move(kept.mesh_emulation),
        DepthDrawsWaitEnabled() && IsDepthOnlyDraw(maxwell3d->regs, graphics_key), nullptr, 0, 0,
        kept.split_stages, GraphicsPipeline::SplitBuild::Draw);
    pipeline->SetMappedPointers(std::move(kept.mapped_pointers));
    return pipeline;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipeline(
    const VideoCommon::EvictedPointerSlots::Slots* keep_pointers) {
    const Common::HitchMeter::ScopedSpan span{Common::HitchMeter::Span::NewPipeline};
    const auto begin = std::chrono::steady_clock::now();
    SCOPE_EXIT {
        std::string shaders = fmt::format("pipeline={:016x}", graphics_key.Hash());
        for (size_t stage = 0; stage < graphics_key.unique_hashes.size(); ++stage) {
            if (graphics_key.unique_hashes[stage] != 0) {
                shaders += fmt::format(" s{}:{:016x}", stage, graphics_key.unique_hashes[stage]);
            }
        }
        t_runtime_build = false;
        ReportRuntimePipeline("Graphics", begin, shaders, t_build_split);
    };
    t_runtime_build = true;
    t_build_split = {};
    GraphicsEnvironments environments;
    GetGraphicsEnvironments(environments, graphics_key.unique_hashes);
    t_build_split.environments = std::chrono::steady_clock::now() - begin;
    if (keep_pointers) {
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (graphics_key.unique_hashes[index] == 0) {
                continue;
            }
            environments.envs[index].KeepStoragePointers((*keep_pointers)[index]);
            for (const u64 slot : (*keep_pointers)[index]) {
                WarnKeptPointer(index, slot);
            }
        }
    }

    std::shared_ptr<ShaderPools> emit_pools;
    auto reservation = emission_budget.TryAcquire(maxwell3d->GetNativeMacroEngine().native_turing);
    if (reservation) {
        {
            std::scoped_lock lock{spare_pools_mutex};
            if (!spare_pools.empty()) {
                emit_pools = std::move(spare_pools.back());
                spare_pools.pop_back();
            }
        }
        if (!emit_pools) {
            emit_pools = std::make_shared<ShaderPools>();
        }
    } else {
        main_pools.ReleaseContents();
    }
    ShaderPools& pools = emit_pools ? *emit_pools : main_pools;
    auto pipeline{CreateGraphicsPipeline(pools, graphics_key, environments.Span(), nullptr, true,
                                         std::move(emit_pools), std::move(reservation))};
    if (!pipeline || pipeline_cache_filename.empty()) {
        return pipeline;
    }
    if (disk_pipelines.contains(graphics_key.Hash())) {
        // In the disk cache already, only not built at boot.
        QueueVulkanPipelineCacheFlush();
        return pipeline;
    }
    disk_pipelines.insert(graphics_key.Hash());
    serialization_thread.QueueWork([this, key = graphics_key, envs = std::move(environments.envs)] {
        boost::container::static_vector<const GenericEnvironment*, Maxwell::MaxShaderProgram>
            env_ptrs;
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0) {
                env_ptrs.push_back(&envs[index]);
            }
        }
        SerializePipeline(key, env_ptrs, pipeline_cache_filename, cache_version,
                          host_info.EnvironmentReadProperties());
    });
    QueueVulkanPipelineCacheFlush();
    return pipeline;
}

ComputePipelineCacheEntry PipelineCache::CreateComputePipeline(const ComputePipelineCacheKey& key,
                                                               const ShaderInfo* shader,
                                                               std::span<const u64> keep_pointers,
                                                               bool build_pipeline) {
    const auto begin = std::chrono::steady_clock::now();
    SCOPE_EXIT {
        ReportRuntimePipeline("Compute", begin,
                              fmt::format("pipeline={:016x} s6:{:016x} address={:#x}", key.Hash(),
                                          key.unique_hash,
                                          kepler_compute->regs.code_loc.Address() +
                                              kepler_compute->launch_description.program_start));
    };
    const GPUVAddr program_base{kepler_compute->regs.code_loc.Address()};
    const auto& qmd{kepler_compute->launch_description};
    ComputeEnvironment env{*kepler_compute, *gpu_memory, program_base, qmd.program_start,
                           shader->lowered_native};
    env.SetCachedSize(shader->size_bytes);
    env.KeepStoragePointers(keep_pointers);

    main_pools.ReleaseContents();
    auto entry{CreateComputePipeline(main_pools, key, env, nullptr, build_pipeline,
                                     build_pipeline)};
    if (const char* directory = std::getenv("DUFOLIUM_SHADER_DUMP");
        directory && !entry.pipeline && env.CanBeSerialized()) {
        const auto path = std::filesystem::path{directory} /
                          fmt::format("failed-compute-{:016x}-v{}.env", key.unique_hash, cache_version);
        std::ofstream file{path, std::ios::binary};
        if (file) {
            env.Serialize(file, host_info.EnvironmentReadProperties());
            LOG_INFO(Render_Vulkan, "Captured failed compute environment: {} written={}",
                     path.string(), file.good());
        }
    }
    if (ComputeFingerprintOn()) {
        const ComputeAnswers::Shape play_shape{env.LocalMemorySize(), key.shared_memory_size,
                                               key.workgroup_size};
        // Whether play's answers record this translation, and if not, why (only native programs
        // with a built pipeline and no failure are recorded).
        const char* const recorded =
            !ComputePrecacheAnswersEnabled()        ? "no: answers off"
            : !env.IsNativeProgram()                ? "no: not a native program"
            : !(entry.pipeline || !build_pipeline)  ? "no: pipeline not built"
            : !entry.failure.empty()                ? "no: translation failed"
                                                    : "yes";
        LOG_INFO(Render_Vulkan,
                 "Compute fingerprint {:016x}: play's reads {:016x} ({} kept pointers, {} reads, "
                 "recorded in answers: {})",
                 key.unique_hash, ComputeAnswers::VariantHash(env.Reads(), play_shape),
                 keep_pointers.size(), env.Reads().size(), recorded);
        // Before Record adds play's variant: what the table held differs from it how.
        if (const std::string nearest =
                GetComputeAnswers().DescribeNearest(key.unique_hash, env.Reads(), play_shape);
            !nearest.empty()) {
            LOG_INFO(Render_Vulkan, "Compute fingerprint {:016x}: play's reads are new to the "
                                    "table; {}",
                     key.unique_hash, nearest);
        }
    }
    if (ComputePrecacheAnswersEnabled() && env.IsNativeProgram() &&
        (entry.pipeline || !build_pipeline) && entry.failure.empty()) {
        // Keyed by program: the game files' record may hold another dispatch shape than play's.
        // Recorded unbuilt: only the precache marks a variant built (play's build may not stay
        // in the driver's cache, and the precache skips what the disk cache already builds).
        if (GetComputeAnswers().Record(
                key.unique_hash, env.Reads(),
                {env.LocalMemorySize(), key.shared_memory_size, key.workgroup_size}, false)) {
            serialization_thread.QueueWork([] { GetComputeAnswers().SaveIfDirty(); });
        }
    }
    if ((!entry.pipeline && build_pipeline) || pipeline_cache_filename.empty()) {
        return entry;
    }
    serialization_thread.QueueWork([this, key, env_ = std::move(env)] {
        SerializePipeline(key, std::array<const GenericEnvironment*, 1>{&env_},
                          pipeline_cache_filename, cache_version,
                          host_info.EnvironmentReadProperties());
    });
    QueueVulkanPipelineCacheFlush();
    return entry;
}

ComputePipelineCacheEntry PipelineCache::CreateComputePipeline(
    ShaderPools& pools, const ComputePipelineCacheKey& key, Shader::Environment& env,
    PipelineStatistics* statistics, bool build_in_parallel, bool build_pipeline) try {
    auto hash = key.Hash();
    if (device.HasBrokenCompute()) {
        LOG_ERROR(Render_Vulkan, "Skipping {:#016x}", hash);
        return {.failure = "Device reports broken compute support"};
    }

    LOG_DEBUG(Render_Vulkan, "{:#016x}", hash);

    Shader::Maxwell::Flow::CFG cfg{env, pools.flow_block, env.StartAddress()};

    // Dump it before error.
    if (Settings::values.dump_guest_shaders) {
        env.Dump(hash, key.unique_hash);
    }

    auto program{TranslateProgram(pools.inst, pools.block, env, cfg, host_info)};
    NoteFmzMultiplies(key.unique_hash, program.fmz_multiplies);
    if (env.IsNativeProgram() && Settings::values.native_write_extents.GetValue()) {
        Shader::Optimization::AddWriteExtentsPass(program, host_info);
    }
    NoteBarrierComputeProgram(device, key.unique_hash, program);
    ClampSharedMemory(device, key.unique_hash, program, false);
    Shader::g_log_shader_hash = key.unique_hash; // PERF-22c: named in the emitter's logs
    // DUFOLIUM_GMEM_BRANCH_HASHES=<hex>,... (a test): these compute programs route global memory
    // with one branch per candidate buffer instead of the NonUniform select, which Mesa lowers to
    // a per-lane loop around every access (seconds of compile for a large program).
    static const std::vector<u64> branch_hashes = [] {
        std::vector<u64> result;
        const char* const value = std::getenv("DUFOLIUM_GMEM_BRANCH_HASHES");
        for (const char* cursor = value; cursor != nullptr && *cursor != '\0';) {
            char* end{};
            const u64 hash = std::strtoull(cursor, &end, 16);
            if (end == cursor) {
                break;
            }
            result.push_back(hash);
            cursor = *end == ',' ? end + 1 : end;
        }
        return result;
    }();
    const bool branch_route = !branch_hashes.empty() && profile.select_global_memory_buffer &&
                              std::ranges::find(branch_hashes, key.unique_hash) !=
                                  branch_hashes.end();
    std::optional<Shader::Profile> branch_profile;
    if (branch_route) {
        branch_profile = profile;
        branch_profile->select_global_memory_buffer = false;
        LOG_INFO(Render_Vulkan,
                 "Compute program {:016x}: global memory by branches (GMEM_BRANCH_HASHES)",
                 key.unique_hash);
    }
    const Shader::Profile& emit_profile = branch_profile ? *branch_profile : profile;
    std::vector<u32> code{EmitSPIRV(emit_profile, program)};
    Shader::g_log_shader_hash = 0;
    LOG_DEBUG(Render_Vulkan, "Compute program {:016x}: {} SPIR-V words", key.unique_hash,
              code.size());
    LogSpirvShape(key.unique_hash, code);
    if (ComputeFingerprintOn()) {
        u64 spirv_hash = 0xcbf29ce484222325ULL;
        for (const u32 word : code) {
            spirv_hash = (spirv_hash ^ word) * 0x100000001b3ULL;
        }
        LOG_INFO(Render_Vulkan,
                 "Compute fingerprint {:016x} pipeline {:016x} ({}): SPIR-V {:016x}, {} words, "
                 "local {} shared {} workgroup {}x{}x{}, global memory by {}",
                 key.unique_hash, key.Hash(), build_in_parallel ? "play" : "precache or rebuild",
                 spirv_hash, code.size(), env.LocalMemorySize(), key.shared_memory_size,
                 key.workgroup_size[0], key.workgroup_size[1], key.workgroup_size[2],
                 emit_profile.select_global_memory_buffer ? "select" : "branches");
    }
    device.SaveShader(code);
    if (!build_pipeline) {
        return {.null_pointer_slots =
                    env.IsNativeProgram() ? env.NullStoragePointerSlots()
                                          : std::vector<Shader::StoragePointerSlot>{},
                .mapped_pointers =
                    env.IsNativeProgram() ? env.MappedStoragePointerKeys() : std::vector<u64>{}};
    }

    vk::ShaderModule spv_module{BuildShader(device, code)};

    // Text log + .spv dump. Same split as the graphics path.
    const bool should_log = GPU::Logging::IsActive();
    const bool should_dump = Settings::values.gpu_log_shader_dumps.GetValue() ||
                             std::getenv("DUFOLIUM_SPIRV_DUMP") != nullptr;
    if (should_log || should_dump) {
        const std::string shader_name = fmt::format("shader_{:016x}_compute", key.unique_hash);
        if (should_log) {
            const std::string shader_info = fmt::format("SPIR-V size: {} bytes, hash: {:016x}",
                code.size() * sizeof(u32), key.unique_hash);
            GPU::Logging::GPULogger::GetInstance().LogShaderCompilation(shader_name, shader_info);
        }
        if (should_dump) {
            GPU::Logging::DumpSpirvShader(key.unique_hash,
                                          std::span<const u32>(code.data(), code.size()));
        }
    }

    if (device.HasDebuggingToolAttached()) {
        const auto name{fmt::format("Shader {:016x}", key.unique_hash)};
        spv_module.SetObjectNameEXT(name.c_str());
    }
    Common::ThreadWorker* const thread_worker{build_in_parallel ? &workers : nullptr};
    const Shader::Info info{std::move(program.info)};
    if (!thread_worker) {
        // The driver compiles on this thread. Precache and boot workers would otherwise hold their
        // IR through the compile, up to hundreds of MiB for one large shader.
        program = {};
        code = std::vector<u32>{};
        pools.block.Free();
        pools.inst.Free();
    }
    return {.pipeline = std::make_unique<ComputePipeline>(
                device, scheduler,
                precache_side_cache != nullptr ? *precache_side_cache : vulkan_pipeline_cache,
                descriptor_pool, guest_descriptor_queue,
                descriptor_buffer_ring, thread_worker, statistics, &shader_notify, info,
                std::move(spv_module), key.unique_hash),
            .null_pointer_slots = env.IsNativeProgram() ? env.NullStoragePointerSlots()
                                                        : std::vector<Shader::StoragePointerSlot>{},
            .mapped_pointers =
                env.IsNativeProgram() ? env.MappedStoragePointerKeys() : std::vector<u64>{}};

} catch (const Shader::Exception& exception) {
    LOG_ERROR(Render_Vulkan, "Compute pipeline compilation failed shader={:#016x} pipeline={:#016x}: {}",
              key.unique_hash, key.Hash(), exception.what());
    return {.failure = exception.what()};
}

void PipelineCache::SerializeVulkanPipelineCache(const std::filesystem::path& filename,
                                                 const vk::PipelineCache& pipeline_cache,
                                                 u32 cache_version) {
    // Written beside the cache and renamed over it: the emulator stopped mid-write left the cache
    // empty, and every later boot failed to read it.
    auto temporary = filename;
    temporary += ".tmp";
    std::ofstream file(temporary, std::ios::binary);
    if (!file.is_open()) {
        LOG_ERROR(Common_Filesystem, "Failed to open Vulkan driver pipeline cache file {}",
                  Common::FS::PathToUTF8String(temporary));
        return;
    }
    try {
        file.exceptions(std::ifstream::failbit);
        file.write(VULKAN_CACHE_MAGIC_NUMBER.data(), VULKAN_CACHE_MAGIC_NUMBER.size())
            .write(reinterpret_cast<const char*>(&cache_version), sizeof(cache_version));

        size_t cache_size = 0;
        std::vector<char> cache_data;
        if (const auto cache_hold = HoldMainPipelineCache(); pipeline_cache) {
            pipeline_cache.Read(&cache_size, nullptr);
            cache_data.resize(cache_size);
            pipeline_cache.Read(&cache_size, cache_data.data());
        }
        file.write(cache_data.data(), cache_size);
        file.close();
    } catch (const std::ios_base::failure& e) {
        // The cache stays as it was: only the file being written goes.
        LOG_ERROR(Common_Filesystem, "{}", e.what());
        file.exceptions(std::ios::goodbit);
        file.close();
        std::error_code remove_error;
        std::filesystem::remove(temporary, remove_error);
        return;
    }
    std::error_code error;
    std::filesystem::rename(temporary, filename, error);
    if (error) {
        LOG_ERROR(Common_Filesystem, "Failed to replace Vulkan driver pipeline cache file {}: {}",
                  Common::FS::PathToUTF8String(filename), error.message());
        std::filesystem::remove(temporary, error);
        return;
    }

    LOG_INFO(Render_Vulkan, "Vulkan driver pipelines cached at: {}",
             Common::FS::PathToUTF8String(filename));
}

vk::PipelineCache PipelineCache::LoadVulkanPipelineCache(const std::filesystem::path& filename,
                                                         u32 expected_cache_version) {
    const auto create_pipeline_cache = [this](size_t data_size, const void* data) {
        VkPipelineCacheCreateInfo pipeline_cache_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .initialDataSize = data_size,
            .pInitialData = data};
        return device.GetLogical().CreatePipelineCache(pipeline_cache_ci);
    };
    try {
        std::ifstream file(filename, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            return create_pipeline_cache(0, nullptr);
        }
        file.exceptions(std::ifstream::failbit);
        const auto end{file.tellg()};
        file.seekg(0, std::ios::beg);

        std::array<char, 8> magic_number;
        u32 cache_version;
        // A file cut short (the emulator stopped while writing it) would throw from the reads
        // below, and macOS's libc++ throws an ios_base::failure the handler doesn't match.
        if (static_cast<size_t>(end) < magic_number.size() + sizeof(cache_version)) {
            file.close();
            LOG_ERROR(Common_Filesystem, "Truncated Vulkan driver pipeline cache file, deleting it");
            Common::FS::RemoveFile(filename);
            return create_pipeline_cache(0, nullptr);
        }
        file.read(magic_number.data(), magic_number.size())
            .read(reinterpret_cast<char*>(&cache_version), sizeof(cache_version));
        if (magic_number != VULKAN_CACHE_MAGIC_NUMBER || cache_version != expected_cache_version) {
            file.close();
            if (Common::FS::RemoveFile(filename)) {
                if (magic_number != VULKAN_CACHE_MAGIC_NUMBER) {
                    LOG_ERROR(Common_Filesystem, "Invalid Vulkan driver pipeline cache file");
                }
                if (cache_version != expected_cache_version) {
                    LOG_INFO(Common_Filesystem, "Deleting old Vulkan driver pipeline cache");
                }
            } else {
                LOG_ERROR(Common_Filesystem,
                          "Invalid Vulkan pipeline cache file and failed to delete it in \"{}\"",
                          Common::FS::PathToUTF8String(filename));
            }
            return create_pipeline_cache(0, nullptr);
        }

        static constexpr size_t header_size = magic_number.size() + sizeof(cache_version);
        const size_t cache_size = static_cast<size_t>(end) - header_size;
        std::vector<char> cache_data(cache_size);
        file.read(cache_data.data(), cache_size);

        LOG_INFO(Render_Vulkan,
                 "Loaded Vulkan driver pipeline cache: {}", Common::FS::PathToUTF8String(filename));

        try {
            return create_pipeline_cache(cache_size, cache_data.data());
        } catch (const vk::Exception& e) {
            // The blob came from another driver or driver version (e.g. switching between
            // MoltenVK and KosmicKrisp on macOS): the driver rejects it. Start empty instead of
            // aborting, and drop the stale file so the next run doesn't retry it.
            LOG_ERROR(Render_Vulkan,
                      "Driver rejected the Vulkan pipeline cache file ({}), starting with an empty "
                      "cache and deleting it",
                      e.what());
            Common::FS::RemoveFile(filename);
            return create_pipeline_cache(0, nullptr);
        }

    } catch (const std::ios_base::failure& e) {
        LOG_ERROR(Common_Filesystem, "{}", e.what());
        if (!Common::FS::RemoveFile(filename)) {
            LOG_ERROR(Common_Filesystem, "Failed to delete Vulkan driver pipeline cache file {}",
                      Common::FS::PathToUTF8String(filename));
        }

        return create_pipeline_cache(0, nullptr);
    }
}

} // namespace Vulkan
