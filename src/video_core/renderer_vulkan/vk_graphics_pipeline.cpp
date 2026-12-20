// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <optional>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include <fmt/format.h>

#include "video_core/renderer_vulkan/pipeline_build_trace.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/vk_file_stages.h"
#include "video_core/renderer_vulkan/vk_pipeline_library.h"

#include "video_core/host_shaders/lrz_depth_write_frag_spv.h"
#include "common/switch_use.h"
#include "common/bit_field.h"
#include "common/cityhash.h"
#include "common/hitch_meter.h"
#include "common/memory_detect.h"
#include "common/scope_exit.h"
#include "common/zstd_compression.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_frame_dump.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/nx2_crumbs.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_handle_program.h"
#include "video_core/shader_notify.h"
#include "video_core/texture_cache/texture_cache.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "common/settings.h"
#include "shader_recompiler/exception.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/nx2_pass_replay_sizing.h"
#include "video_core/nx2_profile.h"

#ifdef NDEBUG
#define LAMBDA_FORCEINLINE __attribute__((always_inline))
#else
#define LAMBDA_FORCEINLINE
#endif

namespace Vulkan {

namespace {
/// DUFOLIUM_TEST_SHARED_PIPELINE_LAYOUTS use counter: at 1, 2, 4, 8... layouts made.
void CountSharedLayouts(PipelineLayoutCache& cache) {
    static std::atomic<u64> logged_at{};
    const auto [created, shared] = cache.Counts();
    if (created == 0 || (created & (created - 1)) != 0 ||
        logged_at.exchange(created, std::memory_order_relaxed) == created) {
        return;
    }
    LOG_INFO(Render_Vulkan,
             "Graphics pipeline layouts shared: {} made, {} pipelines took one already made "
             "(DUFOLIUM_TEST_SHARED_PIPELINE_LAYOUTS)",
             created, shared);
}
} // Anonymous namespace

namespace {
/// Bytes of zstd SPIR-V kept by live pipelines (GraphicsPipeline::KeptLiveBytes).
std::atomic<u64> kept_live_bytes{};
} // Anonymous namespace
namespace {
/// DUFOLIUM_HANDLE_TABLE_ARRAYS: draws binding a table of handles the shader indexes, and the
/// elements they bind (each evaluated from the table and visited in the texture cache), every
/// 10 s. Log only; only such draws count.
void NoteHandleTableBind(u32 elements) {
    static std::atomic<u64> arrays{}, bound{};
    static std::atomic<s64> window_start{};
    arrays.fetch_add(1, std::memory_order_relaxed);
    bound.fetch_add(elements, std::memory_order_relaxed);
    const s64 now = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 start = window_start.load(std::memory_order_relaxed);
    if (start == 0) {
        window_start.compare_exchange_strong(start, now, std::memory_order_relaxed);
    } else if (now - start >= 10'000 &&
               window_start.compare_exchange_strong(start, now, std::memory_order_relaxed)) {
        const double seconds = static_cast<double>(now - start) / 1000.0;
        LOG_INFO(Render_Vulkan,
                 "Handle table arrays bound: {:.0f}/s, {:.0f} elements/s (each evaluated and "
                 "visited)",
                 static_cast<double>(arrays.exchange(0, std::memory_order_relaxed)) / seconds,
                 static_cast<double>(bound.exchange(0, std::memory_order_relaxed)) / seconds);
    }
}

using boost::container::small_vector;
using boost::container::static_vector;
using Shader::ImageBufferDescriptor;
using Shader::Backend::SPIRV::RENDERAREA_LAYOUT_OFFSET;
using Shader::Backend::SPIRV::RESCALING_LAYOUT_DOWN_FACTOR_OFFSET;
using Shader::Backend::SPIRV::RESCALING_LAYOUT_WORDS_OFFSET;
using Tegra::Texture::TexturePair;
using VideoCore::Surface::PixelFormat;
using VideoCore::Surface::PixelFormatFromDepthFormat;
using VideoCore::Surface::PixelFormatFromRenderTargetFormat;

constexpr size_t NUM_STAGES = Maxwell::MaxShaderStage;

// Qualcomm's driver keeps LRZ on for pipelines with no fragment shader, so depth-only passes
// get one that writes depth (see needs_lrz_disable). DUFOLIUM_LRZ_WORKAROUND=0 turns it off.
bool NeedsLrzDepthWrite(const Device& device) {
    static const bool enabled = [] {
        const char* value = std::getenv("DUFOLIUM_LRZ_WORKAROUND");
        return value == nullptr || value[0] != '0';
    }();
    return enabled && device.GetDriverID() == VK_DRIVER_ID_QUALCOMM_PROPRIETARY;
}

// The stage of a program: task and mesh programs sit in the vertex and tessellation slots.
VkShaderStageFlagBits StageFlag(const Shader::Info& info, VkShaderStageFlagBits slot_stage) {
    if (info.is_task) {
        return VK_SHADER_STAGE_TASK_BIT_EXT;
    }
    if (info.is_mesh) {
        return VK_SHADER_STAGE_MESH_BIT_EXT;
    }
    return slot_stage;
}

DescriptorLayoutBuilder MakeBuilder(const Device& device, std::span<const Shader::Info> infos,
                                    const std::optional<MeshEmulationSetup>& mesh_emulation = {}) {
    DescriptorLayoutBuilder builder{device};
    if (mesh_emulation) {
        builder.EnableMeshEmulation();
    }
    for (size_t index = 0; index < infos.size(); ++index) {
        static constexpr std::array stages{
            VK_SHADER_STAGE_VERTEX_BIT,
            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
            VK_SHADER_STAGE_GEOMETRY_BIT,
            VK_SHADER_STAGE_FRAGMENT_BIT,
        };
        // Mesh emulation: the mesh program's resources are read by its compute shader.
        const bool emulated{infos[index].is_mesh || infos[index].is_task};
        const VkShaderStageFlags stage{
            mesh_emulation && emulated
                ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_COMPUTE_BIT)
                : static_cast<VkShaderStageFlags>(StageFlag(infos[index], stages.at(index)))};
        builder.Add(infos[index], stage);
    }
    if (mesh_emulation) {
        builder.AddMeshEmulationOutput(mesh_emulation->output_binding);
        if (mesh_emulation->has_task) {
            builder.AddMeshEmulationOutput(mesh_emulation->payload_binding);
            builder.AddMeshEmulationOutput(mesh_emulation->offsets_binding);
            builder.AddMeshEmulationOutput(mesh_emulation->args_binding);
        }
    }
    return builder;
}

template <class StencilFace>
VkStencilOpState GetStencilFaceState(const StencilFace& face) {
    return {
        .failOp = MaxwellToVK::StencilOp(face.ActionStencilFail()),
        .passOp = MaxwellToVK::StencilOp(face.ActionDepthPass()),
        .depthFailOp = MaxwellToVK::StencilOp(face.ActionDepthFail()),
        .compareOp = MaxwellToVK::ComparisonOp(face.TestFunc()),
        .compareMask = 0,
        .writeMask = 0,
        .reference = 0,
    };
}

bool SupportsPrimitiveRestart(VkPrimitiveTopology topology) {
    static constexpr std::array unsupported_topologies{
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
        VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
        // VK_PRIMITIVE_TOPOLOGY_QUAD_LIST_EXT,
    };
    return std::ranges::find(unsupported_topologies, topology) == unsupported_topologies.end();
}

bool IsLine(VkPrimitiveTopology topology) {
    static constexpr std::array line_topologies{
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
        // VK_PRIMITIVE_TOPOLOGY_LINE_LOOP_EXT,
    };
    return std::ranges::find(line_topologies, topology) != line_topologies.end();
}

VkViewportSwizzleNV UnpackViewportSwizzle(u16 swizzle) {
    union Swizzle {
        u32 raw;
        BitField<0, 3, Maxwell::ViewportSwizzle> x;
        BitField<4, 3, Maxwell::ViewportSwizzle> y;
        BitField<8, 3, Maxwell::ViewportSwizzle> z;
        BitField<12, 3, Maxwell::ViewportSwizzle> w;
    };
    const Swizzle unpacked{swizzle};
    return VkViewportSwizzleNV{
        .x = MaxwellToVK::ViewportSwizzle(unpacked.x),
        .y = MaxwellToVK::ViewportSwizzle(unpacked.y),
        .z = MaxwellToVK::ViewportSwizzle(unpacked.z),
        .w = MaxwellToVK::ViewportSwizzle(unpacked.w),
    };
}

PixelFormat DecodeFormat(u8 encoded_format) {
    const auto format{static_cast<Tegra::RenderTargetFormat>(encoded_format)};
    if (format == Tegra::RenderTargetFormat::NONE) {
        return PixelFormat::Invalid;
    }
    return PixelFormatFromRenderTargetFormat(format);
}

RenderPassKey MakeRenderPassKey(const FixedPipelineState& state, const Device& device) {
    RenderPassKey key{};
    std::ranges::transform(state.color_formats, key.color_formats.begin(), DecodeFormat);
    if (state.depth_enabled != 0) {
        const auto depth_format{static_cast<Tegra::DepthFormat>(state.depth_format.Value())};
        key.depth_format = PixelFormatFromDepthFormat(depth_format);
    } else {
        key.depth_format = PixelFormat::Invalid;
    }
    key.samples = MaxwellToVK::MsaaMode(state.msaa_mode);
    const bool has_color = std::ranges::any_of(key.color_formats, [](PixelFormat format) {
        return format != PixelFormat::Invalid;
    });
    key.resolve_color =
        key.samples != VK_SAMPLE_COUNT_1_BIT && has_color && device.IsTiler();
    return key;
}

size_t NumAttachments(const FixedPipelineState& state) {
    size_t num{};
    for (size_t index = 0; index < Maxwell::NumRenderTargets; ++index) {
        const auto format{static_cast<Tegra::RenderTargetFormat>(state.color_formats[index])};
        if (format != Tegra::RenderTargetFormat::NONE) {
            num = index + 1;
        }
    }
    return num;
}

template <typename Spec>
bool Passes(const std::array<bool, NUM_STAGES>& stages, const StageInfos& stage_infos) {
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        if (!Spec::enabled_stages[stage] && stages[stage]) {
            return false;
        }
        const auto& info{stage_infos[stage]};
        if constexpr (!Spec::has_storage_buffers) {
            if (!info.storage_buffers_descriptors.empty()) {
                return false;
            }
        }
        if constexpr (!Spec::has_texture_buffers) {
            if (!info.texture_buffer_descriptors.empty()) {
                return false;
            }
        }
        if constexpr (!Spec::has_image_buffers) {
            if (!info.image_buffer_descriptors.empty()) {
                return false;
            }
        }
        if constexpr (!Spec::has_images) {
            if (!info.image_descriptors.empty()) {
                return false;
            }
        }
    }
    return true;
}

using ConfigureFuncPtr = GraphicsPipeline::ConfigureFuncs;

template <typename Spec, typename... Specs>
ConfigureFuncPtr FindSpec(const std::array<bool, NUM_STAGES>& stages,
                          const StageInfos& stage_infos) {
    if constexpr (sizeof...(Specs) > 0) {
        if (!Passes<Spec>(stages, stage_infos)) {
            return FindSpec<Specs...>(stages, stage_infos);
        }
    }
    return GraphicsPipeline::MakeConfigureSpecFunc<Spec>();
}

struct SimpleVertexFragmentSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, true};
    static constexpr bool has_storage_buffers = false;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = false;
};

struct SimpleVertexSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, false};
    static constexpr bool has_storage_buffers = false;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = false;
};

struct SimpleStorageSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, true};
    static constexpr bool has_storage_buffers = true;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = false;
};

struct SimpleImageSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, false, false, false, true};
    static constexpr bool has_storage_buffers = false;
    static constexpr bool has_texture_buffers = false;
    static constexpr bool has_image_buffers = false;
    static constexpr bool has_images = true;
};

struct DefaultSpec {
    static constexpr std::array<bool, 5> enabled_stages{true, true, true, true, true};
    static constexpr bool has_storage_buffers = true;
    static constexpr bool has_texture_buffers = true;
    static constexpr bool has_image_buffers = true;
    static constexpr bool has_images = true;
};

ConfigureFuncPtr ConfigureFunc(const std::array<bool, NUM_STAGES>& stages,
                               const StageInfos& infos) {
    return FindSpec<SimpleVertexSpec, SimpleVertexFragmentSpec, SimpleStorageSpec, SimpleImageSpec,
                    DefaultSpec>(stages, infos);
}

std::atomic<std::chrono::nanoseconds::rep> hold_time_ns{};
/// Never reset: the worst frame line takes differences of it.
std::atomic<std::chrono::nanoseconds::rep> hold_time_total_ns{};
// DUFOLIUM_TEXTURE_MEMO_VERIFY=1, read once: draws resolved from a memo are also resolved in full
// and compared.
bool TextureMemoVerify() {
    static const bool verify = [] {
        const char* const value = std::getenv("DUFOLIUM_TEXTURE_MEMO_VERIFY");
        return value != nullptr && value[0] == '1';
    }();
    return verify;
}

// Texture memo counts, logged every 10 s with DUFOLIUM_GPU_PROFILE or the verify env.
std::atomic<u64> g_memo_hits{};
std::atomic<u64> g_memo_misses{};
std::atomic<u64> g_memo_mismatches{};

// Counters the drawing thread writes: a plain load and store, not a locked add.
void Count(std::atomic<u64>& counter) {
    counter.store(counter.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
}

void ReportTextureMemo() {
    if (!VideoCommon::Nx2Profile::Enabled() && !TextureMemoVerify()) {
        return;
    }
    using Clock = std::chrono::steady_clock;
    static Clock::time_point next_report{};
    const Clock::time_point now = Clock::now();
    if (now < next_report) {
        return;
    }
    const bool first = next_report == Clock::time_point{};
    next_report = now + std::chrono::seconds{10};
    const u64 hits = g_memo_hits.exchange(0, std::memory_order_relaxed);
    const u64 misses = g_memo_misses.exchange(0, std::memory_order_relaxed);
    if (!first && (hits != 0 || misses != 0)) {
        LOG_INFO(Render_Vulkan,
                 "Texture memo: {} draws resolved from the memo, {} in full in 10 s; {} verify "
                 "mismatches in total",
                 hits, misses, g_memo_mismatches.load(std::memory_order_relaxed));
    }
}

u64 SpirvHash(std::span<const u32> code) {
    return Common::CityHash64(reinterpret_cast<const char*>(code.data()), code.size_bytes()) | 1;
}

/// Hashes the state a library is built from, field by field (create infos carry pointers).
class StateHash {
public:
    explicit StateHash(u64 seed) : value{seed} {}

    template <typename T>
    void Add(const T& data) {
        static_assert(std::is_trivially_copyable_v<T>);
        Bytes(&data, sizeof(T));
    }

    template <typename T>
    void AddSpan(std::span<const T> data) {
        Add(data.size());
        Bytes(data.data(), data.size_bytes());
    }

    [[nodiscard]] u64 Value() const noexcept {
        return value;
    }

private:
    void Bytes(const void* data, size_t size) {
        value = Common::CityHash64WithSeed(static_cast<const char*>(data), size, value);
    }

    u64 value;
};

enum class LibraryPart : u8 { VertexInput, PreRasterization, FragmentShader, FragmentOutput };

LibraryPart LibraryPartOf(VkDynamicState state) {
    switch (state) {
    case VK_DYNAMIC_STATE_VERTEX_INPUT_EXT:
    case VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT:
    case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY_EXT:
    case VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE_EXT:
        return LibraryPart::VertexInput;
    case VK_DYNAMIC_STATE_DEPTH_BOUNDS:
    case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK:
    case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK:
    case VK_DYNAMIC_STATE_STENCIL_REFERENCE:
    case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE_EXT:
    case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE_EXT:
    case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP_EXT:
    case VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE_EXT:
    case VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE_EXT:
    case VK_DYNAMIC_STATE_STENCIL_OP_EXT:
        return LibraryPart::FragmentShader;
    case VK_DYNAMIC_STATE_BLEND_CONSTANTS:
    case VK_DYNAMIC_STATE_LOGIC_OP_EXT:
    case VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT:
    case VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT:
    case VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT:
    case VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT:
    case VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT:
    case VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT:
    case VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT:
        return LibraryPart::FragmentOutput;
    default:
        return LibraryPart::PreRasterization;
    }
}

/// The state MakePipeline built, split between the libraries. Null pointers and empty spans are
/// structures not chained.
struct LibraryState {
    VkPipelineCreateFlags flags{};
    VkRenderPass render_pass{};
    VkPipelineLayout library_layout{};
    VkPipelineLayout pipeline_layout{};
    u64 layout_hash{};
    std::array<u64, NUM_STAGES> stage_hashes{};
    std::span<const VkVertexInputBindingDescription> bindings;
    std::span<const VkVertexInputBindingDivisorDescriptionEXT> divisors;
    std::span<const VkVertexInputAttributeDescription> attributes;
    const VkPipelineVertexInputStateCreateInfo* vertex_input{};
    const VkPipelineInputAssemblyStateCreateInfo* input_assembly{};
    const VkPipelineViewportStateCreateInfo* viewport{};
    std::span<const VkViewportSwizzleNV> swizzles;
    const VkPipelineViewportDepthClipControlCreateInfoEXT* depth_clip{};
    const VkPipelineRasterizationStateCreateInfo* rasterization{};
    const VkPipelineRasterizationLineStateCreateInfoEXT* line{};
    const VkPipelineRasterizationConservativeStateCreateInfoEXT* conservative{};
    const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT* provoking{};
    const VkPipelineMultisampleStateCreateInfo* multisample{};
    const VkPipelineDepthStencilStateCreateInfo* depth_stencil{};
    const VkPipelineColorBlendStateCreateInfo* color_blend{};
    std::span<const VkDynamicState> dynamic_states;
    const VkPipelineShaderStageCreateInfo* vertex_stage{};
    const VkPipelineShaderStageCreateInfo* fragment_stage{};
    std::span<const u32> vertex_code;
    std::span<const u32> fragment_code;
    // Split stages: each stage library has its own layout, and draws are counted by FileStages.
    bool split{};
    std::array<VkPipelineLayout, 2> stage_library_layouts{};
    std::array<u64, 2> stage_layout_hashes{};
    std::array<u64, 2> native_keys{};
    FileStages* file_stages{};
};

/// Builds the libraries `s` needs that aren't kept (none with `link_only`) and fast-links a
/// pipeline from them. Null when `link_only` finds one missing, or with static rasterizer
/// discard, where the link would leave the fragment libraries out.
vk::Pipeline LinkFromLibraries(const Device& device, PipelineLibraries& libraries,
                               const LibraryState& s, bool link_only,
                               std::array<u64, 4>* linked_keys = nullptr) {
    static_vector<VkDynamicState, 34> vertex_input_dynamic;
    static_vector<VkDynamicState, 34> pre_raster_dynamic;
    static_vector<VkDynamicState, 34> fragment_dynamic;
    static_vector<VkDynamicState, 34> output_dynamic;
    for (const VkDynamicState state : s.dynamic_states) {
        switch (LibraryPartOf(state)) {
        case LibraryPart::VertexInput:
            vertex_input_dynamic.push_back(state);
            break;
        case LibraryPart::PreRasterization:
            pre_raster_dynamic.push_back(state);
            break;
        case LibraryPart::FragmentShader:
            fragment_dynamic.push_back(state);
            break;
        case LibraryPart::FragmentOutput:
            output_dynamic.push_back(state);
            // Multisample state, which the fragment shader library takes too.
            if (state == VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT ||
                state == VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT) {
                fragment_dynamic.push_back(state);
            }
            break;
        }
    }
    if (s.rasterization->rasterizerDiscardEnable == VK_TRUE &&
        std::ranges::find(pre_raster_dynamic, VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE_EXT) ==
            pre_raster_dynamic.end()) {
        return {};
    }
    const auto span_of = [](const auto& states) {
        return std::span<const VkDynamicState>{states.data(), states.size()};
    };
    const auto add_multisample = [&](StateHash& hash) {
        const VkPipelineMultisampleStateCreateInfo& ms = *s.multisample;
        hash.Add(ms.rasterizationSamples);
        hash.Add(ms.sampleShadingEnable);
        hash.Add(ms.minSampleShading);
        hash.Add(ms.alphaToCoverageEnable);
        hash.Add(ms.alphaToOneEnable);
    };
    const auto add_stage = [](StateHash& hash, const VkPipelineShaderStageCreateInfo* stage,
                              u64 code_hash) {
        hash.Add(stage != nullptr);
        if (stage != nullptr) {
            hash.Add(stage->stage);
            hash.Add(stage->pNext != nullptr);
            hash.Add(code_hash);
        }
    };

    StateHash vertex_input{0};
    vertex_input.Add(s.flags);
    vertex_input.AddSpan(s.bindings);
    vertex_input.AddSpan(s.divisors);
    vertex_input.AddSpan(s.attributes);
    vertex_input.Add(s.input_assembly->topology);
    vertex_input.Add(s.input_assembly->primitiveRestartEnable);
    vertex_input.AddSpan(span_of(vertex_input_dynamic));

    StateHash pre_raster{1};
    pre_raster.Add(s.flags);
    pre_raster.Add(s.render_pass);
    pre_raster.Add(s.split ? s.stage_layout_hashes[0] : s.layout_hash);
    add_stage(pre_raster, s.vertex_stage, s.stage_hashes[0]);
    pre_raster.Add(s.viewport->viewportCount);
    pre_raster.Add(s.viewport->scissorCount);
    pre_raster.AddSpan(s.swizzles);
    pre_raster.Add(s.depth_clip != nullptr);
    if (s.depth_clip != nullptr) {
        pre_raster.Add(s.depth_clip->negativeOneToOne);
    }
    const VkPipelineRasterizationStateCreateInfo& rs = *s.rasterization;
    pre_raster.Add(rs.depthClampEnable);
    pre_raster.Add(rs.rasterizerDiscardEnable);
    pre_raster.Add(rs.polygonMode);
    pre_raster.Add(rs.cullMode);
    pre_raster.Add(rs.frontFace);
    pre_raster.Add(rs.depthBiasEnable);
    pre_raster.Add(rs.lineWidth);
    pre_raster.Add(s.line != nullptr);
    if (s.line != nullptr) {
        pre_raster.Add(s.line->lineRasterizationMode);
        pre_raster.Add(s.line->stippledLineEnable);
        pre_raster.Add(s.line->lineStippleFactor);
        pre_raster.Add(s.line->lineStipplePattern);
    }
    pre_raster.Add(s.conservative != nullptr);
    if (s.conservative != nullptr) {
        pre_raster.Add(s.conservative->conservativeRasterizationMode);
        pre_raster.Add(s.conservative->extraPrimitiveOverestimationSize);
    }
    pre_raster.Add(s.provoking != nullptr);
    if (s.provoking != nullptr) {
        pre_raster.Add(s.provoking->provokingVertexMode);
    }
    pre_raster.AddSpan(span_of(pre_raster_dynamic));

    StateHash fragment{2};
    fragment.Add(s.flags);
    fragment.Add(s.render_pass);
    fragment.Add(s.split ? s.stage_layout_hashes[1] : s.layout_hash);
    add_stage(fragment, s.fragment_stage, s.stage_hashes[NUM_STAGES - 1]);
    const VkPipelineDepthStencilStateCreateInfo& ds = *s.depth_stencil;
    fragment.Add(ds.depthTestEnable);
    fragment.Add(ds.depthWriteEnable);
    fragment.Add(ds.depthCompareOp);
    fragment.Add(ds.depthBoundsTestEnable);
    fragment.Add(ds.stencilTestEnable);
    fragment.Add(ds.front);
    fragment.Add(ds.back);
    fragment.Add(ds.minDepthBounds);
    fragment.Add(ds.maxDepthBounds);
    add_multisample(fragment);
    fragment.AddSpan(span_of(fragment_dynamic));

    StateHash output{3};
    output.Add(s.flags);
    output.Add(s.render_pass);
    const VkPipelineColorBlendStateCreateInfo& cb = *s.color_blend;
    output.Add(cb.logicOpEnable);
    output.Add(cb.logicOp);
    output.AddSpan(std::span<const VkPipelineColorBlendAttachmentState>{cb.pAttachments,
                                                                         cb.attachmentCount});
    output.Add(cb.blendConstants);
    add_multisample(output);
    output.AddSpan(span_of(output_dynamic));

    const std::array<u64, 4> keys{vertex_input.Value(), pre_raster.Value(), fragment.Value(),
                                  output.Value()};
    std::array<VkPipeline, 4> parts{};
    for (size_t index = 0; index < parts.size(); ++index) {
        parts[index] = libraries.Find(keys[index]);
    }
    const bool complete = std::ranges::none_of(
        parts, [](VkPipeline part) { return part == VK_NULL_HANDLE; });
    if (link_only && !complete) {
        return {};
    }
    const auto build = [&](size_t index, VkGraphicsPipelineLibraryFlagsEXT part,
                           VkGraphicsPipelineCreateInfo ci,
                           std::span<const VkDynamicState> dynamic) {
        const VkPipelineDynamicStateCreateInfo dynamic_ci{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .dynamicStateCount = static_cast<u32>(dynamic.size()),
            .pDynamicStates = dynamic.data(),
        };
        const VkGraphicsPipelineLibraryCreateInfoEXT library_ci{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
            .pNext = nullptr,
            .flags = part,
        };
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.pNext = &library_ci;
        ci.flags = s.flags | VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        ci.pDynamicState = dynamic.empty() ? nullptr : &dynamic_ci;
        vk::Pipeline library = device.GetLogical().CreateGraphicsPipeline(
            ci, PipelineLibraries::ShortLivedCache(device));
        if (!library) {
            throw vk::Exception(VK_ERROR_INITIALIZATION_FAILED);
        }
        parts[index] = libraries.Insert(keys[index], std::move(library));
        libraries.CountLibraryBuilt();
    };
    if (parts[0] == VK_NULL_HANDLE) {
        VkGraphicsPipelineCreateInfo ci{};
        ci.pVertexInputState = s.vertex_input;
        ci.pInputAssemblyState = s.input_assembly;
        build(0, VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT, ci,
              span_of(vertex_input_dynamic));
    }
    const auto count_draw = [&](size_t set, std::span<const u32> code,
                                std::chrono::steady_clock::time_point begin) {
        if (s.split && s.file_stages != nullptr) {
            s.file_stages->RecordDrawLibrary(
                set, s.native_keys[set],
                SplitStages::StandaloneHash(code, s.stage_layout_hashes[set], set),
                std::chrono::steady_clock::now() - begin);
        }
    };
    if (parts[1] == VK_NULL_HANDLE) {
        const auto begin = std::chrono::steady_clock::now();
        const vk::ShaderModule module = BuildShader(device, s.vertex_code);
        VkPipelineShaderStageCreateInfo stage = *s.vertex_stage;
        stage.module = *module;
        VkGraphicsPipelineCreateInfo ci{};
        ci.stageCount = 1;
        ci.pStages = &stage;
        ci.pViewportState = s.viewport;
        ci.pRasterizationState = s.rasterization;
        ci.layout = s.split ? s.stage_library_layouts[0] : s.library_layout;
        ci.renderPass = s.render_pass;
        build(1, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, ci,
              span_of(pre_raster_dynamic));
        count_draw(0, s.vertex_code, begin);
    }
    if (parts[2] == VK_NULL_HANDLE) {
        const auto begin = std::chrono::steady_clock::now();
        vk::ShaderModule module;
        VkPipelineShaderStageCreateInfo stage{};
        if (s.fragment_stage != nullptr) {
            module = BuildShader(device, s.fragment_code);
            stage = *s.fragment_stage;
            stage.module = *module;
        }
        VkGraphicsPipelineCreateInfo ci{};
        ci.stageCount = s.fragment_stage != nullptr ? 1U : 0U;
        ci.pStages = s.fragment_stage != nullptr ? &stage : nullptr;
        ci.pDepthStencilState = s.depth_stencil;
        ci.pMultisampleState = s.multisample;
        ci.layout = s.split ? s.stage_library_layouts[1] : s.library_layout;
        ci.renderPass = s.render_pass;
        build(2, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, ci,
              span_of(fragment_dynamic));
        if (s.fragment_stage != nullptr && s.native_keys[1] != 0) {
            count_draw(1, s.fragment_code, begin);
        }
    }
    if (parts[3] == VK_NULL_HANDLE) {
        VkGraphicsPipelineCreateInfo ci{};
        ci.pMultisampleState = s.multisample;
        ci.pColorBlendState = s.color_blend;
        ci.renderPass = s.render_pass;
        build(3, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT, ci,
              span_of(output_dynamic));
    }
    const VkPipelineLibraryCreateInfoKHR link_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
        .pNext = nullptr,
        .libraryCount = static_cast<u32>(parts.size()),
        .pLibraries = parts.data(),
    };
    VkGraphicsPipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    ci.pNext = &link_ci;
    ci.flags = s.flags;
    ci.layout = s.pipeline_layout;
    ci.renderPass = s.render_pass;
    const auto begin = std::chrono::steady_clock::now();
    vk::Pipeline linked = device.GetLogical().CreateGraphicsPipeline(ci);
    libraries.CountFastLink(std::chrono::steady_clock::now() - begin);
    if (linked_keys != nullptr) {
        *linked_keys = keys;
    }
    return linked;
}

/// DUFOLIUM_TEST_REBIND_AFTER_SUBMIT (a test, restart; off by default): a draw's vertex and
/// index binds are recorded, and a submit later in the same draw's setup starts a new command
/// buffer that does not have them. =1: when the tick moved between the binds and the draw's
/// descriptors, the geometry buffers are bound again. =2: nothing changes, such draws are
/// only counted. Echo at the first draw.
int RebindAfterSubmitMode() {
    static const int mode = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_REBIND_AFTER_SUBMIT");
        const int chosen = value != nullptr && value[1] == '\0' && (value[0] == '1' || value[0] == '2')
                               ? value[0] - '0'
                               : 0;
        if (chosen != 0) {
            LOG_INFO(Render_Vulkan,
                     "Geometry binds after a submit in a draw's setup: {} "
                     "(DUFOLIUM_TEST_REBIND_AFTER_SUBMIT={}, a test)",
                     chosen == 1 ? "bound again" : "counted only", chosen);
        }
        return chosen;
    }();
    return mode;
}
/// The switch's counters. Only the thread that configures draws touches them.
struct RebindMeter {
    u64 draws{}, crossed{}, rebound{}, crossed_again{};
    std::chrono::steady_clock::time_point since{};
} g_rebind_meter;
} // Anonymous namespace

void GraphicsPipeline::NoteGeometryBind(bool is_indexed) {
    if (RebindAfterSubmitMode() == 0) [[likely]] {
        return;
    }
    geometry_bound = true;
    geometry_bound_indexed = is_indexed;
    geometry_bound_tick = scheduler.CurrentTick();
}

void GraphicsPipeline::CheckGeometryBind() {
    const int mode{RebindAfterSubmitMode()};
    auto& meter{g_rebind_meter};
    ++meter.draws;
    const u64 tick{scheduler.CurrentTick()};
    const bool crossed{tick != geometry_bound_tick};
    if (crossed) {
        ++meter.crossed;
        if (mode == 1) {
            // The submit marked every vertex stream changed and moved the recording epoch, so
            // this records all the binds again in the command buffer the draw goes to.
            buffer_cache.BindHostGeometryBuffers(geometry_bound_indexed);
            ++meter.rebound;
            meter.crossed_again += scheduler.CurrentTick() != tick ? 1 : 0;
        }
    }
    const auto now{std::chrono::steady_clock::now()};
    if (!(crossed && meter.crossed == 1) && now - meter.since < std::chrono::seconds{10}) {
        return;
    }
    meter.since = now;
    LOG_INFO(Render_Vulkan,
             "Geometry binds ({}): {} draws checked in all, {} had a submit between their vertex "
             "and index binds and their descriptors, {} bound again ({} of those crossed "
             "another submit while binding)",
             mode == 1 ? "bound again" : "count only", meter.draws, meter.crossed, meter.rebound,
             meter.crossed_again);
}

struct MeshDistribution {
    vk::DescriptorSetLayout set_layout;
    vk::PipelineLayout layout;
    vk::ShaderModule module;
    vk::Pipeline pipeline;
    std::once_flag built;
    std::atomic<bool> ready{};

    [[nodiscard]] bool Ready() const noexcept {
        return ready.load(std::memory_order_acquire);
    }
};

namespace {
/// Kept while a pipeline holds it, so it dies with the pipelines, before the device.
std::shared_ptr<MeshDistribution> SharedMeshDistribution(const Device& device) {
    static std::mutex mutex;
    static std::weak_ptr<MeshDistribution> shared;
    std::scoped_lock lock{mutex};
    if (auto existing = shared.lock()) {
        return existing;
    }
    auto created = std::make_shared<MeshDistribution>();
    // Payload, offsets, map and arguments, plus the push constants
    // (Shader::Backend::SPIRV::MeshEmulationDistributionConstants).
    std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
    for (u32 binding = 0; binding < bindings.size(); ++binding) {
        bindings[binding] = {
            .binding = binding,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .pImmutableSamplers = nullptr,
        };
    }
    created->set_layout = device.GetLogical().CreateDescriptorSetLayout({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .bindingCount = static_cast<u32>(bindings.size()),
        .pBindings = bindings.data(),
    });
    const VkDescriptorSetLayout set_layout{*created->set_layout};
    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(Shader::Backend::SPIRV::MeshEmulationDistributionConstants),
    };
    created->layout = device.GetLogical().CreatePipelineLayout({
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = &set_layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    });
    shared = created;
    return created;
}
} // Anonymous namespace

struct GraphicsPipeline::LibraryInputs {
    std::array<std::vector<u32>, NUM_STAGES> code; ///< Empty for a draw-time link
    std::array<u64, NUM_STAGES> hashes{};          ///< Zero for absent stages
    bool link_only{};
};

std::chrono::nanoseconds GraphicsPipeline::TakeHoldTime() noexcept {
    return std::chrono::nanoseconds{hold_time_ns.exchange(0, std::memory_order::relaxed)};
}

std::chrono::nanoseconds GraphicsPipeline::HoldTimeTotal() noexcept {
    return std::chrono::nanoseconds{hold_time_total_ns.load(std::memory_order::relaxed)};
}

// TODO(crueter): This is the worst-formatted code I have EVER seen
GraphicsPipeline::GraphicsPipeline(
    Scheduler& scheduler_, BufferCache& buffer_cache_, TextureCache& texture_cache_,
    vk::PipelineCache& pipeline_cache_, VideoCore::ShaderNotify* shader_notify,
    const Device& device_, DescriptorPool& descriptor_pool,
    GuestDescriptorQueue& guest_descriptor_queue_, DescriptorBufferRing& descriptor_buffer_ring_,
    Common::ThreadWorker* worker_thread,
    PipelineStatistics* pipeline_statistics, RenderPassCache& render_pass_cache,
    const GraphicsPipelineCacheKey& key_, std::array<std::vector<u32>, NUM_STAGES> stages,
    const std::array<const Shader::Info*, NUM_STAGES>& infos,
    std::function<std::array<std::vector<u32>, NUM_STAGES>()> emit_stages,
    std::optional<MeshEmulationSetup> mesh_emulation_, bool prioritize_build,
    PipelineLibraries* libraries_, u64 vertex_native_key_, u64 fragment_native_key_,
    bool split_stages_, SplitBuild split_build_, std::array<u64, 2> record_variants_)
    : key{key_},
      census_hash{Common::CityHash64(reinterpret_cast<const char*>(key_.unique_hashes.data()),
                                     sizeof(key_.unique_hashes[0]) * key_.unique_hashes.size())},
      device{device_}, texture_cache{texture_cache_}, buffer_cache{buffer_cache_},
      pipeline_cache(pipeline_cache_), scheduler{scheduler_},
      guest_descriptor_queue{guest_descriptor_queue_},
      descriptor_buffer_ring{descriptor_buffer_ring_}, spirv{std::move(stages)},
      worker_only_build{worker_thread && static_cast<bool>(emit_stages)},
      mesh_emulation{std::move(mesh_emulation_)},
      vertex_native_key{vertex_native_key_},
      fragment_native_key{fragment_native_key_}, split_stages{split_stages_},
      split_build{split_stages_ ? split_build_ : SplitBuild::Draw},
      record_variants{record_variants_} {
    if (shader_notify) {
        shader_notify->MarkShaderBuilding();
    }
    stage_infos.Assign(infos, key.unique_hashes);
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        const Shader::Info* const info{infos[stage]};
        if (!info) {
            continue;
        }
        bindless_fallback_stages |= info->bindless_fallbacks != 0 ? 1U << stage : 0U;
        enabled_uniform_buffer_masks[stage] = info->constant_buffer_mask;
        std::ranges::copy(info->constant_buffer_used_sizes, uniform_buffer_sizes[stage].begin());
        num_image_elements += Shader::NumDescriptors(info->texture_buffer_descriptors);
        num_image_elements += Shader::NumDescriptors(info->image_buffer_descriptors);
        num_textures += Shader::NumDescriptors(info->texture_descriptors);
        num_image_elements += Shader::NumDescriptors(info->texture_descriptors);
        num_image_elements += Shader::NumDescriptors(info->image_descriptors);
        num_descriptor_entries += NumDescriptorEntries(*info);
    }
    fragment_has_color0_output = stage_infos[NUM_STAGES - 1].stores_frag_color[0];
    // The guest leaves render target components the fragment shader doesn't output untouched,
    // while Vulkan writes undefined values to them (AMD writes garbage), so they are masked out.
    for (size_t rt = 0; rt < Maxwell::NumRenderTargets; ++rt) {
        color_output_mask |= u32{stage_infos[NUM_STAGES - 1].frag_color_components[rt]}
                             << (rt * 4);
    }
    const auto any_written = [](const auto& descriptors) {
        return std::ranges::any_of(descriptors, [](const auto& desc) { return desc.is_written; });
    };
    writes_storage = std::ranges::any_of(stage_infos, [&](const Shader::Info& info) {
        return info.stores_global_memory || any_written(info.storage_buffers_descriptors) ||
               any_written(info.image_descriptors) || any_written(info.image_buffer_descriptors);
    });
    uses_rescaling_uniform = std::ranges::any_of(
        stage_infos, [](const Shader::Info& info) { return info.uses_rescaling_uniform; });
    texture_memo_eligible = std::ranges::all_of(stage_infos, [](const Shader::Info& info) {
        return info.texture_buffer_descriptors.empty() && info.image_buffer_descriptors.empty() &&
               info.image_descriptors.empty() &&
               std::ranges::all_of(info.texture_descriptors, [](const auto& desc) {
                   return desc.handle_program == ~0U && !desc.has_secondary &&
                          !desc.handle_is_pointer_word;
               });
    });
    writes_images = std::ranges::any_of(stage_infos, [&](const Shader::Info& info) {
        return any_written(info.image_descriptors) || any_written(info.image_buffer_descriptors);
    });
    const auto block = [&](DeltaBlocker blocker) {
        if (delta_blocker == DeltaBlocker::None) {
            delta_blocker = blocker;
        }
    };
    if (writes_images) {
        block(DeltaBlocker::WritesImages);
    }
    if (IsMeshPipeline()) {
        block(DeltaBlocker::Mesh);
    }
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        const Shader::Info& info = stage_infos[stage];
        u32& handles = handle_constant_buffers[stage];
        for (const auto& desc : info.texture_buffer_descriptors) {
            if (desc.handle_program != ~0U) {
                block(DeltaBlocker::ComputedHandles);
            }
            handles |= 1U << desc.cbuf_index;
            if (desc.has_secondary) {
                handles |= 1U << desc.secondary_cbuf_index;
            }
        }
        for (const auto& desc : info.image_buffer_descriptors) {
            if (desc.handle_program != ~0U) {
                block(DeltaBlocker::ComputedHandles);
            }
            handles |= 1U << desc.cbuf_index;
        }
        for (const auto& desc : info.texture_descriptors) {
            if (desc.handle_program != ~0U) {
                block(DeltaBlocker::ComputedHandles);
            }
            handles |= 1U << desc.cbuf_index;
            if (desc.has_secondary) {
                handles |= 1U << desc.secondary_cbuf_index;
            }
        }
        for (const auto& desc : info.image_descriptors) {
            if (desc.handle_program != ~0U) {
                block(DeltaBlocker::ComputedHandles);
            }
            handles |= 1U << desc.cbuf_index;
        }
    }

    DescriptorLayoutBuilder builder{MakeBuilder(device, *stage_infos.Full(), mesh_emulation)};
    // Mesh emulation binds one descriptor set to both the compute dispatch and the draw. Split
    // stages bind two plain sets.
    uses_push_descriptor = !split_stages && !mesh_emulation && builder.CanUsePushDescriptor();
    uses_descriptor_buffer = !split_stages && !mesh_emulation &&
                             builder.CanUseDescriptorBuffer() && descriptor_buffer_ring.IsValid();
    // After every stage's descriptors: the output buffer, then with a task program its payload,
    // offset and map buffers.
    const u32 emulation_buffers{mesh_emulation ? (mesh_emulation->has_task ? 4U : 1U) : 0U};
    num_descriptor_entries += emulation_buffers;
    // DUFOLIUM_TEST_SHARED_PIPELINE_LAYOUTS: plain pipelines take their layouts from the pool's
    // cache instead of making their own (mesh emulation and split stages keep theirs).
    PipelineLayoutCache* const layout_cache =
        !split_stages && !mesh_emulation ? descriptor_pool.LayoutCache() : nullptr;
    if (layout_cache != nullptr) {
        shared_layouts = layout_cache->Get(builder, uses_push_descriptor, uses_descriptor_buffer);
        if (uses_descriptor_buffer &&
            !descriptor_buffer_ring.CanAllocate(shared_layouts->buffer_layout.size)) {
            LOG_WARNING(Render_Vulkan,
                        "Graphics pipeline {:016X} needs {} descriptor bytes per draw, falling back "
                        "to sets",
                        key.Hash(), shared_layouts->buffer_layout.size);
            uses_descriptor_buffer = false;
            shared_layouts = layout_cache->Get(builder, uses_push_descriptor, false);
        }
        if (uses_descriptor_buffer) {
            descriptor_buffer_layout = shared_layouts->buffer_layout;
        }
        set_layout_handle = *shared_layouts->set_layout;
        layout_handle = *shared_layouts->pipeline_layout;
        template_handle = *shared_layouts->update_template;
        CountSharedLayouts(*layout_cache);
    } else {
        if (!split_stages) {
            descriptor_set_layout =
                builder.CreateDescriptorSetLayout(uses_push_descriptor, uses_descriptor_buffer);
        }
        if (uses_descriptor_buffer) {
            descriptor_buffer_layout = builder.MakeDescriptorBufferLayout(*descriptor_set_layout);
            if (!descriptor_buffer_ring.CanAllocate(descriptor_buffer_layout.size)) {
                LOG_WARNING(Render_Vulkan,
                            "Graphics pipeline {:016X} needs {} descriptor bytes per draw, "
                            "falling back to sets",
                            key.Hash(), descriptor_buffer_layout.size);
                uses_descriptor_buffer = false;
                descriptor_buffer_layout = {};
                descriptor_set_layout = builder.CreateDescriptorSetLayout(uses_push_descriptor);
            }
        }
        set_layout_handle = *descriptor_set_layout;
        if (split_stages) {
            CreateSplitLayouts(descriptor_pool);
            layout_handle = *split_layouts->pipeline_layout;
        } else {
            pipeline_layout = builder.CreatePipelineLayout(set_layout_handle);
            layout_handle = *pipeline_layout;
        }
    }
    const VkDescriptorSetLayout set_layout{set_layout_handle};
    // Libraries take the vertex and fragment stages only, and need a worker to build behind
    // (a boot build makes them itself).
    if (libraries_ != nullptr && libraries_->Enabled() &&
        (worker_thread != nullptr || split_build == SplitBuild::Boot) &&
        !IsMeshPipeline() && !mesh_emulation && infos[0] != nullptr && infos[1] == nullptr &&
        infos[2] == nullptr && infos[3] == nullptr) {
        libraries = libraries_;
        library_render_pass_cache = &render_pass_cache;
        layout_hash = split_stages
                          ? Common::CityHash64(
                                reinterpret_cast<const char*>(stage_layout_hashes.data()),
                                sizeof(stage_layout_hashes))
                          : builder.LayoutHash(uses_push_descriptor, uses_descriptor_buffer,
                                               false);
        library_emit = std::move(emit_stages);
        spirv_emitted = !library_emit;
    }
    if (!uses_descriptor_buffer && !split_stages) {
        if (!shared_layouts) {
            descriptor_update_template =
                builder.CreateTemplate(set_layout, layout_handle, uses_push_descriptor);
            template_handle = *descriptor_update_template;
        }
        if (!uses_push_descriptor && mesh_emulation) {
            // The set also holds the emulation's buffers.
            std::array<Shader::Info, NUM_STAGES + 1> bank_infos{};
            std::ranges::copy(stage_infos, bank_infos.begin());
            bank_infos.back().storage_buffers_descriptors.push_back({
                .cbuf_index = 0,
                .cbuf_offset = 0,
                .count = emulation_buffers,
                .is_written = true,
            });
            descriptor_allocator =
                descriptor_pool.Allocator(device, scheduler, set_layout, bank_infos);
            if (mesh_emulation->has_task) {
                distribution = SharedMeshDistribution(device);
                distribution_allocator = descriptor_pool.Allocator(
                    device, scheduler, *distribution->set_layout, DescriptorBankInfo{
                                                             .storage_buffers = 4,
                                                             .score = 4,
                                                         });
            }
        } else if (!uses_push_descriptor) {
            descriptor_allocator =
                descriptor_pool.Allocator(device, scheduler, set_layout, *stage_infos.Full());
        }
    }

    auto func{[this, shader_notify, &render_pass_cache, pipeline_statistics,
                emit_stages = std::move(emit_stages)] {
        const auto begin = std::chrono::steady_clock::now();
        SCOPE_EXIT {
            if (libraries) {
                std::scoped_lock lock{spirv_mutex};
                spirv = {};
                spirv_released = true;
            } else {
                spirv = {};
            }
            if (shader_notify) {
                shader_notify->MarkShaderComplete();
            }
        };
        try {
            if (libraries) {
                std::scoped_lock lock{spirv_mutex};
                EmitSpirvLocked();
            } else if (emit_stages) {
                spirv = emit_stages();
            }
            if (split_build == SplitBuild::Record) {
                RecordSplit();
            } else if (split_build == SplitBuild::Boot && libraries) {
                BuildFromLibraries(false, true);
            }
            for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
                if (spirv[stage].empty()) {
                    continue;
                }
                spv_modules[stage] = BuildShader(device, spirv[stage]);
            }
            if (!spv_modules[4] && NeedsLrzDepthWrite(device)) {
                spv_modules[4] = BuildShader(device, LRZ_DEPTH_WRITE_FRAG_SPV);
            }
            const VkRenderPass render_pass{render_pass_cache.Get(MakeRenderPassKey(key.state, device))};
            Validate();
            MakePipeline(render_pass, spv_modules);
        } catch (const Shader::Exception& exception) {
            LOG_ERROR(Render_Vulkan, "Graphics pipeline {:016x}: {}", key.Hash(), exception.what());
            throw;
        } catch (const vk::Exception& exception) {
            LOG_CRITICAL(Render_Vulkan,
                         "Graphics pipeline build failed: {} (stages: tcs={} tes={} geom={}, "
                         "patch control points {}, device max patch size {})",
                         exception.what(), spv_modules[1] ? 1 : 0, spv_modules[2] ? 1 : 0,
                         spv_modules[3] ? 1 : 0, key.state.patch_control_points_minus_one.Value() + 1,
                         device.GetMaxTessellationPatchSize());
            throw;
        }
        if (pipeline_statistics) {
            pipeline_statistics->Collect(device, *pipeline);
        }
        const auto pipeline_ir_match = PipelineIrMatch(CensusHash(), ShaderHashes());
        if (device.IsKhrPipelineExecutablePropertiesEnabled() &&
            (PipelineStatsLogEnabled() || pipeline_ir_match.has_value())) {
            LogPipelineStatistics(device, *pipeline, CensusHash(), pipeline_ir_match);
        }
        // Nothing reads the shader modules once the pipeline exists, and the driver keeps a copy
        // of each one's SPIR-V while it lives (title 1: ~1,500 pipelines, 2-5 modules each).
        // DUFOLIUM_KEEP_SPIRV=1 keeps compressed SPIR-V so evicted pipelines can rebuild without
        // retranslating shaders. Off by default: every stage of every live pipeline holds its own
        // block, and thousands of pipelines built at boot can use up the process's mapping limit.
        static const bool keep_spirv = [] {
            const char* const value = std::getenv("DUFOLIUM_KEEP_SPIRV");
            return (value != nullptr && value[0] == '1') || KeepEvictedSpirvBytes() != 0;
        }();
        std::unique_lock spirv_lock{spirv_mutex, std::defer_lock};
        if (libraries) {
            spirv_lock.lock();
            spirv_released = true;
        }
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            spv_modules[stage].reset();
            if (keep_spirv && !spirv[stage].empty()) {
                kept_spirv[stage] = Common::Compression::CompressDataZSTD(
                    reinterpret_cast<const u8*>(spirv[stage].data()),
                    spirv[stage].size() * sizeof(u32), 1);
                kept_spirv[stage].shrink_to_fit();
                kept_bytes.bytes += kept_spirv[stage].size();
                kept_live_bytes.fetch_add(kept_spirv[stage].size(), std::memory_order_relaxed);
            }
            spirv[stage] = {};
        }
        if (spirv_lock.owns_lock()) {
            spirv_lock.unlock();
        }
        if (worker_only_build) {
            const auto elapsed = std::chrono::steady_clock::now() - begin;
            static std::atomic<u32> logged{};
            if (elapsed > std::chrono::milliseconds{100} ||
                (elapsed > std::chrono::milliseconds{2} && logged.fetch_add(1) < 400)) {
                LOG_INFO(Render_Vulkan,
                         "Nx2Perf async_pipelines: {:016x} worker emission and driver build {:.1f} ms",
                         key.Hash(), std::chrono::duration<double, std::milli>(elapsed).count());
            }
        }
    }};
    std::array<bool, NUM_STAGES> present_stages{};
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        present_stages[stage] = infos[stage] != nullptr;
    }
    configure_funcs = ConfigureFunc(present_stages, stage_infos);
    // DUF-142: a draw's split pipeline links from libraries first; its full-path build waits
    // for the library job (the optimized swap once it linked, the fallback when it failed)
    // instead of racing it (T-146: ~1,498 full-path fallback draws in 8 minutes).
    const bool defer_full = libraries != nullptr && split_stages &&
                            split_build == SplitBuild::Record && worker_thread != nullptr;
    build.emplace(worker_thread, std::move(func), prioritize_build, defer_full);
}

bool GraphicsPipeline::IdlePipelineCountOnly() {
    static const bool count_only = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_IDLE_PIPELINES_COUNT_ONLY");
        return value != nullptr && value[0] == '1';
    }();
    return count_only;
}

u64 GraphicsPipeline::IdlePipelineSeconds() {
    static const u64 seconds = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_IDLE_PIPELINES_S");
        u64 parsed = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        constexpr u64 Floor = 120;
        if (parsed != 0 && parsed < Floor) {
            parsed = Floor;
        }
        if (parsed != 0) {
            Common::SwitchUse::Arm(Common::SwitchUse::Id::IdlePipelinesS);
            LOG_INFO(Render_Vulkan,
                     "Idle graphics pipelines: {} after {} seconds of presenting without a draw, "
                     "with the libraries no live pipeline linked from "
                     "(DUFOLIUM_TEST_IDLE_PIPELINES_S, a test; floor {} seconds; "
                     "DUFOLIUM_TEST_IDLE_PIPELINES_COUNT_ONLY=1 counts and evicts nothing)",
                     IdlePipelineCountOnly() ? "COUNTED ONLY, none evicted," : "evicted", parsed,
                     Floor);
        } else {
            LOG_INFO(Render_Vulkan, "Idle graphics pipelines: kept (default)");
        }
        return parsed;
    }();
    return seconds;
}

namespace {
/// DUFOLIUM_TEST_PVTMEM_REMAKE: mesh program creates so far, and the growth window.
std::atomic<u64> pvtmem_creates{0};
std::atomic<u64> pvtmem_first{~u64{0}};
std::atomic<u64> pvtmem_last_end{0};
std::atomic<u32> pvtmem_growths{0};
std::atomic<u64> pvtmem_grown_bytes{0};
std::atomic<bool> pvtmem_rebased{false};
/// A rise of the process's GPU memory in one program create at least this large is taken as a
/// growth of the driver's private-memory buffer (measured steps: 24, 48, 48 MiB).
constexpr u64 PvtmemGrowthFloor = u64{16} << 20;
} // Anonymous namespace

u32 GraphicsPipeline::PvtmemRemakeCap() {
    static const u32 cap = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PVTMEM_REMAKE");
        const unsigned long long parsed =
            value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        const u32 result = static_cast<u32>((std::min)(parsed, 4096ULL));
        LOG_INFO(Render_Vulkan,
                 "Private-memory remake: {} (DUFOLIUM_TEST_PVTMEM_REMAKE={}; needs "
                 "DUFOLIUM_TEST_IDLE_PIPELINES_S and DUFOLIUM_TEST_PIPELINE_CACHE_REBASE)",
                 result == 0 ? std::string{"off"}
                             : fmt::format("on, up to {} idle pipelines made between the first "
                                           "and the last growth",
                                           result),
                 value != nullptr ? value : "unset");
        return result;
    }();
    return cap;
}

GraphicsPipeline::PvtmemWindow GraphicsPipeline::ReadPvtmemWindow() noexcept {
    PvtmemWindow window;
    window.growths = pvtmem_growths.load(std::memory_order_acquire);
    window.grown_bytes = pvtmem_grown_bytes.load(std::memory_order_relaxed);
    const u64 first = pvtmem_first.load(std::memory_order_relaxed);
    const u64 end = pvtmem_last_end.load(std::memory_order_relaxed);
    if (window.growths >= 2 && first < end) {
        window.first = first;
        window.end = end;
    }
    return window;
}

void GraphicsPipeline::NotePvtmemCacheRebased() noexcept {
    pvtmem_rebased.store(true, std::memory_order_release);
}

bool GraphicsPipeline::PvtmemCacheRebased() noexcept {
    return pvtmem_rebased.load(std::memory_order_acquire);
}

u64 GraphicsPipeline::KeepEvictedSpirvBytes() {
    // DUFOLIUM_TEST_KEEP_EVICTED_SPIRV=1 (off when unset or 0): every build keeps its SPIR-V
    // (zstd), an idle-evicted pipeline hands it to a store of a sixty-fourth of the RAM, and a
    // draw that needs the pipeline again builds it from that SPIR-V on a worker instead of
    // translating its shaders on the GPU thread. =<n> over 1: a store of n MiB.
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_KEEP_EVICTED_SPIRV");
        const bool digits = value != nullptr && value[0] >= '0' && value[0] <= '9';
        const u64 parsed = digits ? std::strtoull(value, nullptr, 10) : 0;
        u64 result = parsed > 1 ? parsed << 20 : 0;
        if (parsed == 1) {
            const u64 ram = Common::GetMemInfo().TotalPhysicalMemory;
            result = ram != 0 ? ram / 64 : u64{256} << 20;
        }
        LOG_INFO(Render_Vulkan,
                 "Evicted pipelines' SPIR-V: {} (DUFOLIUM_TEST_KEEP_EVICTED_SPIRV={})",
                 result != 0
                     ? fmt::format("kept, up to {} MiB, for a rebuild without translating",
                                   result >> 20)
                     : std::string{"not kept, an evicted pipeline is translated again"},
                 value != nullptr ? value : "unset");
        return result;
    }();
    return bytes;
}

namespace {
/// DUFOLIUM_TEST_SHARED_STAGE_INFO (on by default; "0" turns it off): see StageInfos.
bool SharedStageInfo() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_SHARED_STAGE_INFO");
        const bool enabled = !(value != nullptr && value[0] == '0');
        LOG_INFO(Render_Vulkan, "Shared stage infos: {} (DUFOLIUM_TEST_SHARED_STAGE_INFO)",
                 enabled ? "on (default)" : "off (=0)");
        return enabled;
    }();
    return on;
}

const Shader::Info& EmptyStageInfo() {
    static const Shader::Info empty{};
    return empty;
}

/// The shared infos, by program: equal ones are one object while a pipeline holds it.
struct SharedInfoTable {
    std::mutex mutex;
    std::unordered_multimap<u64, std::weak_ptr<const Shader::Info>> infos;
    u64 stages{};       ///< Present stages assigned, last 10 s
    u64 reused{};       ///< Of them, given an equal info already shared
    u64 created{};      ///< Of them, a new shared info
    u64 same_program{}; ///< New ones whose program already had a different shared info
    std::chrono::steady_clock::time_point window{};
};
SharedInfoTable& SharedInfos() {
    static SharedInfoTable table;
    return table;
}

std::shared_ptr<const Shader::Info> ShareInfo(u64 program, Shader::Info info) {
    // Pointers into the translated program, read only while it is translated and emitted
    // (spirv_emit_context.cpp); never read from a pipeline. Dropped so equal programs compare
    // equal.
    info.global_access_candidates.clear();
    SharedInfoTable& table = SharedInfos();
    std::scoped_lock lock{table.mutex};
    ++table.stages;
    bool program_seen = false;
    auto [it, end] = table.infos.equal_range(program);
    while (it != end) {
        std::shared_ptr<const Shader::Info> held = it->second.lock();
        if (!held) {
            it = table.infos.erase(it);
            continue;
        }
        if (*held == info) {
            ++table.reused;
            return held;
        }
        program_seen = true;
        ++it;
    }
    auto created = std::make_shared<const Shader::Info>(std::move(info));
    table.infos.emplace(program, created);
    ++table.created;
    table.same_program += program_seen ? 1 : 0;
    return created;
}
} // Anonymous namespace

StageInfos::StageInfos() {
    slots.fill(&EmptyStageInfo());
}

void StageInfos::Assign(const std::array<const Shader::Info*, NUM_STAGES>& infos,
                        const std::array<u64, 6>& hashes) {
    if (!SharedStageInfo()) {
        owned = std::make_unique<std::array<Shader::Info, NUM_STAGES>>();
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            if (infos[stage]) {
                (*owned)[stage] = *infos[stage];
            }
            slots[stage] = &(*owned)[stage];
        }
        return;
    }
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        if (!infos[stage]) {
            continue;
        }
        // Stage s is program s + 1; the first vertex stage may merge program 0 into it. The
        // hash only groups candidates: sharing needs every member equal.
        u64 program = hashes[stage + 1] ^ (static_cast<u64>(stage) << 56);
        if (stage == 0) {
            program ^= hashes[0] * 0x9E3779B97F4A7C15ULL;
        }
        shared[stage] = ShareInfo(program, *infos[stage]);
        slots[stage] = shared[stage].get();
    }
}

std::unique_ptr<std::array<Shader::Info, StageInfos::NUM_STAGES>> StageInfos::Full() const {
    auto full = std::make_unique<std::array<Shader::Info, NUM_STAGES>>();
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        (*full)[stage] = *slots[stage];
    }
    return full;
}

void StageInfos::TickShared() {
    if (!SharedStageInfo()) {
        return;
    }
    SharedInfoTable& table = SharedInfos();
    std::scoped_lock lock{table.mutex};
    const auto now = std::chrono::steady_clock::now();
    if (table.window == std::chrono::steady_clock::time_point{}) {
        table.window = now;
        return;
    }
    if (now - table.window < std::chrono::seconds{10}) {
        return;
    }
    table.window = now;
    u64 live{};
    u64 holders{};
    std::erase_if(table.infos, [&](const auto& entry) {
        const long count = entry.second.use_count();
        live += count != 0 ? 1 : 0;
        holders += static_cast<u64>(count);
        return count == 0;
    });
    LOG_INFO(Render_Vulkan,
             "Shared stage infos: {} live, held by {} pipeline stages ({} B each, {} MiB "
             "instead of {} MiB); last 10 s: {} stages assigned, {} reused an equal info, {} "
             "new, of which {} for a program that already had a different info "
             "(DUFOLIUM_TEST_SHARED_STAGE_INFO)",
             live, holders, sizeof(Shader::Info), (live * sizeof(Shader::Info)) >> 20,
             (holders * sizeof(Shader::Info)) >> 20, table.stages, table.reused, table.created,
             table.same_program);
    table.stages = 0;
    table.reused = 0;
    table.created = 0;
    table.same_program = 0;
}

namespace {
/// Heap bytes behind a vector-like list: none while it sits in the object's own storage.
template <typename List>
u64 ListHeapBytes(const List& list) {
    const auto* const data = reinterpret_cast<const char*>(list.data());
    const auto* const self = reinterpret_cast<const char*>(&list);
    if (list.capacity() == 0 || (data >= self && data < self + sizeof(List))) {
        return 0;
    }
    return list.capacity() * sizeof(typename List::value_type);
}

u64 InfoHeapBytes(const Shader::Info& info) {
    u64 bytes = ListHeapBytes(info.texture_buffer_descriptors) +
                ListHeapBytes(info.image_buffer_descriptors) +
                ListHeapBytes(info.texture_descriptors) + ListHeapBytes(info.image_descriptors) +
                ListHeapBytes(info.handle_programs);
    for (const auto& program : info.handle_programs) {
        bytes += ListHeapBytes(program);
    }
    return bytes;
}
} // Anonymous namespace

void GraphicsPipeline::AddHeapParts(PipelineHeapParts& parts) {
    ++parts.pipelines;
    // Owned copies only: shared infos are counted on their own line.
    parts.stage_infos_inline += sizeof(stage_infos);
    if (const auto* const owned = stage_infos.Owned()) {
        parts.stage_infos_inline += sizeof(*owned);
        for (const Shader::Info& info : *owned) {
            parts.stage_infos_heap += InfoHeapBytes(info);
            parts.info_map_entries +=
                info.global_access_candidates.size() + info.legacy_stores_mapping.size();
        }
    }
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        parts.present_stages += key.unique_hashes[stage] != 0 ? 1 : 0;
    }
    parts.descriptor_vectors += ListHeapBytes(sampled_images) + ListHeapBytes(delta_views) +
                                ListHeapBytes(delta_samplers) +
                                ListHeapBytes(last_descriptor_payload);
    for (const BindingMemo& memo : binding_memos) {
        parts.binding_memos += ListHeapBytes(memo.view_indices) + ListHeapBytes(memo.view_ids) +
                               ListHeapBytes(memo.sampler_indices) + ListHeapBytes(memo.samplers);
    }
    parts.texture_memo += ListHeapBytes(texture_memo.entries);
    parts.transitions += ListHeapBytes(transition_keys) + ListHeapBytes(transitions);
    parts.allocators += descriptor_allocator.HeapBytes() + distribution_allocator.HeapBytes();
    for (const auto& slots : mapped_pointers) {
        parts.pointer_slots += ListHeapBytes(slots);
    }
    if (!IsBuilt()) {
        // The build may still write the SPIR-V lists.
        ++parts.building;
        return;
    }
    {
        std::scoped_lock lock{spirv_mutex};
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            parts.spirv += ListHeapBytes(spirv[stage]) + ListHeapBytes(kept_spirv[stage]);
        }
    }
    if (fast_ready.load(std::memory_order_acquire) && !fast_released) {
        ++parts.fast_twins;
    }
}

GraphicsPipeline::~GraphicsPipeline() {
    fast_cancel.store(true, std::memory_order_relaxed);
    if (libraries != nullptr && IdlePipelineSeconds() != 0) {
        // Under the link's lock: a link still running pins before this reads the pins.
        std::scoped_lock lock{fast_mutex};
        if (library_pins != 0) {
            libraries->Unpin(library_pin_keys, library_pins);
            library_pins = 0;
        }
    }
}

void GraphicsPipeline::EmitSpirvLocked() {
    if (spirv_emitted) {
        if (emit_error) {
            std::rethrow_exception(emit_error);
        }
        return;
    }
    spirv_emitted = true;
    auto emit = std::move(library_emit);
    library_emit = {};
    try {
        spirv = emit();
    } catch (...) {
        emit_error = std::current_exception();
        throw;
    }
}

void GraphicsPipeline::CreateSplitLayouts(DescriptorPool& descriptor_pool) {
    std::array<DescriptorLayoutBuilder, 2> builders{DescriptorLayoutBuilder{device},
                                                    DescriptorLayoutBuilder{device}};
    for (size_t set = 0; set < builders.size(); ++set) {
        builders[set].Add(stage_infos[set == 0 ? 0 : NUM_STAGES - 1], SplitStages::StageFlag(set));
        stage_layout_hashes[set] = SplitStages::SetLayoutHash(builders[set], set);
    }
    fragment_update_offset = builders[0].UpdateDataSize();
    const auto make = [&] {
        auto made = std::make_shared<SplitLayouts>();
        std::array<VkDescriptorSetLayout, 2> handles{};
        for (size_t set = 0; set < builders.size(); ++set) {
            made->set_layouts[set] = builders[set].CreateDescriptorSetLayout(false);
            handles[set] = *made->set_layouts[set];
        }
        made->pipeline_layout = builders[0].CreateSplitPipelineLayout(handles);
        for (size_t set = 0; set < builders.size(); ++set) {
            if (handles[set] == VK_NULL_HANDLE) {
                continue;
            }
            made->update_templates[set] =
                builders[set].CreateTemplate(handles[set], *made->pipeline_layout, false);
            made->allocators[set] = descriptor_pool.Allocator(
                device, scheduler, handles[set], stage_infos[set == 0 ? 0 : NUM_STAGES - 1]);
        }
        return made;
    };
    split_layouts = make();
}

VkPipelineLayout GraphicsPipeline::StageLibraryLayout(size_t set) {
    return SplitStages::LibraryLayout(*libraries, device, stage_infos[set == 0 ? 0 : NUM_STAGES - 1],
                                      set, stage_layout_hashes[set]);
}

bool GraphicsPipeline::LinkForDraw() {
    if (FastLinked()) {
        return true;
    }
    if (!draw_link_tried) {
        draw_link_tried = true;
        // DUFOLIUM_HITCH_METER (log only): the link made on the draw's own thread.
        const bool meter = Common::HitchMeter::Enabled();
        const auto link_begin = meter ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
        const bool linked = BuildFromLibraries(true);
        if (meter) [[unlikely]] {
            Common::HitchMeter::NoteInlineLink(
                static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - link_begin)
                                     .count()));
        }
        if (linked) {
            build->Start(); // the optimized build, now that a linked pipeline draws
            return true;
        }
    }
    RequestLibraryJob();
    return FastLinked();
}

void GraphicsPipeline::RequestLibraryJob() {
    if (!fast_build) {
        fast_build.emplace(
            &libraries->Workers(),
            [this] {
                const bool linked = BuildFromLibraries(false);
                if (build->Started() || fast_cancel.load(std::memory_order_relaxed)) {
                    return;
                }
                if (linked) {
                    std::scoped_lock lock{spirv_mutex};
                    if (split_build == SplitBuild::Record && spirv_emitted && !spirv_released) {
                        RecordSplit();
                    }
                } else {
                    libraries->CountLibraryJobFailed();
                }
                build->Start();
            },
            true);
    } else {
        fast_build->Prioritize();
    }
}

void GraphicsPipeline::WaitUsable() {
    VideoCommon::Nx2Crumbs::Scope crumb{VideoCommon::Nx2Crumbs::Phase::PipelineWait};
    RequestLibraryJob();
    fast_build->Wait(true);
    if (!FastLinked()) {
        build->Wait(true);
    }
}

bool GraphicsPipeline::WaitUsableFor(std::chrono::microseconds timeout) {
    RequestLibraryJob();
    if (fast_build->WaitFor(timeout) && FastLinked()) {
        return true;
    }
    return IsBuilt();
}

bool GraphicsPipeline::FreeFastLink() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_FREE_FAST_LINK");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan, "Fast-linked pipelines after the optimized one draws: {}",
                 enabled ? "freed (DUFOLIUM_TEST_FREE_FAST_LINK=1)" : "kept (default)");
        return enabled;
    }();
    return on;
}

void GraphicsPipeline::TrimDescriptorSets() noexcept {
    if (mesh_emulation) {
        return; // its dispatch and draw pass a committed set between two recorded commands
    }
    descriptor_allocator.Trim();
    if (split_layouts && split_layouts.use_count() == 1) {
        for (DescriptorAllocator& allocator : split_layouts->allocators) {
            allocator.Trim();
        }
    }
}

bool GraphicsPipeline::ReleaseFastLink() {
    // The fast handle is only in commands recorded up to optimized_bound_tick.
    if (optimized_bound_tick == 0 || fast_released || !fast_pipeline || !FastLinked() || fast_bound.load(std::memory_order_relaxed) ||
        !scheduler.IsFree(optimized_bound_tick)) {
        return false;
    }
    std::scoped_lock lock{fast_mutex};
    fast_released = true;
    fast_ready.store(false, std::memory_order_release);
    fast_pipeline.reset();
    return true;
}

VkPipeline GraphicsPipeline::BoundHandle() {
    if (IsBuilt() && pipeline && !build->Failed()) {
        if (fast_bound.exchange(false, std::memory_order_relaxed)) {
            libraries->CountSwap();
        }
        if (optimized_bound_tick == 0) {
            optimized_bound_tick = scheduler.CurrentTick();
        }
        return *pipeline;
    }
    if (FastLinked()) {
        fast_bound.store(true, std::memory_order_relaxed);
        return *fast_pipeline;
    }
    return VK_NULL_HANDLE;
}

void GraphicsPipeline::RecordSplit() {
    FileStages* const file_stages = libraries != nullptr ? libraries->GetFileStages() : nullptr;
    if (file_stages == nullptr || vertex_native_key == 0 || spirv[0].empty() ||
        split_recorded.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    PipelineRecord record{
        .unique_hashes = key.unique_hashes,
        .state = key.state,
        .native_keys = {vertex_native_key, fragment_native_key},
        .variants = record_variants,
        .layout_hash = layout_hash,
    };
    record.standalone_hashes[0] = SplitStages::StandaloneHash(spirv[0], stage_layout_hashes[0], 0);
    if (fragment_native_key != 0 && !spirv[NUM_STAGES - 1].empty()) {
        record.standalone_hashes[1] =
            SplitStages::StandaloneHash(spirv[NUM_STAGES - 1], stage_layout_hashes[1], 1);
    }
    file_stages->RecordPipeline(record);
}

// DUFOLIUM_BOOT_PIPELINES_FOR_PLAY=2 (PERF-4), GPU thread under fast_mutex: before the first link
// from a boot build's (or the stage map's) hashes, emit this pipeline's own SPIR-V now (once, on
// this thread) and compare. Only the boot hashes are kept, so a mismatch names the stage and both
// hashes, not a word. False when the boot link must not be taken.
bool GraphicsPipeline::VerifyBootLink(std::unique_lock<std::mutex>& spirv_lock,
                                      const std::array<u64, 2>& boot_hashes, bool composed) {
    auto& stats = BootVerifyStats::Get();
    const size_t origin = composed ? BootVerifyStats::StageMap : BootVerifyStats::Link;
    const auto begin = std::chrono::steady_clock::now();
    if (!spirv_lock.owns_lock()) {
        spirv_lock.lock();
    }
    EmitSpirvLocked();
    std::array<u64, 2> own{};
    const bool emitted = !spirv_released && !spirv[0].empty();
    if (emitted) {
        own[0] = SpirvHash(spirv[0]);
        own[1] = spirv[NUM_STAGES - 1].empty() ? 0 : SpirvHash(spirv[NUM_STAGES - 1]);
    }
    stats.verify_ns.fetch_add(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                   std::chrono::steady_clock::now() - begin)
                                                   .count()),
                              std::memory_order_relaxed);
    if (!emitted) {
        stats.verify_failed.fetch_add(1, std::memory_order_relaxed);
        boot_link_rejected = true;
        return false;
    }
    bool match = true;
    for (size_t set = 0; set < 2; ++set) {
        if (boot_hashes[set] == 0 && own[set] == 0) {
            continue;
        }
        const size_t stage = set == 0 ? 0 : NUM_STAGES - 1;
        if (boot_hashes[set] == own[set]) {
            stats.stage_matched[stage].fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        stats.stage_mismatched[stage].fetch_add(1, std::memory_order_relaxed);
        if (match) {
            LOG_WARNING(Render_Vulkan,
                        "Boot pipeline verify: {:016x} stage {} differs (boot hash {:016x}, play "
                        "hash {:016x}; links keep no boot SPIR-V, so no word); origin {}",
                        key.Hash(), stage, boot_hashes[set], own[set],
                        BootVerifyStats::OriginName(origin));
        }
        match = false;
    }
    if (match) {
        stats.verified[origin].fetch_add(1, std::memory_order_relaxed);
        boot_verify.store(1, std::memory_order_relaxed);
        return true;
    }
    stats.mismatched[origin].fetch_add(1, std::memory_order_relaxed);
    boot_verify.store(2, std::memory_order_relaxed);
    boot_link_rejected = true;
    return false;
}

bool GraphicsPipeline::BuildFromLibraries(bool link_only, bool in_build) {
    std::unique_lock fast_lock{fast_mutex, std::defer_lock};
    if (link_only) {
        if (!fast_lock.try_lock()) {
            return FastLinked();
        }
    } else {
        fast_lock.lock();
    }
    if (fast_ready.load(std::memory_order_acquire)) {
        return true;
    }
    if (fast_failed || fast_cancel.load(std::memory_order_relaxed) ||
        (!in_build && IsBuilt())) {
        return false;
    }
    LibraryInputs inputs;
    inputs.link_only = link_only;
    // DUF-123, DUF-129: a recorded pipeline the boot linked, or whose stages' variants were
    // linked before, has its SPIR-V hashes kept, so the first draw links before a worker emits
    // its SPIR-V.
    std::array<u64, 2> boot_hashes{};
    bool from_boot = false;
    bool composed = false;
    try {
        {
            std::unique_lock lock{spirv_mutex, std::defer_lock};
            if (link_only && (!lock.try_lock() || !spirv_emitted)) {
                from_boot = record_variants[0] != 0 && split_stages && !boot_link_rejected &&
                            libraries->BootLink(key.Hash(), LinkStages(), boot_hashes, composed);
                if (!from_boot) {
                    return false;
                }
                if (BootPipelinesMode() == 2 && boot_verify.load(std::memory_order_relaxed) == 0 &&
                    !VerifyBootLink(lock, boot_hashes, composed)) {
                    return false;
                }
            } else if (!link_only) {
                lock.lock();
            }
            if (from_boot) {
                inputs.hashes[0] = boot_hashes[0];
                inputs.hashes[NUM_STAGES - 1] = boot_hashes[1];
            } else {
                EmitSpirvLocked();
                if (spirv_released) {
                    return false;
                }
                for (const size_t stage : {size_t{0}, NUM_STAGES - 1}) {
                    if (spirv[stage].empty()) {
                        continue;
                    }
                    inputs.hashes[stage] = SpirvHash(spirv[stage]);
                    if (!link_only) {
                        inputs.code[stage] = spirv[stage];
                    }
                }
            }
        }
        if (inputs.hashes[NUM_STAGES - 1] == 0 && NeedsLrzDepthWrite(device)) {
            inputs.hashes[NUM_STAGES - 1] = SpirvHash(LRZ_DEPTH_WRITE_FRAG_SPV);
            if (!link_only) {
                inputs.code[NUM_STAGES - 1].assign(std::begin(LRZ_DEPTH_WRITE_FRAG_SPV),
                                                   std::end(LRZ_DEPTH_WRITE_FRAG_SPV));
            }
        }
        const VkRenderPass render_pass{
            library_render_pass_cache->Get(MakeRenderPassKey(key.state, device))};
        const std::array<vk::ShaderModule, NUM_STAGES> no_modules{};
        MakePipeline(render_pass, no_modules, &inputs);
    } catch (const std::exception& exception) {
        fast_failed = true;
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 20) {
            LOG_WARNING(Render_Vulkan, "Pipeline libraries: pipeline {:016x} left to the full path: {}",
                        key.Hash(), exception.what());
        }
        return false;
    }
    if (!fast_pipeline) {
        // A draw-time link found a library missing; the job builds it. A job that couldn't
        // link (rasterizer discard without dynamic state) leaves the pipeline to the full path.
        fast_failed = !link_only;
        return false;
    }
    if (from_boot) {
        link_origin.store(composed ? 2 : 1, std::memory_order_relaxed);
        libraries->CountBootLinked(composed);
    } else if (split_stages && record_variants[0] != 0) {
        libraries->KeepLinkHashes(key.Hash(), split_build == SplitBuild::Boot, LinkStages(),
                                  {inputs.hashes[0], inputs.hashes[NUM_STAGES - 1]});
    }
    fast_ready.store(true, std::memory_order_release);
    return true;
}

u64 KeptGraphicsStages::Bytes() const noexcept {
    u64 bytes = sizeof(*this);
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        bytes += spirv[stage].size() + (infos[stage] ? sizeof(Shader::Info) : 0);
    }
    if (mesh_emulation) {
        bytes += (mesh_emulation->vertex_spirv.size() + mesh_emulation->distribution_spirv.size()) *
                 sizeof(u32);
    }
    return bytes;
}

GraphicsPipeline::KeptBytes::~KeptBytes() {
    kept_live_bytes.fetch_sub(bytes, std::memory_order_relaxed);
}

u64 GraphicsPipeline::KeptLiveBytes() noexcept {
    return kept_live_bytes.load(std::memory_order_relaxed);
}

KeptGraphicsStages GraphicsPipeline::TakeKeptStages() {
    kept_live_bytes.fetch_sub(kept_bytes.bytes, std::memory_order_relaxed);
    kept_bytes.bytes = 0;
    KeptGraphicsStages kept{
        .spirv = std::move(kept_spirv),
        .mesh_emulation = mesh_emulation,
        .mapped_pointers = mapped_pointers,
        .split_stages = split_stages,
    };
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        if (!kept.spirv[stage].empty()) {
            kept.infos[stage] = std::make_unique<Shader::Info>(stage_infos[stage]);
        }
    }
    return kept;
}

void GraphicsPipeline::AddTransition(GraphicsPipeline* transition) {
    transition_keys.push_back(transition->key);
    transitions.push_back(transition);
}

template <typename Spec>
bool GraphicsPipeline::ConfigureNullRenderImpl(bool is_indexed) {
    namespace Profile = VideoCommon::Nx2Profile;
    buffer_cache.SetUniformBuffersState(enabled_uniform_buffer_masks, &uniform_buffer_sizes);
    u32 handles = 0;
    const auto null_stage{[&](size_t stage) LAMBDA_FORCEINLINE {
        const Shader::Info& info{stage_infos[stage]};
        buffer_cache.UnbindGraphicsStorageBuffers(stage);
        if constexpr (Spec::has_storage_buffers) {
            size_t ssbo_index{};
            for (const auto& desc : info.storage_buffers_descriptors) {
                if (desc.cbuf_index == Shader::Info::WRITE_EXTENTS_CBUF) {
                    buffer_cache.BindGraphicsWriteExtents(stage, ssbo_index,
                                                          info.write_extent_mask);
                } else {
                    buffer_cache.BindGraphicsStorageBuffer(stage, ssbo_index, desc.cbuf_index,
                                                           desc.cbuf_offset, desc.is_written,
                                                           desc.indirect_offset);
                }
                ++ssbo_index;
            }
        }
        const auto& cbufs{maxwell3d->state.shader_stages[stage].const_buffers};
        for (const auto& desc : info.texture_descriptors) {
            if (desc.cbuf_index >= cbufs.size() || !cbufs[desc.cbuf_index].enabled) {
                continue;
            }
            for (u32 index = 0; index < desc.count; ++index) {
                handles ^= gpu_memory->Read<u32>(cbufs[desc.cbuf_index].address +
                                                 desc.cbuf_offset + (index << desc.size_shift));
            }
        }
        buffer_cache.UnbindGraphicsTextureBuffers(stage);
    }};
    {
        Profile::Scope scope{Profile::Zone::ReadHandles};
        if constexpr (Spec::enabled_stages[0]) {
            null_stage(0);
        }
        if constexpr (Spec::enabled_stages[1]) {
            null_stage(1);
        }
        if constexpr (Spec::enabled_stages[2]) {
            null_stage(2);
        }
        if constexpr (Spec::enabled_stages[3]) {
            null_stage(3);
        }
        if constexpr (Spec::enabled_stages[4]) {
            null_stage(4);
        }
    }
    null_render_handles += handles;
    {
        Profile::Scope scope{Profile::Zone::UpdateBuffers};
        buffer_cache.UpdateGraphicsBuffers(is_indexed);
        buffer_cache.BindHostGeometryBuffers(is_indexed);
    }
    {
        Profile::Scope scope{Profile::Zone::DescriptorAcquire};
        guest_descriptor_queue.Acquire(scheduler, num_descriptor_entries, uses_descriptor_buffer);
    }
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        if (Spec::enabled_stages[stage]) {
            Profile::Scope scope{Profile::Zone::BindStageBuffers};
            buffer_cache.BindHostStageBuffers(stage);
        }
    }
    if (buffer_cache.any_buffer_uploaded) {
        buffer_cache.runtime.PostCopyBarrier();
        buffer_cache.any_buffer_uploaded = false;
    }
    return true;
}

bool GraphicsPipeline::FlushIfGpuWritten(Tegra::MemoryManager& memory, GPUVAddr gpu_addr,
                                         u64 size) {
    namespace Profile = VideoCommon::Nx2Profile;
    if (size == 0) {
        return false;
    }
    const std::optional<DAddr> device_addr{memory.GpuToCpuAddress(gpu_addr)};
    if (!device_addr || !buffer_cache.IsRegionGpuModified(*device_addr, size)) {
        return false;
    }
    buffer_cache.DownloadMemory(*device_addr, size);
    Profile::Add(Profile::Counter::DescriptorFlushes, 1);
    Profile::Add(Profile::Counter::DescriptorFlushBytes, size);
    return true;
}

/// Returns whether a TIC/TSC pool was downloaded: the caller invalidates the descriptor tables.
template <typename Spec>
bool GraphicsPipeline::FlushDescriptorSources(const Tegra::Engines::Maxwell3D& engine,
                                              Tegra::MemoryManager& memory) {
    // The texture handles (ConfigureImpl's read_handle) and the TIC/TSC pools
    // (DescriptorTable::Read) are read from guest memory, which holds whatever the last download
    // left there. A GPU-driven title writes them on the GPU: a game's characters drew with zeroed
    // descriptors on alternate frames (format 0, the black silhouettes). Download any
    // GPU-modified range first: the handle cbufs of this draw's stages, and the pools once
    // per frame.
    const auto& maxwell_regs{engine.regs};
    // Every draw, not once per frame: Switch 2 titles write descriptor pool entries from
    // compute work in the middle of a frame, and the draws after it read zeroed or stale
    // entries until the next frame (characters flickering black). The pool's device range
    // is cached per mapping serial and asked of the lock-free page summary, so a draw whose
    // pools hold no GPU-written data costs a few loads; only a written pool downloads and
    // invalidates the tables (and with them the reused bindings).
    struct PoolRange {
        const Tegra::MemoryManager* owner{};
        GPUVAddr gpu_addr{};
        u64 size{};
        u64 serial{~u64{0}};
        std::optional<DAddr> device;
        bool contiguous{};
    };
    static PoolRange tic_range;
    static PoolRange tsc_range;
    const auto may_be_gpu_written = [&](PoolRange& range, GPUVAddr gpu_addr, u64 size) {
        const u64 serial = memory.MapSerial();
        if (range.owner != &memory || range.gpu_addr != gpu_addr || range.size != size ||
            range.serial != serial) {
            range = PoolRange{
                .owner = &memory,
                .gpu_addr = gpu_addr,
                .size = size,
                .serial = serial,
                .device = memory.GpuToCpuAddress(gpu_addr),
                .contiguous = memory.MaxContinuousRange(gpu_addr, size) >= size,
            };
        }
        if (!range.device || size == 0) {
            return false;
        }
        return !range.contiguous || buffer_cache.PagesMayHoldGpuWrites(*range.device, size);
    };
    bool pools{false};
    const GPUVAddr tic_addr = maxwell_regs.tex_header.Address();
    const u64 tic_size =
        (u64{maxwell_regs.tex_header.limit} + 1) * sizeof(Tegra::Texture::TICEntry);
    if (may_be_gpu_written(tic_range, tic_addr, tic_size)) {
        pools |= FlushIfGpuWritten(memory, tic_addr, tic_size);
    }
    if (maxwell_regs.sampler_binding != Maxwell::SamplerBinding::ViaHeaderBinding) {
        const GPUVAddr tsc_addr = maxwell_regs.tex_sampler.Address();
        const u64 tsc_size =
            (u64{maxwell_regs.tex_sampler.limit} + 1) * sizeof(Tegra::Texture::TSCEntry);
        if (may_be_gpu_written(tsc_range, tsc_addr, tsc_size)) {
            pools |= FlushIfGpuWritten(memory, tsc_addr, tsc_size);
        }
    }
    for (size_t stage = 0; stage < Spec::enabled_stages.size(); ++stage) {
        if (!Spec::enabled_stages[stage]) {
            continue;
        }
        const auto& stage_cbufs{engine.state.shader_stages[stage].const_buffers};
        u32 checked{};
        const auto flush_cbuf{[&](u32 index) {
            if (index >= stage_cbufs.size() || !stage_cbufs[index].enabled ||
                (checked & (1U << index)) != 0) {
                return;
            }
            checked |= 1U << index;
            FlushIfGpuWritten(memory, stage_cbufs[index].address, stage_cbufs[index].size);
        }};
        const Shader::Info& info{stage_infos[stage]};
        for (const auto& desc : info.texture_descriptors) {
            flush_cbuf(desc.cbuf_index);
            if (desc.has_secondary) {
                flush_cbuf(desc.secondary_cbuf_index);
            }
        }
        for (const auto& desc : info.image_descriptors) {
            flush_cbuf(desc.cbuf_index);
        }
        for (const auto& desc : info.texture_buffer_descriptors) {
            flush_cbuf(desc.cbuf_index);
        }
        for (const auto& desc : info.image_buffer_descriptors) {
            flush_cbuf(desc.cbuf_index);
        }
    }
    return pools;
}

template <typename Spec>
bool GraphicsPipeline::ConfigureImpl(bool is_indexed) {
    boost::container::small_vector<VideoCommon::ImageViewInOut, 160> views;
    boost::container::small_vector<VideoCommon::SamplerId, 96> samplers;
    boost::container::small_vector<u32, 96> sampler_indices;
    views.reserve(num_image_elements);
    samplers.reserve(num_textures);
    sampler_indices.reserve(num_textures);

    namespace Profile = VideoCommon::Nx2Profile;
    if (null_render_next) [[unlikely]] {
        null_render_next = false;
        return ConfigureNullRenderImpl<Spec>(is_indexed);
    }
    const Tegra::Engines::Maxwell3D* const engine{maxwell3d};
    const auto flush_if_gpu_written{[&](GPUVAddr gpu_addr, u64 size) {
        return FlushIfGpuWritten(*gpu_memory, gpu_addr, size);
    }};
    if (FlushDescriptorSources<Spec>(*engine, *gpu_memory)) {
        texture_cache.InvalidateGraphicsDescriptorTables();
    }
    {
        Profile::Scope scope{Profile::Zone::SyncDescriptors};
        texture_cache.SynchronizeDescriptors(false);
    }

    buffer_cache.SetUniformBuffersState(enabled_uniform_buffer_masks, &uniform_buffer_sizes);

    const auto& regs{engine->regs};
    const bool via_header_index{regs.sampler_binding == Maxwell::SamplerBinding::ViaHeaderBinding};
    // Texture handles of a draw sit in a few constant buffer pages: translate each page once per
    // draw instead of once per handle (each GPU-to-device translation is two dependent page-table
    // loads, ~2% of the GPU back thread in a game's lobby). Mappings don't change within a
    // draw; anything off the cached page (unmapped, the syncpoint shim) takes Read<u32>.
    GPUVAddr handle_page = ~GPUVAddr{0};
    const u8* handle_page_ptr = nullptr;
    const auto read_handle_word{[&](GPUVAddr addr) -> u32 {
        constexpr GPUVAddr mask = Core::Memory::DUFOLIUM_PAGEMASK;
        if ((addr & mask) + sizeof(u32) <= Core::Memory::DUFOLIUM_PAGESIZE) {
            const GPUVAddr page = addr & ~mask;
            if (page != handle_page) {
                handle_page = page;
                handle_page_ptr = gpu_memory->GetPointer(page);
            }
            if (handle_page_ptr != nullptr) {
                u32 value;
                std::memcpy(&value, handle_page_ptr + (addr & mask), sizeof(value));
                return value;
            }
        }
        return gpu_memory->Read<u32>(addr);
    }};
    const bool watched{IsWatchedPipeline(key.Hash())};
    const bool use_memo{texture_memo_eligible && !RecordingSampledTextures() && !watched};
    const bool verify_memo{use_memo && TextureMemoVerify()};
    boost::container::small_vector<GPUVAddr, 32> handle_addresses;
    boost::container::small_vector<VideoCommon::TextureHandleRead, 32> handle_reads;
    boost::container::small_vector<VideoCommon::ImageViewInOut, 32> memo_views;
    boost::container::small_vector<VideoCommon::SamplerId, 32> memo_samplers;
    std::vector<VideoCommon::ImageId> memo_prepared;
    std::vector<VideoCommon::ImageId> full_prepared;
    bool memo_hit{};
    if (use_memo) {
        const auto collect_addresses{[&](size_t stage) LAMBDA_FORCEINLINE {
            const auto& cbufs{engine->state.shader_stages[stage].const_buffers};
            for (const auto& desc : stage_infos[stage].texture_descriptors) {
                ASSERT(cbufs[desc.cbuf_index].enabled);
                for (u32 index = 0; index < desc.count; ++index) {
                    handle_addresses.push_back(cbufs[desc.cbuf_index].address + desc.cbuf_offset +
                                               (index << desc.size_shift));
                }
            }
        }};
        if constexpr (Spec::enabled_stages[0]) {
            collect_addresses(0);
        }
        if constexpr (Spec::enabled_stages[1]) {
            collect_addresses(1);
        }
        if constexpr (Spec::enabled_stages[2]) {
            collect_addresses(2);
        }
        if constexpr (Spec::enabled_stages[3]) {
            collect_addresses(3);
        }
        if constexpr (Spec::enabled_stages[4]) {
            collect_addresses(4);
        }
        views.resize(num_image_elements);
        samplers.resize(num_textures);
        if (verify_memo) {
            // The full resolve prepares the images: the memo only lists those it would prepare.
            texture_cache.LogPrepares(&memo_prepared, true);
        }
        memo_hit = texture_cache.ResolveMemoizedTextures(
            texture_memo, std::span(handle_addresses.data(), handle_addresses.size()),
            std::span(views.data(), views.size()), std::span(samplers.data(), samplers.size()));
        if (verify_memo) {
            texture_cache.LogPrepares(nullptr, false);
        }
        if (memo_hit && verify_memo) {
            memo_views.assign(views.begin(), views.end());
            memo_samplers.assign(samplers.begin(), samplers.end());
        }
        if (!memo_hit || verify_memo) {
            views.clear();
            samplers.clear();
        }
    }
    const bool resolve_in_full{!memo_hit || verify_memo};
    const auto config_stage{[&](size_t stage) LAMBDA_FORCEINLINE {
        const Shader::Info& info{stage_infos[stage]};
        buffer_cache.UnbindGraphicsStorageBuffers(stage);
        if constexpr (Spec::has_storage_buffers) {
            size_t ssbo_index{};
            for (const auto& desc : info.storage_buffers_descriptors) {
                ASSERT(desc.count == 1);
                if (desc.cbuf_index == Shader::Info::WRITE_EXTENTS_CBUF) {
                    buffer_cache.BindGraphicsWriteExtents(stage, ssbo_index,
                                                          info.write_extent_mask);
                } else {
                    buffer_cache.BindGraphicsStorageBuffer(stage, ssbo_index, desc.cbuf_index,
                                                           desc.cbuf_offset, desc.is_written,
                                                           desc.indirect_offset);
                }
                ++ssbo_index;
            }
        }
        const auto& cbufs{engine->state.shader_stages[stage].const_buffers};
        const auto read_handle{[&](const auto& desc, u32 index) {
            if (desc.handle_program != ~0U) {
                // Read by the shader from a storage buffer: computed for this draw.
                return TexturePair(VideoCommon::EvaluateTextureHandle(
                                       info, desc.handle_program, *gpu_memory,
                                       [&](u32 cbuf) -> GPUVAddr {
                                           return cbuf < cbufs.size() && cbufs[cbuf].enabled
                                                      ? cbufs[cbuf].address
                                                      : GPUVAddr{};
                                       },
                                       device.GetStorageBufferAlignment(),
                                       [&](GPUVAddr address, u64 size) {
                                           flush_if_gpu_written(address, size);
                                       },
                                       index),
                                   via_header_index);
            }
            ASSERT(cbufs[desc.cbuf_index].enabled);
            const u32 index_offset{index << desc.size_shift};
            const u32 offset{desc.cbuf_offset + index_offset};
            const GPUVAddr addr{cbufs[desc.cbuf_index].address + offset};
            if constexpr (std::is_same_v<decltype(desc), const Shader::TextureDescriptor&> ||
                          std::is_same_v<decltype(desc), const Shader::TextureBufferDescriptor&>) {
                if (desc.has_secondary) {
                    ASSERT(cbufs[desc.secondary_cbuf_index].enabled);
                    const u32 second_offset{desc.secondary_cbuf_offset};
                    const GPUVAddr separate_addr{cbufs[desc.secondary_cbuf_index].address +
                                                 second_offset};
                    const u32 lhs_raw{read_handle_word(addr) << desc.shift_left};
                    const u32 rhs_raw{read_handle_word(separate_addr)
                                      << desc.secondary_shift_left};
                    const u32 raw{lhs_raw | rhs_raw};
                    return TexturePair(raw, via_header_index);
                }
            }
            return TexturePair(read_handle_word(addr), via_header_index);
        }};
        const auto add_image{[&](const auto& desc, bool blacklist) LAMBDA_FORCEINLINE {
            for (u32 index = 0; index < desc.count; ++index) {
                const auto handle{read_handle(desc, index)};
                views.push_back({
                    .index = handle.first,
                    .blacklist = blacklist,
                    .id = {}
                });
            }
        }};
        if constexpr (Spec::has_texture_buffers) {
            for (const auto& desc : info.texture_buffer_descriptors) {
                add_image(desc, false);
            }
        }
        if constexpr (Spec::has_image_buffers) {
            for (const auto& desc : info.image_buffer_descriptors) {
                add_image(desc, false);
            }
        }
        if (resolve_in_full) {
            for (const auto& desc : info.texture_descriptors) {
                if (desc.count > 1 && desc.handle_program != ~0U) [[unlikely]] {
                    NoteHandleTableBind(desc.count);
                }
                for (u32 index = 0; index < desc.count; ++index) {
                    const auto handle{VideoCommon::HandleIsStoragePointer(info, desc, index)
                                          ? VideoCommon::NULL_TEXTURE_HANDLE
                                          : read_handle(desc, index)};
                    views.push_back({handle.first});

                    sampler_indices.push_back(handle.second);
                    if (use_memo) {
                        handle_reads.push_back(
                            {handle_addresses[handle_reads.size()],
                             via_header_index ? handle.first : handle.first | (handle.second << 20)});
                    }
                }
            }
        }
        if constexpr (Spec::has_images) {
            for (const auto& desc : info.image_descriptors) {
                add_image(desc, desc.is_written);
            }
        }

        return true;
    }};
    {
        Profile::Scope scope{Profile::Zone::ReadHandles};
        if constexpr (Spec::enabled_stages[0]) {
            config_stage(0);
        }
        if constexpr (Spec::enabled_stages[1]) {
            config_stage(1);
        }
        if constexpr (Spec::enabled_stages[2]) {
            config_stage(2);
        }
        if constexpr (Spec::enabled_stages[3]) {
            config_stage(3);
        }
        if constexpr (Spec::enabled_stages[4]) {
            config_stage(4);
        }
    }
    ASSERT(views.size() == num_image_elements);
    if (resolve_in_full) {
        ASSERT(sampler_indices.size() == num_textures);
    } else {
        ASSERT(samplers.size() == num_textures);
    }
    if (resolve_in_full) {
        Profile::Scope scope{Profile::Zone::FillImageViews};
        if (memo_hit && verify_memo) {
            texture_cache.LogPrepares(&full_prepared, false);
        }
        // Most draws of a pipeline bind the same handles as one of its last few draws. Under
        // the same texture cache generation those resolve to the same views and samplers, so
        // skip the TIC/TSC reads and lookups (~25% of the GPU back thread in a game's
        // lobby) and only prepare the views. Written images (blacklist) take the full path.
        const u64 generation = texture_cache.BindingGeneration();
        const void* const channel = texture_cache.BindingChannel();
        bool any_blacklist = false;
        for (const auto& view : views) {
            any_blacklist |= view.blacklist;
        }
        BindingMemo* hit = nullptr;
        if (!any_blacklist) {
            for (BindingMemo& memo : binding_memos) {
                if (memo.generation != generation || memo.channel != channel ||
                    memo.view_indices.size() != views.size() ||
                    !std::equal(memo.sampler_indices.begin(), memo.sampler_indices.end(),
                                sampler_indices.begin(), sampler_indices.end())) {
                    continue;
                }
                bool same = true;
                for (size_t i = 0; i < views.size() && same; ++i) {
                    same = memo.view_indices[i] == views[i].index;
                }
                if (same) {
                    hit = &memo;
                    break;
                }
            }
        }
        if (hit != nullptr) {
            for (size_t i = 0; i < views.size(); ++i) {
                views[i].id = hit->view_ids[i];
            }
            samplers.assign(hit->samplers.begin(), hit->samplers.end());
            if (!texture_cache.PrepareBoundImageViews(std::span(views.data(), views.size()))) {
                hit = nullptr;
            }
        }
        static std::atomic<u64> memo_hits{};
        static std::atomic<u64> memo_draws{};
        if (hit != nullptr) {
            memo_hits.fetch_add(1, std::memory_order_relaxed);
        } else {
            samplers.clear();
            for (const u32 index : sampler_indices) {
                samplers.push_back(texture_cache.GetSamplerId(index, false));
            }
            texture_cache.FillImageViews(std::span(views.data(), views.size()), false,
                                         Spec::has_images);
            // Never keep a set holding an empty slot: early in a scene the game fills texture
            // descriptors from the CPU while assets stream in, and a reused empty view drew
            // black for the rest of the frame (black flicker on load). Such draws keep reading
            // their entries until every one resolves.
            const bool all_resolved =
                std::ranges::none_of(views,
                                     [](const auto& view) {
                                         return view.id == VideoCommon::NULL_IMAGE_VIEW_ID;
                                     }) &&
                std::ranges::none_of(samplers, [](const VideoCommon::SamplerId sampler) {
                    return sampler == VideoCommon::NULL_SAMPLER_ID;
                });
            if (!any_blacklist && all_resolved &&
                texture_cache.BindingGeneration() == generation) {
                BindingMemo& memo = binding_memos[binding_memo_next];
                binding_memo_next = (binding_memo_next + 1) % binding_memos.size();
                memo.generation = generation;
                memo.channel = channel;
                memo.view_indices.resize(views.size());
                memo.view_ids.resize(views.size());
                for (size_t i = 0; i < views.size(); ++i) {
                    memo.view_indices[i] = views[i].index;
                    memo.view_ids[i] = views[i].id;
                }
                memo.sampler_indices.assign(sampler_indices.begin(), sampler_indices.end());
                memo.samplers.assign(samplers.begin(), samplers.end());
            }
        }
        if (const u64 draws = memo_draws.fetch_add(1, std::memory_order_relaxed) + 1;
            (draws & 0x3ffff) == 0) {
            LOG_INFO(Render_Vulkan, "Texture binding reuse: {} of {} draws",
                     memo_hits.load(std::memory_order_relaxed), draws);
        }
        if (memo_hit && verify_memo) {
            texture_cache.LogPrepares(nullptr, false);
        }
    }
    ASSERT(samplers.size() == num_textures);
    if (use_memo) {
        if (!memo_hit) {
            Count(g_memo_misses);
            // A pipeline whose draws keep changing textures stops paying for a memo nobody uses.
            if (++texture_memo.misses <= 8 || (texture_memo.misses & 15) == 0) {
                texture_cache.MemoizeTextures(texture_memo,
                                              std::span(handle_reads.data(), handle_reads.size()),
                                              std::span(views.data(), views.size()),
                                              std::span(samplers.data(), samplers.size()));
            }
        } else {
            texture_memo.misses = 0;
            Count(g_memo_hits);
        }
        if (memo_hit && verify_memo) {
            // Bindings alone miss what the paths do to the images (#904 prepared the null one).
            for (auto* const prepared : {&memo_prepared, &full_prepared}) {
                std::ranges::sort(*prepared);
                prepared->erase(std::unique(prepared->begin(), prepared->end()), prepared->end());
            }
            const bool same =
                std::ranges::equal(views, memo_views,
                                   [](const auto& lhs, const auto& rhs) {
                                       return lhs.index == rhs.index && lhs.id == rhs.id;
                                   }) &&
                std::ranges::equal(samplers, memo_samplers) && memo_prepared == full_prepared;
            if (!same) {
                Count(g_memo_mismatches);
                LOG_ERROR(Render_Vulkan,
                          "Texture memo: pipeline {:016x} resolved other views, samplers or "
                          "prepared images than its memo",
                          key.Hash());
            }
        }
        ReportTextureMemo();
    }
    if (UndefinedReadsWatch()) {
        // DUF-170 C: name the pipelines that sample an image left undefined over a dropped
        // GPU-written image and not written since (T-156, T-171: the fairy jumping next to Link).
        static std::unordered_map<u64, std::chrono::steady_clock::time_point> last_logged;
        static u32 window_lines{};
        static auto window = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        if (now - window >= std::chrono::seconds{10}) {
            window = now;
            window_lines = 0;
        }
        for (const auto& view : views) {
            if (!view.id || window_lines >= 64) {
                continue;
            }
            const std::string read = texture_cache.DescribeUndefinedRead(view.id);
            if (read.empty()) {
                continue;
            }
            auto [it, inserted] = last_logged.try_emplace(key.Hash(), now);
            if (!inserted && now - it->second < std::chrono::seconds{2}) {
                break;
            }
            it->second = now;
            ++window_lines;
            LOG_INFO(Render_Vulkan,
                     "Undefined read: pipeline {:016x} (stages {:016x} / {:016x}) frame {} "
                     "samples {}",
                     key.Hash(), ShaderHashes()[1], ShaderHashes()[5],
                     texture_cache.CurrentFrameTick(), read);
            break;
        }
    }
    if (RecordingSampledTextures() || watched ||
        VideoCommon::Nx2PassReplaySizing::g_on) [[unlikely]] {
        sampled_images.clear();
        size_t view_index{};
        size_t sampler_index{};
        for (size_t stage = 0; stage < Spec::enabled_stages.size(); ++stage) {
            if (!Spec::enabled_stages[stage]) {
                continue;
            }
            const Shader::Info& info{stage_infos[stage]};
            if constexpr (Spec::has_texture_buffers) {
                view_index += Shader::NumDescriptors(info.texture_buffer_descriptors);
            }
            if constexpr (Spec::has_image_buffers) {
                view_index += Shader::NumDescriptors(info.image_buffer_descriptors);
            }
            const u32 textures = Shader::NumDescriptors(info.texture_descriptors);
            for (u32 texture = 0; texture < textures; ++texture, ++view_index, ++sampler_index) {
                sampled_images.push_back({static_cast<u32>(stage), views[view_index].index,
                                          views[view_index].id, samplers[sampler_index]});
            }
            if constexpr (Spec::has_images) {
                view_index += Shader::NumDescriptors(info.image_descriptors);
            }
        }
    }
    if (std::exchange(capture_delta, false) && delta_blocker == DeltaBlocker::None) {
        const auto same_view = [](const VideoCommon::ImageViewInOut& lhs,
                                  const VideoCommon::ImageViewInOut& rhs) {
            return lhs.index == rhs.index && lhs.id == rhs.id;
        };
        if (std::exchange(verify_delta, false)) {
            delta_mismatch = !delta_views_valid ||
                             !std::ranges::equal(views, delta_views, same_view) ||
                             !std::ranges::equal(samplers, delta_samplers);
        }
        delta_views.assign(views.begin(), views.end());
        delta_samplers.assign(samplers.begin(), samplers.end());
        configured_stages = Spec::enabled_stages;
        delta_views_valid = true;
    }

    if constexpr (Spec::has_texture_buffers || Spec::has_image_buffers) {
        VideoCommon::ImageViewInOut* texture_buffer_it{views.data()};
        const auto bind_stage_info{[&](size_t stage) LAMBDA_FORCEINLINE {
            size_t index{};
            const auto add_buffer{[&](const auto& desc) {
                constexpr bool is_image = std::is_same_v<decltype(desc), const ImageBufferDescriptor&>;
                for (u32 i = 0; i < desc.count; ++i) {
                    bool is_written{false};
                    if constexpr (is_image) {
                        is_written = desc.is_written;
                    }
                    ImageView& image_view{texture_cache.GetImageView(texture_buffer_it->id)};
                    PixelFormat format{image_view.format};
                    if constexpr (is_image) {
                        if (const auto explicit_format{PixelFormatFromImageFormat(desc.format)}) {
                            format = *explicit_format;
                        }
                    }
                    buffer_cache.BindGraphicsTextureBuffer(stage, index, image_view.GpuAddr(),
                                                           image_view.BufferSize(), format,
                                                           is_written, is_image);
                    ++index;
                    ++texture_buffer_it;
                }
            }};
            buffer_cache.UnbindGraphicsTextureBuffers(stage);

            const Shader::Info& info{stage_infos[stage]};
            if constexpr (Spec::has_texture_buffers) {
                for (const auto& desc : info.texture_buffer_descriptors) {
                    add_buffer(desc);
                }
            }
            if constexpr (Spec::has_image_buffers) {
                for (const auto& desc : info.image_buffer_descriptors) {
                    add_buffer(desc);
                }
            }
            texture_buffer_it += Shader::NumDescriptors(info.texture_descriptors);
            if constexpr (Spec::has_images) {
                texture_buffer_it += Shader::NumDescriptors(info.image_descriptors);
            }
        }};
        Profile::Scope scope{Profile::Zone::TextureBuffers};
        if constexpr (Spec::enabled_stages[0]) {
            bind_stage_info(0);
        }
        if constexpr (Spec::enabled_stages[1]) {
            bind_stage_info(1);
        }
        if constexpr (Spec::enabled_stages[2]) {
            bind_stage_info(2);
        }
        if constexpr (Spec::enabled_stages[3]) {
            bind_stage_info(3);
        }
        if constexpr (Spec::enabled_stages[4]) {
            bind_stage_info(4);
        }
    } else {
        if constexpr (Spec::enabled_stages[0]) {
            buffer_cache.UnbindGraphicsTextureBuffers(0);
        }
        if constexpr (Spec::enabled_stages[1]) {
            buffer_cache.UnbindGraphicsTextureBuffers(1);
        }
        if constexpr (Spec::enabled_stages[2]) {
            buffer_cache.UnbindGraphicsTextureBuffers(2);
        }
        if constexpr (Spec::enabled_stages[3]) {
            buffer_cache.UnbindGraphicsTextureBuffers(3);
        }
        if constexpr (Spec::enabled_stages[4]) {
            buffer_cache.UnbindGraphicsTextureBuffers(4);
        }
    }

    if (regs.transform_feedback_enabled != 0) {
        scheduler.RequestOutsideRenderPassOperationContext();
    }

    {
        Profile::Scope scope{Profile::Zone::UpdateBuffers};
        buffer_cache.UpdateGraphicsBuffers(is_indexed);
        NoteGeometryBind(is_indexed);
        buffer_cache.BindHostGeometryBuffers(is_indexed);
    }

    {
        Profile::Scope scope{Profile::Zone::DescriptorAcquire};
        guest_descriptor_queue.Acquire(scheduler, num_descriptor_entries, uses_descriptor_buffer);
    }

    RescalingPushConstant rescaling;
    RenderAreaPushConstant render_area;
    const VideoCommon::SamplerId* samplers_it{samplers.data()};
    const VideoCommon::ImageViewInOut* views_it{views.data()};
    const auto prepare_stage{[&](size_t stage) LAMBDA_FORCEINLINE {
        {
            Profile::Scope scope{Profile::Zone::BindStageBuffers};
            buffer_cache.BindHostStageBuffers(stage);
        }
        if (split_stages && stage == NUM_STAGES - 1) {
            rescaling.MoveTo(SplitStages::FRAGMENT_TEXTURE_SCALING_INDEX,
                             SplitStages::FRAGMENT_IMAGE_SCALING_INDEX);
        }
        {
            Profile::Scope scope{Profile::Zone::PushDescriptors};
            PushImageDescriptors(texture_cache, guest_descriptor_queue, stage_infos[stage],
                                 rescaling, samplers_it, views_it);
        }
        const auto& info{stage_infos[stage]};
        if (info.uses_render_area) {
            render_area.uses_render_area = true;
            // Switch 2 titles may never program the surface clip; use colour target 0 then.
            const u32 clip_width = regs.surface_clip.width, clip_height = regs.surface_clip.height;
            const bool clip_set = clip_width != 0 && clip_height != 0;
            render_area.words = {static_cast<float>(clip_set ? clip_width : u32{regs.rt[0].width}),
                                 static_cast<float>(clip_set ? clip_height : u32{regs.rt[0].height})};
        }
    }};
    if constexpr (Spec::enabled_stages[0]) {
        prepare_stage(0);
    }
    if constexpr (Spec::enabled_stages[1]) {
        prepare_stage(1);
    }
    if constexpr (Spec::enabled_stages[2]) {
        prepare_stage(2);
    }
    if constexpr (Spec::enabled_stages[3]) {
        prepare_stage(3);
    }
    if constexpr (Spec::enabled_stages[4]) {
        prepare_stage(4);
    }
    if (mesh_emulation) {
        if (!mesh_output_buffer) {
            return false;
        }
        guest_descriptor_queue.AddBuffer(mesh_output_buffer, mesh_output_offset, mesh_output_size);
        if (mesh_emulation->has_task) {
            for (size_t index = 0; index < 3; ++index) { // payload, offsets, arguments
                const MeshEmulationBuffer& task_buffer{mesh_task_buffers[index]};
                if (!task_buffer.buffer) {
                    return false;
                }
                guest_descriptor_queue.AddBuffer(task_buffer.buffer, task_buffer.offset,
                                                 task_buffer.size);
            }
        }
    }
    if (buffer_cache.any_buffer_uploaded) {
        buffer_cache.runtime.PostCopyBarrier();
        buffer_cache.any_buffer_uploaded = false;
    }
    {
        Profile::Scope scope{Profile::Zone::RenderTargets};
        texture_cache.UpdateRenderTargets(false);
        const std::span<const VideoCommon::ImageViewInOut> view_span{views.data(), views.size()};
        texture_cache.CheckFeedbackLoop(view_span);
        if (scheduler.HasFragmentBarrier() &&
            (scheduler.RenderPassHasStores() || texture_cache.SamplesRenderTarget(view_span) ||
             (writes_storage && Scheduler::NoteWfiStoreBreak()))) {
            scheduler.RequestOutsideRenderPassOperationContext();
        }
    }
    if (IsBuilt() && (!pipeline || build->Failed()) && !(libraries && FastLinked())) {
        return false;
    }
    Profile::Scope scope{Profile::Zone::ConfigureDraw};
    return ConfigureDraw(rescaling, render_area, engine->regs);
}

bool GraphicsPipeline::DeltaImagesChange() const noexcept {
    return texture_cache.SampledViewsChange(delta_views);
}

bool GraphicsPipeline::ConfigureDelta(bool is_indexed) {
    namespace Profile = VideoCommon::Nx2Profile;
    // ConfigureImpl without reading handles and resolving image views, samplers and texture
    // buffers: the buffers are resolved, synchronized and bound as it does.
    buffer_cache.SetUniformBuffersState(enabled_uniform_buffer_masks, &uniform_buffer_sizes);
    {
        Profile::Scope scope{Profile::Zone::ReadHandles};
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            if (!configured_stages[stage]) {
                continue;
            }
            buffer_cache.UnbindGraphicsStorageBuffers(stage);
            size_t ssbo_index{};
            for (const auto& desc : stage_infos[stage].storage_buffers_descriptors) {
                ASSERT(desc.count == 1);
                buffer_cache.BindGraphicsStorageBuffer(stage, ssbo_index, desc.cbuf_index,
                                                       desc.cbuf_offset, desc.is_written,
                                                       desc.indirect_offset);
                ++ssbo_index;
            }
        }
    }
    {
        Profile::Scope scope{Profile::Zone::UpdateBuffers};
        buffer_cache.UpdateGraphicsBuffers(is_indexed);
        NoteGeometryBind(is_indexed);
        buffer_cache.BindHostGeometryBuffers(is_indexed);
    }
    {
        Profile::Scope scope{Profile::Zone::DescriptorAcquire};
        guest_descriptor_queue.Acquire(scheduler, num_descriptor_entries, uses_descriptor_buffer);
    }
    const auto& regs{maxwell3d->regs};
    RescalingPushConstant rescaling;
    RenderAreaPushConstant render_area;
    const VideoCommon::SamplerId* samplers_it{delta_samplers.data()};
    const VideoCommon::ImageViewInOut* views_it{delta_views.data()};
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        if (!configured_stages[stage]) {
            continue;
        }
        {
            Profile::Scope scope{Profile::Zone::BindStageBuffers};
            buffer_cache.BindHostStageBuffers(stage);
        }
        if (split_stages && stage == NUM_STAGES - 1) {
            rescaling.MoveTo(SplitStages::FRAGMENT_TEXTURE_SCALING_INDEX,
                             SplitStages::FRAGMENT_IMAGE_SCALING_INDEX);
        }
        {
            Profile::Scope scope{Profile::Zone::PushDescriptors};
            PushImageDescriptors(texture_cache, guest_descriptor_queue, stage_infos[stage],
                                 rescaling, samplers_it, views_it);
        }
        if (stage_infos[stage].uses_render_area) {
            render_area.uses_render_area = true;
            const u32 clip_width = regs.surface_clip.width, clip_height = regs.surface_clip.height;
            const bool clip_set = clip_width != 0 && clip_height != 0;
            render_area.words = {static_cast<float>(clip_set ? clip_width : u32{regs.rt[0].width}),
                                 static_cast<float>(clip_set ? clip_height : u32{regs.rt[0].height})};
        }
    }
    if (buffer_cache.any_buffer_uploaded) {
        buffer_cache.runtime.PostCopyBarrier();
        buffer_cache.any_buffer_uploaded = false;
    }
    {
        Profile::Scope scope{Profile::Zone::RenderTargets};
        texture_cache.UpdateRenderTargets(false);
        const std::span<const VideoCommon::ImageViewInOut> view_span{delta_views};
        texture_cache.CheckFeedbackLoop(view_span);
        if (scheduler.HasFragmentBarrier() &&
            (scheduler.RenderPassHasStores() || texture_cache.SamplesRenderTarget(view_span) ||
             (writes_storage && Scheduler::NoteWfiStoreBreak()))) {
            scheduler.RequestOutsideRenderPassOperationContext();
        }
    }
    if (IsBuilt() && (!pipeline || build->Failed()) && !(libraries && FastLinked())) {
        return false;
    }
    Profile::Scope scope{Profile::Zone::ConfigureDraw};
    return ConfigureDraw(rescaling, render_area, maxwell3d->regs);
}

bool GraphicsPipeline::ConfigureDraw(const RescalingPushConstant& rescaling,
                                     const RenderAreaPushConstant& render_area,
                                     const Maxwell& regs) {
    if (guest_descriptor_queue.UpdateCount() != num_descriptor_entries) {
        LOG_CRITICAL(Render_Vulkan, "Graphics descriptor count mismatch: expected {}, got {}",
                     num_descriptor_entries, guest_descriptor_queue.UpdateCount());
        return false;
    }
    const void* const descriptor_data{guest_descriptor_queue.UpdateData()};

    VkDeviceSize descriptor_buffer_offset{};
    u32 descriptor_buffer_chunk{};
    if (set_layout_handle != VK_NULL_HANDLE && uses_descriptor_buffer) {
        const auto* const entries = static_cast<const DescriptorUpdateEntry*>(descriptor_data);
        const bool reuse_allocation =
            last_descriptor_buffer_generation == descriptor_buffer_ring.CurrentGeneration() &&
            last_descriptor_payload.size() == num_descriptor_entries &&
            std::memcmp(last_descriptor_payload.data(), entries,
                        num_descriptor_entries * sizeof(DescriptorUpdateEntry)) == 0;
        if (reuse_allocation) {
            descriptor_buffer_offset = last_descriptor_buffer_offset;
            descriptor_buffer_chunk = last_descriptor_buffer_chunk;
            descriptor_buffer_ring.TouchFrame(scheduler);
        } else {
            const DescriptorBufferRing::Allocation alloc{
                descriptor_buffer_ring.Allocate(scheduler, descriptor_buffer_layout.size)};
            if (!alloc.host) {
                LOG_DEBUG(Render_Vulkan, "Failed to reserve descriptor memory, skipping draw");
                return false;
            }
            WriteDescriptorBuffer(device, descriptor_buffer_layout, entries, alloc.host);
            descriptor_buffer_offset = alloc.offset;
            descriptor_buffer_chunk = alloc.chunk;
            last_descriptor_buffer_offset = alloc.offset;
            last_descriptor_buffer_chunk = alloc.chunk;
            last_descriptor_buffer_generation = alloc.generation;
            last_descriptor_payload.assign(entries, entries + num_descriptor_entries);
        }
    }
    // DUFOLIUM_TEST_REBIND_AFTER_SUBMIT: no direct wait or submit call follows in here.
    if (geometry_bound) [[unlikely]] {
        geometry_bound = false;
        CheckGeometryBind();
    }

    mesh_set_slot.reset();
    if (mesh_emulation) {
        // The mesh program runs as a compute dispatch outside the render pass and writes the
        // triangles the draw then reads; both use the descriptor set committed here.
        // DUFOLIUM_PERF_MESH_HOIST=1: with a pass open on the draw's framebuffer, the dispatch is
        // recorded ahead of that pass's begin (Scheduler::TryRecordBeforePass) instead of ending
        // the pass and beginning it again.
        const bool hoist_pass = scheduler.MeshHoistInPass();
        const bool hoist = hoist_pass && scheduler.IsRenderPassActive() &&
                           scheduler.IsRenderPassActiveOn(texture_cache.GetFramebuffer()) &&
                           !scheduler.RenderPassHasStores();
        // With the switch on, each draw keeps its own set: a hoisted dispatch of this pipeline
        // runs at the next pass begin, which may fall between an in-order dispatch and its draw.
        if (hoist_pass) {
            mesh_set_slot = std::make_shared<VkDescriptorSet>(VkDescriptorSet{});
        }
        std::shared_ptr<VkDescriptorSet> set_slot = mesh_set_slot;
        auto dispatch = [this, descriptor_data, groups = mesh_groups, capacity = mesh_capacity,
                          task_buffers = mesh_task_buffers, set_slot,
                          rescaling_data = rescaling.Data(), is_rescaling = texture_cache.IsRescaling(),
                          uses_render_area = render_area.uses_render_area,
                          render_area_data = render_area.words](vk::CommandBuffer cmdbuf) {
            // A draw with its own set (set_slot) never touches the shared one, which an in-order
            // dispatch and its draw use: a hoisted dispatch may run between those two.
            if (!set_slot) {
                mesh_descriptor_set = VK_NULL_HANDLE;
            }
            const bool has_task{mesh_emulation->has_task};
            if (!pipeline || !mesh_compute_pipeline || build->Failed() || groups == 0 ||
                (has_task && (!task_compute_pipeline || !distribution->Ready()))) {
                return;
            }
            const VkDescriptorSet descriptor_set{descriptor_allocator.Commit()};
            scheduler.SetGraphicsDescriptorSetMissing(descriptor_set == VK_NULL_HANDLE);
            if (descriptor_set == VK_NULL_HANDLE) {
                return;
            }
            device.GetLogical().UpdateDescriptorSet(descriptor_set, template_handle,
                                                    descriptor_data);
            if (set_slot) {
                *set_slot = descriptor_set;
            } else {
                mesh_descriptor_set = descriptor_set;
            }
            // The task and mesh programs read the draw's push constants and descriptors.
            const auto bind_program_state = [&] {
                constexpr VkShaderStageFlags push_stages{VK_SHADER_STAGE_ALL_GRAPHICS |
                                                         VK_SHADER_STAGE_COMPUTE_BIT};
                cmdbuf.PushConstants(layout_handle, push_stages, RESCALING_LAYOUT_WORDS_OFFSET,
                                     sizeof(rescaling_data), rescaling_data.data());
                const f32 config_down_factor{Settings::values.resolution_info.down_factor};
                const f32 down_factor{is_rescaling ? config_down_factor : 1.0f};
                cmdbuf.PushConstants(layout_handle, push_stages,
                                     RESCALING_LAYOUT_DOWN_FACTOR_OFFSET, sizeof(down_factor),
                                     &down_factor);
                if (uses_render_area) {
                    cmdbuf.PushConstants(layout_handle, push_stages, RENDERAREA_LAYOUT_OFFSET,
                                         sizeof(render_area_data), &render_area_data);
                }
                cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, layout_handle, 0,
                                          descriptor_set, nullptr);
            };
            const auto memory_barrier = [&](VkAccessFlags src_access, VkAccessFlags dst_access,
                                            VkPipelineStageFlags src_stages,
                                            VkPipelineStageFlags dst_stages) {
                const VkMemoryBarrier barrier{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = src_access,
                    .dstAccessMask = dst_access,
                };
                cmdbuf.PipelineBarrier(src_stages, dst_stages, 0, barrier);
            };
            // The scheduler orders earlier compute writes only before the next render pass
            // (COMPUTE -> ALL_GRAPHICS); these dispatches run before it, and the programs read
            // what the game's compute passes wrote (foliage instance lists, for one).
            memory_barrier(VK_ACCESS_MEMORY_WRITE_BIT,
                           VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                           vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            if (!has_task) {
                cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *mesh_compute_pipeline);
                bind_program_state();
                cmdbuf.Dispatch(groups, 1, 1);
                memory_barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_VERTEX_SHADER_BIT);
                return;
            }
            // 1. One task workgroup per draw group writes its payload (mesh workgroup count at
            //    word 1).
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *task_compute_pipeline);
            bind_program_state();
            cmdbuf.Dispatch(groups, 1, 1);
            memory_barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            // 2. Distribution: each task's first mesh workgroup, the draw's place in the output
            //    arena, and the mesh dispatch and draw arguments.
            const VkDescriptorSet distribution_set{distribution_allocator.Commit()};
            if (distribution_set == VK_NULL_HANDLE) {
                scheduler.SetGraphicsDescriptorSetMissing(true);
                return;
            }
            std::array<VkDescriptorBufferInfo, 4> buffer_infos{};
            std::array<VkWriteDescriptorSet, 4> writes{};
            for (u32 binding = 0; binding < 4; ++binding) {
                buffer_infos[binding] = {
                    .buffer = task_buffers[binding].buffer,
                    .offset = task_buffers[binding].offset,
                    .range = task_buffers[binding].size,
                };
                writes[binding] = {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .pNext = nullptr,
                    .dstSet = distribution_set,
                    .dstBinding = binding,
                    .dstArrayElement = 0,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    .pImageInfo = nullptr,
                    .pBufferInfo = &buffer_infos[binding],
                    .pTexelBufferView = nullptr,
                };
            }
            device.GetLogical().UpdateDescriptorSets(writes, {});
            const Shader::Backend::SPIRV::MeshEmulationDistributionConstants constants{
                .tasks = groups,
                .payload_words = mesh_emulation->payload_stride,
                .capacity_words = capacity,
                .block_words = mesh_emulation->block_words,
                .vertices_per_group = MeshEmulationVerticesPerGroup(),
                .max_groups = device.GetMaxComputeWorkGroupCount()[0],
            };
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *distribution->pipeline);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *distribution->layout, 0,
                                      distribution_set, nullptr);
            cmdbuf.PushConstants(*distribution->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                 sizeof(constants), &constants);
            cmdbuf.Dispatch(1, 1, 1);
            // The host reads the arena counter once the submission finishes.
            memory_barrier(VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                               VK_ACCESS_HOST_READ_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_HOST_BIT);
            // 3. The mesh workgroups, as many as the tasks asked for (up to the arena's end).
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *mesh_compute_pipeline);
            bind_program_state();
            cmdbuf.DispatchIndirect(task_buffers[2].buffer, task_buffers[2].offset);
            memory_barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_VERTEX_SHADER_BIT);
        };
        const bool built = IsBuilt();
        bool hoisted = false;
        if (hoist) {
            hoisted = scheduler.TryRecordBeforePass(
                [this, built, dispatch = std::move(dispatch)](vk::CommandBuffer cmdbuf) mutable {
                    if (!built) {
                        build->Wait(!worker_only_build);
                    }
                    dispatch(cmdbuf);
                });
            Scheduler::CountMeshHoist(hoisted);
        }
        if (!hoisted) {
            scheduler.RequestOutsideRenderPassOperationContext();
            if (!built) {
                scheduler.Record([this](vk::CommandBuffer) { build->Wait(!worker_only_build); });
            }
            // PERF-11b: the mesh emulation compute's GPU time (profile only).
            const u32 timer_slot =
                scheduler.TimerBeginWork(PassTimer::Kind::MeshCompute, key.Hash());
            scheduler.Record(std::move(dispatch));
            scheduler.TimerEndWork(timer_slot);
        }
    }
    // DUFOLIUM_DEFER_WFI_QUERY_SYNC: query copies still waiting for this pass's end must land
    // before a draw that binds what they write.
    if (scheduler.HasDeferredQuerySync() &&
        buffer_cache.GraphicsBindingsOverlap(scheduler.DeferredQuerySyncRanges())) {
        scheduler.ForceDeferredQuerySync(Scheduler::DeferredSyncForce::Draw);
    }
    scheduler.RequestRenderpass(texture_cache.GetFramebuffer());
    if (writes_storage) {
        scheduler.NoteRenderPassStores();
    }
    if (!IsBuilt() && !(libraries && FastLinked())) {
        // Wait for the pipeline to be built
        const u32 target_width = regs.rt[0].width;
        const u32 target_height = regs.rt[0].height;
        const bool wait_fast = libraries && fast_build.has_value();
        scheduler.Record([this, target_width, target_height, wait_fast](vk::CommandBuffer) {
            const auto begin = std::chrono::steady_clock::now();
            if (wait_fast) {
                fast_build->Wait(false);
            }
            if (!wait_fast || !FastLinked()) {
                build->Wait(!worker_only_build);
            }
            const auto held = std::chrono::steady_clock::now() - begin;
            const auto held_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(held).count();
            hold_time_ns.fetch_add(held_ns, std::memory_order::relaxed);
            hold_time_total_ns.fetch_add(held_ns, std::memory_order::relaxed);
            static std::atomic<u32> logged{};
            if (held > std::chrono::milliseconds{100} &&
                logged.fetch_add(1, std::memory_order::relaxed) < 500) {
                LOG_INFO(Render_Vulkan,
                         "Draw held {:.1f} ms for pipeline {:016x} (target {}x{}, mesh {})",
                         std::chrono::duration<double, std::milli>(held).count(), key.Hash(),
                         target_width, target_height, mesh_emulation.has_value());
            }
        });
    }
    const bool is_rescaling{texture_cache.IsRescaling()};
    const bool update_rescaling{scheduler.UpdateRescaling(is_rescaling, IsMeshPipeline())};
    // A fast-linked pipeline still bound is replaced as soon as the optimized one is built.
    const bool bind_pipeline{scheduler.UpdateGraphicsPipeline(this) ||
                             (libraries && fast_bound.load(std::memory_order_relaxed) &&
                              IsBuilt())};
    const bool bind_descriptor_buffer{
        set_layout_handle != VK_NULL_HANDLE && uses_descriptor_buffer &&
        scheduler.UpdateDescriptorBufferChunk(descriptor_buffer_chunk)};

    // Log graphics pipeline binding
    if (bind_pipeline && GPU::Logging::IsActive() &&
        Settings::values.gpu_log_vulkan_calls.GetValue()) {
        const std::string pipeline_info = fmt::format("hash={:#016x}", key.Hash());
        GPU::Logging::GPULogger::GetInstance().LogPipelineBind(false, pipeline_info);
    }

    bool update_descriptors = true;
    // Push descriptors persist like bound sets until overwritten or disturbed. A pipeline
    // rebind also covers new command buffers and helpers that invalidate scheduler state.
    if ((set_layout_handle != VK_NULL_HANDLE || split_stages) && !uses_descriptor_buffer) {
        const auto* const entries = static_cast<const DescriptorUpdateEntry*>(descriptor_data);
        update_descriptors =
            bind_pipeline || last_descriptor_payload.size() != num_descriptor_entries ||
            std::memcmp(last_descriptor_payload.data(), entries,
                        num_descriptor_entries * sizeof(DescriptorUpdateEntry)) != 0;
        if (update_descriptors) {
            last_descriptor_payload.assign(entries, entries + num_descriptor_entries);
        }
    }
    scheduler.Record([this, descriptor_data, bind_pipeline, update_descriptors,
                      mesh_set = mesh_set_slot,
                      descriptor_buffer_offset, descriptor_buffer_chunk, bind_descriptor_buffer,
                      rescaling_data = rescaling.Data(), is_rescaling, update_rescaling,
                      push_rescaling = uses_rescaling_uniform,
                      uses_render_area = render_area.uses_render_area,
                      render_area_data = render_area.words](vk::CommandBuffer cmdbuf) {
        if (bind_descriptor_buffer) {
            const VkDescriptorBufferBindingInfoEXT binding_info{
                descriptor_buffer_ring.BindingInfo(descriptor_buffer_chunk)};
            cmdbuf.BindDescriptorBuffersEXT(binding_info);
        }
        if (bind_pipeline && libraries) {
            const VkPipeline handle = BoundHandle();
            scheduler.SetGraphicsPipelineMissing(handle == VK_NULL_HANDLE);
            if (handle == VK_NULL_HANDLE) {
                return;
            }
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, handle);
        } else if (bind_pipeline) {
            scheduler.SetGraphicsPipelineMissing(!pipeline || build->Failed());
            if (!pipeline || build->Failed()) {
                return;
            }
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, *pipeline);
        }
        const VkShaderStageFlags push_stages =
            mesh_emulation ? VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT
            : IsMeshPipeline()
                ? VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_TASK_BIT_EXT |
                      VK_SHADER_STAGE_MESH_BIT_EXT
                : VK_SHADER_STAGE_ALL_GRAPHICS;
        // No stage reads the scaling mask: skip the push. Each push also makes the driver
        // re-emit constant state on the next draw (Turnip dirties all shader constants). Pipelines
        // that do read it push their own values on every draw, so nothing goes stale.
        if (push_rescaling || mesh_emulation) {
            cmdbuf.PushConstants(layout_handle, push_stages, RESCALING_LAYOUT_WORDS_OFFSET,
                                 sizeof(rescaling_data), rescaling_data.data());
        }
        if (update_rescaling || mesh_emulation) {
            const f32 config_down_factor{Settings::values.resolution_info.down_factor};
            const f32 scale_down_factor{is_rescaling ? config_down_factor : 1.0f};
            cmdbuf.PushConstants(layout_handle, push_stages,
                                 RESCALING_LAYOUT_DOWN_FACTOR_OFFSET, sizeof(scale_down_factor),
                                 &scale_down_factor);
        }
        if (uses_render_area) {
            cmdbuf.PushConstants(layout_handle, push_stages, RENDERAREA_LAYOUT_OFFSET,
                                 sizeof(render_area_data), &render_area_data);
        }
        if (split_stages) {
            if (!update_descriptors) {
                return;
            }
            const vk::Device& dev{device.GetLogical()};
            scheduler.SetGraphicsDescriptorSetMissing(false);
            SplitLayouts& split{*split_layouts};
            for (u32 set = 0; set < split.set_layouts.size(); ++set) {
                if (!split.set_layouts[set]) {
                    continue;
                }
                const VkDescriptorSet descriptor_set{split.allocators[set].Commit()};
                if (descriptor_set == VK_NULL_HANDLE) {
                    scheduler.SetGraphicsDescriptorSetMissing(true);
                    return;
                }
                const void* const data =
                    static_cast<const u8*>(descriptor_data) + (set == 0 ? 0 : fragment_update_offset);
                dev.UpdateDescriptorSet(descriptor_set, *split.update_templates[set], data);
                cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout_handle, set,
                                          descriptor_set, nullptr);
            }
            return;
        }
        if (set_layout_handle == VK_NULL_HANDLE) {
            return;
        }
        if (mesh_emulation) {
            // The set the emulation's dispatch committed (see above).
            const VkDescriptorSet set = mesh_set ? *mesh_set : mesh_descriptor_set;
            if (set) {
                cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout_handle, 0,
                                          set, nullptr);
            }
            return;
        }
        if (uses_descriptor_buffer) {
            scheduler.SetGraphicsDescriptorSetMissing(false);
            const u32 buffer_index{};
            cmdbuf.SetDescriptorBufferOffsetsEXT(VK_PIPELINE_BIND_POINT_GRAPHICS, layout_handle,
                                                 0, buffer_index, descriptor_buffer_offset);
        } else if (uses_push_descriptor) {
            scheduler.SetGraphicsDescriptorSetMissing(false);
            if (update_descriptors) {
                cmdbuf.PushDescriptorSetWithTemplateKHR(template_handle, layout_handle,
                                                        0, descriptor_data);
            }
        } else if (update_descriptors) {
            const VkDescriptorSet descriptor_set{descriptor_allocator.Commit()};
            scheduler.SetGraphicsDescriptorSetMissing(descriptor_set == VK_NULL_HANDLE);
            if (descriptor_set == VK_NULL_HANDLE) {
                return;
            }
            const vk::Device& dev{device.GetLogical()};
            dev.UpdateDescriptorSet(descriptor_set, template_handle, descriptor_data);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout_handle, 0,
                                      descriptor_set, nullptr);
        }
    });
    return true;
}

int AlphaToCoverageSingleSampleMode() {
    static const int mode = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_A2C_1X");
        const int parsed = value == nullptr ? 0 : value[0] == '1' ? 1 : value[0] == '2' ? 2 : 0;
        if (parsed != 0) {
            LOG_INFO(Render_Vulkan, "Single-sample alpha-to-coverage {} (PERF-60, a test)",
                     parsed == 1 ? "off" : "off, dithered in the fragment shader");
        }
        return parsed;
    }();
    return mode;
}

void GraphicsPipeline::MakePipeline(VkRenderPass render_pass,
                                    const std::array<vk::ShaderModule, NUM_STAGES>& modules,
                                    LibraryInputs* libraries_in) {
    if (IsMeshPipeline() && !device.IsExtMeshShaderSupported() && !mesh_emulation) {
        return;
    }
    if (mesh_emulation) {
        // The mesh program (stage 0, or mesh_stage after a task program in stage 0) is built as
        // a compute shader, and so is the task program; the draw uses the vertex shader that
        // reads the mesh program's output.
        // Votes, ballots and shuffles span the guest's 32-thread warp, which a driver may split
        // in compute shaders too (RDNA runs them wave64).
        const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT compute_subgroup_size_ci{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT,
            .pNext = nullptr,
            .requiredSubgroupSize = GuestWarpSize,
        };
        const auto make_compute = [&](VkShaderModule module, VkPipelineLayout layout,
                                      const Shader::Info* info, const char* kind) {
            const bool uses_warp_ops{info && (info->uses_subgroup_vote ||
                                              info->uses_subgroup_invocation_id ||
                                              info->uses_subgroup_shuffles ||
                                              info->uses_subgroup_mask ||
                                              info->uses_quad_shuffles || info->uses_fswzadd)};
            const bool force_warp_size{uses_warp_ops && device.IsExtSubgroupSizeControlSupported() &&
                                       device.IsGuestWarpSizeSupported(VK_SHADER_STAGE_COMPUTE_BIT)};
            // DUFOLIUM_PIN_SUBGROUP: the depth prepass and colour pass of emulated mesh programs
            // run at one fixed width where the guest's can't be forced.
            const bool pin_size{!force_warp_size && uses_warp_ops &&
                                device.PinnedSubgroupSize(VK_SHADER_STAGE_COMPUTE_BIT) != 0};
            const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT compute_pinned_ci{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT,
                .pNext = nullptr,
                .requiredSubgroupSize = device.PinnedSubgroupSize(VK_SHADER_STAGE_COMPUTE_BIT),
            };
            const bool unoptimized = false;
            auto driver_ticket = GetDriverBuildGate().Enter(kind, key.Hash(), key.unique_hashes);
            const auto trace_begin = std::chrono::steady_clock::now();
            TracePipelineBuild("BEGIN", kind, key.Hash(), key.unique_hashes, unoptimized,
                               driver_ticket.Seen());
            if (vk::g_kgsl_driver_work) [[unlikely]] {
                vk::SetKgslCallContext(kind, key.Hash(), info != nullptr && info->uses_local_memory);
            }
            // DUFOLIUM_TEST_PVTMEM_REMAKE: this create's place in the sequence, and the GPU
            // memory around it until the cache rebase (the window is settled by then).
            const bool pvtmem_probe =
                PvtmemRemakeCap() != 0 && !pvtmem_rebased.load(std::memory_order_relaxed);
            const u64 pvtmem_create =
                pvtmem_probe ? pvtmem_creates.fetch_add(1, std::memory_order_relaxed) : 0;
            const std::optional<u64> pvtmem_kgsl_before =
                pvtmem_probe ? Common::GetProcessKgslBytes() : std::nullopt;
            if (pvtmem_probe && pvtmem_seq == ~u64{0}) {
                pvtmem_seq = pvtmem_create;
            }
            auto cache_hold = HoldMainPipelineCache();
            auto pipeline = device.GetLogical().CreateComputePipeline(
                VkComputePipelineCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .stage{
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        .pNext = force_warp_size ? &compute_subgroup_size_ci
                                 : pin_size      ? &compute_pinned_ci
                                                 : nullptr,
                        .flags = 0,
                        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                        .module = module,
                        .pName = "main",
                        .pSpecializationInfo = nullptr,
                    },
                    .layout = layout,
                    .basePipelineHandle = nullptr,
                    .basePipelineIndex = 0,
                },
                *pipeline_cache);
            if (cache_hold) {
                cache_hold.unlock();
            }
            if (pvtmem_kgsl_before) [[unlikely]] {
                const std::optional<u64> after = Common::GetProcessKgslBytes();
                if (after && *after >= *pvtmem_kgsl_before + PvtmemGrowthFloor) {
                    const u64 grown = *after - *pvtmem_kgsl_before;
                    // Creates begun while this one ran end the window too: they may have taken
                    // either size.
                    const u64 end = pvtmem_creates.load(std::memory_order_relaxed);
                    u64 first = pvtmem_first.load(std::memory_order_relaxed);
                    while (pvtmem_create < first &&
                           !pvtmem_first.compare_exchange_weak(first, pvtmem_create,
                                                               std::memory_order_relaxed)) {
                    }
                    u64 last = pvtmem_last_end.load(std::memory_order_relaxed);
                    while (end > last && !pvtmem_last_end.compare_exchange_weak(
                                             last, end, std::memory_order_relaxed)) {
                    }
                    pvtmem_grown_bytes.fetch_add(grown, std::memory_order_relaxed);
                    const u32 growth = pvtmem_growths.fetch_add(1, std::memory_order_acq_rel) + 1;
                    if (growth <= 8) {
                        LOG_INFO(Render_Vulkan,
                                 "Private-memory remake: growth {} at {} create {} ({:016x}): "
                                 "GPU memory +{} MiB",
                                 growth, kind, pvtmem_create, key.Hash(), grown >> 20);
                    }
                }
            }
            const bool seen = driver_ticket.Seen();
            driver_ticket.Reset(true);
            TracePipelineBuild("END", kind, key.Hash(), key.unique_hashes, unoptimized,
                               seen,
                               std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - trace_begin)
                                   .count());
            return pipeline;
        };
        mesh_vertex_module = BuildShader(device, mesh_emulation->vertex_spirv);
        mesh_compute_pipeline = make_compute(*spv_modules[mesh_emulation->mesh_stage],
                                             layout_handle,
                                             &stage_infos[mesh_emulation->mesh_stage], "mesh");
        if (mesh_emulation->has_task) {
            task_compute_pipeline =
                make_compute(*spv_modules[0], layout_handle, &stage_infos[0], "task");
            std::call_once(distribution->built, [&] {
                distribution->module = BuildShader(device, mesh_emulation->distribution_spirv);
                distribution->pipeline =
                    make_compute(*distribution->module, *distribution->layout, nullptr,
                                 "distribution");
                distribution->ready.store(true, std::memory_order_release);
            });
        }
    }
    FixedPipelineState::DynamicState dynamic{};
    if (!key.state.extended_dynamic_state) {
        dynamic = key.state.dynamic_state;
    } else {
        dynamic.raw1 = key.state.dynamic_state.raw1;
    }
    static_vector<VkVertexInputBindingDescription, 32> vertex_bindings;
    static_vector<VkVertexInputBindingDivisorDescriptionEXT, 32> vertex_binding_divisors;
    static_vector<VkVertexInputAttributeDescription, 32> vertex_attributes;
    if (!key.state.dynamic_vertex_input) {
        const size_t num_vertex_arrays = (std::min)(
            Maxwell::NumVertexArrays, static_cast<size_t>(device.GetMaxVertexInputBindings()));
        for (size_t index = 0; index < num_vertex_arrays; ++index) {
            const bool instanced = key.state.binding_divisors[index] != 0;
            const auto rate =
                instanced ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
            vertex_bindings.push_back({
                .binding = static_cast<u32>(index),
                .stride = key.state.vertex_strides[index],
                .inputRate = rate,
            });
            if (instanced) {
                vertex_binding_divisors.push_back({
                    .binding = static_cast<u32>(index),
                    .divisor = key.state.binding_divisors[index],
                });
            }
        }
        for (size_t index = 0; index < key.state.attributes.size(); ++index) {
            const auto& attribute = key.state.attributes[index];
            if (!attribute.enabled || !stage_infos[0].loads.Generic(index)) {
                continue;
            }
            vertex_attributes.push_back({
                .location = static_cast<u32>(index),
                .binding = attribute.buffer,
                .format = MaxwellToVK::VertexFormat(device, attribute.Type(), attribute.Size()),
                .offset = attribute.offset,
            });
        }
    }
    ASSERT(vertex_attributes.size() <= device.GetMaxVertexInputAttributes());

    VkPipelineVertexInputStateCreateInfo vertex_input_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .vertexBindingDescriptionCount = static_cast<u32>(vertex_bindings.size()),
        .pVertexBindingDescriptions = vertex_bindings.data(),
        .vertexAttributeDescriptionCount = static_cast<u32>(vertex_attributes.size()),
        .pVertexAttributeDescriptions = vertex_attributes.data(),
    };
    const VkPipelineVertexInputDivisorStateCreateInfoEXT input_divisor_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .vertexBindingDivisorCount = static_cast<u32>(vertex_binding_divisors.size()),
        .pVertexBindingDivisors = vertex_binding_divisors.data(),
    };
    if (!vertex_binding_divisors.empty()) {
        vertex_input_ci.pNext = &input_divisor_ci;
    }
    const bool has_tess_stages = modules[1] || modules[2];
    auto input_assembly_topology = MaxwellToVK::PrimitiveTopology(device, key.state.topology);
    if (input_assembly_topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST) {
        if (!has_tess_stages) {
            LOG_WARNING(Render_Vulkan, "Patch topology used without tessellation, using points");
            input_assembly_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        }
    } else {
        if (has_tess_stages) {
            // The Vulkan spec requires patch list IA topology be used with tessellation
            // shader stages. Forcing it fixes a crash on some drivers
            LOG_WARNING(Render_Vulkan,
                        "Patch topology not used with tessellation, using patch list");
            input_assembly_topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        }
    }
    const VkPipelineInputAssemblyStateCreateInfo input_assembly_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .topology = input_assembly_topology,
        .primitiveRestartEnable =
        // MoltenVK/Metal always has primitive restart enabled and cannot disable it
        device.IsMoltenVK() ? VK_TRUE :
        (dynamic.primitive_restart_enable != 0 &&
                ((input_assembly_topology != VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
                  device.IsTopologyListPrimitiveRestartSupported()) ||
                 SupportsPrimitiveRestart(input_assembly_topology) ||
                 (input_assembly_topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
                  device.IsPatchListPrimitiveRestartSupported()))
            ? VK_TRUE
            : VK_FALSE),
    };
    const VkPipelineTessellationStateCreateInfo tessellation_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .patchControlPoints = std::min(key.state.patch_control_points_minus_one.Value() + 1,
                                       device.GetMaxTessellationPatchSize()),
    };
    std::array<VkViewportSwizzleNV, Maxwell::NumViewports> swizzles;
    std::ranges::transform(key.state.viewport_swizzles, swizzles.begin(), UnpackViewportSwizzle);
    VkPipelineViewportSwizzleStateCreateInfoNV swizzle_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_SWIZZLE_STATE_CREATE_INFO_NV,
        .pNext = nullptr,
        .flags = 0,
        .viewportCount = Maxwell::NumViewports,
        .pViewportSwizzles = swizzles.data(),
    };
    VkPipelineViewportDepthClipControlCreateInfoEXT ndc_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT,
        .pNext = nullptr,
        .negativeOneToOne = key.state.ndc_minus_one_to_one.Value() != 0 ? VK_TRUE : VK_FALSE,
    };
    const u32 num_viewports = std::min<u32>(device.GetMaxViewports(), Maxwell::NumViewports);
    VkPipelineViewportStateCreateInfo viewport_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .viewportCount = num_viewports,
        .pViewports = nullptr,
        .scissorCount = num_viewports,
        .pScissors = nullptr,
    };
    if (device.IsNvViewportSwizzleSupported()) {
        swizzle_ci.pNext = std::exchange(viewport_ci.pNext, &swizzle_ci);
    }
    if (device.IsExtDepthClipControlSupported()) {
        ndc_info.pNext = std::exchange(viewport_ci.pNext, &ndc_info);
    }
    VkPipelineRasterizationStateCreateInfo rasterization_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .depthClampEnable =
        static_cast<VkBool32>(dynamic.depth_clamp_disabled == 0 ? VK_TRUE : VK_FALSE),
        .rasterizerDiscardEnable =
        static_cast<VkBool32>(dynamic.rasterize_enable == 0 ? VK_TRUE : VK_FALSE),
        .polygonMode =
        MaxwellToVK::PolygonMode(FixedPipelineState::UnpackPolygonMode(key.state.polygon_mode)),
        .cullMode = static_cast<VkCullModeFlags>(
            dynamic.cull_enable ? MaxwellToVK::CullFace(dynamic.CullFace()) : VK_CULL_MODE_NONE),
        .frontFace = MaxwellToVK::FrontFace(dynamic.FrontFace()),
        .depthBiasEnable = (dynamic.depth_bias_enable != 0 ? VK_TRUE : VK_FALSE),
        .depthBiasConstantFactor = 0.0f,
        .depthBiasClamp = 0.0f,
        .depthBiasSlopeFactor = 0.0f,
        .lineWidth = 1.0f,
        // TODO(alekpop): Transfer from regs
    };
    const bool smooth_lines_supported =
        device.IsExtLineRasterizationSupported() && device.SupportsSmoothLines();
    const bool stippled_lines_supported =
        device.IsExtLineRasterizationSupported() && device.SupportsStippledRectangularLines();
    VkPipelineRasterizationLineStateCreateInfoEXT line_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .lineRasterizationMode = key.state.smooth_lines != 0 && smooth_lines_supported
                                     ? VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT
                                     : VK_LINE_RASTERIZATION_MODE_RECTANGULAR_EXT,
        .stippledLineEnable =
            (dynamic.line_stipple_enable && stippled_lines_supported) ? VK_TRUE : VK_FALSE,
        .lineStippleFactor = key.state.line_stipple_factor,
        .lineStipplePattern = static_cast<uint16_t>(key.state.line_stipple_pattern),
    };
    VkPipelineRasterizationConservativeStateCreateInfoEXT conservative_raster{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .flags = 0,
        .conservativeRasterizationMode = key.state.conservative_raster_enable != 0
                                             ? VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT
                                             : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT,
        .extraPrimitiveOverestimationSize = 0.0f,
    };
    const bool supports_provoking_first_mode = device.SupportsProvokingVertexFirstMode();
    const bool supports_provoking_last_mode = device.SupportsProvokingVertexLastMode();
    const bool requested_provoking_last_mode = key.state.provoking_vertex_last != 0;
    const VkProvokingVertexModeEXT provoking_vertex_mode =
        requested_provoking_last_mode
            ? (supports_provoking_last_mode ? VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
                                            : VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT)
            : (supports_provoking_first_mode ? VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT
                                             : VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .provokingVertexMode = provoking_vertex_mode,
    };

    if (IsLine(input_assembly_topology) && device.IsExtLineRasterizationSupported()) {
        line_state.pNext = std::exchange(rasterization_ci.pNext, &line_state);
    }
    if (device.IsExtConservativeRasterizationSupported()) {
        conservative_raster.pNext = std::exchange(rasterization_ci.pNext, &conservative_raster);
    }
    if (device.IsExtProvokingVertexSupported()) {
        provoking_vertex.pNext = std::exchange(rasterization_ci.pNext, &provoking_vertex);
    }

    const bool supports_alpha_output = fragment_has_color0_output;
    if (key.state.alpha_to_coverage_enabled != 0) {
        // PERF-60: which pipelines ask for alpha-to-coverage, at what sample count (first 64).
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 64) {
            LOG_INFO(Render_Vulkan,
                     "Alpha-to-coverage pipeline vs={:016x} fs={:016x} msaa_mode={} color0={} "
                     "alpha_test={} replaced={}",
                     key.unique_hashes[1], key.unique_hashes[5],
                     static_cast<u32>(key.state.msaa_mode.Value()), fragment_has_color0_output,
                     static_cast<u32>(key.state.alpha_test_func.Value()),
                     ReplacesAlphaToCoverage(key));
        }
    }
    const bool alpha_to_one_supported = device.SupportsAlphaToOne();
    const VkPipelineMultisampleStateCreateInfo multisample_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .rasterizationSamples = MaxwellToVK::MsaaMode(key.state.msaa_mode),
        .sampleShadingEnable = Settings::values.sample_shading.GetValue() > 0 ? VK_TRUE : VK_FALSE,
        .minSampleShading = f32(Settings::values.sample_shading.GetValue()) / 100.0f,
        .pSampleMask = nullptr,
        .alphaToCoverageEnable = supports_alpha_output &&
                                         key.state.alpha_to_coverage_enabled != 0 &&
                                         !ReplacesAlphaToCoverage(key)
                                     ? VK_TRUE
                                     : VK_FALSE,
        .alphaToOneEnable = supports_alpha_output && alpha_to_one_supported &&
                           key.state.alpha_to_one_enabled != 0 ? VK_TRUE : VK_FALSE,
    };
    const VkPipelineDepthStencilStateCreateInfo depth_stencil_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .depthTestEnable = dynamic.depth_test_enable,
        .depthWriteEnable = dynamic.depth_write_enable,
        .depthCompareOp = dynamic.depth_test_enable
                              ? MaxwellToVK::ComparisonOp(dynamic.DepthTestFunc())
                              : VK_COMPARE_OP_ALWAYS,
        .depthBoundsTestEnable = dynamic.depth_bounds_enable && device.IsDepthBoundsSupported(),
        .stencilTestEnable = dynamic.stencil_enable,
        .front = GetStencilFaceState(dynamic.front),
        .back = GetStencilFaceState(dynamic.back),
        .minDepthBounds = f32(key.state.depth_bounds_min),
        .maxDepthBounds = f32(key.state.depth_bounds_max),
    };
    if (dynamic.depth_bounds_enable && !device.IsDepthBoundsSupported()) {
        LOG_WARNING(Render_Vulkan, "Depth bounds is enabled but not supported");
    }
    static_vector<VkPipelineColorBlendAttachmentState, Maxwell::NumRenderTargets> cb_attachments;
    const size_t num_attachments{NumAttachments(key.state)};
    for (size_t index = 0; index < num_attachments; ++index) {
        static constexpr std::array mask_table{
            VK_COLOR_COMPONENT_R_BIT,
            VK_COLOR_COMPONENT_G_BIT,
            VK_COLOR_COMPONENT_B_BIT,
            VK_COLOR_COMPONENT_A_BIT,
        };
        const auto& blend{key.state.attachments[index]};
        const std::array mask{blend.Mask()};
        VkColorComponentFlags write_mask{};
        for (size_t i = 0; i < mask_table.size(); ++i) {
            write_mask |= mask[i] ? mask_table[i] : 0;
        }
        write_mask &= ColorOutputMask(index);
        cb_attachments.push_back({
            .blendEnable = blend.enable != 0,
            .srcColorBlendFactor = MaxwellToVK::BlendFactor(blend.SourceRGBFactor()),
            .dstColorBlendFactor = MaxwellToVK::BlendFactor(blend.DestRGBFactor()),
            .colorBlendOp = MaxwellToVK::BlendEquation(blend.EquationRGB()),
            .srcAlphaBlendFactor = MaxwellToVK::BlendFactor(blend.SourceAlphaFactor()),
            .dstAlphaBlendFactor = MaxwellToVK::BlendFactor(blend.DestAlphaFactor()),
            .alphaBlendOp = MaxwellToVK::BlendEquation(blend.EquationAlpha()),
            .colorWriteMask = write_mask,
        });
    }
    const VkPipelineColorBlendStateCreateInfo color_blend_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .logicOpEnable = dynamic.logic_op_enable != 0,
        .logicOp = static_cast<VkLogicOp>(dynamic.logic_op.Value()),
        .attachmentCount = static_cast<u32>(cb_attachments.size()),
        .pAttachments = cb_attachments.data(),
        .blendConstants = {}
    };
    static_vector<VkDynamicState, 34> dynamic_states{
        VK_DYNAMIC_STATE_VIEWPORT,           VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS,         VK_DYNAMIC_STATE_BLEND_CONSTANTS,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS,       VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_LINE_WIDTH,
    };
    if (key.state.extended_dynamic_state) {
        static constexpr std::array extended{
            VK_DYNAMIC_STATE_CULL_MODE_EXT,
            VK_DYNAMIC_STATE_FRONT_FACE_EXT,
            VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE_EXT,
            VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE_EXT,
            VK_DYNAMIC_STATE_DEPTH_COMPARE_OP_EXT,
            VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE_EXT,
            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE_EXT,
            VK_DYNAMIC_STATE_STENCIL_OP_EXT,
            VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY_EXT,
        };
        dynamic_states.insert(dynamic_states.end(), extended.begin(), extended.end());

        // VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT
        if (!key.state.dynamic_vertex_input) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT);
        }
    }

    // VK_DYNAMIC_STATE_VERTEX_INPUT_EXT
    if (key.state.dynamic_vertex_input) {
        dynamic_states.push_back(VK_DYNAMIC_STATE_VERTEX_INPUT_EXT);
    }

    // EDS2 - Core (3 states)
    if (key.state.extended_dynamic_state_2) {
        static constexpr std::array extended2{
            VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE_EXT,
            VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE_EXT,
            VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE_EXT,
        };
        dynamic_states.insert(dynamic_states.end(), extended2.begin(), extended2.end());
    }

    // EDS2 - LogicOp (granular)
    if (key.state.extended_dynamic_state_2_logic_op) {
        dynamic_states.push_back(VK_DYNAMIC_STATE_LOGIC_OP_EXT);
    }

    // EDS3 - Blending (composite: 3 states)
    if (key.state.extended_dynamic_state_3_blend) {
        static constexpr std::array extended3{
            VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
            VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
            VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
        };
        dynamic_states.insert(dynamic_states.end(), extended3.begin(), extended3.end());
    }

    // VK_EXT_color_write_enable fallback for fully on/off render targets when EDS3 blending is not available.
    if (!key.state.extended_dynamic_state_3_blend && key.state.color_write_enable_dynamic) {
        dynamic_states.push_back(VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT);
    }

    // EDS3 - Enables (composite: per-feature)
    if (key.state.extended_dynamic_state_3_enables) {
        if (device.SupportsDynamicState3DepthClampEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3LogicOpEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3LineRasterizationMode()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_LINE_RASTERIZATION_MODE_EXT);
        }
        if (device.SupportsDynamicState3ConservativeRasterizationMode()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT);
        }
        if (device.SupportsDynamicState3LineStippleEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3AlphaToCoverageEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT);
        }
        if (device.SupportsDynamicState3AlphaToOneEnable()) {
            dynamic_states.push_back(VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT);
        }
    }

    const bool is_mesh{IsMeshPipeline()};
    if (is_mesh) {
        // Mesh pipelines have no vertex input or input assembly.
        dynamic_states.erase(std::remove_if(dynamic_states.begin(), dynamic_states.end(),
                                            [](VkDynamicState state) {
                                                return state == VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY_EXT ||
                                                       state == VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE_EXT ||
                                                       state == VK_DYNAMIC_STATE_VERTEX_INPUT_EXT ||
                                                       state == VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT ||
                                                       state == VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT;
                                            }),
                             dynamic_states.end());
    }
    const VkPipelineDynamicStateCreateInfo dynamic_state_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .dynamicStateCount = static_cast<u32>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data(),
    };
    const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup_size_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .requiredSubgroupSize = GuestWarpSize,
    };
    const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT pinned_size_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT,
        .pNext = nullptr,
        .requiredSubgroupSize = device.PinnedSubgroupSize(VK_SHADER_STAGE_ALL),
    };
    static_vector<VkPipelineShaderStageCreateInfo, 5> shader_stages;
    for (size_t stage = 0; stage < Maxwell::MaxShaderStage; ++stage) {
        if (libraries_in ? libraries_in->hashes[stage] == 0 : !modules[stage]) {
            continue;
        }
        if (mesh_emulation && mesh_emulation->has_task && stage == mesh_emulation->mesh_stage) {
            continue; // the mesh program runs as a compute shader
        }
        const Shader::Info& info{stage_infos[stage]};
        // Mesh emulation: stage 0 is the vertex shader reading the compute pass's output.
        const bool emulated_vertex{mesh_emulation && stage == 0};
        const VkShaderStageFlagBits stage_flag{
            emulated_vertex
                ? VK_SHADER_STAGE_VERTEX_BIT
                : StageFlag(info, MaxwellToVK::ShaderStage(Shader::StageFromIndex(stage)))};
        // Votes, ballots and shuffles span the guest's 32-thread warp. A driver free to pick a
        // narrower subgroup (Intel runs mesh shaders SIMD16) splits the warp and breaks them.
        const bool uses_warp_ops = info.uses_subgroup_vote || info.uses_subgroup_invocation_id ||
                                   info.uses_subgroup_shuffles || info.uses_subgroup_mask;
        const bool force_warp_size = !emulated_vertex && uses_warp_ops && device.IsExtSubgroupSizeControlSupported() &&
                                     device.IsGuestWarpSizeSupported(stage_flag);
        // DUFOLIUM_PIN_SUBGROUP: one fixed width where the guest's can't be forced.
        const bool pin_size = !force_warp_size && !emulated_vertex && uses_warp_ops &&
                              device.PinnedSubgroupSize(stage_flag) != 0;
        shader_stages.emplace_back(VkPipelineShaderStageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = force_warp_size ? &subgroup_size_ci
                     : pin_size      ? &pinned_size_ci
                                     : nullptr,
            .flags = 0,
            .stage = stage_flag,
            .module = emulated_vertex ? *mesh_vertex_module : *modules[stage],
            .pName = "main",
            .pSpecializationInfo = nullptr,
        });
    }
    // Mesh emulation draws a plain point, line or triangle list without vertex attributes.
    const VkPipelineVertexInputStateCreateInfo emulation_vertex_input{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .vertexBindingDescriptionCount = 0,
        .pVertexBindingDescriptions = nullptr,
        .vertexAttributeDescriptionCount = 0,
        .pVertexAttributeDescriptions = nullptr,
    };
    const u32 emulation_corners{mesh_emulation ? mesh_emulation->primitive_vertices : 3U};
    const VkPipelineInputAssemblyStateCreateInfo emulation_input_assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .topology = emulation_corners == 1   ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                    : emulation_corners == 2 ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                             : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        .primitiveRestartEnable = VK_FALSE,
    };
    VkPipelineCreateFlags flags{};
    const bool pipeline_ir_requested = PipelineIrMatch(CensusHash(), ShaderHashes()).has_value();
    if (device.IsKhrPipelineExecutablePropertiesEnabled() &&
        (Settings::values.renderer_debug.GetValue() || PipelineStatsLogEnabled() ||
         pipeline_ir_requested)) {
        flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
        if (pipeline_ir_requested) {
            flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
        }
    }
    if (uses_descriptor_buffer) {
        flags |= VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    }

    if (libraries_in) {
        const auto find_stage = [&](VkShaderStageFlagBits flag) {
            const auto it =
                std::ranges::find(shader_stages, flag, &VkPipelineShaderStageCreateInfo::stage);
            return it != shader_stages.end() ? &*it : nullptr;
        };
        LibraryState state{
            .flags = flags & VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
            .render_pass = render_pass,
            .library_layout =
                split_stages
                    ? VkPipelineLayout{}
                    : libraries->Layout(
                          layout_hash,
                          [&] {
                              const DescriptorLayoutBuilder builder{
                                  MakeBuilder(device, *stage_infos.Full())};
                              vk::DescriptorSetLayout set_layout =
                                  builder.CreateDescriptorSetLayout(uses_push_descriptor,
                                                                    uses_descriptor_buffer);
                              vk::PipelineLayout layout = builder.CreatePipelineLayout(
                                  *set_layout);
                              return std::make_pair(std::move(set_layout), std::move(layout));
                          }),
            .pipeline_layout = layout_handle,
            .layout_hash = layout_hash,
            .stage_hashes = libraries_in->hashes,
            .bindings = {vertex_bindings.data(), vertex_bindings.size()},
            .divisors = {vertex_binding_divisors.data(), vertex_binding_divisors.size()},
            .attributes = {vertex_attributes.data(), vertex_attributes.size()},
            .vertex_input = &vertex_input_ci,
            .input_assembly = &input_assembly_ci,
            .viewport = &viewport_ci,
            .swizzles = device.IsNvViewportSwizzleSupported()
                            ? std::span<const VkViewportSwizzleNV>{swizzles}
                            : std::span<const VkViewportSwizzleNV>{},
            .depth_clip = device.IsExtDepthClipControlSupported() ? &ndc_info : nullptr,
            .rasterization = &rasterization_ci,
            .line = IsLine(input_assembly_topology) && device.IsExtLineRasterizationSupported()
                        ? &line_state
                        : nullptr,
            .conservative =
                device.IsExtConservativeRasterizationSupported() ? &conservative_raster : nullptr,
            .provoking = device.IsExtProvokingVertexSupported() ? &provoking_vertex : nullptr,
            .multisample = &multisample_ci,
            .depth_stencil = &depth_stencil_ci,
            .color_blend = &color_blend_ci,
            .dynamic_states = {dynamic_states.data(), dynamic_states.size()},
            .vertex_stage = find_stage(VK_SHADER_STAGE_VERTEX_BIT),
            .fragment_stage = find_stage(VK_SHADER_STAGE_FRAGMENT_BIT),
            .vertex_code = libraries_in->code[0],
            .fragment_code = libraries_in->code[NUM_STAGES - 1],
        };
        if (state.vertex_stage == nullptr) {
            return;
        }
        if (split_stages) {
            state.split = true;
            state.stage_library_layouts = {StageLibraryLayout(0), StageLibraryLayout(1)};
            state.stage_layout_hashes = stage_layout_hashes;
            state.native_keys = {vertex_native_key, fragment_native_key};
            // A boot build's stage libraries aren't draws.
            state.file_stages =
                split_build == SplitBuild::Boot ? nullptr : libraries->GetFileStages();
        }
        std::array<u64, 4> linked_keys{};
        fast_pipeline = LinkFromLibraries(device, *libraries, state, libraries_in->link_only,
                                          &linked_keys);
        // DUFOLIUM_TEST_IDLE_PIPELINES_S: the libraries it linked from stay while it lives.
        if (fast_pipeline && IdlePipelineSeconds() != 0) {
            if (library_pins != 0) {
                libraries->Unpin(library_pin_keys, library_pins);
            }
            library_pin_keys = linked_keys;
            library_pins = libraries->Pin(library_pin_keys);
        }
        return;
    }

    const bool unoptimized = (flags & VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT) != 0;
    auto driver_ticket =
        GetDriverBuildGate().Enter("graphics", key.Hash(), key.unique_hashes);
    const auto trace_begin = std::chrono::steady_clock::now();
    TracePipelineBuild("BEGIN", "graphics", key.Hash(), key.unique_hashes, unoptimized,
                       driver_ticket.Seen());
    auto cache_hold = HoldMainPipelineCache();
    pipeline = device.GetLogical().CreateGraphicsPipeline({
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = flags,
        .stageCount = static_cast<u32>(shader_stages.size()),
        .pStages = shader_stages.data(),
        .pVertexInputState = mesh_emulation ? &emulation_vertex_input
                             : is_mesh      ? nullptr
                                            : &vertex_input_ci,
        .pInputAssemblyState = mesh_emulation ? &emulation_input_assembly
                               : is_mesh      ? nullptr
                                              : &input_assembly_ci,
        .pTessellationState = is_mesh ? nullptr : &tessellation_ci,
        .pViewportState = &viewport_ci,
        .pRasterizationState = &rasterization_ci,
        .pMultisampleState = &multisample_ci,
        .pDepthStencilState = &depth_stencil_ci,
        .pColorBlendState = &color_blend_ci,
        .pDynamicState = &dynamic_state_ci,
        .layout = layout_handle,
        .renderPass = render_pass,
        .subpass = 0,
        .basePipelineHandle = nullptr,
        .basePipelineIndex = 0,
    }, *pipeline_cache);
    if (cache_hold) {
        cache_hold.unlock();
    }
    const bool seen = driver_ticket.Seen();
    driver_ticket.Reset(true);
    TracePipelineBuild("END", "graphics", key.Hash(), key.unique_hashes, unoptimized,
                       seen,
                       std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - trace_begin)
                           .count());

    // Log graphics pipeline creation
    if (GPU::Logging::IsActive()) {
        const std::string pipeline_info = fmt::format(
            "GraphicsPipeline created: stages={}, attachments={}",
            shader_stages.size(),
            color_blend_ci.attachmentCount
        );
        GPU::Logging::GPULogger::GetInstance().LogPipelineStateChange(pipeline_info);
    }
}

void GraphicsPipeline::Validate() {
    size_t num_images{};
    for (const auto& info : stage_infos) {
        num_images += Shader::NumDescriptors(info.texture_buffer_descriptors);
        num_images += Shader::NumDescriptors(info.image_buffer_descriptors);
        num_images += Shader::NumDescriptors(info.texture_descriptors);
        num_images += Shader::NumDescriptors(info.image_descriptors);
    }
    ASSERT(num_images == num_image_elements);
}

} // namespace Vulkan
