// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-FileCopyrightText: 2026 Zortos, conongnang, Frizti and capy-ai
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <thread>
#include <algorithm>
#include "common/title_key.h"
#include "common/malloc_big_sites.h"
#include <unordered_map>
#include <array>
#include <map>
#include <string>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <memory>
#include <limits>
#include <cstdio>
#if defined(__ANDROID__) || defined(__GLIBC__)
#include <malloc.h>
#endif
#ifdef __unix__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <cstdlib>
#include <filesystem>
#include <tuple>
#include <set>
#include <span>
#include <cerrno>
#include <fstream>
#include <sstream>
#include <cctype>
#include <mutex>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "video_core/renderer_vulkan/renderer_vulkan.h"

#include "common/hang_report.h"
#include "common/thread.h"
#include "common/hot_switch.h"
#include "video_core/nx2_perf.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/frame_trace_switch.h"
#include "common/heap_sites.h"
#include "common/host_memory.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/exception.h"
#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/memory_holders_meter.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "video_core/control/channel_state.h"
#include "video_core/native_query_trace.h"
#include "video_core/native_indirect_reset.h"
#include "video_core/render_trace.h"
#include "video_core/indirect_reset.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/puller.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/framebuffer_clear_layers.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/submission_policy.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_query_cache.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/nx2_crumbs.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_image_watch.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_cache.h"
#include "video_core/texture_cache/host_memory_limit.h"
#include "video_core/texture_cache/texture_cache_base.h"
#include "video_core/textures/texture.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_debug_control.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/nx2_profile.h"
#include "common/nx2_atrace.h"
#include "video_core/nx2_pass_replay_sizing.h"
#include "video_core/nx2_render_hop_probe.h"
#include "video_core/nx2_thread_meters.h"
#include "video_core/renderer_vulkan/vk_test_gpu_burn.h"
#include "video_core/nx2_wait_reasons.h"

namespace Vulkan {

size_t ReadDriverPipelineCacheSizeForCensus();

using Maxwell = Tegra::Engines::Maxwell3D::Regs;
using VideoCommon::ImageViewId;
using VideoCommon::ImageViewType;


namespace {
// DUFOLIUM_HANG_WATCH_SPLIT=<hex>[,<hex>...] (with DUFOLIUM_HANG_WATCH=1): a draw whose fragment
// shader, or a dispatch whose compute shader, has a listed hash gets a submission of its own, so
// the hang watch's unfinished tick names one draw. Its state goes with the submission.
const std::vector<u64>& HangSplitHashes() {
    static const std::vector<u64> hashes = [] {
        std::vector<u64> list;
        const char* const value = std::getenv("DUFOLIUM_HANG_WATCH_SPLIT");
        if (value == nullptr || std::getenv("DUFOLIUM_HANG_WATCH") == nullptr) {
            return list;
        }
        std::string_view text{value};
        while (!text.empty()) {
            const size_t comma = text.find(',');
            const std::string item{text.substr(0, comma)};
            if (const u64 hash = std::strtoull(item.c_str(), nullptr, 16); hash != 0) {
                list.push_back(hash);
            }
            if (comma == std::string_view::npos) {
                break;
            }
            text.remove_prefix(comma + 1);
        }
        LOG_INFO(Render_Vulkan, "Hang watch split (DUFOLIUM_HANG_WATCH_SPLIT): {} shaders: {:016x}",
                 list.size(), fmt::join(list, ","));
        return list;
    }();
    return hashes;
}

bool HangSplitListed(u64 hash) {
    const std::vector<u64>& list = HangSplitHashes();
    return hash != 0 && !list.empty() && std::find(list.begin(), list.end(), hash) != list.end();
}

struct HangSplitStats {
    u64 draws{};
    u64 dispatches{};
    u32 c6_max{};   ///< The largest cbuf6[452].x the listed draws read
    u32 list_max{}; ///< The largest of the first 64 words of their fragment storage buffer 0
    bool c6_seen{};
    std::chrono::steady_clock::time_point last_log{std::chrono::steady_clock::now()};
};
HangSplitStats g_hang_split;

void HangSplitReport() {
    const auto now = std::chrono::steady_clock::now();
    if (now - g_hang_split.last_log < std::chrono::seconds{5}) {
        return;
    }
    g_hang_split.last_log = now;
    LOG_INFO(Render_Vulkan,
             "Hang watch split: {} draws and {} dispatches in their own submissions so far; max "
             "cbuf6[452].x {} ({}), max fragment storage buffer 0 word (first 64) {}",
             g_hang_split.draws, g_hang_split.dispatches, g_hang_split.c6_max,
             g_hang_split.c6_seen ? "read" : "never bound", g_hang_split.list_max);
    g_hang_split.c6_max = 0;
    g_hang_split.list_max = 0;
}
} // Anonymous namespace

namespace {

void RecordDispatchBarrier(vk::CommandBuffer cmdbuf) {
    static constexpr VkMemoryBarrier READ_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
    };
    cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                           VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, READ_BARRIER);
}

const char* DepthLoadOpLabel(const Framebuffer* framebuffer, const Scheduler& scheduler) {
    if (!framebuffer) {
        return "none";
    }
    if (scheduler.HasDeferredDepthStencilClear(framebuffer)) {
        return "clear(deferred)";
    }
    return framebuffer->RenderPassKeyBase().depth_stencil_clear ? "clear" : "load";
}

const char* DepthStoreOpLabel(const Framebuffer* framebuffer) {
    if (!framebuffer) {
        return "none";
    }
    return framebuffer->RenderPassKeyBase().depth_stencil_discard ? "dont_care" : "store";
}

VkViewport GetViewportState(const Device& device, const Maxwell& regs, size_t index, float scale);
VkRect2D GetScissorState(const Maxwell& regs, size_t index, u32 up_scale, u32 down_shift);

VkViewport TraceViewport0(const Device& device, const Maxwell& regs, TextureCache& texture_cache) {
    if (!regs.viewport_scale_offset_enabled) {
        float x = static_cast<float>(regs.surface_clip.x);
        float y = static_cast<float>(regs.surface_clip.y);
        float width = (std::max)(1.0f, static_cast<float>(regs.surface_clip.width));
        float height = (std::max)(1.0f, static_cast<float>(regs.surface_clip.height));
        if (regs.window_origin.mode != Maxwell::WindowOrigin::Mode::UpperLeft) {
            y += height;
            height = -height;
        }
        return VkViewport{.x = x, .y = y, .width = width, .height = height, .minDepth = 0.0f, .maxDepth = 1.0f};
    }
    const bool is_rescaling{texture_cache.IsRescaling()};
    const float scale = is_rescaling ? Settings::values.resolution_info.up_factor : 1.0f;
    return GetViewportState(device, regs, 0, scale);
}

VkRect2D TraceScissor0(const Maxwell& regs, TextureCache& texture_cache) {
    if (!regs.viewport_scale_offset_enabled) {
        u32 x = regs.surface_clip.x;
        u32 y = regs.surface_clip.y;
        u32 width = (std::max)(1u, static_cast<u32>(regs.surface_clip.width));
        u32 height = (std::max)(1u, static_cast<u32>(regs.surface_clip.height));
        if (regs.window_origin.mode != Maxwell::WindowOrigin::Mode::UpperLeft) {
            y = regs.surface_clip.height - (y + height);
        }
        return VkRect2D{.offset = {.x = static_cast<int32_t>(x), .y = static_cast<int32_t>(y)},
                        .extent = {.width = width, .height = height}};
    }
    u32 up_scale = 1;
    u32 down_shift = 0;
    if (texture_cache.IsRescaling()) {
        up_scale = Settings::values.resolution_info.up_scale;
        down_shift = Settings::values.resolution_info.down_shift;
    }
    return GetScissorState(regs, 0, up_scale, down_shift);
}

void TraceZetaPass(const Maxwell& regs, const Framebuffer* framebuffer, const Scheduler& scheduler) {
    if (!framebuffer || regs.zeta.Address() == 0 || !regs.zeta_enable) {
        return;
    }
    if (!ZetaTraceShouldLog(regs.zeta_size.width, regs.zeta_size.height)) {
        return;
    }
    const auto area = framebuffer->RenderArea();
    const auto samples = static_cast<u32>(framebuffer->Samples());
    ZetaTraceLog(
        regs.zeta.Address(), regs.zeta_size.width, regs.zeta_size.height,
        static_cast<u32>(regs.zeta.format), samples, "pass",
        fmt::format("render_area={}x{} fb={}x{} colors={} depth_load={} clear_depth={} "
                    "depth_store={}",
                    area.width, area.height, regs.zeta_size.width, regs.zeta_size.height,
                    framebuffer->NumImages(), DepthLoadOpLabel(framebuffer, scheduler),
                    regs.clear_depth, DepthStoreOpLabel(framebuffer)));
    if (ImageWatchEnabled()) {
        ImageWatchPass(
            ImageWatchTarget{
                .gpu_addr = regs.zeta.Address(),
                .range_bytes = static_cast<u64>(regs.zeta_size.width) * regs.zeta_size.height * 4,
                .width = regs.zeta_size.width,
                .height = regs.zeta_size.height,
                .depth = 1,
                .layers = framebuffer->Layers(),
                .mips = 1,
                .format = static_cast<u32>(regs.zeta.format),
                .samples = samples,
            },
            fmt::format("render_area={}x{} colors={}", area.width, area.height, framebuffer->NumImages()));
    }
}

void TraceZetaDraw(const Device& device, TextureCache& texture_cache, const Maxwell& regs,
                   u64 hash, u32 vertices, u32 instances, std::string_view skipped) {
    if (regs.zeta.Address() == 0 || !regs.zeta_enable) {
        return;
    }
    if (!ZetaTraceShouldLog(regs.zeta_size.width, regs.zeta_size.height)) {
        return;
    }
    const Framebuffer* const framebuffer = texture_cache.GetFramebuffer();
    const u32 samples = framebuffer ? static_cast<u32>(framebuffer->Samples()) : 1;
    const VkViewport vk_viewport = TraceViewport0(device, regs, texture_cache);
    const VkRect2D vk_scissor = TraceScissor0(regs, texture_cache);
    const auto& vp = regs.viewport_transform[0];
    const auto& sc = regs.scissor_test[0];
    const float guest_depth_min = vp.translate_z - vp.scale_z;
    const float guest_depth_max = vp.translate_z + vp.scale_z;
    if (ImageWatchEnabled() && ImageWatchDrawsEnabled()) {
        ImageWatchPass(
            ImageWatchTarget{
                .gpu_addr = regs.zeta.Address(),
                .range_bytes = static_cast<u64>(regs.zeta_size.width) * regs.zeta_size.height * 4,
                .width = regs.zeta_size.width,
                .height = regs.zeta_size.height,
                .depth = 1,
                .layers = framebuffer ? framebuffer->Layers() : 1,
                .mips = 1,
                .format = static_cast<u32>(regs.zeta.format),
                .samples = samples,
            },
            fmt::format("draw hash={:#x} vertices={} instances={} skipped={}", hash, vertices,
                        instances, skipped));
    }
    ZetaTraceLog(
        regs.zeta.Address(), regs.zeta_size.width, regs.zeta_size.height,
        static_cast<u32>(regs.zeta.format), samples, "draw",
        fmt::format("hash={:#x} vertices={} instances={} skipped={} guest_vp=({}, {}, {}, {}, "
                    "{}, {}) guest_depth={}..{} guest_scissor={} {}..{} {}..{} depth_test={} "
                    "depth_write={} depth_func={} depth_bias=({}, {}, {}) point_enable={} "
                    "line_enable={} fill_enable={} window_clip={} surface_clip={} {} {} {} "
                    "msaa_mode={} zeta_msaa={} sample_mask={:#x} cull={} face={} front={} "
                    "alpha_to_coverage={} conservative={} vk_viewport=({}, {}, {}, {}, {}, {}) "
                    "vk_scissor=({}, {}, {}, {})",
                    hash, vertices, instances, skipped, vp.scale_x, vp.scale_y, vp.scale_z,
                    vp.translate_x, vp.translate_y, vp.translate_z, guest_depth_min,
                    guest_depth_max, sc.enable, sc.min_x, sc.max_x, sc.min_y, sc.max_y,
                    regs.depth_test_enable, regs.depth_write_enabled,
                    static_cast<u32>(regs.depth_test_func), regs.depth_bias, regs.slope_scale_depth_bias,
                    regs.depth_bias_clamp, regs.polygon_offset_point_enable,
                    regs.polygon_offset_line_enable, regs.polygon_offset_fill_enable,
                    regs.window_clip_enable.enable, regs.surface_clip.x.Value(),
                    regs.surface_clip.y.Value(), regs.surface_clip.width.Value(),
                    regs.surface_clip.height.Value(), static_cast<u32>(regs.anti_alias_samples_mode),
                    static_cast<u32>(regs.non_multisampled_z), regs.sample_mask_target.target,
                    regs.gl_cull_test_enabled, static_cast<u32>(regs.gl_cull_face),
                    static_cast<u32>(regs.gl_front_face),
                    regs.anti_alias_alpha_control.alpha_to_coverage.Value(),
                    regs.conservative_raster_enable,
                    vk_viewport.x, vk_viewport.y, vk_viewport.width, vk_viewport.height,
                    vk_viewport.minDepth, vk_viewport.maxDepth, vk_scissor.offset.x,
                    vk_scissor.offset.y, vk_scissor.extent.width, vk_scissor.extent.height));
}

/// read_gpu_memory: the first address space (the bound channel's first) that maps the whole range,
/// read as the GPU reads it, without flushing GPU caches.
VideoCore::Nx2Debug::GpuReadResult ReadGpuMemory(std::span<Tegra::MemoryManager* const> spaces,
                                                 GPUVAddr address, u64 size) {
    VideoCore::Nx2Debug::GpuReadResult result{};
    if (spaces.empty()) {
        result.error = "no GPU address space is bound yet";
        return result;
    }
    for (Tegra::MemoryManager* const space : spaces) {
        if (space->IsFullyMappedRange(address, size)) {
            result.bytes.resize(size);
            space->ReadBlockUnsafe(address, result.bytes.data(), size);
            result.address_space = space->GetID();
            return result;
        }
    }
    constexpr u64 page_mask = 0xfff;
    const GPUVAddr end = address + size;
    GPUVAddr first = address;
    while (first < end) {
        const GPUVAddr next = (std::min)((first | page_mask) + 1, end);
        if (!spaces.front()->IsFullyMappedRange(first, next - first)) {
            break;
        }
        first = next;
    }
    result.error = fmt::format("GPU address {:#x} is not mapped (the first unmapped byte in the "
                               "bound channel's address space; {} address spaces checked)",
                               first, spaces.size());
    return result;
}

struct DrawParams {
    u32 base_instance;
    u32 num_instances;
    u32 base_vertex;
    u32 num_vertices;
    u32 first_index;
    bool is_indexed;
};

VkViewport GetViewportState(const Device& device, const Maxwell& regs, size_t index, float scale) {
    const auto& src = regs.viewport_transform[index];
    const auto conv = [scale](float value) {
        float new_value = value * scale;
        if (scale < 1.0f) {
            const bool sign = std::signbit(value);
            new_value = std::round(std::abs(new_value));
            new_value = sign ? -new_value : new_value;
        }
        return new_value;
    };
    const float x = conv(src.translate_x - src.scale_x);
    const float width = conv(src.scale_x * 2.0f);
    float y = conv(src.translate_y - src.scale_y);
    float height = conv(src.scale_y * 2.0f);

    const bool lower_left = regs.window_origin.mode != Maxwell::WindowOrigin::Mode::UpperLeft;
    const bool y_negate = !device.IsNvViewportSwizzleSupported() &&
                          src.swizzle.y == Maxwell::ViewportSwizzle::NegativeY;

    if (lower_left) {
        // Flip by surface clip height
        y += conv(static_cast<f32>(regs.surface_clip.height));
        height = -height;
    }

    if (y_negate) {
        // Flip by viewport height
        y += height;
        height = -height;
    }

    const float reduce_z = regs.depth_mode == Maxwell::DepthMode::MinusOneToOne ? 1.0f : 0.0f;
    VkViewport viewport{
        .x = x,
        .y = y,
        .width = width != 0.0f ? width : 1.0f,
        .height = height != 0.0f ? height : 1.0f,
        .minDepth = src.translate_z - src.scale_z * reduce_z,
        .maxDepth = src.translate_z + src.scale_z,
    };
    if (!device.IsExtDepthRangeUnrestrictedSupported()) {
        viewport.minDepth = std::clamp(viewport.minDepth, 0.0f, 1.0f);
        viewport.maxDepth = std::clamp(viewport.maxDepth, 0.0f, 1.0f);
    }
    return viewport;
}

VkRect2D GetScissorState(const Maxwell& regs, size_t index, u32 up_scale = 1, u32 down_shift = 0) {
    const auto& src = regs.scissor_test[index];
    VkRect2D scissor{};
    const auto scale_up = [&](s32 value) -> s32 {
        if (value == 0) {
            return 0U;
        }
        const s32 upset = value * up_scale;
        s32 acumm = 0;
        if ((up_scale >> down_shift) == 0) {
            acumm = upset % 2;
        }
        const s32 converted_value = (value * up_scale) >> down_shift;
        return value < 0 ? std::min<s32>(converted_value - acumm, -1)
                         : std::max<s32>(converted_value + acumm, 1);
    };

    const bool lower_left = regs.window_origin.mode != Maxwell::WindowOrigin::Mode::UpperLeft;
    const s32 clip_height = regs.surface_clip.height;

    // Flip coordinates if lower left
    s32 min_y = lower_left ? (clip_height - src.max_y) : src.min_y.Value();
    s32 max_y = lower_left ? (clip_height - src.min_y) : src.max_y.Value();

    // Bound to render area
    min_y = (std::max)(min_y, 0);
    max_y = (std::max)(max_y, 0);

    if (src.enable) {
        scissor.offset.x = scale_up(src.min_x);
        scissor.offset.y = scale_up(min_y);
        scissor.extent.width = scale_up(src.max_x - src.min_x);
        scissor.extent.height = scale_up(max_y - min_y);
    } else {
        scissor.offset.x = 0;
        scissor.offset.y = 0;
        scissor.extent.width = (std::numeric_limits<s32>::max)();
        scissor.extent.height = (std::numeric_limits<s32>::max)();
    }
    return scissor;
}

DrawParams MakeDrawParams(const Tegra::Engines::Maxwell3D::DrawManager::State& draw_state, u32 num_instances, bool is_indexed) {
    DrawParams params{
        .base_instance = draw_state.base_instance,
        .num_instances = num_instances,
        .base_vertex = is_indexed ? draw_state.base_index : draw_state.vertex_buffer.first,
        .num_vertices = is_indexed ? draw_state.index_buffer.count : draw_state.vertex_buffer.count,
        .first_index = is_indexed ? draw_state.index_buffer.first : 0,
        .is_indexed = is_indexed,
    };
    // 6 triangle vertices per quad, base vertex is part of the index
    // See BindQuadIndexBuffer for more details
    if (draw_state.topology == Maxwell::PrimitiveTopology::Quads) {
        params.num_vertices = (params.num_vertices / 4) * 6;
        params.base_vertex = 0;
        params.is_indexed = true;
    } else if (draw_state.topology == Maxwell::PrimitiveTopology::QuadStrip) {
        params.num_vertices = (params.num_vertices - 2) / 2 * 6;
        params.base_vertex = 0;
        params.is_indexed = true;
    }
    return params;
}

bool SupportsPrimitiveRestart(VkPrimitiveTopology topology) {
    switch (topology) {
    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
    case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
        return false;
    default:
        return true;
    }
}

bool IsPrimitiveRestartSupported(const Device& device, VkPrimitiveTopology topology) {
    return ((topology != VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
             device.IsTopologyListPrimitiveRestartSupported()) ||
            SupportsPrimitiveRestart(topology) ||
            (topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
             device.IsPatchListPrimitiveRestartSupported()));
}
} // Anonymous namespace

namespace {
/// DUFOLIUM_TEST_MESH_HOLD_BUFFERS (a test, restart; off by default): an emulated mesh draw
/// takes its output, payload, offsets and argument buffers before its pipeline is configured,
/// and configuring can submit. The buffers then carry the submitted tick while the draw is
/// recorded in the next one, so they can be handed out again while the GPU still uses them.
/// =1: the buffers are held (not reusable) until the draw is recorded and are stamped with the
/// tick they were recorded in; the submission's arena is stamped again the same way.
/// =2: nothing changes, the crossings are only counted.
int MeshHoldMode() {
    static const int mode = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_MESH_HOLD_BUFFERS");
        const int chosen = value != nullptr && value[1] == '\0' && (value[0] == '1' || value[0] == '2')
                               ? value[0] - '0'
                               : 0;
        if (chosen != 0) {
            LOG_INFO(Render_Vulkan,
                     "Mesh emulation buffers: {} (DUFOLIUM_TEST_MESH_HOLD_BUFFERS={}, a test)",
                     chosen == 1 ? "held until their draw is recorded"
                                 : "draws that cross a submit are counted, nothing held",
                     chosen);
        }
        return chosen;
    }();
    return mode;
}
/// The switch's counters. GPU thread only. A line every 10 s in which emulated mesh draws ran.
struct MeshHoldMeter {
    u64 draws{}, crossed{}, task_crossed{}, restamps{}, since_ns{};
    void Note(int mode, bool crossed_submit, bool has_task, bool restamped) {
        ++draws;
        crossed += crossed_submit ? 1 : 0;
        task_crossed += crossed_submit && has_task ? 1 : 0;
        restamps += restamped ? 1 : 0;
        const u64 now = VideoCommon::Nx2Profile::Now();
        if (since_ns == 0) {
            since_ns = now;
        }
        if (now - since_ns < 10'000'000'000ULL && !(crossed_submit && crossed == 1)) {
            return;
        }
        since_ns = now;
        LOG_INFO(Render_Vulkan,
                 "Mesh emulation buffers ({}): {} emulated mesh draws in all, {} had a submit "
                 "between taking their buffers and being recorded ({} of them with a task "
                 "program), arena stamped again {} times",
                 mode == 1 ? "held" : "count only", draws, crossed, task_crossed, restamps);
    }
} g_mesh_hold;
} // Anonymous namespace

void RasterizerVulkan::ReadMeshEmulationProbe() {
    const MeshEmulationProbe probe{mesh_probe};
    mesh_probe.pending = false;
    const size_t num_words{probe.data.size() / sizeof(u32)};
    const auto word = [&](u64 index) -> u32 {
        if (index >= num_words) {
            return 0;
        }
        u32 value;
        std::memcpy(&value, probe.data.data() + index * sizeof(u32), sizeof(value));
        return value;
    };
    const auto position = [&](u64 base, u32 vertex) {
        std::array<f32, 4> result{};
        for (u32 element = 0; element < 4; ++element) {
            const u32 line{probe.position_lines[element]};
            if (line != ~0U) {
                result[element] = std::bit_cast<f32>(word(base + u64{vertex} * probe.vertex_lines +
                                                          line));
            }
        }
        return result;
    };
    u64 triangles{}, degenerate{}, outside{}, bad_index{};
    const u32 corners{probe.primitive_vertices};
    std::string sample;
    for (u32 group = 0; group < probe.groups; ++group) {
        const u64 base{u64{group} * probe.block_words};
        const u64 index_base{base + u64{probe.max_vertices} * probe.vertex_lines};
        for (u32 primitive = 0; primitive < probe.max_primitives; ++primitive) {
            std::array<u32, 3> storage{};
            for (u32 corner = 0; corner < corners; ++corner) {
                storage[corner] = word(index_base + u64{primitive} * corners + corner);
            }
            const std::span<const u32> indices{storage.data(), corners};
            const bool unused{
                corners == 3
                    ? indices[0] == indices[1] && indices[1] == indices[2]
                    : indices[0] == Shader::Backend::SPIRV::MESH_EMULATION_UNUSED_VERTEX};
            if (unused) {
                ++degenerate;
                continue;
            }
            ++triangles;
            bool any_bad{};
            bool any_inside{};
            for (const u32 vertex : indices) {
                if (vertex >= probe.max_vertices) {
                    any_bad = true;
                    continue;
                }
                const auto p{position(base, vertex)};
                const f32 w{std::abs(p[3])};
                any_inside |= w > 0.0f && std::abs(p[0]) <= w && std::abs(p[1]) <= w;
            }
            bad_index += any_bad;
            outside += !any_inside;
            if (sample.size() < 400 && triangles <= 2) {
                for (const u32 vertex : indices) {
                    const auto p{position(base, std::min(vertex, probe.max_vertices - 1))};
                    sample += fmt::format(" g{} v{} ({:.3g} {:.3g} {:.3g} {:.3g})", group, vertex,
                                          p[0], p[1], p[2], p[3]);
                }
            }
        }
    }
    LOG_INFO(Render_Vulkan,
             "Mesh emulation probe frame {}: {} groups, {} primitives of {} vertices ({} unused "
             "slots), {} with every vertex off screen, {} with a bad index; first primitives:{}",
             probe.frame, probe.groups, triangles, corners, degenerate, outside, bad_index, sample);
}

const RasterizerVulkan::MeshArena& RasterizerVulkan::AcquireMeshArena() {
    // DUFOLIUM_TEST_MESH_ARENA_MIB=<1 to 64> (a test, restart): the size arenas start at instead
    // of 64 MiB. A town walk needed 0.6 MiB per submission on average and 2.8 MiB at most. A
    // submission that needs more than its arena loses the output that did not fit and arenas
    // grow for the next ones (the "arenas grow" line), so that line must stay absent in a test.
    static const u64 start_size = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_MESH_ARENA_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        if (mib == 0 || mib >= 64) {
            return u64{0};
        }
        LOG_INFO(Render_Vulkan,
                 "Mesh emulation: arenas start at {} MiB instead of 64 "
                 "(DUFOLIUM_TEST_MESH_ARENA_MIB, a test)",
                 mib);
        return mib << 20;
    }();
    // DUFOLIUM_TEST_MESH_SHARED_ARENA=1 (a test, restart): every submission writes one shared
    // output buffer (its own counter still starts at 0) instead of an arena of its own, so one
    // buffer is held instead of one per submission in flight plus the idle ones. Each mesh
    // dispatch already starts with a barrier from every earlier graphics, compute and transfer
    // stage (vk_graphics_pipeline.cpp, "The scheduler orders earlier compute writes"), whose
    // first scope takes in earlier submissions on the queue, so a later submission writes the
    // buffer only after earlier draws read it. The buffer starts at 64 MiB whatever
    // DUFOLIUM_TEST_MESH_ARENA_MIB says (16 MiB arenas lost output in 140 of 166 laps on 12-19:
    // the distribution pass dispatches only the workgroups that fit, emit_spirv_mesh.cpp), grows
    // like the arenas did, and never shrinks.
    static const bool shared_arena = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_MESH_SHARED_ARENA");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan, "Mesh emulation shared output arena: {} "
                                "(DUFOLIUM_TEST_MESH_SHARED_ARENA)",
                 on ? "on, one buffer from 64 MiB" : "off");
        return on;
    }();
    if (shared_arena && !mesh_arena_size_set) [[unlikely]] {
        mesh_arena_size_set = true; // stays at 64 MiB, or grows
    }
    if (start_size != 0 && !mesh_arena_size_set) [[unlikely]] {
        mesh_arena_size_set = true;
        mesh_arena_size = start_size;
    }
    const u64 tick{scheduler.CurrentTick()};
    if (mesh_arena_current < mesh_arenas.size() && mesh_arenas[mesh_arena_current].tick == tick) {
        return mesh_arenas[mesh_arena_current];
    }
    // A finished submission's counter holds the words its draws asked for, including those
    // that did not fit: grow later arenas to hold them.
    const u64 max_size{(std::min)(u64{1} << 30, u64{device.GetMaxStorageBufferRange()})};
    // DUFOLIUM_ARENA_IDLE_RETIRE_S=<s> (restart; default 2, 0 = the rule as it was): the low-room
    // limit below counted idle arenas at one instant. Submissions in flight rise and fall inside
    // a frame, so the arenas past the limit were retired when they finished and made again
    // moments later: 836 retired and 1,034 new 64 MiB arenas in 2.5 minutes of play with memory
    // low, 441 MiB a second of fresh memory asked for. An arena past the low-room limit is now
    // retired only when it was not used for this long; one in such a loop is reused within
    // milliseconds and stays.
    static const std::chrono::steady_clock::duration idle_retire = [] {
        const char* const value = std::getenv("DUFOLIUM_ARENA_IDLE_RETIRE_S");
        const bool set = value != nullptr && value[0] != '\0';
        const u64 seconds = set ? std::strtoull(value, nullptr, 10) : 2;
        LOG_INFO(Render_Vulkan,
                 "Mesh emulation retires an idle arena for memory room only after {} s without "
                 "use: {}",
                 seconds,
                 seconds == 0 ? "off (DUFOLIUM_ARENA_IDLE_RETIRE_S=0, the rule as it was)"
                 : set        ? "on (DUFOLIUM_ARENA_IDLE_RETIRE_S)"
                              : "on (default; DUFOLIUM_ARENA_IDLE_RETIRE_S=0 is the rule as it "
                                "was)");
        return std::chrono::steady_clock::duration{std::chrono::seconds{seconds}};
    }();
    const bool idle_rule = idle_retire.count() != 0;
    const auto arena_now = idle_rule ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
    // For the 10 s line (GPU thread only).
    static u64 arenas_made{};
    static u64 arenas_reused{};
    static u64 arenas_room_retired{};
    static u64 arenas_room_kept{};
    static std::chrono::steady_clock::time_point arena_line_time{};
    // DUFOLIUM_TEST_MESH_ARENA_PEAK_LOG=1 (log only, restart): every 10 s, the largest output a
    // finished submission asked for (last 10 s and since start) and how many asked for more than
    // 4 and 8 MiB, to pick DUFOLIUM_TEST_MESH_ARENA_MIB from data: a submission larger than its
    // arena loses the output that did not fit.
    static const bool peak_log = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_MESH_ARENA_PEAK_LOG");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan, "Mesh arena peak log (log only): {} "
                                "(DUFOLIUM_TEST_MESH_ARENA_PEAK_LOG)",
                 on ? "on, every 10 s" : "off");
        return on;
    }();
    static u64 peak_window{};
    static u64 peak_session{};
    static u64 peak_submissions{};
    static u64 peak_over_4{};
    static u64 peak_over_8{};
    static std::chrono::steady_clock::time_point peak_line_time{};
    for (MeshArena& arena : mesh_arenas) {
        if (arena.counted || !scheduler.IsFree(arena.tick)) {
            continue;
        }
        arena.counted = true;
        arena.used = arena_now;
        arena.counter.Invalidate();
        u32 words;
        std::memcpy(&words, arena.counter.Mapped().data(), sizeof(words));
        const u64 needed{u64{words} * 4};
        mesh_arena_window_max = (std::max)(mesh_arena_window_max, needed);
        if (peak_log) [[unlikely]] {
            peak_window = (std::max)(peak_window, needed);
            peak_session = (std::max)(peak_session, needed);
            ++peak_submissions;
            peak_over_4 += needed > (u64{4} << 20) ? 1 : 0;
            peak_over_8 += needed > (u64{8} << 20) ? 1 : 0;
        }
        if (needed > arena.size && mesh_arena_size < max_size) {
            mesh_arena_size = (std::min)(std::bit_ceil(needed + needed / 4), max_size);
            LOG_INFO(Render_Vulkan, "Mesh emulation: a submission needed {} MiB of output, arenas "
                                    "grow to {} MiB",
                     needed >> 20, mesh_arena_size >> 20);
        }
    }
    if (peak_log) [[unlikely]] {
        const auto now = std::chrono::steady_clock::now();
        if (now - peak_line_time >= std::chrono::seconds{10}) {
            if (peak_line_time != std::chrono::steady_clock::time_point{}) {
                u64 held{mesh_shared_size};
                for (const MeshArena& arena : mesh_arenas) {
                    held += arena.buffer ? arena.size : 0;
                }
                LOG_INFO(Render_Vulkan,
                         "Mesh arena peak: largest submission output {} KiB in the last 10 s, {} "
                         "KiB since start; {} submissions so far, {} over 4 MiB, {} over 8 MiB; "
                         "arena size {} MiB, {} arenas held = {} MiB",
                         peak_window >> 10, peak_session >> 10, peak_submissions, peak_over_4,
                         peak_over_8, mesh_arena_size >> 20, mesh_arenas.size(), held >> 20);
            }
            peak_line_time = now;
            peak_window = 0;
        }
    }
    // DUFOLIUM_TEST_MESH_ARENA_SHRINK_S=<s> (restart; off when unset or 0): arenas only ever grew,
    // so one large submission at a load kept every later arena at the grown size for the rest of
    // the session. Every s seconds the size falls back to the largest output a finished
    // submission asked for in that window plus a quarter (power of two), never under the start
    // size (DUFOLIUM_TEST_MESH_ARENA_MIB, else 16 MiB); growth on overflow is unchanged, and
    // idle arenas larger than the new size are retired like smaller ones.
    static const u64 shrink_window_s = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_MESH_ARENA_SHRINK_S");
        const u64 seconds = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        LOG_INFO(Render_Vulkan, "Mesh emulation arena shrink-back: {} (DUFOLIUM_TEST_MESH_ARENA_SHRINK_S={})",
                 seconds != 0 ? fmt::format("on, every {} s", seconds) : std::string{"off"},
                 value != nullptr ? value : "unset");
        return seconds;
    }();
    if (shrink_window_s != 0 && !shared_arena) [[unlikely]] {
        const auto now = std::chrono::steady_clock::now();
        if (mesh_arena_window_start == std::chrono::steady_clock::time_point{}) {
            mesh_arena_window_start = now;
        } else if (now - mesh_arena_window_start >= std::chrono::seconds{shrink_window_s}) {
            const u64 floor = start_size != 0 ? start_size : u64{16} << 20;
            const u64 want = mesh_arena_window_max + mesh_arena_window_max / 4;
            const u64 target = (std::max)(floor, std::bit_ceil((std::max)(want, u64{1})));
            if (target < mesh_arena_size) {
                ++mesh_arena_shrinks;
                LOG_INFO(Render_Vulkan,
                         "Mesh emulation: arenas shrink back from {} MiB to {} MiB, largest "
                         "output in the last {} s {} KiB ({} shrinks so far, "
                         "DUFOLIUM_TEST_MESH_ARENA_SHRINK_S)",
                         mesh_arena_size >> 20, target >> 20, shrink_window_s,
                         mesh_arena_window_max >> 10, mesh_arena_shrinks);
                mesh_arena_size = target;
            }
            mesh_arena_window_start = now;
            mesh_arena_window_max = 0;
        }
    }
    // Arenas the GPU is done with are kept for reuse, but only a few: a stall leaves one per
    // submission in flight, and they were held for the rest of the session.
    // DUFOLIUM_TEST_MESH_IDLE_ARENAS=<n> (restart): keep n instead of 2; the Android app sets 4 by
    // default (android_env_file.cpp). On the back leg more submissions are in flight than 2, and
    // each new 64 MiB arena took up to 20 ms.
    static const size_t MaxIdleArenas = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_MESH_IDLE_ARENAS");
        // Clamped to 8 (512 MiB of 64 MiB arenas); the extra ones go back when room is low.
        const size_t n =
            (std::min)(value != nullptr ? std::strtoull(value, nullptr, 10) : 0ULL, 8ULL);
        if (n != 0) {
            LOG_INFO(Render_Vulkan, "Mesh emulation keeps {} idle arenas "
                                    "(DUFOLIUM_TEST_MESH_IDLE_ARENAS={}; at most 8)",
                     n, value);
        }
        return n != 0 ? n : size_t{2};
    }();
    // With more than 2 kept, the extra ones go back while MemAvailable is under a line:
    // DUFOLIUM_TEST_MESH_ARENA_ROOM_MIB=<n> (restart), 1024 MiB when unset, until it is 128 MiB
    // above it. Not the texture
    // cache's emergency flag: at its 1536 MiB line that is on for most of a town walk.
    size_t max_idle = MaxIdleArenas;
    if (max_idle > 2) {
        static const u64 ArenaRoomLine = [] {
            const char* const value = std::getenv("DUFOLIUM_TEST_MESH_ARENA_ROOM_MIB");
            const u64 mib = value != nullptr && value[0] != '\0' ? std::strtoull(value, nullptr, 10)
                                                                  : u64{1024};
            LOG_INFO(Render_Vulkan,
                     "Mesh emulation keeps 2 idle arenas while MemAvailable is under {} MiB "
                     "(until it is back over {} MiB)",
                     mib, mib + 128);
            return mib << 20;
        }();
        const u64 room = texture_cache.HostRoom();
        // Tight under the line, OK again only 128 MiB above it, so a reading that hovers at the
        // line does not retire arenas and make them again (up to 20 ms each).
        const bool tight = room != ~0ULL && room < ArenaRoomLine + (mesh_arena_room_tight
                                                                        ? u64{128} << 20
                                                                        : u64{0});
        if (tight) {
            max_idle = 2;
        }
        if (tight != mesh_arena_room_tight) {
            mesh_arena_room_tight = tight;
            LOG_INFO(Render_Vulkan, "Mesh emulation: MemAvailable {} MiB, {} idle arenas kept",
                     room >> 20, max_idle);
        }
    }
    std::erase_if(retired_mesh_arenas, [&](const auto& retired) {
        return render_trace_frame >= retired.first + 2 && scheduler.IsFree(retired.second.tick);
    });
    size_t idle_arenas = 0;
    size_t room_retired = 0;
    for (auto arena = mesh_arenas.begin(); arena != mesh_arenas.end();) {
        const bool oversized = shrink_window_s != 0 && arena->size > mesh_arena_size;
        if (arena->counted &&
            (arena->size < mesh_arena_size || oversized || ++idle_arenas > max_idle)) {
            const bool for_room =
                !oversized && arena->size >= mesh_arena_size && idle_arenas <= MaxIdleArenas;
            if (for_room && idle_rule && arena_now - arena->used < idle_retire) {
                // Past the low-room limit only, and used moments ago: it stays.
                ++arenas_room_kept;
                ++arena;
                continue;
            }
            room_retired += for_room ? 1 : 0;
            retired_mesh_arenas.emplace_back(render_trace_frame, std::move(*arena));
            arena = mesh_arenas.erase(arena);
        } else {
            ++arena;
        }
    }
    arenas_room_retired += room_retired;
    if (idle_rule && arena_now - arena_line_time >= std::chrono::seconds{10}) {
        if (arena_line_time != std::chrono::steady_clock::time_point{} &&
            (arenas_made | arenas_room_retired | arenas_room_kept) != 0) {
            LOG_INFO(Render_Vulkan,
                     "Mesh arenas in 10 s: {} made, {} reused, {} retired for memory room, {} "
                     "times one past the low-room limit stayed (used in the last {} s); {} held, "
                     "{} retired waiting",
                     arenas_made, arenas_reused, arenas_room_retired, arenas_room_kept,
                     std::chrono::duration_cast<std::chrono::seconds>(idle_retire).count(),
                     mesh_arenas.size(), retired_mesh_arenas.size());
        }
        arena_line_time = arena_now;
        arenas_made = arenas_reused = arenas_room_retired = arenas_room_kept = 0;
    }
    if (room_retired != 0) {
        mesh_arenas_room_retired += room_retired;
        LOG_INFO(Render_Vulkan,
                 "Mesh emulation: {} idle arena(s) retired for memory room ({} so far)",
                 room_retired, mesh_arenas_room_retired);
    }
    auto it{std::ranges::find_if(mesh_arenas, [](const MeshArena& arena) { return arena.counted; })};
    ++(it == mesh_arenas.end() ? arenas_made : arenas_reused);
    if (it == mesh_arenas.end()) {
        if (VideoCommon::Nx2Profile::Enabled()) {
            static u32 logged{};
            if (logged++ < 64) {
                LOG_INFO(Render_Vulkan,
                         "Mesh emulation: new {} MiB arena, none free ({} arenas kept, {} "
                         "retired waiting)",
                         mesh_arena_size >> 20, mesh_arenas.size(), retired_mesh_arenas.size());
            }
        }
        // DUFOLIUM_LOW_ROOM_ARENA_WAIT=0 turns this off (default on). Arenas are reused only
        // once the GPU finished their submission, and a scene load that stays in one frame for
        // seconds leaves every submission in flight: each took a new 64 MiB arena. With no frame
        // presented for 250 ms and MemAvailable under the room line, the next draw start waits
        // for the GPU (FlushWork), so later submissions reuse the finished arenas. This arena is
        // still made: a wait here would end the draw being set up. Nothing is destroyed: a
        // destroyed arena's handle may come back within the frame (retired_mesh_arenas).
        static const bool low_room_wait = [] {
            const char* const value = std::getenv("DUFOLIUM_LOW_ROOM_ARENA_WAIT");
            const bool on = value == nullptr || value[0] != '0';
            LOG_INFO(Render_Vulkan, "Mesh emulation waits for the GPU before more arenas when "
                                    "memory is low in a frame that does not present: {}",
                     on ? (value == nullptr ? "on (default; DUFOLIUM_LOW_ROOM_ARENA_WAIT=0 turns "
                                              "it off)"
                                            : "on (DUFOLIUM_LOW_ROOM_ARENA_WAIT)")
                        : "off (DUFOLIUM_LOW_ROOM_ARENA_WAIT=0)");
            return on;
        }();
        if (low_room_wait && !mesh_arenas.empty() &&
            last_present_time != std::chrono::steady_clock::time_point{}) {
            const auto stalled = std::chrono::steady_clock::now() - last_present_time;
            if (stalled >= std::chrono::milliseconds{250}) {
                const std::optional<u64> room = VideoCommon::HostRoom();
                if (room && *room < VideoCommon::HostRoomLine()) {
                    mesh_arena_wait_room = *room;
                    mesh_arena_wait_stall_ms =
                        std::chrono::duration_cast<std::chrono::milliseconds>(stalled).count();
                    mesh_arena_wait_wanted.store(true, std::memory_order_relaxed);
                }
            }
        }
        const auto make_buffer = [&](u64 size, VkBufferUsageFlags usage, MemoryUsage memory) {
            return memory_allocator.CreateBuffer(
                VkBufferCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .size = size,
                    .usage = usage,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    .queueFamilyIndexCount = 0,
                    .pQueueFamilyIndices = nullptr,
                },
                memory);
        };
        it = mesh_arenas.insert(
            mesh_arenas.end(),
            MeshArena{
                .buffer = shared_arena
                              ? vk::Buffer{}
                              : make_buffer(mesh_arena_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                            MemoryUsage::DeviceLocal),
                .counter = make_buffer(sizeof(u32), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                       MemoryUsage::Download),
                .size = mesh_arena_size,
            });
        it->output = it->buffer ? *it->buffer : VkBuffer{};
    }
    if (shared_arena) [[unlikely]] {
        if (mesh_shared_size < mesh_arena_size) {
            if (mesh_shared_output) {
                // Earlier submissions may still read it: it goes when this one is done.
                MeshArena old{};
                old.buffer = std::move(mesh_shared_output);
                old.tick = tick;
                retired_mesh_arenas.emplace_back(render_trace_frame, std::move(old));
            }
            mesh_shared_output = memory_allocator.CreateBuffer(
                VkBufferCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .size = mesh_arena_size,
                    .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    .queueFamilyIndexCount = 0,
                    .pQueueFamilyIndices = nullptr,
                },
                MemoryUsage::DeviceLocal);
            mesh_shared_size = mesh_arena_size;
            ++mesh_shared_made;
            LOG_INFO(Render_Vulkan,
                     "Mesh emulation shared output arena: {} MiB (buffer #{}; arenas with a "
                     "buffer of their own {})",
                     mesh_shared_size >> 20, mesh_shared_made,
                     std::ranges::count_if(mesh_arenas,
                                           [](const MeshArena& arena) { return bool(arena.buffer); }));
        }
        it->output = *mesh_shared_output;
        it->size = mesh_shared_size;
    }
    // The GPU is done with this arena, and this submission's commands have not been sent yet.
    const u32 zero{};
    std::memcpy(it->counter.Mapped().data(), &zero, sizeof(zero));
    it->counter.Flush();
    it->tick = tick;
    it->counted = false;
    it->used = arena_now;
    mesh_arena_current = static_cast<size_t>(std::distance(mesh_arenas.begin(), it));
    return *it;
}

namespace {
/// DUFOLIUM_FAST_DRAW_COVERAGE: the change category of each 3D register (Nx2FastDraw bits 0-7).
constexpr std::array<const char*, 8> RegisterCategoryNames{
    "shader programs", "constant buffer binds", "vertex and index", "textures and samplers",
    "render targets", "viewport and scissor", "blend, depth and raster state", "other registers"};

const std::array<u8, Maxwell::NUM_REGS>& RegisterCategories() {
    static const std::array<u8, Maxwell::NUM_REGS> table = [] {
        using Regs = Maxwell;
        std::array<u8, Maxwell::NUM_REGS> result;
        result.fill(6); // render state unless named below
        const auto set = [&](u32 begin, u32 words, u8 category) {
            for (u32 i = begin; i < begin + words && i < Maxwell::NUM_REGS; ++i) {
                result[i] = category;
            }
        };
#define DUF_RANGE(field) static_cast<u32>(offsetof(Regs, field) / sizeof(u32)), static_cast<u32>(sizeof(std::declval<Regs&>().field) / sizeof(u32))
        set(DUF_RANGE(pipelines), 0);
        set(DUF_RANGE(program_region), 0);
        set(DUF_RANGE(shader_control), 0);
        set(DUF_RANGE(const_buffer), 1);
        set(DUF_RANGE(bind_groups), 1);
        set(DUF_RANGE(vertex_streams), 2);
        set(DUF_RANGE(vertex_stream_limits), 2);
        set(DUF_RANGE(vertex_attrib_format), 2);
        set(DUF_RANGE(vertex_stream_instances), 2);
        set(DUF_RANGE(index_buffer), 2);
        set(DUF_RANGE(vertex_buffer), 2);
        set(DUF_RANGE(vertex_id_base), 2);
        set(DUF_RANGE(global_base_vertex_index), 2);
        set(DUF_RANGE(global_base_instance_index), 2);
        set(DUF_RANGE(tex_header), 3);
        set(DUF_RANGE(tex_sampler), 3);
        set(DUF_RANGE(sampler_binding), 3);
        set(DUF_RANGE(rt), 4);
        set(DUF_RANGE(rt_control), 4);
        set(DUF_RANGE(zeta), 4);
        set(DUF_RANGE(zeta_size), 4);
        set(DUF_RANGE(zeta_enable), 4);
        set(DUF_RANGE(surface_clip), 4);
        set(DUF_RANGE(rt_layer), 4);
        set(DUF_RANGE(viewport_transform), 5);
        set(DUF_RANGE(viewports), 5);
        set(DUF_RANGE(scissor_test), 5);
        set(DUF_RANGE(windows), 5);
        set(DUF_RANGE(report_semaphore), 7);
        set(DUF_RANGE(clear_report_value), 7);
        set(DUF_RANGE(render_enable), 7);
#undef DUF_RANGE
        return result;
    }();
    return table;
}

std::string ChangeMaskName(u32 mask) {
    std::string name;
    for (u32 bit = 0; bit < 32; ++bit) {
        if (((mask >> bit) & 1) == 0) {
            continue;
        }
        const size_t reason = bit - 8;
        const char* const part =
            bit < 8 ? RegisterCategoryNames[bit]
            : reason < VideoCommon::Nx2FastDraw::reason_names.size()
                ? VideoCommon::Nx2FastDraw::reason_names[reason]
                : "?";
        name += fmt::format("{}{}", name.empty() ? "" : "+", part);
    }
    return name.empty() ? std::string{"none"} : name;
}
} // Anonymous namespace

RasterizerVulkan::RasterizerVulkan(Core::Frontend::EmuWindow& emu_window_, Tegra::GPU& gpu_,
                                   Tegra::MaxwellDeviceMemoryManager& device_memory_,
                                   const Device& device_, MemoryAllocator& memory_allocator_,
                                   StateTracker& state_tracker_, Scheduler& scheduler_)
    : gpu{gpu_}, device_memory{device_memory_}, device{device_},
      memory_allocator{memory_allocator_}, state_tracker{state_tracker_}, scheduler{scheduler_},
      staging_pool(device, memory_allocator, scheduler),
      descriptor_pool(device, scheduler),
      guest_descriptor_queue(device, UpdateDescriptorQueue::GUEST_FRAME_PAYLOAD_SIZE,
                             device.IsExtDescriptorBufferSupported()),
      compute_pass_descriptor_queue(device, UpdateDescriptorQueue::COMPUTE_FRAME_PAYLOAD_SIZE),
      descriptor_buffer_ring(device, memory_allocator),
      blit_image(device, scheduler, state_tracker, descriptor_pool), render_pass_cache(device),
      texture_cache_runtime{
          device,     scheduler,         memory_allocator, staging_pool,
          blit_image, render_pass_cache, descriptor_pool,  compute_pass_descriptor_queue},
      texture_cache(texture_cache_runtime, device_memory),
      buffer_cache_runtime(device, memory_allocator, scheduler,
                           staging_pool,
                           guest_descriptor_queue, compute_pass_descriptor_queue, descriptor_pool),
      buffer_cache(device_memory, buffer_cache_runtime),
      query_cache_runtime(this, device_memory, buffer_cache, device, memory_allocator, scheduler,
                          staging_pool, compute_pass_descriptor_queue, descriptor_pool, texture_cache),
      query_cache(gpu, *this, device_memory, query_cache_runtime),
      pipeline_cache(device_memory, device, scheduler, descriptor_pool, guest_descriptor_queue,
                     descriptor_buffer_ring, render_pass_cache, buffer_cache, texture_cache,
                     gpu.ShaderNotify()),
      accelerate_dma(buffer_cache, texture_cache, scheduler),
      fence_manager(*this, gpu, texture_cache, buffer_cache, query_cache, device, scheduler),
      frame_dump(device, memory_allocator, scheduler),
      flash_watch(device, memory_allocator, scheduler) {
    scheduler.SetQueryCache(query_cache);
    Common::HeapSitesStart(); // DUFOLIUM_TEST_HEAP_SITES
    LOG_INFO(Render_Vulkan,
             "Read skip locks: {} (DUFOLIUM_TEST_READ_SKIP_LOCKS): guest reads {} cache locks on "
             "pages no image or GPU write touched",
             Tegra::Nx2ReadSkipLocks() ? "on (default)" : "off (=0)",
             Tegra::Nx2ReadSkipLocks() ? "skip the" : "take both");
    buffer_cache.SetPendingCpuWrites(
        [this](const std::function<void(DAddr, size_t)>& callback) {
            gpu.ForEachPendingCpuWrite(callback);
        });
    texture_cache.SetPendingCpuWrites(
        [this](const std::function<void(DAddr, size_t)>& callback) {
            gpu.ForEachPendingCpuWrite(callback);
        });
    LOG_INFO(Render_Vulkan, "DUFOLIUM_PERF_FAST_DRAW_TOPOLOGY: topology_override writes keep "
                            "draw reuse: {}",
             VideoCommon::Nx2FastDraw::PerfTopology() ? "on (default)" : "off (=0)");
    // DUFOLIUM_READ_RUN (default on; =0 turns it off): a guest read of GPU-written pages also copies the adjacent
    // GPU-written pages of the same buffer (up to 256 KiB), speculatively, so the next reads find
    // them in guest memory. Pages the texture or query cache tracks are left out.
    const char* const read_run = std::getenv("DUFOLIUM_READ_RUN");
    const bool read_run_on = read_run == nullptr || read_run[0] != '0';
    LOG_INFO(Render_Vulkan, "Read runs: {} (DUFOLIUM_READ_RUN): reads also copy adjacent "
                            "GPU-written pages",
             !read_run_on ? "off (=0)" : read_run == nullptr ? "on (default)" : "on");
    if (read_run_on) {
        buffer_cache.SetReadRunPageFilter([this](DAddr addr, u64 size) {
            return !texture_cache.page_filter.Any(addr, size) &&
                   !query_cache.page_filter.Any(addr, size);
        });
    }
    VideoCommon::GpuSplit::Get().SetIdleHook(
        [](void* argument) { static_cast<Scheduler*>(argument)->FlushDeferred(); },
        &scheduler);
    // DUFOLIUM_PERF_WAIT_REASONS: asked on the back each time it goes idle.
    VideoCommon::Nx2WaitReasons::SetIdleProbe(
        [](void* argument) {
            const auto* const self = static_cast<Scheduler*>(argument);
            return self->RecordedSinceSubmit();
        },
        &scheduler);
    draw_profile.Init(device); // PERF-16
    VideoCommon::Nx2PassReplaySizing::Init(); // DUFOLIUM_PASS_REPLAY_SIZING (log only)
    Common::Nx2ATrace::Init(); // DUFOLIUM_ATRACE_WAITS (log only)
    Common::StartTestNiceScan(); // DUFOLIUM_TEST_NICE native (a test)
    Common::StartMallocBigSites(); // DUFOLIUM_TEST_MALLOC_BIG_SITES (log only, after the driver)
    // DUFOLIUM_FAST_DRAW_COVERAGE=1 (log only, restart): what every full draw after a state change
    // changed, and how many draws each kind of change keeps off the fast path.
    if (const char* const value = std::getenv("DUFOLIUM_FAST_DRAW_COVERAGE");
        value != nullptr && value[0] == '1') {
        VideoCommon::Nx2FastDraw::g_method_category = RegisterCategories().data();
        VideoCommon::Nx2FastDraw::g_method_category_size = Maxwell::NUM_REGS;
        VideoCommon::Nx2FastDraw::g_coverage = true;
        LOG_INFO(Render_Vulkan, "DUFOLIUM_FAST_DRAW_COVERAGE=1: fast draw coverage every 10 s");
    }
}

RasterizerVulkan::~RasterizerVulkan() {
    VideoCommon::GpuSplit::Get().SetIdleHook(nullptr, nullptr);
    VideoCommon::Nx2WaitReasons::SetIdleProbe(nullptr, nullptr);
    scheduler.WaitWorker();
    scheduler.Finish();
}

void RasterizerVulkan::SizeDrawForReplay(const GraphicsPipeline& pipeline, bool is_indexed,
                                         u64 prepare_ns) {
    // DUFOLIUM_PASS_REPLAY_SIZING (log only): the draw's state without constant buffer contents.
    using VideoCommon::Nx2PassReplaySizing::Mix;
    const auto& regs = maxwell3d->regs;
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    const void* const framebuffer = texture_cache.GetFramebuffer();
    namespace Sizing = VideoCommon::Nx2PassReplaySizing;
    std::array<u64, Sizing::PartCount> parts{};
    parts[Sizing::PartFramebuffer] =
        Mix(reinterpret_cast<uintptr_t>(framebuffer), texture_cache.IsRescaling() ? 1 : 0);
    parts[Sizing::PartPipeline] = reinterpret_cast<uintptr_t>(&pipeline);
    for (const auto& image : pipeline.SampledImages()) {
        u64& textures = parts[Sizing::PartTextures];
        textures = Mix(textures, (u64{image.stage} << 32) | image.tic);
        textures = Mix(textures, (u64{image.id.index} << 32) | image.sampler.index);
    }
    const auto& unique_hashes = pipeline.ShaderHashes();
    for (size_t stage = 0; stage < maxwell3d->state.shader_stages.size(); ++stage) {
        if (stage + 1 >= unique_hashes.size() || unique_hashes[stage + 1] == 0) {
            continue;
        }
        const auto& cbufs = maxwell3d->state.shader_stages[stage].const_buffers;
        for (size_t slot = 0; slot < cbufs.size(); ++slot) {
            if (cbufs[slot].enabled) {
                u64& constants = parts[Sizing::PartConstantBuffers];
                constants =
                    Mix(constants, cbufs[slot].address ^ (u64{cbufs[slot].size} << 48) ^ slot);
            }
        }
    }
    // Dynamic state the pipeline doesn't bake in: viewports, scissors, depth bias, blend
    // constants, stencil references and masks, line widths, cull and front face, clip and origin.
    static constexpr std::array<std::pair<u32, u32>, 13> dynamic_ranges{{
        {0x0A00, 0x80}, {0x0C00, 0x40}, {0x0E00, 0x40}, {0x0F54, 3}, {0x0FF4, 2}, {0x131C, 4},
        {0x1394, 3},    {0x13AC, 1},    {0x13B0, 2},    {0x156C, 1}, {0x15BC, 1}, {0x187C, 1},
        {0x1918, 3},
    }};
    for (const auto& [first, count] : dynamic_ranges) {
        for (u32 reg = first; reg < first + count; ++reg) {
            parts[Sizing::PartDynamic] =
                Mix(parts[Sizing::PartDynamic], (u64{reg} << 32) | regs.reg_array[reg]);
        }
    }
    // Storage buffers are found through constant buffer contents, which aren't hashed: a pipeline
    // that writes storage or images never takes part in a run or a replay match.
    if (pipeline.WritesStorage() || pipeline.WritesImages()) {
        parts[Sizing::PartWriter] = ++sizing_unique;
    }
    u64 base = 0x9b05688c2b3e6c1fULL;
    for (size_t part = Sizing::PartFramebuffer; part < Sizing::PartCount; ++part) {
        if (part != Sizing::PartVertexIndex && part != Sizing::PartParams) {
            base = Mix(base, parts[part]);
        }
    }
    // Strict: the same vertex and index buffers. Loose: the same guest buffers (stream limits and
    // strides, index limit and format), where the draw's addresses move by a whole number of
    // vertices (the same for every stream) or indices, so the move folds into firstVertex or
    // firstIndex.
    u64 strict = base;
    u64 loose = base;
    u64 vertex_index_part = 0;
    bool foldable = true;
    std::optional<s64> vertex_shift;
    for (size_t index = 0; index < regs.vertex_streams.size(); ++index) {
        const auto& stream = regs.vertex_streams[index];
        const GPUVAddr address = stream.IsEnabled() ? stream.Address() : 0;
        if (address != 0) {
            const u64 stride = stream.stride;
            strict = Mix(strict, address ^ (stride << 52) ^ index);
            vertex_index_part = Mix(vertex_index_part, address ^ (stride << 52) ^ index);
            loose = Mix(loose, regs.vertex_stream_limits[index].Address() ^ (stride << 52) ^ index);
            const s64 moved = static_cast<s64>(address - sizing_last_streams[index]);
            if (stride == 0 || moved % static_cast<s64>(stride) != 0 ||
                (vertex_shift && *vertex_shift != moved / static_cast<s64>(stride))) {
                foldable = moved == 0 && stride == 0 ? foldable : false;
            } else {
                vertex_shift = moved / static_cast<s64>(stride);
            }
        }
        sizing_last_streams[index] = address;
    }
    if (is_indexed) {
        const auto& index_buffer = draw_state.index_buffer;
        const u64 format = static_cast<u32>(index_buffer.format);
        strict = Mix(strict, index_buffer.StartAddress() ^ (format << 56));
        vertex_index_part = Mix(vertex_index_part, index_buffer.StartAddress() ^ (format << 56));
        loose = Mix(loose, index_buffer.EndAddress() ^ (format << 56));
        const s64 moved = static_cast<s64>(index_buffer.StartAddress() - sizing_last_index);
        foldable &= moved % static_cast<s64>(index_buffer.FormatSizeInBytes()) == 0;
        sizing_last_index = index_buffer.StartAddress();
    }
    if (!foldable) {
        loose = Mix(loose, ++sizing_unique); // ends a loose run
    }
    // A multi-draw call shares the instance count and first instance.
    const u64 instances = (u64{draw_state.instance_count} << 32) | draw_state.base_instance;
    strict = Mix(strict, instances);
    loose = Mix(loose, instances);
    // Dirty flags raised since the previous draw consumed its own, besides the vertex and index
    // buffer ones: any 3D register change the hashes above could miss.
    using DirtyFlags = Tegra::Engines::Maxwell3D::DirtyState::Flags;
    static const DirtyFlags buffer_flags = [] {
        DirtyFlags flags;
        flags.set(VideoCommon::Dirty::NullEntry);
        for (u32 flag = VideoCommon::Dirty::VertexBuffers; flag <= VideoCommon::Dirty::IndexBuffer;
             ++flag) {
            flags.set(flag);
        }
        return flags;
    }();
    const bool dirty_raised =
        ((sizing_dirty_at_start & ~sizing_dirty_after_last) & ~buffer_flags).any();
    sizing_dirty_after_last = maxwell3d->dirty.flags;
    u64 params = Mix(static_cast<u64>(draw_state.topology), is_indexed ? 1 : 0);
    params = Mix(params, (u64{draw_state.vertex_buffer.first} << 32) | draw_state.vertex_buffer.count);
    params = Mix(params, (u64{draw_state.index_buffer.first} << 32) | draw_state.index_buffer.count);
    params = Mix(params, (u64{draw_state.base_index} << 32) | draw_state.base_instance);
    params = Mix(params, draw_state.instance_count);
    parts[Sizing::PartVertexIndex] = vertex_index_part;
    parts[Sizing::PartParams] = params;
    replay_sizer.NoteParts(parts);
    replay_sizer.OnDraw(framebuffer, strict, loose, params,
                        std::exchange(sizing_uniform_written, false), dirty_raised,
                        pipeline.Key().Hash(),
                        prepare_ns, VideoCommon::Nx2Profile::Now());
}

GraphicsPipeline* RasterizerVulkan::TakeReusableDraw(bool is_indexed, bool is_indirect) {
    namespace FastDraw = VideoCommon::Nx2FastDraw;
    const ReusableDraw draw = std::exchange(reusable_draw, ReusableDraw{});
    const FastDraw::Delta delta = std::exchange(FastDraw::g_delta, FastDraw::Delta{});
    sizing_uniform_written |= !delta.Empty(); // DUFOLIUM_PASS_REPLAY_SIZING
    // Coverage: what changed since the previous draw, whichever path this draw takes.
    const u32 change_mask =
        FastDraw::g_coverage ? FastDraw::g_change_mask.exchange(0, std::memory_order_relaxed) : 0;
    const auto note_changed = [&] {
        if (FastDraw::g_coverage) {
            ++fast_draw_stats.change_masks[change_mask];
            broken_change_mask = change_mask;
            broken_for_coverage = true;
            broken_candidate = draw.pipeline;
        }
    };
    const auto full = [&](FullDraw reason) -> GraphicsPipeline* {
        ++fast_draw_stats.full[static_cast<size_t>(reason)];
        last_full_reason = reason;
        return nullptr;
    };
    if (draw.pipeline == nullptr) {
        return full(FullDraw::NoCandidate);
    }
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    if (is_indirect || draw.is_indexed != is_indexed || draw.maxwell3d != maxwell3d ||
        draw.topology != draw_state.topology || !draw_state.inline_index_draw_indexes.empty() ||
        frame_dump.Capturing()) {
        return full(FullDraw::Kind);
    }
    if (draw.serial != FastDraw::Serial()) {
        const u32 last_break = FastDraw::g_last_break.load(std::memory_order_relaxed);
        ++fast_draw_stats.breaks[last_break & 0xff];
        if (const u32 method = last_break >> 8; method < Maxwell::NUM_REGS) {
            ++fast_draw_stats.break_methods[method];
        }
        if (VideoCommon::Nx2Profile::Enabled()) {
            broken_candidate = draw.pipeline;
            broken_last_break = last_break;
        }
        note_changed();
        return full(FullDraw::StateChanged);
    }
    if (draw.map_serial != gpu_memory->MapSerial()) {
        ++fast_draw_stats.breaks[static_cast<size_t>(FastDraw::Reason::Map)];
        note_changed();
        return full(FullDraw::StateChanged);
    }
    if (draw.tick != scheduler.CurrentTick()) {
        return full(FullDraw::Submitted);
    }
    if (draw.render_pass != scheduler.RenderPassSerial() || !scheduler.IsRenderPassActive() ||
        scheduler.BoundGraphicsPipeline() != draw.pipeline) {
        return full(FullDraw::RenderPass);
    }
    if (delta.vertex_input && !draw.pipeline->HasDynamicVertexInput()) {
        // PERF-51: an attribute format changed and this pipeline bakes them in.
        return full(FullDraw::StateChanged);
    }
    if (!draw.pipeline->TakesDeltaDraws()) {
        ++fast_draw_stats.delta_blockers[static_cast<size_t>(draw.pipeline->DeltaDrawBlocker())];
        return full(FullDraw::DeltaPipeline);
    }
    const auto& handles = draw.pipeline->HandleConstantBuffers();
    for (size_t stage = 0; stage < handles.size() && !delta.Empty(); ++stage) {
        if ((delta.binds[stage] & handles[stage]) != 0) {
            return full(FullDraw::HandleBind);
        }
        if (delta.num_writes == 0) {
            continue;
        }
        const auto& cbufs = maxwell3d->state.shader_stages[stage].const_buffers;
        for (u32 mask = handles[stage]; mask != 0; mask &= mask - 1) {
            const u32 slot = std::countr_zero(mask);
            const auto& cbuf = cbufs[slot];
            FastDraw::DeviceSpans& spans = handle_spans[stage][slot];
            spans.Update(*gpu_memory, cbuf.address, cbuf.size);
            if (delta.Reaches(cbuf.address, cbuf.size, spans)) {
                return full(FullDraw::HandleData);
            }
        }
    }
    taken_draw = draw;
    return draw.pipeline;
}

bool RasterizerVulkan::DeltaStillHolds(u64 serial, u64 map_serial) {
    const auto full = [&](FullDraw reason) {
        ++fast_draw_stats.full[static_cast<size_t>(reason)];
        last_full_reason = reason;
        return false;
    };
    // TakeReusableDraw ran before the caches were locked, while other threads could still write,
    // unmap or delete what the delta draw keeps.
    if (taken_draw.serial != serial || taken_draw.map_serial != map_serial) {
        return full(FullDraw::StateChanged);
    }
    if (taken_draw.tick != scheduler.CurrentTick()) {
        return full(FullDraw::Submitted);
    }
    if (taken_draw.render_pass != scheduler.RenderPassSerial() || !scheduler.IsRenderPassActive()) {
        return full(FullDraw::RenderPass);
    }
    // A delta draw prepares none of the images it samples: one with an upload pending or a newer
    // alias to copy in (a render target aliasing it, written by the draw before) needs Configure.
    if (taken_draw.pipeline->DeltaImagesChange()) {
        return full(FullDraw::SampledImages);
    }
    return true;
}

void RasterizerVulkan::NoteResolvedDraw(GraphicsPipeline* pipeline, bool is_indexed,
                                        bool is_indirect, u64 serial, u64 map_serial) {
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    const auto topology = draw_state.topology;
    const auto ineligible = [&]() -> std::optional<Ineligible> {
        if (is_indirect) return Ineligible::Indirect;
        if (mesh_draw) return Ineligible::Mesh;
        if (!pipeline->IsBuilt()) return Ineligible::NotBuilt;
        if (pipeline->WritesImages()) return Ineligible::WritesImages;
        if (maxwell3d->regs.transform_feedback_enabled != 0) return Ineligible::TransformFeedback;
        if (!draw_state.inline_index_draw_indexes.empty()) return Ineligible::InlineIndex;
        if (topology == Maxwell::PrimitiveTopology::Quads ||
            topology == Maxwell::PrimitiveTopology::QuadStrip) {
            return Ineligible::Quads;
        }
        if (buffer_cache_runtime.AnyVertexRepacked()) return Ineligible::Repacked;
        if (!scheduler.IsRenderPassActive()) return Ineligible::NoRenderPass;
        if (scheduler.BoundGraphicsPipeline() != pipeline) return Ineligible::PipelineNotBound;
        if (!VideoCommon::GpuSplit::CanReuseDrawState()) return Ineligible::OffBackThread;
        return std::nullopt;
    }();
    if (ineligible) {
        ++fast_draw_stats.ineligible[static_cast<size_t>(*ineligible)];
        return;
    }
    reusable_draw = ReusableDraw{
        .pipeline = pipeline,
        .maxwell3d = maxwell3d,
        .serial = serial,
        .map_serial = map_serial,
        .tick = scheduler.CurrentTick(),
        .render_pass = scheduler.RenderPassSerial(),
        .topology = topology,
        .is_indexed = is_indexed,
    };
}

void RasterizerVulkan::ReportFastDraws() {
    const u64 now = VideoCommon::Nx2Profile::Now();
    FastDrawStats& stats = fast_draw_stats;
    if (stats.window_start == 0) {
        stats.window_start = now;
        return;
    }
    if (now - stats.window_start < 10'000'000'000ULL) {
        return;
    }
    // Logged only with DUFOLIUM_GPU_PROFILE, DUFOLIUM_FAST_DRAW_VERIFY or _COVERAGE.
    if (!VideoCommon::Nx2Profile::Enabled() && !fast_draw_verify &&
        !VideoCommon::Nx2FastDraw::g_coverage) {
        stats = FastDrawStats{.window_start = now};
        return;
    }
    const double seconds = static_cast<double>(now - stats.window_start) / 1e9;
    const auto per_second = [&](FullDraw reason) {
        return static_cast<double>(stats.full[static_cast<size_t>(reason)]) / seconds;
    };
    LOG_INFO(Render_Vulkan,
             "Fast draw per second: {:.0f} delta | full: {:.0f} after an ineligible draw, {:.0f} "
             "different kind, {:.0f} state changed, {:.0f} after a submit, {:.0f} render pass or "
             "pipeline changed, {:.0f} pipeline takes no delta draws, {:.0f} handle buffer bound, "
             "{:.0f} handle data written, {:.0f} sampled image to prepare",
             static_cast<double>(stats.delta) / seconds, per_second(FullDraw::NoCandidate),
             per_second(FullDraw::Kind), per_second(FullDraw::StateChanged),
             per_second(FullDraw::Submitted), per_second(FullDraw::RenderPass),
             per_second(FullDraw::DeltaPipeline), per_second(FullDraw::HandleBind),
             per_second(FullDraw::HandleData), per_second(FullDraw::SampledImages));
    if (VideoCommon::Nx2FastDraw::PerfTopology()) {
        LOG_INFO(Render_Vulkan,
                 "Fast draw TOPOLOGY per second: {:.0f} topology_override writes kept reuse",
                 static_cast<double>(std::exchange(VideoCommon::Nx2FastDraw::g_topology_kept, 0)) /
                     seconds);
    }
    if (VideoCommon::Nx2FastDraw::PerfMore()) {
        LOG_INFO(Render_Vulkan,
                 "Fast draw PERF-31 per second: {:.0f} counter resets kept reuse, {:.0f} vertex "
                 "stride writes kept reuse (strides dynamic: {})",
                 static_cast<double>(std::exchange(VideoCommon::Nx2FastDraw::g_report_resets_kept, 0)) /
                     seconds,
                 static_cast<double>(std::exchange(VideoCommon::Nx2FastDraw::g_strides_kept, 0)) /
                     seconds,
                 VideoCommon::Nx2FastDraw::g_dynamic_vertex_strides);
    }
    if (VideoCommon::Nx2FastDraw::PerfMmeAddress()) {
        LOG_INFO(Render_Vulkan,
                 "Fast draw PERF-28b per second: {:.0f} macro DMA read address writes kept reuse",
                 static_cast<double>(std::exchange(VideoCommon::Nx2FastDraw::g_mme_address_kept, 0)) /
                     seconds);
    }
    if (VideoCommon::Nx2FastDraw::PerfVertexBase()) {
        LOG_INFO(Render_Vulkan,
                 "Fast draw PERF-28 per second: {:.0f} vertex_id_base changes kept reuse, {:.0f} "
                 "delta ranges past the old 16",
                 static_cast<double>(std::exchange(VideoCommon::Nx2FastDraw::g_vertex_base_kept, 0)) /
                     seconds,
                 static_cast<double>(std::exchange(VideoCommon::Nx2FastDraw::g_delta_ranges_extra, 0)) /
                     seconds);
    }
    if (VideoCommon::Nx2FastDraw::PerfQueries() || VideoCommon::Nx2FastDraw::PerfAttribs()) {
        LOG_INFO(Render_Vulkan,
                 "Fast draw PERF-50/51 per second: {:.0f} counter reports, {:.0f} render enables, "
                 "{:.0f} attribute formats kept reuse (attribute formats dynamic: {})",
                 static_cast<double>(std::exchange(VideoCommon::Nx2FastDraw::g_queries_kept, 0)) / seconds,
                 static_cast<double>(std::exchange(VideoCommon::Nx2FastDraw::g_render_enables_kept, 0)) /
                     seconds,
                 static_cast<double>(std::exchange(VideoCommon::Nx2FastDraw::g_attribs_kept, 0)) / seconds,
                 VideoCommon::Nx2FastDraw::g_dynamic_vertex_input);
    }
    if (VideoCommon::Nx2FastDraw::PerfCpuHeaders()) {
        LOG_INFO(Render_Vulkan,
                 "Fast draw PERF-70 per second: {:.0f} CPU writes to texture or sampler headers "
                 "ended reuse",
                 static_cast<double>(
                     VideoCommon::Nx2FastDraw::g_cpu_header_breaks.exchange(0)) /
                     seconds);
    }
    if (VideoCommon::Nx2FastDraw::PerfRegCount()) {
        LOG_INFO(Render_Vulkan, "Fast draw PERF-49 per second: {:.0f} register count writes kept reuse",
                 static_cast<double>(std::exchange(VideoCommon::Nx2FastDraw::g_regcount_kept, 0)) /
                     seconds);
    }
    static constexpr std::array<const char*, static_cast<size_t>(Ineligible::Count)>
        ineligible_names{"indirect",       "mesh",          "not built",     "writes images",
                         "transform feedback", "inline index", "quads",       "repacked vertices",
                         "no render pass", "pipeline not bound", "thread ownership gate"};
    std::string ineligible;
    for (size_t reason = 0; reason < stats.ineligible.size(); ++reason) {
        if (stats.ineligible[reason] != 0) {
            ineligible += fmt::format(" {} {:.0f}", ineligible_names[reason],
                                      static_cast<double>(stats.ineligible[reason]) / seconds);
        }
    }
    const auto micros = [&](DrawPath path) {
        const size_t index = static_cast<size_t>(path);
        return stats.prepare_draws[index] == 0
                   ? 0.0
                   : static_cast<double>(stats.prepare_ns[index]) / 1e3 /
                         static_cast<double>(stats.prepare_draws[index]);
    };
    const u64 all_draws = stats.prepare_draws[0] + stats.prepare_draws[1];
    const u64 all_ns = stats.prepare_ns[0] + stats.prepare_ns[1];
    static constexpr std::array<const char*,
                                static_cast<size_t>(GraphicsPipeline::DeltaBlocker::Count)>
        blocker_names{"none", "writes images", "mesh", "computed handles", "not configured"};
    std::string blockers;
    for (size_t blocker = 0; blocker < stats.delta_blockers.size(); ++blocker) {
        if (stats.delta_blockers[blocker] != 0) {
            blockers += fmt::format(" {} {:.0f}", blocker_names[blocker],
                                    static_cast<double>(stats.delta_blockers[blocker]) / seconds);
        }
    }
    ineligible += " | pipelines without delta draws:" + (blockers.empty() ? std::string{" none"} : blockers);
    LOG_INFO(Render_Vulkan,
             "Fast draw ineligible per second:{} | prepare us per draw: full {:.2f}, delta {:.2f}, "
             "all {:.2f} ({:.0f} draws/s)",
             ineligible, micros(DrawPath::Full), micros(DrawPath::Delta),
             all_draws == 0 ? 0.0 : static_cast<double>(all_ns) / 1e3 / static_cast<double>(all_draws),
             static_cast<double>(all_draws) / seconds);
    if (fast_draw_verify) {
        LOG_INFO(Render_Vulkan,
                 "Fast draw verify per second: {:.0f} checked, {:.0f} pipeline mismatches, {:.0f} "
                 "view or sampler mismatches, {:.0f} kept buffer binding mismatches (totals {} {} "
                 "{} {})",
                 static_cast<double>(stats.verified) / seconds,
                 static_cast<double>(stats.pipeline_mismatches) / seconds,
                 static_cast<double>(stats.view_mismatches) / seconds,
                 static_cast<double>(stats.binding_mismatches) / seconds, stats.verified,
                 stats.pipeline_mismatches, stats.view_mismatches, stats.binding_mismatches);
    }
    std::string breaks;
    for (size_t reason = 0; reason < stats.breaks.size(); ++reason) {
        if (stats.breaks[reason] != 0) {
            breaks += fmt::format(" {} {:.0f}", VideoCommon::Nx2FastDraw::reason_names[reason],
                                  static_cast<double>(stats.breaks[reason]) / seconds);
        }
    }
    std::vector<std::pair<u32, u32>> methods;
    for (u32 method = 1; method < stats.break_methods.size(); ++method) {
        if (stats.break_methods[method] != 0) {
            methods.emplace_back(stats.break_methods[method], method);
        }
    }
    const size_t shown = std::min<size_t>(methods.size(), 12);
    std::partial_sort(methods.begin(), methods.begin() + shown, methods.end(), std::greater{});
    std::string top;
    for (size_t i = 0; i < shown; ++i) {
        top += fmt::format(" {:#x}:{:.0f}", methods[i].second,
                           static_cast<double>(methods[i].first) / seconds);
    }
    LOG_INFO(Render_Vulkan, "Fast draw state changes per second by last break:{} | by method:{}",
             breaks, top);
    {
        std::vector<std::pair<u32, u32>> same;
        for (u32 method = 1; method < stats.same_pipeline_methods.size(); ++method) {
            if (stats.same_pipeline_methods[method] != 0) {
                same.emplace_back(stats.same_pipeline_methods[method], method);
            }
        }
        const size_t same_shown = std::min<size_t>(same.size(), 12);
        std::partial_sort(same.begin(), same.begin() + same_shown, same.end(), std::greater{});
        std::string same_top;
        for (size_t i = 0; i < same_shown; ++i) {
            same_top += fmt::format(" {:#x}:{:.0f}", same[i].second,
                                    static_cast<double>(same[i].first) / seconds);
        }
        LOG_INFO(Render_Vulkan,
                 "Fast draw state changes per second that found the same pipeline: {:.0f} | by "
                 "method:{}",
                 static_cast<double>(stats.same_pipeline) / seconds, same_top);
    }
    if (VideoCommon::Nx2FastDraw::g_coverage) {
        ReportFastDrawCoverage(seconds);
    }
    stats = FastDrawStats{.window_start = now};
}

void RasterizerVulkan::ReportFastDrawCoverage(double seconds) {
    const FastDrawStats& stats = fast_draw_stats;
    const u64 presents = Common::HangReport::g_presents.load(std::memory_order_relaxed);
    const u64 frames = presents - std::exchange(coverage_presents_start, presents);
    u64 full_draws = 0;
    for (const u64 count : stats.full) {
        full_draws += count;
    }
    const u64 draws = stats.delta + full_draws;
    const auto micros = [&](DrawPath path) {
        const size_t index = static_cast<size_t>(path);
        return stats.prepare_draws[index] == 0
                   ? 0.0
                   : static_cast<double>(stats.prepare_ns[index]) / 1e3 /
                         static_cast<double>(stats.prepare_draws[index]);
    };
    const double full_us = micros(DrawPath::Full);
    const double delta_us = stats.prepare_draws[static_cast<size_t>(DrawPath::Delta)] != 0
                                ? micros(DrawPath::Delta)
                                : full_us;
    const double saved_us = (std::max)(full_us - delta_us, 0.0);
    const double fps = static_cast<double>(frames) / seconds;
    const double frame_ms = fps > 0 ? 1000.0 / fps : 0.0;
    const double per_frame = frames != 0 ? 1.0 / static_cast<double>(frames) : 0.0;
    const double prepare_ms =
        static_cast<double>(stats.prepare_ns[0] + stats.prepare_ns[1]) / 1e6;
    u64 changed = 0;
    for (const auto& [mask, count] : stats.change_masks) {
        changed += count;
    }
    u64 same = 0;
    for (const auto& [mask, count] : stats.same_pipeline_masks) {
        same += count;
    }
    // Ceiling: draws moved onto the delta path save (full - delta) prepare time each, on the
    // back thread; the FPS figure assumes the back thread bounds the frame.
    const auto ceiling = [&](u64 moved) {
        const double ms_per_frame = static_cast<double>(moved) * saved_us / 1e3 * per_frame;
        const double new_fps =
            frame_ms > ms_per_frame && ms_per_frame > 0 ? 1000.0 / (frame_ms - ms_per_frame) : fps;
        return fmt::format("{} draws, {:.2f} ms a frame, {:.1f} -> {:.1f} FPS", moved,
                           ms_per_frame, fps, new_fps);
    };
    LOG_INFO(Render_Vulkan,
             "Fast draw coverage in {:.1f} s: {} frames ({:.1f} FPS, {:.2f} ms), {} draws ({:.0f} "
             "a frame), {} delta ({:.1f}%) | prepare us a draw: full {:.2f}, delta {:.2f}; prepare "
             "{:.2f} ms a frame ({:.0f}% of the frame) | full after a state change {} ({:.0f} a "
             "frame), {} of them found the same pipeline | ceiling if all same-pipeline draws went "
             "delta: {}",
             seconds, frames, fps, frame_ms, draws, static_cast<double>(draws) * per_frame,
             stats.delta, draws != 0 ? 100.0 * static_cast<double>(stats.delta) / static_cast<double>(draws) : 0.0,
             full_us, delta_us, prepare_ms * per_frame,
             frame_ms > 0 ? 100.0 * prepare_ms * per_frame / frame_ms : 0.0, changed,
             static_cast<double>(changed) * per_frame, same, ceiling(same));
    static constexpr std::array<const char*, static_cast<size_t>(FullDraw::Count)> full_names{
        "after an ineligible draw", "different kind", "state changed", "after a submit",
        "render pass or pipeline changed", "pipeline takes no delta draws", "handle buffer bound",
        "handle data written", "sampled image to prepare"};
    std::string misses;
    for (size_t reason = 0; reason < stats.full.size() && reason < full_names.size(); ++reason) {
        if (stats.full[reason] != 0) {
            misses += fmt::format("{}{} {:.0f}", misses.empty() ? "" : ", ", full_names[reason],
                                  static_cast<double>(stats.full[reason]) * per_frame);
        }
    }
    LOG_INFO(Render_Vulkan, "Fast draw coverage misses a frame by reason: {}", misses);
    // Full-path prepare cost by why the draw went full, and by the path the draw before took:
    // tells a costlier full path (every full draw slower) from a selection effect (the cheap
    // full draws moved to delta) and from deferred work (a full draw after a delta draw redoes
    // what the delta draws skipped).
    const auto us_of = [](u64 ns, u64 n) {
        return n == 0 ? 0.0 : static_cast<double>(ns) / 1e3 / static_cast<double>(n);
    };
    std::string by_reason;
    for (size_t reason = 0; reason < stats.full_reason_draws.size() && reason < full_names.size();
         ++reason) {
        if (stats.full_reason_draws[reason] != 0) {
            by_reason += fmt::format("{}{} {:.2f} us x {:.0f}", by_reason.empty() ? "" : ", ",
                                     full_names[reason],
                                     us_of(stats.full_reason_ns[reason],
                                           stats.full_reason_draws[reason]),
                                     static_cast<double>(stats.full_reason_draws[reason]) *
                                         per_frame);
        }
    }
    LOG_INFO(Render_Vulkan,
             "Fast draw coverage full prepare by reason (us a draw x draws a frame): {} | after "
             "a full draw {:.2f} us x {:.0f}, after a delta draw {:.2f} us x {:.0f}",
             by_reason, us_of(stats.full_after_ns[0], stats.full_after_draws[0]),
             static_cast<double>(stats.full_after_draws[0]) * per_frame,
             us_of(stats.full_after_ns[1], stats.full_after_draws[1]),
             static_cast<double>(stats.full_after_draws[1]) * per_frame);
    // Per change kind: draws it alone kept off the fast path (the only change since the previous
    // draw) with the same pipeline found again, and draws it was part of.
    constexpr u32 Kinds = 8 + static_cast<u32>(VideoCommon::Nx2FastDraw::Reason::Count);
    std::string kinds;
    for (u32 bit = 0; bit < Kinds; ++bit) {
        u64 involved = 0;
        u64 involved_same = 0;
        for (const auto& [mask, count] : stats.change_masks) {
            involved += ((mask >> bit) & 1) != 0 ? count : 0;
        }
        for (const auto& [mask, count] : stats.same_pipeline_masks) {
            involved_same += ((mask >> bit) & 1) != 0 ? count : 0;
        }
        if (involved == 0) {
            continue;
        }
        const auto alone_it = stats.same_pipeline_masks.find(1U << bit);
        const u64 alone = alone_it != stats.same_pipeline_masks.end() ? alone_it->second : 0;
        kinds += fmt::format("{}{}: in {:.0f} a frame ({:.0f} same pipeline), alone and same "
                             "pipeline {}",
                             kinds.empty() ? "" : " | ", ChangeMaskName(1U << bit),
                             static_cast<double>(involved) * per_frame,
                             static_cast<double>(involved_same) * per_frame, ceiling(alone));
    }
    LOG_INFO(Render_Vulkan, "Fast draw coverage by change: {}", kinds);
    std::vector<std::pair<u64, u32>> top;
    for (const auto& [mask, count] : stats.same_pipeline_masks) {
        top.emplace_back(count, mask);
    }
    const size_t shown = (std::min)(top.size(), size_t{10});
    std::partial_sort(top.begin(), top.begin() + static_cast<std::ptrdiff_t>(shown), top.end(),
                      std::greater{});
    std::string sets;
    for (size_t i = 0; i < shown; ++i) {
        sets += fmt::format("{}{} {:.0f}", i == 0 ? "" : ", ", ChangeMaskName(top[i].second),
                            static_cast<double>(top[i].first) * per_frame);
    }
    LOG_INFO(Render_Vulkan, "Fast draw coverage same-pipeline change sets a frame: {}", sets);
}

// Experimental adaptation of PokeDinner commit 76df4591a747: execute the reset shader's
// indirect record writes on the host until general GPU-address translation is available.
bool RasterizerVulkan::TryNx2IndirectReset(bool is_indexed, u32 instance_count) {
    static const bool enabled = [] {
        const char* value = std::getenv("DUFOLIUM_RESETFIX");
        return !value || std::string_view{value} != "0";
    }();
    const auto& regs = maxwell3d->regs;
    const auto& draw = maxwell3d->draw_manager.draw_state;
    if (!enabled || is_indexed || instance_count != 1 || regs.IsMeshEnabled() ||
        draw.topology != Maxwell::PrimitiveTopology::Points ||
        !maxwell3d->GetNativeMacroEngine().native_turing) {
        return false;
    }
    const GPUVAddr program =
        (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
    std::array<u32, VideoCommon::NativeIndirectReset::Program.size()> code{};
    if (!gpu_memory->IsFullyMappedRange(program + 128, sizeof(code))) {
        return false;
    }
    gpu_memory->ReadBlock(program + 128, code.data(), sizeof(code));
    if (!VideoCommon::NativeIndirectReset::Matches(code)) {
        return false;
    }
    VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::IndirectReset);
    FlushWork();
    gpu_memory->FlushCaching();
    const auto reject = [](std::string_view reason) {
        static u32 reported_rejections{};
        if (reported_rejections++ < 8) {
            LOG_WARNING(HW_GPU, "Experimental indirect reset skipped: {}", reason);
        }
        return false;
    };
    const auto in_gpu_range = [this](u64 address, size_t size) {
        return size != 0 && address <= (std::numeric_limits<u64>::max)() - size &&
               gpu_memory->IsWithinGPUAddressRange(address) &&
               gpu_memory->IsWithinGPUAddressRange(address + size - 1);
    };
    const auto& cbuf = maxwell3d->state.shader_stages[0].const_buffers[0];
    if (!cbuf.enabled || cbuf.size < 0x120 || !in_gpu_range(cbuf.address, 0x120) ||
        !gpu_memory->IsFullyMappedRange(cbuf.address + 0x110, 16)) {
        return reject("descriptor unavailable");
    }
    std::array<u64, 2> descriptor{};
    gpu_memory->ReadBlock(cbuf.address + 0x110, descriptor.data(), sizeof(descriptor));
    const u64 list = descriptor[0];
    const u64 first = draw.vertex_buffer.first;
    const u64 count = draw.vertex_buffer.count;
    const auto range = VideoCommon::IndirectResetRange(list, static_cast<u32>(descriptor[1]),
                                                        first, count);
    if (!range || !in_gpu_range(range->begin, range->size) ||
        !gpu_memory->IsFullyMappedRange(range->begin, range->size)) {
        return reject("list outside mapped descriptor");
    }
    std::vector<u64> pointers(count);
    gpu_memory->ReadBlock(range->begin, pointers.data(), range->size);
    static constexpr std::array<u32, 5> record{0, 1, 0, 0, 0};
    for (const u64 pointer : pointers) {
        if (!pointer) {
            return reject("record is null");
        }
        if (!in_gpu_range(pointer, sizeof(record)) ||
            !gpu_memory->IsFullyMappedRange(pointer, sizeof(record))) {
            return reject("record not mapped");
        }
        if (pointer < range->begin + range->size && range->begin < pointer + sizeof(record)) {
            return reject("record overlaps pointer list");
        }
        const auto segments = gpu_memory->GetSubmappedRange(pointer, sizeof(record));
        if (segments.size() != 1 || segments[0].first != pointer ||
            segments[0].second != sizeof(record)) {
            return reject("record crosses a mapping boundary");
        }
    }
    const std::span<const u8> bytes{reinterpret_cast<const u8*>(record.data()), sizeof(record)};
    for (const u64 pointer : pointers) {
        AccelerateInlineToMemory(pointer, bytes.size(), bytes);
    }
    static u32 reported{};
    if (reported++ < 5) {
        LOG_INFO(HW_GPU, "Experimental indirect reset: {} records", count);
    }
    gpu.TickWork();
    return true;
}

const GraphicsPipeline* RasterizerVulkan::DrawPipeline() {
    if (prepared_pipeline == nullptr ||
        !Common::HotSwitch::On(Common::HotSwitch::Id::PipelineOnce)) {
        return pipeline_cache.CurrentGraphicsPipeline();
    }
    Common::HotSwitch::Used(Common::HotSwitch::Id::PipelineOnce);
    if (VideoCommon::Nx2Perf::Verify()) [[unlikely]] {
        static u64 checked{};
        static u64 mismatches{};
        ++checked;
        if (pipeline_cache.CurrentGraphicsPipeline() != prepared_pipeline) {
            ++mismatches;
        }
        if ((checked & 0xffff) == 0) {
            LOG_INFO(Render_Vulkan,
                     "Pipeline once (DUFOLIUM_PERF_PIPELINE_ONCE) verify: {} draws checked, {} "
                     "with another pipeline from a second lookup (must be 0)",
                     checked, mismatches);
        }
    }
    return prepared_pipeline;
}

namespace {
/// DUFOLIUM_BINDLESS_FALLBACK_METER=1 (log only, off by default): links the shaders that bind
/// bindless samples through the legacy handle fallback to the draws that use them. Per second: a
/// summary line, and for the 8 most drawn pipelines with such a shader the draws, the shader's
/// guest start address (the one in the "Bindless handle fallback:" translation line), its sample
/// counts and what the first fallback sample's handle word named at the last draw.
[[nodiscard]] bool BindlessFallbackMeterOn() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_BINDLESS_FALLBACK_METER");
        const bool enabled = value != nullptr && value[0] == '1';
        if (value != nullptr) {
            LOG_INFO(Render_Vulkan,
                     "Bindless fallback meter: {} (DUFOLIUM_BINDLESS_FALLBACK_METER={}), draws of "
                     "pipelines whose shaders use the handle fallback, once a second",
                     enabled ? "on" : "off", value);
        }
        return enabled;
    }();
    return on;
}

struct BindlessFallbackMeter {
    struct Slot {
        u32 last_raw{};
        u32 changes{}; ///< Changes of the handle word between this pipeline's draws, this period
        bool read{};
        std::string bound;
    };
    struct Entry {
        u64 draws{};
        u64 total{};
        std::array<std::array<Slot, 8>, 5> slots{};
        std::string shaders;
    };
    std::unordered_map<u64, Entry> entries;
    u64 period_draws{};
    std::chrono::steady_clock::time_point period_start{std::chrono::steady_clock::now()};
};
BindlessFallbackMeter g_bindless_fallback_meter;

void NoteBindlessFallbackDraw(const GraphicsPipeline& pipeline,
                              const Tegra::Engines::Maxwell3D& maxwell3d,
                              const Tegra::MemoryManager& gpu_memory) {
    auto& meter = g_bindless_fallback_meter;
    const u32 mask = pipeline.BindlessFallbackStages();
    auto [it, is_new] = meter.entries.try_emplace(pipeline.Key().Hash());
    auto& entry = it->second;
    ++entry.draws;
    ++entry.total;
    ++meter.period_draws;
    const auto& regs = maxwell3d.regs;
    const bool via_header_index =
        regs.sampler_binding == Tegra::Engines::Maxwell3D::Regs::SamplerBinding::ViaHeaderBinding;
    for (size_t stage = 0; stage < entry.slots.size(); ++stage) {
        if ((mask & (1U << stage)) == 0) {
            continue;
        }
        const Shader::Info& info = pipeline.StageInfo(stage);
        if (is_new) {
            entry.shaders += fmt::format(
                "{}stage {} shader at {:#x}: {} samples ({} depth-compare) from {} distinct words",
                entry.shaders.empty() ? "" : "; ", stage, info.bindless_fallback_start,
                info.bindless_fallbacks, info.bindless_fallbacks_depth,
                info.bindless_fallback_word_count);
        }
        const auto& cbufs = maxwell3d.state.shader_stages[stage].const_buffers;
        const u32 words = (std::min<u32>)(info.bindless_fallback_word_count, 8);
        for (u32 slot_index = 0; slot_index < words; ++slot_index) {
            const u32 packed = info.bindless_fallback_words[slot_index];
            const u32 offset = packed & 0xFFFFFF;
            const u32 index = (packed >> 24) & 0x7F;
            const char* const kind = (packed >> 31) != 0 ? "depth-compare" : "plain";
            auto& slot = entry.slots[stage][slot_index];
            if (index >= cbufs.size() || !cbufs[index].enabled) {
                if (!slot.read || slot.last_raw != ~u32{0}) {
                    slot.changes += slot.read ? 1 : 0;
                    slot.last_raw = ~u32{0};
                    slot.read = true;
                    slot.bound = fmt::format("c{}+{:#x} ({}): constant buffer not bound", index,
                                             offset, kind);
                }
                continue;
            }
            const u32 raw = gpu_memory.Read<u32>(cbufs[index].address + offset);
            if (slot.read && slot.last_raw == raw) {
                continue;
            }
            slot.changes += slot.read ? 1 : 0;
            slot.last_raw = raw;
            slot.read = true;
            const auto [texture_id, sampler_id] =
                Tegra::Texture::TexturePair(raw, via_header_index);
            if (texture_id > regs.tex_header.limit) {
                slot.bound = fmt::format("c{}+{:#x} ({}): word {:#x} = texture {} sampler {}: "
                                         "past the texture table (limit {})",
                                         index, offset, kind, raw, texture_id, sampler_id,
                                         regs.tex_header.limit);
                continue;
            }
            Tegra::Texture::TICEntry tic{};
            gpu_memory.ReadBlockUnsafe(regs.tex_header.Address() +
                                           u64{texture_id} * sizeof(Tegra::Texture::TICEntry),
                                       &tic, sizeof(tic));
            if (tic == Tegra::Texture::TICEntry{}) {
                slot.bound = fmt::format("c{}+{:#x} ({}): word {:#x} = texture {} sampler {}: an "
                                         "all-zero header (null)",
                                         index, offset, kind, raw, texture_id, sampler_id);
            } else {
                slot.bound = fmt::format(
                    "c{}+{:#x} ({}): word {:#x} = texture {} sampler {}: format {} type {}, "
                    "{}x{}x{} at {:#x}",
                    index, offset, kind, raw, texture_id, sampler_id,
                    static_cast<u32>(tic.format.Value()),
                    static_cast<u32>(tic.texture_type.Value()), tic.Width(), tic.Height(),
                    tic.Depth(), tic.Address());
            }
        }
    }
}

void TickBindlessFallbackMeter() {
    auto& meter = g_bindless_fallback_meter;
    const auto now = std::chrono::steady_clock::now();
    if (now - meter.period_start < std::chrono::seconds{1}) {
        return;
    }
    const double seconds = std::chrono::duration<double>(now - meter.period_start).count();
    meter.period_start = now;
    std::vector<std::pair<u64, u64>> drawn; // draws, key hash
    for (const auto& [hash, entry] : meter.entries) {
        if (entry.draws != 0) {
            drawn.emplace_back(entry.draws, hash);
        }
    }
    std::sort(drawn.rbegin(), drawn.rend());
    LOG_INFO(Render_Vulkan,
             "Bindless fallback draws, last {:.1f} s: {} draws on {} pipelines ({} such pipelines "
             "drawn since boot)",
             seconds, meter.period_draws, drawn.size(), meter.entries.size());
    for (size_t i = 0; i < (std::min<size_t>)(drawn.size(), 8); ++i) {
        const auto& entry = meter.entries[drawn[i].second];
        std::string bound;
        for (size_t stage = 0; stage < entry.slots.size(); ++stage) {
            for (const auto& slot : entry.slots[stage]) {
                if (slot.read) {
                    bound += fmt::format("{}stage {} {} ({} changes between its draws)",
                                         bound.empty() ? "" : "; ", stage, slot.bound,
                                         slot.changes);
                }
            }
        }
        LOG_INFO(Render_Vulkan,
                 "Bindless fallback pipeline {:016x}: {} draws ({:.0f}/s), {} since boot; {}; "
                 "last bound: {}",
                 drawn[i].second, entry.draws, static_cast<double>(entry.draws) / seconds,
                 entry.total, entry.shaders, bound.empty() ? "nothing read" : bound);
    }
    for (auto& [hash, entry] : meter.entries) {
        entry.draws = 0;
        for (auto& stage_slots : entry.slots) {
            for (auto& slot : stage_slots) {
                slot.changes = 0;
            }
        }
    }
    meter.period_draws = 0;
}
} // namespace

template <typename Func>
void RasterizerVulkan::PrepareDraw(bool is_indexed, Func&& draw_func, bool is_indirect) {
    const u64 prepare_tick = scheduler.CurrentTick();
    mesh_arena_used_draw = false;

    if (Common::FrameTraceSwitch::Enabled()) {
        ++trace_draws;
    }

    SCOPE_EXIT {
        gpu.TickWork();
    };
    bool submitted = false;
    SCOPE_EXIT {
        auto& native = maxwell3d->GetNativeMacroEngine();
        if (native.native_turing && !submitted) {
            native.native_execution_failed = true;
            const auto& regs = maxwell3d->regs;
            const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) |
                           regs.pipelines[1].reserved[1];
            const u64 ps = (u64{regs.pipelines[5].reserved[0] & 0xff} << 32) |
                           regs.pipelines[5].reserved[1];
            LOG_DEBUG(HW_GPU, "Native graphics draw not recorded: frame={} vs={:#x} ps={:#x}",
                      render_trace_frame, vs, ps);
        }
    };
    namespace Profile = VideoCommon::Nx2Profile;
    namespace FastDraw = VideoCommon::Nx2FastDraw;
    // Latched here, on the thread that draws: turning fast draws on starts with a full resolve,
    // and with them off nothing below runs.
    if (static bool logged_off{}; !FastDraw::Enabled() && !std::exchange(logged_off, true)) {
        LOG_INFO(Render_Vulkan, "Fast draws off: every draw resolves in full "
                                "(DUFOLIUM_FAST_DRAW_OFF, a test)");
    }
    if (const bool on = FastDraw::Enabled(); on != fast_draw_on) {
        fast_draw_on = on;
        reusable_draw = {};
        FastDraw::g_delta = {};
        fast_draw_stats = {};
    }
    fast_draw_verify = fast_draw_on && FastDraw::VerifyEnabled();
    // Prepare time per path is log only: read the clock only with the profile or coverage on
    // (two wall-clock reads a draw otherwise, measured in B167 simpleperf).
    const bool fast_draw_timed =
        fast_draw_on && (Profile::Enabled() || VideoCommon::Nx2FastDraw::g_coverage);
    const u64 fast_draw_start = fast_draw_timed ? Profile::Now() : 0;
    const u64 sizing_start =
        VideoCommon::Nx2PassReplaySizing::g_on ? Profile::Now() : 0; // log only
    if (VideoCommon::Nx2PassReplaySizing::g_on) [[unlikely]] {
        sizing_dirty_at_start = maxwell3d->dirty.flags; // before this draw consumes any
    }
    {
        Profile::Scope scope{Profile::Zone::FlushWork};
        FlushWork();
    }
    {
        // Apart from FlushWork's submissions: what the constant buffer writes cost (EXP88's target).
        Profile::Scope scope{Profile::Zone::FlushCaching};
        gpu_memory->FlushCaching();
    }
    if (frame_dump.Capturing()) {
        frame_dump.DrainIfFull();
    }

    const auto report_failure = [&](std::string_view reason) {
        TraceDrawFailure(reason);
        static std::set<std::tuple<u64, u64, std::string_view>> seen;
        const auto& regs = maxwell3d->regs;
        const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
        const u64 ps = (u64{regs.pipelines[5].reserved[0] & 0xff} << 32) | regs.pipelines[5].reserved[1];
        if (seen.size() < 64 && seen.emplace(vs, ps, reason).second) {
            LOG_WARNING(HW_GPU, "Draw skipped ({}): vs={:#x} ps={:#x} rt0={:#x} {}x{}", reason, vs, ps,
                        regs.rt[0].Address(), regs.rt[0].width, regs.rt[0].height);
        }
    };
    GraphicsPipeline* const delta_pipeline =
        fast_draw_on ? TakeReusableDraw(is_indexed, is_indirect) : nullptr;
    // DUFOLIUM_FAST_DRAW_VERIFY: resolve in full and compare with what the delta path keeps.
    GraphicsPipeline* const verify_pipeline = fast_draw_verify ? delta_pipeline : nullptr;
    GraphicsPipeline* const pipeline{delta_pipeline && !verify_pipeline ? delta_pipeline : [&] {
        Profile::Scope scope{Profile::Zone::PipelineLookup};
        return pipeline_cache.CurrentGraphicsPipeline();
    }()};
    if (pipeline != nullptr && pipeline->BindlessFallbackStages() != 0 &&
        BindlessFallbackMeterOn()) [[unlikely]] {
        NoteBindlessFallbackDraw(*pipeline, *maxwell3d, *gpu_memory);
    }
    if (const GraphicsPipeline* const candidate = std::exchange(broken_candidate, nullptr)) {
        if (candidate == pipeline && std::exchange(broken_for_coverage, false)) {
            ++fast_draw_stats.same_pipeline_masks[broken_change_mask];
        }
        if (candidate == pipeline) {
            ++fast_draw_stats.same_pipeline;
            if (const u32 method = broken_last_break >> 8; method < Maxwell::NUM_REGS) {
                ++fast_draw_stats.same_pipeline_methods[method];
            }
        }
    }
    const bool verify_views = verify_pipeline != nullptr && verify_pipeline == pipeline;
    if (verify_pipeline != nullptr) {
        ++fast_draw_stats.verified;
        fast_draw_stats.pipeline_mismatches += verify_pipeline != pipeline ? 1 : 0;
    }
    if (!pipeline) {
        report_failure("no pipeline");
        TraceRenderState(is_indexed, "no-pipeline", nullptr);
        // Mesh emulation survey: how many task/mesh draws a device without
        // VK_EXT_mesh_shader drops, how many are indirect and how many groups they launch.
        if (maxwell3d->regs.IsMeshEnabled() && !device.IsExtMeshShaderSupported()) {
            static u64 draws{}, indirect{}, groups{}, max_groups{};
            ++draws;
            if (is_indirect) {
                ++indirect;
            } else {
                const u64 count{maxwell3d->draw_manager.draw_state.vertex_buffer.count};
                groups += count;
                max_groups = std::max(max_groups, count);
            }
            if (draws == 1 || draws % 5000 == 0) {
                LOG_WARNING(Render_Vulkan,
                            "Mesh emulation survey: {} mesh draws dropped, {} indirect, {} groups "
                            "in direct ones (max {} per draw), frame {}",
                            draws, indirect, groups, max_groups, render_trace_frame);
            }
        }
        return;
    }
    if (VideoCommon::AaNetwork::BypassEnabled(Settings::GetCurrentProgramID())) {
        TrackAaTonemappedImage(*pipeline);
    }
    // DUFOLIUM_HANG_WATCH_SPLIT: a listed draw starts a submission of its own.
    const bool hang_split = HangSplitListed(pipeline->ShaderHashes()[5]);
    if (hang_split) [[unlikely]] {
        scheduler.Flush();
    }
    // Task/mesh pipelines: the draw's vertex count is the number of task workgroups.
    mesh_draw = pipeline->IsMeshPipeline();
    // DUFOLIUM_NO_MESH=1: skip task/mesh draws as before they were supported (A/B comparisons).
    // DUFOLIUM_NO_MESH_FILE=<path>: skip them while that file exists (checked every 1024 draws),
    // to compare the same scene with and without them in one run.
    static const bool no_mesh_always{std::getenv("DUFOLIUM_NO_MESH") != nullptr};
    static const char* const no_mesh_file{std::getenv("DUFOLIUM_NO_MESH_FILE")};
    static bool no_mesh{no_mesh_always};
    static u32 no_mesh_check{};
    if (no_mesh_file && (no_mesh_check++ % 1024) == 0) {
        no_mesh = std::filesystem::exists(no_mesh_file);
    }
    const bool emulated_mesh{mesh_draw && pipeline->IsEmulatedMesh()};
    if (mesh_draw &&
        (no_mesh || (!device.IsExtMeshShaderSupported() && !emulated_mesh) ||
         (emulated_mesh && is_indirect))) {
        report_failure(no_mesh         ? "DUFOLIUM_NO_MESH"
                       : emulated_mesh ? "indirect emulated mesh draw"
                                       : "no VK_EXT_mesh_shader");
        TraceRenderState(is_indexed, "mesh-skipped", nullptr);
        return;
    }
    // Skipped before anything is recorded for them, as DUFOLIUM_NO_MESH does: that geometry is
    // missing, the game keeps running. A game's task/mesh draws stalled the GPU on
    // Xclipse right after its intro. Other games keep their mesh draws.
    static constexpr Common::TitleKey TargetTitleId{0x17ab3805a57ee2e5ULL};
    if (mesh_draw && !emulated_mesh && device.HasHangingMeshDraws() &&
        Settings::GetCurrentProgramID() == TargetTitleId) {
        static bool logged{};
        if (!std::exchange(logged, true)) {
            LOG_WARNING(Render_Vulkan, "Task/mesh draws are skipped on {}",
                        device.GetModelName());
        }
        report_failure("mesh draws stall this GPU");
        TraceRenderState(is_indexed, "mesh-skipped", nullptr);
        return;
    }
    // Mesh emulation: one output block per mesh workgroup, written by the pipeline's compute
    // dispatch and drawn as groups * vertices-per-group triangle list vertices.
    mesh_emulation_groups = 0;
    mesh_emulation_vertices_per_group = 0;
    // DUFOLIUM_TEST_MESH_HOLD_BUFFERS: see MeshHoldMode. Released when this function returns,
    // which is after the draw was recorded or given up.
    const int mesh_hold{emulated_mesh ? MeshHoldMode() : 0};
    std::array<StagingBufferRef, 4> mesh_held{};
    u32 mesh_held_count{};
    u64 mesh_request_tick{};
    bool mesh_requested{}, mesh_used_arena{}, mesh_set_probe{}, mesh_set_task_probe{};
    SCOPE_EXIT {
        if (mesh_hold == 0 || !mesh_requested) [[likely]] {
            return;
        }
        for (u32 index = 0; index < mesh_held_count; ++index) {
            staging_pool.FreeDeferred(mesh_held[index]);
        }
        const u64 tick_now{scheduler.CurrentTick()};
        const bool crossed{tick_now != mesh_request_tick};
        bool restamped{};
        if (mesh_hold == 1 && crossed) {
            if (mesh_used_arena && mesh_arena_current < mesh_arenas.size() &&
                mesh_arenas[mesh_arena_current].tick == mesh_request_tick) {
                mesh_arenas[mesh_arena_current].tick = tick_now;
                restamped = true;
            }
            if (mesh_set_probe && mesh_probe.pending) {
                mesh_probe.tick = tick_now;
            }
            if (mesh_set_task_probe && mesh_task_probe.pending) {
                mesh_task_probe.tick = tick_now;
            }
        }
        g_mesh_hold.Note(mesh_hold, crossed, mesh_used_arena, restamped);
    };
    const auto mesh_request = [&](u64 size, MemoryUsage usage) {
        const bool hold{mesh_hold == 1 && mesh_held_count < mesh_held.size()};
        StagingBufferRef ref{staging_pool.Request(size, usage, hold)};
        if (hold) {
            mesh_held[mesh_held_count++] = ref;
        }
        return ref;
    };
    if (emulated_mesh) {
        // The same group count the native path hands vkCmdDrawMeshTasksEXT (MakeDrawParams:
        // the index count for indexed draws), within the device's dispatch limit.
        const auto& draw_state{maxwell3d->draw_manager.draw_state};
        const u32 groups{(std::min)(MakeDrawParams(draw_state, 1, is_indexed).num_vertices,
                                    device.GetMaxComputeWorkGroupCount()[0])};
        // Mesh emulation statistics: draws with and without groups, and the frames with any
        // groups (the game culls on the GPU and sets the counts itself).
        {
            static u64 draws{}, empty{}, total_groups{}, frames{}, frames_drawn{};
            static u64 last_frame{~0ULL};
            static bool frame_drawn{};
            if (render_trace_frame != last_frame) {
                if (last_frame != ~0ULL) {
                    ++frames;
                    frames_drawn += frame_drawn;
                }
                last_frame = render_trace_frame;
                frame_drawn = false;
            }
            ++draws;
            empty += groups == 0;
            total_groups += groups;
            frame_drawn |= groups != 0;
            if (draws % 2000 == 0) {
                LOG_INFO(Render_Vulkan,
                         "Mesh emulation draws: {} ({} with no groups), {} groups; frames with "
                         "emulated draws: {} of {}",
                         draws, empty, total_groups, frames_drawn, frames);
            }
        }
        // Read the pending probe before Request can hand its buffer out again.
        if (mesh_probe.pending && scheduler.IsFree(mesh_probe.tick)) {
            ReadMeshEmulationProbe();
        }
        // DUFOLIUM_MESH_EMULATION_PROBE=1: every 60 frames, read one draw's output back (from a
        // host-visible download buffer, as device-local ones are not mapped on every GPU).
        static const bool probe{std::getenv("DUFOLIUM_MESH_EMULATION_PROBE") != nullptr};
        const bool has_task{pipeline->MeshEmulationHasTask()};
        const bool probe_draw{probe && !has_task && !mesh_probe.pending && groups != 0 &&
                              render_trace_frame % 60 == 0};
        // With a task program the draw's groups are task workgroups. The mesh workgroups they ask
        // for are only known on the GPU, so their output goes to the submission's arena.
        const u64 block_bytes{pipeline->MeshEmulationBlockBytes()};
        StagingBufferRef output{};
        u64 bytes{};
        mesh_requested = true;
        mesh_request_tick = scheduler.CurrentTick();
        mesh_used_arena = has_task;
        if (has_task) {
            const MeshArena& arena{AcquireMeshArena()};
            mesh_arena_used_draw = true;
            bytes = arena.size;
            pipeline->SetMeshEmulationOutput(arena.output, 0, bytes, groups);
        } else {
            bytes = (std::max)(u64{groups} * block_bytes, u64{4});
            output = mesh_request(bytes, probe_draw ? MemoryUsage::Download
                                                    : MemoryUsage::DeviceLocal);
            pipeline->SetMeshEmulationOutput(output.buffer, output.offset, bytes, groups);
        }
        mesh_emulation_indirect = {};
        if (mesh_task_probe.pending && scheduler.IsFree(mesh_task_probe.tick)) {
            mesh_task_probe.pending = false;
            std::array<u32, Shader::Backend::SPIRV::MESH_EMULATION_ARGS_WORDS> words{};
            std::memcpy(words.data(), mesh_task_probe.args.data(), sizeof(words));
            LOG_INFO(Render_Vulkan,
                     "Mesh emulation task probe: {} tasks asked for {} mesh workgroups, {} "
                     "dispatched at arena word {} (arena {} words)",
                     mesh_task_probe.tasks,
                     words[Shader::Backend::SPIRV::MESH_EMULATION_ARGS_REQUESTED], words[0],
                     words[Shader::Backend::SPIRV::MESH_EMULATION_ARGS_BASE],
                     mesh_task_probe.capacity);
        }
        if (has_task && groups != 0) {
            const bool task_probe{probe && !mesh_task_probe.pending &&
                                  render_trace_frame % 60 == 0};
            const auto request = [&](u64 size, MemoryUsage usage = MemoryUsage::DeviceLocal) {
                size = (std::max)(size, u64{16});
                const StagingBufferRef ref{mesh_request(size, usage)};
                return std::make_pair(GraphicsPipeline::MeshEmulationBuffer{ref.buffer, ref.offset,
                                                                            size},
                                      ref.mapped_span.subspan(
                                          (std::min)(ref.offset, u64{ref.mapped_span.size()})));
            };
            const auto payload{
                request(u64{groups} * pipeline->MeshEmulationPayloadStride() * 4).first};
            const auto offsets{request(u64{groups} * 4).first};
            constexpr u64 args_bytes{Shader::Backend::SPIRV::MESH_EMULATION_ARGS_WORDS * 4};
            const auto [args, args_span] =
                request(args_bytes, task_probe ? MemoryUsage::Download : MemoryUsage::DeviceLocal);
            const u32 capacity_words{static_cast<u32>(
                (std::min)(bytes / 4, u64{(std::numeric_limits<u32>::max)()}))};
            if (task_probe && args_span.size() >= args_bytes) {
                mesh_set_task_probe = true;
                mesh_task_probe = {
                    .args = args_span,
                    .tick = scheduler.CurrentTick(),
                    .tasks = groups,
                    .capacity = capacity_words,
                    .pending = true,
                };
            }
            const MeshArena& arena{mesh_arenas[mesh_arena_current]};
            pipeline->SetMeshEmulationTaskBuffers(
                payload, offsets, args, {*arena.counter, 0, sizeof(u32)}, capacity_words);
            mesh_emulation_indirect = {args.buffer, args.offset};
        }
        if (probe_draw && output.mapped_span.size() >= output.offset + bytes) {
            const MeshEmulationSetup& setup{*pipeline->MeshEmulation()};
            mesh_set_probe = true;
            mesh_probe = {
                .data = output.mapped_span.subspan(output.offset, bytes),
                .tick = scheduler.CurrentTick(),
                .frame = render_trace_frame,
                .groups = groups,
                .block_words = setup.block_words,
                .vertex_lines = setup.vertex_lines,
                .max_vertices = setup.max_vertices,
                .max_primitives = setup.max_primitives,
                .primitive_vertices = setup.primitive_vertices,
                .position_lines = setup.position_lines,
                .pending = true,
            };
        } else if (probe_draw && output.mapped_span.empty()) {
            static bool warned{};
            if (!warned) {
                warned = true;
                LOG_WARNING(Render_Vulkan, "Mesh emulation probe: output buffer is not mapped");
            }
        }
        mesh_emulation_groups = groups;
        mesh_emulation_vertices_per_group = pipeline->MeshEmulationVerticesPerGroup();
    }
    std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
    // What the next draw's TakeReusableDraw compares with, read once the caches are locked: a
    // break from here on, this draw's own resolve included, ends the delta chain.
    // PERF-70: the header tables published before the serial is read, so a CPU write to them
    // from here on, during this draw's resolve included, moves the serial the next draw compares.
    maxwell3d->PublishFastDrawHeaders();
    const u64 draw_serial = FastDraw::Serial();
    const u64 draw_map_serial = gpu_memory->MapSerial();
    // update engine as channel may be different.
    pipeline->SetEngine(maxwell3d, gpu_memory);
    const u32 repack_dirty = buffer_cache_runtime.SetVertexRepackLayout(
        maxwell3d->regs, pipeline->HasDynamicVertexInput());
    if (repack_dirty) {
        auto& flags = maxwell3d->dirty.flags;
        flags[VideoCommon::Dirty::VertexBuffers] = true;
        flags[Dirty::VertexInput] = true;
        for (u32 binding = 0; binding < 32; ++binding) {
            if (repack_dirty & (1U << binding)) {
                flags[VideoCommon::Dirty::VertexBuffer0 + binding] = true;
            }
        }
    }
    if (Profile::NullRender()) [[unlikely]] {
        static u64 nulled{}, kept{}, report_start{};
        if (const u64 now = Profile::Now(); now - report_start >= 10'000'000'000ULL) {
            if (report_start != 0) {
                const double seconds = static_cast<double>(now - report_start) / 1e9;
                LOG_INFO(Render_Vulkan,
                         "Null render (DUFOLIUM_NULL_RENDER, a test): {:.0f} draws/s buffer side "
                         "only, {:.0f} draws/s in full (mesh draws)",
                         static_cast<double>(nulled) / seconds, static_cast<double>(kept) / seconds);
            }
            nulled = kept = 0;
            report_start = now;
        }
        if (!mesh_draw) {
            ++nulled;
            Common::HotSwitch::Used(Common::HotSwitch::Id::NullRender);
            // No delta chain starts from a draw that recorded nothing.
            reusable_draw = {};
            {
                Profile::Scope scope{Profile::Zone::Configure};
                pipeline->ConfigureNullRender(is_indexed);
            }
            submitted = true;
            return;
        }
        ++kept;
    }
    const bool delta_holds =
        delta_pipeline != nullptr && DeltaStillHolds(draw_serial, draw_map_serial);
    const DrawPath path = delta_holds && !verify_pipeline ? DrawPath::Delta : DrawPath::Full;
    if (path == DrawPath::Delta) {
        if (Profile::Scope scope{Profile::Zone::Configure}; !pipeline->ConfigureDelta(is_indexed)) {
            report_failure("configure failed");
            TraceRenderState(is_indexed, "configure-failed", nullptr);
            return;
        }
        ++fast_draw_stats.delta;
    } else {
        // What the delta draw would have kept: the texture buffer bindings.
        const u64 kept_bindings =
            verify_views ? buffer_cache.KeptGraphicsBindingsHash(false, false, true) : 0;
        if (fast_draw_on) {
            pipeline->CaptureNextDelta(verify_views);
            FastDraw::NoteHandlesRead(); // DUFOLIUM_CBUF_EQUAL_SKIP: before Configure reads them
        }
        if (Profile::Scope scope{Profile::Zone::Configure}; !pipeline->Configure(is_indexed)) {
            report_failure("configure failed");
            TraceRenderState(is_indexed, "configure-failed", nullptr);
            return;
        }
        if (verify_views && pipeline->DeltaMismatch()) {
            ++fast_draw_stats.view_mismatches;
        }
        if (verify_views &&
            kept_bindings != buffer_cache.KeptGraphicsBindingsHash(false, false, true)) {
            ++fast_draw_stats.binding_mismatches;
        }
    }

    TracePendingCpuWrites(false, pipeline->ShaderHashes());
    TraceRenderState(is_indexed, "configured", texture_cache.GetFramebuffer());
    if (ImageWatchEnabled()) {
        const u64 pipeline_hash = pipeline->CensusHash();
        for (const auto& sampled_image : pipeline->SampledImages()) {
            if (!sampled_image.id) {
                continue;
            }
            const auto& view = texture_cache.GetImageView(sampled_image.id);
            const Image* const backing = view.BackingImage();
            const auto& sampler = texture_cache.GetSampler(sampled_image.sampler);
            const VkSamplerCreateInfo& ci = sampler.CreateInfo();
            ImageWatchTarget target{
                .image_id = view.image_id.Value(),
                .gpu_addr = view.gpu_addr,
                .range_bytes = backing ? backing->guest_size_bytes : 0,
                .width = view.size.width,
                .height = view.size.height,
                .depth = view.size.depth,
                .layers = static_cast<u32>(view.range.extent.layers),
                .mips = static_cast<u32>(view.range.extent.levels),
                .format = static_cast<u32>(view.format),
                .samples = static_cast<u32>(view.Samples()),
                .scale = view.IsRescaled() ? Settings::values.resolution_info.up_scale : 1.0f,
            };
            if (!ImageWatchMatches(target)) {
                continue;
            }
            const VkComponentMapping swz = view.Swizzle();
            const std::string sample_extra = fmt::format(
                "stage={} tic={} view_type={} view_fmt={} swizzle=[{},{},{},{}] base_level={} "
                "levels={} base_layer={} layers={} compare={} compare_op={} min={} mag={} "
                "wrap=[{},{},{}] lod_bias={}",
                sampled_image.stage, sampled_image.tic, static_cast<u32>(view.type),
                static_cast<u32>(view.format), static_cast<u32>(swz.r), static_cast<u32>(swz.g),
                static_cast<u32>(swz.b), static_cast<u32>(swz.a), view.range.base.level,
                view.range.extent.levels, view.range.base.layer, view.range.extent.layers,
                ci.compareEnable != VK_FALSE, static_cast<u32>(ci.compareOp),
                static_cast<u32>(ci.minFilter), static_cast<u32>(ci.magFilter),
                static_cast<u32>(ci.addressModeU), static_cast<u32>(ci.addressModeV),
                static_cast<u32>(ci.addressModeW), ci.mipLodBias);
            ImageWatchSample(target, pipeline_hash, sample_extra);
            ImageWatchDump(target, pipeline_hash,
                           fmt::format("stages={:016x},{:016x},{:016x},{:016x},{:016x}",
                                       pipeline->ShaderHashes()[0], pipeline->ShaderHashes()[1],
                                       pipeline->ShaderHashes()[2], pipeline->ShaderHashes()[3],
                                       pipeline->ShaderHashes()[4]));
        }
    }
    // DUFOLIUM_WATCH_PIPELINE=<pipeline hash> (DUF-166 C): each draw with that pipeline logs what
    // it samples and its target when any of them is fresh (made this frame or the last, upload or
    // decode pending); others every 300 draws; a 10 s count. T-167: a one-draw scene pass
    // (d01e1cb92bbbce05) lit a region 0 to ~3-6 for one frame at the flash watch's flashes.
    if (IsWatchedPipeline(pipeline->Key().Hash())) {
        WatchPipelineDraw(*pipeline);
    }
    if (frame_dump.Capturing() || flash_watch.WatchesPasses()) {
        FrameDumpPass(texture_cache.GetFramebuffer());
    }
    if (flash_watch.WatchesPasses()) {
        flash_watch.NoteDraw(pipeline->ShaderHashes());
    }
    if (frame_dump.Capturing()) {
        frame_dump.NoteDraw(pipeline->ShaderHashes());
        {
            // DUF-143: which pipeline path drew, and each texture's image and address.
            std::string textures;
            for (const auto& image : pipeline->SampledImages()) {
                const ImageView& view = texture_cache.GetImageView(image.id);
                textures += fmt::format(
                    R"({}{{"stage":{},"tic":{},"image":{},"gpu_addr":"{:#x}","format":{}}})",
                    textures.empty() ? "" : ",", image.stage, image.tic, view.image_id.index,
                    view.gpu_addr, static_cast<u32>(view.format));
            }
            const auto& hashes = pipeline->ShaderHashes();
            const auto& variants = pipeline->RecordVariants();
            frame_dump.NoteDrawDetail(fmt::format(
                R"("pipeline":"{:016x}","path":"{}","origin":"{}","stages":["{:016x}","{:016x}","{:016x}","{:016x}","{:016x}","{:016x}"],"native_keys":["{:016x}","{:016x}"],"variants":["{:016x}","{:016x}"],"textures":[{}])",
                pipeline->Key().Hash(),
                pipeline->IsBuilt()       ? "full"
                : pipeline->FastLinked() ? "linked"
                                          : "unbuilt",
                pipeline->Origin(), hashes[0], hashes[1], hashes[2], hashes[3], hashes[4], hashes[5],
                pipeline->VertexNativeKey(), pipeline->FragmentNativeKey(), variants[0],
                variants[1], textures));
        }
        bool recorded = false;
        if (frame_dump.CapturingSampled()) {
            boost::container::small_vector<FrameDump::Sampled, 16> sampled;
            for (const auto& image : pipeline->SampledImages()) {
                sampled.push_back({image.stage, image.tic, &texture_cache.GetImageView(image.id),
                                   &texture_cache.GetSampler(image.sampler)});
            }
            frame_dump.SetGpuMemory(gpu_memory);
            recorded = frame_dump.NoteSampled(sampled);
        }
        if (frame_dump.CapturingBuffers()) {
            recorded |= FrameDumpBuffers(false, pipeline->ShaderHashes());
        }
        if (recorded) {
            TraceZetaPass(maxwell3d->regs, texture_cache.GetFramebuffer(), scheduler);
            scheduler.RequestRenderpass(texture_cache.GetFramebuffer());
        }
    }
    if (VideoCommon::RenderTrace::SampleFrame(render_trace_frame) && render_trace_draws <= 2048) {
        LOG_DEBUG(Render_Vulkan,
                  "Render trace pipeline: frame={} draw={} hashes={:016x} dynamic_vertex_input={}",
                  render_trace_frame, render_trace_draws, fmt::join(pipeline->ShaderHashes(), ","),
                  pipeline->HasDynamicVertexInput());
    }

    if (is_indirect && !mesh_draw && Common::FrameTraceSwitch::Enabled()) {
        static const bool readback = [] {
            const char* value = std::getenv("DUFOLIUM_INDIRECT_READBACK");
            return value && std::string_view{value} == "1";
        }();
        if (readback) {
            CaptureIndirectTrace();
        }
    }

    {
        Profile::Scope scope{Profile::Zone::DynamicState};
        UpdateDynamicStates(pipeline);
    }

    query_cache.NotifySegment(true);
    HandleTransformFeedback();
    query_cache.CounterEnable(VideoCommon::QueryType::ZPassPixelCount64, maxwell3d->regs.zpass_pixel_count_enable);
    if (maxwell3d->regs.zpass_pixel_count_enable != 0) {
        VideoCommon::Nx2DrawProfile::Count(VideoCommon::Nx2DrawProfile::g_samples.draws_counting);
    }
    {
        Profile::Scope scope{Profile::Zone::DrawRecord};
        scheduler.TraceGraphicsPipeline(pipeline->ShaderHashes());
        trace_draw_hashes = {pipeline->ShaderHashes()[1], pipeline->ShaderHashes()[5]};
        // PERF-16 (draw profile): the draw's origin and pipeline, and in a sampled frame a
        // timestamp pair around it.
        u32 profile_slot = DrawProfile::NoSlot;
        if (draw_profile.Enabled()) {
            using Origin = DrawProfile::Origin;
            draw_profile.CountOrigin(mesh_draw ? (pipeline->MeshEmulation() != nullptr
                                                      ? Origin::MeshEmulated
                                                      : Origin::NativeMesh)
                                     : is_indirect ? Origin::Indirect
                                     : is_indexed  ? Origin::Indexed
                                                   : Origin::Plain);
            const auto& state = maxwell3d->draw_manager.draw_state;
            const u64 vertices = is_indirect ? 0
                                 : is_indexed ? state.index_buffer.count
                                              : state.vertex_buffer.count;
            profile_slot = draw_profile.NoteDraw(
                pipeline->Key().Hash(), pipeline->ShaderHashes(), pipeline->VertexNativeKey(),
                pipeline->FragmentNativeKey(), vertices, profile_instances, scheduler.CurrentTick(),
                mesh_draw && pipeline->MeshEmulation() != nullptr);
            if (profile_slot != DrawProfile::NoSlot) {
                scheduler.Record([pool = draw_profile.Pool(), profile_slot](vk::CommandBuffer cmdbuf) {
                    cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, profile_slot * 2);
                });
            }
        }
        prepared_pipeline = pipeline;
        draw_func();
        prepared_pipeline = nullptr;
        // A submission ended between the start of this draw and its commands: the task arena
        // (and anything else stamped at the start) would count as free one submission early,
        // and be reset, reused or destroyed while this draw's submission still writes it.
        if (const u64 draw_tick = scheduler.CurrentTick(); draw_tick != prepare_tick)
            [[unlikely]] {
            ++prepare_tick_moved;
            if (mesh_arena_used_draw && mesh_arena_current < mesh_arenas.size() &&
                mesh_arenas[mesh_arena_current].tick != draw_tick) {
                mesh_arenas[mesh_arena_current].tick = draw_tick;
                mesh_arenas[mesh_arena_current].counted = false;
                ++mesh_arena_tick_moved;
            }
            if (prepare_tick_moved <= 16 || prepare_tick_moved % 256 == 0) {
                LOG_WARNING(Render_Vulkan,
                            "Draw prepare crossed a submission: tick {}->{}; mesh arena "
                            "restamped {} so far, prepares crossed {} so far",
                            prepare_tick, draw_tick, mesh_arena_tick_moved, prepare_tick_moved);
            }
        }
        mesh_arena_used_draw = false;
        if (profile_slot != DrawProfile::NoSlot) {
            scheduler.Record([pool = draw_profile.Pool(), profile_slot](vk::CommandBuffer cmdbuf) {
                cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool,
                                      profile_slot * 2 + 1);
            });
        }
        scheduler.NotePassDraw(pipeline->MeshEmulation() != nullptr); // PERF-11
    }
    if (VideoCommon::Nx2RenderHopProbe::g_mode != 0) [[unlikely]] {
        VideoCommon::Nx2RenderHopProbe::PostDraw(Profile::Now());
    }
    // DUFOLIUM_CBUF_WATCH=<pipeline hash> (DUF-168 A): log the watched pipeline's uniform words.
    if (const u64 cbuf_watch = CbufWatchHash(); cbuf_watch != 0 &&
                                                pipeline->Key().Hash() == cbuf_watch) {
        CbufWatchDraw(*pipeline);
    }
    // DUFOLIUM_DRAW_WATCH=<pipeline hash> (DUF-169 B): log the watched pipeline's draw state.
    if (const u64 draw_watch = DrawWatchHash(); draw_watch != 0 &&
                                                pipeline->Key().Hash() == draw_watch) {
        DrawWatchDraw(*pipeline);
    }
    // DUF-159 D: the chosen pass read back after this draw (dump only).
    if (frame_dump.Capturing() && frame_dump.RecordStep()) {
        scheduler.RequestRenderpass(texture_cache.GetFramebuffer());
    }
    submitted = true;
    buffer_cache.NoteWorkRecorded(false);
    if (hang_split) [[unlikely]] {
        HangSplitNoteDraw(*pipeline, is_indexed, is_indirect);
        scheduler.Flush();
    }
    if (VideoCommon::Nx2PassReplaySizing::g_on) [[unlikely]] {
        SizeDrawForReplay(*pipeline, is_indexed, Profile::Now() - sizing_start);
    }
    if (fast_draw_on) {
        NoteResolvedDraw(pipeline, is_indexed, is_indirect, draw_serial, draw_map_serial);
        const size_t index = static_cast<size_t>(path);
        const u64 prepare_ns = fast_draw_timed ? Profile::Now() - fast_draw_start : 0;
        fast_draw_stats.prepare_ns[index] += prepare_ns;
        ++fast_draw_stats.prepare_draws[index];
        if (VideoCommon::Nx2FastDraw::g_coverage) [[unlikely]] {
            if (path == DrawPath::Full) {
                const size_t reason = static_cast<size_t>(last_full_reason);
                fast_draw_stats.full_reason_ns[reason] += prepare_ns;
                ++fast_draw_stats.full_reason_draws[reason];
                const size_t after = previous_draw_delta ? 1 : 0;
                fast_draw_stats.full_after_ns[after] += prepare_ns;
                ++fast_draw_stats.full_after_draws[after];
            }
            previous_draw_delta = path == DrawPath::Delta;
        }
    }
    static u32 native_capture_count{};
    if (maxwell3d->GetNativeMacroEngine().native_turing &&
        native_capture_count < 16 && [] {
            static const bool capture = std::getenv("DUFOLIUM_NATIVE_DRAW_CAPTURE") != nullptr;
            return capture;
        }()) {
        const u32 capture = native_capture_count++;
        const auto prefix = fmt::format("native-draw-{}", capture);
        const auto dump = [&](const std::string& name, GPUVAddr address, size_t size) {
            if (!size || !gpu_memory->IsFullyMappedRange(address, size)) return;
            std::vector<u8> bytes(size);
            gpu_memory->ReadBlockUnsafe(address, bytes.data(), bytes.size());
            std::ofstream file(prefix + name + ".bin", std::ios::binary);
            file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            LOG_INFO(HW_GPU, "Native draw capture {}{}: address={:#x}, bytes={}, nonzero={}",
                     capture, name, address, size,
                     std::count_if(bytes.begin(), bytes.end(), [](u8 byte) { return byte != 0; }));
        };
        const auto& regs = maxwell3d->regs;
        const auto& rt = regs.rt[0];
        const size_t size = static_cast<size_t>(rt.array_pitch) * 4;
        if (size && size <= 16 * 1024 * 1024) {
            if (const auto address = gpu_memory->GpuToCpuAddress(rt.Address(), size)) {
                LOG_INFO(HW_GPU, "Native draw {} render target physical address={:#x}", capture, *address);
                texture_cache.DownloadMemory(*address, size);
                dump("-rt0", rt.Address(), size);
            }
        }
        std::ofstream registers(prefix + "-registers.bin", std::ios::binary);
        registers.write(reinterpret_cast<const char*>(&regs), sizeof(regs));
        for (size_t stream = 0; stream < 4; ++stream) {
            if (regs.vertex_streams[stream].IsEnabled())
                dump(fmt::format("-vertex-{}", stream), regs.vertex_streams[stream].Address(), 128);
        }
        for (size_t stage : {0U, 4U}) {
            for (size_t bank : {2U, 3U}) {
                const auto& cb = maxwell3d->state.shader_stages[stage].const_buffers[bank];
                if (cb.enabled) dump(fmt::format("-cbuf-{}-{}", stage, bank), cb.address, std::min<size_t>(cb.size, 128));
            }
        }
    }
}


namespace {
// DUFOLIUM_WINDOW_TRACE: describe clears and draws into screen-sized colour targets (debug aid).
void TraceWindowTarget(const Tegra::Engines::Maxwell3D& maxwell3d, Tegra::MemoryManager& memory,
                       const char* kind, u32 count) {
    static const bool trace = std::getenv("DUFOLIUM_WINDOW_TRACE") != nullptr;
    static u32 traced{};
    const auto& regs = maxwell3d.regs;
    static const u64 skip = [] {
        const char* value = std::getenv("DUFOLIUM_WINDOW_TRACE_SKIP");
        return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ULL;
    }();
    static u64 seen_events{};
    static const u64 only_ps = [] {
        const char* value = std::getenv("DUFOLIUM_TRACE_PS");
        return value != nullptr ? std::strtoull(value, nullptr, 16) : 0ULL;
    }();
    const u64 pixel_shader =
        (u64{regs.pipelines[5].reserved[0] & 0xff} << 32) | regs.pipelines[5].reserved[1];
    if (!trace || regs.rt[0].width != 3840 || traced >= 400 || seen_events++ < skip ||
        (only_ps != 0 && pixel_shader != only_ps)) {
        return;
    }
    ++traced;
    const auto& vp = regs.viewport_transform[0];
    const auto& sc = regs.scissor_test[0];
    LOG_INFO(HW_GPU,
             "nx2 window {} rt0={:#x} count={} clear={:#x} color=({},{},{},{}) mask_common={} "
             "mask0={:#x} rt_count={} vp scale=({},{}) translate=({},{}) scissor en={} x={}..{} "
             "y={}..{} blend0={} vs={:#x} ps={:#x} rasterize={}",
             kind, regs.rt[0].Address(), count, regs.clear_surface.raw, regs.clear_color[0],
             regs.clear_color[1], regs.clear_color[2], regs.clear_color[3], regs.color_mask_common,
             regs.color_mask[0].raw, regs.rt_control.count.Value(), vp.scale_x, vp.scale_y,
             vp.translate_x, vp.translate_y, sc.enable, sc.min_x.Value(), sc.max_x.Value(),
             sc.min_y.Value(), sc.max_y.Value(), regs.blend.enable[0],
             (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1],
             (u64{regs.pipelines[5].reserved[0] & 0xff} << 32) | regs.pipelines[5].reserved[1],
             regs.rasterize_enable);
    if (kind[0] != 'd') {
        return;
    }
    // Pixel-stage constant buffer 3: colour constants of the loading-screen passes.
    if (const auto& cb3 = maxwell3d.state.shader_stages[4].const_buffers[3]; cb3.enabled) {
        std::array<f32, 8> values{};
        memory.ReadBlockUnsafe(cb3.address, values.data(), sizeof(values));
        LOG_INFO(HW_GPU, "nx2 window ps c[3]@{:#x} size={}: {}", cb3.address, cb3.size,
                 fmt::join(values, " "));
    }
    static u32 texture_traces{};
    if (texture_traces++ > 200) {
        return;
    }
    // Texture used by the pixel shader's first bound TEX (handle in c[2][0x20]) and its TIC.
    const auto& cb = maxwell3d.state.shader_stages[4].const_buffers[2];
    const u32 handle = cb.enabled ? memory.Read<u32>(cb.address + 0x20) : 0;
    const u32 tic_index = handle & 0xfffff;
    const GPUVAddr tic_address = regs.tex_header.Address() + u64{tic_index} * 32;
    std::array<u32, 8> tic{};
    memory.ReadBlockUnsafe(tic_address, tic.data(), sizeof(tic));
    LOG_INFO(HW_GPU,
             "nx2 window texture: cb2={:#x} en={} handle={:#x} tic pool={:#x} limit={} "
             "sampler pool={:#x} tic[{}]={:08x}",
             cb.address, cb.enabled, handle, regs.tex_header.Address(), regs.tex_header.limit,
             regs.tex_sampler.Address(), tic_index, fmt::join(tic, " "));
    // First bytes of the texture's memory (block-linear, so just a sample).
    const GPUVAddr texture = (GPUVAddr{tic[2] & 0xffff} << 32) | tic[1];
    std::array<u32, 16> texels{};
    memory.ReadBlockUnsafe(texture, texels.data(), sizeof(texels));
    LOG_INFO(HW_GPU, "nx2 window texture {:#x} {}x{}: {:08x}", texture, (tic[4] & 0xffff) + 1,
             (tic[5] & 0xffff) + 1, fmt::join(texels, " "));
    // DUFOLIUM_TEXTURE_DUMP=<file>: save the first 4 MiB of the last traced texture's memory.
    if (const char* path = std::getenv("DUFOLIUM_TEXTURE_DUMP"); path != nullptr) {
        std::vector<u8> bytes(2048u * 10240u);
        memory.ReadBlockUnsafe(texture, bytes.data(), bytes.size());
        if (std::FILE* file = std::fopen(path, "wb")) {
            std::fwrite(bytes.data(), 1, bytes.size(), file);
            std::fclose(file);
        }
    }
}
} // Anonymous namespace
void RasterizerVulkan::MarkDepthStencilWrites() {
    const auto& regs = maxwell3d->regs;
    if (regs.zeta_enable != 0 && (regs.depth_write_enabled != 0 || regs.stencil_enable != 0)) {
        scheduler.MarkRenderPassDepthWrite();
    }
}

namespace {
/// DIAG-2 for graphics: the vertex shaders listed in DUFOLIUM_DIAG_CBUF_HASHES (by the hash the
/// DIAG-1 lines print) have the first 128 words of each bound vertex-stage constant buffer logged:
/// in full once, then once a second the words that changed.
const std::vector<u64>& TraceListedDrawHashes() {
    static const std::vector<u64> hashes = [] {
        std::vector<u64> list;
        const char* cursor = std::getenv("DUFOLIUM_DIAG_CBUF_HASHES");
        while (cursor != nullptr && *cursor != '\0') {
            char* end{};
            const u64 hash = std::strtoull(cursor, &end, 16);
            if (end == cursor) {
                break;
            }
            list.push_back(hash);
            cursor = *end == ',' ? end + 1 : end;
        }
        return list;
    }();
    return hashes;
}

bool TraceListedDrawEnabled() {
    return !TraceListedDrawHashes().empty();
}

/// DIAG-2: DUFOLIUM_DIAG_CBUF_DEREF=<cbuf>:<byte offset>:<add>,... names u64 pointers in the
/// vertex-stage constant buffers whose pointee word at +add is read at every listed draw.
struct DerefSpec {
    u32 cbuf;
    u32 offset;
    u32 add;
};
const std::vector<DerefSpec>& TraceDerefSpecs() {
    static const std::vector<DerefSpec> specs = [] {
        std::vector<DerefSpec> list;
        const char* cursor = std::getenv("DUFOLIUM_DIAG_CBUF_DEREF");
        while (cursor != nullptr && *cursor != '\0') {
            char* end{};
            DerefSpec spec{};
            spec.cbuf = static_cast<u32>(std::strtoul(cursor, &end, 0));
            if (*end != ':') {
                break;
            }
            spec.offset = static_cast<u32>(std::strtoul(end + 1, &end, 0));
            if (*end != ':') {
                break;
            }
            spec.add = static_cast<u32>(std::strtoul(end + 1, &end, 0));
            list.push_back(spec);
            cursor = *end == ',' ? end + 1 : end;
        }
        return list;
    }();
    return specs;
}

template <typename GpuModified>
void TraceListedDraw(const Tegra::Engines::Maxwell3D& maxwell3d, Tegra::MemoryManager& gpu_memory,
                     const std::array<u64, 6>& stage_hashes, u32 vertices, u32 instances,
                     GpuModified&& gpu_modified) {
    const u64 vs = stage_hashes[1] != 0 ? stage_hashes[1] : stage_hashes[0];
    const auto& hashes = TraceListedDrawHashes();
    if (std::ranges::find(hashes, vs) == hashes.end()) {
        return;
    }
    struct Last {
        std::array<std::array<u32, 128>, 18> words{};
        std::chrono::steady_clock::time_point logged{};
        u64 draws{};
        bool seen{};
    };
    static std::unordered_map<u64, Last> lasts;
    Last& last = lasts[vs];
    ++last.draws;
    const auto& cbufs = maxwell3d.state.shader_stages[0].const_buffers;
    // Each named pointee is read at every draw: first and last value in the window, how often it
    // changed, and whether the GPU holds a newer copy than guest memory.
    struct DerefWindow {
        u32 first{};
        u32 latest{};
        u32 changes{};
        u32 reads{};
        bool gpu_modified{};
        bool valid{};
    };
    static std::unordered_map<u64, std::vector<DerefWindow>> deref_windows;
    const auto& specs = TraceDerefSpecs();
    auto& windows = deref_windows[vs];
    windows.resize(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        const DerefSpec& spec = specs[i];
        if (spec.cbuf >= cbufs.size() || !cbufs[spec.cbuf].enabled ||
            spec.offset + 8 > cbufs[spec.cbuf].size) {
            continue;
        }
        const u64 pointer = gpu_memory.Read<u64>(cbufs[spec.cbuf].address + spec.offset);
        const GPUVAddr target = pointer + spec.add;
        if (pointer == 0 || !gpu_memory.IsFullyMappedRange(target, 4)) {
            continue;
        }
        const u32 value = gpu_memory.Read<u32>(target);
        DerefWindow& window = windows[i];
        if (!window.valid) {
            window.first = value;
            window.latest = value;
            window.valid = true;
        } else if (value != window.latest) {
            ++window.changes;
            window.latest = value;
        }
        ++window.reads;
        if (const auto device_address = gpu_memory.GpuToCpuAddress(target, 4)) {
            window.gpu_modified |= gpu_modified(*device_address, 4);
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (last.seen && now - last.logged < std::chrono::seconds{1}) {
        return;
    }
    std::string text;
    for (size_t i = 0; i < specs.size(); ++i) {
        DerefWindow& window = windows[i];
        if (!window.valid) {
            text += fmt::format(" deref c{}+{:#x}+{}=unreadable", specs[i].cbuf, specs[i].offset,
                                specs[i].add);
            continue;
        }
        text += fmt::format(" deref c{}+{:#x}+{}: first={:08x}({}) last={:08x}({}) changes={}/{} "
                            "gpu_modified={}",
                            specs[i].cbuf, specs[i].offset, specs[i].add, window.first,
                            std::bit_cast<f32>(window.first), window.latest,
                            std::bit_cast<f32>(window.latest), window.changes, window.reads,
                            window.gpu_modified);
        window = DerefWindow{};
    }
    for (u32 index = 0; index < cbufs.size(); ++index) {
        const auto& cbuf = cbufs[index];
        if (!cbuf.enabled || cbuf.size == 0) {
            continue;
        }
        const u32 bytes = std::min<u32>(cbuf.size, 512);
        if (!gpu_memory.IsFullyMappedRange(cbuf.address, bytes)) {
            text += fmt::format(" c{}=unmapped", index);
            continue;
        }
        std::array<u32, 128> words{};
        gpu_memory.ReadBlockUnsafe(cbuf.address, words.data(), bytes);
        u32 changed{};
        std::string part;
        for (u32 word = 0; word < bytes / 4; ++word) {
            if (last.seen && words[word] == last.words[index][word]) {
                continue;
            }
            if (++changed <= 32) {
                part += fmt::format(" {}:{:08x}", word, words[word]);
            }
        }
        if (changed != 0) {
            text += fmt::format(" c{}[{}]{}{}", index, changed, part, changed > 32 ? " ..." : "");
        }
        last.words[index] = words;
    }
    LOG_INFO(Render_Vulkan, "DIAG-2 draw vs={:016x} fs={:016x} draws={} vertices={} instances={}{}{}",
             vs, stage_hashes[5], last.draws, vertices, instances,
             last.seen ? " changed (word index:value):" : " first (word index:value):",
             text.empty() ? std::string{" none"} : text);
    last.seen = true;
    last.logged = now;
    last.draws = 0;
}
} // Anonymous namespace

namespace {
/// DIAG-4 (DUFOLIUM_DIAG_PARITY_HASHES=<vs hex>,...; default off): for the listed vertex shaders,
/// each direct draw (by its order in the frame) gets a signature per vertex and fragment constant
/// buffer (first 256 bytes), of its draw parameters, and of its constant buffer addresses. Once a
/// second it logs, per part, how many draws changed from the frame before and how many flipped by
/// frame parity (same as two frames back, different from the last one). A part that flips in a
/// still view is what the shaders read differently on alternate frames.
class ParityTrace {
public:
    static constexpr size_t Parts = 38; // 18 vertex cbufs, 18 fragment cbufs, params, addresses
    static constexpr size_t MaxDraws = 4096;

    static ParityTrace& Get() {
        static ParityTrace trace;
        return trace;
    }

    bool Enabled() const {
        return !hashes.empty();
    }

    void Note(const Tegra::Engines::Maxwell3D& maxwell3d, Tegra::MemoryManager& gpu_memory,
              const std::array<u64, 6>& stage_hashes, const DrawParams& params) {
        const u64 vs = stage_hashes[1] != 0 ? stage_hashes[1] : stage_hashes[0];
        if (std::ranges::find(hashes, vs) == hashes.end()) {
            return;
        }
        Stream& stream = streams[vs];
        if (stream.count >= MaxDraws) {
            return;
        }
        if (stream.current.size() < MaxDraws) {
            stream.current.resize(MaxDraws);
            stream.previous.resize(MaxDraws);
            stream.older.resize(MaxDraws);
        }
        Signature& signature = stream.current[stream.count++];
        signature.fill(0);
        u64 addresses = 0xcbf29ce484222325ULL;
        for (size_t stage = 0; stage < 2; ++stage) {
            const auto& cbufs = maxwell3d.state.shader_stages[stage == 0 ? 0 : 4].const_buffers;
            for (size_t index = 0; index < cbufs.size(); ++index) {
                const auto& cbuf = cbufs[index];
                if (!cbuf.enabled || cbuf.size == 0) {
                    continue;
                }
                const u32 bytes = std::min<u32>(cbuf.size, 256);
                if (!gpu_memory.IsFullyMappedRange(cbuf.address, bytes)) {
                    continue;
                }
                std::array<u8, 256> data{};
                gpu_memory.ReadBlockUnsafe(cbuf.address, data.data(), bytes);
                signature[stage * 18 + index] = Fnv(data.data(), bytes) | 1;
                addresses = (addresses ^ cbuf.address) * 0x100000001b3ULL;
            }
        }
        const std::array<u64, 6> draw{params.num_vertices, params.num_instances, params.first_index,
                                      static_cast<u64>(params.base_vertex), params.base_instance,
                                      params.is_indexed};
        signature[36] = Fnv(reinterpret_cast<const u8*>(draw.data()), sizeof(draw)) | 1;
        signature[37] = addresses | 1;
    }

    void TickFrame() {
        for (auto& [vs, stream] : streams) {
            const size_t draws = std::min({stream.count, stream.previous_count, stream.older_count});
            for (size_t k = 0; k < draws; ++k) {
                const Signature& now = stream.current[k];
                const Signature& last = stream.previous[k];
                const Signature& before = stream.older[k];
                for (size_t part = 0; part < Parts; ++part) {
                    if (now[part] != last[part]) {
                        ++stream.changes[part];
                        if (now[part] == before[part]) {
                            ++stream.flips[part];
                        }
                    }
                }
            }
            stream.compared += draws;
            ++stream.frames;
            std::swap(stream.older, stream.previous);
            std::swap(stream.previous, stream.current);
            stream.older_count = stream.previous_count;
            stream.previous_count = stream.count;
            stream.count = 0;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - window_start < std::chrono::seconds{1}) {
            return;
        }
        window_start = now;
        for (auto& [vs, stream] : streams) {
            std::string text;
            for (size_t part = 0; part < Parts; ++part) {
                if (stream.changes[part] == 0) {
                    continue;
                }
                const std::string name = part < 18   ? fmt::format("vs_c{}", part)
                                         : part < 36 ? fmt::format("fs_c{}", part - 18)
                                         : part == 36 ? std::string{"params"}
                                                      : std::string{"cbuf_addresses"};
                text += fmt::format(" {}:changed={} parity={}", name, stream.changes[part],
                                    stream.flips[part]);
            }
            LOG_INFO(Render_Vulkan, "DIAG-4 parity vs={:016x} frames={} draws/f={:.0f}{}", vs,
                     stream.frames,
                     static_cast<double>(stream.compared) /
                         static_cast<double>(std::max<u64>(stream.frames, 1)),
                     text.empty() ? std::string{" nothing changed"} : text);
            stream.changes.fill(0);
            stream.flips.fill(0);
            stream.compared = 0;
            stream.frames = 0;
        }
    }

private:
    using Signature = std::array<u64, Parts>;
    struct Stream {
        std::vector<Signature> current;
        std::vector<Signature> previous;
        std::vector<Signature> older;
        size_t count{};
        size_t previous_count{};
        size_t older_count{};
        std::array<u64, Parts> changes{};
        std::array<u64, Parts> flips{};
        u64 compared{};
        u64 frames{};
    };

    ParityTrace() {
        const char* cursor = std::getenv("DUFOLIUM_DIAG_PARITY_HASHES");
        while (cursor != nullptr && *cursor != '\0') {
            char* end{};
            const u64 hash = std::strtoull(cursor, &end, 16);
            if (end == cursor) {
                break;
            }
            hashes.push_back(hash);
            cursor = *end == ',' ? end + 1 : end;
        }
        if (!hashes.empty()) {
            LOG_INFO(Render_Vulkan, "Draw parity trace for {} vertex shaders (DIAG-4)",
                     hashes.size());
        }
    }

    static u64 Fnv(const u8* data, size_t size) {
        u64 hash = 0xcbf29ce484222325ULL;
        for (size_t i = 0; i < size; ++i) {
            hash = (hash ^ data[i]) * 0x100000001b3ULL;
        }
        return hash;
    }

    std::vector<u64> hashes;
    std::unordered_map<u64, Stream> streams;
    std::chrono::steady_clock::time_point window_start{std::chrono::steady_clock::now()};
};
} // Anonymous namespace

void RasterizerVulkan::Draw(bool is_indexed, u32 instance_count) {
    VideoCommon::Nx2ThreadMeters::Burn(VideoCommon::Nx2ThreadMeters::BurnSite::Draw);
    VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::Draw};
    VideoCommon::Nx2Crumbs::Scope crumb{VideoCommon::Nx2Crumbs::Phase::Draw,
                                        VideoCommon::Nx2Crumbs::Scope::Quiet{}};
    {
        // A draw's first and count can come from memory a skipped (rejected) compute program
        // should have written. Past 16M vertices they are garbage: building the quad index
        // buffer for one threw out of the GPU thread and ended the process (another game:
        // Age of Imprisonment, entering a new area), and indexed ones read far out of bounds.
        const auto& state = maxwell3d->draw_manager.draw_state;
        const u64 first = is_indexed ? state.index_buffer.first : state.vertex_buffer.first;
        const u64 count = is_indexed ? state.index_buffer.count : state.vertex_buffer.count;
        constexpr u64 MaxVertices = u64{1} << 24;
        if (first + count > MaxVertices) {
            static std::atomic<u32> skipped{};
            if (skipped.fetch_add(1, std::memory_order_relaxed) < 16) {
                LOG_WARNING(HW_GPU, "Draw skipped: {} {} from {} (vertex/index count past {})",
                            count, is_indexed ? "indices" : "vertices", first, MaxVertices);
            }
            return;
        }
    }
    if (TryNx2IndirectReset(is_indexed, instance_count)) {
        return;
    }
    TraceWindowTarget(*maxwell3d, *gpu_memory, is_indexed ? "draw-indexed" : "draw",
                      is_indexed ? maxwell3d->draw_manager.draw_state.index_buffer.count
                                 : maxwell3d->draw_manager.draw_state.vertex_buffer.count);
    // DUFOLIUM_CB24_TRACE: for draws whose vertex shader reads bank 24, show the inline
    // constant buffer upload target (CB_ADDRESS) and its first words.
    if (static const bool trace = std::getenv("DUFOLIUM_CB24_TRACE") != nullptr; trace) {
        const auto& regs = maxwell3d->regs;
        const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
        static u32 logged{};
        if ((vs == 0x11471c9a00 || vs == 0x11471ca600 || vs == 0x11471cd300) && logged++ < 3) {
            std::array<u32, 24> words{};
            gpu_memory->ReadBlockUnsafe(regs.const_buffer.Address(), words.data(), sizeof(words));
            LOG_INFO(HW_GPU, "bank24 draw vs={:#x}: CB_ADDRESS {:#x} size {:#x} offset {:#x}: {:08x}", vs,
                     regs.const_buffer.Address(), regs.const_buffer.size, regs.const_buffer.offset,
                     fmt::join(words, " "));
            // Search every bound vertex-stage buffer for render-target-size values.
            const auto& stage = maxwell3d->state.shader_stages[0];
            for (u32 slot = 0; slot < Tegra::Engines::Maxwell3D::Regs::MaxConstBuffers; ++slot) {
                const auto& buffer = stage.const_buffers[slot];
                if (!buffer.enabled || buffer.size == 0) continue;
                std::vector<u32> data(std::min<u32>(buffer.size, 0x10000) / 4);
                gpu_memory->ReadBlockUnsafe(buffer.address, data.data(), data.size() * 4);
                for (size_t i = 0; i < data.size(); ++i) {
                    const u32 w = data[i];
                    if (w == 0x45200000 || w == 0x44b40000 || w == 0x39cccccd || w == 0x3a360b61 ||
                        w == 0x44a00000 || w == 0x44340000 || w == 2559 || w == 1439) {
                        LOG_INFO(HW_GPU, "  slot {} +{:#x} = {:#x}", slot, i * 4, w);
                    }
                }
            }
        }
    }
    // DUFOLIUM_TRACE_VS=<address>: describe the next few draws using that vertex shader like the
    // after-upscale trace does (render target, blend, fragment textures).
    static const u64 trace_vs = [] {
        const char* value = std::getenv("DUFOLIUM_TRACE_VS");
        return value ? std::strtoull(value, nullptr, 16) : 0ULL;
    }();
    if (trace_vs != 0) {
        const auto& regs = maxwell3d->regs;
        const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
        static u32 traced{};
        if (vs == trace_vs && traced++ % 200 == 0 && traced < 1000) {
            Tegra::Engines::g_nx2_trace_draws_after_upscale = 1;
        }
    }
    if (Tegra::Engines::g_nx2_trace_draws_after_upscale > 0) {
        --Tegra::Engines::g_nx2_trace_draws_after_upscale;
        const auto& regs = maxwell3d->regs;
        const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
        const u64 ps = (u64{regs.pipelines[5].reserved[0] & 0xff} << 32) | regs.pipelines[5].reserved[1];
        LOG_INFO(HW_GPU, "after upscale: draw rt0 {:#x} {}x{} fmt {:#x} block {}/{}/{} pitch_linear {} depth {} array_pitch {:#x} ctrl {:#x} vs {:#x} ps {:#x}",
                 regs.rt[0].Address(), regs.rt[0].width, regs.rt[0].height,
                 static_cast<u32>(regs.rt[0].format), regs.rt[0].tile_mode.block_width.Value(),
                 regs.rt[0].tile_mode.block_height.Value(), regs.rt[0].tile_mode.block_depth.Value(),
                 regs.rt[0].tile_mode.is_pitch_linear.Value(), regs.rt[0].depth.Value(),
                 regs.rt[0].array_pitch, regs.rt_control.count.Value(), vs, ps);
        // Fragment-stage texture handles (bound buffer 2) and the images they name.
        const auto& handles = maxwell3d->state.shader_stages[4].const_buffers[2];
        if (handles.enabled) {
            for (u32 i = 0; i < 24; ++i) {
                const u32 handle = gpu_memory->Read<u32>(handles.address + i * 4);
                if (handle == 0 || handle == 0xffffffff) continue;
                Tegra::Texture::TICEntry tic{};
                gpu_memory->ReadBlockUnsafe(regs.tex_header.Address() + u64{handle & 0xfffff} * sizeof(tic),
                                            &tic, sizeof(tic));
                LOG_INFO(HW_GPU, "  fs handle[{}] = {:#x}: {:#x} {}x{} format {:#x}", i, handle,
                         tic.Address(), tic.Width(), tic.Height(), static_cast<u32>(tic.format.Value()));
            }
        }
        const auto& bt = regs.blend_per_target[0];
        LOG_INFO(HW_GPU, "  blend enable {} per-target {} global op {} src {:#x} dst {:#x} | rt0 op {} src {:#x} dst {:#x} alpha {:#x}/{:#x} mask {:#x}",
                 regs.blend.enable[0], regs.blend_per_target_enabled,
                 static_cast<u32>(regs.blend.color_op), static_cast<u32>(regs.blend.color_source),
                 static_cast<u32>(regs.blend.color_dest), static_cast<u32>(bt.color_op),
                 static_cast<u32>(bt.color_source), static_cast<u32>(bt.color_dest),
                 static_cast<u32>(bt.alpha_source), static_cast<u32>(bt.alpha_dest),
                 regs.color_mask[0].raw);
    }
    // DUFOLIUM_SKIP_VS=<address>[,<address>...]: drop draws using those vertex shaders (debug aid).
    static const std::vector<u64> skip_list = [] {
        std::vector<u64> list;
        if (const char* value = std::getenv("DUFOLIUM_SKIP_VS")) {
            for (char* end = nullptr; *value; value = *end ? end + 1 : end) {
                list.push_back(std::strtoull(value, &end, 16));
                if (end == value) break;
            }
        }
        return list;
    }();
    if (!skip_list.empty()) {
        const auto& regs = maxwell3d->regs;
        const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
        if (std::find(skip_list.begin(), skip_list.end(), vs) != skip_list.end()) return;
    }
    // DUFOLIUM_RT_TRACE: log the first draw to every distinct colour target (debug aid).
    if (static const bool trace = std::getenv("DUFOLIUM_RT_TRACE") != nullptr; trace) {
        static std::set<std::tuple<GPUVAddr, u32, u32, u64, u64>> seen;
        const auto& regs = maxwell3d->regs;
        const auto& rt = regs.rt[0];
        const u64 vs = (u64{regs.pipelines[1].reserved[0] & 0xff} << 32) | regs.pipelines[1].reserved[1];
        const u64 ps = (u64{regs.pipelines[5].reserved[0] & 0xff} << 32) | regs.pipelines[5].reserved[1];
        const auto key = std::make_tuple(rt.Address(), rt.width, static_cast<u32>(rt.format), vs, ps);
        if (rt.width >= 640 && seen.size() < 600 && seen.insert(key).second) {
            LOG_INFO(HW_GPU, "nx2 draw target {:#x} {}x{} format={:#x} vs={:#x} ps={:#x} blend={} (pairs so far {})",
                     rt.Address(), rt.width, rt.height, static_cast<u32>(rt.format), vs, ps,
                     regs.blend.enable[0], seen.size());
        }
    }
    // A direct draw with no vertices, or no instances outside task/mesh pipelines, records
    // nothing. Skip it before the pipeline, buffer and descriptor work: dirty state, deferred
    // clears and query counter toggles stay pending for the next recorded draw, clear or render
    // pass end, which apply them before anything can observe them. With transform feedback on
    // the draw goes through, since its counters are begun and closed around draws.
    const DrawParams early_params{
        MakeDrawParams(maxwell3d->draw_manager.draw_state, instance_count, is_indexed)};
    if (maxwell3d->regs.transform_feedback_enabled == 0 &&
        (early_params.num_vertices == 0 ||
         (instance_count == 0 && [this] {
             const GraphicsPipeline* const pipeline = pipeline_cache.CurrentGraphicsPipeline();
             return pipeline != nullptr && !pipeline->IsMeshPipeline();
         }()))) {
        const GraphicsPipeline* const pipeline = pipeline_cache.CurrentGraphicsPipeline();
        TraceZetaDraw(device, texture_cache, maxwell3d->regs,
                      pipeline ? pipeline->ShaderHashes()[0] : 0, early_params.num_vertices,
                      early_params.num_instances, "empty");
        if (Common::FrameTraceSwitch::Enabled()) {
            ++trace_draws;
            ++trace_zero_direct;
        }
        draw_profile.CountOrigin(DrawProfile::Origin::Empty); // PERF-16
        gpu.TickWork();
        return;
    }
    profile_instances = instance_count; // PERF-16
    PrepareDraw(is_indexed, [this, is_indexed, instance_count] {
        const auto& draw_state = maxwell3d->draw_manager.draw_state;
        const u32 num_instances{instance_count};
        const DrawParams draw_params{MakeDrawParams(draw_state, num_instances, is_indexed)};
        const GraphicsPipeline* const pipeline = DrawPipeline();
        if (VideoCommon::RenderTrace::SampleFrame(render_trace_frame) && render_trace_draws <= 2048) {
            LOG_DEBUG(Render_Vulkan,
                      "Render trace direct: frame={} draw={} count={} instances={} first_index={} "
                      "base_vertex={} base_instance={} mesh={}",
                      render_trace_frame, render_trace_draws, draw_params.num_vertices,
                      draw_params.num_instances, draw_params.first_index, draw_params.base_vertex,
                      draw_params.base_instance, mesh_draw);
        }

        MarkDepthStencilWrites();
        if (Common::FrameTraceSwitch::Enabled() &&
            (draw_params.num_vertices == 0 || (!mesh_draw && draw_params.num_instances == 0))) {
            ++trace_zero_direct;
        }

        if (mesh_draw && mesh_emulation_vertices_per_group != 0) {
            const u32 vertices{mesh_emulation_groups * mesh_emulation_vertices_per_group};
            if (vertices == 0) {
                return;
            }
            if (pipeline != nullptr) {
                NoteGeometryCensus(*pipeline, false, false, true, vertices);
            }
            TraceZetaDraw(device, texture_cache, maxwell3d->regs,
                          pipeline ? pipeline->ShaderHashes()[0] : 0, vertices, 1, "");
            if (mesh_emulation_indirect.buffer) {
                // With a task program the distribution pass wrote the vertex count.
                scheduler.Record([this, indirect = mesh_emulation_indirect](vk::CommandBuffer cmdbuf) {
                    if (scheduler.GraphicsPipelineMissing()) {
                        return;
                    }
                    cmdbuf.DrawIndirect(indirect.buffer,
                                        indirect.offset +
                                            Shader::Backend::SPIRV::MESH_EMULATION_DRAW_ARGS_OFFSET,
                                        1, 0);
                });
                return;
            }
            scheduler.Record([this, vertices](vk::CommandBuffer cmdbuf) {
                if (scheduler.GraphicsPipelineMissing()) {
                    return;
                }
                cmdbuf.Draw(vertices, 1, 0, 0);
            });
            return;
        }
        if (mesh_draw) {
            const u64 vertices = static_cast<u64>(draw_params.num_vertices) *
                                 std::max<u64>(1, draw_params.num_instances);
            if (pipeline != nullptr) {
                NoteGeometryCensus(*pipeline, false, false, false, vertices);
            }
            TraceZetaDraw(device, texture_cache, maxwell3d->regs,
                          pipeline ? pipeline->ShaderHashes()[0] : 0, draw_params.num_vertices,
                          draw_params.num_instances, "");
            scheduler.Record([this, groups = draw_params.num_vertices](vk::CommandBuffer cmdbuf) {
                if (scheduler.GraphicsPipelineMissing()) {
                    return;
                }
                cmdbuf.DrawMeshTasksEXT(groups, 1, 1);
            });
            return;
        }
        const u64 vertices =
            static_cast<u64>(draw_params.num_vertices) * std::max<u64>(1, draw_params.num_instances);
        if (pipeline != nullptr) {
            NoteGeometryCensus(*pipeline, is_indexed, false, false, vertices);
        }
        const u64 hash = pipeline ? pipeline->ShaderHashes()[0] : 0;
        TraceZetaDraw(device, texture_cache, maxwell3d->regs, hash, draw_params.num_vertices,
                      draw_params.num_instances, "");
        if (scheduler.ShouldScissorProbeHash(trace_draw_hashes.second)) {
            maxwell3d->dirty.flags[Dirty::Scissors] = true;
        }
        if (pipeline != nullptr && ParityTrace::Get().Enabled()) [[unlikely]] {
            ParityTrace::Get().Note(*maxwell3d, *gpu_memory, pipeline->ShaderHashes(),
                                    draw_params); // DIAG-4
        }
        if (pipeline != nullptr && TraceListedDrawEnabled()) [[unlikely]] {
            TraceListedDraw(*maxwell3d, *gpu_memory, pipeline->ShaderHashes(),
                            draw_params.num_vertices, draw_params.num_instances,
                            [this](DAddr address, size_t size) {
                                return buffer_cache.IsRegionGpuModified(address, size);
                            }); // DIAG-2, the buffer cache is locked here
        }
        if (IndirectDiag::Enabled() && pipeline != nullptr) [[unlikely]] {
            const auto& stage_hashes = pipeline->ShaderHashes();
            indirect_readback.NoteDirect(stage_hashes[1] != 0 ? stage_hashes[1] : stage_hashes[0],
                                         stage_hashes[5], draw_params.num_instances);
        }
        scheduler.Record([this, draw_params, hashes = trace_draw_hashes](vk::CommandBuffer cmdbuf) {
            if (scheduler.GraphicsPipelineMissing()) {
                return;
            }
            scheduler.TraceGpuWork(
                cmdbuf, hashes.first, hashes.second,
                {draw_params.num_vertices, draw_params.num_instances, 0}, [&] {
                    if (draw_params.is_indexed) {
                        cmdbuf.DrawIndexed(draw_params.num_vertices, draw_params.num_instances,
                                           draw_params.first_index, draw_params.base_vertex,
                                           draw_params.base_instance);
                    } else {
                        cmdbuf.Draw(draw_params.num_vertices, draw_params.num_instances,
                                    draw_params.base_vertex, draw_params.base_instance);
                    }
                });
        });

        // Log draw call
        if (GPU::Logging::IsActive() &&
            Settings::values.gpu_log_vulkan_calls.GetValue()) {
            const std::string params = is_indexed ?
                fmt::format("vertices={}, instances={}, firstIndex={}, baseVertex={}, baseInstance={}",
                    draw_params.num_vertices, draw_params.num_instances,
                    draw_params.first_index, draw_params.base_vertex, draw_params.base_instance) :
                fmt::format("vertices={}, instances={}, firstVertex={}, firstInstance={}",
                    draw_params.num_vertices, draw_params.num_instances,
                    draw_params.base_vertex, draw_params.base_instance);
            GPU::Logging::GPULogger::GetInstance().LogVulkanCall(
                is_indexed ? "vkCmdDrawIndexed" : "vkCmdDraw", params, VK_SUCCESS);
        }
    });
}

void RasterizerVulkan::DrawIndirect() {
    VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::Draw};
    const auto& params = maxwell3d->draw_manager.indirect_state;
    if (Common::FrameTraceSwitch::Enabled()) {
        ++trace_indirect;
    }
    buffer_cache.SetDrawIndirect(&params);
    profile_instances = 0; // PERF-16: counted on the GPU
    PrepareDraw(params.is_indexed, [this, &params] {
        MarkDepthStencilWrites();
        const GraphicsPipeline* const pipeline = DrawPipeline();
        if (VideoCommon::RenderTrace::SampleFrame(render_trace_frame) && render_trace_draws <= 2048) {
            LOG_DEBUG(Render_Vulkan,
                      "Render trace indirect: frame={} draw={} address={:#x} count_address={:#x} "
                      "bytes={} max_draws={} stride={} include_count={} byte_count={} mesh={}",
                      render_trace_frame, render_trace_draws, params.indirect_start_address,
                      params.count_start_address, params.buffer_size, params.max_draw_counts,
                      params.stride, params.include_count, params.is_byte_count, mesh_draw);
        }
        if (mesh_draw) {
            TraceDrawFailure("indirect task/mesh unsupported");
            // Indirect task/mesh draws would need vkCmdDrawMeshTasksIndirectEXT's layout.
            static bool logged{};
            if (!std::exchange(logged, true)) {
                LOG_WARNING(Render_Vulkan, "Indirect task/mesh draw skipped");
            }
            return;
        }
        if (pipeline != nullptr) {
            NoteGeometryCensus(*pipeline, params.is_indexed, true, false, 0);
        }
        TraceZetaDraw(device, texture_cache, maxwell3d->regs,
                      pipeline ? pipeline->ShaderHashes()[0] : 0, 0, 0, "");
        if (scheduler.ShouldScissorProbeHash(trace_draw_hashes.second)) {
            maxwell3d->dirty.flags[Dirty::Scissors] = true;
        }
        const auto indirect_buffer = buffer_cache.GetDrawIndirectBuffer();
        const auto& buffer = indirect_buffer.first;
        const auto& offset = indirect_buffer.second;
        if (params.is_byte_count) {
            scheduler.Record([this, buffer_obj = buffer->Handle(), offset,
                              stride = params.stride](vk::CommandBuffer cmdbuf) {
                if (scheduler.GraphicsPipelineMissing()) {
                    return;
                }
                cmdbuf.DrawIndirectByteCountEXT(1, 0, buffer_obj, offset, 0,
                                                static_cast<u32>(stride));
            });
            return;
        }
        // DIAG-1: the instance counts this draw consumes, read back after its pass ends.
        const auto note_readback = [&](VkBuffer count_buffer, u64 count_offset) {
            if (!IndirectDiag::Enabled() || pipeline == nullptr) [[likely]] {
                return;
            }
            const auto& stage_hashes = pipeline->ShaderHashes();
            const u64 args_bytes =
                offset < buffer->SizeBytes() ? buffer->SizeBytes() - offset : 0;
            indirect_readback.NoteIndirect(
                scheduler, memory_allocator,
                stage_hashes[1] != 0 ? stage_hashes[1] : stage_hashes[0], stage_hashes[5],
                buffer->Handle(), offset, args_bytes, static_cast<u32>(params.max_draw_counts),
                static_cast<u32>(params.stride), count_buffer, count_offset);
        };
        if (params.include_count) {
            const auto count = buffer_cache.GetDrawIndirectCount();
            const auto& draw_buffer = count.first;
            const auto& offset_base = count.second;
            if (offset_base + sizeof(u32) <= draw_buffer->SizeBytes()) {
                note_readback(draw_buffer->Handle(), offset_base);
            }
            scheduler.Record([this, draw_buffer_obj = draw_buffer->Handle(),
                              buffer_obj = buffer->Handle(), offset_base, offset,
                              params](vk::CommandBuffer cmdbuf) {
                if (scheduler.GraphicsPipelineMissing()) {
                    return;
                }
                if (params.is_indexed) {
                    cmdbuf.DrawIndexedIndirectCount(
                        buffer_obj, offset, draw_buffer_obj, offset_base,
                        static_cast<u32>(params.max_draw_counts), static_cast<u32>(params.stride));
                } else {
                    cmdbuf.DrawIndirectCount(buffer_obj, offset, draw_buffer_obj, offset_base,
                                             static_cast<u32>(params.max_draw_counts),
                                             static_cast<u32>(params.stride));
                }
            });
            return;
        }
        note_readback(VK_NULL_HANDLE, 0);
        scheduler.Record([this, buffer_obj = buffer->Handle(), offset, params,
                          hashes = trace_draw_hashes](vk::CommandBuffer cmdbuf) {
            if (scheduler.GraphicsPipelineMissing()) {
                return;
            }
            scheduler.TraceGpuWork(cmdbuf, hashes.first, hashes.second, {}, [&] {
                if (params.is_indexed) {
                    cmdbuf.DrawIndexedIndirect(buffer_obj, offset,
                                               static_cast<u32>(params.max_draw_counts),
                                               static_cast<u32>(params.stride));
                } else {
                    cmdbuf.DrawIndirect(buffer_obj, offset,
                                        static_cast<u32>(params.max_draw_counts),
                                        static_cast<u32>(params.stride));
                }
            });
        });

        // Log indirect draw call
        if (GPU::Logging::IsActive() &&
            Settings::values.gpu_log_vulkan_calls.GetValue()) {
            const std::string log_params = fmt::format("drawCount={}, stride={}",
                params.max_draw_counts, params.stride);
            GPU::Logging::GPULogger::GetInstance().LogVulkanCall(
                params.is_indexed ? "vkCmdDrawIndexedIndirect" : "vkCmdDrawIndirect",
                log_params, VK_SUCCESS);
        }
    }, true);
    buffer_cache.SetDrawIndirect(nullptr);
}

VideoCommon::AaNetwork::BypassState* RasterizerVulkan::AaNetworkBypass() {
    return &aa_network_bypass;
}

void RasterizerVulkan::TrackAaTonemappedImage(const GraphicsPipeline& pipeline) {
    const auto& hashes = pipeline.ShaderHashes();
    if (std::none_of(hashes.begin(), hashes.end(), VideoCommon::AaNetwork::IsTonemapShader)) {
        return;
    }
    const auto& target = maxwell3d->regs.rt[0];
    if (target.Address() == 0) {
        return;
    }
    std::scoped_lock lock{aa_network_bypass.mutex};
    if (aa_network_bypass.tonemapped.Address() != target.Address()) {
        LOG_INFO(Render_Vulkan, "AA network: tonemapped image at {:#x} {}x{}", target.Address(),
                 target.width, target.height);
    }
    aa_network_bypass.tonemapped = target;
}

void RasterizerVulkan::TraceDrawFailure(std::string_view reason) {
    TraceZetaDraw(device, texture_cache, maxwell3d->regs, 0, 0, 0, reason);
    if (!Common::FrameTraceSwitch::Enabled()) {
        return;
    }
    ++trace_skipped;
    if (trace_failure_details++ >= 4) {
        return;
    }
    const auto& regs = maxwell3d->regs;
    std::array<GPUVAddr, 6> stages{};
    for (size_t i = 0; i < stages.size(); ++i) {
        if (regs.IsShaderConfigEnabled(i)) {
            stages[i] = maxwell3d->GetNativeMacroEngine().native_turing
                            ? (u64{regs.pipelines[i].reserved[0] & 0xff} << 32) |
                                  regs.pipelines[i].reserved[1]
                            : regs.program_region.Address() + regs.pipelines[i].offset;
        }
    }
    LOG_INFO(Render_Vulkan,
             "TRACE draw skipped frame={} reason={} stages[0..5]={:#x} rt0={:#x} {}x{}",
             trace_frame, reason, fmt::join(stages, ","), regs.rt[0].Address(),
             regs.rt[0].width, regs.rt[0].height);
}

void RasterizerVulkan::CaptureIndirectTrace() {
    if (!trace_sample_frame || trace_captures >= 4) {
        return;
    }
    ++trace_captures;
    const auto slot = std::find_if(indirect_traces.begin(), indirect_traces.end(),
                                   [](const auto& trace) { return !trace.pending; });
    if (slot == indirect_traces.end()) {
        ++trace_capture_dropped;
        return;
    }
    const auto& params = maxwell3d->draw_manager.indirect_state;
    const auto [commands, command_offset] = buffer_cache.GetDrawIndirectBuffer();
    const u32 max_draws = static_cast<u32>(params.max_draw_counts);
    std::array<VkBufferCopy, 8> copies{};
    u32 sampled{};
    const u64 command_bytes = params.is_byte_count ? 4 : 8;
    const u64 available = command_offset <= commands->SizeBytes()
                              ? std::min<u64>(params.buffer_size,
                                              commands->SizeBytes() - command_offset)
                              : 0;
    const u32 limit = params.is_byte_count ? 1 : std::min(max_draws, 8U);
    for (u32 i = 0; i < limit; ++i) {
        if (available < command_bytes || (i && params.stride > (available - command_bytes) / i)) {
            break;
        }
        const u64 offset = command_offset + i * params.stride;
        copies[sampled++] = VkBufferCopy{offset, i * 8ULL, command_bytes};
    }
    VkBuffer count_buffer{};
    VkBufferCopy count_copy{};
    if (params.include_count && !params.is_byte_count) {
        const auto [count, offset] = buffer_cache.GetDrawIndirectCount();
        if (offset > count->SizeBytes() || sizeof(u32) > count->SizeBytes() - offset) {
            ++trace_capture_dropped;
            return;
        }
        count_buffer = count->Handle();
        count_copy = VkBufferCopy{offset, 64, sizeof(u32)};
    }
    if (!sampled && !count_buffer) {
        LOG_INFO(Render_Vulkan, "TRACE indirect frame={} address={:#x} max_draws={} sampled=0",
                 trace_frame, params.indirect_start_address, max_draws);
        return;
    }
    if (!slot->readback) {
        slot->readback = memory_allocator.CreateBuffer(
            VkBufferCreateInfo{
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = 68,
                .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            },
            MemoryUsage::Download);
    }
    slot->frame = trace_frame;
    slot->address = params.indirect_start_address;
    slot->count_address = params.count_start_address;
    slot->max_draws = max_draws;
    slot->sampled_commands = sampled;
    slot->include_count = count_buffer != VK_NULL_HANDLE;
    slot->byte_count = params.is_byte_count;
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([source = commands->Handle(), destination = *slot->readback, copies, sampled,
                      count_buffer, count_copy](vk::CommandBuffer cmdbuf) {
        const VkMemoryBarrier before{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, before);
        if (sampled) {
            cmdbuf.CopyBuffer(source, destination, vk::Span(copies.data(), sampled));
        }
        if (count_buffer) {
            cmdbuf.CopyBuffer(count_buffer, destination, count_copy);
        }
        const VkMemoryBarrier after{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                               0, after);
    });
    slot->tick = scheduler.CurrentTick();
    slot->pending = true;
    TraceZetaPass(maxwell3d->regs, texture_cache.GetFramebuffer(), scheduler);
    scheduler.RequestRenderpass(texture_cache.GetFramebuffer());
    scheduler.NoteRenderPassStores();
}

void RasterizerVulkan::CollectIndirectTrace() {
    for (auto& trace : indirect_traces) {
        if (!trace.pending || !scheduler.IsFree(trace.tick)) {
            continue;
        }
        trace.readback.Invalidate();
        std::array<u32, 17> words{};
        std::memcpy(words.data(), trace.readback.Mapped().data(), sizeof(words));
        if (trace.byte_count) {
            LOG_INFO(Render_Vulkan, "TRACE indirect frame={} address={:#x} gpu_byte_count={}",
                     trace.frame, trace.address, words[0]);
        } else {
            const u32 count = trace.include_count ? words[16] : trace.max_draws;
            const u32 requested_draws = std::min(count, trace.max_draws);
            const u32 sampled = std::min(requested_draws, trace.sampled_commands);
            u32 zero_commands{};
            std::string commands;
            for (u32 i = 0; i < sampled; ++i) {
                zero_commands += words[2 * i] == 0 || words[2 * i + 1] == 0;
                commands += fmt::format("{}{}x{}", i ? "," : "", words[2 * i], words[2 * i + 1]);
            }
            LOG_INFO(Render_Vulkan,
                     "TRACE indirect frame={} address={:#x} count_address={:#x} draw_count={} "
                     "count_source={} max_draws={} requested_draws={} sampled={} zero_commands={} "
                     "vertices_or_indices_x_instances=[{}] conditional_execution=unobserved",
                     trace.frame, trace.address, trace.count_address, count,
                     trace.include_count ? "gpu" : "command-parameter",
                     trace.max_draws, requested_draws, sampled, zero_commands, commands);
        }
        trace.pending = false;
    }
}

void RasterizerVulkan::DrawTexture() {

    SCOPE_EXIT {
        gpu.TickWork();
    };
    FlushWork();

    std::scoped_lock l{texture_cache.mutex};
    texture_cache.SynchronizeDescriptors(false);
    texture_cache.UpdateRenderTargets(false);

    UpdateDynamicStates(nullptr);

    query_cache.NotifySegment(true);
    query_cache.CounterEnable(VideoCommon::QueryType::ZPassPixelCount64, maxwell3d->regs.zpass_pixel_count_enable);
    const auto& draw_texture_state = maxwell3d->draw_manager.draw_texture_state;
    const auto& sampler = texture_cache.GetSampler(draw_texture_state.src_sampler, false);
    const auto& texture = texture_cache.GetImageView(draw_texture_state.src_texture);
    const auto* framebuffer = texture_cache.GetFramebuffer();
    if (frame_dump.Capturing() || flash_watch.WatchesPasses()) {
        FrameDumpPass(framebuffer);
    }
    if (flash_watch.WatchesPasses()) {
        flash_watch.NoteDraw({});
    }

    const bool src_rescaling = texture_cache.IsRescaling() && texture.IsRescaled();
    const bool dst_rescaling = texture_cache.IsRescaling() && framebuffer->IsRescaled();

    const auto ScaleSrc = [&](auto dim_f) -> s32 {
        auto dim = static_cast<s32>(dim_f);
        return src_rescaling ? Settings::values.resolution_info.ScaleUp(dim) : dim;
    };

    const auto ScaleDst = [&](auto dim_f) -> s32 {
        auto dim = static_cast<s32>(dim_f);
        return dst_rescaling ? Settings::values.resolution_info.ScaleUp(dim) : dim;
    };

    Region2D dst_region = {Offset2D{.x = ScaleDst(draw_texture_state.dst_x0),
                                    .y = ScaleDst(draw_texture_state.dst_y0)},
                           Offset2D{.x = ScaleDst(draw_texture_state.dst_x1),
                                    .y = ScaleDst(draw_texture_state.dst_y1)}};
    Region2D src_region = {Offset2D{.x = ScaleSrc(draw_texture_state.src_x0),
                                    .y = ScaleSrc(draw_texture_state.src_y0)},
                           Offset2D{.x = ScaleSrc(draw_texture_state.src_x1),
                                    .y = ScaleSrc(draw_texture_state.src_y1)}};
    Extent3D src_size = {static_cast<u32>(ScaleSrc(texture.size.width)),
                         static_cast<u32>(ScaleSrc(texture.size.height)), texture.size.depth};
    blit_image.BlitColor(framebuffer, texture.RenderTarget(), texture.ImageHandle(),
                         sampler->Handle(), dst_region, src_region, src_size);
}

void RasterizerVulkan::Clear(u32 layer_count) {
    VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::Clear};
    if (Tegra::Engines::g_nx2_trace_draws_after_upscale > 0) {
        const auto& regs = maxwell3d->regs;
        LOG_INFO(HW_GPU, "after upscale: clear rt0 {:#x} {}x{} fmt {:#x} surface {:#x} colour {} {} {} {}",
                 regs.rt[0].Address(), regs.rt[0].width, regs.rt[0].height,
                 static_cast<u32>(regs.rt[0].format), regs.clear_surface.raw, regs.clear_color[0],
                 regs.clear_color[1], regs.clear_color[2], regs.clear_color[3]);
    }
    TraceWindowTarget(*maxwell3d, *gpu_memory, "clear", layer_count);
    if (VideoCommon::Nx2PassReplaySizing::g_on) [[unlikely]] {
        replay_sizer.OnOther();
    }
    FlushWork();
    gpu_memory->FlushCaching();

    auto& regs = maxwell3d->regs;
    const bool use_color = regs.clear_surface.R || regs.clear_surface.G || regs.clear_surface.B ||
                           regs.clear_surface.A;
    const bool use_depth = regs.clear_surface.Z;
    const bool use_stencil = regs.clear_surface.S;
    if (!use_color && !use_depth && !use_stencil) {
        return;
    }

    std::scoped_lock lock{texture_cache.mutex};
    texture_cache.UpdateRenderTargets(true);
    const Framebuffer* const framebuffer = texture_cache.GetFramebuffer();
    if (frame_dump.Capturing() || flash_watch.WatchesPasses()) {
        FrameDumpPass(framebuffer);
    }
    const VkExtent2D render_area = framebuffer->RenderArea();
    const u32 base_array_layer = regs.clear_surface.layer;
    const auto clear_layers =
        GetFramebufferClearLayers(base_array_layer, layer_count, framebuffer->Layers());
    if (clear_layers.count != layer_count) {
        LOG_DEBUG(Render_Vulkan,
                  "Framebuffer clear layers: base={}, requested={}, clipped={}, framebuffer={}",
                  base_array_layer, layer_count, clear_layers.count, framebuffer->Layers());
    }
    if (clear_layers.count == 0) {
        return;
    }

    constexpr bool ENABLE_DEFERRED_CLEAR = true;
    const bool color_full_channels = regs.clear_surface.R && regs.clear_surface.G &&
                                     regs.clear_surface.B && regs.clear_surface.A;
    const bool stencil_partial = use_stencil && framebuffer->HasAspectStencilBit() &&
                                 regs.stencil_front_mask != 0xFF && regs.stencil_front_mask != 0;
    const bool ds_used = use_depth || use_stencil;
    const bool ds_deferrable =
        !ds_used || ((!framebuffer->HasAspectDepthBit() || use_depth) &&
                     (!framebuffer->HasAspectStencilBit() || use_stencil) && !stencil_partial);
    u32 up_scale = 1;
    u32 down_shift = 0;
    if (texture_cache.IsRescaling()) {
        up_scale = Settings::values.resolution_info.up_scale;
        down_shift = Settings::values.resolution_info.down_shift;
    }
    VkRect2D default_scissor{};
    default_scissor.offset.x = 0;
    default_scissor.offset.y = 0;
    default_scissor.extent.width = (std::numeric_limits<s32>::max)();
    default_scissor.extent.height = (std::numeric_limits<s32>::max)();

    VkClearRect clear_rect{
        .rect = regs.clear_control.use_scissor ? GetScissorState(regs, 0, up_scale, down_shift)
                                               : default_scissor,
        .baseArrayLayer = base_array_layer,
        .layerCount = clear_layers.count,
    };
    const auto clamp_rect_to_render_area = [render_area](VkRect2D& rect) -> bool {
        const auto clamp_axis = [](s32& offset, u32& extent, u32 limit) {
            auto clamp_offset = [&offset, limit]() {
                if (limit == 0) {
                    offset = 0;
                    return;
                }
                offset = std::clamp(offset, 0, static_cast<s32>(limit));
            };

            if (extent == 0) {
                clamp_offset();
                return;
            }
            if (offset < 0) {
                const u32 shrink = (std::min)(extent, static_cast<u32>(-offset));
                extent -= shrink;
                offset = 0;
            }
            if (limit == 0) {
                extent = 0;
                offset = 0;
                return;
            }
            if (offset >= s32(limit)) {
                offset = s32(limit);
                extent = 0;
                return;
            }
            const u64 end_coord = u64(offset) + extent;
            if (end_coord > limit) {
                extent = limit - u32(offset);
            }
        };

        clamp_axis(rect.offset.x, rect.extent.width, render_area.width);
        clamp_axis(rect.offset.y, rect.extent.height, render_area.height);
        return rect.extent.width != 0 && rect.extent.height != 0;
    };
    if (!clamp_rect_to_render_area(clear_rect.rect)) {
        return;
    }

    if (VideoCommon::RenderTrace::SampleFrame(render_trace_frame) && render_trace_clears++ < 2048) {
        const u32 target = regs.clear_surface.RT;
        LOG_DEBUG(Render_Vulkan,
                  "Render trace clear: frame={} docked={} color={} depth={} stencil={} "
                  "color_target={} color_address={:#x} depth_address={:#x} depth_value={} base_layer={} layers={} "
                  "framebuffer_layers={} rect=({},{} {}x{})",
                  render_trace_frame, Settings::IsDockedMode(), use_color, use_depth, use_stencil,
                  target, target < regs.rt.size() ? regs.rt[target].Address() : 0,
                  regs.zeta.Address(), regs.clear_depth,
                  clear_rect.baseArrayLayer, clear_rect.layerCount, framebuffer->Layers(),
                  clear_rect.rect.offset.x, clear_rect.rect.offset.y,
                  clear_rect.rect.extent.width, clear_rect.rect.extent.height);
    }

    const bool clear_covers_render_area =
        clear_rect.rect.offset.x == 0 && clear_rect.rect.offset.y == 0 &&
        clear_rect.rect.extent.width >= render_area.width &&
        clear_rect.rect.extent.height >= render_area.height;
    const bool clear_deferrable = ENABLE_DEFERRED_CLEAR &&
                                  (!regs.clear_control.use_scissor || clear_covers_render_area) &&
                                  clear_layers.covers_all_layers &&
                                  (!use_color || color_full_channels) && ds_deferrable;
    // DUFOLIUM_PERF_CLEAR_DEFER_SWITCH=1: a clear of another framebuffer than the active pass's
    // ends that pass here (RequestRenderpass would end it anyway) and becomes the next pass's
    // load-op clear, instead of a pass that loads the attachments and then clears them.
    // A hot switch (Common::HotSwitch): each clear decides on its own.
    const bool defer_on_switch =
        Common::HotSwitch::On(Common::HotSwitch::Id::ClearDeferSwitch);
    if (defer_on_switch && clear_deferrable && scheduler.IsRenderPassActive() &&
        !scheduler.IsRenderPassActiveOn(framebuffer)) {
        Common::HotSwitch::Used(Common::HotSwitch::Id::ClearDeferSwitch);
        scheduler.RequestOutsideRenderPassOperationContext();
    }
    const bool can_defer_clear = clear_deferrable && !scheduler.IsRenderPassActive();
    if (!can_defer_clear) {
        TraceZetaPass(regs, framebuffer, scheduler);
        scheduler.RequestRenderpass(framebuffer);
    }

    query_cache.NotifySegment(true);
    // Deferred load-op clears have no render pass yet. Starting a query here
    // would begin it outside the pass and end it inside the next draw's pass.
    query_cache.CounterEnable(VideoCommon::QueryType::ZPassPixelCount64,
                              !can_defer_clear && regs.zpass_pixel_count_enable);
    UpdateViewportsState(regs);

    const u32 color_attachment = regs.clear_surface.RT;
    if (use_color && framebuffer->HasAspectColorBit(color_attachment)) {
        const auto format = VideoCore::Surface::PixelFormatFromRenderTargetFormat(regs.rt[color_attachment].format);
        bool is_integer = IsPixelFormatInteger(format);
        bool is_signed = IsPixelFormatSignedInteger(format);
        size_t int_size = PixelComponentSizeBitsInteger(format);
        VkClearValue clear_value{};
        if (!is_integer) {
            std::memcpy(clear_value.color.float32, regs.clear_color.data(), regs.clear_color.size() * sizeof(f32));
        } else if (!is_signed) {
            for (size_t i = 0; i < 4; i++)
                clear_value.color.uint32[i] = u32(f32(u64(int_size) << 1U) * regs.clear_color[i]);
        } else {
            for (size_t i = 0; i < 4; i++)
                clear_value.color.int32[i] = s32(f32(s64(int_size - 1) << 1) * (regs.clear_color[i] - 0.5f));
        }

        if (color_full_channels) {
            if (can_defer_clear) {
                scheduler.DeferColorClear(framebuffer, color_attachment, clear_value);
            } else {
                scheduler.Record([color_attachment, clear_value, clear_rect](vk::CommandBuffer cmdbuf) {
                    const VkClearAttachment attachment{
                        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                        .colorAttachment = color_attachment,
                        .clearValue = clear_value,
                    };
                    cmdbuf.ClearAttachments(attachment, clear_rect);
                });
            }
        } else {
            u8 color_mask = u8(regs.clear_surface.R | regs.clear_surface.G << 1 | regs.clear_surface.B << 2 | regs.clear_surface.A << 3);
            Region2D dst_region = {
                Offset2D{.x = clear_rect.rect.offset.x, .y = clear_rect.rect.offset.y},
                Offset2D{.x = clear_rect.rect.offset.x + s32(clear_rect.rect.extent.width),
                         .y = clear_rect.rect.offset.y + s32(clear_rect.rect.extent.height)}};
            blit_image.ClearColor(framebuffer, color_mask, regs.clear_color, dst_region);
        }
    }

    if (!use_depth && !use_stencil) {
        return;
    }
    VkImageAspectFlags aspect_flags = 0;
    if (use_depth && framebuffer->HasAspectDepthBit()) {
        aspect_flags |= VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    if (use_stencil && framebuffer->HasAspectStencilBit()) {
        aspect_flags |= VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    if (aspect_flags == 0) {
        return;
    }
    const bool trace_zeta = ZetaTraceShouldLog(regs.zeta_size.width, regs.zeta_size.height);
    const u32 zeta_samples = trace_zeta ? static_cast<u32>(framebuffer->Samples()) : 1;
    const auto watch_clear = [&](std::string_view path_label) {
        if (!ImageWatchEnabled() || regs.zeta.Address() == 0) {
            return;
        }
        ImageWatchClear(
            ImageWatchTarget{
                .gpu_addr = regs.zeta.Address(),
                .range_bytes = static_cast<u64>(regs.zeta_size.width) * regs.zeta_size.height * 4,
                .width = regs.zeta_size.width,
                .height = regs.zeta_size.height,
                .depth = 1,
                .layers = clear_rect.layerCount,
                .mips = 1,
                .format = static_cast<u32>(regs.zeta.format),
                .samples = zeta_samples,
            },
            fmt::format(
                "path={} rect=[{},{}]-[{},{}] depth={} stencil={} use_depth={} use_stencil={}",
                path_label, clear_rect.rect.offset.x, clear_rect.rect.offset.y,
                clear_rect.rect.offset.x + s32(clear_rect.rect.extent.width),
                clear_rect.rect.offset.y + s32(clear_rect.rect.extent.height), regs.clear_depth,
                regs.clear_stencil, use_depth, use_stencil));
    };

    if (use_stencil && framebuffer->HasAspectStencilBit() && regs.stencil_front_mask != 0xFF &&
        regs.stencil_front_mask != 0) {
        Region2D dst_region = {
            Offset2D{.x = clear_rect.rect.offset.x, .y = clear_rect.rect.offset.y},
            Offset2D{.x = clear_rect.rect.offset.x + s32(clear_rect.rect.extent.width),
                     .y = clear_rect.rect.offset.y + s32(clear_rect.rect.extent.height)}};
        if (trace_zeta) {
            ZetaTraceLog(
                regs.zeta.Address(), regs.zeta_size.width, regs.zeta_size.height,
                static_cast<u32>(regs.zeta.format), zeta_samples, "clear",
                fmt::format(
                    "path=blit_depth_stencil rect=[{},{}]-[{},{}] depth={} scissor={} clip={}x{}",
                    dst_region.start.x, dst_region.start.y, dst_region.end.x, dst_region.end.y,
                    regs.clear_depth, regs.clear_control.use_scissor, regs.surface_clip.width.Value(),
                    regs.surface_clip.height.Value()));
        }
        watch_clear("blit_depth_stencil");
        blit_image.ClearDepthStencil(framebuffer, use_depth, regs.clear_depth,
                                     u8(regs.stencil_front_mask), regs.clear_stencil,
                                     regs.stencil_front_func_mask, dst_region);
    } else if (can_defer_clear) {
        VkClearValue ds_value{};
        ds_value.depthStencil.depth = regs.clear_depth;
        ds_value.depthStencil.stencil = regs.clear_stencil;
        if (trace_zeta) {
            ZetaTraceLog(regs.zeta.Address(), regs.zeta_size.width, regs.zeta_size.height,
                         static_cast<u32>(regs.zeta.format), zeta_samples, "clear",
                         fmt::format("path=deferred_clear depth={} stencil={} full_area={}",
                                     regs.clear_depth, regs.clear_stencil, clear_covers_render_area));
        }
        watch_clear("deferred_clear");
        scheduler.DeferDepthStencilClear(framebuffer, ds_value);
    } else {
        if (trace_zeta) {
            ZetaTraceLog(
                regs.zeta.Address(), regs.zeta_size.width, regs.zeta_size.height,
                static_cast<u32>(regs.zeta.format), zeta_samples, "clear",
                fmt::format("path=vkCmdClearAttachments rect=[{},{}]-[{},{}] depth={} stencil={}",
                            clear_rect.rect.offset.x, clear_rect.rect.offset.y,
                            clear_rect.rect.offset.x + s32(clear_rect.rect.extent.width),
                            clear_rect.rect.offset.y + s32(clear_rect.rect.extent.height),
                            regs.clear_depth, regs.clear_stencil));
        }
        watch_clear("vkCmdClearAttachments");
        scheduler.Record([clear_depth = regs.clear_depth, clear_stencil = regs.clear_stencil,
                          clear_rect, aspect_flags](vk::CommandBuffer cmdbuf) {
            VkClearAttachment attachment;
            attachment.aspectMask = aspect_flags;
            attachment.colorAttachment = 0;
            attachment.clearValue.depthStencil.depth = clear_depth;
            attachment.clearValue.depthStencil.stencil = clear_stencil;
            cmdbuf.ClearAttachments(attachment, clear_rect);
        });
    }
    // Depth/stencil was written inside the active pass (a deferred clear marks its own pass).
    scheduler.MarkRenderPassDepthWrite();
}

namespace {
/// The native program whose dispatch publishes an image it names in its first constant buffer.
constexpr u64 PublishingProgramKey = 0x6e0ae200ee9aa220ULL;
} // Anonymous namespace

void RasterizerVulkan::DispatchCompute() {
    VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::Compute};
    VideoCommon::Nx2Crumbs::Scope crumb{VideoCommon::Nx2Crumbs::Phase::Dispatch,
                                        VideoCommon::Nx2Crumbs::Scope::Quiet{}};
    if (VideoCommon::Nx2PassReplaySizing::g_on) [[unlikely]] {
        replay_sizer.OnOther();
    }
    FlushWork();
    gpu_memory->FlushCaching();
    if (frame_dump.Capturing()) {
        frame_dump.EndPass();
        frame_dump.DrainIfFull();
    }
    if (flash_watch.WatchesPasses()) {
        flash_watch.EndPass();
    }

    u64 native_key{};
    ComputePipeline* const pipeline{pipeline_cache.CurrentComputePipeline(native_key)};
    if (!pipeline) {
        if (kepler_compute->IsNativeMode()) throw Shader::RuntimeError("Native compute pipeline unavailable");
        return;
    }
    // DUFOLIUM_HANG_WATCH_SPLIT: a listed dispatch gets a submission of its own (the closing
    // flush runs after the locks below are released).
    const bool hang_split = HangSplitListed(pipeline->ShaderHash());
    if (hang_split) [[unlikely]] {
        scheduler.Flush();
        const auto& qmd{kepler_compute->launch_description};
        const auto indirect = kepler_compute->GetIndirectComputeAddress();
        std::string note = fmt::format("dispatch cs {:016x} groups {}x{}x{} block {}x{}x{}",
                                       pipeline->ShaderHash(), qmd.grid_dim_x, qmd.grid_dim_y,
                                       qmd.grid_dim_z, qmd.block_dim_x, qmd.block_dim_y,
                                       qmd.block_dim_z);
        if (indirect) {
            note += fmt::format(" indirect at {:#x}: {}x{}x{}", *indirect,
                                gpu_memory->Read<u32>(*indirect),
                                gpu_memory->Read<u32>(*indirect + 4),
                                gpu_memory->Read<u32>(*indirect + 8));
        }
        scheduler.HangNote(std::move(note));
        ++g_hang_split.dispatches;
        HangSplitReport();
    }
    SCOPE_EXIT {
        if (hang_split) [[unlikely]] {
            scheduler.Flush();
        }
    };
    std::scoped_lock lock{texture_cache.mutex, buffer_cache.mutex};
    std::optional<ByteAddressedShadow> byte_addressed_shadow;
    buffer_cache.Nx2CollectListCopies(true);
    SCOPE_EXIT {
        buffer_cache.Nx2CollectListCopies(false);
        if (byte_addressed_shadow) {
            texture_cache_runtime.RetireByteAddressedShadow(*byte_addressed_shadow);
        }
    };
    const auto indirect_address = kepler_compute->GetIndirectComputeAddress();
    constexpr bool can_replace = false;
    ComputePipeline::BindCommand deferred_bind;
    switch (pipeline->Configure(*kepler_compute, *gpu_memory, scheduler, buffer_cache,
                                texture_cache, texture_cache_runtime, pipeline_cache,
                                byte_addressed_shadow, can_replace ? &deferred_bind : nullptr)) {
    case ComputePipeline::ConfigureResult::Ready:
        break;
    case ComputePipeline::ConfigureResult::Failed:
        if (kepler_compute->IsNativeMode()) throw Shader::RuntimeError("Native compute resources unavailable");
        return;
    case ComputePipeline::ConfigureResult::Skipped:
        // DUFOLIUM_ASYNC_COMPUTE_SKIP: the pipeline is still building.
        return;
    }
    SCOPE_EXIT {
        if (!frame_dump.Capturing() && !flash_watch.WatchesPasses()) {
            return;
        }
        boost::container::small_vector<ImageView*, 8> written;
        for (const VideoCommon::ImageViewId id : pipeline->WrittenImages()) {
            written.push_back(&texture_cache.GetImageView(id));
        }
        if (frame_dump.Capturing()) {
            frame_dump.CaptureDispatch(pipeline->ShaderHash(), written);
        }
        if (flash_watch.WatchesPasses()) {
            flash_watch.NoteDispatch(pipeline->ShaderHash(), written);
        }
    };
    TracePendingCpuWrites(true, std::array{pipeline->ShaderHash()});
    if (ImageWatchEnabled()) {
        const u64 pipeline_hash = pipeline->ShaderHash();
        for (const auto& sampled_image : pipeline->SampledImages()) {
            if (!sampled_image.id) {
                continue;
            }
            const auto& view = texture_cache.GetImageView(sampled_image.id);
            const Image* const backing = view.BackingImage();
            const auto& sampler = texture_cache.GetSampler(sampled_image.sampler);
            const VkSamplerCreateInfo& ci = sampler.CreateInfo();
            ImageWatchTarget target{
                .image_id = view.image_id.Value(),
                .gpu_addr = view.gpu_addr,
                .range_bytes = backing ? backing->guest_size_bytes : 0,
                .width = view.size.width,
                .height = view.size.height,
                .depth = view.size.depth,
                .layers = static_cast<u32>(view.range.extent.layers),
                .mips = static_cast<u32>(view.range.extent.levels),
                .format = static_cast<u32>(view.format),
                .samples = static_cast<u32>(view.Samples()),
                .scale = view.IsRescaled() ? Settings::values.resolution_info.up_scale : 1.0f,
            };
            if (!ImageWatchMatches(target)) {
                continue;
            }
            const VkComponentMapping swz = view.Swizzle();
            const std::string sample_extra = fmt::format(
                "stage=5 tic={} view_type={} view_fmt={} swizzle=[{},{},{},{}] base_level={} "
                "levels={} base_layer={} layers={} compare={} compare_op={} min={} mag={} "
                "wrap=[{},{},{}] lod_bias={}",
                sampled_image.tic, static_cast<u32>(view.type), static_cast<u32>(view.format),
                static_cast<u32>(swz.r), static_cast<u32>(swz.g), static_cast<u32>(swz.b),
                static_cast<u32>(swz.a), view.range.base.level, view.range.extent.levels,
                view.range.base.layer, view.range.extent.layers, ci.compareEnable != VK_FALSE,
                static_cast<u32>(ci.compareOp), static_cast<u32>(ci.minFilter),
                static_cast<u32>(ci.magFilter), static_cast<u32>(ci.addressModeU),
                static_cast<u32>(ci.addressModeV), static_cast<u32>(ci.addressModeW),
                ci.mipLodBias);
            ImageWatchSample(target, pipeline_hash, sample_extra);
            ImageWatchDump(target, pipeline_hash, "compute");
        }
    }
    if (frame_dump.CapturingSampled()) {
        boost::container::small_vector<FrameDump::Sampled, 16> sampled;
        for (const auto& image : pipeline->SampledImages()) {
            sampled.push_back({5, image.tic, &texture_cache.GetImageView(image.id),
                               &texture_cache.GetSampler(image.sampler)});
        }
        frame_dump.SetGpuMemory(gpu_memory);
        frame_dump.NoteDispatchSampled(pipeline->ShaderHash(), sampled);
    }
    if (frame_dump.CapturingBuffers()) {
        FrameDumpBuffers(true, std::array{pipeline->ShaderHash()});
    }

    const auto& qmd{kepler_compute->launch_description};
    const auto publish_collision_map = [&] {
        if (native_key != PublishingProgramKey ||
            (qmd.const_buffer_enable_mask & 1) == 0) {
            return;
        }
        const auto& constants = qmd.const_buffer_config[0];
        if (constants.size < 0x3c) {
            return;
        }
        // WaterSurfaceCollisionHeightMap exposes its output handle in CB0.
        const u32 handle = gpu_memory->Read<u32>(constants.Address() + 0x38);
        const u32 index = Tegra::Texture::TexturePair(handle, qmd.linked_tsc != 0).first;
        texture_cache.PublishComputeCollisionImage(index);
    };
    // Earlier writes must be visible to the dispatch, its indirect arguments included, and what it
    // writes to the next render pass.
    scheduler.NoteComputeWrites();
    if (frame_dump.CapturingBuffers()) {
        std::optional<std::array<u32, 3>> indirect_grid;
        if (indirect_address) {
            indirect_grid = std::array{gpu_memory->Read<u32>(*indirect_address),
                                       gpu_memory->Read<u32>(*indirect_address + 4),
                                       gpu_memory->Read<u32>(*indirect_address + 8)};
        }
        frame_dump.NoteLaunch(pipeline->ShaderHash(),
                              {qmd.grid_dim_x, qmd.grid_dim_y, qmd.grid_dim_z},
                              {qmd.block_dim_x, qmd.block_dim_y, qmd.block_dim_z},
                              indirect_address, indirect_grid);
    }
    if (indirect_address) {
        // DispatchIndirect
        static constexpr auto sync_info = VideoCommon::ObtainBufferSynchronize::FullSynchronize;
        const auto post_op = VideoCommon::ObtainBufferOperation::DiscardWrite;
        const auto [buffer, offset] =
            buffer_cache.ObtainBuffer(*indirect_address, 12, sync_info, post_op);
        scheduler.RequestOutsideRenderPassOperationContext();
        scheduler.TraceComputePipeline(pipeline->ShaderHash());
        const u32 timer_slot = scheduler.TimerBeginWork(PassTimer::Kind::Compute,
                                                        pipeline->ShaderHash()); // PERF-11b
        scheduler.Record([this, pipeline, indirect_buffer = buffer->Handle(),
                          indirect_offset = offset](vk::CommandBuffer cmdbuf) {
            RecordDispatchBarrier(cmdbuf);
            if (!pipeline->IsBound() || scheduler.ComputeDescriptorSetMissing()) {
                return;
            }
            scheduler.TraceGpuWork(cmdbuf, pipeline->ShaderHash(), 0, {}, [&] {
                cmdbuf.DispatchIndirect(indirect_buffer, indirect_offset);
            });
        });
        scheduler.TimerEndWork(timer_slot);
        buffer_cache.NoteWorkRecorded(true);
        SubmitNx2ListCopies();
        publish_collision_map();
        return;
    }
    const std::array<u32, 3> dim{qmd.grid_dim_x, qmd.grid_dim_y, qmd.grid_dim_z};
    const std::array<u32, 3> max_dim{device.GetMaxComputeWorkGroupCount()};
    if (dim[0] > max_dim[0] || dim[1] > max_dim[1] || dim[2] > max_dim[2]) {
        return;
    }
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.TraceComputePipeline(pipeline->ShaderHash());
    const u32 timer_slot = scheduler.TimerBeginWork(PassTimer::Kind::Compute,
                                                    pipeline->ShaderHash()); // PERF-11b
    scheduler.Record([this, pipeline, dim, byte_addressed_shadow, bind = std::move(deferred_bind)
                     ](vk::CommandBuffer cmdbuf) {
        RecordDispatchBarrier(cmdbuf);
        if (bind) {
            bind(cmdbuf);
        }
        if (!pipeline->IsBound() || scheduler.ComputeDescriptorSetMissing()) {
            return;
        }
        if (byte_addressed_shadow) {
            TextureCacheRuntime::CopyByteAddressedShadow(cmdbuf, *byte_addressed_shadow, false);
        }
        scheduler.TraceGpuWork(cmdbuf, pipeline->ShaderHash(), 0, dim,
                               [&] { cmdbuf.Dispatch(dim[0], dim[1], dim[2]); });
        if (byte_addressed_shadow) {
            TextureCacheRuntime::CopyByteAddressedShadow(cmdbuf, *byte_addressed_shadow, true);
        }
    });
    scheduler.TimerEndWork(timer_slot);
    if (can_replace) {
        // The deferred native binding may follow DLSS's command buffer bindings.
        scheduler.InvalidateState();
    }
    buffer_cache.NoteWorkRecorded(true);
    SubmitNx2ListCopies();
    publish_collision_map();

    // Log compute dispatch
    if (GPU::Logging::IsActive() &&
        Settings::values.gpu_log_vulkan_calls.GetValue()) {
        const std::string params = fmt::format("groupCountX={}, groupCountY={}, groupCountZ={}",
            dim[0], dim[1], dim[2]);
        GPU::Logging::GPULogger::GetInstance().LogVulkanCall(
            "vkCmdDispatch", params, VK_SUCCESS);
    }
}

void RasterizerVulkan::ResetCounter(VideoCommon::QueryType type) {
    if (VideoCommon::Nx2PassReplaySizing::g_on) [[unlikely]] {
        replay_sizer.OnOther();
    }
    switch (type) {
    case VideoCommon::QueryType::ZPassPixelCount64:
    case VideoCommon::QueryType::StreamingByteCount:
    case VideoCommon::QueryType::StreamingPrimitivesSucceeded:
    case VideoCommon::QueryType::VtgPrimitivesOut:
        query_cache.CounterReset(type);
        return;
    default:
        LOG_DEBUG(Render_Vulkan, "Unimplemented counter reset={}", type);
        return;
    }
}

void RasterizerVulkan::Query(GPUVAddr gpu_addr, VideoCommon::QueryType type,
                             VideoCommon::QueryPropertiesFlags flags, u32 payload, u32 subreport) {
    if (VideoCommon::Nx2PassReplaySizing::g_on) [[unlikely]] {
        replay_sizer.OnOther();
    }
    if (type == VideoCommon::QueryType::Payload &&
        True(flags & VideoCommon::QueryPropertiesFlags::IsAFence)) {
        Tegra::Engines::NoteReleaseRan(gpu_addr, payload);
    }
    query_cache.CounterReport(gpu_addr, type, flags, payload, subreport);
}

void RasterizerVulkan::BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr,
                                                 u32 size) {
    buffer_cache.BindGraphicsUniformBuffer(stage, index, gpu_addr, size);
}

void Vulkan::RasterizerVulkan::DisableGraphicsUniformBuffer(size_t stage, u32 index) {
    buffer_cache.DisableGraphicsUniformBuffer(stage, index);
}

void RasterizerVulkan::FlushAll() {}

void RasterizerVulkan::SubmitNx2ListCopies() {
    // Submitted at once: ReadGpuWrittenCommands waits on these copies, so they can't sit out
    // the longer DeferFlush interval (#161).
    if (buffer_cache.Nx2CopyListPages(scheduler.CurrentTick())) {
        scheduler.Flush();
    }
}

VideoCore::RasterizerInterface::GpuWrittenList RasterizerVulkan::ReadGpuWrittenCommandList(
    DAddr addr, std::span<u8> out, bool past_sync, u64* pending_tick) {
    // No cache lock: the front only reads the copies, under their own lock.
    switch (buffer_cache.Nx2ReadListCopy(addr, out, past_sync, pending_tick)) {
    case BufferCache::Nx2ListRead::Copied:
        return GpuWrittenList::Copied;
    case BufferCache::Nx2ListRead::Synced:
        return GpuWrittenList::Synced;
    case BufferCache::Nx2ListRead::NeedsSync:
        return GpuWrittenList::NeedsSync;
    case BufferCache::Nx2ListRead::Pending:
        return GpuWrittenList::Pending;
    default:
        return GpuWrittenList::Unknown;
    }
}

bool RasterizerVulkan::IsGpuTickDone(u64 tick) {
    if (scheduler.IsFree(tick)) {
        return true;
    }
    // A deferred submission (Scheduler::DeferFlush) is only made by the split's back: ask it to
    // submit, or the tick never completes while the front polls.
    if (!scheduler.IsSubmitted(tick) && VideoCommon::GpuSplit::Get().Active()) {
        VideoCommon::GpuSplit::Get().RequestIdleHook();
    }
    scheduler.GetMasterSemaphore().Refresh();
    return scheduler.IsFree(tick);
}

void RasterizerVulkan::NoteGpuWrittenCommandListSynced(DAddr page) {
    buffer_cache.Nx2NoteListSynced(page);
}

void RasterizerVulkan::FlushGpuWrittenCommandListPages(std::span<const DAddr> pages) {
    gpu.InvalidateGPUCache();
    std::scoped_lock lock{buffer_cache.mutex};
    buffer_cache.Nx2FlushListPages(pages);
}

bool RasterizerVulkan::HasCachedReports(DAddr addr, u64 size) {
    return query_cache.HasCachedReports(addr, size);
}

void RasterizerVulkan::FlushRegion(DAddr addr, u64 size, VideoCommon::CacheType which) {
    if (addr == 0 || size == 0) {
        return;
    }
    if (True(which & (VideoCommon::CacheType::TextureCache | VideoCommon::CacheType::BufferCache))) {
        // CPU writes into GPU-written memory are only collected when they happen. Apply them
        // first, or the download writes the stale GPU copy over them: the other game demo writes a
        // native program over memory a compute pass had bound as a written texel buffer, and its
        // title menu or background read as zeros once the shader cache's read flushed it.
        gpu.InvalidateGPUCache();
    }
    if (True(which & VideoCommon::CacheType::TextureCache)) {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.DownloadMemory(addr, size);
    }
    if ((True(which & VideoCommon::CacheType::BufferCache))) {
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.DownloadMemory(addr, size);
    }
    if ((True(which & VideoCommon::CacheType::QueryCache))) {
        query_cache.FlushRegion(addr, size);
    }
}

void RasterizerVulkan::FlushRegionForRead(DAddr addr, u64 size) {
    if (addr == 0 || size == 0) {
        return;
    }
    // As FlushRegion, but the buffer cache doesn't wait for the host GPU here (Scheduler::Finish,
    // with its lock held): the reading thread does, in FinishRead.
    gpu.InvalidateGPUCache();
    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.DownloadMemory(addr, size);
    }
    {
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.DownloadMemoryForRead(addr, size);
    }
    query_cache.FlushRegion(addr, size);
}

void RasterizerVulkan::FinishRead(DAddr addr, u64 size) {
    buffer_cache.FinishReadDownloads(addr, size);
}

bool RasterizerVulkan::NoteReportPending(DAddr addr, u64 size) {
    // DUFOLIUM_PERF_QUERY_LEAN: a report per draw, rarely on a
    // page the guest reads back: most skip the buffer cache's lock.
    if (VideoCommon::QueryLean() && !buffer_cache.MayBeReadBackPage(addr)) {
        return false;
    }
    std::scoped_lock lock{buffer_cache.mutex};
    return buffer_cache.NoteReportPending(addr, size);
}

void RasterizerVulkan::FinishReport(DAddr addr, u64 size) {
    std::scoped_lock lock{buffer_cache.mutex};
    buffer_cache.FinishReport(addr, size);
}

bool RasterizerVulkan::MustFlushRegion(DAddr addr, u64 size, VideoCommon::CacheType which) {
    // The split's front asks this before each macro DMA read, and the back holds the buffer
    // cache's lock through each draw: pages the GPU never wrote need no look under it.
    if (True(which & VideoCommon::CacheType::BufferCache) &&
        (!Tegra::g_nx2_ampere.load(std::memory_order_relaxed) ||
         Tegra::Nx2MayBeGpuWritten(addr, size))) {
        std::scoped_lock lock{buffer_cache.mutex};
        if (buffer_cache.IsRegionGpuModified(addr, size)) {
            return true;
        }
    }
    if (!Settings::IsGPULevelHighAt(Settings::HighGate::TextureGpuModified)) {
        return false;
    }
    if (True(which & VideoCommon::CacheType::TextureCache)) {
        std::scoped_lock lock{texture_cache.mutex};
        return texture_cache.IsRegionGpuModified(addr, size);
    }
    return false;
}

bool RasterizerVulkan::MayHoldGpuWrittenBuffers(DAddr addr, u64 size) {
    // A store run in place on a page that holds no GPU data any more is still a correct write
    // (collected for the GPU thread), so the lock-free superset is enough.
    const DAddr page_begin = Common::AlignDown(addr, Core::DEVICE_PAGESIZE);
    const DAddr page_end = Common::AlignUp(addr + size, Core::DEVICE_PAGESIZE);
    return buffer_cache.PagesMayHoldGpuWrites(page_begin, page_end - page_begin);
}

bool RasterizerVulkan::HasPendingQueries(DAddr addr, u64 size) {
    return query_cache.IsRegionGpuModified(addr, size);
}

bool RasterizerVulkan::HoldsQueries(DAddr addr, u64 size) {
    return query_cache.HoldsQueries(addr, size);
}

namespace {

/// DUFOLIUM_TEST_READ_SKIP_LOCKS use counter: guest reads that took the texture and buffer cache
/// locks and those that skipped them, logged at the first read and every 2^18 reads.
void CountReadSkipLocks(bool texture_lock, bool buffer_lock) {
    static std::atomic<u64> reads{};
    static std::atomic<u64> texture_locks{};
    static std::atomic<u64> buffer_locks{};
    texture_locks.fetch_add(texture_lock ? 1 : 0, std::memory_order_relaxed);
    buffer_locks.fetch_add(buffer_lock ? 1 : 0, std::memory_order_relaxed);
    const u64 count = reads.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count == 1 || (count & ((u64{1} << 18) - 1)) == 0) {
        const u64 textures = texture_locks.load(std::memory_order_relaxed);
        const u64 buffers = buffer_locks.load(std::memory_order_relaxed);
        LOG_INFO(Render_Vulkan,
                 "Read skip locks: on (DUFOLIUM_TEST_READ_SKIP_LOCKS): {} guest reads, texture "
                 "cache lock taken {} / skipped {}, buffer cache lock taken {} / skipped {}",
                 count, textures, count - textures, buffers, count - buffers);
    }
}

} // Anonymous namespace

VideoCore::RasterizerDownloadArea RasterizerVulkan::GetFlushArea(DAddr addr, u64 size) {
    const bool skip_locks = Tegra::Nx2ReadSkipLocks();
    if (skip_locks) [[unlikely]] {
        CountReadSkipLocks(texture_cache.page_filter.Any(addr, size),
                           buffer_cache.FlushesOnCpuRead() &&
                               (!Tegra::g_nx2_ampere.load(std::memory_order_relaxed) ||
                                Tegra::Nx2MayBeGpuWritten(addr, size)));
    }
    std::optional<VideoCore::RasterizerDownloadArea> texture_area;
    if (!skip_locks || texture_cache.page_filter.Any(addr, size)) {
        std::scoped_lock lock{texture_cache.mutex};
        texture_area = texture_cache.GetFlushArea(addr, size);
    }
    if (texture_area) {
        // The core disarmed the read's pages before asking, and skips later reads in this area,
        // even through another device alias of those pages. The buffer cache arms only pages it
        // doesn't count as armed, so it must forget the whole area.
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.ForgetReadTraps(texture_area->start_address,
                                     texture_area->end_address - texture_area->start_address);
        return *texture_area;
    }
    if (buffer_cache.FlushesOnCpuRead() &&
        (!skip_locks || !Tegra::g_nx2_ampere.load(std::memory_order_relaxed) ||
         Tegra::Nx2MayBeGpuWritten(addr, size))) {
        std::scoped_lock lock{buffer_cache.mutex};
        auto area = buffer_cache.GetFlushArea(addr, size);
        if (area) {
            return *area;
        }
    }
    VideoCore::RasterizerDownloadArea new_area{
        .start_address = Common::AlignDown(addr, Core::DEVICE_PAGESIZE),
        .end_address = Common::AlignUp(addr + size, Core::DEVICE_PAGESIZE),
        .preemtive = true,
    };
    return new_area;
}

void RasterizerVulkan::PrepareRegionWrite(DAddr addr, u64 size, VideoCommon::CacheType which) {
    if (addr == 0 || size == 0 || False(which & VideoCommon::CacheType::BufferCache)) {
        return;
    }
    std::scoped_lock lock{buffer_cache.mutex};
    // MemoryManager landed the read downloads here just before (FinishRead) and writes guest memory
    // next. Landing a newer one would wait for the host GPU with the lock held, from any thread.
    buffer_cache.ClearReplacedDownload(addr, size);
}

void RasterizerVulkan::InvalidateRegion(DAddr addr, u64 size, VideoCommon::CacheType which) {
    if (addr == 0 || size == 0) {
        return;
    }
    VideoCommon::Nx2FastDraw::NoteCpuWrite(addr, size); // PERF-70
    if (True(which & VideoCommon::CacheType::TextureCache)) {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.WriteMemory(addr, size, "RasterizerVulkan::InvalidateRegion");
    }
    if ((True(which & VideoCommon::CacheType::BufferCache))) {
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.WriteMemory(addr, size);
    }
    if ((True(which & VideoCommon::CacheType::QueryCache))) {
        query_cache.InvalidateRegion(addr, size);
    }
    if ((True(which & VideoCommon::CacheType::ShaderCache))) {
        pipeline_cache.InvalidateRegion(addr, size);
    }
}

void RasterizerVulkan::InnerInvalidation(std::span<const std::pair<DAddr, std::size_t>> sequences) {
    // The GPU's own cached writes (constant buffer data, every draw): most land where no image,
    // query or shader was ever registered, which page_filter tells without the caches' locks.
    const auto any = [&](const VideoCommon::PageFilter& filter) {
        for (const auto& [addr, size] : sequences) {
            if (filter.Any(addr, size)) {
                return true;
            }
        }
        return false;
    };
    // Even with skip_cpu_inner_invalidation: engines writing images in software (DMA pitch to
    // block linear copies of decoded video frames) reach the texture cache only through here.
    if (any(texture_cache.page_filter)) {
        std::scoped_lock lock{texture_cache.mutex};
        for (const auto& [addr, size] : sequences) {
            texture_cache.WriteMemory(addr, size, "RasterizerVulkan::InnerInvalidation");
        }
    }
    if (Settings::values.skip_cpu_inner_invalidation.GetValue()) {
        return;
    }
    {
        std::scoped_lock lock{buffer_cache.mutex};
        for (const auto& [addr, size] : sequences) {
            buffer_cache.WriteMemory(addr, size);
        }
    }
    if (any(query_cache.page_filter)) {
        for (const auto& [addr, size] : sequences) {
            query_cache.InvalidateRegion(addr, size);
        }
    }
    if (any(pipeline_cache.page_filter)) {
        pipeline_cache.InvalidateRegions(sequences);
    }
}

bool RasterizerVulkan::OnCPUWrite(DAddr addr, u64 size) {
    DEBUG_ASSERT(addr != 0 || size != 0);
    VideoCommon::Nx2FastDraw::NoteCpuWrite(addr, size); // PERF-70
    // A write next to GPU-written data off the scheduler's thread is collected for the GPU thread
    // below anyway: decide that without the buffer cache's mutex (the GPU thread holds it through
    // every draw). A collected write is correct for any page, so the superset is enough.
    if (!VideoCommon::GpuSplit::OwnsScheduler() &&
        buffer_cache.PagesMayHoldGpuWrites(Common::AlignDown(addr, Core::DEVICE_PAGESIZE),
                                           Common::AlignUp(addr + size, Core::DEVICE_PAGESIZE) -
                                               Common::AlignDown(addr, Core::DEVICE_PAGESIZE))) {
        return true;
    }
    {
        // The pages the write untracks change their host protection after the lock is dropped:
        // drawing waited for those system calls (~1 µs each, thousands a second in water-heavy
        // scenes). A write trapping on a page still protected until then finds the page
        // already untracked and changes nothing. Off the scheduler's owner the write only
        // untracks pages (BufferCache::WriteMemory uploads only on the owner), which is all that
        // may wait. Device unmaps wait for these changes, as one applied to an unmapped page is
        // lost (BeginDeferredCachedUpdates).
        // DUFOLIUM_DEFER_PROTECT=1 (off by default). A hot switch: decided per write, and Unmap waits for the changes in
        // flight whatever the value.
        static thread_local VideoCommon::DeferredPageCaching deferred;
        const bool defer = VideoCommon::t_deferred_page_caching == nullptr &&
                           Common::HotSwitch::On(Common::HotSwitch::Id::DeferProtect) &&
                           !VideoCommon::GpuSplit::OwnsScheduler();
        bool gpu_modified;
        {
            std::scoped_lock lock{buffer_cache.mutex};
            if (defer) {
                VideoCommon::t_deferred_page_caching = &deferred;
            }
            gpu_modified = buffer_cache.OnCPUWrite(addr, size);
            if (defer) {
                VideoCommon::t_deferred_page_caching = nullptr;
                if (!deferred.Empty()) {
                    device_memory.BeginDeferredCachedUpdates();
                }
            }
        }
        if (defer && !deferred.Empty()) {
            // Use count for the 10 s line: writes whose page untracking ran after the lock.
            static std::atomic<u64> deferred_writes{};
            static std::atomic<s64> window_start_ns{};
            const u64 writes = deferred_writes.fetch_add(1, std::memory_order_relaxed) + 1;
            Common::HotSwitch::Used(Common::HotSwitch::Id::DeferProtect);
            deferred.ApplyAll();
            device_memory.EndDeferredCachedUpdates();
            if ((writes & 255) == 0) {
                const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count();
                s64 start = window_start_ns.load(std::memory_order_relaxed);
                if (start == 0) {
                    window_start_ns.compare_exchange_strong(start, now,
                                                            std::memory_order_relaxed);
                } else if (now - start >= 10'000'000'000LL &&
                           window_start_ns.compare_exchange_strong(start, now,
                                                                   std::memory_order_relaxed)) {
                    LOG_INFO(Render_Vulkan,
                             "DUFOLIUM_DEFER_PROTECT in the last 10 s: {} guest writes changed "
                             "page protection after dropping the buffer cache lock",
                             deferred_writes.exchange(0, std::memory_order_relaxed));
                }
            }
        }
        if (gpu_modified) {
            return true;
        }
    }
    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.WriteMemory(addr, size, "RasterizerVulkan::OnCPUWrite");
    }
    pipeline_cache.InvalidateRegion(addr, size);
    return false;
}

bool RasterizerVulkan::OnCPUWriteSpeculative(DAddr addr, u64 size) {
    // Only the buffer cache is released: texture and shader tracking keep their pages protected,
    // so a real write to them still faults and invalidates them. GPU-modified ranges are left
    // alone (releasing them downloads GPU data, which only the GPU thread may do).
    std::scoped_lock lock{buffer_cache.mutex};
    if (!buffer_cache.IsRegionRegistered(addr, size) ||
        buffer_cache.IsRegionGpuModified(addr, size)) {
        return false;
    }
    buffer_cache.WriteMemory(addr, size);
    return true;
}

void RasterizerVulkan::OnCacheInvalidations(std::span<const std::pair<DAddr, u64>> ranges) {
    // Out of the GPU-written ranges first: applying one write downloads the GPU's bytes elsewhere
    // on its pages (WriteMemory), which would write over the next collected write.
    {
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.ClaimCpuWrites(ranges);
    }
    for (const auto& [addr, size] : ranges) {
        OnCacheInvalidation(addr, size);
    }
}

void RasterizerVulkan::OnCacheInvalidation(DAddr addr, u64 size) {
    if (addr == 0 || size == 0) {
        return;
    }
    VideoCommon::Nx2FastDraw::NoteCpuWrite(addr, size); // PERF-70

    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.WriteMemory(addr, size, "RasterizerVulkan::OnCacheInvalidation");
    }
    {
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.WriteMemory(addr, size);
    }
    pipeline_cache.InvalidateRegion(addr, size);
}

bool RasterizerVulkan::TryCacheInvalidation(DAddr addr, u64 size) {
    if (addr == 0 || size == 0) return true;
    VideoCommon::Nx2FastDraw::NoteCpuWrite(addr, size); // PERF-70
    {
        std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
        // WriteMemory downloads GPU-written bytes elsewhere on the written pages, which only the
        // GPU thread may do (it records and submits), unless the GPU is already done with them
        // and they lie in mapped memory: then it is a copy any thread may make. Written storage
        // buffers bound through bare pointers are marked GPU-written up to 8 MiB past the
        // pointer, over the CPU's own data: a game sent ~3,500 pages a second through the
        // GPU thread (~150 us each), and ~95% of them were already idle.
        const DAddr page_begin = Common::AlignDown(addr, Core::DEVICE_PAGESIZE);
        const DAddr page_end = Common::AlignUp(addr + size, Core::DEVICE_PAGESIZE);
        if (buffer_cache.IsRegionGpuModified(page_begin, page_end - page_begin) &&
            !buffer_cache.TryDownloadIdle(page_begin, page_end - page_begin)) {
            return false;
        }
        texture_cache.WriteMemory(addr, size, "RasterizerVulkan::TryCacheInvalidation");
        buffer_cache.WriteMemory(addr, size);
    }
    pipeline_cache.InvalidateRegion(addr, size);
    return true;
}

void RasterizerVulkan::InvalidateGPUCache() {
    gpu.InvalidateGPUCache();
    // Buffer pages the CPU writes every frame are not write-protected (sticky): take them as
    // written at every sync point, like the collected writes above.
    RedirtyStickyPages();
}

void RasterizerVulkan::RedirtyStickyPages() {
    std::scoped_lock lock{buffer_cache.mutex};
    buffer_cache.RedirtyStickyPages();
}

void RasterizerVulkan::UnmapMemory(DAddr addr, u64 size) {
    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.UnmapMemory(addr, size);
    }
    {
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.WriteMemory(addr, size, false);
    }
    pipeline_cache.OnCacheInvalidation(addr, size);
}

void RasterizerVulkan::ModifyGPUMemory(size_t as_id, GPUVAddr addr, u64 size) {
    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.UnmapGPUMemory(as_id, addr, size);
    }
    buffer_cache.UnmapGPUMemory(as_id, addr, size);
}

void RasterizerVulkan::SignalFence(std::function<void()>&& func) {
    fence_manager.SignalFence(std::move(func));
}

void RasterizerVulkan::SyncOperation(std::function<void()>&& func) {
    fence_manager.SyncOperation(std::move(func));
}

void RasterizerVulkan::SignalSyncPoint(u32 value) {
    fence_manager.SignalSyncPoint(value);
}

void RasterizerVulkan::SignalReference() {
    fence_manager.SignalReference();
}

void RasterizerVulkan::ReleaseFences(bool force) {
    fence_manager.WaitPendingFences(force);
}

void RasterizerVulkan::FlushQueryResults(DAddr addr, u64 size) {
    if (addr == 0 || size == 0 || !query_cache.SemiFlushRegion(addr, size)) {
        return;
    }
    // Below High GPU accuracy a fence runs its own callback at once, so wait for an operation
    // queued behind the pending report writes instead. On the split's back the fence's
    // submission may be deferred, and the fencing thread would wait for this thread to submit it.
    std::mutex wait_mutex;
    std::condition_variable wait_cv;
    bool written{};
    fence_manager.SyncOperation([&] {
        std::scoped_lock lock{wait_mutex};
        written = true;
        wait_cv.notify_all();
    });
    VideoCommon::Nx2Profile::CountSiteHere(0, std::source_location::current(), "fence from"); // PERF-29
    fence_manager.SignalFence([] {});
    scheduler.FlushDeferred();
    std::unique_lock lock{wait_mutex};
    wait_cv.wait(lock, [&written] { return written; });
}

void RasterizerVulkan::FlushAndInvalidateRegion(DAddr addr, u64 size,
                                                VideoCommon::CacheType which) {
    if (Settings::IsGPULevelHighAt(Settings::HighGate::FlushOnInvalidate)) {
        FlushRegion(addr, size, which);
    }
    InvalidateRegion(addr, size, which);
}

void RasterizerVulkan::WaitForIdle() {
    // Everything but wait pixel operations. This intentionally includes FRAGMENT_SHADER_BIT because
    // fragment shaders can still write storage buffers.
    VkPipelineStageFlags flags =
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT |
        VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT |
        VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (device.IsExtTransformFeedbackSupported()) {
        flags |= VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT;
    }

    query_cache.NotifyWFI();

    static const bool turnip_defer = std::getenv("DUFOLIUM_WFI_DEFER") != nullptr;
    // DUFOLIUM_PERF_WFI_KEEP_PASS=1 (PERF-15b): on Turnip too, a wait-for-idle inside a pass
    // with no storage writes keeps the pass, and the scheduler records its full barrier when the
    // pass ends (DUF-054's deferral dropped it: nothing read the deferred flag).
    if ((device.IsMoltenVK() ||
         ((turnip_defer || Scheduler::WfiKeepPass()) &&
          device.GetDriverID() == VK_DRIVER_ID_MESA_TURNIP)) &&
        scheduler.IsRenderPassActive() && !scheduler.RenderPassHasStores()) {
        scheduler.DeferFragmentBarrier();
        fence_manager.SignalOrdering();
        return;
    }
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([flags](vk::CommandBuffer cmdbuf) {
        // Later work waits for the earlier work and sees its writes.
        static constexpr VkMemoryBarrier WFI_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        cmdbuf.PipelineBarrier(flags, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, WFI_BARRIER);
    });
    fence_manager.SignalOrdering();
}

void RasterizerVulkan::FragmentBarrier() {
    // The next draw breaks the render pass only if it reads what this one wrote (#161): a game
    // ended ~5,900 render passes a second here.
    scheduler.DeferFragmentBarrier();
}

void RasterizerVulkan::TiledCacheBarrier() {
    // TODO: Implementing tiled barriers requires rewriting a good chunk of the Vulkan backend
}

void RasterizerVulkan::FlushCommands() {
    if (draw_counter == 0 && !pending_native_work) {
        return;
    }
    draw_counter = 0;
    pending_native_work = false;
    if (!scheduler.RecordedSinceSubmit()) {
        scheduler.CountSkippedFlush();
        return;
    }
    // Fences with downloads or queries come here right after queueing: ~9,400 a second in
    // another game fights. Batched like the fences themselves.
    if (!scheduler.DeferFlush()) {
        scheduler.Flush();
    }
}

void RasterizerVulkan::TraceRenderState(bool is_indexed, const char* outcome,
                                        const Framebuffer* framebuffer) {
    if (!VideoCommon::RenderTrace::SampleFrame(render_trace_frame)) {
        return;
    }
    if (render_trace_draws++ >= 2048) {
        if (render_trace_draws == 2049) {
            LOG_DEBUG(Render_Vulkan, "Render trace frame={} truncated after 2048 draws",
                      render_trace_frame);
        }
        return;
    }
    const auto& regs = maxwell3d->regs;
    const auto& draw = maxwell3d->draw_manager.draw_state;
    std::array<u64, 6> shaders{};
    u32 stages{};
    for (size_t stage = 0; stage < shaders.size(); ++stage) {
        shaders[stage] = (u64{regs.pipelines[stage].reserved[0] & 0xff} << 32) |
                         regs.pipelines[stage].reserved[1];
        stages |= static_cast<u32>(regs.IsShaderConfigEnabled(stage)) << stage;
    }
    const auto extent = framebuffer ? framebuffer->RenderArea() : VkExtent2D{};
    LOG_DEBUG(Render_Vulkan,
              "Render trace frame={} draw={} docked={} outcome={} indexed={} stages={:#x} "
              "shaders={:x} guest_count={} guest_instances={} framebuffer={}x{} layers={}",
              render_trace_frame, render_trace_draws, Settings::IsDockedMode(), outcome, is_indexed,
              stages, fmt::join(shaders, ","),
              is_indexed ? draw.index_buffer.count : draw.vertex_buffer.count, draw.instance_count,
              extent.width, extent.height, framebuffer ? framebuffer->Layers() : 0);
    LOG_DEBUG(Render_Vulkan,
              "Render trace targets: color={:#x} {}x{} layers={} format={:#x} depth={:#x} "
              "{}x{} layers={} format={:#x} enabled={} clip={}x{}",
              regs.rt[0].Address(), regs.rt[0].width, regs.rt[0].height, regs.rt[0].depth.Value(),
              static_cast<u32>(regs.rt[0].format), regs.zeta.Address(), regs.zeta_size.width,
              regs.zeta_size.height, regs.zeta_size.depth.Value(), static_cast<u32>(regs.zeta.format),
              regs.zeta_enable, regs.surface_clip.width.Value(), regs.surface_clip.height.Value());
    const auto& viewport = regs.viewport_transform[0];
    const auto& scissor = regs.scissor_test[0];
    LOG_DEBUG(Render_Vulkan,
              "Render trace tests: raster={} depth_test={} depth_write={} depth_func={} "
              "cull={} face={} alpha={} func={} ref={} color_mask={:#x} "
              "viewport_scale=({},{},{}) translate=({},{},{}) scissor={} {}..{} {}..{}",
              regs.rasterize_enable, regs.depth_test_enable, regs.depth_write_enabled,
              static_cast<u32>(regs.depth_test_func), regs.gl_cull_test_enabled,
              static_cast<u32>(regs.gl_cull_face), regs.alpha_test_enabled,
              static_cast<u32>(regs.alpha_test_func), regs.alpha_test_ref, regs.color_mask[0].raw,
              viewport.scale_x, viewport.scale_y, viewport.scale_z, viewport.translate_x,
              viewport.translate_y, viewport.translate_z, scissor.enable, scissor.min_x.Value(),
              scissor.max_x.Value(), scissor.min_y.Value(), scissor.max_y.Value());
    for (size_t binding = 0; binding < regs.vertex_streams.size(); ++binding) {
        const auto& stream = regs.vertex_streams[binding];
        if (stream.IsEnabled()) {
            LOG_DEBUG(Render_Vulkan,
                      "Render trace vertex: binding={} address={:#x} limit={:#x} stride={} "
                      "frequency={} repacked={}",
                      binding, stream.Address(), regs.vertex_stream_limits[binding].Address(),
                      stream.stride.Value(), stream.frequency,
                      buffer_cache_runtime.IsVertexRepacked(static_cast<u32>(binding)));
        }
    }
    if (is_indexed) {
        LOG_DEBUG(Render_Vulkan, "Render trace index: address={:#x} limit={:#x} format={} first={}",
                  regs.index_buffer.StartAddress(), regs.index_buffer.EndAddress(),
                  static_cast<u32>(regs.index_buffer.format), draw.index_buffer.first);
    }
    LOG_DEBUG(Render_Vulkan, "Render trace condition: address={:#x} mode={} override={}",
              regs.render_enable.Address(), static_cast<u32>(regs.render_enable.mode),
              static_cast<u32>(regs.render_enable_override));
}

void RasterizerVulkan::TracePendingCpuWrites(bool compute, std::span<const u64> shader_hashes) {
    // Guest CPU writes into GPU-written buffer memory are collected, and applied to the host
    // buffers only at the next fence or cache invalidation. A hit here reads the older bytes.
    static const bool enabled = std::getenv("DUFOLIUM_PENDING_WRITE_TRACE") != nullptr;
    if (!enabled) {
        return;
    }
    static constexpr u64 max_lines = 100000;
    static u64 lines{};
    buffer_cache.ForEachBoundBuffer(compute, [&](u32 stage, bool storage, u32 index, bool written,
                                                 const auto& binding, u32 bound_size,
                                                 const auto*, u32) {
        if (lines > max_lines || !gpu.HasPendingCPUWrites(binding.device_addr, bound_size)) {
            return;
        }
        if (++lines > max_lines) {
            LOG_INFO(HW_GPU, "Pending write trace stopped after {} lines", max_lines);
            return;
        }
        const size_t program = compute ? 0 : stage + 1;
        LOG_INFO(HW_GPU,
                 "Pending CPU write frame={} {} shader={:016x} stage={} {}[{}]{} addr={:#x} "
                 "device={:#x} size={:#x}",
                 render_trace_frame, compute ? "dispatch" : "draw",
                 program < shader_hashes.size() ? shader_hashes[program] : 0, stage,
                 storage ? "ssbo" : "cbuf", index, written ? " written" : "", binding.gpu_addr,
                 binding.device_addr, bound_size);
    });
}

bool RasterizerVulkan::FrameDumpBuffers(bool compute, std::span<const u64> shader_hashes) {
    static constexpr u32 BUFFER_CAP = 4U << 20;
    std::vector<FrameDump::BoundBuffer> buffers;
    buffer_cache.ForEachBoundBuffer(compute, [&](u32 stage, bool storage, u32 index, bool written,
                                                 const auto& binding, u32 bound_size,
                                                 const auto* host, u32 host_offset) {
        const u32 size = std::min(bound_size, BUFFER_CAP);
        const bool gpu_modified = buffer_cache.IsRegionGpuModified(binding.device_addr, size);
        FrameDump::BoundBuffer& buffer = buffers.emplace_back(FrameDump::BoundBuffer{
            .stage = stage,
            .storage = storage,
            .index = index,
            .written = written,
            .gpu_addr = binding.gpu_addr,
            .device_addr = binding.device_addr,
            .bound_size = bound_size,
            .size = size,
            .gpu_modified = gpu_modified,
            .host = host ? host->Handle() : VK_NULL_HANDLE,
            .host_offset = host_offset,
            .guest = {},
        });
        if (!gpu_modified || !host) {
            buffer.guest.resize(size);
            device_memory.ReadBlockUnsafe(binding.device_addr, buffer.guest.data(), size);
        }
    });
    return frame_dump.NoteBuffers(compute, shader_hashes, buffers);
}

u64 RasterizerVulkan::CbufWatchHash() {
    static const u64 hash = [] {
        const char* const value = std::getenv("DUFOLIUM_CBUF_WATCH");
        const u64 parsed = value != nullptr ? std::strtoull(value, nullptr, 16) : 0;
        if (parsed != 0) {
            LOG_INFO(Render_Vulkan, "Constant buffer watch: pipeline {:016x} (DUFOLIUM_CBUF_WATCH)",
                     parsed);
        }
        return parsed;
    }();
    return hash;
}

// T-169: pipeline b46a0dd209df6918 drew the sky/light texture with c4 words 44..56 (an RGB
// intensity) exactly 8x the usual value on the white-flash frame. For each of its draws this logs,
// for every uniform buffer of at least 64 bytes: the words at 44..60 as the guest holds them when
// the draw is recorded, the buffer's GPU and device address and size, whether a cached host buffer
// holds the range, whether the GPU wrote it, and whether guest CPU writes to it are still pending;
// plus the frame and the render target size. Lines whose word 44 is over 4x the running median
// are flagged. Lines are kept and written once a second (at most 120 a second).
void RasterizerVulkan::HangSplitNoteDraw(const GraphicsPipeline& pipeline, bool is_indexed,
                                         bool is_indirect) {
    const auto& regs = maxwell3d->regs;
    const auto& state = maxwell3d->draw_manager.draw_state;
    const auto& hashes = pipeline.ShaderHashes();
    const auto& vp = regs.viewport_transform[0];
    const auto& sc = regs.scissor_test[0];
    std::string note = fmt::format(
        "draw key {:016x} vs {:016x} fs {:016x} {} {} count {} instances {} mesh {} rt0 {}x{} "
        "format {} vp0 scale {}x{} scissor0 {} {}..{} {}..{}",
        pipeline.Key().Hash(), hashes[1], hashes[5], is_indirect ? "indirect" : "direct",
        is_indexed ? "indexed" : "plain",
        is_indirect ? 0U : (is_indexed ? state.index_buffer.count : state.vertex_buffer.count),
        profile_instances, pipeline.MeshEmulation() != nullptr ? "emulated" : "no",
        regs.rt[0].width, regs.rt[0].height, static_cast<u32>(regs.rt[0].format), vp.scale_x,
        vp.scale_y, sc.enable != 0 ? "on" : "off", sc.min_x.Value(), sc.max_x.Value(),
        sc.min_y.Value(), sc.max_y.Value());
    // The fragment stage's uniform buffer 6 word 1808 (cbuf6[452].x, a loop bound's limit in
    // one listed shader) and the first 64 words of its storage buffer 0, read on the CPU.
    buffer_cache.ForEachBoundBuffer(false, [&](u32 stage, bool storage, u32 index, bool,
                                               const auto& binding, u32 bound_size, const auto*,
                                               u32) {
        if (stage != 4) {
            return;
        }
        if (!storage && index == 6 && bound_size >= 7236) {
            u32 word{};
            device_memory.ReadBlockUnsafe(binding.device_addr + 7232, &word, sizeof(word));
            note += fmt::format(" c6[452].x {}", word);
            g_hang_split.c6_max = (std::max)(g_hang_split.c6_max, word);
            g_hang_split.c6_seen = true;
        } else if (storage && index == 0) {
            const u32 bytes = (std::min)(bound_size, 256U) & ~3U;
            std::array<u32, 64> words{};
            device_memory.ReadBlockUnsafe(binding.device_addr, words.data(), bytes);
            u32 max_word{};
            for (u32 i = 0; i < bytes / 4; ++i) {
                max_word = (std::max)(max_word, words[i]);
            }
            note += fmt::format(" ssbo0 {:#x}+{} max(first {}) {} w0 {}",
                                static_cast<u64>(binding.device_addr), bound_size, bytes / 4,
                                max_word, words[0]);
            g_hang_split.list_max = (std::max)(g_hang_split.list_max, max_word);
        }
    });
    scheduler.HangNote(std::move(note));
    ++g_hang_split.draws;
    HangSplitReport();
}

void RasterizerVulkan::CbufWatchDraw(GraphicsPipeline& pipeline) {
    struct Track {
        std::array<float, 64> recent{};
        size_t count{};
        u64 last_hash{};
    };
    // DUFOLIUM_CBUF_WATCH_ALL=1 (DUF-170 A): every word of each uniform buffer (up to 4 KiB), as
    // hex, when the buffer's bytes differ from that binding's previous draw; a hash otherwise.
    static const bool all_words = [] {
        const char* const value = std::getenv("DUFOLIUM_CBUF_WATCH_ALL");
        return value != nullptr && value[0] == '1';
    }();
    static std::unordered_map<u32, Track> tracks;
    static std::vector<std::string> pending;
    static u64 dropped{};
    static auto flushed = std::chrono::steady_clock::now();
    const auto& regs = maxwell3d->regs;
    const u32 width = regs.rt[0].width;
    const u32 height = regs.rt[0].height;
    buffer_cache.ForEachBoundBuffer(false, [&](u32 stage, bool storage, u32 index, bool written,
                                               const auto& binding, u32 bound_size,
                                               const auto* host, u32) {
        if (storage || bound_size < 64) {
            return;
        }
        std::array<float, 5> words{};
        device_memory.ReadBlockUnsafe(binding.device_addr + 44, words.data(), sizeof(words));
        Track& track = tracks[stage * 32 + index];
        std::array<float, 64> sorted = track.recent;
        const size_t n = (std::min)(track.count, sorted.size());
        std::sort(sorted.begin(), sorted.begin() + n);
        const float median = n != 0 ? sorted[n / 2] : 0.0f;
        const bool spike = n >= 8 && median > 0.0f && words[0] > median * 4.0f;
        track.recent[track.count % track.recent.size()] = words[0];
        ++track.count;
        const bool pending_cpu = gpu.HasPendingCPUWrites(binding.device_addr, bound_size);
        const bool gpu_written =
            buffer_cache.IsRegionGpuModified(binding.device_addr, bound_size);
        std::string whole;
        if (all_words) {
            const u32 bytes = (std::min)(bound_size, 4096U) & ~3U;
            std::vector<u32> data(bytes / 4);
            device_memory.ReadBlockUnsafe(binding.device_addr, data.data(), bytes);
            u64 hash = 0xcbf29ce484222325ULL;
            for (const u32 word : data) {
                hash = (hash ^ word) * 0x100000001b3ULL;
            }
            const bool same = hash == track.last_hash;
            track.last_hash = hash;
            whole = fmt::format(" | all {} words hash {:016x}", data.size(), hash);
            if (!same) {
                whole += " changed:";
                for (const u32 word : data) {
                    whole += fmt::format(" {:08x}", word);
                }
            }
        }
        if (pending.size() >= 120) {
            ++dropped;
            return;
        }
        pending.push_back(fmt::format(
            "Cbuf watch {:016x}: frame {} target {}x{} stage {} c{} gpu {:#x} device {:#x} size {} "
            "{}{}{}words[44..60] {:.6g} {:.6g} {:.6g} {:.6g} {:.6g}{}",
            pipeline.Key().Hash(), render_trace_frame, width, height, stage, index,
            binding.gpu_addr, binding.device_addr, bound_size,
            host != nullptr ? "cached " : "uncached ", gpu_written ? "gpu-written " : "",
            pending_cpu ? "cpu-write-pending " : "", words[0], words[1], words[2], words[3],
            words[4], spike ? fmt::format(" SPIKE (median {:.6g})", median) : std::string{}) +
            whole);
    });
    const auto now = std::chrono::steady_clock::now();
    if (now - flushed >= std::chrono::seconds{1}) {
        flushed = now;
        for (const std::string& line : pending) {
            LOG_INFO(Render_Vulkan, "{}", line);
        }
        if (dropped != 0) {
            LOG_INFO(Render_Vulkan, "Cbuf watch: {} lines dropped in the last second", dropped);
        }
        pending.clear();
        dropped = 0;
    }
}

// DUFOLIUM_FRAME_COUNTER_FILE=<path> (DUF-171 B): the game frame number, written each frame as
// 16 ASCII digits and a newline at offset 0 of that file (opened once), so an input replay on the
// device can pace itself in game frames by reading it. Off when unset.
void RasterizerVulkan::WriteFrameCounter(u64 frame) {
    static const int fd = [] {
        const char* const path = std::getenv("DUFOLIUM_FRAME_COUNTER_FILE");
        if (path == nullptr || *path == ' ') {
            return -1;
        }
#ifdef __unix__
        const int opened = ::open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
        LOG_INFO(Render_Vulkan, "Frame counter file: {} ({})", path, opened >= 0 ? "open" : "failed");
        return opened;
#else
        return -1;
#endif
    }();
    if (fd < 0) {
        return;
    }
#ifdef __unix__
    char text[18];
    std::snprintf(text, sizeof(text), "%016llu\n", static_cast<unsigned long long>(frame));
    [[maybe_unused]] const auto written = ::pwrite(fd, text, 17, 0);
#endif
}

u64 RasterizerVulkan::DrawWatchHash() {
    static const u64 hash = [] {
        const char* const value = std::getenv("DUFOLIUM_DRAW_WATCH");
        const u64 parsed = value != nullptr ? std::strtoull(value, nullptr, 16) : 0;
        if (parsed != 0) {
            LOG_INFO(Render_Vulkan, "Draw watch: pipeline {:016x} (DUFOLIUM_DRAW_WATCH)", parsed);
        }
        return parsed;
    }();
    return hash;
}

// T-170: the scene pass (pipeline d01e1cb92bbbce05) leaves its target at 0 on normal frames and
// covers it once on a flash frame, with its inputs unchanged. For each draw of the watched
// pipeline this logs the frame, its draw number in the frame and the flash watch's pass number,
// the render target and depth target, the draw's vertex and instance counts, the render-enable
// override and mode with the condition address and the guest's compare words there, whether a
// host conditional render is set, the depth, stencil and blend state of target 0, and scissor
// and viewport 0. Lines are kept and written once a second (at most 240 a second).
void RasterizerVulkan::DrawWatchDraw(GraphicsPipeline& pipeline) {
    static std::vector<std::string> pending;
    static u64 dropped{};
    static u64 last_frame{~u64{}};
    static u32 frame_draw{};
    static auto flushed = std::chrono::steady_clock::now();
    const auto& regs = maxwell3d->regs;
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    if (render_trace_frame != last_frame) {
        last_frame = render_trace_frame;
        frame_draw = 0;
    }
    const u32 draw_number = frame_draw++;
    const GPUVAddr condition = regs.render_enable.Address();
    std::array<u32, 6> compare{};
    const bool conditional =
        regs.render_enable_override == Maxwell::RenderEnable::Override::UseRenderEnable &&
        regs.render_enable.mode != Maxwell::RenderEnable::Mode::True;
    if (conditional && condition != 0) {
        gpu_memory->ReadBlockUnsafe(condition, compare.data(), sizeof(compare));
    }
    const auto& scissor = regs.scissor_test[0];
    const auto& viewport = regs.viewport_transform[0];
    const bool indexed = draw_state.index_buffer.count != 0;
    if (pending.size() >= 240) {
        ++dropped;
    } else {
        pending.push_back(fmt::format(
            "Draw watch {:016x}: frame {} draw {} pass {} rt0 {:#x} {}x{} fmt {} zeta {:#x} {} "
            "{} {} x{} | render_enable override {} mode {} at {:#x} compare {:#x}/{:#x} {:#x}/{:#x} "
            "host conditional {} | depth test {} func {} write {} bounds {} stencil {} func {} ref "
            "{:#x} mask {:#x} | blend {} independent {} op {} src {} dst {} color mask {:#x} | "
            "scissor {} {}..{} x {}..{} viewport scale {:.4g} {:.4g} offset {:.4g} {:.4g}",
            pipeline.Key().Hash(), render_trace_frame, draw_number, flash_watch.CurrentPassIndex(),
            regs.rt[0].Address(), regs.rt[0].width, regs.rt[0].height,
            static_cast<u32>(regs.rt[0].format), regs.zeta_enable ? regs.zeta.Address() : 0,
            regs.zeta_enable ? fmt::format("{}x{}", regs.zeta_size.width, regs.zeta_size.height)
                             : std::string{"off"},
            indexed ? "indexed" : "vertices",
            indexed ? draw_state.index_buffer.count : draw_state.vertex_buffer.count,
            draw_state.instance_count, static_cast<u32>(regs.render_enable_override),
            static_cast<u32>(regs.render_enable.mode), condition, compare[0], compare[1],
            compare[4], compare[5], query_cache_runtime.HostConditionalRenderingSet(),
            regs.depth_test_enable, static_cast<u32>(regs.depth_test_func),
            regs.depth_write_enabled, regs.depth_bounds_enable, regs.stencil_enable,
            static_cast<u32>(regs.stencil_front_op.func), regs.stencil_front_ref,
            regs.stencil_front_func_mask, regs.blend.enable[0], regs.blend_per_target_enabled,
            static_cast<u32>(regs.blend.color_op), static_cast<u32>(regs.blend.color_source),
            static_cast<u32>(regs.blend.color_dest), regs.color_mask[0].raw, scissor.enable,
            static_cast<u32>(scissor.min_x), static_cast<u32>(scissor.max_x),
            static_cast<u32>(scissor.min_y), static_cast<u32>(scissor.max_y), viewport.scale_x,
            viewport.scale_y, viewport.translate_x, viewport.translate_y));
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - flushed >= std::chrono::seconds{1}) {
        flushed = now;
        for (const std::string& line : pending) {
            LOG_INFO(Render_Vulkan, "{}", line);
        }
        if (dropped != 0) {
            LOG_INFO(Render_Vulkan, "Draw watch: {} lines dropped in the last second", dropped);
        }
        pending.clear();
        dropped = 0;
    }
}

void RasterizerVulkan::WatchPipelineDraw(GraphicsPipeline& pipeline) {
    static u64 draws{}, fresh_draws{}, logged_window{};
    static auto window = std::chrono::steady_clock::now();
    static bool keys_logged{};
    if (!keys_logged) {
        // DUF-167 B: the native keys name its stages for DUFOLIUM_DUMP_STAGE when the pipeline
        // was linked from stage libraries (they are emitted under the native key).
        keys_logged = true;
        const auto& hashes = pipeline.ShaderHashes();
        LOG_INFO(Render_Vulkan,
                 "Pipeline watch {:016x}: stages {:016x} / {:016x}, native keys vertex {:016x} "
                 "fragment {:016x}, {}",
                 pipeline.Key().Hash(), hashes[1], hashes[5], pipeline.VertexNativeKey(),
                 pipeline.FragmentNativeKey(),
                 pipeline.UsesLibraries() ? "linked from stage libraries" : "built whole");
    }
    ++draws;
    std::string inputs;
    bool any_fresh = false;
    for (const auto& image : pipeline.SampledImages()) {
        bool fresh = false;
        inputs += fmt::format("{}[s{} tic {}] {}", inputs.empty() ? "" : "; ", image.stage,
                              image.tic, texture_cache.DescribeViewForWatch(image.id, fresh));
        any_fresh |= fresh;
    }
    std::string target;
    const auto& ids = texture_cache.GetRenderTargets().color_buffer_ids;
    for (size_t slot = 0; slot < ids.size(); ++slot) {
        if (ids[slot]) {
            bool fresh = false;
            target += fmt::format("{}rt{} {}", target.empty() ? "" : "; ", slot,
                                  texture_cache.DescribeViewForWatch(ids[slot], fresh));
            any_fresh |= fresh;
        }
    }
    fresh_draws += any_fresh ? 1 : 0;
    // DUFOLIUM_WATCH_PIPELINE_EVERY=1 (DUF-170 B): every draw, up to 400 lines per 10 s.
    static const bool every = [] {
        const char* const value = std::getenv("DUFOLIUM_WATCH_PIPELINE_EVERY");
        return value != nullptr && value[0] == '1';
    }();
    if (every || any_fresh || draws % 300 == 1) {
        if (logged_window < (every ? 400U : 200U)) {
            ++logged_window;
            LOG_INFO(Render_Vulkan,
                     "Pipeline watch {:016x}: frame {} render frame {} draw {}{}: samples {}; "
                     "targets {}",
                     pipeline.Key().Hash(), texture_cache.CurrentFrameTick(), render_trace_frame,
                     draws,
                     any_fresh ? " FRESH" : "", inputs.empty() ? "nothing" : inputs,
                     target.empty() ? "none" : target);
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - window >= std::chrono::seconds{10}) {
        LOG_INFO(Render_Vulkan,
                 "Pipeline watch {:016x} last 10 s: {} draws, {} with a fresh input or target "
                 "({} lines logged)",
                 pipeline.Key().Hash(), draws, fresh_draws, logged_window);
        draws = fresh_draws = logged_window = 0;
        window = now;
    }
}

void RasterizerVulkan::FrameDumpPass(const Framebuffer* framebuffer) {
    std::array<ImageView*, VideoCommon::NUM_RT> colors{};
    const auto& render_targets = texture_cache.GetRenderTargets();
    const auto& ids = render_targets.color_buffer_ids;
    for (size_t slot = 0; slot < ids.size(); ++slot) {
        if (ids[slot]) {
            colors[slot] = &texture_cache.GetImageView(ids[slot]);
        }
    }
    ImageView* const depth = render_targets.depth_buffer_id
                                 ? &texture_cache.GetImageView(render_targets.depth_buffer_id)
                                 : nullptr;
    bool recorded = false;
    if (frame_dump.Capturing() && frame_dump.BeginPass(framebuffer, colors, depth)) {
        TraceZetaPass(maxwell3d->regs, framebuffer, scheduler);
        recorded = true;
    }
    if (flash_watch.WatchesPasses()) {
        recorded |= flash_watch.BeginPass(framebuffer, colors);
    }
    if (recorded) {
        scheduler.RequestRenderpass(framebuffer);
    }
}

/// Every 60 s: the process's mappings against vm.max_map_count (mmap and mprotect fail with
/// ENOMEM at the limit, whatever memory is free).
static void LogProcessMappings() {
    static std::chrono::steady_clock::time_point next_at{};
    const auto now = std::chrono::steady_clock::now();
    if (now < next_at) {
        return;
    }
    next_at = now + std::chrono::minutes{1};
    const Common::ProcessMappings mappings = Common::ReadProcessMappings();
    if (mappings.count != 0) {
        LOG_INFO(Render_Vulkan, "Mappings: {} of {} (max_map_count)", mappings.count,
                 mappings.limit);
    }
    if (Common::MapsCensusEnabled()) [[unlikely]] {
        // DUFOLIUM_MAPS_CENSUS: read and sort the mappings on a thread of its own, not this one.
        static std::atomic<bool> running{false};
        if (!running.exchange(true)) {
            std::thread([] {
                Common::SetCurrentThreadName("MapsCensus");
                Common::LogMapsCensus();
                running.store(false);
            }).detach();
        }
    }
}

namespace {
/// DUFOLIUM_TEST_MEMORY_HOLDERS_METER: of the guest ranges (device address, bytes), merged so an
/// overlap counts once, the bytes mapped to game RAM and the bytes of those resident (mincore).
struct GuestResidency {
    u64 range_bytes{};
    u64 mapped_bytes{};
    u64 resident_bytes{};
    u64 failed_runs{}; ///< mincore refused (an unmapped run, or a host page over 4 KiB)
};
GuestResidency ResidentGuestBytes(Tegra::MaxwellDeviceMemoryManager& device_memory,
                                  std::vector<std::pair<u64, u64>> ranges,
                                  std::vector<unsigned char>& scratch) {
    GuestResidency result{};
#ifdef __unix__
    constexpr u64 Page = Core::DEVICE_PAGESIZE;
    constexpr u64 AddressSpace = u64{1} << Tegra::MaxwellDeviceTraits::device_virtual_bits;
    for (auto& [start, size] : ranges) {
        const u64 end = (std::min)(start + size, AddressSpace);
        start = start & ~(Page - 1);
        size = end > start ? Common::AlignUp(end, Page) - start : 0;
    }
    std::ranges::sort(ranges);
    std::vector<std::pair<u64, u64>> merged;
    for (const auto& [start, size] : ranges) {
        if (size == 0) {
            continue;
        }
        if (!merged.empty() && start <= merged.back().first + merged.back().second) {
            const u64 end = (std::max)(merged.back().first + merged.back().second, start + size);
            merged.back().second = end - merged.back().first;
        } else {
            merged.emplace_back(start, size);
        }
    }
    // Host pages of consecutive guest pages are often consecutive: one mincore per run.
    u8* run_begin = nullptr;
    u64 run_bytes = 0;
    const auto flush = [&] {
        if (run_bytes == 0) {
            return;
        }
        const uintptr_t aligned = reinterpret_cast<uintptr_t>(run_begin) & ~uintptr_t{Page - 1};
        scratch.resize(run_bytes / Page);
        if (mincore(reinterpret_cast<void*>(aligned), run_bytes, scratch.data()) == 0) {
            for (const unsigned char page : scratch) {
                result.resident_bytes += (page & 0x1) != 0 ? Page : 0;
            }
        } else {
            ++result.failed_runs;
        }
        run_bytes = 0;
    };
    for (const auto& [start, size] : merged) {
        result.range_bytes += size;
        for (u64 address = start; address < start + size; address += Page) {
            u8* const host = device_memory.GetPointer<u8>(address);
            if (host == nullptr) {
                flush();
                continue;
            }
            result.mapped_bytes += Page;
            if (run_bytes != 0 && host == run_begin + run_bytes) {
                run_bytes += Page;
            } else {
                flush();
                run_begin = host;
                run_bytes = Page;
            }
        }
        flush();
    }
#endif
    return result;
}

/// DUFOLIUM_TEST_MEMORY_HOLDERS_METER: of the live buffers' guest ranges, which could bind straight
/// onto 2 MiB-aligned chunks of the backing: (a) every page backed and backing-contiguous inside
/// one 2 MiB-aligned block, (b) backing-contiguous over 2+ blocks, (c) not backing-contiguous (or
/// a page unmapped). blocks counts the distinct 2 MiB backing blocks (a) and (b) touch.
struct ChunkFit {
    std::array<u64, 3> count{};
    std::array<u64, 3> bytes{};
    u64 blocks{};
};
ChunkFit BufferChunkFit(Tegra::MaxwellDeviceMemoryManager& device_memory,
                        const std::vector<std::pair<u64, u64>>& ranges) {
    constexpr u64 Page = Core::DEVICE_PAGESIZE;
    constexpr u64 Block = u64{2} << 20;
    constexpr u64 AddressSpace = u64{1} << Tegra::MaxwellDeviceTraits::device_virtual_bits;
    ChunkFit result{};
    std::vector<u64> blocks;
    for (const auto& [start, size] : ranges) {
        const u64 end = (std::min)(start + size, AddressSpace);
        if (size == 0 || end <= start) {
            continue;
        }
        const u64 first_page = start & ~(Page - 1);
        u64 first_offset = 0;
        bool contiguous = true;
        for (u64 address = first_page; address < end; address += Page) {
            const u8* const host = device_memory.GetPointer<u8>(address);
            if (host == nullptr) {
                contiguous = false;
                break;
            }
            const u64 offset = device_memory.BackingOffset(host);
            if (address == first_page) {
                first_offset = offset;
            } else if (offset != first_offset + (address - first_page)) {
                contiguous = false;
                break;
            }
        }
        size_t kind = 2;
        if (contiguous) {
            const u64 offset_begin = first_offset + (start - first_page);
            const u64 offset_last = offset_begin + (end - start) - 1;
            const u64 block_begin = offset_begin / Block;
            const u64 block_last = offset_last / Block;
            kind = block_begin == block_last ? 0 : 1;
            for (u64 block = block_begin; block <= block_last; ++block) {
                blocks.push_back(block);
            }
        }
        ++result.count[kind];
        result.bytes[kind] += end - start;
    }
    std::ranges::sort(blocks);
    result.blocks = static_cast<u64>(std::ranges::distance(blocks.begin(),
                                                           std::unique(blocks.begin(), blocks.end())));
    return result;
}
} // Anonymous namespace

// Q4 of DUFOLIUM_TEST_MEMORY_HOLDERS_METER (log only): who holds the image memory allocated
// in the texture cache's file above the cache's own count. The census sites in
// vk_texture_cache.cpp (cache images, resolve and byte-address shadows, history and MSAA scratch
// images) against: the live cache images' own allocations (with how far they exceed the cache's
// size estimate, by host format), deleted images still waiting for the GPU, and released images
// waiting for reuse (those from any site). What is left has no named holder.
void RasterizerVulkan::EmitImageAllocationGap(
    const std::vector<VideoCommon::TextureCensusImage>& textures, u64 texture_total_bytes,
    u64 texture_sentenced_bytes) {
    const auto all_sites = ReadAllocationCensusTotals((std::numeric_limits<size_t>::max)());
    u64 site_bytes{};
    std::string sites;
    for (const auto& site : all_sites.sites) {
        const std::string_view file_name = site.file_name;
        if (!file_name.ends_with("vk_texture_cache.cpp")) {
            continue;
        }
        site_bytes += site.bytes;
        sites += fmt::format(" :{}={} MiB/{}", site.line, site.bytes >> 20, site.allocations);
    }
    u64 live_alloc{};
    u64 live_estimate{};
    u64 live_images{};
    u64 excess{};
    u64 excess_images{};
    u64 under{};
    std::unordered_map<u32, std::pair<u64, u64>> excess_by_format; // host format: bytes, images
    for (const auto& image : textures) {
        if (image.alloc_bytes == 0) {
            continue;
        }
        ++live_images;
        live_alloc += image.alloc_bytes;
        live_estimate += image.host_bytes;
        if (image.alloc_bytes > image.host_bytes) {
            const u64 over = image.alloc_bytes - image.host_bytes;
            excess += over;
            ++excess_images;
            auto& format = excess_by_format[image.host_format];
            format.first += over;
            ++format.second;
        } else {
            under += image.host_bytes - image.alloc_bytes;
        }
    }
    std::vector<std::pair<u32, std::pair<u64, u64>>> formats(excess_by_format.begin(),
                                                             excess_by_format.end());
    const size_t shown = (std::min<size_t>)(8, formats.size());
    std::partial_sort(formats.begin(), formats.begin() + static_cast<std::ptrdiff_t>(shown),
                      formats.end(),
                      [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
    std::string top;
    for (size_t i = 0; i < shown; ++i) {
        top += fmt::format(" {}={} MiB/{}", formats[i].first, formats[i].second.first >> 20,
                           formats[i].second.second);
    }
    const u64 recycled = ReadRecycledImageBytes();
    const u64 named = live_alloc + texture_sentenced_bytes + recycled;
    const s64 left = static_cast<s64>(site_bytes) - static_cast<s64>(named);
    LOG_INFO(Render_Vulkan,
             "Memory holders Q4: image allocations in the texture cache file {} MiB ({}), cache "
             "count {} MiB, above it {} MiB; live cache images' own allocations {} MiB in {} "
             "(cache estimate for them {} MiB; above the estimate {} MiB in {} images, below it "
             "{} MiB; excess by host format{}); deleted, waiting for the GPU {} MiB; released, "
             "waiting for reuse {} MiB (all sites); left without a holder {} MiB",
             site_bytes >> 20, sites.empty() ? std::string{"none"} : sites.substr(1),
             texture_total_bytes >> 20,
             site_bytes > texture_total_bytes ? (site_bytes - texture_total_bytes) >> 20 : 0,
             live_alloc >> 20, live_images, live_estimate >> 20, excess >> 20, excess_images,
             under >> 20, top.empty() ? std::string{" none"} : top,
             texture_sentenced_bytes >> 20, recycled >> 20, left / (s64{1} << 20));
    // Q4b: the images furthest above the estimate, to tell per-level alignment (many levels,
    // block sizes that don't divide the extent), extra layers and a scaled copy apart.
    std::vector<const VideoCommon::TextureCensusImage*> worst;
    for (const auto& image : textures) {
        if (image.alloc_bytes > image.host_bytes) {
            worst.push_back(&image);
        }
    }
    const size_t worst_shown = (std::min<size_t>)(10, worst.size());
    std::partial_sort(worst.begin(), worst.begin() + static_cast<std::ptrdiff_t>(worst_shown),
                      worst.end(), [](const auto* a, const auto* b) {
                          return a->alloc_bytes - a->host_bytes > b->alloc_bytes - b->host_bytes;
                      });
    std::string images;
    for (size_t i = 0; i < worst_shown; ++i) {
        const auto& image = *worst[i];
        images += fmt::format("; host {} guest {} {}x{} layers {} levels {}{}{}{}: estimate {} "
                              "KiB, allocated {} KiB",
                              image.host_format, image.guest_format, image.width, image.height,
                              image.layers, image.levels, image.sampled ? " sampled" : "",
                              image.gpu_written ? " GPU-written" : "",
                              image.depth_target ? " depth" : "", image.host_bytes >> 10,
                              image.alloc_bytes >> 10);
    }
    LOG_INFO(Render_Vulkan, "Memory holders Q4b: images furthest above the estimate{}",
             images.empty() ? std::string{": none"} : images);
}

// Q6 of DUFOLIUM_TEST_MEMORY_HOLDERS_METER (log only): GPU memory the driver took per object
// class, from the kgsl total read around each create (vk::ReadKgslObjectCosts), as a mean per
// object times the live count, against the census residual (kgsl no class accounts for).
void RasterizerVulkan::EmitDriverObjectCosts(const vk::ObjectCensusTotals& objects,
                                             u64 library_count, u64 residual) {
    using Class = vk::KgslObjectClass;
    const auto costs = vk::ReadKgslObjectCosts();
    const auto at = [&costs](Class c) -> const vk::KgslObjectCost& {
        return costs[static_cast<size_t>(c)];
    };
    // Net bytes per object over the measured calls (falls counted against rises).
    const auto mean = [](u64 grown, u64 shrunk, u64 objects_made) -> s64 {
        if (objects_made == 0) {
            return 0;
        }
        return (static_cast<s64>(grown) - static_cast<s64>(shrunk)) /
               static_cast<s64>(objects_made);
    };
    const vk::KgslObjectCost& graphics = at(Class::GraphicsPipeline);
    const vk::KgslObjectCost& compute = at(Class::ComputePipeline);
    const u64 pipelines_live = objects.pipelines > library_count ? objects.pipelines - library_count : 0;
    struct Row {
        const char* name;
        s64 each;
        u64 live;
        const vk::KgslObjectCost* cost;
    };
    const s64 pipeline_each = mean(graphics.grown + compute.grown, graphics.shrunk + compute.shrunk,
                                   graphics.objects + compute.objects);
    const std::array rows{
        Row{"graphics pipelines", mean(graphics.grown, graphics.shrunk, graphics.objects), 0,
            &graphics},
        Row{"compute pipelines", mean(compute.grown, compute.shrunk, compute.objects), 0,
            &compute},
        Row{"pipelines (graphics+compute, live)", pipeline_each, pipelines_live, nullptr},
        Row{"pipeline libraries",
            mean(at(Class::PipelineLibrary).grown, at(Class::PipelineLibrary).shrunk,
                 at(Class::PipelineLibrary).objects),
            library_count, &at(Class::PipelineLibrary)},
        Row{"descriptor pools",
            mean(at(Class::DescriptorPool).grown, at(Class::DescriptorPool).shrunk,
                 at(Class::DescriptorPool).objects),
            objects.descriptor_pools, &at(Class::DescriptorPool)},
        Row{"command pools",
            mean(at(Class::CommandPool).grown, at(Class::CommandPool).shrunk,
                 at(Class::CommandPool).objects),
            objects.command_pools, &at(Class::CommandPool)},
        Row{"command buffers",
            mean(at(Class::CommandBuffers).grown, at(Class::CommandBuffers).shrunk,
                 at(Class::CommandBuffers).objects),
            objects.command_buffers, &at(Class::CommandBuffers)},
        Row{"query pools",
            mean(at(Class::QueryPool).grown, at(Class::QueryPool).shrunk,
                 at(Class::QueryPool).objects),
            objects.query_pools, &at(Class::QueryPool)},
        Row{"shader modules",
            mean(at(Class::ShaderModule).grown, at(Class::ShaderModule).shrunk,
                 at(Class::ShaderModule).objects),
            objects.shader_modules, &at(Class::ShaderModule)},
    };
    std::string text;
    s64 explained{};
    for (const Row& row : rows) {
        const s64 held = row.each * static_cast<s64>(row.live);
        if (row.live != 0) {
            explained += held > 0 ? held : 0;
        }
        text += fmt::format("; {}: {} KiB each", row.name, row.each / 1024);
        if (row.live != 0 || row.cost == nullptr) {
            text += fmt::format(" x {} live = {} MiB", row.live, held / (s64{1} << 20));
        }
        if (row.cost != nullptr) {
            text += fmt::format(" (measured {} calls/{} objects, rose {} MiB fell {} MiB, changed "
                                "in {}, largest rise {} KiB, skipped {})",
                                row.cost->creates, row.cost->objects, row.cost->grown >> 20,
                                row.cost->shrunk >> 20, row.cost->nonzero,
                                row.cost->max_grown >> 10, row.cost->skipped);
        }
    }
    LOG_INFO(Render_Vulkan,
             "Memory holders Q6: driver GPU memory per object (kgsl around each create){}; live "
             "objects explain {} MiB of the {} MiB residual",
             text, explained / (s64{1} << 20), residual >> 20);
}

// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q8: of the images filled from game RAM (not GPU-written),
// how much of their resident guest copy the CPU has not written since the last upload, by upload
// age and by class. A CPU write to a cached image's pages is trapped (CpuModified, then a new
// upload), so "untouched" means no write since the upload. CPU reads of these pages are not
// trapped and are not counted. Ranges are merged inside each group only.
void RasterizerVulkan::EmitUntouchedImageCopies(
    const std::vector<VideoCommon::TextureCensusImage>& textures,
    std::vector<unsigned char>& scratch) {
    const auto begin = std::chrono::steady_clock::now();
    // Groups: 0..2 untouched since an upload under 10 s / 10-60 s / over 60 s ago, 3 never
    // uploaded, 4 uploaded more than once with the last upload under 60 s ago (a CPU write came
    // after an earlier upload), 5 a CPU write is pending now.
    std::array<std::vector<std::pair<u64, u64>>, 6> groups;
    // Classes of the untouched-over-60 s group: sampled or not, by guest size.
    std::array<std::vector<std::pair<u64, u64>>, 6> classes;
    std::unordered_map<u32, std::pair<u64, u64>> formats; ///< guest format: bytes, images
    for (const auto& image : textures) {
        if (image.guest_bytes == 0 || image.gpu_written) {
            continue;
        }
        const std::pair<u64, u64> range{image.cpu_addr, image.guest_bytes};
        size_t group = image.upload_age;
        if (image.cpu_write_pending && image.upload_count != 0) {
            group = 5;
        } else if (image.upload_count > 1 && image.upload_age != 2) {
            group = 4;
        }
        groups[group].push_back(range);
        if (group != 2) {
            continue;
        }
        const size_t size_class = image.guest_bytes < (u64{1} << 20)   ? 0
                                  : image.guest_bytes < (u64{8} << 20) ? 1
                                                                       : 2;
        classes[(image.sampled ? 0 : 3) + size_class].push_back(range);
        auto& format = formats[image.guest_format];
        format.first += image.guest_bytes;
        ++format.second;
    }
    std::array<GuestResidency, 6> group_res{};
    std::array<size_t, 6> group_count{};
    for (size_t i = 0; i < groups.size(); ++i) {
        group_count[i] = groups[i].size();
        group_res[i] = ResidentGuestBytes(device_memory, std::move(groups[i]), scratch);
    }
    std::array<GuestResidency, 6> class_res{};
    std::array<size_t, 6> class_count{};
    for (size_t i = 0; i < classes.size(); ++i) {
        class_count[i] = classes[i].size();
        class_res[i] = ResidentGuestBytes(device_memory, std::move(classes[i]), scratch);
    }
    std::vector<std::pair<u32, std::pair<u64, u64>>> top(formats.begin(), formats.end());
    const size_t shown = (std::min<size_t>)(8, top.size());
    std::partial_sort(top.begin(), top.begin() + shown, top.end(),
                      [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
    std::string format_text;
    for (size_t i = 0; i < shown; ++i) {
        format_text += fmt::format("{}fmt {} {} MiB/{}", i == 0 ? "" : ", ", top[i].first,
                                   top[i].second.first >> 20, top[i].second.second);
    }
    u64 failed{};
    for (const auto& r : group_res) {
        failed += r.failed_runs;
    }
    for (const auto& r : class_res) {
        failed += r.failed_runs;
    }
    const auto mib = [](const GuestResidency& r) { return r.resident_bytes >> 20; };
    LOG_INFO(Render_Vulkan,
             "Memory holders Q8: images filled from game RAM, guest MiB resident/range (images) "
             "with no CPU write since the last upload: under 10 s {}/{} ({}), 10-60 s {}/{} ({}), "
             "over 60 s {}/{} ({}); never uploaded {}/{} ({}); uploaded again (a CPU "
             "write) within the last 60 s {}/{} ({}); CPU write pending {}/{} ({}). Over 60 s by class: sampled "
             "<1 MiB {}/{} ({}), 1-8 MiB {}/{} ({}), >8 MiB {}/{} ({}); not sampled <1 MiB "
             "{}/{} ({}), 1-8 MiB {}/{} ({}), >8 MiB {}/{} ({}); top guest formats (guest MiB/"
             "images): {}. CPU reads are not trapped, not counted; {} runs mincore refused; "
             "read in {} ms (DUFOLIUM_TEST_MEMORY_HOLDERS_METER)",
             mib(group_res[0]), group_res[0].range_bytes >> 20, group_count[0],
             mib(group_res[1]), group_res[1].range_bytes >> 20, group_count[1],
             mib(group_res[2]), group_res[2].range_bytes >> 20, group_count[2],
             mib(group_res[3]), group_res[3].range_bytes >> 20, group_count[3],
             mib(group_res[4]), group_res[4].range_bytes >> 20, group_count[4],
             mib(group_res[5]), group_res[5].range_bytes >> 20, group_count[5],
             mib(class_res[0]), class_res[0].range_bytes >> 20, class_count[0],
             mib(class_res[1]), class_res[1].range_bytes >> 20, class_count[1],
             mib(class_res[2]), class_res[2].range_bytes >> 20, class_count[2],
             mib(class_res[3]), class_res[3].range_bytes >> 20, class_count[3],
             mib(class_res[4]), class_res[4].range_bytes >> 20, class_count[4],
             mib(class_res[5]), class_res[5].range_bytes >> 20, class_count[5],
             format_text.empty() ? std::string("none") : format_text, failed,
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - begin)
                 .count());
}

namespace {
/// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q9c: one /proc/self/smaps pass on a thread of its own.
/// Anonymous and other non-file mappings are grouped by the name the kernel shows (allocators
/// and the runtime name theirs, e.g. [anon:scudo:secondary] holds one large malloc block per
/// mapping); per group: mappings, Rss, Swap, and mappings of 1 MiB or more with their Rss+Swap.
void AnonMappingCensusPass() {
    struct Group {
        u64 mappings{};
        u64 rss_kib{};
        u64 swap_kib{};
        u64 large{};
        u64 large_kib{};
    };
    const auto begin = std::chrono::steady_clock::now();
    std::unordered_map<std::string, Group> groups;
    std::ifstream file("/proc/self/smaps");
    std::string line;
    Group* current = nullptr;
    u64 current_size = 0;
    u64 current_rss = 0;
    u64 file_mappings = 0;
    const auto close_mapping = [&] {
        if (current != nullptr && current_size >= (u64{1} << 20)) {
            ++current->large;
        }
    };
    const auto is_header = [](const std::string& text) {
        // "start-end perms offset dev inode [name]": the first field is hex digits and a dash.
        const size_t dash = text.find('-');
        if (dash == std::string::npos || dash == 0) {
            return false;
        }
        for (size_t i = 0; i < dash; ++i) {
            if (!std::isxdigit(static_cast<unsigned char>(text[i]))) {
                return false;
            }
        }
        return true;
    };
    while (std::getline(file, line)) {
        if (is_header(line)) {
            close_mapping();
            current = nullptr;
            std::istringstream fields(line);
            std::string range, perms, offset, dev, inode, name;
            fields >> range >> perms >> offset >> dev >> inode;
            std::getline(fields, name);
            const size_t first = name.find_first_not_of(' ');
            name = first == std::string::npos ? std::string{} : name.substr(first);
            const size_t dash = range.find('-');
            const u64 start = std::strtoull(range.c_str(), nullptr, 16);
            const u64 end = std::strtoull(range.c_str() + dash + 1, nullptr, 16);
            current_size = end > start ? end - start : 0;
            current_rss = 0;
            if (inode != "0" || (!name.empty() && name[0] == '/')) {
                ++file_mappings; // file-backed (the guest memory file and libraries included)
                continue;
            }
            current = &groups[name.empty() ? std::string("[anon, no name]") : name];
            ++current->mappings;
            continue;
        }
        if (current == nullptr) {
            continue;
        }
        if (line.starts_with("Rss:")) {
            current_rss = std::strtoull(line.c_str() + 4, nullptr, 10);
            current->rss_kib += current_rss;
        } else if (line.starts_with("Swap:")) {
            const u64 swap = std::strtoull(line.c_str() + 5, nullptr, 10);
            current->swap_kib += swap;
            if (current_size >= (u64{1} << 20)) {
                current->large_kib += current_rss + swap;
            }
        }
    }
    close_mapping();
    std::vector<std::pair<std::string, Group>> sorted(groups.begin(), groups.end());
    std::ranges::sort(sorted, [](const auto& a, const auto& b) {
        return a.second.rss_kib + a.second.swap_kib > b.second.rss_kib + b.second.swap_kib;
    });
    std::string text;
    u64 total_kib = 0;
    for (size_t i = 0; i < sorted.size(); ++i) {
        const Group& group = sorted[i].second;
        total_kib += group.rss_kib + group.swap_kib;
        if (i < 14) {
            std::string name = sorted[i].first.substr(0, 48);
            text += fmt::format("{}{} {} maps rss {:.1f} swap {:.1f}, >=1 MiB {} maps {:.1f}",
                                i == 0 ? "" : "; ", name, group.mappings,
                                group.rss_kib / 1024.0, group.swap_kib / 1024.0, group.large,
                                group.large_kib / 1024.0);
        }
    }
    LOG_INFO(Render_Vulkan,
             "Memory holders Q9c: non-file mappings by name, MiB (top 14 of {} names, all "
             "{:.1f} rss+swap; {} file mappings not counted): {}; read in {} ms "
             "(DUFOLIUM_TEST_MEMORY_HOLDERS_METER)",
             sorted.size(), total_kib / 1024.0, file_mappings, text,
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - begin)
                 .count());
}

/// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q12: physical memory of this process = VmRSS + its swap at
/// zram's device-wide stored-to-original ratio. zram keeps all-zero pages without storage, so
/// "RAM + swap" overstates what swap costs; this line states the estimate and its inputs, so a
/// lap without sysfs access can redo it from an adb read of /sys/block/zram0/mm_stat.
void PhysicalMemoryPass() {
    std::array<s64, 2> status{-1, -1}; // VmRSS, VmSwap in KiB
    {
        static constexpr std::array<std::string_view, 2> names{"VmRSS:", "VmSwap:"};
        std::ifstream file("/proc/self/status");
        std::string line;
        while (std::getline(file, line)) {
            for (size_t i = 0; i < names.size(); ++i) {
                if (line.starts_with(names[i])) {
                    status[i] = std::strtoll(line.c_str() + names[i].size(), nullptr, 10);
                }
            }
        }
    }
    // mm_stat: orig_data_size compr_data_size mem_used_total mem_limit mem_used_max same_pages
    // pages_compacted huge_pages (bytes, except the page counts).
    std::array<u64, 6> zram{};
    bool zram_read = false;
    int zram_errno = 0;
    {
        std::ifstream file("/sys/block/zram0/mm_stat");
        if (file) {
            zram_read = static_cast<bool>(file >> zram[0] >> zram[1] >> zram[2] >> zram[3] >>
                                          zram[4] >> zram[5]);
        } else {
            zram_errno = errno;
        }
    }
    const auto mib = [](u64 bytes) { return static_cast<double>(bytes) / 1048576.0; };
    if (status[0] < 0 || status[1] < 0) {
        LOG_INFO(Render_Vulkan, "Memory holders Q12: /proc/self/status unreadable "
                                "(DUFOLIUM_TEST_MEMORY_HOLDERS_METER)");
        return;
    }
    const u64 rss = static_cast<u64>(status[0]) * 1024;
    const u64 swap = static_cast<u64>(status[1]) * 1024;
    if (!zram_read || zram[0] == 0) {
        LOG_INFO(Render_Vulkan,
                 "Memory holders Q12: physical n/a here (zram mm_stat {}); VmRSS {:.1f} MiB, "
                 "VmSwap {:.1f} MiB; physical = VmRSS + VmSwap x mem_used_total / orig_data_size "
                 "from an adb read of /sys/block/zram0/mm_stat (DUFOLIUM_TEST_MEMORY_HOLDERS_METER)",
                 zram_read ? "empty" : fmt::format("unreadable, errno {}", zram_errno), mib(rss),
                 mib(swap));
        return;
    }
    const double used_ratio = static_cast<double>(zram[2]) / static_cast<double>(zram[0]);
    const double compr_ratio = static_cast<double>(zram[1]) / static_cast<double>(zram[0]);
    const u64 swap_physical = static_cast<u64>(static_cast<double>(swap) * used_ratio);
    LOG_INFO(Render_Vulkan,
             "Memory holders Q12: physical {:.1f} MiB = VmRSS {:.1f} + VmSwap {:.1f} x zram "
             "used/original {:.3f} ({:.1f}); RAM + swap {:.1f} MiB; zram device-wide: original "
             "{:.1f} MiB, compressed {:.1f} ({:.3f}), used {:.1f}, all-zero/same pages {:.1f} MiB "
             "(the ratio is the device's average, not this process's own) "
             "(DUFOLIUM_TEST_MEMORY_HOLDERS_METER)",
             mib(rss + swap_physical), mib(rss), mib(swap), used_ratio, mib(swap_physical),
             mib(rss + swap), mib(zram[0]), mib(zram[1]), compr_ratio, mib(zram[2]),
             mib(zram[5] * 4096));
}
} // Anonymous namespace

// Q12, Q9c and Q10 run every 60 s at most, on their own detached thread, one at a time: reading smaps
// and the full guest memory mincore walk page tables, which must not run on the GPU thread.
void RasterizerVulkan::EmitAnonMappingCensus() {
    static std::atomic<bool> running{false};
    static std::chrono::steady_clock::time_point next{};
    const auto now = std::chrono::steady_clock::now();
    if (now < next || running.exchange(true)) {
        return;
    }
    next = now + std::chrono::seconds{60};
    std::thread([] {
        PhysicalMemoryPass();
        AnonMappingCensusPass();
        Common::LogGuestBackingSwap();
        running.store(false);
    }).detach();
}

// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q9: what owns the process's anonymous memory and swap
// outside game RAM and GPU memory. Totals come from /proc/self/status and mallinfo(); each
// owner's bytes come from sizes its structures keep (approx: sizeof() times counts or vector
// capacities; node and bucket overhead not counted). No owner adds a counter on a hot path.
void RasterizerVulkan::EmitHostHeapHolders() {
    const auto begin = std::chrono::steady_clock::now();
    // /proc/self/status fields in KiB; -1 when unreadable.
    std::array<s64, 5> status{-1, -1, -1, -1, -1};
    {
        static constexpr std::array<std::string_view, 5> names{"VmRSS:", "RssAnon:", "RssFile:",
                                                                "RssShmem:", "VmSwap:"};
        std::ifstream file("/proc/self/status");
        std::string line;
        while (std::getline(file, line)) {
            for (size_t i = 0; i < names.size(); ++i) {
                if (line.starts_with(names[i])) {
                    status[i] = std::strtoll(line.c_str() + names[i].size(), nullptr, 10);
                }
            }
        }
    }
    s64 malloc_in_use = -1;
    s64 malloc_free = -1;
    s64 malloc_mmapped = -1;
#if defined(__ANDROID__) || defined(__GLIBC__)
    {
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
        const struct mallinfo2 info = mallinfo2();
#else
        const struct mallinfo info = mallinfo();
#endif
        malloc_in_use = static_cast<s64>(info.uordblks);
        malloc_free = static_cast<s64>(info.fordblks);
        malloc_mmapped = static_cast<s64>(info.hblkhd);
    }
#endif
    const PipelineCache::HostHeapCensus pipelines = pipeline_cache.ReadHostHeapCensus();
    const std::array<u64, 4> shader_infos = pipeline_cache.ApproxHeapCensus();
    const u64 payload_reserved = guest_descriptor_queue.PayloadReservedBytes() +
                                 compute_pass_descriptor_queue.PayloadReservedBytes();
    const u64 payload_bytes = guest_descriptor_queue.PayloadResidentBytes() +
                              compute_pass_descriptor_queue.PayloadResidentBytes();
    VideoCommon::TextureBookkeepingCensus textures{};
    {
        std::scoped_lock lock{texture_cache.mutex};
        textures = texture_cache.GetBookkeepingCensus();
    }
    std::array<u64, 3> buffers{};
    {
        std::scoped_lock lock{buffer_cache.mutex};
        buffers = buffer_cache.GetBookkeepingCensus();
    }
    const auto& files = pipelines.file_stages;
    const u64 texture_bytes = textures.image_bytes + textures.image_view_bytes +
                              textures.image_alloc_bytes + textures.map_view_bytes +
                              textures.sampler_bytes + textures.framebuffer_bytes +
                              textures.page_table_bytes + textures.gpu_page_table_bytes;
    const u64 buffer_bytes = buffers[0] * buffers[1];
    const u64 owners = pipelines.kept_live_spirv + pipelines.kept_evicted_spirv +
                       files.kept_spirv_bytes + files.records_bytes + files.answers_bytes +
                       files.tables_bytes + pipelines.pipeline_objects + shader_infos[1] +
                       shader_infos[3] + payload_bytes + texture_bytes + buffer_bytes +
                       textures.parked_heap_bytes;
    const auto mib = [](u64 bytes) { return static_cast<double>(bytes) / 1048576.0; };
    const auto kib_mib = [](s64 kib) {
        return kib < 0 ? std::string("unreadable") : fmt::format("{:.1f}", kib / 1024.0);
    };
    const auto bytes_mib = [](s64 bytes) {
        return bytes < 0 ? std::string("n/a") : fmt::format("{:.1f}", bytes / 1048576.0);
    };
    std::string unexplained = "unreadable";
    if (status[1] >= 0 && status[4] >= 0) {
        const s64 anon_swap = (status[1] + status[4]) * 1024;
        unexplained = fmt::format("{:.1f}", static_cast<double>(anon_swap -
                                                                static_cast<s64>(owners)) /
                                                1048576.0);
    }
    EmitAnonMappingCensus();
    LOG_INFO(Render_Vulkan,
             "Memory holders Q9a: MiB VmRSS {} RssAnon {} RssFile {} RssShmem {} VmSwap {}; "
             "malloc in use {} free {} mmapped {} (mallinfo); owners {:.1f} MiB; unexplained = "
             "RssAnon + VmSwap - owners = {} MiB (DUFOLIUM_TEST_MEMORY_HOLDERS_METER)",
             kib_mib(status[0]), kib_mib(status[1]), kib_mib(status[2]), kib_mib(status[3]),
             kib_mib(status[4]), bytes_mib(malloc_in_use), bytes_mib(malloc_free),
             bytes_mib(malloc_mmapped), mib(owners), unexplained);
    LOG_INFO(Render_Vulkan,
             "Memory holders Q9b: owners MiB: kept SPIR-V of live pipelines {:.1f} (zstd, live "
             "counter); kept SPIR-V of evicted pipelines {:.1f} ({} kept); file stages {}: kept "
             "stages {:.1f} approx ({} stages), pipeline records {:.1f} approx ({} records), "
             "translation answers {:.1f} approx ({} programs, {} variants), stage tables "
             "{:.1f} approx ({} built); pipeline objects {:.1f} approx (sizeof only; {} graphics, "
             "{} compute, {} evicted/retired waiting); shader infos {:.1f} approx ({}) and "
             "lowered native code {:.1f} approx ({} programs); descriptor payloads {:.1f} "
             "resident of {:.1f} reserved; parked texture copies {:.1f} heap held ({} copies, "
             "{:.1f} in memory); texture cache bookkeeping {:.1f} approx (images {}, "
             "views {}, allocs {}, map views {}, samplers {}, framebuffers {}, page table {} + "
             "GPU page maps {} entries); buffer cache bookkeeping {:.1f} approx ({} buffers; its "
             "page table array {:.1f} virtual, not counted); CPU code cache n/a (not reachable "
             "from the renderer); read in {} ms (DUFOLIUM_TEST_MEMORY_HOLDERS_METER)",
             mib(pipelines.kept_live_spirv), mib(pipelines.kept_evicted_spirv),
             pipelines.kept_evicted, pipelines.has_file_stages ? "on" : "off",
             mib(files.kept_spirv_bytes), files.kept_stages, mib(files.records_bytes),
             files.records, mib(files.answers_bytes), files.answer_programs,
             files.answer_variants, mib(files.tables_bytes), files.built,
             mib(pipelines.pipeline_objects), pipelines.graphics, pipelines.compute,
             pipelines.evicted_waiting, mib(shader_infos[1]), shader_infos[0],
             mib(shader_infos[3]), shader_infos[2], mib(payload_bytes), mib(payload_reserved),
             mib(textures.parked_heap_bytes), textures.parked,
             mib(textures.parked_in_memory_bytes), mib(texture_bytes),
             textures.images, textures.image_views, textures.image_allocs, textures.map_views,
             textures.samplers, textures.framebuffers, textures.page_table_entries,
             textures.gpu_page_table_entries, mib(buffer_bytes), buffers[0], mib(buffers[2]),
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - begin)
                 .count());
}

// Q13 of DUFOLIUM_TEST_MEMORY_HOLDERS_METER (log only): the kgsl total split into the app's
// census allocations, VMA block space no allocation uses, app device memory outside VMA (the
// driver's heap usage minus VMA blocks) and the driver's own (kgsl minus its heap usage); the
// kgsl change since the first line against VMA blocks and the measured driver calls; kgsl
// around submits, recording and the object creates Q6 leaves out; the kgsl folder's counters;
// and, read on a thread of its own, the sizes of the process's kgsl mappings.
void RasterizerVulkan::EmitDriverWork(const Device::DeviceMemoryCensusTotals& device_totals,
                                      u64 kgsl, u64 census_allocations) {
    using Class = vk::KgslObjectClass;
    const auto mib = [](s64 bytes) { return bytes / (s64{1} << 20); };
    const auto costs = vk::ReadKgslObjectCosts();
    const auto overlapped = vk::ReadKgslOverlapped();
    s64 measured_net{};
    for (const vk::KgslObjectCost& cost : costs) {
        measured_net += static_cast<s64>(cost.grown) - static_cast<s64>(cost.shrunk);
    }
    static bool first_read = true;
    static s64 first_kgsl{};
    static s64 first_blocks{};
    static s64 first_measured{};
    if (first_read) {
        first_read = false;
        first_kgsl = static_cast<s64>(kgsl);
        first_blocks = static_cast<s64>(device_totals.block_bytes);
        first_measured = measured_net;
    }
    const s64 kgsl_rise = static_cast<s64>(kgsl) - first_kgsl;
    const s64 blocks_rise = static_cast<s64>(device_totals.block_bytes) - first_blocks;
    const s64 measured_rise = measured_net - first_measured;
    std::string counters;
    for (const auto& [name, value] : Common::ReadProcessKgslCounters()) {
        counters += fmt::format(" {}={}", name, value >> 20);
    }
    LOG_INFO(Render_Vulkan,
             "Memory holders Q13: kgsl {} MiB = census allocations {} MiB + VMA block space no "
             "allocation uses {} MiB (blocks {} MiB/{}, allocations {} MiB/{}) + app memory "
             "outside VMA {} MiB (driver heap usage {} MiB minus VMA blocks) + driver's own {} "
             "MiB (kgsl minus heap usage); since the first Q13 line kgsl {:+} MiB, VMA blocks "
             "{:+} MiB, measured driver calls {:+} MiB, rest {:+} MiB; kgsl folder MiB:{}",
             kgsl >> 20, census_allocations >> 20,
             mib(static_cast<s64>(device_totals.block_bytes) -
                 static_cast<s64>(device_totals.allocation_bytes)),
             device_totals.block_bytes >> 20, device_totals.block_count,
             device_totals.allocation_bytes >> 20, device_totals.allocation_count,
             mib(static_cast<s64>(device_totals.heap_usage) -
                 static_cast<s64>(device_totals.block_bytes)),
             device_totals.heap_usage >> 20,
             mib(static_cast<s64>(kgsl) - static_cast<s64>(device_totals.heap_usage)),
             mib(kgsl_rise), mib(blocks_rise), mib(measured_rise),
             mib(kgsl_rise - blocks_rise - measured_rise),
             counters.empty() ? std::string{" unreadable"} : counters);
    struct Row {
        const char* name;
        Class object_class;
    };
    static constexpr std::array rows{
        Row{"submits", Class::Submit},
        Row{"recording", Class::Recording},
        Row{"events", Class::Event},
        Row{"fences", Class::Fence},
        Row{"semaphores", Class::Semaphore},
        Row{"samplers", Class::Sampler},
        Row{"image views", Class::ImageView},
        Row{"buffer views", Class::BufferView},
        Row{"framebuffers", Class::Framebuffer},
        Row{"render passes", Class::RenderPass},
        Row{"pipeline layouts", Class::PipelineLayout},
        Row{"set layouts", Class::DescriptorSetLayout},
        Row{"pipeline caches", Class::PipelineCache},
        Row{"swapchains", Class::Swapchain},
        Row{"pipeline destroys", Class::PipelineDestroy},
        Row{"shader module destroys", Class::ShaderModuleDestroy},
        Row{"descriptor pool destroys", Class::DescriptorPoolDestroy},
        Row{"command pool destroys", Class::CommandPoolDestroy},
    };
    std::string text;
    for (const Row& row : rows) {
        const auto index = static_cast<size_t>(row.object_class);
        const vk::KgslObjectCost& cost = costs[index];
        text += fmt::format("; {} {} calls rose {} MiB fell {} MiB, changed in {}, largest {} "
                            "KiB, skipped {}+{}",
                            row.name, cost.creates, cost.grown >> 20, cost.shrunk >> 20,
                            cost.nonzero, cost.max_grown >> 10, cost.skipped, overlapped[index]);
    }
    LOG_INFO(Render_Vulkan,
             "Memory holders Q13 driver work (kgsl around each call since start; skipped = app "
             "allocations changed + another measured call overlapped){}",
             text);
    static std::atomic<bool> mapping_read_running{false};
    if (!mapping_read_running.exchange(true)) {
        std::thread([] {
            Common::SetCurrentThreadName("KgslMaps");
            const auto start = std::chrono::steady_clock::now();
            const Common::KgslMappingSizes mappings = Common::ReadKgslMappingSizes(12);
            std::string sizes;
            for (const auto& [size, count] : mappings.sizes) {
                sizes += fmt::format(" {} KiB x {} = {} MiB;", size >> 10, count,
                                     (size * count) >> 20);
            }
            LOG_INFO(Render_Vulkan,
                     "Memory holders Q13 kgsl mappings: {} mapped, {} MiB; sizes holding the "
                     "most:{} read in {} ms",
                     mappings.count, mappings.bytes >> 20, sizes.empty() ? " none" : sizes,
                     std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now() - start)
                         .count());
            mapping_read_running.store(false);
        }).detach();
    }
}

// Q11 of DUFOLIUM_TEST_MEMORY_HOLDERS_METER (log only): buffers of 16 MiB or more against the
// guest memory the game has mapped under them now, with how long they have been unused. A
// buffer never shrinks when the game unmaps part of its range.
void RasterizerVulkan::EmitLargeBufferFacts(std::vector<VideoCommon::LargeBufferFact>& buffers) {
    u64 bytes{};
    u64 unmapped{};
    for (const auto& buffer : buffers) {
        bytes += buffer.bytes;
        unmapped += buffer.bytes - (std::min)(buffer.mapped_bytes, buffer.bytes);
    }
    const auto unmapped_of = [](const VideoCommon::LargeBufferFact& b) {
        return b.bytes - (std::min)(b.mapped_bytes, b.bytes);
    };
    const size_t shown = (std::min<size_t>)(8, buffers.size());
    std::partial_sort(buffers.begin(), buffers.begin() + static_cast<std::ptrdiff_t>(shown),
                      buffers.end(), [&](const auto& a, const auto& b) {
                          return unmapped_of(a) != unmapped_of(b) ? unmapped_of(a) > unmapped_of(b)
                                                                  : a.bytes > b.bytes;
                      });
    std::string top;
    for (size_t i = 0; i < shown; ++i) {
        const auto& b = buffers[i];
        top += fmt::format(" [{:#x} {} MiB, mapped {} MiB, idle {}+ frames{}]", b.device_addr,
                           b.bytes >> 20, b.mapped_bytes >> 20, b.idle_frames,
                           b.gpu_written ? ", GPU-written" : "");
    }
    LOG_INFO(Render_Vulkan,
             "Memory holders Q11: buffers of 16 MiB or more: {} buffers {} MiB, of their guest "
             "ranges {} MiB not mapped by the game now; most unmapped first:{}",
             buffers.size(), bytes >> 20, unmapped >> 20, top.empty() ? std::string{" none"} : top);
}

void RasterizerVulkan::EmitMemoryCensus(const char* trigger) {
    std::vector<VideoCommon::TextureCensusImage> textures;
    u64 texture_total_bytes{};
    u64 texture_critical_bytes{};
    u64 texture_sentenced_bytes{};
    std::pair<u64, u64> critical_downloads{};
    {
        std::scoped_lock lock{texture_cache.mutex};
        textures = texture_cache.GetMemoryCensusImages();
        texture_total_bytes = texture_cache.GetTotalUsedMemory();
        texture_sentenced_bytes = texture_cache.GetSentencedImageBytes();
        texture_critical_bytes = texture_cache.GetCriticalMemory();
        critical_downloads = texture_cache.GetCriticalDownloadEvictions();
    }
    VideoCommon::BufferCensusStats buffer_stats{};
    std::vector<std::pair<u64, u64>> buffer_ranges;
    std::vector<VideoCommon::LargeBufferFact> large_buffers;
    {
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_stats = buffer_cache.GetMemoryCensusStats();
        if (Common::MemoryHoldersMeter::Enabled()) [[unlikely]] {
            buffer_cache.CollectCensusRanges(buffer_ranges);
        }
        if (Common::MemoryHoldersMeter::Enabled()) [[unlikely]] {
            buffer_cache.CollectLargeBufferFacts(large_buffers);
        }
    }
    if (Common::MemoryHoldersMeter::Enabled()) [[unlikely]] {
        EmitLargeBufferFacts(large_buffers);
    }
    if (Common::MemoryHoldersMeter::Enabled() || Core::DeviceCachedPagesLazy()) [[unlikely]] {
        static std::chrono::steady_clock::time_point last_cached_pages_line{};
        const auto now = std::chrono::steady_clock::now();
        if (now - last_cached_pages_line >= std::chrono::seconds{60}) {
            last_cached_pages_line = now;
            const auto [resident, table] = device_memory.CachedPagesResidentBytes();
            LOG_INFO(Render_Vulkan,
                     "Device cached pages: {} KiB of {} KiB resident, {} ({})",
                     resident >> 10, table >> 10,
                     Core::DeviceCachedPagesLazy() ? "lazy table" : "zero-filled table", trigger);
        }
    }
    if (Common::MemoryHoldersMeter::Enabled()) [[unlikely]] {
        // Q1: how much resident game RAM is the guest copy of what the GPU caches hold.
        const auto begin = std::chrono::steady_clock::now();
        std::vector<std::pair<u64, u64>> filled_ranges;
        std::vector<std::pair<u64, u64>> written_ranges;
        u64 filled_host{};
        for (const auto& image : textures) {
            if (image.guest_bytes == 0) {
                continue;
            }
            (image.gpu_written ? written_ranges : filled_ranges)
                .emplace_back(image.cpu_addr, image.guest_bytes);
            filled_host += image.gpu_written ? 0 : image.host_bytes;
        }
        std::vector<std::pair<u64, u64>> both = filled_ranges;
        both.insert(both.end(), buffer_ranges.begin(), buffer_ranges.end());
        std::vector<unsigned char> scratch;
        const GuestResidency filled = ResidentGuestBytes(device_memory, filled_ranges, scratch);
        const GuestResidency written = ResidentGuestBytes(device_memory, written_ranges, scratch);
        const GuestResidency buffers = ResidentGuestBytes(device_memory, buffer_ranges, scratch);
        const GuestResidency union_ = ResidentGuestBytes(device_memory, std::move(both), scratch);
        LOG_INFO(Render_Vulkan,
                 "Memory holders: game RAM resident under GPU copies, MiB resident/mapped/range: "
                 "images filled from game RAM {}/{}/{} (their GPU size {} MiB, {} images), "
                 "buffers {}/{}/{} ({} buffers), both together {}/{}/{}; GPU-written images' "
                 "guest ranges {}/{}/{} (not a copy the GPU filled from); {} runs mincore "
                 "refused; read in {} ms (DUFOLIUM_TEST_MEMORY_HOLDERS_METER)",
                 filled.resident_bytes >> 20, filled.mapped_bytes >> 20, filled.range_bytes >> 20,
                 filled_host >> 20, filled_ranges.size(), buffers.resident_bytes >> 20,
                 buffers.mapped_bytes >> 20, buffers.range_bytes >> 20, buffer_ranges.size(),
                 union_.resident_bytes >> 20, union_.mapped_bytes >> 20,
                 union_.range_bytes >> 20, written.resident_bytes >> 20,
                 written.mapped_bytes >> 20, written.range_bytes >> 20,
                 filled.failed_runs + buffers.failed_runs + union_.failed_runs +
                     written.failed_runs,
                 std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - begin)
                     .count());
        EmitUntouchedImageCopies(textures, scratch);
        EmitHostHeapHolders();
    }
    if (Common::MemoryHoldersMeter::Enabled()) [[unlikely]] {
        // Shared-chunk plan: which live buffers fit one 2 MiB-aligned run of backing.
        const auto begin = std::chrono::steady_clock::now();
        const ChunkFit fit = BufferChunkFit(device_memory, buffer_ranges);
        LOG_INFO(Render_Vulkan,
                 "Memory holders: buffers vs 2 MiB backing chunks, count/MiB: inside one aligned "
                 "block {}/{}, contiguous over 2+ blocks {}/{}, not contiguous {}/{}; distinct "
                 "2 MiB blocks touched by the first two {} ({} MiB); read in {} ms "
                 "(DUFOLIUM_TEST_MEMORY_HOLDERS_METER)",
                 fit.count[0], fit.bytes[0] >> 20, fit.count[1], fit.bytes[1] >> 20,
                 fit.count[2], fit.bytes[2] >> 20, fit.blocks, fit.blocks * 2,
                 std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - begin)
                     .count());
    }

    u64 color_target_bytes{};
    u64 depth_target_bytes{};
    u64 sampled_bytes{};
    size_t color_target_count{};
    size_t depth_target_count{};
    size_t sampled_count{};
    u64 sampled_native_compressed{};
    u64 sampled_astc_to_bcn{};
    u64 sampled_astc_to_bcn_guest{};
    u64 sampled_astc_to_rgba8{};
    u64 sampled_astc_to_rgba8_guest{};
    u64 sampled_uncompressed{};
    std::vector<VideoCommon::TextureCensusImage> largest = textures;
    std::partial_sort(largest.begin(), largest.begin() + std::min<size_t>(8, largest.size()),
                      largest.end(), [](const auto& a, const auto& b) {
                          return a.host_bytes > b.host_bytes;
                      });
    for (const auto& image : textures) {
        if (image.sampled) {
            sampled_bytes += image.host_bytes;
            ++sampled_count;
            switch (image.sampled_storage) {
            case VideoCommon::MemoryCensusSampledStorage::NativeCompressed:
                sampled_native_compressed += image.host_bytes;
                break;
            case VideoCommon::MemoryCensusSampledStorage::AstcToBcn:
                sampled_astc_to_bcn += image.host_bytes;
                sampled_astc_to_bcn_guest += image.guest_bytes;
                break;
            case VideoCommon::MemoryCensusSampledStorage::AstcToRgba8:
                sampled_astc_to_rgba8 += image.host_bytes;
                sampled_astc_to_rgba8_guest += image.guest_bytes;
                break;
            case VideoCommon::MemoryCensusSampledStorage::Uncompressed:
            case VideoCommon::MemoryCensusSampledStorage::Unknown:
                sampled_uncompressed += image.host_bytes;
                break;
            }
            continue;
        }
        if (image.depth_target) {
            depth_target_bytes += image.host_bytes;
            ++depth_target_count;
        } else {
            color_target_bytes += image.host_bytes;
            ++color_target_count;
        }
    }

    auto upload_totals = staging_pool.GetPooledTotals(MemoryUsage::Upload);
    auto local_totals = staging_pool.GetPooledTotals(MemoryUsage::DeviceLocal);
    auto download_totals = staging_pool.GetPooledTotals(MemoryUsage::Download);
    const u64 staging_bytes = upload_totals.bytes + local_totals.bytes;
    const size_t staging_buffers = upload_totals.buffers + local_totals.buffers;
    // Held buffers only, as the arena peak line counts them: with DUFOLIUM_TEST_MESH_SHARED_ARENA
    // the arenas have no output buffer of their own (arena.buffer empty) and share one.
    u64 mesh_arena_bytes{mesh_shared_size};
    for (const MeshArena& arena : mesh_arenas) {
        mesh_arena_bytes += arena.buffer ? arena.size : 0;
    }
    const auto now = std::chrono::steady_clock::now();
    if (next_pipeline_cache_sample_at.time_since_epoch().count() == 0 ||
        now >= next_pipeline_cache_sample_at) {
        cached_pipeline_cache_bytes = ReadDriverPipelineCacheSizeForCensus();
        next_pipeline_cache_sample_at = now + std::chrono::minutes{1};
    }

    LOG_INFO(Render_Vulkan,
             "Memory census: trigger={} texture_cache={} MiB color_targets={} MiB/{} "
             "depth_targets={} MiB/{} sampled={} MiB/{}",
             trigger, texture_total_bytes >> 20, color_target_bytes >> 20, color_target_count,
             depth_target_bytes >> 20, depth_target_count, sampled_bytes >> 20, sampled_count);
    LOG_INFO(Render_Vulkan,
             "Memory census: sampled storage native_compressed={} MiB astc_to_bcn={} MiB "
             "(guest {} MiB) astc_to_rgba8={} MiB (guest {} MiB) uncompressed={} MiB",
             sampled_native_compressed >> 20, sampled_astc_to_bcn >> 20,
             sampled_astc_to_bcn_guest >> 20, sampled_astc_to_rgba8 >> 20,
             sampled_astc_to_rgba8_guest >> 20, sampled_uncompressed >> 20);
    {
        std::array<u64, 3> by_last_use{};
        u64 gpu_written{};
        u64 gpu_written_idle{};
        std::map<u32, u64> uncompressed_by_format;
        for (const auto& image : textures) {
            by_last_use[std::min<size_t>(image.last_use, 2)] += image.host_bytes;
            if (image.gpu_written) {
                gpu_written += image.host_bytes;
                gpu_written_idle += image.last_use != 0 ? image.host_bytes : 0;
            }
            if (image.sampled &&
                (image.sampled_storage == VideoCommon::MemoryCensusSampledStorage::Uncompressed ||
                 image.sampled_storage == VideoCommon::MemoryCensusSampledStorage::Unknown)) {
                uncompressed_by_format[image.guest_format] += image.host_bytes;
            }
        }
        std::vector<std::pair<u64, u32>> formats;
        for (const auto& [format, bytes] : uncompressed_by_format) {
            formats.emplace_back(bytes, format);
        }
        std::sort(formats.rbegin(), formats.rend());
        std::string top;
        for (size_t i = 0; i < std::min<size_t>(6, formats.size()); ++i) {
            fmt::format_to(std::back_inserter(top), " f{}={}", formats[i].second,
                           formats[i].first >> 20);
        }
        if (Common::MemoryHoldersMeter::Enabled()) [[unlikely]] {
            // Q14c: GPU-written images no draw used for 2 s, by the collector rule that keeps
            // them (MiB and count), and the part unused 10 s.
            std::array<u64, 7> hold_bytes{};
            std::array<u64, 7> hold_count{};
            u64 idle_bytes{};
            u64 idle_10s_bytes{};
            u64 costly_bytes{};
            u64 park_bytes{};
            for (const auto& image : textures) {
                if (!image.gpu_written || image.last_use == 0) {
                    continue;
                }
                idle_bytes += image.host_bytes;
                idle_10s_bytes += image.last_use >= 2 ? image.host_bytes : 0;
                hold_bytes[(std::min<size_t>)(image.gpu_hold, 6)] += image.host_bytes;
                ++hold_count[(std::min<size_t>)(image.gpu_hold, 6)];
                costly_bytes += image.costly ? image.host_bytes : 0;
                park_bytes += image.park_keep ? image.host_bytes : 0;
            }
            // Q14d: how much of those images' guest ranges is in RAM now (mincore on the guest
            // backing). A download into resident pages frees the image's device memory with no
            // new RAM; into pages not in RAM it only moves the memory. Images whose whole
            // guest range is resident are what a download-then-free could take away net.
            const long host_page_long = sysconf(_SC_PAGESIZE);
            const u64 host_page = host_page_long > 0 ? static_cast<u64>(host_page_long) : 4096;
            constexpr u64 Page = Core::DEVICE_PAGESIZE;
            u64 guest_total{};
            u64 guest_resident{};
            u64 guest_unmapped{};
            u64 full_images{};
            u64 full_host_bytes{};
            u64 full_guest_bytes{};
            u64 walked{};
            constexpr u64 WalkCap = u64{2} << 30;
            std::vector<unsigned char> vec;
            const auto resident_run = [&](const u8* begin, u64 bytes) -> std::pair<u64, u64> {
                const uintptr_t start = reinterpret_cast<uintptr_t>(begin) & ~(host_page - 1);
                const uintptr_t stop = (reinterpret_cast<uintptr_t>(begin) + bytes + host_page - 1) &
                                       ~(host_page - 1);
                const size_t pages = (stop - start) / host_page;
                vec.assign(pages, 0);
                if (mincore(reinterpret_cast<void*>(start), stop - start, vec.data()) != 0) {
                    return {0, 0};
                }
                u64 in = 0;
                for (const unsigned char v : vec) {
                    in += (v & 1) != 0 ? 1 : 0;
                }
                return {in * host_page, pages * host_page};
            };
            for (const auto& image : textures) {
                if (!image.gpu_written || image.last_use == 0 || image.guest_bytes == 0 ||
                    walked >= WalkCap) {
                    continue;
                }
                walked += image.guest_bytes;
                const u64 begin = image.cpu_addr & ~(Page - 1);
                const u64 end = Common::AlignUp(image.cpu_addr + image.guest_bytes, Page);
                u64 image_in = 0;
                u64 image_all = 0;
                bool image_unmapped = false;
                const u8* run_begin = nullptr;
                u64 run_bytes = 0;
                const auto flush = [&] {
                    if (run_bytes != 0) {
                        const auto [in, all] = resident_run(run_begin, run_bytes);
                        image_in += in;
                        image_all += all;
                        run_bytes = 0;
                    }
                };
                for (u64 address = begin; address < end; address += Page) {
                    const u8* const host = device_memory.GetPointer<u8>(address);
                    if (host == nullptr) {
                        flush();
                        image_unmapped = true;
                        guest_unmapped += Page;
                        continue;
                    }
                    if (run_bytes != 0 && host == run_begin + run_bytes) {
                        run_bytes += Page;
                    } else {
                        flush();
                        run_begin = host;
                        run_bytes = Page;
                    }
                }
                flush();
                guest_total += image_all;
                guest_resident += (std::min)(image_in, image_all);
                if (!image_unmapped && image_all != 0 && image_in >= image_all) {
                    ++full_images;
                    full_host_bytes += image.host_bytes;
                    full_guest_bytes += image.guest_bytes;
                }
            }
            LOG_INFO(Render_Vulkan,
                     "Memory holders Q14d: guest ranges of GPU-written images unused 2 s: {} MiB "
                     "in RAM of {} MiB ({} MiB unmapped); {} images wholly in RAM hold {} MiB of "
                     "device memory (guest {} MiB){}",
                     guest_resident >> 20, guest_total >> 20, guest_unmapped >> 20, full_images,
                     full_host_bytes >> 20, full_guest_bytes >> 20,
                     walked >= WalkCap ? "; walk stopped at 2 GiB" : "");
            LOG_INFO(Render_Vulkan,
                     "Memory holders Q14c: GPU-written images unused 2 s {} MiB ({} MiB unused "
                     "10 s): downloadable {} MiB/{}, kept as read {} MiB/{}, no safe GPU copy {} "
                     "MiB/{}, unbacked or trimmed {} MiB/{}, multisampled {} MiB/{}, bad overlap "
                     "{} MiB/{}, unsorted {} MiB/{}; of them costly loads {} MiB, park-kept {} MiB",
                     idle_bytes >> 20, idle_10s_bytes >> 20, hold_bytes[1] >> 20, hold_count[1],
                     hold_bytes[2] >> 20, hold_count[2], hold_bytes[3] >> 20, hold_count[3],
                     hold_bytes[4] >> 20, hold_count[4], hold_bytes[5] >> 20, hold_count[5],
                     hold_bytes[6] >> 20, hold_count[6], hold_bytes[0] >> 20, hold_count[0],
                     costly_bytes >> 20, park_bytes >> 20);
        }
        const auto [downloads, download_pass_bytes] = critical_downloads;
        LOG_INFO(Render_Vulkan,
                 "Memory census: images {} MiB of critical {} MiB; by last use 2 s {} MiB, 2 to 10 "
                 "s {} MiB, older {} MiB; GPU-written {} MiB ({} MiB unused 2 s); critical passes "
                 "with GPU-written images: {} downloaded, {} MiB freed; sampled uncompressed MiB "
                 "by guest format:{}",
                 texture_total_bytes >> 20, texture_critical_bytes >> 20,
                 by_last_use[0] >> 20, by_last_use[1] >> 20, by_last_use[2] >> 20,
                 gpu_written >> 20, gpu_written_idle >> 20, downloads,
                 download_pass_bytes >> 20, top);
    }
    LOG_INFO(Render_Vulkan,
             "Memory census: buffers={} MiB/{} largest={} MiB staging={} MiB/{} "
             "download={} MiB/{} mesh_arenas={} MiB/{} driver_pipeline_cache={} MiB "
             "deleted={} MiB/{}",
             buffer_stats.total_bytes >> 20, buffer_stats.count, buffer_stats.largest_bytes >> 20,
             staging_bytes >> 20, staging_buffers, download_totals.bytes >> 20,
             download_totals.buffers, mesh_arena_bytes >> 20, mesh_arenas.size(),
             cached_pipeline_cache_bytes >> 20, buffer_stats.deleted_bytes >> 20,
             buffer_stats.deleted_count);
    const auto device_totals = device.GetDeviceMemoryCensusTotals();
    LOG_INFO(Render_Vulkan,
             "Memory census: device heap_usage={} MiB vma_blocks={} MiB/{} "
             "vma_allocations={} MiB/{}",
             device_totals.heap_usage >> 20, device_totals.block_bytes >> 20,
             device_totals.block_count, device_totals.allocation_bytes >> 20,
             device_totals.allocation_count);
    const auto kgsl_before_pools = Common::GetProcessKgslBytes();
    const auto descriptor_stats =
        descriptor_pool.Collect(scheduler.GetMasterSemaphore().KnownGpuTick());
    if (const auto kgsl_after_pools = Common::GetProcessKgslBytes();
        kgsl_before_pools && kgsl_after_pools &&
        descriptor_stats.pools_destroyed > pools_destroyed_seen) {
        pool_destroyed_bytes +=
            *kgsl_before_pools > *kgsl_after_pools ? *kgsl_before_pools - *kgsl_after_pools : 0;
        pool_destroyed_measured += descriptor_stats.pools_destroyed - pools_destroyed_seen;
    }
    pools_destroyed_seen = descriptor_stats.pools_destroyed;
    const auto objects = vk::ReadObjectCensusTotals();
    LOG_INFO(Render_Vulkan,
             "Memory census: objects pipelines={} shader_modules={} command_pools={} "
             "command_buffers={} descriptor_pools={} descriptor_sets={}/{} query_pools={} "
             "queries={} descriptor_sets_freed={} pending={} pools_with_room={} "
             "draws_skipped_for_descriptor_sets={} descriptor_allocations_failed={} "
             "pools_destroyed={}",
             objects.pipelines, objects.shader_modules, objects.command_pools,
             objects.command_buffers, objects.descriptor_pools, objects.descriptor_sets,
             objects.descriptor_set_capacity, objects.query_pools, objects.queries,
             objects.descriptor_sets_freed, descriptor_stats.sets_pending,
             descriptor_stats.pools_with_room, scheduler.DrawsSkippedForDescriptorSets(),
             descriptor_stats.allocations_failed, descriptor_stats.pools_destroyed);
    // DUF-162 B: compare sets the pools hold against sets pipelines actually commit.
    LOG_INFO(Render_Vulkan,
             "Descriptor set use: pools={} sets in pools {}/{} ({:.1f} per pool); allocators={} "
             "reserve {} sets ({:.1f} each) and committed {} ({:.1f} each); first chunk {}",
             descriptor_stats.pools, descriptor_stats.sets_in_use, descriptor_stats.sets_capacity,
             descriptor_stats.pools != 0
                 ? static_cast<double>(descriptor_stats.sets_in_use) / descriptor_stats.pools
                 : 0.0,
             descriptor_stats.allocators, descriptor_stats.sets_reserved,
             descriptor_stats.allocators != 0
                 ? static_cast<double>(descriptor_stats.sets_reserved) / descriptor_stats.allocators
                 : 0.0,
             descriptor_stats.sets_touched,
             descriptor_stats.allocators != 0
                 ? static_cast<double>(descriptor_stats.sets_touched) / descriptor_stats.allocators
                 : 0.0,
             descriptor_stats.first_chunk != 0 ? std::to_string(descriptor_stats.first_chunk)
                                               : std::string{"off (16)"});
    if (DescriptorAllocator::IdleTrimSeconds() != 0) {
        LOG_INFO(Render_Vulkan,
                 "Descriptor idle trim: allocators {}, sets returned {}, re-allocated {} (since "
                 "start; DUFOLIUM_TEST_DESCRIPTOR_IDLE_TRIM_S)",
                 descriptor_stats.trim_allocators, descriptor_stats.trim_sets,
                 descriptor_stats.trim_reallocated);
    }
    if (descriptor_stats.small_pools_made != 0) {
        // Use counter for DUFOLIUM_TEST_DESCRIPTOR_POOL_SETS (never logged when off).
        LOG_INFO(Render_Vulkan,
                 "Descriptor pool sets: small pools made {} (since start), banks={}, pools={}, "
                 "sets in pools {}/{} (DUFOLIUM_TEST_DESCRIPTOR_POOL_SETS)",
                 descriptor_stats.small_pools_made, descriptor_stats.banks, descriptor_stats.pools,
                 descriptor_stats.sets_in_use, descriptor_stats.sets_capacity);
    }
    LogProcessMappings();
    const auto allocation_totals = ReadAllocationCensusTotals(12);
    for (const auto& site : allocation_totals.sites) {
        std::string_view file_name = site.file_name;
        if (const size_t slash = file_name.find_last_of("/\\"); slash != std::string_view::npos) {
            file_name.remove_prefix(slash + 1);
        }
        LOG_INFO(Render_Vulkan, "Memory census: allocations at {}:{} = {} MiB/{}", file_name,
                 site.line, site.bytes >> 20, site.allocations);
    }
    LOG_INFO(Render_Vulkan, "Memory census: allocations total={} MiB/{} unknown={} MiB/{} sites={}",
             allocation_totals.total_bytes >> 20, allocation_totals.total_allocations,
             allocation_totals.unknown_bytes >> 20, allocation_totals.unknown_allocations,
             allocation_totals.registered_sites);
    if (Common::MemoryHoldersMeter::Enabled()) [[unlikely]] {
        EmitImageAllocationGap(textures, texture_total_bytes, texture_sentenced_bytes);
        // Q7: the 1-sample resolve copies kept per MSAA image until the image dies. Stale ones
        // stay bound to their cached framebuffer, so they are counted, not freed.
        TextureCacheRuntime::ResolveShadowCensus shadows{};
        {
            std::scoped_lock lock{texture_cache.mutex};
            shadows = texture_cache_runtime.GetResolveShadowCensus();
        }
        LOG_INFO(Render_Vulkan,
                 "Memory holders Q7: MSAA resolve shadows {} live, {} MiB; stale {} ({} MiB); "
                 "waiting for the GPU {} ({} MiB)",
                 shadows.live, shadows.live_bytes >> 20, shadows.stale, shadows.stale_bytes >> 20,
                 shadows.pending, shadows.pending_bytes >> 20);
    }
    if (const auto kgsl = Common::GetProcessKgslBytes()) {
        const u64 untracked =
            *kgsl > allocation_totals.total_bytes ? *kgsl - allocation_totals.total_bytes : 0;
        // Turnip reports no memory per object, so each class is its live count times the kgsl
        // its destroys freed so far ("unmeasured" before one); what is left is the residual.
        const u64 staging_all = staging_bytes + download_totals.bytes;
        const u64 counted_allocations =
            texture_total_bytes + buffer_stats.total_bytes + staging_all;
        const u64 other_allocations = allocation_totals.total_bytes > counted_allocations
                                          ? allocation_totals.total_bytes - counted_allocations
                                          : 0;
        const u64 library_count = pipeline_cache.LibraryCount();
        const u64 pipeline_count =
            objects.pipelines > library_count ? objects.pipelines - library_count : 0;
        u64 classes_bytes = counted_allocations + other_allocations;
        const auto object_class = [&classes_bytes](u64 count, std::optional<u64> each) {
            if (!each) {
                return fmt::format("{} unmeasured", count);
            }
            classes_bytes += count * *each;
            return fmt::format("{} MiB ({} x {} KiB)", (count * *each) >> 20, count, *each >> 10);
        };
        const std::string pipelines_split =
            object_class(pipeline_count, Common::MemoryHoldersMeter::Enabled()
                                             ? pipeline_cache.MeasuredPipelineBytes()
                                             : std::nullopt);
        const std::string libraries_split =
            object_class(library_count, std::nullopt);
        const std::optional<u64> pool_each =
            pool_destroyed_measured != 0
                ? std::optional<u64>{pool_destroyed_bytes / pool_destroyed_measured}
                : std::nullopt;
        const std::string pools_split = object_class(objects.descriptor_pools, pool_each);
        const u64 residual = *kgsl > classes_bytes ? *kgsl - classes_bytes : 0;
        LOG_INFO(Render_Vulkan,
                 "Memory census: kgsl {} MiB, untracked {} MiB (kgsl minus census allocations), "
                 "pipelines={} descriptor_pools={} shader_modules={}; bytes: images {} MiB, "
                 "buffers {} MiB, staging {} MiB, other allocations {} MiB, pipelines {}, "
                 "libraries {}, descriptor pools {}, shader modules {} in host memory, residual "
                 "{} MiB",
                 *kgsl >> 20, untracked >> 20, objects.pipelines, objects.descriptor_pools,
                 objects.shader_modules, texture_total_bytes >> 20, buffer_stats.total_bytes >> 20,
                 staging_all >> 20, other_allocations >> 20, pipelines_split, libraries_split,
                 pools_split, objects.shader_modules, residual >> 20);
        if (Common::MemoryHoldersMeter::Enabled()) [[unlikely]] {
            EmitDriverObjectCosts(objects, library_count, residual);
            EmitDriverWork(device_totals, *kgsl, allocation_totals.total_bytes);
            // Q14: the unused block space by memory type and pool (dedicated allocations count
            // as blocks with no unused space; the pools of our own are inside their type's row).
            LOG_INFO(Render_Vulkan, "Memory holders Q14: VMA unused space: {}",
                     device.DescribeVmaUnusedSpace());
        }
    } else {
        static bool kgsl_unreadable_logged = false;
        if (!kgsl_unreadable_logged) {
            kgsl_unreadable_logged = true;
            LOG_INFO(Render_Vulkan, "Memory census: kgsl unreadable from the app");
        }
    }
    // Meter Q14b (DUFOLIUM_TEST_VMA_SLACK_PINS=<MiB>, log only): what holds the VMA blocks with
    // slack, when the unused block space first reaches the threshold, on each 128 MiB rise above
    // it, and once when it drains below half of it; 8 lines at most.
    if (const u64 threshold = Vulkan::VmaSlackPinsThresholdBytes(); threshold != 0) [[unlikely]] {
        const u64 unused = Vulkan::VmaUnusedBlockBytes(device.GetAllocator());
        const char* reason = nullptr;
        if (slack_pins_lines < 8) {
            if (unused >= threshold &&
                (!slack_pins_above || unused >= slack_pins_last_unused + (u64{128} << 20))) {
                reason = slack_pins_above ? "rose 128 MiB more" : "reached the threshold";
            } else if (slack_pins_above && unused < threshold / 2) {
                reason = "drained below half the threshold";
            }
        }
        if (reason != nullptr) {
            ++slack_pins_lines;
            slack_pins_last_unused = unused;
            slack_pins_above = unused >= threshold;
            LOG_INFO(Render_Vulkan, "Memory holders Q14b ({}, {}): VMA unused {} MiB; {}", trigger,
                     reason, unused >> 20, Vulkan::DescribeVmaSlackPins(device.GetAllocator()));
        }
    }
    EmitGeometryCensus(now);
    for (size_t i = 0; i < std::min<size_t>(8, largest.size()); ++i) {
        const auto& image = largest[i];
        LOG_INFO(Render_Vulkan,
                 "Memory census: largest image {} host={} MiB guest_format={} host_format={} "
                 "{}x{} layers={} mips={}",
                 i + 1, image.host_bytes >> 20, image.guest_format, image.host_format,
                 image.width, image.height, image.layers, image.levels);
    }
}

void RasterizerVulkan::NoteGeometryCensus(const GraphicsPipeline& pipeline, bool is_indexed,
                                          bool is_indirect, bool mesh_emulated, u64 vertices) {
    const auto& hashes = pipeline.ShaderHashes();
    const bool uses_tessellation = hashes[2] != 0 || hashes[3] != 0;
    const bool uses_geometry = hashes[4] != 0;
    const bool has_fragment = hashes[5] != 0;
    const u64 hash = pipeline.CensusHash();

    GeometryPipelineCensus& per_pipeline = geometry_pipeline_census[hash];
    per_pipeline.hash = hash;
    per_pipeline.draws += 1;
    per_pipeline.vertices += vertices;
    per_pipeline.tessellation = per_pipeline.tessellation || uses_tessellation;
    per_pipeline.geometry = per_pipeline.geometry || uses_geometry;
    per_pipeline.fragment = per_pipeline.fragment || has_fragment;
    per_pipeline.mesh_emulation = per_pipeline.mesh_emulation || mesh_emulated;

    if (mesh_emulated) {
        geometry_census.mesh_emulated_draws += 1;
        geometry_census.mesh_emulated_vertices += vertices;
    } else if (is_indirect) {
        geometry_census.indirect_draws += 1;
        geometry_census.indirect_vertices += vertices;
    } else if (is_indexed) {
        geometry_census.indexed_draws += 1;
        geometry_census.indexed_vertices += vertices;
    } else {
        geometry_census.non_indexed_draws += 1;
        geometry_census.non_indexed_vertices += vertices;
    }
    if (uses_tessellation) {
        geometry_census.tessellation_draws += 1;
    }
    if (uses_geometry) {
        geometry_census.geometry_draws += 1;
    }

    static const bool depth_trace = std::getenv("DUFOLIUM_DEPTH_TRACE") != nullptr;
    if (!depth_trace) {
        return;
    }
    const auto& regs = maxwell3d->regs;
    const u32 zeta_width = regs.zeta_size.width;
    const u32 zeta_height = regs.zeta_size.height;
    if (zeta_width >= 4096 || zeta_height >= 4096) {
        const GPUVAddr zeta = regs.zeta.Address();
        u64 key = hash;
        key ^= zeta + 0x9e3779b97f4a7c15ULL + (key << 6) + (key >> 2);
        key ^= static_cast<u64>(zeta_width) + 0x9e3779b97f4a7c15ULL + (key << 6) + (key >> 2);
        key ^= static_cast<u64>(zeta_height) + 0x9e3779b97f4a7c15ULL + (key << 6) + (key >> 2);
        LargeDepthCensus& item = large_depth_census[key];
        item.hash = hash;
        item.zeta = zeta;
        item.width = zeta_width;
        item.height = zeta_height;
        item.draws += 1;
        item.vertices += vertices;
    }
}

void RasterizerVulkan::EmitGeometryCensus(std::chrono::steady_clock::time_point now) {
    if (geometry_census_window_start.time_since_epoch().count() == 0) {
        geometry_census_window_start = now - std::chrono::seconds{10};
    }
    const double elapsed =
        std::max(std::chrono::duration<double>(now - geometry_census_window_start).count(), 0.001);

    const u64 total_vertices = geometry_census.non_indexed_vertices + geometry_census.indexed_vertices +
                               geometry_census.indirect_vertices + geometry_census.mesh_emulated_vertices;
    LOG_INFO(Render_Vulkan,
             "Geometry census: elapsed={:.2f}s draws non_indexed={} indexed={} indirect={} "
             "mesh_emulated={} tessellation={} geometry={} vertices={}",
             elapsed, geometry_census.non_indexed_draws, geometry_census.indexed_draws,
             geometry_census.indirect_draws, geometry_census.mesh_emulated_draws,
             geometry_census.tessellation_draws, geometry_census.geometry_draws, total_vertices);

    std::vector<GeometryPipelineCensus> top;
    top.reserve(geometry_pipeline_census.size());
    for (const auto& [_, census] : geometry_pipeline_census) {
        top.push_back(census);
    }
    std::sort(top.begin(), top.end(), [](const GeometryPipelineCensus& a, const GeometryPipelineCensus& b) {
        return a.vertices > b.vertices;
    });
    const size_t limit = std::min<size_t>(8, top.size());
    for (size_t i = 0; i < limit; ++i) {
        const auto& item = top[i];
        std::string stages = "V";
        if (item.tessellation) {
            stages += "|T";
        }
        if (item.geometry) {
            stages += "|G";
        }
        if (item.fragment) {
            stages += "|F";
        }
        if (item.mesh_emulation) {
            stages += "|MESH-EMU";
        }
        const double vertices_per_second = static_cast<double>(item.vertices) / elapsed;
        const double vertices_per_draw =
            item.draws == 0 ? 0.0 : static_cast<double>(item.vertices) / static_cast<double>(item.draws);
        LOG_INFO(Render_Vulkan,
                 "Geometry census: top_pipeline[{}] hash={:#016x} stages={} draws={} "
                 "vertices_per_s={:.2f} vertices_per_draw={:.2f}",
                 i + 1, item.hash, stages, item.draws, vertices_per_second, vertices_per_draw);
    }

    std::vector<LargeDepthCensus> large_depth;
    large_depth.reserve(large_depth_census.size());
    for (const auto& [_, census] : large_depth_census) {
        large_depth.push_back(census);
    }
    std::sort(large_depth.begin(), large_depth.end(), [](const LargeDepthCensus& a, const LargeDepthCensus& b) {
        return a.vertices > b.vertices;
    });
    const size_t large_depth_limit = std::min<size_t>(8, large_depth.size());
    for (size_t i = 0; i < large_depth_limit; ++i) {
        const auto& item = large_depth[i];
        const double vertices_per_second = static_cast<double>(item.vertices) / elapsed;
        LOG_INFO(Render_Vulkan, "Large depth: hash={:#016x} zeta={:#x} {}x{} draws={} vertices_per_s={:.2f}",
                 item.hash, item.zeta, item.width, item.height, item.draws, vertices_per_second);
    }

    geometry_census = {};
    geometry_pipeline_census.clear();
    large_depth_census.clear();
    geometry_census_window_start = now;
}

void RasterizerVulkan::TickFrame() {
    if (BindlessFallbackMeterOn()) [[unlikely]] {
        TickBindlessFallbackMeter();
    }
    if (TestGpuBurn::TargetUs() != 0) [[unlikely]] {
        // Never destroyed: a static destructor would run after the device is gone (test only).
        static auto* const gpu_burn = new TestGpuBurn::Burner(device, memory_allocator, scheduler);
        gpu_burn->Tick();
    }
    if (IndirectDiag::Enabled()) [[unlikely]] {
        indirect_readback.TickFrame(scheduler); // DIAG-1
    }
    if (ParityTrace::Get().Enabled()) [[unlikely]] {
        ParityTrace::Get().TickFrame(); // DIAG-4
    }
    // PERF-16: the draw profile's frame sampling and its late, unwaited read-back.
    draw_profile.TickFrame();
    draw_profile.Collect([this](u64 tick) { return scheduler.IsFree(tick); });
    if (VideoCore::Nx2Debug::HasRequests()) {
        if (auto capture = VideoCore::Nx2Debug::TakeCapture()) {
            frame_dump.Arm(std::move(capture->directory), capture->sampled, capture->buffers,
                           capture->id);
        }
        if (const auto change = VideoCore::Nx2Debug::TakeRejectChange()) {
            pipeline_cache.RefreshDebugRejections(change->unrejected);
            VideoCore::Nx2Debug::NoteRejectApplied(change->generation);
        }
        while (const auto read = VideoCore::Nx2Debug::TakeGpuRead()) {
            std::vector<Tegra::MemoryManager*> spaces;
            if (gpu_memory != nullptr) {
                spaces.push_back(gpu_memory);
            }
            {
                std::scoped_lock lock{config_mutex};
                for (const auto& [id, space] : address_spaces) {
                    if (space.gpu_memory != gpu_memory) {
                        spaces.push_back(space.gpu_memory);
                    }
                }
            }
            VideoCore::Nx2Debug::FinishGpuRead(read->id,
                                               ReadGpuMemory(spaces, read->gpu_address, read->size));
        }
    }
    if (fast_draw_on) {
        ReportFastDraws();
        VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::Frame);
    }
    if (VideoCommon::Nx2PassReplaySizing::g_on) [[unlikely]] {
        replay_sizer.OnFrame(VideoCommon::Nx2Profile::Now());
    }
    frame_dump.TickFrame();
    flash_watch.TickFrame();
    ++render_trace_frame;
    WriteFrameCounter(render_trace_frame);
    render_trace_draws = 0;
    render_trace_clears = 0;
    if (Common::FrameTraceSwitch::Enabled()) {
        CollectIndirectTrace();
        const auto now = std::chrono::steady_clock::now();
        if (trace_cpu_rate.Ready(now)) {
            auto snapshot = Common::CpuFrameTrace::ReadSnapshot();
            if (trace_cpu_snapshot && trace_frame > trace_cpu_frame) {
                const u64 frames = trace_frame - trace_cpu_frame;
                std::string roles;
                for (size_t i = 0; i < Common::CpuFrameTrace::RoleCount; ++i) {
                    const auto name = Common::CpuFrameTrace::RoleNames[i];
                    const auto delta = Common::CpuFrameTrace::CpuTimeDelta(
                        trace_cpu_snapshot->threads[i], snapshot.threads[i]);
                    if (delta) {
                        const double cpu_ms = static_cast<double>(*delta) / 1e6;
                        roles += fmt::format(" {}_cpu_ms={:.3f} {}_cpu_ms_per_frame={:.3f}",
                                             name, cpu_ms, name, cpu_ms / frames);
                    } else {
                        roles += fmt::format(" {}={}", name,
                                             snapshot.threads[i].active ? "unavailable" : "inactive");
                    }
                }
                LOG_INFO(Render_Vulkan,
                         "TRACE cpu through_frame={} frames={} window_wall_ms={:.3f}{}",
                         trace_frame, frames,
                         std::chrono::duration<double, std::milli>(
                             snapshot.wall_time - trace_cpu_snapshot->wall_time).count(),
                         roles);
            }
            trace_cpu_snapshot = std::move(snapshot);
            trace_cpu_frame = trace_frame;
        }
        ++trace_window_frames;
        if (trace_sample_frame) {
            LOG_INFO(Render_Vulkan,
                     "TRACE draws through_frame={} frames={} attempts={} skipped={} indirect={} "
                     "zero_direct={} capture_dropped={} attempts_per_frame={:.1f} "
                     "zero_direct_per_frame={:.1f} (totals since previous line)",
                     trace_frame, trace_window_frames, trace_draws, trace_skipped, trace_indirect,
                     trace_zero_direct, trace_capture_dropped,
                     static_cast<double>(trace_draws) / trace_window_frames,
                     static_cast<double>(trace_zero_direct) / trace_window_frames);
            trace_draws = trace_skipped = trace_indirect = trace_zero_direct = 0;
            trace_window_frames = 0;
            trace_capture_dropped = trace_failure_details = 0;
            trace_rate.next = now + std::chrono::seconds{1};
        }
        ++trace_frame;
        trace_captures = 0;
        trace_sample_frame = trace_frame < 4 || trace_rate.Ready(now);
    }
    ComputePipeline::TickUpscalerTrace();
    draw_counter = 0;
    pending_native_work = false;
    last_present_time = std::chrono::steady_clock::now(); // DUFOLIUM_LOW_ROOM_ARENA_WAIT
    pipeline_cache.TickFrame();
    descriptor_pool.TickFrame();
    guest_descriptor_queue.TickFrame(scheduler);
    compute_pass_descriptor_queue.TickFrame(scheduler);
    descriptor_buffer_ring.TickFrame();
    fence_manager.TickFrame();
    staging_pool.TickFrame();
    u64 texture_total_after_tick{};
    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.TickFrame();
        texture_total_after_tick = texture_cache.GetTotalUsedMemory();
    }
    {
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.TickFrame();
    }
    const auto now = std::chrono::steady_clock::now();
    const u64 current_step = texture_total_after_tick >> 28;
    const bool step_triggered = current_step > logged_texture_census_step;
    if (step_triggered) {
        logged_texture_census_step = current_step;
    }
    bool periodic_triggered = false;
    if (next_memory_census_at.time_since_epoch().count() == 0) {
        next_memory_census_at = now + std::chrono::seconds{10};
    } else if (now >= next_memory_census_at) {
        periodic_triggered = true;
        while (next_memory_census_at <= now) {
            next_memory_census_at += std::chrono::seconds{10};
        }
    }
    if (periodic_triggered || step_triggered) {
        EmitMemoryCensus(step_triggered ? "texture_256mib" : "periodic_10s");
    }
}

bool RasterizerVulkan::AccelerateConditionalRendering() {
    if (VideoCommon::Nx2PassReplaySizing::g_on) [[unlikely]] {
        replay_sizer.OnOther();
    }
    // DUFOLIUM_DEFER_WFI_QUERY_SYNC: conditional rendering reads query values the copies write.
    scheduler.ForceDeferredQuerySync(Scheduler::DeferredSyncForce::Conditional);
    gpu_memory->FlushCaching();
    return query_cache.AccelerateHostConditionalRendering();
}

bool RasterizerVulkan::HasDrawTransformFeedback() {
    return device.IsTransformFeedbackDrawSupported();
}

bool RasterizerVulkan::AccelerateSurfaceCopy(const Tegra::Engines::Fermi2D::Surface& src,
                                             const Tegra::Engines::Fermi2D::Surface& dst,
                                             const Tegra::Engines::Fermi2D::Config& copy_config) {
    std::scoped_lock lock{texture_cache.mutex};
    return texture_cache.BlitImage(dst, src, copy_config);
}

bool RasterizerVulkan::UsesNvidiaDlss() const {
    return texture_cache_runtime.UsesNvidiaDlss();
}

bool RasterizerVulkan::SupportsGameDlssNetwork() const {
    // Compute pipelines are created 32 threads wide where the device can be told to.
    return device.IsGuestWarpSizeSupported(VK_SHADER_STAGE_COMPUTE_BIT);
}

std::optional<VideoCore::GameDlssProbe> RasterizerVulkan::ProbeGameDlssOutput(
    const Tegra::Engines::Fermi2D::Surface& src, const Tegra::Engines::Fermi2D::Surface& dst) {
    std::scoped_lock lock{texture_cache.mutex};
    return texture_cache.ProbeGameDlssOutput(dst, src);
}

bool RasterizerVulkan::AccelerateTemporalUpscale(
    const Tegra::Engines::Fermi2D::Surface& src, const Tegra::Engines::Fermi2D::Surface& dst,
    const Tegra::Engines::Fermi2D::Surface& motion_vectors, const Tegra::Texture::TICEntry* depth,
    std::array<f32, 2> jitter, std::array<f32, 2> motion_scale, bool use_history) {
    std::scoped_lock lock{texture_cache.mutex};
    return texture_cache.TemporalUpscale(dst, src, motion_vectors, depth, jitter, motion_scale,
                                          use_history);
}

Tegra::Engines::AccelerateDMAInterface& RasterizerVulkan::AccessAccelerateDMA() {
    return accelerate_dma;
}

namespace {
void TraceInlineWrite(Tegra::MemoryManager& gpu_memory, GPUVAddr address,
                      std::optional<DAddr> cpu_addr, size_t copy_size,
                      std::span<const u8> memory) {
    u32 first_word{};
    if (memory.size() >= sizeof(first_word)) std::memcpy(&first_word, memory.data(), sizeof(first_word));
    VideoCommon::TraceNativeQuery(11, gpu_memory.GetID(), address, cpu_addr.value_or(0),
        0, first_word, static_cast<u32>(copy_size));
    static const GPUVAddr watch = [] {
        const char* value = std::getenv("DUFOLIUM_SEM_WATCH");
        return value ? GPUVAddr{std::strtoull(value, nullptr, 16)} : GPUVAddr{};
    }();
    if (watch != 0 && address < watch + 16 && address + copy_size > watch) {
        LOG_INFO(Render_Vulkan, "Semaphore watch: inline write {:#x} size {} first word {:#x}",
                 address, copy_size, first_word);
    }
}
} // Anonymous namespace

void RasterizerVulkan::AccelerateInlineToMemory(GPUVAddr address, size_t copy_size,
                                                std::span<const u8> memory) {
    auto cpu_addr = gpu_memory->GpuToCpuAddress(address);
    if (gpu_memory->UsesNativeTiling()) {
        TraceInlineWrite(*gpu_memory, address, cpu_addr, copy_size, memory);
    }
    if (!cpu_addr) [[unlikely]] {
        gpu_memory->WriteBlock(address, memory.data(), copy_size);
        return;
    }
    gpu_memory->WriteBlockUnsafe(address, memory.data(), copy_size);
    // DUFOLIUM_INLINE_DEFER=0: invalidate every cache at once (for comparisons).
    static const bool defer = [] {
        const char* value = std::getenv("DUFOLIUM_INLINE_DEFER");
        return value == nullptr || value[0] != '0';
    }();
    // One cache at a time: holding both while waiting for either (std::lock) waited longer, the
    // fencing thread and CPU write traps holding one of them most of the time.
    bool uploaded;
    {
        std::scoped_lock lock{buffer_cache.mutex};
        // Guest memory has the words now: a command list copy of the page no longer does.
        buffer_cache.Nx2NoteListHostWrite(*cpu_addr, copy_size);
        uploaded = buffer_cache.InlineMemory(*cpu_addr, copy_size, memory);
        if (!uploaded && !defer) {
            buffer_cache.WriteMemory(*cpu_addr, copy_size);
        }
    }
    // Pending query results must not land over the new words later: drop them now.
    query_cache.InvalidateRegion(*cpu_addr, copy_size);
    if (!uploaded && defer) {
        // Title 1 makes thousands of small inline writes between draws (~10% of the GPU
        // thread invalidating every cache for each). Guest memory is written; the buffer,
        // texture and shader caches see the merged ranges at the next FlushCaching, which runs
        // before anything of theirs is used. Writes into GPU-written buffer data were uploaded
        // in place above, as before.
        gpu_memory->AccumulateInvalidation(address, copy_size);
        return;
    }
    {
        std::scoped_lock lock{texture_cache.mutex};
        texture_cache.WriteMemory(*cpu_addr, copy_size, "RasterizerVulkan::AccelerateInlineToMemory");
    }
    pipeline_cache.InvalidateRegion(*cpu_addr, copy_size);
}

std::optional<FramebufferTextureInfo> RasterizerVulkan::AccelerateDisplay(
    const Tegra::FramebufferConfig& config, DAddr framebuffer_addr, u32 pixel_stride) {
    if (!framebuffer_addr) {
        return {};
    }
    std::scoped_lock lock{texture_cache.mutex};
    const auto [image_view, scaled] =
        texture_cache.TryFindFramebufferImageView(config, framebuffer_addr);
    static u32 display_trace_count{};
    static const bool frame_capture = std::getenv("DUFOLIUM_NATIVE_FRAME_CAPTURE") != nullptr;
    if (frame_capture && display_trace_count++ < 64) {
        LOG_INFO(HW_GPU, "Native display source: address={:#x}, offset={:#x}, dimensions={}x{}, stride={}, accelerated={}, mask={:#x}",
                 framebuffer_addr, config.offset, config.width, config.height, pixel_stride,
                 image_view != nullptr, config.layer_stack_mask);
    }
    if (!image_view) {
        return {};
    }
    if (frame_dump.Capturing()) {
        frame_dump.EndPass();
        frame_dump.CapturePresent(*image_view);
    }
    if (flash_watch.Enabled()) {
        flash_watch.NotePresent(*image_view);
    }

    query_cache.NotifySegment(false);

    const auto& resolution = Settings::values.resolution_info;

    FramebufferTextureInfo info{};
    info.image = image_view->ImageHandle();
    info.image_view = image_view->Handle(Shader::TextureType::Color2D);
    info.width = image_view->size.width;
    info.height = image_view->size.height;
    info.scaled_width = scaled ? resolution.ScaleUp(info.width) : info.width;
    info.scaled_height = scaled ? resolution.ScaleUp(info.height) : info.height;
    return info;
}

void RasterizerVulkan::LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                                         const VideoCore::DiskResourceLoadCallback& callback) {
    pipeline_cache.LoadDiskResources(title_id, stop_loading, callback);
}

void RasterizerVulkan::FlushWork() {
    // Switch 2 (native) titles take the desktop schedule too: a submission every 128 draws lets
    // the GPU run the frame while it is recorded. On the legacy Android schedule (512 draws)
    // a game on an Odin 3 waited ~30 ms per 46 ms frame on its fence with the GPU 30% busy.
    const bool android = !(gpu_memory->UsesNativeTiling() &&
                           Settings::values.android_native_flush.GetValue());
    const bool native = gpu_memory->UsesNativeTiling();
    u32 budget = SubmissionPolicy::DefaultNativeBudget;
    if (native && !android) {
        static const std::optional<u32> configured_budget = []() -> std::optional<u32> {
            if (const char* value = std::getenv("DUFOLIUM_FLUSH_DRAWS")) {
                if (const auto parsed = SubmissionPolicy::ParseBudget(value)) {
                    return parsed;
                }
                LOG_WARNING(Render_Vulkan,
                            "Invalid DUFOLIUM_FLUSH_DRAWS; expected an integer from 1 to {}",
                            (std::numeric_limits<u32>::max)());
            }
            return std::nullopt;
        }();
        budget = configured_budget.value_or(SubmissionPolicy::DefaultNativeBudget);
    }
    u32 legacy_budget = 4096;
    if (!native && !android) {
        static const u32 forced_draws = [] {
            const char* value = std::getenv("DUFOLIUM_FLUSH_DRAWS");
            return value != nullptr
                       ? static_cast<u32>(std::max(32L, std::strtol(value, nullptr, 10)) & ~31L)
                       : 0U;
        }();
        legacy_budget = forced_draws != 0 ? forced_draws : (device.IsMoltenVK() ? 128U : 4096U);
    }
    auto action = SubmissionPolicy::Advance(draw_counter, native, android, budget, legacy_budget);
    // DUFOLIUM_PERF_IDLE_SUBMIT=1: see
    // Scheduler::IdleGpuAwaitsWork. Off by default. =2: also inside a render pass, from
    // IdleSubmitMinDraws draws since the last submission: the GPU gap meter (B172) found the GPU
    // idle 3.8-5.2 ms a frame before submissions, mostly while the back was still recording a
    // batch that the draw budget (128) would submit later; the budget's own submissions end the
    // pass the same way.
    // DUFOLIUM_PERF_IDLE_SUBMIT_MIN_DRAWS=<n> (default 8): draws since the last submission.
    static const u32 IdleSubmitMinDraws = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_IDLE_SUBMIT_MIN_DRAWS");
        return value != nullptr ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 8U;
    }();
    static u64 idle_submits_in_pass{};
    static u64 idle_submits_outside{};
    static const int idle_submit = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_IDLE_SUBMIT");
        const int mode = value != nullptr && (value[0] == '1' || value[0] == '2') ? value[0] - '0'
                                                                                  : 0;
        LOG_INFO(Render_Vulkan, "Idle GPU submit (DUFOLIUM_PERF_IDLE_SUBMIT): {}",
                 mode == 0 ? "off" : (mode == 1 ? "outside render passes" : "also inside passes"));
        return mode;
    }();
    if (idle_submit != 0 && action != SubmissionPolicy::Action::Flush && native &&
        (idle_submit == 1 || draw_counter >= IdleSubmitMinDraws) &&
        scheduler.IdleGpuAwaitsWork(idle_submit == 2)) {
        ++(scheduler.IsRenderPassActive() ? idle_submits_in_pass : idle_submits_outside);
        draw_counter = 0;
        action = SubmissionPolicy::Action::Flush;
    }
    // The schedule in effect, once, and what it did every 10 s (to tell a DUFOLIUM_FLUSH_DRAWS
    // arm acted).
    // DUFOLIUM_LOW_ROOM_BUFFER_RELEASE=0 turns this off (default on). A buffer the cache deleted
    // (joined into a larger one) is destroyed once per present, so a scene load that stays in one
    // frame for seconds keeps every one of them. After a low-room wait below, those the GPU is
    // done with are destroyed here, between draws. Off while a frame dump captures.
    static const bool low_room_buffer_release = [] {
        const char* const value = std::getenv("DUFOLIUM_LOW_ROOM_BUFFER_RELEASE");
        const bool wanted = value == nullptr || value[0] != '0';
        LOG_INFO(Render_Vulkan,
                 "Deleted buffers are destroyed after a low-room wait inside a frame: {}",
                 !wanted ? "off (DUFOLIUM_LOW_ROOM_BUFFER_RELEASE=0)"
                 : value == nullptr ? "on (default; DUFOLIUM_LOW_ROOM_BUFFER_RELEASE=0 turns it off)"
                                    : "on (DUFOLIUM_LOW_ROOM_BUFFER_RELEASE)");
        return wanted;
    }();
    static bool schedule_logged = false;
    if (!schedule_logged) {
        schedule_logged = true;
        LOG_INFO(Render_Vulkan, "Draw flush schedule: {} budget {} draws (legacy {})",
                 native && !android ? "native" : (android ? "android" : "legacy"), budget,
                 legacy_budget);
    }
    static u64 flush_counts[3]{};
    static auto flush_log = std::chrono::steady_clock::now();
    ++flush_counts[static_cast<size_t>(action)];
    // The 10 s line's clock is read once in 1024 calls (this runs at every draw).
    static u32 flush_calls{};
    if ((++flush_calls & 0x3ff) != 0) {
    } else if (const auto now = std::chrono::steady_clock::now();
               now - flush_log >= std::chrono::seconds{10}) {
        flush_log = now;
        LOG_INFO(Render_Vulkan,
                 "Draw flush schedule in 10 s: {} draws, {} dispatches, {} flushes (budget {}); "
                 "idle GPU submits {} inside a render pass, {} outside",
                 flush_counts[0] + flush_counts[1] + flush_counts[2], flush_counts[1],
                 flush_counts[2], budget, idle_submits_in_pass, idle_submits_outside);
        idle_submits_in_pass = idle_submits_outside = 0;
        flush_counts[0] = flush_counts[1] = flush_counts[2] = 0;
    }
    switch (action) {
    case SubmissionPolicy::Action::None:
        break;
    case SubmissionPolicy::Action::Dispatch:
        scheduler.DispatchWork();
        break;
    case SubmissionPolicy::Action::Flush:
        scheduler.Flush();
        pending_native_work = false;
        break;
    }
    // DUFOLIUM_TEST_STAGING_INFLIGHT_MIB: the uploads recorded since the last submission passed
    // the batch size: submit them here, between draws, so their staging can retire on its own.
    if (staging_pool.InflightBatchFlushWanted()) [[unlikely]] {
        staging_pool.ClearInflightBatchFlush();
        if (action != SubmissionPolicy::Action::Flush) {
            scheduler.Flush();
            pending_native_work = false;
        }
    }
    // DUFOLIUM_LOW_ROOM_SWEEP_AT_CREATE: a sweep at image creation dropped images in a frame that
    // does not present. Their memory goes back only once the GPU ran every command recorded so
    // far: submit and wait here, between draws, where the draw budget submits too.
    // DUFOLIUM_LOW_ROOM_ARENA_WAIT: the same wait lets mesh arenas of finished submissions be
    // reused instead of new ones being made (AcquireMeshArena).
    // DUFOLIUM_FREE_ROOM_FLOOR: a buffer of 16 MiB or more was made with free memory under the
    // floor (BufferCache::CreateBuffer). The image sweep runs here, with or without a present,
    // and the wait below gives its images and the deleted buffers back.
    // The wait is skipped when the sweep found no images and no deleted buffers wait for it.
    // A staging buffer (StagingBufferPool) sets the same mark, with the same skip.
    bool buffer_room = false;
    const bool staging_large = staging_pool.LargeCreateLowRoomWanted();
    if (buffer_cache.LargeCreateLowRoomWanted() || staging_large) [[unlikely]] {
        u64 buffer_bytes = buffer_cache.LargeCreateLowRoomWanted()
                               ? buffer_cache.TakeLargeCreateLowRoom()
                               : 0;
        if (staging_pool.LargeCreateLowRoomWanted()) {
            buffer_bytes = (std::max)(buffer_bytes, staging_pool.TakeLargeCreateLowRoom());
        }
        bool swept = false;
        {
            std::scoped_lock lock{texture_cache.mutex};
            swept = texture_cache.SweepForLargeAllocation(buffer_bytes);
        }
        u64 sentenced = 0;
        if (low_room_buffer_release) {
            std::scoped_lock lock{buffer_cache.mutex};
            sentenced = buffer_cache.SentencedBufferBytes();
        }
        buffer_room = swept || sentenced != 0;
    }
    const bool image_release = texture_cache.LowRoomReleaseWanted();
    const bool arena_wait = mesh_arena_wait_wanted.load(std::memory_order_relaxed);
    // DUFOLIUM_LOW_ROOM_STAGING_WAIT: and finished staging buffers (CreateStagingBuffer).
    const bool staging_wait = staging_pool.LowRoomWaitWanted();
    if (image_release || arena_wait || staging_wait || buffer_room) [[unlikely]] {
        const auto wait_start = std::chrono::steady_clock::now();
        scheduler.Finish();
        pending_native_work = false;
        const u64 waited_ms = static_cast<u64>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - wait_start)
                .count());
        if (arena_wait) {
            mesh_arena_wait_wanted.store(false, std::memory_order_relaxed);
            u64 arena_bytes = 0;
            for (const MeshArena& arena : mesh_arenas) {
                arena_bytes += arena.size;
            }
            LOG_INFO(Render_Vulkan,
                     "Low room at a new mesh arena: {} MiB available (room line {} MiB), no "
                     "frame presented for {} ms; waited {} ms for the GPU so finished arenas "
                     "are reused; {} arenas hold {} MiB, none destroyed; wait {} of this run",
                     mesh_arena_wait_room >> 20, VideoCommon::HostRoomLine() >> 20,
                     mesh_arena_wait_stall_ms, waited_ms, mesh_arenas.size(), arena_bytes >> 20,
                     ++mesh_arena_waits);
        }
        if (staging_wait) {
            const StagingBufferPool::LowRoomWait wait = staging_pool.TakeLowRoomWait();
            LOG_INFO(Render_Vulkan,
                     "Low room at a new staging buffer: {} MiB available (room line {} MiB), "
                     "no frame presented for {} ms, a {} MiB buffer was made; waited {} ms "
                     "for the GPU so finished buffers are reused, none destroyed; wait {} of "
                     "this run",
                     wait.room_mib, VideoCommon::HostRoomLine() >> 20, wait.stalled_ms,
                     wait.buffer_mib, waited_ms, ++staging_low_room_waits);
        }
        if (image_release) {
            std::scoped_lock lock{texture_cache.mutex};
            texture_cache.ReleaseAfterLowRoomSweep(waited_ms);
        }
        if (low_room_buffer_release && !frame_dump.Capturing()) {
            // Handle-matched descriptor reuse ends first (the push-descriptor one and the bind
            // shadow ended with the wait: a new command buffer rebinds).
            descriptor_buffer_ring.InvalidateReuse();
            std::array<u64, 3> freed{};
            {
                std::scoped_lock lock{buffer_cache.mutex};
                freed = buffer_cache.ReleaseFinishedDeletedBuffers();
            }
            const std::optional<u64> room = Common::GetSystemCommitRoom();
            LOG_INFO(Render_Vulkan,
                     "Low room, deleted buffers: destroyed {} MiB ({} buffers) after waiting {} "
                     "ms for the GPU, {} MiB still wait; {} MiB available now; release {} of "
                     "this run",
                     freed[0] >> 20, freed[1], waited_ms, freed[2] >> 20,
                     room ? *room >> 20 : 0, ++low_room_buffer_releases);
        }
    }
    if (native && !android) {
        pending_native_work = true;
    }
}

AccelerateDMA::AccelerateDMA(BufferCache& buffer_cache_, TextureCache& texture_cache_,
                             Scheduler& scheduler_)
    : buffer_cache{buffer_cache_}, texture_cache{texture_cache_}, scheduler{scheduler_} {}

bool AccelerateDMA::BufferClear(GPUVAddr src_address, u64 amount, u32 value) {
    std::scoped_lock lock{buffer_cache.mutex};
    return buffer_cache.DMAClear(src_address, amount, value);
}

bool AccelerateDMA::BufferCopy(GPUVAddr src_address, GPUVAddr dest_address, u64 amount) {
    std::scoped_lock lock{buffer_cache.mutex};
    buffer_cache.Nx2CollectListCopies(true);
    const bool copied = buffer_cache.DMACopy(src_address, dest_address, amount);
    if (buffer_cache.Nx2CopyListPages(scheduler.CurrentTick())) {
        scheduler.Flush();
    }
    buffer_cache.Nx2CollectListCopies(false);
    return copied;
}

template <bool IS_IMAGE_UPLOAD>
bool AccelerateDMA::DmaBufferImageCopy(const Tegra::DMA::ImageCopy& copy_info,
                                       const Tegra::DMA::BufferOperand& buffer_operand,
                                       const Tegra::DMA::ImageOperand& image_operand) {
    std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
    const auto image_id = texture_cache.DmaImageId(image_operand, IS_IMAGE_UPLOAD);
    if (image_id == VideoCommon::NULL_IMAGE_ID) {
        return false;
    }
    const u32 buffer_size = static_cast<u32>(buffer_operand.pitch * buffer_operand.height);
    static constexpr auto sync_info = VideoCommon::ObtainBufferSynchronize::FullSynchronize;
    const auto post_op = IS_IMAGE_UPLOAD ? VideoCommon::ObtainBufferOperation::DoNothing
                                         : VideoCommon::ObtainBufferOperation::MarkAsWritten;
    const auto [buffer, offset] =
        buffer_cache.ObtainBuffer(buffer_operand.address, buffer_size, sync_info, post_op);

    const auto [image, copy] = texture_cache.DmaBufferImageCopy(
        copy_info, buffer_operand, image_operand, image_id, IS_IMAGE_UPLOAD);
    const std::span copy_span{&copy, 1};

    if constexpr (IS_IMAGE_UPLOAD) {
        texture_cache.PrepareImage(image_id, true, false);
        image->UploadMemory(buffer->Handle(), offset, copy_span);
    } else {
        if (offset % BytesPerBlock(image->info.format)) {
            return false;
        }
        texture_cache.DownloadImageIntoBuffer(image, buffer->Handle(), offset, copy_span,
                                              buffer_operand.address, buffer_size);
    }
    return true;
}

bool AccelerateDMA::ImageToBuffer(const Tegra::DMA::ImageCopy& copy_info,
                                  const Tegra::DMA::ImageOperand& image_operand,
                                  const Tegra::DMA::BufferOperand& buffer_operand) {
    return DmaBufferImageCopy<false>(copy_info, buffer_operand, image_operand);
}

bool AccelerateDMA::BufferToImage(const Tegra::DMA::ImageCopy& copy_info,
                                  const Tegra::DMA::BufferOperand& buffer_operand,
                                  const Tegra::DMA::ImageOperand& image_operand) {
    return DmaBufferImageCopy<true>(copy_info, buffer_operand, image_operand);
}

void RasterizerVulkan::UpdateDynamicStates(const GraphicsPipeline* pipeline) {
    auto& regs = maxwell3d->regs;
    auto& flags = maxwell3d->dirty.flags;
    // With the GPU profile on: what a draw's dynamic state had to do (log only).
    struct StateCounts {
        u64 draws{}, commands{}, dirty_flags{}, last_report{};
    };
    static StateCounts state_counts;
    struct StateMeter {
        Scheduler& scheduler;
        const bool on{VideoCommon::Nx2Profile::Enabled()};
        u64 serial{};
        StateMeter(Scheduler& scheduler_, u64 dirty) : scheduler{scheduler_} {
            if (on) [[unlikely]] {
                serial = scheduler.RecordSerial();
                state_counts.dirty_flags += dirty;
            }
        }
        ~StateMeter() {
            if (!on) [[likely]] {
                return;
            }
            StateCounts& counts = state_counts;
            counts.commands += scheduler.RecordSerial() - serial;
            ++counts.draws;
            const u64 now = VideoCommon::Nx2Profile::Now();
            if (now - counts.last_report >= 10'000'000'000ULL) {
                LOG_INFO(Render_Vulkan,
                         "Dynamic state meter: {} draws, {:.2f} commands recorded and {:.2f} "
                         "dirty flags set a draw",
                         counts.draws,
                         static_cast<double>(counts.commands) / static_cast<double>(counts.draws),
                         static_cast<double>(counts.dirty_flags) /
                             static_cast<double>(counts.draws));
                counts = {};
                counts.last_report = now;
            }
        }
    } state_meter{scheduler, VideoCommon::Nx2Profile::Enabled() ? flags.count() : 0};
    // A mesh emulation pipeline has static input assembly and vertex input. Binding it replaces
    // that dynamic state, so leave it to the next regular draw to set again.
    const bool emulated_mesh{pipeline != nullptr && pipeline->IsEmulatedMesh()};
    if (emulated_mesh) {
        state_tracker.InvalidateInputState();
    }
    const auto topology = maxwell3d->draw_manager.draw_state.topology;
    const bool topology_changed = !emulated_mesh && state_tracker.ChangePrimitiveTopology(topology);
    if (topology_changed) {
        flags[Dirty::DepthBiasEnable] = true;
        flags[Dirty::PrimitiveRestartEnable] = true;
    }

    UpdateViewportsState(regs);
    UpdateScissorsState(regs);
    UpdateDepthBias(regs);
    UpdateBlendConstants(regs);
    UpdateDepthBounds(regs);
    UpdateStencilFaces(regs);
    UpdateLineWidth(regs);

    if (device.IsExtExtendedDynamicStateSupported()) {
        UpdateCullMode(regs);
        UpdateDepthCompareOp(regs);
        UpdateFrontFace(regs);
        UpdateStencilOp(regs);
        if (state_tracker.TouchStateEnable()) {
            UpdateDepthBoundsTestEnable(regs);
            UpdateDepthTestEnable(regs);
            UpdateDepthWriteEnable(regs);
            UpdateStencilTestEnable(regs);
        }
        if (topology_changed) {
            scheduler.Record([topology_vk = MaxwellToVK::PrimitiveTopology(device, topology)](
                                 vk::CommandBuffer cmdbuf) {
                cmdbuf.SetPrimitiveTopologyEXT(topology_vk);
            });
        }
    }

    if (device.IsExtExtendedDynamicState2Supported()) {
        if (!emulated_mesh) {
            UpdatePrimitiveRestartEnable(regs);
        }
        UpdateRasterizerDiscardEnable(regs);
        UpdateDepthBiasEnable(regs);
    }

    if (device.IsExtExtendedDynamicState2ExtrasSupported()) {
        UpdateLogicOp(regs);
    }

    if (device.IsExtExtendedDynamicState3EnablesSupported()) {
        using namespace Tegra::Engines;
        // AMD Workaround: LogicOp incompatible with float render targets
        if (device.GetDriverID() == VkDriverIdKHR::VK_DRIVER_ID_AMD_OPEN_SOURCE ||
            device.GetDriverID() == VkDriverIdKHR::VK_DRIVER_ID_AMD_PROPRIETARY) {
            const auto has_float = std::any_of(
                regs.vertex_attrib_format.begin(), regs.vertex_attrib_format.end(),
                [](const auto& attrib) {
                    return attrib.type == Maxwell3D::Regs::VertexAttribute::Type::Float;
                }
            );
            if (regs.logic_op.enable) {
                regs.logic_op.enable = static_cast<u32>(!has_float);
            }
        }
        UpdateLogicOpEnable(regs);
        UpdateDepthClampEnable(regs);
        UpdateLineRasterizationMode(regs);
        UpdateLineStippleEnable(regs);
        UpdateConservativeRasterizationMode(regs);
        UpdateAlphaToCoverageEnable(regs);
        UpdateAlphaToOneEnable(regs);
    }

    if (device.IsExtExtendedDynamicState3BlendingSupported()) {
        UpdateBlending(regs, pipeline);
    } else if (device.IsExtColorWriteEnableSupported()) {
        UpdateColorWriteEnable(regs);
    }

    if (device.IsExtVertexInputDynamicStateSupported() && !emulated_mesh) {
        // A draw passes the pipeline it looked up: a second lookup was ~2.5% of the back thread.
        const GraphicsPipeline* const gp =
            pipeline != nullptr ? pipeline : pipeline_cache.CurrentGraphicsPipeline();
        if (gp && gp->HasDynamicVertexInput()) {
            UpdateVertexInput(regs);
        }
    }
}

void RasterizerVulkan::HandleTransformFeedback() {
    static std::once_flag warn_unsupported;

    const auto& regs = maxwell3d->regs;
    if (!device.IsExtTransformFeedbackSupported()) {
        if (regs.transform_feedback_enabled != 0) {
            std::call_once(warn_unsupported, [&] {
                LOG_WARNING(Render_Vulkan, "Transform feedback requested by guest but VK_EXT_transform_feedback is unavailable; queries disabled");
            });
        } else {
            std::call_once(warn_unsupported, [&] {
                LOG_INFO(Render_Vulkan, "VK_EXT_transform_feedback not available on device");
            });
        }
        return;
    }
    query_cache.CounterEnable(VideoCommon::QueryType::StreamingByteCount,
                              regs.transform_feedback_enabled);
    if (regs.transform_feedback_enabled != 0) {
        // Log extension usage for transform feedback
        if (GPU::Logging::IsActive()) {
            GPU::Logging::GPULogger::GetInstance().LogExtensionUsage(
                "VK_EXT_transform_feedback", "HandleTransformFeedback");
        }
        UNIMPLEMENTED_IF(regs.IsShaderConfigEnabled(Maxwell::ShaderType::TessellationInit) ||
                         regs.IsShaderConfigEnabled(Maxwell::ShaderType::Tessellation));
    }
}

void RasterizerVulkan::UpdateViewportsState(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchViewports()) {
        return;
    }

    maxwell3d->dirty.flags[Dirty::Scissors] = true;

    if (!regs.viewport_scale_offset_enabled) {
        float x = static_cast<float>(regs.surface_clip.x);
        float y = static_cast<float>(regs.surface_clip.y);
        float width = (std::max)(1.0f, static_cast<float>(regs.surface_clip.width));
        float height = (std::max)(1.0f, static_cast<float>(regs.surface_clip.height));
        if (regs.window_origin.mode != Maxwell::WindowOrigin::Mode::UpperLeft) {
            y += height;
            height = -height;
        }
        VkViewport viewport{
            .x = x,
            .y = y,
            .width = width,
            .height = height,
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        scheduler.Record([this, viewport](vk::CommandBuffer cmdbuf) {
            const u32 num_viewports = std::min<u32>(device.GetMaxViewports(), Maxwell::NumViewports);
            std::array<VkViewport, Maxwell::NumViewports> viewport_list{};
            viewport_list.fill(viewport);
            const vk::Span<VkViewport> viewports(viewport_list.data(), num_viewports);
            cmdbuf.SetViewport(0, viewports);
        });
        return;
    }
    const bool is_rescaling{texture_cache.IsRescaling()};
    const float scale = is_rescaling ? Settings::values.resolution_info.up_factor : 1.0f;
    const std::array viewport_list{
        GetViewportState(device, regs, 0, scale),  GetViewportState(device, regs, 1, scale),
        GetViewportState(device, regs, 2, scale),  GetViewportState(device, regs, 3, scale),
        GetViewportState(device, regs, 4, scale),  GetViewportState(device, regs, 5, scale),
        GetViewportState(device, regs, 6, scale),  GetViewportState(device, regs, 7, scale),
        GetViewportState(device, regs, 8, scale),  GetViewportState(device, regs, 9, scale),
        GetViewportState(device, regs, 10, scale), GetViewportState(device, regs, 11, scale),
        GetViewportState(device, regs, 12, scale), GetViewportState(device, regs, 13, scale),
        GetViewportState(device, regs, 14, scale), GetViewportState(device, regs, 15, scale),
    };
    scheduler.Record([this, viewport_list](vk::CommandBuffer cmdbuf) {
        const u32 num_viewports = std::min<u32>(device.GetMaxViewports(), Maxwell::NumViewports);
        const vk::Span<VkViewport> viewports(viewport_list.data(), num_viewports);
        cmdbuf.SetViewport(0, viewports);
    });
}

void RasterizerVulkan::UpdateScissorsState(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchScissors()) {
        return;
    }
    if (!regs.viewport_scale_offset_enabled) {
        u32 x = regs.surface_clip.x;
        u32 y = regs.surface_clip.y;
        u32 width = (std::max)(1u, static_cast<u32>(regs.surface_clip.width));
        u32 height = (std::max)(1u, static_cast<u32>(regs.surface_clip.height));
        if (regs.window_origin.mode != Maxwell::WindowOrigin::Mode::UpperLeft) {
            y = regs.surface_clip.height - (y + height);
        }
        VkRect2D scissor{};
        scissor.offset.x = static_cast<int32_t>(x);
        scissor.offset.y = static_cast<int32_t>(y);
        scissor.extent.width  = width;
        scissor.extent.height = height;
        scheduler.Record([this, scissor](vk::CommandBuffer cmdbuf) {
            const u32 num_scissors = std::min<u32>(device.GetMaxViewports(), Maxwell::NumViewports);
            std::array<VkRect2D, Maxwell::NumViewports> scissor_list{};
            scissor_list.fill(scissor);
            const vk::Span<VkRect2D> scissors(scissor_list.data(), num_scissors);
            cmdbuf.SetScissor(0, scissors);
        });
        return;
    }
    u32 up_scale = 1;
    u32 down_shift = 0;
    if (texture_cache.IsRescaling()) {
        up_scale = Settings::values.resolution_info.up_scale;
        down_shift = Settings::values.resolution_info.down_shift;
    }
    const std::array scissor_list{
        GetScissorState(regs, 0, up_scale, down_shift),
        GetScissorState(regs, 1, up_scale, down_shift),
        GetScissorState(regs, 2, up_scale, down_shift),
        GetScissorState(regs, 3, up_scale, down_shift),
        GetScissorState(regs, 4, up_scale, down_shift),
        GetScissorState(regs, 5, up_scale, down_shift),
        GetScissorState(regs, 6, up_scale, down_shift),
        GetScissorState(regs, 7, up_scale, down_shift),
        GetScissorState(regs, 8, up_scale, down_shift),
        GetScissorState(regs, 9, up_scale, down_shift),
        GetScissorState(regs, 10, up_scale, down_shift),
        GetScissorState(regs, 11, up_scale, down_shift),
        GetScissorState(regs, 12, up_scale, down_shift),
        GetScissorState(regs, 13, up_scale, down_shift),
        GetScissorState(regs, 14, up_scale, down_shift),
        GetScissorState(regs, 15, up_scale, down_shift),
    };
    scheduler.Record([this, scissor_list](vk::CommandBuffer cmdbuf) {
        const u32 num_scissors = std::min<u32>(device.GetMaxViewports(), Maxwell::NumViewports);
        const vk::Span<VkRect2D> scissors(scissor_list.data(), num_scissors);
        cmdbuf.SetScissor(0, scissors);
    });
}

void RasterizerVulkan::UpdateDepthBias(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthBias()) {
        return;
    }
    float units = regs.depth_bias / 2.0f;
    const bool is_d24 = regs.zeta.format == Tegra::DepthFormat::Z24_UNORM_S8_UINT ||
                        regs.zeta.format == Tegra::DepthFormat::X8Z24_UNORM ||
                        regs.zeta.format == Tegra::DepthFormat::S8Z24_UNORM ||
                        regs.zeta.format == Tegra::DepthFormat::V8Z24_UNORM;

    if (is_d24 && !device.SupportsD24DepthBuffer()) {
        static constexpr const size_t length = sizeof(NEEDS_D24) / sizeof(NEEDS_D24[0]);

        static constexpr const u64* start = NEEDS_D24;
        static constexpr const u64* end = NEEDS_D24 + length;

        const u64* it = std::find(start, end, program_id);

        if (it != end) {
            // the base formulas can be obtained from here:
            //   https://docs.microsoft.com/en-us/windows/win32/direct3d11/d3d10-graphics-programming-guide-output-merger-stage-depth-bias
            const double rescale_factor =
                static_cast<double>(1ULL << (32 - 24)) / (static_cast<double>(0x1.ep+127));
            units = static_cast<float>(static_cast<double>(units) * rescale_factor);
        }
    }

    scheduler.Record([constant = units, clamp = regs.depth_bias_clamp,
                      factor = regs.slope_scale_depth_bias, this](vk::CommandBuffer cmdbuf) {
        if (device.IsExtDepthBiasControlSupported()) {
            static VkDepthBiasRepresentationInfoEXT bias_info{
                .sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT,
                .pNext = nullptr,
                .depthBiasRepresentation =
                    VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT,
                .depthBiasExact = VK_FALSE,
            };

            cmdbuf.SetDepthBias(constant, clamp, factor, &bias_info);
        } else {
            cmdbuf.SetDepthBias(constant, clamp, factor);
        }
    });
}

void RasterizerVulkan::UpdateBlendConstants(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchBlendConstants()) {
        return;
    }
    const std::array blend_color = {regs.blend_color.r, regs.blend_color.g, regs.blend_color.b,
                                    regs.blend_color.a};
    scheduler.Record(
        [blend_color](vk::CommandBuffer cmdbuf) { cmdbuf.SetBlendConstants(blend_color.data()); });
}

void RasterizerVulkan::UpdateDepthBounds(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthBounds()) {
        return;
    }
    scheduler.Record([min = regs.depth_bounds[0], max = regs.depth_bounds[1]](
                         vk::CommandBuffer cmdbuf) { cmdbuf.SetDepthBounds(min, max); });
}

void RasterizerVulkan::UpdateStencilFaces(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchStencilProperties()) {
        return;
    }
    bool update_references = state_tracker.TouchStencilReference();
    bool update_write_mask = state_tracker.TouchStencilWriteMask();
    bool update_compare_masks = state_tracker.TouchStencilCompare();
    if (state_tracker.TouchStencilSide(regs.stencil_two_side_enable != 0)) {
        update_references = true;
        update_write_mask = true;
        update_compare_masks = true;
    }
    if (update_references) {
        [&]() {
            bool changed;
            if (regs.stencil_two_side_enable) {
                const bool front_changed =
                    state_tracker.CheckStencilReferenceFront(regs.stencil_front_ref);
                const bool back_changed =
                    state_tracker.CheckStencilReferenceBack(regs.stencil_back_ref);
                changed = front_changed || back_changed;
            } else {
                const bool front_changed =
                    state_tracker.CheckStencilReferenceFront(regs.stencil_front_ref);
                const bool back_changed =
                    state_tracker.CheckStencilReferenceBack(regs.stencil_front_ref);
                changed = front_changed || back_changed;
            }
            if (!changed) {
                return;
            }
            scheduler.Record([front_ref = regs.stencil_front_ref, back_ref = regs.stencil_back_ref,
                              two_sided = regs.stencil_two_side_enable](vk::CommandBuffer cmdbuf) {
                const bool set_back = two_sided && front_ref != back_ref;
                // Front face
                cmdbuf.SetStencilReference(set_back ? VK_STENCIL_FACE_FRONT_BIT
                                                    : VK_STENCIL_FACE_FRONT_AND_BACK,
                                           front_ref);
                if (set_back) {
                    cmdbuf.SetStencilReference(VK_STENCIL_FACE_BACK_BIT, back_ref);
                }
            });
        }();
    }
    if (update_write_mask) {
        [&]() {
            bool changed;
            if (regs.stencil_two_side_enable) {
                const bool front_changed =
                    state_tracker.CheckStencilWriteMaskFront(regs.stencil_front_mask);
                const bool back_changed =
                    state_tracker.CheckStencilWriteMaskBack(regs.stencil_back_mask);
                changed = front_changed || back_changed;
            } else {
                const bool front_changed =
                    state_tracker.CheckStencilWriteMaskFront(regs.stencil_front_mask);
                const bool back_changed =
                    state_tracker.CheckStencilWriteMaskBack(regs.stencil_front_mask);
                changed = front_changed || back_changed;
            }
            if (!changed) {
                return;
            }
            scheduler.Record([front_write_mask = regs.stencil_front_mask,
                              back_write_mask = regs.stencil_back_mask,
                              two_sided = regs.stencil_two_side_enable](vk::CommandBuffer cmdbuf) {
                const bool set_back = two_sided && front_write_mask != back_write_mask;
                // Front face
                cmdbuf.SetStencilWriteMask(set_back ? VK_STENCIL_FACE_FRONT_BIT
                                                    : VK_STENCIL_FACE_FRONT_AND_BACK,
                                           front_write_mask);
                if (set_back) {
                    cmdbuf.SetStencilWriteMask(VK_STENCIL_FACE_BACK_BIT, back_write_mask);
                }
            });
        }();
    }
    if (update_compare_masks) {
        [&]() {
            bool changed;
            if (regs.stencil_two_side_enable) {
                const bool front_changed =
                    state_tracker.CheckStencilCompareMaskFront(regs.stencil_front_func_mask);
                const bool back_changed =
                    state_tracker.CheckStencilCompareMaskBack(regs.stencil_back_func_mask);
                changed = front_changed || back_changed;
            } else {
                const bool front_changed =
                    state_tracker.CheckStencilCompareMaskFront(regs.stencil_front_func_mask);
                const bool back_changed =
                    state_tracker.CheckStencilCompareMaskBack(regs.stencil_front_func_mask);
                changed = front_changed || back_changed;
            }
            if (!changed) {
                return;
            }
            scheduler.Record([front_test_mask = regs.stencil_front_func_mask,
                              back_test_mask = regs.stencil_back_func_mask,
                              two_sided = regs.stencil_two_side_enable](vk::CommandBuffer cmdbuf) {
                const bool set_back = two_sided && front_test_mask != back_test_mask;
                // Front face
                cmdbuf.SetStencilCompareMask(set_back ? VK_STENCIL_FACE_FRONT_BIT
                                                      : VK_STENCIL_FACE_FRONT_AND_BACK,
                                             front_test_mask);
                if (set_back) {
                    cmdbuf.SetStencilCompareMask(VK_STENCIL_FACE_BACK_BIT, back_test_mask);
                }
            });
        }();
    }
    state_tracker.ClearStencilReset();
}

void RasterizerVulkan::UpdateLineWidth(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchLineWidth()) {
        return;
    }
    const float width =
        regs.line_anti_alias_enable ? regs.line_width_smooth : regs.line_width_aliased;
    scheduler.Record([width](vk::CommandBuffer cmdbuf) { cmdbuf.SetLineWidth(width); });
}

void RasterizerVulkan::UpdateCullMode(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchCullMode()) {
        return;
    }
    scheduler.Record([enabled = regs.gl_cull_test_enabled,
                      cull_face = regs.gl_cull_face](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetCullModeEXT(enabled ? MaxwellToVK::CullFace(cull_face) : VK_CULL_MODE_NONE);
    });
}

void RasterizerVulkan::UpdateDepthBoundsTestEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthBoundsTestEnable()) {
        return;
    }
    bool enabled = regs.depth_bounds_enable;
    if (enabled && !device.IsDepthBoundsSupported()) {
        LOG_WARNING(Render_Vulkan, "Depth bounds is enabled but not supported");
        enabled = false;
    }
    scheduler.Record([enable = enabled](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetDepthBoundsTestEnableEXT(enable);
    });
}

void RasterizerVulkan::UpdateDepthTestEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthTestEnable()) {
        return;
    }
    scheduler.Record([enable = regs.depth_test_enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetDepthTestEnableEXT(enable);
    });
}

void RasterizerVulkan::UpdateDepthWriteEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthWriteEnable()) {
        return;
    }
    scheduler.Record([enable = regs.depth_write_enabled](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetDepthWriteEnableEXT(enable);
    });
}

void RasterizerVulkan::UpdatePrimitiveRestartEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchPrimitiveRestartEnable()) {
        return;
    }

    bool enable = regs.primitive_restart.enabled != 0;
    if (device.IsMoltenVK()) {
        enable = true;
    } else if (enable) {
        const auto topology = MaxwellToVK::PrimitiveTopology(device, maxwell3d->draw_manager.draw_state.topology);
        enable = IsPrimitiveRestartSupported(device, topology);
    }

    scheduler.Record([enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetPrimitiveRestartEnableEXT(enable);
    });
}

void RasterizerVulkan::UpdateRasterizerDiscardEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchRasterizerDiscardEnable()) {
        return;
    }
    scheduler.Record([disable = regs.rasterize_enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetRasterizerDiscardEnableEXT(disable == 0);
    });
}

void RasterizerVulkan::UpdateConservativeRasterizationMode(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchConservativeRasterizationMode()) {
        return;
    }

    if (!device.SupportsDynamicState3ConservativeRasterizationMode()) {
        return;
    }

    scheduler.Record([enable = regs.conservative_raster_enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetConservativeRasterizationModeEXT(
            enable ? VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT
                   : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT);
    });
}

void RasterizerVulkan::UpdateLineStippleEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchLineStippleEnable()) {
        return;
    }

    if (!device.SupportsDynamicState3LineStippleEnable()) {
        return;
    }

    scheduler.Record([enable = regs.line_stipple_enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetLineStippleEnableEXT(enable);
    });
}

void RasterizerVulkan::UpdateLineRasterizationMode(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!device.IsExtLineRasterizationSupported()) {
        return;
    }
    if (!state_tracker.TouchLineRasterizationMode()) {
        return;
    }

    if (!device.SupportsDynamicState3LineRasterizationMode()) {
        static std::once_flag warn_missing_rect;
        std::call_once(warn_missing_rect, [] {
            LOG_WARNING(Render_Vulkan,
                        "Driver lacks rectangular line rasterization support; skipping dynamic "
                        "line state updates");
        });
        return;
    }

    const bool wants_smooth = regs.line_anti_alias_enable != 0;
    VkLineRasterizationModeEXT mode = VK_LINE_RASTERIZATION_MODE_RECTANGULAR_EXT;
    if (wants_smooth) {
        if (device.SupportsSmoothLines()) {
            mode = VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT;
        } else {
            static std::once_flag warn_missing_smooth;
            std::call_once(warn_missing_smooth, [] {
                LOG_WARNING(Render_Vulkan,
                            "Line anti-aliasing requested but smoothLines feature unavailable; "
                            "using rectangular rasterization");
            });
        }
    }
    scheduler.Record([mode](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetLineRasterizationModeEXT(mode);
    });
}

void RasterizerVulkan::UpdateDepthBiasEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthBiasEnable()) {
        return;
    }
    constexpr size_t POINT = 0;
    constexpr size_t LINE = 1;
    constexpr size_t POLYGON = 2;
    static constexpr std::array POLYGON_OFFSET_ENABLE_LUT = {
        POINT,   // Points
        LINE,    // Lines
        LINE,    // LineLoop
        LINE,    // LineStrip
        POLYGON, // Triangles
        POLYGON, // TriangleStrip
        POLYGON, // TriangleFan
        POLYGON, // Quads
        POLYGON, // QuadStrip
        POLYGON, // Polygon
        LINE,    // LinesAdjacency
        LINE,    // LineStripAdjacency
        POLYGON, // TrianglesAdjacency
        POLYGON, // TriangleStripAdjacency
        POLYGON, // Patches
    };
    const std::array enabled_lut{
        regs.polygon_offset_point_enable,
        regs.polygon_offset_line_enable,
        regs.polygon_offset_fill_enable,
    };
    const u32 topology_index = u32(maxwell3d->draw_manager.draw_state.topology);
    const u32 enable = enabled_lut[POLYGON_OFFSET_ENABLE_LUT[topology_index]];
    scheduler.Record([enable](vk::CommandBuffer cmdbuf) { cmdbuf.SetDepthBiasEnableEXT(enable != 0); });
}

void RasterizerVulkan::UpdateLogicOpEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchLogicOpEnable()) {
        return;
    }
    if (!device.SupportsDynamicState3LogicOpEnable()) {
        return;
    }
    scheduler.Record([enable = regs.logic_op.enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetLogicOpEnableEXT(enable != 0);
    });
}

void RasterizerVulkan::UpdateDepthClampEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthClampEnable()) {
        return;
    }
    if (!device.SupportsDynamicState3DepthClampEnable()) {
        return;
    }
    bool is_enabled = !(regs.viewport_clip_control.geometry_clip ==
                            Maxwell::ViewportClipControl::GeometryClip::Passthrough ||
                        regs.viewport_clip_control.geometry_clip ==
                            Maxwell::ViewportClipControl::GeometryClip::FrustumXYZ ||
                        regs.viewport_clip_control.geometry_clip ==
                            Maxwell::ViewportClipControl::GeometryClip::FrustumZ);
    scheduler.Record(
        [is_enabled](vk::CommandBuffer cmdbuf) { cmdbuf.SetDepthClampEnableEXT(is_enabled); });
}

void RasterizerVulkan::UpdateAlphaToCoverageEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    // DUFOLIUM_A2C_REFRESH=1: the enable depends on the bound pipeline writing colour 0 as well as
    // on the register, but the register's dirty flag alone recomputed it, so a pipeline change
    // kept the last pipeline's value (alpha-to-coverage left on or off for the next draws). With
    // it, the value is recomputed every draw and recorded when it changes or the register was
    // touched.
    static const bool refresh = [] {
        const char* const value = std::getenv("DUFOLIUM_A2C_REFRESH");
        return value != nullptr && value[0] == '1';
    }();
    const bool touched = state_tracker.TouchAlphaToCoverageEnable();
    if (!touched && !refresh) {
        return;
    }
    if (!device.SupportsDynamicState3AlphaToCoverageEnable()) {
        return;
    }
    GraphicsPipeline* const pipeline = pipeline_cache.CurrentGraphicsPipeline();
    const bool enable = pipeline != nullptr && pipeline->SupportsAlphaToCoverage() &&
                        regs.anti_alias_alpha_control.alpha_to_coverage != 0;
    if (refresh) {
        // A new command buffer invalidates the tracked state, so it arrives touched.
        if (!touched && a2c_recorded == static_cast<int>(enable)) {
            return;
        }
        a2c_recorded = static_cast<int>(enable);
    }
    scheduler.Record([enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetAlphaToCoverageEnableEXT(enable ? VK_TRUE : VK_FALSE);
    });
}

void RasterizerVulkan::UpdateAlphaToOneEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchAlphaToOneEnable()) {
        return;
    }
    if (!device.SupportsDynamicState3AlphaToOneEnable()) {
        static std::once_flag warn_alpha_to_one;
        std::call_once(warn_alpha_to_one, [] {
            LOG_WARNING(Render_Vulkan,
                        "Alpha-to-one is not supported on this device; forcing it disabled");
        });
        return;
    }
    GraphicsPipeline* const pipeline = pipeline_cache.CurrentGraphicsPipeline();
    const bool enable = pipeline != nullptr && pipeline->SupportsAlphaToOne() &&
                        regs.anti_alias_alpha_control.alpha_to_one != 0;
    scheduler.Record([enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetAlphaToOneEnableEXT(enable ? VK_TRUE : VK_FALSE);
    });
}

void RasterizerVulkan::UpdateDepthCompareOp(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchDepthCompareOp()) {
        return;
    }
    scheduler.Record([func = regs.depth_test_func](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetDepthCompareOpEXT(MaxwellToVK::ComparisonOp(func));
    });
}

void RasterizerVulkan::UpdateFrontFace(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchFrontFace()) {
        return;
    }

    VkFrontFace front_face = MaxwellToVK::FrontFace(regs.gl_front_face);
    if (regs.window_origin.flip_y != 0) {
        front_face = front_face == VK_FRONT_FACE_CLOCKWISE ? VK_FRONT_FACE_COUNTER_CLOCKWISE
                                                           : VK_FRONT_FACE_CLOCKWISE;
    }
    scheduler.Record(
        [front_face](vk::CommandBuffer cmdbuf) { cmdbuf.SetFrontFaceEXT(front_face); });
}

void RasterizerVulkan::UpdateStencilOp(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchStencilOp()) {
        return;
    }
    const Maxwell::StencilOp::Op fail = regs.stencil_front_op.fail;
    const Maxwell::StencilOp::Op zfail = regs.stencil_front_op.zfail;
    const Maxwell::StencilOp::Op zpass = regs.stencil_front_op.zpass;
    const Maxwell::ComparisonOp compare = regs.stencil_front_op.func;
    if (regs.stencil_two_side_enable) {
        // Separate stencil op per face
        const Maxwell::StencilOp::Op back_fail = regs.stencil_back_op.fail;
        const Maxwell::StencilOp::Op back_zfail = regs.stencil_back_op.zfail;
        const Maxwell::StencilOp::Op back_zpass = regs.stencil_back_op.zpass;
        const Maxwell::ComparisonOp back_compare = regs.stencil_back_op.func;
        scheduler.Record([fail, zfail, zpass, compare, back_fail, back_zfail, back_zpass,
                          back_compare](vk::CommandBuffer cmdbuf) {
            cmdbuf.SetStencilOpEXT(VK_STENCIL_FACE_FRONT_BIT, MaxwellToVK::StencilOp(fail),
                                   MaxwellToVK::StencilOp(zpass), MaxwellToVK::StencilOp(zfail),
                                   MaxwellToVK::ComparisonOp(compare));
            cmdbuf.SetStencilOpEXT(VK_STENCIL_FACE_BACK_BIT, MaxwellToVK::StencilOp(back_fail),
                                   MaxwellToVK::StencilOp(back_zpass),
                                   MaxwellToVK::StencilOp(back_zfail),
                                   MaxwellToVK::ComparisonOp(back_compare));
        });
    } else {
        // Front face defines the stencil op of both faces
        scheduler.Record([fail, zfail, zpass, compare](vk::CommandBuffer cmdbuf) {
            cmdbuf.SetStencilOpEXT(VK_STENCIL_FACE_FRONT_AND_BACK, MaxwellToVK::StencilOp(fail),
                                   MaxwellToVK::StencilOp(zpass), MaxwellToVK::StencilOp(zfail),
                                   MaxwellToVK::ComparisonOp(compare));
        });
    }
}

void RasterizerVulkan::UpdateLogicOp(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchLogicOp()) {
        return;
    }
    const auto op_value = static_cast<u32>(regs.logic_op.op);
    auto op = op_value >= 0x1500 && op_value < 0x1510 ? static_cast<VkLogicOp>(op_value - 0x1500)
                                                      : VK_LOGIC_OP_NO_OP;
    scheduler.Record([op](vk::CommandBuffer cmdbuf) { cmdbuf.SetLogicOpEXT(op); });
}

void RasterizerVulkan::UpdateBlending(Tegra::Engines::Maxwell3D::Regs& regs,
                                      const GraphicsPipeline* pipeline) {
    // The write mask also excludes components the fragment shader doesn't output, so it has to be
    // recorded again whenever the bound pipeline outputs a different set of components.
    const u32 color_output_mask = pipeline ? pipeline->ColorOutputMask() : ~0U;
    const bool color_output_changed = color_output_mask != last_color_output_mask;
    if (!state_tracker.TouchBlending() && !color_output_changed) {
        return;
    }

    if (state_tracker.TouchColorMask() || color_output_changed) {
        last_color_output_mask = color_output_mask;
        std::array<VkColorComponentFlags, Maxwell::NumRenderTargets> setup_masks{};
        for (size_t index = 0; index < Maxwell::NumRenderTargets; index++) {
            const auto& mask = regs.color_mask[regs.color_mask_common ? 0 : index];
            auto& current = setup_masks[index];
            if (mask.R) {
                current |= VK_COLOR_COMPONENT_R_BIT;
            }
            if (mask.G) {
                current |= VK_COLOR_COMPONENT_G_BIT;
            }
            if (mask.B) {
                current |= VK_COLOR_COMPONENT_B_BIT;
            }
            if (mask.A) {
                current |= VK_COLOR_COMPONENT_A_BIT;
            }
            current &= (color_output_mask >> (index * 4)) & 0xF;
        }
        scheduler.Record([setup_masks](vk::CommandBuffer cmdbuf) {
            cmdbuf.SetColorWriteMaskEXT(0, setup_masks);
        });
    }

    if (state_tracker.TouchBlendEnable()) {
        std::array<VkBool32, Maxwell::NumRenderTargets> setup_enables{};
        for (size_t index = 0; index < Maxwell::NumRenderTargets; index++) {
            bool is_integer = false;
            if (regs.rt[index].format != Tegra::RenderTargetFormat::NONE) {
                const auto format =
                    VideoCore::Surface::PixelFormatFromRenderTargetFormat(regs.rt[index].format);
                is_integer = IsPixelFormatInteger(format);
            }
            setup_enables[index] =
                (!is_integer && regs.blend.enable[index] != 0) ? VK_TRUE : VK_FALSE;
        }
        scheduler.Record([setup_enables](vk::CommandBuffer cmdbuf) {
            cmdbuf.SetColorBlendEnableEXT(0, setup_enables);
        });
    }

    if (state_tracker.TouchBlendEquations()) {
        std::array<VkColorBlendEquationEXT, Maxwell::NumRenderTargets> setup_blends{};

        const auto blend_setup = [&](auto& host_blend, const auto& guest_blend) {
            host_blend.srcColorBlendFactor = MaxwellToVK::BlendFactor(guest_blend.color_source);
            host_blend.dstColorBlendFactor = MaxwellToVK::BlendFactor(guest_blend.color_dest);
            host_blend.colorBlendOp = MaxwellToVK::BlendEquation(guest_blend.color_op);
            host_blend.srcAlphaBlendFactor = MaxwellToVK::BlendFactor(guest_blend.alpha_source);
            host_blend.dstAlphaBlendFactor = MaxwellToVK::BlendFactor(guest_blend.alpha_dest);
            host_blend.alphaBlendOp = MaxwellToVK::BlendEquation(guest_blend.alpha_op);
        };

        // Single blend equation for all targets
        if (!regs.blend_per_target_enabled) {
            // Temporary workaround for games that use iterated blending
            if (regs.iterated_blend.enable && Settings::values.use_squashed_iterated_blend) {
                setup_blends[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                setup_blends[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                setup_blends[0].colorBlendOp = VK_BLEND_OP_ADD;
                setup_blends[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
                setup_blends[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                setup_blends[0].alphaBlendOp = VK_BLEND_OP_ADD;
            } else {
                blend_setup(setup_blends[0], regs.blend);
            }

            // Copy first blend state to all other targets
            for (size_t index = 1; index < Maxwell::NumRenderTargets; index++) {
                setup_blends[index] = setup_blends[0];
            }
        } else {
            // Per-target blending
            for (size_t index = 0; index < Maxwell::NumRenderTargets; index++) {
                blend_setup(setup_blends[index], regs.blend_per_target[index]);
            }
        }

        scheduler.Record([setup_blends](vk::CommandBuffer cmdbuf) {
            cmdbuf.SetColorBlendEquationEXT(0, setup_blends);
        });
    }
}

void RasterizerVulkan::UpdateColorWriteEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchColorMask()) {
        return;
    }
    std::array<VkBool32, Maxwell::NumRenderTargets> setup_enables{};
    for (size_t index = 0; index < Maxwell::NumRenderTargets; index++) {
        const auto& mask = regs.color_mask[regs.color_mask_common ? 0 : index];
        setup_enables[index] = (mask.R || mask.G || mask.B || mask.A) ? VK_TRUE : VK_FALSE;
    }
    scheduler.Record([setup_enables](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetColorWriteEnableEXT(setup_enables);
    });
}

void RasterizerVulkan::UpdateStencilTestEnable(Tegra::Engines::Maxwell3D::Regs& regs) {
    if (!state_tracker.TouchStencilTestEnable()) {
        return;
    }
    scheduler.Record([enable = regs.stencil_enable](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetStencilTestEnableEXT(enable);
    });
}

void RasterizerVulkan::UpdateVertexInput(Tegra::Engines::Maxwell3D::Regs& regs) {
    auto& dirty{maxwell3d->dirty.flags};
    const bool vertex_input_dirty = dirty[Dirty::VertexInput];
    const bool vertex_buffers_dirty = dirty[VideoCommon::Dirty::VertexBuffers];
    if (!vertex_input_dirty && !vertex_buffers_dirty) {
        return;
    }
    dirty[Dirty::VertexInput] = false;

    boost::container::static_vector<VkVertexInputBindingDescription2EXT, 32> bindings;
    boost::container::static_vector<VkVertexInputAttributeDescription2EXT, 32> attributes;

    const u32 max_attributes =
        static_cast<u32>(std::min<size_t>(Maxwell::NumVertexAttributes,
                                          device.GetMaxVertexInputAttributes()));
    const u32 max_bindings =
        static_cast<u32>(std::min<size_t>(Maxwell::NumVertexArrays,
                                          device.GetMaxVertexInputBindings()));


    for (u32 index = 0; index < max_attributes; ++index) {
        const Maxwell::VertexAttribute attribute{regs.vertex_attrib_format[index]};
        const u32 binding{attribute.buffer};
        if (attribute.constant || binding >= max_bindings) {
            continue;
        }
        attributes.push_back({
            .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT,
            .pNext = nullptr,
            .location = index,
            .binding = binding,
            .format = MaxwellToVK::VertexFormat(device, attribute.type, attribute.size),
            .offset = attribute.offset +
                      (buffer_cache_runtime.IsVertexRepacked(binding) && attribute.offset >= 65 ? 3 : 0),
        });
    }

    for (u32 binding = 0; binding < max_bindings; ++binding) {
        const auto& input_binding{regs.vertex_streams[binding]};
        const bool is_instanced{regs.vertex_stream_instances.IsInstancingEnabled(binding)};
        bindings.push_back({
            .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT,
            .pNext = nullptr,
            .binding = binding,
            .stride = buffer_cache_runtime.IsVertexRepacked(binding) ? 72U : input_binding.stride.Value(),
            .inputRate = is_instanced ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX,
            .divisor = is_instanced ? input_binding.frequency : 1,
        });
    }

    for (size_t index = 0; index < Maxwell::NumVertexAttributes; ++index) {
        dirty[Dirty::VertexAttribute0 + index] = false;
    }
    for (size_t index = 0; index < Maxwell::NumVertexArrays; ++index) {
        dirty[Dirty::VertexBinding0 + index] = false;
    }

    scheduler.Record([bindings, attributes](vk::CommandBuffer cmdbuf) {
        cmdbuf.SetVertexInputEXT(bindings, attributes);
    });
}

void RasterizerVulkan::InitializeChannel(Tegra::Control::ChannelState& channel) {
    CreateChannel(channel);
    {
        std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
        texture_cache.CreateChannel(channel);
        buffer_cache.CreateChannel(channel);
    }
    pipeline_cache.CreateChannel(channel);
    query_cache.CreateChannel(channel);
    state_tracker.SetupTables(channel);
}

void RasterizerVulkan::BindChannel(Tegra::Control::ChannelState& channel) {
    const s32 channel_id = channel.bind_id;
    BindToChannel(channel_id);
    {
        std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
        texture_cache.BindToChannel(channel_id);
        buffer_cache.BindToChannel(channel_id);
    }
    pipeline_cache.BindToChannel(channel_id);
    query_cache.BindToChannel(channel_id);
    state_tracker.ChangeChannel(channel);
    state_tracker.InvalidateState();
}

namespace {
} // Anonymous namespace

void RasterizerVulkan::ReleaseChannel(s32 channel_id) {
    EraseChannel(channel_id);
    {
        std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
        texture_cache.EraseChannel(channel_id);
        buffer_cache.EraseChannel(channel_id);
    }
    pipeline_cache.EraseChannel(channel_id);
    query_cache.EraseChannel(channel_id);
}

} // namespace Vulkan
