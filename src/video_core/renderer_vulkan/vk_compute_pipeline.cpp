// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <boost/container/small_vector.hpp>
#include <fmt/format.h>

#include "video_core/buffer_cache/nx2_gpu_mark_stats.h"
#include "video_core/renderer_vulkan/pipeline_build.h"
#include "video_core/renderer_vulkan/pipeline_build_trace.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/pipeline_optimization.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_frame_dump.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_handle_program.h"
#include "video_core/shader_notify.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "common/logging.h"
#include "common/settings.h"
#include "shader_recompiler/exception.h"

namespace Vulkan {

using Shader::ImageBufferDescriptor;
using Shader::Backend::SPIRV::RESCALING_LAYOUT_WORDS_OFFSET;
using Tegra::Texture::TexturePair;

namespace {
std::vector<ByteAddressedRange> ByteAddressedMappedRanges(Tegra::MemoryManager& memory,
                                                        GPUVAddr address, u64 size) {
    if (size == 0 || address > (std::numeric_limits<u64>::max)() - size ||
        !memory.IsWithinGPUAddressRange(address + size - 1)) {
        throw Shader::RuntimeError("Unknown packed surface access range {:#x}+{:#x}", address, size);
    }
    std::vector<ByteAddressedRange> ranges;
    while (size != 0) {
        const u64 count{(std::min)(size, 0x1000 - (address & 0xfff))};
        const auto mapped{memory.GpuToCpuAddress(address)};
        if (!mapped || *mapped > (std::numeric_limits<u64>::max)() - count) {
            throw Shader::RuntimeError("Unmapped packed surface access range at {:#x}", address);
        }
        if (!ranges.empty() && ranges.back().address + ranges.back().size == *mapped) {
            ranges.back().size += count;
        } else {
            ranges.push_back({*mapped, count});
        }
        address += count;
        size -= count;
    }
    return ranges;
}

// DUFOLIUM_UPSCALER_TRACE=1 waits for the first native dispatch using subgroup shuffles (software
// HMMA) at or after frame DUFOLIUM_UPSCALER_TRACE_FRAME (default 600), then logs the resources of
// every native compute dispatch in the next DUFOLIUM_UPSCALER_TRACE_FRAMES frames (default 3), at
// most 4000 lines. It prints guest addresses and hashes of constant data, never the data.
struct UpscalerTrace {
    bool enabled{};
    u64 first_frame{};
    u64 frames{};
    u64 armed_frame{};
    bool armed{};
    std::atomic<u64> frame{};
    u32 lines{};
};

UpscalerTrace& GetUpscalerTrace() {
    static UpscalerTrace trace{[] {
        const auto number{[](const char* name, u64 fallback) {
            const char* const value{std::getenv(name)};
            return value ? u64{std::strtoull(value, nullptr, 10)} : fallback;
        }};
        const char* const enabled{std::getenv("DUFOLIUM_UPSCALER_TRACE")};
        return UpscalerTrace{
            .enabled = enabled != nullptr && *enabled != '\0' && *enabled != '0',
            .first_frame = number("DUFOLIUM_UPSCALER_TRACE_FRAME", 600),
            .frames = number("DUFOLIUM_UPSCALER_TRACE_FRAMES", 3),
        };
    }()};
    return trace;
}

u64 HashGuestMemory(Tegra::MemoryManager& memory, GPUVAddr address, u32 size) {
    std::vector<u8> bytes(size);
    memory.ReadBlockUnsafe(address, bytes.data(), bytes.size());
    u64 hash{0xcbf29ce484222325ULL};
    for (const u8 byte : bytes) {
        hash = (hash ^ byte) * 0x100000001b3ULL;
    }
    return hash;
}

void TraceUpscalerDispatch(UpscalerTrace& trace, const Shader::Info& info, u64 shader_hash,
                           Tegra::Engines::KeplerCompute& kepler_compute,
                           Tegra::MemoryManager& gpu_memory, BufferCache& buffer_cache,
                           TextureCache& texture_cache,
                           std::span<const VideoCommon::ImageViewInOut> views) {
    static constexpr u32 LINE_LIMIT = 4000;
    const auto log{[&trace](std::string_view line) {
        if (trace.lines++ < LINE_LIMIT) {
            LOG_INFO(Render_Vulkan, "Upscaler trace {}", line);
        }
    }};
    const auto& qmd{kepler_compute.launch_description};
    const auto& cbuf0{qmd.const_buffer_config[0]};
    const bool has_cbuf0{(qmd.const_buffer_enable_mask & 1) != 0 && cbuf0.size != 0 &&
                         gpu_memory.IsFullyMappedRange(cbuf0.Address(), cbuf0.size)};
    log(fmt::format("f={} prog={:#x} hash={:016x} grid={}x{}x{} block={}x{}x{} cb0={:#x}+{:#x} "
                    "cb0_fnv={:016x}",
                    trace.frame.load(std::memory_order_relaxed),
                    kepler_compute.regs.code_loc.Address(), shader_hash, qmd.grid_dim_x.Value(),
                    qmd.grid_dim_y.Value(), qmd.grid_dim_z.Value(), qmd.block_dim_x.Value(),
                    qmd.block_dim_y.Value(), qmd.block_dim_z.Value(), cbuf0.Address(),
                    cbuf0.size.Value(),
                    has_cbuf0 ? HashGuestMemory(gpu_memory, cbuf0.Address(), cbuf0.size) : 0));

    struct Range {
        GPUVAddr begin;
        GPUVAddr end;
    };
    std::vector<Range> ssbos;
    for (size_t index = 0; index < info.storage_buffers_descriptors.size(); ++index) {
        const auto& desc{info.storage_buffers_descriptors[index]};
        if (desc.cbuf_index == Shader::Info::WRITE_EXTENTS_CBUF) {
            continue;
        }
        GPUVAddr slot{qmd.const_buffer_config[desc.cbuf_index].Address() + desc.cbuf_offset};
        if (desc.indirect_offset != ~0U) {
            slot = gpu_memory.Read<u64>(slot) + desc.indirect_offset;
        }
        const GPUVAddr address{gpu_memory.Read<u64>(slot)};
        const auto device_address{address ? gpu_memory.GpuToCpuAddress(address) : std::nullopt};
        u32 size{};
        if (device_address) {
            const u32 layout_size{static_cast<u32>(gpu_memory.GetMemoryLayoutSize(address))};
            const u64 next{gpu_memory.Read<u64>(slot + 8)};
            const bool next_is_size{(next >> 32) == 0 && static_cast<u32>(next) != 0 &&
                                    static_cast<u32>(next) <= layout_size};
            size = next_is_size ? static_cast<u32>(next) : (std::min)(layout_size, 8U << 20);
        }
        ssbos.push_back({address, address + size});
        log(fmt::format("  ssbo{} cb{}+{:#x} {} va={:#x} size={:#x}{} image_gpu_dirty={} "
                        "buffer_gpu_dirty={}",
                        index, desc.cbuf_index, desc.cbuf_offset, desc.is_written ? "w" : "r",
                        address, size, device_address ? "" : " null",
                        device_address && texture_cache.IsRegionGpuModified(*device_address, size),
                        device_address && buffer_cache.IsRegionGpuModified(*device_address, size)));
    }

    size_t view_index{};
    const auto log_views{[&](const auto& descriptors, std::string_view kind) {
        for (const auto& desc : descriptors) {
            for (u32 element = 0; element < desc.count; ++element, ++view_index) {
                const auto& view{texture_cache.GetImageView(views[view_index].id)};
                const auto* const image{view.BackingImage()};
                std::string aliases;
                if (image) {
                    const GPUVAddr end{image->gpu_addr + image->guest_size_bytes};
                    for (size_t ssbo = 0; ssbo < ssbos.size(); ++ssbo) {
                        if (ssbos[ssbo].begin < end && image->gpu_addr < ssbos[ssbo].end) {
                            aliases += fmt::format(" alias=ssbo{}", ssbo);
                        }
                    }
                }
                log(fmt::format("  {}{} cb{}+{:#x} tic={} {} va={:#x} size={:#x} {}x{}x{} fmt={} "
                                "shader_type={} view_type={} view_layer={}+{} view_level={}+{} "
                                "image_type={} image_size={}x{}x{} image_layers={}{}",
                                kind, view_index, desc.cbuf_index, desc.cbuf_offset,
                                views[view_index].index, image ? "" : "null",
                                image ? image->gpu_addr : 0, image ? image->guest_size_bytes : 0,
                                view.size.width, view.size.height, view.size.depth,
                                static_cast<u32>(view.format),
                                [&desc] {
                                    if constexpr (requires { desc.type; }) {
                                        return static_cast<u32>(desc.type);
                                    } else {
                                        return ~0U;
                                    }
                                }(),
                                static_cast<u32>(view.type), view.range.base.layer,
                                view.range.extent.layers, view.range.base.level,
                                view.range.extent.levels,
                                image ? static_cast<u32>(image->info.type) : 0,
                                image ? image->info.size.width : 0,
                                image ? image->info.size.height : 0,
                                image ? image->info.size.depth : 0,
                                image ? image->info.resources.layers : 0, aliases));
            }
        }
    }};
    log_views(info.texture_buffer_descriptors, "texbuf");
    log_views(info.image_buffer_descriptors, "imgbuf");
    log_views(info.texture_descriptors, "tex");
    log_views(info.image_descriptors, "img");
}
} // namespace

void ComputePipeline::TickUpscalerTrace() {
    auto& trace{GetUpscalerTrace()};
    if (trace.enabled) {
        if (trace.frame.fetch_add(1, std::memory_order_relaxed) == 0) {
            LOG_INFO(Render_Vulkan, "Upscaler trace enabled, arming from frame {}",
                     trace.first_frame);
        }
    }
}

namespace {
// DUFOLIUM_PIN_SUBGROUP_ALL=1 (with DUFOLIUM_PIN_SUBGROUP=<size>): every compute pipeline is built
// at the pinned width, not only those with guest warp operations. The emitter's own subgroup
// operations (the uniform route vote) and the driver's lowering of NonUniform descriptor access
// use subgroups too, and some A8xx Turnip builds give wrong subgroup results at the doubled
// (128-wide) threadsize the driver may pick per shader (Banners-Turnip
// docs/A8XX_DOUBLE_THREADSIZE.md).
// Unset, it follows an automatic pin (Device::AutoPinnedSubgroups); 0 turns it off.
bool PinAllComputeSubgroups(const Device& device) {
    static const bool pin_all = [&device] {
        const char* const value = std::getenv("DUFOLIUM_PIN_SUBGROUP_ALL");
        const bool enabled =
            value != nullptr ? value[0] == '1' : device.AutoPinnedSubgroups();
        if (enabled) {
            LOG_INFO(Render_Vulkan, "Compute subgroups: every pipeline at the pinned width "
                                    "(PIN_SUBGROUP_ALL)");
        }
        return enabled;
    }();
    return pin_all;
}
} // Anonymous namespace

ComputePipeline::ComputePipeline(const Device& device_, Scheduler& scheduler, vk::PipelineCache& pipeline_cache_,
                                 DescriptorPool& descriptor_pool,
                                 GuestDescriptorQueue& guest_descriptor_queue_,
                                 DescriptorBufferRing& descriptor_buffer_ring_,
                                 Common::ThreadWorker* thread_worker,
                                 PipelineStatistics* pipeline_statistics,
                                 VideoCore::ShaderNotify* shader_notify, const Shader::Info& info_,
                                 vk::ShaderModule spv_module_, u64 shader_hash_)
    : device{device_},
      pipeline_cache(pipeline_cache_), guest_descriptor_queue{guest_descriptor_queue_},
      descriptor_buffer_ring{descriptor_buffer_ring_}, info{info_},
      shader_hash{shader_hash_}, spv_module(std::move(spv_module_)) {
    if (shader_notify) {
        shader_notify->MarkShaderBuilding();
    }
    std::copy_n(info.constant_buffer_used_sizes.begin(), uniform_buffer_sizes.size(),
                uniform_buffer_sizes.begin());
    num_descriptor_entries = NumDescriptorEntries(info);

    DescriptorLayoutBuilder builder{device};
    builder.Add(info, VK_SHADER_STAGE_COMPUTE_BIT);

    uses_push_descriptor = builder.CanUsePushDescriptor();
    uses_descriptor_buffer = builder.CanUseDescriptorBuffer() && descriptor_buffer_ring.IsValid();
    descriptor_set_layout =
        builder.CreateDescriptorSetLayout(uses_push_descriptor, uses_descriptor_buffer);
    if (uses_descriptor_buffer) {
        descriptor_buffer_layout = builder.MakeDescriptorBufferLayout(*descriptor_set_layout);
        if (!descriptor_buffer_ring.CanAllocate(descriptor_buffer_layout.size)) {
            LOG_DEBUG(Render_Vulkan,
                        "Compute shader {:016X} needs {} descriptor bytes per dispatch, falling "
                        "back to sets",
                        shader_hash, descriptor_buffer_layout.size);
            uses_descriptor_buffer = false;
            descriptor_buffer_layout = {};
            descriptor_set_layout = builder.CreateDescriptorSetLayout(false);
        }
    }
    pipeline_layout = builder.CreatePipelineLayout(*descriptor_set_layout);
    if (!uses_descriptor_buffer) {
        descriptor_update_template =
            builder.CreateTemplate(*descriptor_set_layout, *pipeline_layout, uses_push_descriptor);
        // A precache build on a side device is destroyed unused: no set bank (banks are shared
        // and outlive it), and nothing changes in what the driver compiles.
        if (!uses_push_descriptor && !Device::OnSideLogical()) {
            descriptor_allocator =
                descriptor_pool.Allocator(device, scheduler, *descriptor_set_layout, info);
        }
    }

    auto func{[this, shader_notify, pipeline_statistics] {
        const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup_size_ci{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT,
            .pNext = nullptr,
            .requiredSubgroupSize = GuestWarpSize,
        };
        // DUFOLIUM_PIN_SUBGROUP: one fixed width where the guest's 32 can't be forced.
        const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT pinned_size_ci{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT,
            .pNext = nullptr,
            .requiredSubgroupSize = device.PinnedSubgroupSize(VK_SHADER_STAGE_COMPUTE_BIT),
        };
        // Only warp-level ops observe the subgroup size. Forcing 32 on other shaders makes Intel
        // compile SIMD32, which can spill a register-heavy kernel for minutes (another game).
        const bool uses_warp_ops = info.uses_subgroup_vote || info.uses_subgroup_invocation_id ||
                                   info.uses_subgroup_shuffles || info.uses_subgroup_mask ||
                                   info.uses_quad_shuffles || info.uses_fswzadd ||
                                   info.uses_cooperative_matrix;
        VkPipelineCreateFlags flags{};
        if (device.IsKhrPipelineExecutablePropertiesEnabled() &&
            (Settings::values.renderer_debug.GetValue() || PipelineStatsLogEnabled())) {
            flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
            if (PipelineIrRequested(shader_hash)) {
                flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
            }
        }
        if (uses_descriptor_buffer) {
            flags |= VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        }
        if (BuildsUnoptimized(device.GetDriverID(), shader_hash)) {
            flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
        }
        const bool probing = probe == Probe::Probing;
        if (probing) {
            flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        }
        const VkComputePipelineCreateInfo compute_ci{
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext = nullptr,
            .flags = flags,
            .stage{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext = device.IsExtSubgroupSizeControlSupported() && uses_warp_ops &&
                                 device.IsGuestWarpSizeSupported(VK_SHADER_STAGE_COMPUTE_BIT)
                             ? &subgroup_size_ci
                         : (uses_warp_ops || PinAllComputeSubgroups(device)) &&
                                   device.PinnedSubgroupSize(VK_SHADER_STAGE_COMPUTE_BIT) != 0
                             ? &pinned_size_ci
                             : nullptr,
                .flags = info.uses_cooperative_matrix
                             ? VkPipelineShaderStageCreateFlags{
                                   VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT}
                             : VkPipelineShaderStageCreateFlags{},
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = *spv_module,
                .pName = "main",
                .pSpecializationInfo = nullptr,
            },
            .layout = *pipeline_layout,
            .basePipelineHandle = 0,
            .basePipelineIndex = 0,
        };
        try {
            const std::array<u64, 1> traced{shader_hash};
            const bool unoptimized = (flags & VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT) != 0;
            auto driver_ticket = GetDriverBuildGate().Enter("compute", shader_hash, traced);
            const auto trace_begin = std::chrono::steady_clock::now();
            TracePipelineBuild("BEGIN", "compute", shader_hash, traced, unoptimized,
                               driver_ticket.Seen());
            if (vk::g_kgsl_driver_work) [[unlikely]] {
                vk::SetKgslCallContext("compute program", shader_hash, info.uses_local_memory);
            }
            {
                const auto cache_hold = HoldMainPipelineCache();
                pipeline = device.GetLogical().CreateComputePipeline(compute_ci, *pipeline_cache);
            }
            if (probing) {
                probe = Probe::Hit;
            }
            const bool seen = driver_ticket.Seen();
            driver_ticket.Reset(true);
            TracePipelineBuild("END", "compute", shader_hash, traced, unoptimized,
                               seen,
                               std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - trace_begin)
                                   .count());
        } catch (const vk::Exception& exception) {
            if (probing) {
                probe = exception.GetResult() == VK_PIPELINE_COMPILE_REQUIRED ? Probe::Miss
                                                                              : Probe::Error;
            } else {
                LOG_CRITICAL(Render_Vulkan, "Adreno rejected compute shader {:016X}: {}",
                             shader_hash, exception.what());
            }
            std::scoped_lock lock{build_mutex};
            is_built = true;
            build_condvar.notify_all();
            if (shader_notify) {
                shader_notify->MarkShaderComplete();
            }
            return;
        }

        // Log compute pipeline creation
        if (GPU::Logging::IsActive()) {
            GPU::Logging::GPULogger::GetInstance().LogPipelineStateChange(
                "ComputePipeline created"
            );
        }

        if (pipeline_statistics) {
            pipeline_statistics->Collect(device, *pipeline);
        }
        if (PipelineStatsLogEnabled() && device.IsKhrPipelineExecutablePropertiesEnabled()) {
            LogPipelineStatistics(device, *pipeline, shader_hash);
        }
        // Nothing reads the module once the pipeline exists; the driver keeps its SPIR-V while it
        // lives.
        spv_module.reset();
        std::scoped_lock lock{build_mutex};
        is_built = true;
        build_condvar.notify_all();
        if (shader_notify) {
            shader_notify->MarkShaderComplete();
        }
    }};
    build_task = std::move(func);
    if (thread_worker) {
        build_worker = thread_worker;
        build_tasks_queued.fetch_add(1, std::memory_order::relaxed);
        thread_worker->QueueWork([this] {
            RunBuild(false);
            // The last access to this pipeline from the worker.
            build_tasks_queued.fetch_sub(1, std::memory_order::release);
        });
    } else {
        RunBuild(true);
    }
}

bool ComputePipeline::ComputeBuildWantedEnabled() {
    // DUFOLIUM_COMPUTE_BUILD_WANTED=1: a dispatch waiting for a compute build a worker already
    // runs marks it wanted, so the driver build gate (DriverBuildGate pacing under low memory)
    // moves it ahead of background builds, as graphics draws do for theirs.
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_COMPUTE_BUILD_WANTED");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

void ComputePipeline::MarkBuildWanted() {
    if (ComputeBuildWantedEnabled() && !build_wanted.exchange(true, std::memory_order_acq_rel)) {
        GetDriverBuildGate().Wake();
    }
}

void ComputePipeline::RunBuild(bool urgent) {
    // A draw or dispatch that needs the pipeline builds it on the scheduler thread instead of
    // waiting for the worker queue, which can hold hundreds of builds, to reach it.
    if (build_claimed.exchange(true)) {
        return;
    }
    struct UrgentScope {
        bool previous{};
        const std::atomic_bool* previous_wanted{};
        UrgentScope(bool value, const std::atomic_bool* wanted_)
            : previous{PipelineBuildUrgentThreadFlag()},
              previous_wanted{PipelineBuildWantedThreadFlag()} {
            PipelineBuildUrgentThreadFlag() = value;
            PipelineBuildWantedThreadFlag() = wanted_;
        }
        ~UrgentScope() {
            PipelineBuildUrgentThreadFlag() = previous;
            PipelineBuildWantedThreadFlag() = previous_wanted;
        }
    } urgent_scope{urgent, ComputeBuildWantedEnabled() ? &build_wanted : nullptr};
    build_task();
    build_task = nullptr;
}

bool ComputePipeline::WaitBuilt(std::chrono::microseconds timeout) {
    if (is_built.load(std::memory_order::acquire)) {
        return true;
    }
    // The queued build may sit behind hundreds of others: a copy goes to the front once. The
    // first of the two to run builds; the other returns at once (build_claimed).
    if (!build_kicked && build_worker != nullptr &&
        !build_claimed.load(std::memory_order::relaxed)) {
        build_kicked = true;
        build_tasks_queued.fetch_add(1, std::memory_order::relaxed);
        build_worker->QueueWorkFront([this] {
            RunBuild(false);
            build_tasks_queued.fetch_sub(1, std::memory_order::release);
        });
    }
    if (timeout.count() <= 0) {
        return is_built.load(std::memory_order::acquire);
    }
    MarkBuildWanted();
    std::unique_lock lock{build_mutex};
    return build_condvar.wait_for(lock, timeout,
                                  [this] { return is_built.load(std::memory_order::relaxed); });
}

bool ComputePipeline::CanReplaceNetworkUpscale() const {
    const bool known_shader =
        shader_hash == 0xe40f5efb5480e692ULL || shader_hash == Upscale1440pShader;
    return known_shader && !info.stores_global_memory &&
           info.image_buffer_descriptors.empty() && info.image_descriptors.size() == 1 &&
           info.image_descriptors.front().count == 1 && info.image_descriptors.front().is_written &&
           !info.image_descriptors.front().is_read && !info.image_descriptors.front().is_byte_addressed &&
           std::ranges::none_of(info.storage_buffers_descriptors, &Shader::StorageBufferDescriptor::is_written);
}

namespace {
/// DIAG-2 (DUFOLIUM_DIAG_CBUF_HASHES=<hex>,<hex>,...; default off): for the listed compute
/// shaders, logs the launch grid and the first 64 words of each constant buffer they use: in full
/// on the first dispatch, then once a second the words that changed. To find a budget or count
/// the game hands its placement computes.
void TraceListedDispatch(u64 shader_hash, u32 used_cbufs,
                         const Tegra::Engines::KeplerCompute& kepler_compute,
                         Tegra::MemoryManager& gpu_memory) {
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
        if (!list.empty()) {
            LOG_INFO(Render_Vulkan, "Constant buffer trace for {} compute shaders (DIAG-2)",
                     list.size());
        }
        return list;
    }();
    if (hashes.empty() || std::ranges::find(hashes, shader_hash) == hashes.end()) [[likely]] {
        return;
    }
    struct Last {
        std::array<std::array<u32, 64>, 8> words{};
        std::chrono::steady_clock::time_point logged{};
        u64 dispatches{};
        bool seen{};
    };
    static std::unordered_map<u64, Last> lasts;
    Last& last = lasts[shader_hash];
    ++last.dispatches;
    const auto now = std::chrono::steady_clock::now();
    if (last.seen && now - last.logged < std::chrono::seconds{1}) {
        return;
    }
    const auto& qmd = kepler_compute.launch_description;
    std::string text;
    for (u32 index = 0; index < 8; ++index) {
        const auto& config = qmd.const_buffer_config[index];
        if (((used_cbufs >> index) & 1) == 0 || ((qmd.const_buffer_enable_mask >> index) & 1) == 0 ||
            config.size == 0) {
            continue;
        }
        const u32 bytes = std::min<u32>(config.size, 256);
        if (!gpu_memory.IsFullyMappedRange(config.Address(), bytes)) {
            text += fmt::format(" c{}=unmapped", index);
            continue;
        }
        std::array<u32, 64> words{};
        gpu_memory.ReadBlockUnsafe(config.Address(), words.data(), bytes);
        u32 changed{};
        std::string part;
        for (u32 word = 0; word < bytes / 4; ++word) {
            if (last.seen && words[word] == last.words[index][word]) {
                continue;
            }
            if (++changed <= 24) {
                part += fmt::format(" {:x}:{:08x}", word * 4, words[word]);
            }
        }
        if (changed != 0) {
            text += fmt::format(" c{}[{}]{}{}", index, changed, part, changed > 24 ? " ..." : "");
        }
        last.words[index] = words;
    }
    LOG_INFO(Render_Vulkan, "DIAG-2 {:016x} dispatches={} grid={}x{}x{} block={}x{}x{}{}{}",
             shader_hash, last.dispatches, qmd.grid_dim_x.Value(), qmd.grid_dim_y.Value(),
             qmd.grid_dim_z.Value(), qmd.block_dim_x.Value(), qmd.block_dim_y.Value(),
             qmd.block_dim_z.Value(), last.seen ? " changed:" : " first:",
             text.empty() ? std::string{" none"} : text);
    last.seen = true;
    last.logged = now;
    last.dispatches = 0;
}
} // Anonymous namespace

namespace {
// DUFOLIUM_ROUTE_MISS_LOG: per pipeline, the words its compute program adds 1 to each time a
// routed access takes ROUTE_MISS_FULL's fallback (Info::route_miss_counter_words). One host-visible
// buffer for the process; the counts only grow, so the log reads them without waiting on the GPU.
class RouteMissCounters {
public:
    static constexpr u32 RegionBytes = 256;
    static constexpr u32 BufferBytes = 1U << 20;

    static RouteMissCounters& Instance() {
        static RouteMissCounters counters;
        return counters;
    }

    /// Binds the region of a pipeline (registering it first), and logs every 2 s.
    void Bind(const Device& device, MemoryAllocator& allocator, GuestDescriptorQueue& queue,
              u64 shader_hash, u32 words, u32& region) {
        std::scoped_lock lock{mutex};
        if (!buffer) {
            VkBufferCreateInfo create_info{
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .size = BufferBytes,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .queueFamilyIndexCount = 0,
                .pQueueFamilyIndices = nullptr,
            };
            if (device.IsBufferDeviceAddressSupported()) {
                create_info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            }
            buffer = allocator.CreateBuffer(create_info, MemoryUsage::Download);
            std::memset(buffer.Mapped().data(), 0, BufferBytes);
            if (device.IsBufferDeviceAddressSupported()) {
                address = device.GetLogical().GetBufferDeviceAddress(*buffer);
            }
            // Region 0 is shared by pipelines past the last region (their counts are not named).
            next_region = RegionBytes;
            last_log = std::chrono::steady_clock::now();
            LOG_INFO(Render_Vulkan, "Route miss counters (ROUTE_MISS_LOG): {} KiB", BufferBytes >> 10);
        }
        const u32 bytes = (std::min)(words * static_cast<u32>(sizeof(u32)), RegionBytes);
        if (region == ~0U) {
            if (next_region + RegionBytes <= BufferBytes) {
                region = next_region;
                next_region += RegionBytes;
                regions.push_back({.hash = shader_hash, .offset = region, .last{}});
            } else {
                region = 0;
            }
        }
        queue.AddBuffer(*buffer, address, region, bytes);
        const auto now = std::chrono::steady_clock::now();
        if (now - last_log >= std::chrono::seconds{2}) {
            last_log = now;
            Log();
        }
    }

private:
    struct Region {
        u64 hash;
        u32 offset;
        std::array<u32, RegionBytes / sizeof(u32)> last;
    };

    void Log() {
        size_t named{};
        u64 total{};
        buffer.Invalidate(); // Download memory may be non-coherent
        for (Region& region : regions) {
            std::array<u32, RegionBytes / sizeof(u32)> now;
            std::memcpy(now.data(), buffer.Mapped().data() + region.offset, RegionBytes);
            std::string counts;
            for (u32 word = 0; word < now.size(); ++word) {
                const u32 delta = now[word] - region.last[word];
                if (delta == 0) {
                    continue;
                }
                total += delta;
                // variant v, width (u32, u32x2, u32x4) and load or store, as the emitter packs it
                static constexpr std::array<const char*, 3> Widths{"u32", "u32x2", "u32x4"};
                const u32 variant = word / Shader::Info::ROUTE_MISS_WORDS_PER_VARIANT;
                const u32 slot = word % Shader::Info::ROUTE_MISS_WORDS_PER_VARIANT;
                if (slot == 6) {
                    // the fallback loads whose own-route read differed from the full one
                    counts += fmt::format(" v{} loads differing: {} (total {});", variant, delta,
                                          now[word]);
                    continue;
                }
                counts += fmt::format(" v{} {} {}: {} (total {});", variant,
                                      slot / 2 < Widths.size() ? Widths[slot / 2] : "?",
                                      slot % 2 != 0 ? "store" : "load", delta, now[word]);
            }
            region.last = now;
            if (!counts.empty()) {
                ++named;
                LOG_INFO(Render_Vulkan, "Route miss fallbacks (ROUTE_MISS_LOG): shader {:016x}:{}",
                         region.hash, counts);
            }
        }
        if (named != 0) {
            LOG_INFO(Render_Vulkan,
                     "Route miss fallbacks (ROUTE_MISS_LOG): {} in 2 s from {} of {} pipelines "
                     "(variants as the PERF-22 log of each shader numbers them)",
                     total, named, regions.size());
        }
    }

    std::mutex mutex;
    vk::Buffer buffer;
    VkDeviceAddress address{};
    u32 next_region{};
    std::vector<Region> regions;
    std::chrono::steady_clock::time_point last_log{};
};
} // Anonymous namespace

ComputePipeline::ConfigureResult ComputePipeline::Configure(
    Tegra::Engines::KeplerCompute& kepler_compute, Tegra::MemoryManager& gpu_memory,
    Scheduler& scheduler, BufferCache& buffer_cache, TextureCache& texture_cache,
    TextureCacheRuntime& texture_runtime, PipelineCache& pipelines,
    std::optional<ByteAddressedShadow>& shadow, BindCommand* deferred_bind) {
    TraceListedDispatch(ShaderHash(), info.constant_buffer_mask, kepler_compute, gpu_memory);
    shadow.reset();
    guest_descriptor_queue.Acquire(scheduler, num_descriptor_entries, uses_descriptor_buffer);

    buffer_cache.SetComputeUniformBufferState(info.constant_buffer_mask, &uniform_buffer_sizes);
    buffer_cache.UnbindComputeStorageBuffers();
    size_t ssbo_index{};
    for (const auto& desc : info.storage_buffers_descriptors) {
        ASSERT(desc.count == 1);
        if (desc.cbuf_index == Shader::Info::WRITE_EXTENTS_CBUF) {
            buffer_cache.BindComputeWriteExtents(ssbo_index, info.write_extent_mask);
        } else {
            buffer_cache.BindComputeStorageBuffer(ssbo_index, desc.cbuf_index, desc.cbuf_offset,
                                                  desc.is_written, desc.indirect_offset,
                                                  desc.write_extent);
        }
        ++ssbo_index;
    }

    texture_cache.SynchronizeDescriptors(true);

    boost::container::small_vector<VideoCommon::ImageViewInOut, 64> views;
    boost::container::small_vector<VideoCommon::SamplerId, 64> samplers;

    const auto& qmd{kepler_compute.launch_description};
    const auto& cbufs{qmd.const_buffer_config};
    const bool via_header_index{qmd.linked_tsc != 0};
    const auto read_handle{[&](const auto& desc, u32 index) {
        if (desc.handle_program != ~0U) {
            // Read by the shader from a storage buffer: computed for this dispatch.
            return TexturePair(VideoCommon::EvaluateTextureHandle(
                                   info, desc.handle_program, gpu_memory,
                                   [&](u32 cbuf) -> GPUVAddr {
                                       return cbuf < cbufs.size() &&
                                                      ((qmd.const_buffer_enable_mask >> cbuf) &
                                                       1) != 0
                                                  ? cbufs[cbuf].Address()
                                                  : GPUVAddr{};
                                   },
                                   device.GetStorageBufferAlignment(),
                                   [&](GPUVAddr address, u64 size) {
                                       // As for draws (GraphicsPipeline::ConfigureImpl).
                                       if (const auto device{gpu_memory.GpuToCpuAddress(address)};
                                           device &&
                                           buffer_cache.IsRegionGpuModified(*device, size)) {
                                           buffer_cache.DownloadMemory(*device, size);
                                       }
                                   },
                                   index),
                               via_header_index);
        }
        ASSERT(((qmd.const_buffer_enable_mask >> desc.cbuf_index) & 1) != 0);
        const u32 index_offset{index << desc.size_shift};
        const u32 offset{desc.cbuf_offset + index_offset};
        const GPUVAddr addr{cbufs[desc.cbuf_index].Address() + offset};
        if constexpr (std::is_same_v<decltype(desc), const Shader::TextureDescriptor&> ||
                      std::is_same_v<decltype(desc), const Shader::TextureBufferDescriptor&>) {
            if (desc.has_secondary) {
                ASSERT(((qmd.const_buffer_enable_mask >> desc.secondary_cbuf_index) & 1) != 0);
                const u32 secondary_offset{desc.secondary_cbuf_offset};
                const GPUVAddr separate_addr{cbufs[desc.secondary_cbuf_index].Address() +
                                             secondary_offset};
                const u32 lhs_raw{gpu_memory.Read<u32>(addr) << desc.shift_left};
                const u32 rhs_raw{gpu_memory.Read<u32>(separate_addr) << desc.secondary_shift_left};
                return TexturePair(lhs_raw | rhs_raw, via_header_index);
            }
        }
        return TexturePair(gpu_memory.Read<u32>(addr), via_header_index);
    }};
    const auto add_image{[&](const auto& desc, bool blacklist) {
        for (u32 index = 0; index < desc.count; ++index) {
            const auto handle{read_handle(desc, index)};
            views.push_back({
                .index = handle.first,
                .blacklist = blacklist,
                .id = {},
            });
        }
    }};
    for (const auto& desc : info.texture_buffer_descriptors) {
        add_image(desc, false);
    }
    for (const auto& desc : info.image_buffer_descriptors) {
        add_image(desc, false);
    }
    for (const auto& desc : info.texture_descriptors) {
        for (u32 index = 0; index < desc.count; ++index) {
            const auto handle{VideoCommon::HandleIsStoragePointer(info, desc, index)
                                  ? VideoCommon::NULL_TEXTURE_HANDLE
                                  : read_handle(desc, index)};
            views.push_back({handle.first});

            VideoCommon::SamplerId sampler = texture_cache.GetSamplerId(handle.second, true);
            samplers.push_back(sampler);
        }
    }
    for (const auto& desc : info.image_descriptors) {
        add_image(desc, desc.is_written);
    }
    texture_cache.FillImageViews(std::span(views.data(), views.size()), true);
    // DUFOLIUM_UPSCALER_TRACE_HASHES=<hex>,... (log only): trace these compute programs at every
    // dispatch from boot on, whatever the frame and whether or not they use shuffles (e.g. boot
    // passes that run before the first present).
    static const std::vector<u64> traced_hashes = [] {
        std::vector<u64> result;
        const char* const value = std::getenv("DUFOLIUM_UPSCALER_TRACE_HASHES");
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
    if (!traced_hashes.empty() &&
        std::ranges::find(traced_hashes, shader_hash) != traced_hashes.end()) [[unlikely]] {
        TraceUpscalerDispatch(GetUpscalerTrace(), info, shader_hash, kepler_compute, gpu_memory,
                              buffer_cache, texture_cache, views);
    }
    if (auto& trace{GetUpscalerTrace()}; trace.enabled && kepler_compute.IsNativeMode()) {
        const u64 frame{trace.frame.load(std::memory_order_relaxed)};
        if (!trace.armed && frame >= trace.first_frame && info.uses_subgroup_shuffles) {
            trace.armed = true;
            trace.armed_frame = frame;
            LOG_INFO(Render_Vulkan, "Upscaler trace armed at frame {} by {:016x}", frame,
                     shader_hash);
        }
        if (trace.armed && frame > trace.armed_frame && frame <= trace.armed_frame + trace.frames) {
            TraceUpscalerDispatch(trace, info, shader_hash, kepler_compute, gpu_memory,
                                  buffer_cache, texture_cache, views);
        }
    }

    if (RecordingSampledTextures() || deferred_bind) {
        sampled_images.clear();
        const size_t first = Shader::NumDescriptors(info.texture_buffer_descriptors) +
                             Shader::NumDescriptors(info.image_buffer_descriptors);
        for (size_t index = first; index < first + Shader::NumDescriptors(info.texture_descriptors);
             ++index) {
            sampled_images.push_back({views[index].index, views[index].id, samplers[index - first]});
        }
    }

    std::optional<size_t> shadow_index;
    size_t image_index{Shader::NumDescriptors(info.texture_buffer_descriptors) +
                       Shader::NumDescriptors(info.image_buffer_descriptors) +
                       Shader::NumDescriptors(info.texture_descriptors)};
    written_images.clear();
    for (const auto& desc : info.image_descriptors) {
        for (u32 i = 0; i < desc.count; ++i, ++image_index) {
            if (desc.is_written) {
                written_images.push_back(views[image_index].id);
            }
            const auto& view{texture_cache.GetImageView(views[image_index].id)};
            if (!desc.is_byte_addressed || view.format != PixelFormat::R16_FLOAT) {
                continue;
            }
            if (shadow_index || !kepler_compute.IsNativeMode() ||
                kepler_compute.GetIndirectComputeAddress() || desc.count != 1 ||
                desc.is_read || !desc.is_written || desc.type != Shader::TextureType::Color2D ||
                desc.format != Shader::ImageFormat::R32_UINT || info.uses_global_memory) {
                throw Shader::RuntimeError("Unsupported packed R16 surface dispatch or unbounded global access");
            }
            shadow_index = image_index;
        }
    }
    if (shadow_index) {
        const auto max_dim{device.GetMaxComputeWorkGroupCount()};
        if (qmd.grid_dim_x == 0 || qmd.grid_dim_y == 0 || qmd.grid_dim_z == 0 ||
            qmd.grid_dim_x > max_dim[0] || qmd.grid_dim_y > max_dim[1] ||
            qmd.grid_dim_z > max_dim[2]) {
            throw Shader::RuntimeError("Invalid packed R16 surface dispatch dimensions");
        }
        const auto& target_view{texture_cache.GetImageView(views[*shadow_index].id)};
        const auto* target{target_view.BackingImage()};
        if (!target) {
            throw Shader::RuntimeError("Unknown packed R16 surface backing");
        }
        const auto target_ranges{ByteAddressedMappedRanges(gpu_memory, target->gpu_addr,
                                                          target->guest_size_bytes)};
        for (size_t i = 0; i < views.size(); ++i) {
            if (i == *shadow_index) {
                continue;
            }
            const auto& view{texture_cache.GetImageView(views[i].id)};
            if (view.IsBuffer()) {
                continue;
            }
            const auto* image{view.BackingImage()};
            if (!image) {
                throw Shader::RuntimeError("Unknown packed R16 surface peer image at binding {}", i);
            }
            for (const auto& a : target_ranges) {
                for (const auto& b : ByteAddressedMappedRanges(gpu_memory, image->gpu_addr,
                                                               image->guest_size_bytes)) {
                    if (a.Overlaps(b)) {
                        throw Shader::RuntimeError("Aliased packed R16 surface peer image at binding {}", i);
                    }
                }
            }
        }
        image_index = Shader::NumDescriptors(info.texture_buffer_descriptors) +
                      Shader::NumDescriptors(info.image_buffer_descriptors) +
                      Shader::NumDescriptors(info.texture_descriptors);
        for (const auto& desc : info.image_descriptors) {
            for (u32 i = 0; i < desc.count; ++i, ++image_index) {
                if (image_index != *shadow_index) {
                    static_cast<void>(texture_cache.GetImageView(views[image_index].id)
                        .StorageView(desc.type, desc.format, desc.is_byte_addressed));
                }
            }
        }
        shadow = texture_runtime.CreateByteAddressedShadow(target_view);
    }

    buffer_cache.UnbindComputeTextureBuffers();
    size_t index{};
    const auto add_buffer{[&](const auto& desc) {
        constexpr bool is_image = std::is_same_v<decltype(desc), const ImageBufferDescriptor&>;
        for (u32 i = 0; i < desc.count; ++i) {
            bool is_written{false};
            if constexpr (is_image) {
                is_written = desc.is_written;
            }
            ImageView& image_view = texture_cache.GetImageView(views[index].id);
            PixelFormat format{image_view.format};
            if constexpr (is_image) {
                if (const auto explicit_format{PixelFormatFromImageFormat(desc.format)}) {
                    format = *explicit_format;
                }
            }
            buffer_cache.BindComputeTextureBuffer(index, image_view.GpuAddr(),
                                                  image_view.BufferSize(), format,
                                                  is_written, is_image);
            ++index;
        }
    }};
    std::ranges::for_each(info.texture_buffer_descriptors, add_buffer);
    std::ranges::for_each(info.image_buffer_descriptors, add_buffer);

    // DUFOLIUM_ASYNC_COMPUTE_SKIP: decided before the bindings below mark the outputs written.
    // Only a native dispatch whose every output already holds shader results is skipped (a pass
    // the game runs every frame); one with global stores or a byte-addressed shadow waits.
    if (!is_built.load(std::memory_order::relaxed) && kepler_compute.IsNativeMode() &&
        pipelines.AsyncComputeSkipEnabled()) {
        const bool outputs_hold_shader_results =
            !shadow && !info.stores_global_memory &&
            std::ranges::all_of(written_images,
                                [&](VideoCommon::ImageViewId id) {
                                    return texture_cache.StorageViewHoldsShaderWrites(id);
                                }) &&
            buffer_cache.ComputeWritesHoldGpuData();
        if (pipelines.SkipUnbuiltDispatch(*this, outputs_hold_shader_results)) {
            return ConfigureResult::Skipped;
        }
    }

    buffer_cache.UpdateComputeBuffers();
    if (VideoCommon::Nx2GpuMarkStats::Enabled()) [[unlikely]] {
        // DUFOLIUM_PROTECT_STATS (log only): names the shader on the compute binds line.
        VideoCommon::Nx2GpuMarkStats::CurrentComputeShader() = shader_hash;
    }
    buffer_cache.BindHostComputeBuffers();
    if (buffer_cache.any_buffer_uploaded) {
        buffer_cache.runtime.PostCopyBarrier();
        buffer_cache.any_buffer_uploaded = false;
    }

    RescalingPushConstant rescaling;
    const VideoCommon::SamplerId* samplers_it{samplers.data()};
    const VideoCommon::ImageViewInOut* views_it{views.data()};
    if (!shadow) {
        PushImageDescriptors(texture_cache, guest_descriptor_queue, info, rescaling, samplers_it,
                             views_it);
    } else {
        auto sampled_info{info};
        sampled_info.image_descriptors.clear();
        PushImageDescriptors(texture_cache, guest_descriptor_queue, sampled_info, rescaling,
                             samplers_it, views_it);
        for (const auto& desc : info.image_descriptors) {
            bool is_rescaled{};
            for (u32 i = 0; i < desc.count; ++i) {
                const size_t view_index{static_cast<size_t>(views_it - views.data())};
                auto& view{texture_cache.GetImageView((views_it++)->id)};
                const VkImageView storage{view_index == *shadow_index ? shadow->view :
                    view.StorageView(desc.type, desc.format, desc.is_byte_addressed)};
                guest_descriptor_queue.AddImage(storage);
                is_rescaled |= texture_cache.IsRescaling(view);
            }
            rescaling.PushImage(is_rescaled);
        }
    }

    if (info.route_miss_counter_words != 0) {
        // DUFOLIUM_ROUTE_MISS_LOG: the counter binding, after the images (DescriptorLayoutBuilder).
        RouteMissCounters::Instance().Bind(device, texture_runtime.memory_allocator,
                                           guest_descriptor_queue, shader_hash,
                                           info.route_miss_counter_words, route_miss_offset);
    }

    if (guest_descriptor_queue.UpdateCount() != num_descriptor_entries) {
        LOG_CRITICAL(Render_Vulkan, "Compute descriptor count mismatch: expected {}, got {}",
                     num_descriptor_entries, guest_descriptor_queue.UpdateCount());
        return ConfigureResult::Failed;
    }

    if (!is_built.load(std::memory_order::relaxed)) {
        // Wait for the pipeline to be built
        MarkBuildWanted();
        scheduler.Record([this](vk::CommandBuffer) {
            const auto begin = std::chrono::steady_clock::now();
            RunBuild(true);
            {
                std::unique_lock lock{build_mutex};
                build_condvar.wait(lock, [this] { return is_built.load(std::memory_order::relaxed); });
            }
            const auto waited = std::chrono::steady_clock::now() - begin;
            if (waited > std::chrono::milliseconds{50}) {
                LOG_INFO(Render_Vulkan, "Compute dispatch waited {:.1f} ms for pipeline {:016x}",
                         std::chrono::duration<double, std::milli>(waited).count(), shader_hash);
            }
        });
    }

    // Log compute pipeline binding
    if (GPU::Logging::IsActive() &&
        Settings::values.gpu_log_vulkan_calls.GetValue()) {
        GPU::Logging::GPULogger::GetInstance().LogPipelineBind(true, "compute pipeline");
    }

    const DescriptorUpdateEntry* const descriptor_data{guest_descriptor_queue.UpdateData()};
    VkDeviceSize descriptor_buffer_offset{};
    u32 descriptor_buffer_chunk{};
    if (uses_descriptor_buffer) {
        const DescriptorBufferRing::Allocation alloc{
            descriptor_buffer_ring.Allocate(scheduler, descriptor_buffer_layout.size)};
        if (!alloc.host) {
            LOG_DEBUG(Render_Vulkan, "Failed to reserve descriptor memory, skipping dispatch");
            return ConfigureResult::Failed;
        }
        WriteDescriptorBuffer(device, descriptor_buffer_layout, descriptor_data, alloc.host);
        descriptor_buffer_offset = alloc.offset;
        descriptor_buffer_chunk = alloc.chunk;
    }

    const bool bind_descriptor_buffer{
        uses_descriptor_buffer &&
        (deferred_bind || scheduler.UpdateDescriptorBufferChunk(descriptor_buffer_chunk))};

    if (shadow) {
        image_index = Shader::NumDescriptors(info.texture_buffer_descriptors) +
                      Shader::NumDescriptors(info.image_buffer_descriptors) +
                      Shader::NumDescriptors(info.texture_descriptors);
        for (const auto& desc : info.image_descriptors) {
            for (u32 i = 0; i < desc.count; ++i, ++image_index) {
                if (desc.is_written) {
                    texture_cache.MarkStorageWrite(views[image_index].id);
                }
            }
        }
    }

    const bool is_rescaling = !info.texture_descriptors.empty() || !info.image_descriptors.empty();
    auto bind = [this, &scheduler, descriptor_data, is_rescaling, descriptor_buffer_offset,
                      descriptor_buffer_chunk, bind_descriptor_buffer,
                      rescaling_data = rescaling.Data()](vk::CommandBuffer cmdbuf) {
        if (bind_descriptor_buffer) {
            const VkDescriptorBufferBindingInfoEXT binding_info{
                descriptor_buffer_ring.BindingInfo(descriptor_buffer_chunk)};
            cmdbuf.BindDescriptorBuffersEXT(binding_info);
        }
        if (!pipeline) {
            return;
        }
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline);
        scheduler.SetComputeDescriptorSetMissing(false);
        if (!descriptor_set_layout) {
            return;
        }
        if (is_rescaling) {
            cmdbuf.PushConstants(*pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                 RESCALING_LAYOUT_WORDS_OFFSET, sizeof(rescaling_data),
                                 rescaling_data.data());
        }
        if (uses_descriptor_buffer) {
            const u32 buffer_index{};
            cmdbuf.SetDescriptorBufferOffsetsEXT(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline_layout,
                                                 0, buffer_index, descriptor_buffer_offset);
        } else if (uses_push_descriptor) {
            cmdbuf.PushDescriptorSetWithTemplateKHR(*descriptor_update_template, *pipeline_layout,
                                                    0, descriptor_data);
        } else {
            const VkDescriptorSet descriptor_set{descriptor_allocator.Commit()};
            scheduler.SetComputeDescriptorSetMissing(descriptor_set == VK_NULL_HANDLE);
            if (descriptor_set == VK_NULL_HANDLE) {
                return;
            }
            const vk::Device& dev{device.GetLogical()};
            dev.UpdateDescriptorSet(descriptor_set, *descriptor_update_template, descriptor_data);
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline_layout, 0,
                                      descriptor_set, nullptr);
        }
    };
    if (deferred_bind) {
        *deferred_bind = std::move(bind);
    } else {
        scheduler.Record(std::move(bind));
    }
    return ConfigureResult::Ready;
}

} // namespace Vulkan
