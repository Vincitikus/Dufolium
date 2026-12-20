// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <utility>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <span>

#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "common/thread_worker.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_descriptor_buffer.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCore {
class ShaderNotify;
}

namespace Vulkan {

class Device;
class PipelineStatistics;
class Scheduler;
class PipelineCache;

class ComputePipeline {
public:
    explicit ComputePipeline(const Device& device, Scheduler& scheduler, vk::PipelineCache& pipeline_cache,
                             DescriptorPool& descriptor_pool,
                             GuestDescriptorQueue& guest_descriptor_queue,
                             DescriptorBufferRing& descriptor_buffer_ring,
                             Common::ThreadWorker* thread_worker,
                             PipelineStatistics* pipeline_statistics,
                             VideoCore::ShaderNotify* shader_notify, const Shader::Info& info,
                             vk::ShaderModule spv_module, u64 shader_hash);

    ComputePipeline& operator=(ComputePipeline&&) noexcept = delete;
    ComputePipeline(ComputePipeline&&) noexcept = delete;

    ComputePipeline& operator=(const ComputePipeline&) = delete;
    ComputePipeline(const ComputePipeline&) = delete;

    using BindCommand = std::function<void(vk::CommandBuffer)>;

    enum class ConfigureResult {
        Ready,
        Failed,
        /// DUFOLIUM_ASYNC_COMPUTE_SKIP: the pipeline is still building and the dispatch is
        /// skipped (PipelineCache::SkipUnbuiltDispatch); nothing was bound or marked written.
        Skipped,
    };

    [[nodiscard]] ConfigureResult Configure(Tegra::Engines::KeplerCompute& kepler_compute,
                                            Tegra::MemoryManager& gpu_memory,
                                            Scheduler& scheduler, BufferCache& buffer_cache,
                                            TextureCache& texture_cache,
                                            TextureCacheRuntime& texture_runtime,
                                            PipelineCache& pipelines,
                                            std::optional<ByteAddressedShadow>& shadow,
                                            BindCommand* deferred_bind = nullptr);

    /// Moves its build to the front of the worker queue (once) and waits up to `timeout`.
    /// @return True when the pipeline is built.
    [[nodiscard]] bool WaitBuilt(std::chrono::microseconds timeout);

    /// True the first time it is called, so a dispatch's wait for this build is logged once.
    [[nodiscard]] bool FirstWaitForBuild() noexcept {
        return !std::exchange(wait_logged, true);
    }

    static constexpr u64 Upscale1440pShader = 0x6bd913e1f34e83ebULL;
    [[nodiscard]] bool CanReplaceNetworkUpscale() const;

    bool IsBound() const noexcept {
        return static_cast<bool>(pipeline);
    }

    [[nodiscard]] bool IsBuilt() const noexcept {
        return is_built.load(std::memory_order::acquire);
    }

    /// Whether a dispatch binds sampled textures or storage images (the texture cache's work).
    [[nodiscard]] bool HasImageDescriptors() const noexcept {
        return !info.texture_descriptors.empty() || !info.image_descriptors.empty();
    }

    [[nodiscard]] u64 ShaderHash() const noexcept {
        return shader_hash;
    }

    /// Storage images written by the last configured dispatch
    [[nodiscard]] std::span<const VideoCommon::ImageViewId> WrittenImages() const noexcept {
        return written_images;
    }

    struct SampledImage {
        u32 tic;
        VideoCommon::ImageViewId id;
        VideoCommon::SamplerId sampler;
    };

    /// The textures sampled by the last configured dispatch, kept while a sampled frame dump runs.
    [[nodiscard]] std::span<const SampledImage> SampledImages() const noexcept {
        return sampled_images;
    }

    /// Advances the frame window of DUFOLIUM_UPSCALER_TRACE
    static void TickUpscalerTrace();

    /// Whether no build of this pipeline is left queued on a worker thread, which holds it
    [[nodiscard]] bool IsBuildTaskDone() const noexcept {
        return build_tasks_queued.load(std::memory_order::acquire) == 0;
    }

    /// DUFOLIUM_PRECACHE_DRIVER_PROBE: while Probing on this thread, a build asks the driver
    /// for its cached pipeline only (FAIL_ON_PIPELINE_COMPILE_REQUIRED) and leaves Hit or Miss.
    enum class Probe : u8 { Off, Probing, Hit, Miss, Error };
    static inline thread_local Probe probe{Probe::Off};

private:
    /// Builds the pipeline once, on whichever thread gets here first.
    void RunBuild(bool urgent);
    static bool ComputeBuildWantedEnabled();
    /// A dispatch waits for this build (DUFOLIUM_COMPUTE_BUILD_WANTED).
    void MarkBuildWanted();

    const Device& device;
    vk::PipelineCache& pipeline_cache;
    GuestDescriptorQueue& guest_descriptor_queue;
    DescriptorBufferRing& descriptor_buffer_ring;
    Shader::Info info;
    u64 shader_hash{};
    /// DUFOLIUM_ROUTE_MISS_LOG: this pipeline's region of the route miss counters (~0U unset).
    u32 route_miss_offset{~0U};
    u32 num_descriptor_entries{};
    boost::container::small_vector<VideoCommon::ImageViewId, 8> written_images;
    std::vector<SampledImage> sampled_images;

    VideoCommon::ComputeUniformBufferSizes uniform_buffer_sizes{};

    vk::ShaderModule spv_module;
    vk::DescriptorSetLayout descriptor_set_layout;
    bool uses_push_descriptor{false};
    bool uses_descriptor_buffer{false};
    DescriptorBufferLayout descriptor_buffer_layout;
    DescriptorAllocator descriptor_allocator;
    vk::PipelineLayout pipeline_layout;
    vk::DescriptorUpdateTemplate descriptor_update_template;
    vk::Pipeline pipeline;

    std::function<void()> build_task;
    std::atomic_bool build_claimed{false};
    /// Build tasks of this pipeline still queued on a worker (the first one, and the front one
    /// WaitBuilt may add): the worker holds the pipeline until they are done.
    std::atomic<u32> build_tasks_queued{0};
    Common::ThreadWorker* build_worker{};
    bool build_kicked{};
    std::atomic_bool build_wanted{};
    bool wait_logged{};
    std::condition_variable build_condvar;
    std::mutex build_mutex;
    std::atomic_bool is_built{false};
};

} // namespace Vulkan
