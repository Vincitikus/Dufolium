// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <deque>
#include <optional>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include "common/container/unordered_map.h"
#include <vector>

#include "common/common_types.h"
#include "common/thread_worker.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"
#include "video_core/bounded_store.h"
#include "video_core/evicted_pointer_slots.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/vk_file_stages.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache_prebuild.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/shader_cache.h"

namespace Core {
class System;
}

namespace Shader::IR {
struct Program;
}

namespace VideoCore {
class ShaderNotify;
}

namespace Vulkan {

using Maxwell = Tegra::Engines::Maxwell3D::Regs;

struct ComputePipelineCacheKey {
    u64 unique_hash;
    u32 shared_memory_size;
    std::array<u32, 3> workgroup_size;

    size_t Hash() const noexcept;

    bool operator==(const ComputePipelineCacheKey& rhs) const noexcept;

    bool operator!=(const ComputePipelineCacheKey& rhs) const noexcept {
        return !operator==(rhs);
    }
};
static_assert(std::has_unique_object_representations_v<ComputePipelineCacheKey>);
static_assert(std::is_trivially_copyable_v<ComputePipelineCacheKey>);
static_assert(std::is_trivially_constructible_v<ComputePipelineCacheKey>);

} // namespace Vulkan

namespace std {

template <>
struct hash<Vulkan::ComputePipelineCacheKey> {
    size_t operator()(const Vulkan::ComputePipelineCacheKey& k) const noexcept {
        return k.Hash();
    }
};

} // namespace std

namespace Vulkan {

class ComputePipeline;
class DescriptorPool;
class Device;
class PipelineStatistics;
class RenderPassCache;
class Scheduler;

using VideoCommon::ShaderInfo;

struct ShaderPools {
    void ReleaseContents() {
        flow_block.ReleaseContents();
        block.ReleaseContents();
        inst.ReleaseContents();
    }

    Shader::ObjectPool<Shader::IR::Inst> inst{8192};
    Shader::ObjectPool<Shader::IR::Block> block{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_block{32};
};

struct ComputePipelineCacheEntry {
    std::unique_ptr<ComputePipeline> pipeline;
    std::string failure;
    /// Constant buffer slots that were null pointers at translation (see NullStoragePointerSlots)
    std::vector<Shader::StoragePointerSlot> null_pointer_slots;
    /// Constant buffer slots bound as storage buffer pointers (see MappedStoragePointerKeys)
    std::vector<u64> mapped_pointers;
    /// Rebuild of this entry that is still compiling on a worker.
    std::unique_ptr<ComputePipelineCacheEntry> pending_rebuild;
    /// When the pending rebuild above started, for swap-in timing logs.
    std::chrono::steady_clock::time_point pending_rebuild_started{};
    u32 rebuilds{};

    [[nodiscard]] ComputePipeline* Get(bool native, GPUVAddr address,
                                       const ComputePipelineCacheKey& key) const;
};

class PipelineCache : public VideoCommon::ShaderCache {
public:
    explicit PipelineCache(Tegra::MaxwellDeviceMemoryManager& device_memory_, const Device& device,
                           Scheduler& scheduler, DescriptorPool& descriptor_pool,
                           GuestDescriptorQueue& guest_descriptor_queue,
                           DescriptorBufferRing& descriptor_buffer_ring,
                           RenderPassCache& render_pass_cache, BufferCache& buffer_cache,
                           TextureCache& texture_cache, VideoCore::ShaderNotify& shader_notify_);
    ~PipelineCache();

    [[nodiscard]] GraphicsPipeline* CurrentGraphicsPipeline();

    void TickFrame();
    /// DUFOLIUM_TEST_PIPELINE_HEAP_METER: one line of the live graphics pipelines' bytes.
    void LogPipelineHeap();

    [[nodiscard]] ComputePipeline* CurrentComputePipeline(u64& native_key);

    /// DUFOLIUM_ASYNC_COMPUTE_SKIP=1 (boot, default off): a Switch 2 dispatch whose compute
    /// pipeline is still building may be skipped instead of waiting without a limit.
    [[nodiscard]] static bool AsyncComputeSkipEnabled();

    /// Whether a native dispatch whose compute pipeline is still building is skipped. Skipping
    /// leaves its outputs as they are, which costs a frame of its work only when shaders wrote
    /// them before (a pass the game runs every frame); otherwise the dispatch waits as before.
    /// It waits first within this frame's native wait budget (as Bounded draws do), and skips at
    /// once with native_async_draws = Skip.
    /// @param outputs_hold_shader_results Every buffer byte the dispatch writes holds GPU writes,
    ///                                    and every image level it writes holds storage writes.
    [[nodiscard]] bool SkipUnbuiltDispatch(ComputePipeline& pipeline,
                                           bool outputs_hold_shader_results);

    void LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                           const VideoCore::DiskResourceLoadCallback& callback);

private:
    [[nodiscard]] GraphicsPipeline* CurrentGraphicsPipelineSlowPath();

    /// Returns `pipeline` when it is built or its draw must wait for it, nullptr when the draw
    /// may be skipped while it builds (asynchronous shaders, CanDiscardPendingDraw).
    [[nodiscard]] GraphicsPipeline* BuiltPipeline(GraphicsPipeline* pipeline) noexcept;

    std::unique_ptr<GraphicsPipeline> CreateGraphicsPipeline(
        const VideoCommon::EvictedPointerSlots::Slots* keep_pointers = nullptr);

    /// DUFOLIUM_TEST_KEEP_EVICTED_SPIRV: builds the current key's pipeline again from what an
    /// idle-evicted one kept, on a worker, without translating its shaders.
    std::unique_ptr<GraphicsPipeline> RebuildGraphicsPipeline(KeptGraphicsStages kept);

    /// Builds one of the game files' stages as a split-stage library (FileStages).
    std::optional<FileStages::BuildResult> BuildFileStage(const FileStages::BuildInput& input,
                                                         std::string& reason);

    /// After the files' stages are built before the game starts: every recorded pipeline whose
    /// stages they emitted is built through the driver's pipeline cache with its libraries, then
    /// dropped (DUF-115), keeping the SPIR-V hashes it linked from (DUF-123). Full-path records'
    /// pipelines go into the graphics map. Returns when done or `stop_loading`.
    void BuildRecordedPipelines(std::stop_token stop_loading,
                                const VideoCore::DiskResourceLoadCallback& callback);

    void WarnKeptPointer(size_t program, u64 slot) const;

    /// PERF-4: the SPIR-V a translation emitted, per stage (5 shader stages, then a mesh
    /// emulation's vertex shader). With `only`, CreateGraphicsPipeline stops there and builds
    /// nothing (it returns null; `translated` tells). Needs inline emission (no emit pools).
    struct StageSpirvOut {
        static constexpr size_t Stages = 6;
        bool only{};
        bool translated{};
        std::array<u64, Stages> hashes{};
        std::array<std::vector<u32>, Stages>* code{}; ///< Filled when set
    };

    std::unique_ptr<GraphicsPipeline> CreateGraphicsPipeline(
        ShaderPools& pools, const GraphicsPipelineCacheKey& key,
        std::span<Shader::Environment* const> envs, PipelineStatistics* statistics,
        bool build_in_parallel, std::shared_ptr<ShaderPools> emit_pools = nullptr,
        std::unique_ptr<EmissionBudget::Reservation> reservation = nullptr,
        StageSpirvOut* spirv_out = nullptr);

    /// What the boot kept of a full-path pipeline kept for play (DUF-123), by key hash.
    struct BootKeptEntry {
        std::array<u64, StageSpirvOut::Stages> spirv_hashes{}; ///< Mode 2 only
        std::array<u8, 6> full_stages{};
        std::array<u64, 6> full_keys{};
        std::array<u64, 6> full_variants{};
        u32 records{}; ///< Full-path records with this key
    };
    /// PERF-4, mode 2, GPU thread at the first draw of a boot-kept pipeline: translates the
    /// draw's stages and compares their SPIR-V with the boot build's. False when it must not be
    /// reused (logged, the first mismatches dumped).
    bool VerifyBootKept(GraphicsPipeline& pipeline, const BootKeptEntry* entry);
    /// The boot build's SPIR-V of a kept pipeline, translated again from the game files.
    bool BootKeptSpirv(const BootKeptEntry& entry, StageSpirvOut& out);

    struct FilledNullPointerSlot {
        u32 bank{};
        u32 offset{};
        GPUVAddr address{};
        std::optional<u32> indirect{};

        [[nodiscard]] std::string Name() const {
            return indirect ? fmt::format("c{}[{:#x}][{:#x}]", bank, offset, *indirect)
                            : fmt::format("c{}[{:#x}]", bank, offset);
        }
    };
    [[nodiscard]] std::optional<FilledNullPointerSlot> StaleNullPointerSlot(
        const ComputePipelineCacheEntry& entry) const;

    /// Translates the current compute program, binding the pointers in keep_pointers whatever
    /// their slots hold now (see GenericEnvironment::KeepStoragePointers)
    ComputePipelineCacheEntry CreateComputePipeline(const ComputePipelineCacheKey& key,
                                                    const ShaderInfo* shader,
                                                    std::span<const u64> keep_pointers = {},
                                                    bool build_pipeline = true);

    ComputePipelineCacheEntry CreateComputePipeline(ShaderPools& pools,
                                                     const ComputePipelineCacheKey& key,
                                                     Shader::Environment& env,
                                                     PipelineStatistics* statistics,
                                                     bool build_in_parallel,
                                                     bool build_pipeline = true);

    void SerializeVulkanPipelineCache(const std::filesystem::path& filename,
                                      const vk::PipelineCache& pipeline_cache, u32 cache_version);

    vk::PipelineCache LoadVulkanPipelineCache(const std::filesystem::path& filename,
                                              u32 expected_cache_version);

    void QueueVulkanPipelineCacheFlush();

    /// Queues one write of the driver pipeline cache file on the serialization thread, with no
    /// throttle. For the end of a precache: its builds never reach the timed flush, which counts
    /// only pipelines built during play.
    void QueueVulkanPipelineCacheSave();

    /// DUFOLIUM_TEST_PIPELINE_CACHE_REBASE: queues RebaseVulkanPipelineCache on the
    /// serialization thread. `when` names the moment in the counter line.
    void QueueVulkanPipelineCacheRebase(const char* when);

    /// Replaces the main pipeline cache object by one made from its own data and destroys the
    /// old one, so the driver lets go of programs no live pipeline holds. Serialization thread.
    void RebaseVulkanPipelineCache(const char* when);

    /// One build of the shader precache: builds a pipeline and destroys it, true when it built.
    struct PrecacheJob {
        u64 graphics_hash{}; ///< The cached graphics pipeline it builds, 0 for a compute program
        Common::UniqueFunction<bool> build;
    };

    /// Shader precache before the game starts (precache_shaders), on every CPU thread: the cached
    /// graphics pipelines this boot skipped (`jobs`; `precached` holds those built by earlier
    /// precaches) and the compute programs of the title's precache file (made from the game files,
    /// missing reads guessed) are built, then thrown away. They only fill the driver's shader
    /// cache, so a later build of the same pipeline finds the driver's work done. Reports progress
    /// through `callback` and returns when it is done, skipped from the loading screen or the load
    /// is stopped.
    /// DUFOLIUM_PRECACHE_DRIVER_PROBE: whether the driver's cache still has a few precache builds.
    void ProbeDriverWarm(const std::filesystem::path& warm_file);
    void PrecacheShaders(u64 title_id, std::vector<PrecacheJob> jobs,
                         std::unordered_set<u64> precached, std::stop_token stop_loading,
                         const VideoCore::DiskResourceLoadCallback& callback);

    const Device& device;
    Scheduler& scheduler;
    DescriptorPool& descriptor_pool;
    GuestDescriptorQueue& guest_descriptor_queue;
    DescriptorBufferRing& descriptor_buffer_ring;
    RenderPassCache& render_pass_cache;
    BufferCache& buffer_cache;
    TextureCache& texture_cache;
    VideoCore::ShaderNotify& shader_notify;
    bool use_asynchronous_shaders{};
    bool use_vulkan_pipeline_cache{};
    const size_t num_pipeline_workers;
    EmissionBudget emission_budget;
    /// Before the pipelines, so the libraries outlive every pipeline linked from them.
    PipelineLibraries pipeline_libraries;
    std::unique_ptr<FileStages> file_stages;

    GraphicsPipelineCacheKey graphics_key{};
    GraphicsPipeline* current_pipeline{};
    // DUFOLIUM_PERF_ATTR_TYPE_MASK: the key's attribute types as the registers gave them while
    // the key holds them masked, and the current vertex program's mask.
    u64 attr_raw{};
    bool attr_masked{};
    u64 attr_program{};
    u64 attr_generation{};
    u64 attr_keep{~u64{0}};
    u64 attr_draws{};
    u64 attr_masked_draws{};

    u64 frame_count{};
    /// Wait budget of native draws for unbuilt pipelines left in this frame, in microseconds
    /// (native_async_draws = Bounded). Only touched on the GPU thread; reset in TickFrame.
    s64 native_wait_budget_us{8000};
    /// DUFOLIUM_SCENE_DRAWS_WAIT_FRAME_MS: what is left of this frame's scene-draw wait budget.
    s64 scene_frame_left_us{1'000'000}; // Above the 1 s cap until the first frame ends
    struct SceneFrameStats {
        u32 waits{};
        u32 ran_out{};
        u32 skipped{}; ///< Skipped at once: the frame's budget was spent
        s64 spent_us{};
        std::chrono::steady_clock::time_point window{};
    } scene_frame_stats;
    s64 native_wait_used_us{}; ///< Budget spent since the last 10 s log line.

public:
    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER: driver GPU memory freed per evicted graphics pipeline,
    /// from the process's kgsl total read around destroy batches; nullopt before a batch.
    [[nodiscard]] std::optional<u64> MeasuredPipelineBytes() const {
        if (pipeline_destroys_measured == 0) {
            return std::nullopt;
        }
        return pipeline_destroyed_bytes / pipeline_destroys_measured;
    }
    [[nodiscard]] size_t LibraryCount() const {
        return pipeline_libraries.Count();
    }
    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q9: host heap this cache's structures hold, from sizes
    /// they keep (sizeof() times counts where marked approx). GPU thread.
    struct HostHeapCensus {
        u64 kept_live_spirv{};      ///< GraphicsPipeline::KeptLiveBytes (live pipelines' zstd)
        u64 kept_evicted_spirv{};   ///< kept_stages.Bytes() (idle-evicted pipelines)
        size_t kept_evicted{};
        size_t graphics{};          ///< graphics_cache entries
        size_t compute{};           ///< compute_cache entries
        size_t evicted_waiting{};   ///< evicted_pipelines + retired_compute_pipelines
        u64 pipeline_objects{};     ///< approx: sizeof() of each pipeline object, not its heap
        bool has_file_stages{};
        FileStages::HeapCensus file_stages{};
    };
    [[nodiscard]] HostHeapCensus ReadHostHeapCensus();

private:
    /// Full-path pipelines built at boot from the records (DUF-123), until a draw uses or the
    /// eviction drops them.
    std::unordered_set<const GraphicsPipeline*> boot_kept;
    std::unordered_set<u64> boot_full_built; ///< key hashes of full pipelines the boot built
    std::unordered_map<u64, BootKeptEntry> boot_kept_entries; ///< PERF-4, by key hash
    /// Key hashes whose first unlinked draw waited for the library job (DUF-140).
    std::unordered_set<u64> stage_waited_pipelines;
    size_t boot_full_skipped{};              ///< full-path records with another record's key
    size_t boot_kept_total{};
    u64 boot_kept_drawn{};
    std::chrono::steady_clock::time_point boot_link_logged{};
    std::array<u64, 2> boot_link_counts{};
    void LogBootLinks() const;

    ::Common::unordered_map<ComputePipelineCacheKey, ComputePipelineCacheEntry> compute_cache;
    /// DUFOLIUM_PRECACHE_LOCAL_COMPUTE: one disk cache record of each compute program play has
    /// answers for, kept by LoadDiskResources for PrecacheShaders (programs the precache file
    /// lacks get their answered variants built from it). Cleared after use.
    std::unordered_map<u64, std::pair<ComputePipelineCacheKey, VideoCommon::FileEnvironment>>
        local_answered_compute;
    /// Replaced compute pipelines, destroyed once the GPU and their queued build are done with
    /// them (tick, pipeline)
    std::deque<std::pair<u64, std::unique_ptr<ComputePipeline>>> retired_compute_pipelines;
    ::Common::unordered_map<GraphicsPipelineCacheKey, std::unique_ptr<GraphicsPipeline>> graphics_cache;

    ShaderPools main_pools;
    std::mutex spare_pools_mutex;
    std::vector<std::shared_ptr<ShaderPools>> spare_pools;

    Shader::Profile profile;
    u32 cache_version{};
    /// Versions a new cache of cache_version starts from, newest first: with a PERF mode, this
    /// build's cache without it, then CompatibleVulkanPipelineCacheVersions (PERF-19b).
    std::vector<u32> carry_versions;
    /// cache_version without the PERF modes.
    u32 base_cache_version{};
    Shader::HostTranslateInfo host_info;

    std::filesystem::path pipeline_cache_filename;

    /// Key hashes of the graphics pipelines in the disk cache. Only those a recent session used
    /// (used_pipelines) are built at boot; the rest are built when first needed, and not stored
    /// again. Each built pipeline holds driver memory (title 1: 6.5k cached, a quarter used).
    std::unordered_set<u64> disk_pipelines;
    std::unordered_map<u64, u8> used_pipelines; ///< Key hash -> sessions since it was last used
    std::unordered_set<const GraphicsPipeline*> used_this_session;
    /// Evicted pipelines (DUFOLIUM_TEST_IDLE_PIPELINES_S): key hashes of those used this session
    /// (still saved as used), and the pipelines waiting for the GPU tick last recorded in.
    std::unordered_set<u64> used_and_evicted;
    std::deque<std::pair<u64, std::unique_ptr<GraphicsPipeline>>> evicted_pipelines;
    /// DUFOLIUM_TEST_IDLE_PIPELINES_S: key hashes evicted for idleness, and how many of them a
    /// draw made again. `idle_passes` holds the frame count and the clock of each pass, oldest
    /// first: the age is in seconds, and last uses are stamped in frames.
    void EvictIdlePipelines(u64 idle_seconds);
    std::deque<std::pair<u64, u64>> idle_passes; ///< frame count, presenting time in ns
    std::chrono::steady_clock::time_point idle_last_pass{};
    u64 idle_active_ns{};
    u64 idle_count_line_ns{};
    std::unordered_set<u64> idle_evicted;
    u64 idle_evicted_total{};
    u64 idle_drawn_again{};
    u64 idle_again_ns{};
    u64 idle_again_longest_ns{};
    /// DUFOLIUM_TEST_PVTMEM_REMAKE: frame of the first tick after the cache rebase (0 = not yet),
    /// pipelines of the growth window evicted so far, and those waiting for the GPU (destroyed
    /// apart from the others so the GPU memory they free is read alone).
    u64 pvtmem_rebase_frame{};
    u64 pvtmem_evicted_total{};
    bool pvtmem_window_logged{};
    std::deque<std::pair<u64, std::unique_ptr<GraphicsPipeline>>> pvtmem_evicted;
    void DestroyFreePvtmemPipelines();
    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER: kgsl freed by destroy batches of evicted pipelines.
    u64 pipeline_destroyed_bytes{};
    u64 pipeline_destroys_measured{};
    /// Destroys the evicted pipelines the GPU is done with (measured with the meter on).
    void DestroyFreeEvictedPipelines();
    /// DUFOLIUM_TEST_KEEP_EVICTED_SPIRV: the SPIR-V and stage infos of idle-evicted pipelines.
    VideoCommon::BoundedStore<GraphicsPipelineCacheKey, KeptGraphicsStages> kept_stages{
        GraphicsPipeline::KeepEvictedSpirvBytes()};
    u64 kept_added{};         ///< Since the last idle line
    u64 kept_without_spirv{}; ///< Evicted with nothing kept (built before the switch read)
    u64 rebuilt_from_kept{};  ///< Since the last idle line
    u64 rebuilt_from_kept_total{};
    /// DUFOLIUM_TEST_DESCRIPTOR_IDLE_TRIM_S: frame count and clock of each trim pass, oldest first.
    void TrimIdleDescriptorSets(u64 idle_seconds);
    std::deque<std::pair<u64, std::chrono::steady_clock::time_point>> trim_passes;
    std::filesystem::path used_pipelines_filename;
    std::chrono::steady_clock::time_point used_pipelines_saved{};
    void SaveUsedPipelines();

    std::filesystem::path vulkan_pipeline_cache_filename;
    vk::PipelineCache vulkan_pipeline_cache;
    size_t pipelines_since_flush{};
    std::chrono::steady_clock::time_point last_flush{};
    std::atomic<size_t> last_cache_size{};
    std::atomic_bool flush_in_flight{};

    /// Requested first when the cache is destroyed, to stop a rewrite of the disk cache: Android
    /// and the command-line frontend load with a stop token that never stops
    std::stop_source serialization_stop;
    Common::ThreadWorker workers;
    /// Library builds and fast links, outside the driver build gate. Stopped before the driver
    /// pipeline cache it builds into is destroyed.
    Common::ThreadWorker library_workers;
    Common::ThreadWorker serialization_thread;
    DynamicFeatures dynamic_features;
    PipelinePrebuild<GraphicsPipelineCacheKey, GraphicsPipeline> background_pipelines;
};

} // namespace Vulkan
