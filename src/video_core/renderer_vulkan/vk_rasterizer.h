// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <optional>
#include <string_view>
#include <unordered_map>

#include <boost/container/static_vector.hpp>

#include "common/common_types.h"
#include "common/cpu_frame_trace.h"
#include "common/frame_trace_switch.h"
#include "video_core/control/channel_state_cache.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/aa_network.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_vulkan/vk_draw_profile.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_descriptor_buffer.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_fence_manager.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_query_cache.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#ifdef DUFOLIUM_FLASH_WATCH
#include "video_core/renderer_vulkan/vk_flash_watch.h"
#else
#include "video_core/renderer_vulkan/vk_flash_watch_off.h"
#endif
#include "video_core/renderer_vulkan/vk_indirect_readback.h"
#include "video_core/renderer_vulkan/vk_frame_dump.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/nx2_pass_replay_sizing.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Core {
class System;
}

namespace Core::Frontend {
class EmuWindow;
}

namespace Tegra {

namespace Engines {
class Maxwell3D;
}

} // namespace Tegra

namespace Vulkan {

struct FramebufferTextureInfo;

class StateTracker;

class AccelerateDMA : public Tegra::Engines::AccelerateDMAInterface {
public:
    explicit AccelerateDMA(BufferCache& buffer_cache, TextureCache& texture_cache,
                           Scheduler& scheduler);

    bool BufferCopy(GPUVAddr start_address, GPUVAddr end_address, u64 amount) override;

    bool BufferClear(GPUVAddr src_address, u64 amount, u32 value) override;

    bool ImageToBuffer(const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::ImageOperand& src,
                       const Tegra::DMA::BufferOperand& dst) override;

    bool BufferToImage(const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::BufferOperand& src,
                       const Tegra::DMA::ImageOperand& dst) override;

private:
    template <bool IS_IMAGE_UPLOAD>
    bool DmaBufferImageCopy(const Tegra::DMA::ImageCopy& copy_info,
                            const Tegra::DMA::BufferOperand& src,
                            const Tegra::DMA::ImageOperand& dst);

    BufferCache& buffer_cache;
    TextureCache& texture_cache;
    Scheduler& scheduler;
};

class RasterizerVulkan final : public VideoCore::RasterizerInterface,
                               protected VideoCommon::ChannelSetupCaches<VideoCommon::ChannelInfo> {
public:
    explicit RasterizerVulkan(Core::Frontend::EmuWindow& emu_window_, Tegra::GPU& gpu_,
                              Tegra::MaxwellDeviceMemoryManager& device_memory_,
                              const Device& device_, MemoryAllocator& memory_allocator_,
                              StateTracker& state_tracker_, Scheduler& scheduler_);
    ~RasterizerVulkan() override;

    void Draw(bool is_indexed, u32 instance_count) override;
    void DrawIndirect() override;
    void DrawTexture() override;
    void Clear(u32 layer_count) override;
    void DispatchCompute() override;
    void ResetCounter(VideoCommon::QueryType type) override;
    void Query(GPUVAddr gpu_addr, VideoCommon::QueryType type,
               VideoCommon::QueryPropertiesFlags flags, u32 payload, u32 subreport) override;
    void BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr, u32 size) override;
    void DisableGraphicsUniformBuffer(size_t stage, u32 index) override;
    void FlushAll() override;
    void FlushRegion(DAddr addr, u64 size,
                     VideoCommon::CacheType which = VideoCommon::CacheType::All) override;
    void FlushRegionForRead(DAddr addr, u64 size) override;
    void FinishRead(DAddr addr, u64 size) override;
    bool NoteReportPending(DAddr addr, u64 size) override;
    void FinishReport(DAddr addr, u64 size) override;
    GpuWrittenList ReadGpuWrittenCommandList(DAddr addr, std::span<u8> out, bool past_sync,
                                             u64* pending_tick = nullptr) override;
    bool IsGpuTickDone(u64 tick) override;
    void NoteGpuWrittenCommandListSynced(DAddr page) override;
    void FlushGpuWrittenCommandListPages(std::span<const DAddr> pages) override;
    bool MustFlushRegion(DAddr addr, u64 size,
                         VideoCommon::CacheType which = VideoCommon::CacheType::All) override;
    VideoCore::RasterizerDownloadArea GetFlushArea(DAddr addr, u64 size) override;
    bool MayHoldGpuWrittenBuffers(DAddr addr, u64 size) override;
    bool HasPendingQueries(DAddr addr, u64 size) override;
    bool HoldsQueries(DAddr addr, u64 size) override;
    void InvalidateRegion(DAddr addr, u64 size,
                          VideoCommon::CacheType which = VideoCommon::CacheType::All) override;
    void PrepareRegionWrite(DAddr addr, u64 size, VideoCommon::CacheType which) override;
    void InnerInvalidation(std::span<const std::pair<DAddr, std::size_t>> sequences) override;
    void OnCacheInvalidation(DAddr addr, u64 size) override;
    void OnCacheInvalidations(std::span<const std::pair<DAddr, u64>> ranges) override;
    bool TryCacheInvalidation(DAddr addr, u64 size) override;
    bool OnCPUWrite(DAddr addr, u64 size) override;
    bool OnCPUWriteSpeculative(DAddr addr, u64 size) override;
    void InvalidateGPUCache() override;
    void RedirtyStickyPages() override;
    void UnmapMemory(DAddr addr, u64 size) override;
    void ModifyGPUMemory(size_t as_id, GPUVAddr addr, u64 size) override;
    void SignalFence(std::function<void()>&& func) override;
    void SyncOperation(std::function<void()>&& func) override;
    void SignalSyncPoint(u32 value) override;
    void SignalReference() override;
    void ReleaseFences(bool force = true) override;
    void FlushQueryResults(DAddr addr, u64 size) override;
    void FlushAndInvalidateRegion(
        DAddr addr, u64 size, VideoCommon::CacheType which = VideoCommon::CacheType::All) override;
    void WaitForIdle() override;
    void FragmentBarrier() override;
    void TiledCacheBarrier() override;
    void FlushCommands() override;
    void TickFrame() override;
    bool AccelerateConditionalRendering() override;
    bool HasDrawTransformFeedback() override;
    bool AccelerateSurfaceCopy(const Tegra::Engines::Fermi2D::Surface& src,
                               const Tegra::Engines::Fermi2D::Surface& dst,
                               const Tegra::Engines::Fermi2D::Config& copy_config) override;
    bool SupportsGameDlssNetwork() const override;
    bool UsesNvidiaDlss() const override;
    bool CanProbeGameDlssOutput() const override {
        return true;
    }
    std::optional<VideoCore::GameDlssProbe> ProbeGameDlssOutput(
        const Tegra::Engines::Fermi2D::Surface& src,
        const Tegra::Engines::Fermi2D::Surface& dst) override;
    bool AccelerateTemporalUpscale(const Tegra::Engines::Fermi2D::Surface& src,
                                   const Tegra::Engines::Fermi2D::Surface& dst,
                                   const Tegra::Engines::Fermi2D::Surface& motion_vectors,
                                   const Tegra::Texture::TICEntry* depth,
                                   std::array<f32, 2> jitter,
                                   std::array<f32, 2> motion_scale, bool use_history = true) override;
    VideoCommon::AaNetwork::BypassState* AaNetworkBypass() override;
    Tegra::Engines::AccelerateDMAInterface& AccessAccelerateDMA() override;
    void AccelerateInlineToMemory(GPUVAddr address, size_t copy_size,
                                  std::span<const u8> memory) override;
    void LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                           const VideoCore::DiskResourceLoadCallback& callback) override;

    void InitializeChannel(Tegra::Control::ChannelState& channel) override;

    void BindChannel(Tegra::Control::ChannelState& channel) override;

    void ReleaseChannel(s32 channel_id) override;
    std::optional<FramebufferTextureInfo> AccelerateDisplay(const Tegra::FramebufferConfig& config,
                                                            VAddr framebuffer_addr,
                                                            u32 pixel_stride);

private:
    /// Tells the scheduler when the current draw may write the depth/stencil attachment.
    void MarkDepthStencilWrites();

    static constexpr const u64 NEEDS_D24[] = {
        0x01006A800016E000ULL, // SSBU
        0x0100E95004038000ULL, // XC2
        0x0100A6301214E000ULL, // FE:Engage
    };
    static constexpr size_t MAX_TEXTURES = 192;
    static constexpr size_t MAX_IMAGES = 48;
    static constexpr size_t MAX_IMAGE_VIEWS = MAX_TEXTURES + MAX_IMAGES;

    static constexpr VkDeviceSize DEFAULT_BUFFER_SIZE = 4 * sizeof(float);

    template <typename Func>
    void PrepareDraw(bool is_indexed, Func&&, bool is_indirect = false);

    void CaptureIndirectTrace();
    void CollectIndirectTrace();
    void TraceDrawFailure(std::string_view reason);
    void EmitDriverObjectCosts(const vk::ObjectCensusTotals& objects, u64 library_count,
                               u64 residual);
    void EmitLargeBufferFacts(std::vector<VideoCommon::LargeBufferFact>& buffers);
    void EmitDriverWork(const Device::DeviceMemoryCensusTotals& device_totals, u64 kgsl,
                        u64 census_allocations);
    void EmitImageAllocationGap(const std::vector<VideoCommon::TextureCensusImage>& textures,
                                u64 texture_total_bytes, u64 texture_sentenced_bytes);
    void EmitMemoryCensus(const char* trigger);
    void EmitUntouchedImageCopies(const std::vector<VideoCommon::TextureCensusImage>& textures,
                                  std::vector<unsigned char>& scratch);
    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q9: the process's anonymous memory and swap against
    /// the host heap the renderer's own structures hold.
    void EmitHostHeapHolders();
    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q9c: non-file mappings by name, on its own thread.
    void EmitAnonMappingCensus();
    void NoteGeometryCensus(const GraphicsPipeline& pipeline, bool is_indexed, bool is_indirect,
                            bool mesh_emulated, u64 vertices);
    void EmitGeometryCensus(std::chrono::steady_clock::time_point now);
    /// Remembers render target 0 of a draw with one of a game's tonemap shaders.
    void TrackAaTonemappedImage(const GraphicsPipeline& pipeline);
    bool TryNx2IndirectReset(bool is_indexed, u32 instance_count);

    void FlushWork();

    void TraceRenderState(bool is_indexed, const char* outcome, const Framebuffer* framebuffer);
    bool HasCachedReports(DAddr addr, u64 size);

    /// Records the copies of the command list pages the work just recorded wrote and submits, so
    /// the GPU makes them now (BufferCache::Nx2CopyListPages).
    void SubmitNx2ListCopies();

    /// Records the dynamic state of the draw being prepared with `pipeline` (null for
    /// DrawTexture's blit).
    void UpdateDynamicStates(const GraphicsPipeline* pipeline);

    void HandleTransformFeedback();

    void UpdateViewportsState(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateScissorsState(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthBias(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateBlendConstants(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthBounds(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateStencilFaces(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLineWidth(Tegra::Engines::Maxwell3D::Regs& regs);

    void UpdateCullMode(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthBoundsTestEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthTestEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthWriteEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthCompareOp(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdatePrimitiveRestartEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateRasterizerDiscardEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateConservativeRasterizationMode(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLineStippleEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLineStipple(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLineRasterizationMode(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthBiasEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLogicOpEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateDepthClampEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateAlphaToCoverageEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    /// DUFOLIUM_A2C_REFRESH: the alpha-to-coverage enable last recorded (-1: none yet)
    int a2c_recorded{-1};
    void UpdateAlphaToOneEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateFrontFace(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateStencilOp(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateStencilTestEnable(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateLogicOp(Tegra::Engines::Maxwell3D::Regs& regs);
    void UpdateBlending(Tegra::Engines::Maxwell3D::Regs& regs, const GraphicsPipeline* pipeline);
    void UpdateColorWriteEnable(Tegra::Engines::Maxwell3D::Regs& regs);

    void UpdateVertexInput(Tegra::Engines::Maxwell3D::Regs& regs);

    void FrameDumpPass(const Framebuffer* framebuffer);
    /// DUFOLIUM_WATCH_PIPELINE (DUF-166 C).
    void WatchPipelineDraw(GraphicsPipeline& pipeline);
    /// DUFOLIUM_FRAME_COUNTER_FILE (DUF-171 B).
    static void WriteFrameCounter(u64 frame);
    /// DUFOLIUM_DRAW_WATCH (DUF-169 B).
    static u64 DrawWatchHash();
    void DrawWatchDraw(GraphicsPipeline& pipeline);
    /// DUFOLIUM_CBUF_WATCH (DUF-168 A).
    static u64 CbufWatchHash();
    /// DUFOLIUM_HANG_WATCH_SPLIT: the listed draw's state, kept with its submission.
    void HangSplitNoteDraw(const GraphicsPipeline& pipeline, bool is_indexed, bool is_indirect);
    void CbufWatchDraw(GraphicsPipeline& pipeline);
    /// DUFOLIUM_PENDING_WRITE_TRACE: logs bound buffer ranges with collected, unapplied CPU writes.
    void TracePendingCpuWrites(bool compute, std::span<const u64> shader_hashes);
    /// Records the uniform and storage buffers of the current draw or dispatch for the frame dump.
    bool FrameDumpBuffers(bool compute, std::span<const u64> shader_hashes);

    Tegra::GPU& gpu;
    Tegra::MaxwellDeviceMemoryManager& device_memory;

    const Device& device;
    MemoryAllocator& memory_allocator;
    StateTracker& state_tracker;
    Scheduler& scheduler;

    StagingBufferPool staging_pool;
    DescriptorPool descriptor_pool;
    GuestDescriptorQueue guest_descriptor_queue;
    ComputePassDescriptorQueue compute_pass_descriptor_queue;
    DescriptorBufferRing descriptor_buffer_ring;
    BlitImageHelper blit_image;
    RenderPassCache render_pass_cache;

    TextureCacheRuntime texture_cache_runtime;
    TextureCache texture_cache;
    BufferCacheRuntime buffer_cache_runtime;
    BufferCache buffer_cache;
    QueryCacheRuntime query_cache_runtime;
    QueryCache query_cache;
    PipelineCache pipeline_cache;
    AccelerateDMA accelerate_dma;
    FenceManager fence_manager;
    FrameDump frame_dump;
    FlashWatch flash_watch;
    IndirectReadback indirect_readback; ///< DIAG-1, DUFOLIUM_DIAG_INDIRECT

    boost::container::static_vector<u32, MAX_IMAGE_VIEWS> image_view_indices;
    std::array<VideoCommon::ImageViewId, MAX_IMAGE_VIEWS> image_view_ids;
    boost::container::static_vector<VkSampler, MAX_TEXTURES> sampler_handles;

    u32 draw_counter = 0;
    u64 render_trace_frame = 0;
    u32 render_trace_draws = 0;
    u32 render_trace_clears = 0;
    bool pending_native_work{};
    bool mesh_draw{}; ///< the draw being prepared uses a task/mesh pipeline
    DrawProfile draw_profile;   ///< PERF-16
    u32 profile_instances{};    ///< PERF-16: the instance count of the draw being prepared
    /// Fragment output components the dynamic color write mask was last recorded with
    u32 last_color_output_mask{};
    VideoCommon::AaNetwork::BypassState aa_network_bypass;
    u32 mesh_emulation_groups{};             ///< mesh workgroups of the emulated draw
    u32 mesh_emulation_vertices_per_group{}; ///< 0 unless the draw is an emulated mesh draw
    /// Mesh emulation diagnostics with a task program: one draw's distribution arguments.
    struct {
        std::span<const u8> args;
        u64 tick{};
        u32 tasks{};
        u32 capacity{};
        bool pending{};
    } mesh_task_probe;
    /// With a task program: the vkCmdDrawIndirect arguments the distribution pass writes.
    struct {
        VkBuffer buffer{};
        VkDeviceSize offset{};
    } mesh_emulation_indirect;
    /// Mesh emulation diagnostics: one draw's output, read back once the GPU has written it.
    struct MeshEmulationProbe {
        std::span<const u8> data;
        u64 tick{};
        u64 frame{};
        u32 groups{};
        u32 block_words{};
        u32 vertex_lines{};
        u32 max_vertices{};
        u32 max_primitives{};
        u32 primitive_vertices{3};
        std::array<u32, 4> position_lines{};
        bool pending{};
    } mesh_probe;
    void ReadMeshEmulationProbe();
    /// Mesh emulation with a task program: the output arena every task draw of a submission
    /// allocates its mesh workgroups from, and its host-visible counter of allocated words.
    struct MeshArena {
        vk::Buffer buffer;
        vk::Buffer counter;
        u64 size{};
        u64 tick{};
        bool counted{}; ///< the counter of its last submission was read
        /// The output buffer its submission writes: its own, or with DUFOLIUM_TEST_MESH_SHARED_ARENA
        /// the one every submission shares (mesh_shared_output).
        VkBuffer output{};
        /// DUFOLIUM_ARENA_IDLE_RETIRE_S: when it was last taken for a submission or seen finished
        std::chrono::steady_clock::time_point used{};
    };
    std::vector<MeshArena> mesh_arenas;
    /// kgsl freed by the descriptor pools the census destroyed, and how many (DUF-144, DUF-159).
    u64 pool_destroyed_bytes{};
    u64 pool_destroyed_measured{};
    u64 pools_destroyed_seen{};
    /// Freed arenas and the frame they were freed in. Destroyed two frames later: a pipeline
    /// reuses its descriptors within a frame when the buffer handles match, and a new arena can
    /// get a freed one's handle at another address.
    std::vector<std::pair<u64, MeshArena>> retired_mesh_arenas;
    bool mesh_arena_room_tight = false; ///< DUFOLIUM_TEST_MESH_ARENA_ROOM_MIB state
    u64 mesh_arenas_room_retired = 0;
    /// DUFOLIUM_LOW_ROOM_ARENA_WAIT: a new arena was made with memory low in a frame that does
    /// not present; FlushWork waits for the GPU so finished arenas are reused. The time of the
    /// last present, and how often it fired.
    std::atomic<bool> mesh_arena_wait_wanted{};
    std::chrono::steady_clock::time_point last_present_time{};
    u64 mesh_arena_wait_room{};
    s64 mesh_arena_wait_stall_ms{};
    u64 mesh_arena_waits{};
    u64 staging_low_room_waits{}; ///< DUFOLIUM_LOW_ROOM_STAGING_WAIT
    u64 low_room_buffer_releases{}; ///< DUFOLIUM_LOW_ROOM_BUFFER_RELEASE
    size_t mesh_arena_current{~size_t{}};
    /// A task draw acquired the arena in this PrepareDraw: after the draw is recorded, the arena
    /// takes the tick the draw landed in (a submission can end between the acquire and the draw).
    bool mesh_arena_used_draw{};
    u64 mesh_arena_tick_moved{};
    u64 prepare_tick_moved{};
    u64 mesh_arena_size{64ULL << 20};
    /// DUFOLIUM_TEST_MESH_SHARED_ARENA: the one output buffer every submission writes, its size.
    vk::Buffer mesh_shared_output;
    u64 mesh_shared_size{};
    u64 mesh_shared_made{};
    bool mesh_arena_size_set = false; ///< DUFOLIUM_TEST_MESH_ARENA_MIB applied
    /// DUFOLIUM_TEST_MESH_ARENA_SHRINK_S: largest finished output in the window, window start
    u64 mesh_arena_window_max{};
    std::chrono::steady_clock::time_point mesh_arena_window_start{};
    u64 mesh_arena_shrinks{};
    /// The current submission's arena, after its counter is reset.
    const MeshArena& AcquireMeshArena();

    /// Fast draw (nx2_fast_draw.h): what the last recorded draw left bound.
    struct ReusableDraw {
        GraphicsPipeline* pipeline{};
        const Tegra::Engines::Maxwell3D* maxwell3d{};
        u64 serial{};
        u64 map_serial{};
        u64 tick{};
        u64 render_pass{};
        Maxwell::PrimitiveTopology topology{};
        bool is_indexed{};
    };
    enum class FullDraw : u8 {
        NoCandidate,
        Kind,
        StateChanged,
        Submitted,
        RenderPass,
        DeltaPipeline,
        HandleBind,
        HandleData,
        SampledImages,
        Count,
    };
    /// Why a recorded draw can't be followed by a delta draw.
    enum class Ineligible : u8 {
        Indirect,
        Mesh,
        NotBuilt,
        WritesImages,
        TransformFeedback,
        InlineIndex,
        Quads,
        Repacked,
        NoRenderPass,
        PipelineNotBound,
        OffBackThread,
        Count,
    };
    enum class DrawPath : u8 { Full, Delta, Count };
    struct FastDrawStats {
        u64 delta{};
        std::array<u64, static_cast<size_t>(FullDraw::Count)> full{};
        std::array<u64, static_cast<size_t>(Ineligible::Count)> ineligible{};
        /// PrepareDraw time and draws per path.
        std::array<u64, static_cast<size_t>(DrawPath::Count)> prepare_ns{};
        std::array<u64, static_cast<size_t>(DrawPath::Count)> prepare_draws{};
        /// DUFOLIUM_FAST_DRAW_VERIFY
        u64 verified{};
        u64 pipeline_mismatches{};
        u64 view_mismatches{};
        u64 binding_mismatches{};
        /// DeltaPipeline draws by GraphicsPipeline::DeltaDrawBlocker.
        std::array<u64, static_cast<size_t>(GraphicsPipeline::DeltaBlocker::Count)> delta_blockers{};
        /// StateChanged draws by the reason of the last break, and by its 3D method.
        std::array<u64, static_cast<size_t>(VideoCommon::Nx2FastDraw::Reason::Count)> breaks{};
        std::array<u32, Maxwell::NUM_REGS> break_methods{};
        /// GPU_PROFILE: StateChanged draws whose full lookup found the candidate's pipeline again
        /// (the breaks a finer filter could turn into delta draws), by the last break's method.
        std::array<u32, Maxwell::NUM_REGS> same_pipeline_methods{};
        u64 same_pipeline{};
        u64 window_start{};
        /// DUFOLIUM_FAST_DRAW_COVERAGE: full draws after a state change, by the set of change
        /// categories since the previous draw (Nx2FastDraw::g_change_mask), all and same pipeline.
        std::unordered_map<u32, u64> change_masks;
        std::unordered_map<u32, u64> same_pipeline_masks;
        u64 presents_start{};
        /// DUFOLIUM_FAST_DRAW_COVERAGE: full-path PrepareDraw time and draws by the reason the
        /// draw went full, and by whether the draw before it took the delta path.
        std::array<u64, static_cast<size_t>(FullDraw::Count)> full_reason_ns{};
        std::array<u64, static_cast<size_t>(FullDraw::Count)> full_reason_draws{};
        std::array<u64, 2> full_after_ns{};
        std::array<u64, 2> full_after_draws{};
    };
    /// Coverage: why the current draw went full, and the path the previous draw took.
    FullDraw last_full_reason{};
    bool previous_draw_delta{};
    /// The change categories the current draw's StateChanged full path saw (coverage).
    u32 broken_change_mask{};
    bool broken_for_coverage{};
    void ReportFastDrawCoverage(double seconds);

    u64 coverage_presents_start{};
    /// The pipeline the draw can take the delta path with, or null for a full resolve. Clears
    /// the remembered draw either way: only a recorded draw remembers one again.
    GraphicsPipeline* TakeReusableDraw(bool is_indexed, bool is_indirect);
    /// The candidate a StateChanged full draw gave up and its last break (GPU_PROFILE ceiling).
    const GraphicsPipeline* broken_candidate{};
    /// The pipeline PrepareDraw resolved (or the fast-draw path reused), while its draw_func runs.
    const GraphicsPipeline* prepared_pipeline{};
    /// The draw's pipeline inside draw_func: hot DUFOLIUM_PERF_PIPELINE_ONCE takes PrepareDraw's
    /// instead of a second CurrentGraphicsPipeline (key refresh and lookup) per draw. Under
    /// DUFOLIUM_PERF_VERIFY it still looks up and counts differences (must be 0).
    const GraphicsPipeline* DrawPipeline();
    u32 broken_last_break{};
    /// Whether the draw TakeReusableDraw took still holds once the caches are locked (serial and
    /// map_serial as read then), and the images it samples need no preparing.
    bool DeltaStillHolds(u64 serial, u64 map_serial);
    void NoteResolvedDraw(GraphicsPipeline* pipeline, bool is_indexed, bool is_indirect, u64 serial,
                          u64 map_serial);
    void ReportFastDraws();
    ReusableDraw reusable_draw;
    /// DUFOLIUM_PASS_REPLAY_SIZING (log only): pass replay and multi-draw sizing.
    void SizeDrawForReplay(const GraphicsPipeline& pipeline, bool is_indexed, u64 prepare_ns);
    VideoCommon::Nx2PassReplaySizing::Sizer replay_sizer;
    bool sizing_uniform_written{};
    u64 sizing_unique{};
    std::array<GPUVAddr, 32> sizing_last_streams{}; ///< Maxwell3D::Regs::NumVertexArrays
    GPUVAddr sizing_last_index{};
    std::bitset<256> sizing_dirty_at_start; ///< Maxwell3D::DirtyState::Flags
    std::bitset<256> sizing_dirty_after_last;
    ReusableDraw taken_draw; ///< The draw TakeReusableDraw last returned the pipeline of
    /// Device memory of the constant buffers TakeReusableDraw checks for texture handle writes.
    std::array<std::array<VideoCommon::Nx2FastDraw::DeviceSpans, Maxwell::MaxConstBuffers>,
               Maxwell::MaxShaderStage>
        handle_spans;
    FastDrawStats fast_draw_stats;
    /// Nx2FastDraw::Enabled and VerifyEnabled as the drawing thread last read them.
    bool fast_draw_on{};
    bool fast_draw_verify{};

    struct IndirectTrace {
        vk::Buffer readback;
        u64 tick{};
        u64 frame{};
        GPUVAddr address{};
        GPUVAddr count_address{};
        u32 max_draws{};
        u32 sampled_commands{};
        bool pending{};
        bool include_count{};
        bool byte_count{};
    };
    std::array<IndirectTrace, 8> indirect_traces;
    Common::FrameTraceSwitch::RateLimit trace_rate;
    Common::FrameTraceSwitch::RateLimit trace_cpu_rate;
    std::optional<Common::CpuFrameTrace::Snapshot> trace_cpu_snapshot;
    u64 trace_cpu_frame{};
    bool trace_sample_frame{true};
    u64 trace_frame{};
    u64 trace_window_frames{};
    u64 trace_draws{};
    u64 trace_skipped{};
    u64 trace_indirect{};
    u64 trace_zero_direct{};
    /// Vertex and fragment hashes of the draw being recorded, for GPU timing.
    std::pair<u64, u64> trace_draw_hashes{};
    u32 trace_captures{};
    u32 trace_capture_dropped{};
    u32 trace_failure_details{};
    std::chrono::steady_clock::time_point next_memory_census_at{};
    u64 logged_texture_census_step{};
    /// Meter Q14b (DUFOLIUM_TEST_VMA_SLACK_PINS): lines written, unused bytes at the last one,
    /// and whether that one was at or above the threshold.
    u32 slack_pins_lines{};
    u64 slack_pins_last_unused{};
    bool slack_pins_above{};
    std::chrono::steady_clock::time_point next_pipeline_cache_sample_at{};
    u64 cached_pipeline_cache_bytes{};
    struct GeometryPipelineCensus {
        u64 hash{};
        u64 draws{};
        u64 vertices{};
        bool tessellation{};
        bool geometry{};
        bool fragment{};
        bool mesh_emulation{};
    };
    struct GeometryCensusTotals {
        u64 non_indexed_draws{};
        u64 indexed_draws{};
        u64 indirect_draws{};
        u64 mesh_emulated_draws{};
        u64 non_indexed_vertices{};
        u64 indexed_vertices{};
        u64 indirect_vertices{};
        u64 mesh_emulated_vertices{};
        u64 tessellation_draws{};
        u64 geometry_draws{};
    } geometry_census{};
    struct LargeDepthCensus {
        u64 hash{};
        GPUVAddr zeta{};
        u32 width{};
        u32 height{};
        u64 draws{};
        u64 vertices{};
    };
    std::unordered_map<u64, GeometryPipelineCensus> geometry_pipeline_census;
    std::unordered_map<u64, LargeDepthCensus> large_depth_census;
    std::chrono::steady_clock::time_point geometry_census_window_start{};
};

} // namespace Vulkan
