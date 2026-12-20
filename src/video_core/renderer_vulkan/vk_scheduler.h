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
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <memory>
#include <thread>
#include <utility>
#include <queue>
#include <span>
#include <source_location>
#include <vector>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/frame_trace_switch.h"
#include "common/logging.h"
#include "common/polyfill_thread.h"
#include "common/settings.h"
#include "video_core/gpu_split.h"
#include "video_core/renderer_vulkan/fragment_barrier_state.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_pass_timer.h"
#include "video_core/nx2_crumbs.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCommon {
template <typename Trait>
class QueryCacheBase;
}

namespace Vulkan {

class CommandPool;
class Device;
class Framebuffer;
class GraphicsPipeline;
class StateTracker;
class UploadBatch;

struct QueryCacheParams;

/// The scheduler abstracts command buffer and fence management with an interface that's able to do
/// OpenGL-like operations on Vulkan command buffers.
class Scheduler {
public:
    explicit Scheduler(const Device& device, StateTracker& state_tracker);
    ~Scheduler();

    /// Sends the current execution context to the GPU.
    u64 Flush(VkSemaphore signal_semaphore = {}, VkSemaphore wait_semaphore = {},
              std::source_location location = std::source_location::current());

    /// Sends the current execution context to the GPU and waits for it to complete.
    void Finish(VkSemaphore signal_semaphore = {}, VkSemaphore wait_semaphore = {},
                std::source_location location = std::source_location::current());

    /// On the split GPU thread, a fence or a command list copy submits only if the last
    /// submission is older than a window (DUFOLIUM_FENCE_FLUSH_US, default 500 us, 0 submits at
    /// once); otherwise it goes with the next one. The back submits deferred work before it
    /// sleeps and when another thread asks (WaitSubmitted). True when the flush was deferred.
    bool DeferFlush();
    /// Submits deferred work (the split's back, from its idle hook).
    void FlushDeferred();
    /// DUFOLIUM_PERF_IDLE_SUBMIT=1: whether the last
    /// submit is at least 100 us old, the GPU has completed it, and recorded work waits outside a
    /// render pass. Called by the recording thread before a draw or dispatch.
    /// With in_pass (DUFOLIUM_PERF_IDLE_SUBMIT=2) also inside a render pass, which the submit
    /// then ends, as the draw budget's own submissions do.
    bool IdleGpuAwaitsWork(bool in_pass = false);
    /// Threads other than the split's back: waits until tick is submitted, asking the back to
    /// submit deferred work (logged every 2 s while it waits). False only when the back thread
    /// is not running, so nothing will submit it: the caller then submits it itself.
    bool WaitSubmitted(u64 tick);
    /// Whether everything up to tick has been handed to the worker for submission.
    [[nodiscard]] bool IsSubmitted(u64 tick) const noexcept {
        return tick < master_semaphore->CurrentTick();
    }

    /// Waits for the worker thread to finish executing everything. After this function returns it's
    /// safe to touch worker resources.
    void WaitWorker();

    void MarkFrameEnd(u64 frame);
    void TraceGraphicsPipeline(const std::array<u64, 6>& hashes);
    /// PERF-11: a draw was recorded in the current render pass (GPU work timer, profile only);
    /// mesh for a mesh emulated draw.
    void NotePassDraw(bool mesh = false) noexcept {
        pass_timer.NoteDraw(mesh);
    }
    /// PERF-11b, outside a render pass: records a reset and a start timestamp for work recorded
    /// next (a dispatch, a mesh draw's compute). Returns the slot for TimerEndWork, or NoSlot.
    u32 TimerBeginWork(PassTimer::Kind kind, u64 key);
    void TimerEndWork(u32 slot);
    void TraceComputePipeline(u64 hash);

    /// DUFOLIUM_HANG_WATCH_SPLIT: a line about the draw or dispatch just recorded, kept with its
    /// submission and printed in the hang watch report at a device loss.
    void HangNote(std::string note);
    /// Worker thread, inside a recorded command: timestamps one draw or dispatch of a sampled
    /// submission. A draw passes its vertex and fragment hashes, a dispatch its compute hash.
    template <typename Func>
    void TraceGpuWork(vk::CommandBuffer cmdbuf, u64 hash, u64 fragment_hash,
                      std::array<u32, 3> size, Func&& work) {
        if (!trace_gpu_recording || !trace_work_pool || trace_work_count == TraceMaxWork ||
            Common::FrameTraceSwitch::Timeline()) {
            work();
            return;
        }
        const u32 query = trace_work_count * 2;
        const bool scissor_probe = ShouldScissorProbe(fragment_hash);
        const bool stats_query = trace_work_stats_pool && fragment_hash != 0;
        trace_work_items[trace_work_count++] = {hash, fragment_hash, size};
        cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *trace_work_pool, query);
        if (scissor_probe) {
            const VkRect2D scissor{
                .offset = {.x = 0, .y = 0},
                .extent = {.width = 1, .height = 1},
            };
            cmdbuf.SetScissor(0, scissor);
        }
        if (stats_query) {
            cmdbuf.BeginQuery(*trace_work_stats_pool, trace_work_count - 1, 0);
        }
        work();
        if (stats_query) {
            cmdbuf.EndQuery(*trace_work_stats_pool, trace_work_count - 1);
        }
        cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *trace_work_pool, query + 1);
    }

    [[nodiscard]] bool ShouldScissorProbeHash(u64 fragment_hash) const;

    /// Sends currently recorded work to the worker thread.
    void DispatchWork();

    /// DispatchWork; `chunk_full`: the hand-off is a full chunk (LAZY_WORKER_WAKE may not wake).
    void DispatchWorkImpl(bool chunk_full);
    [[nodiscard]] static bool LazyWorkerWake();
    static constexpr u32 LazyWakeChunks = 4;
    u32 unwoken_chunks{}; ///< Full chunks queued without waking the sleeping worker
    bool mesh_hoist_pass{}; ///< MeshHoist() latched at the last render pass begin

    /// True when a render pass is active on `framebuffer` (same handle and area), the pass
    /// RequestRenderpass would continue.
    bool IsRenderPassActiveOn(const Framebuffer* framebuffer) const;

    /// Requests to begin a renderpass.
    void RequestRenderpass(const Framebuffer* framebuffer,
                           std::source_location location = std::source_location::current());

    /// Defers a full-attachment color clear so it becomes the next render pass.
    bool DeferColorClear(const Framebuffer* framebuffer, u32 rt_slot, const VkClearValue& value);

    /// Defers a full depth/stencil clear so it becomes the next render pass.
    bool DeferDepthStencilClear(const Framebuffer* framebuffer, const VkClearValue& value);

    /// Realizes any pending deferred clear before its framebuffer can be moved or freed.
    void FlushDeferredClear();

    /// Requests the current execution context to be able to execute operations only allowed outside
    /// of a renderpass.
    void RequestOutsideRenderPassOperationContext(
        std::source_location location = std::source_location::current());

    /// DUFOLIUM_PERF_WFI_KEEP_PASS=1 (PERF-15b), read once.
    [[nodiscard]] static bool WfiKeepPass();

    /// DUFOLIUM_TEST_WFI_STORE_BREAK (default on; =0 turns it off): a draw that writes storage ends the pass
    /// when a wait-for-idle or fragment barrier is pending in it, so the barrier comes before the
    /// draw's stores, also when no earlier draw of the pass stored. Called only for such a draw
    /// with a barrier pending; returns whether to end the pass, and counts the ends it adds.
    [[nodiscard]] static bool NoteWfiStoreBreak();

    void DeferFragmentBarrier() {
        fragment_barrier.Defer(state.renderpass != VK_NULL_HANDLE);
    }

    bool HasFragmentBarrier() const {
        return fragment_barrier.Pending();
    }

    void NoteRenderPassStores() {
        render_pass_has_stores = true;
    }

    bool RenderPassHasStores() const {
        return render_pass_has_stores;
    }

    /// Transform feedback began in the current pass (PERF-18b).
    void NoteTransformFeedback() {
        transform_feedback_since_barrier = true;
    }

    /// DUFOLIUM_PERF_SKIP_XFB_BARRIER=1 (PERF-18b), read once.
    [[nodiscard]] static bool SkipIdleXfbBarrier();

    /// DUFOLIUM_PERF_PASS_END_ONE_BARRIER=1 (PERF-69): a pass end records its barriers (the
    /// deferred wait for idle, the attachments, transform feedback) in one call. Read once.
    [[nodiscard]] static bool PassEndOneBarrier();

    [[nodiscard]] bool HasDeferredDepthStencilClear(const Framebuffer* framebuffer) const noexcept {
        return deferred_clear.framebuffer == framebuffer && deferred_clear.depth_stencil;
    }

    /// A dispatch was recorded: the next render pass must see what it wrote.
    void NoteComputeWrites() {
        compute_writes_pending = true;
    }

    /// Returns true when a render pass is currently active in the scheduler state.
    /// Records that the active render pass may have written its depth/stencil attachment.
    void MarkRenderPassDepthWrite() noexcept {
        state.renderpass_depth_written = true;
    }

    [[nodiscard]] bool RenderPassWroteDepth() const noexcept {
        return state.renderpass_depth_written;
    }

    bool IsRenderPassActive() const {
        return state.renderpass != VK_NULL_HANDLE;
    }

    /// DIAG-1: records the command right after the active render pass ends (or now when none is
    /// active), so a diagnostic copy never splits a pass. Recording thread only.
    void RecordAfterRenderPass(std::function<void(vk::CommandBuffer)>&& command) {
        if (!IsRenderPassActive()) {
            Record([command = std::move(command)](vk::CommandBuffer cmdbuf) { command(cmdbuf); });
            return;
        }
        after_pass_commands.push_back(std::move(command));
    }

    /// DUFOLIUM_DEFER_WFI_QUERY_SYNC=1: a wait-for-idle's query value copies (and their two
    /// barriers) inside an active pass are recorded right after that pass ends instead of ending
    /// it. Their CPU-side work (buffer lookups, read-download outdating, staging writes) still
    /// runs at the wait-for-idle, so only the GPU copy moves, and every outside-pass operation
    /// recorded later ends the pass first, so it runs after the copies as before. A draw in the
    /// same pass that binds a buffer over a copied range, or conditional rendering, ends the pass
    /// first (ForceDeferredQuerySync).
    [[nodiscard]] static bool DeferWfiQuerySync();
    enum class DeferredSyncForce : u8 { Draw, Conditional, Count };
    void NoteDeferredQuerySync(); ///< a wait-for-idle sync was moved to the pass end
    void NoteDeferredQuerySyncRange(u64 begin, u64 end) {
        deferred_sync_ranges.emplace_back(begin, end);
    }
    [[nodiscard]] bool HasDeferredQuerySync() const noexcept {
        return deferred_sync_owed;
    }
    [[nodiscard]] std::span<const std::pair<u64, u64>> DeferredQuerySyncRanges() const noexcept {
        return deferred_sync_ranges;
    }
    /// Ends the active pass so the deferred copies run before what comes next.
    void ForceDeferredQuerySync(DeferredSyncForce reason,
                                std::source_location location = std::source_location::current());

    /// Changes whenever a render pass begins or ends.
    u64 RenderPassSerial() const {
        return render_pass_serial;
    }

    /// The graphics pipeline bound in the current command buffer, if the scheduler knows it.
    const GraphicsPipeline* BoundGraphicsPipeline() const {
        return state.graphics_pipeline;
    }

    /// Update the pipeline to the current execution context.
    bool UpdateGraphicsPipeline(GraphicsPipeline* pipeline);

    /// Worker thread only: whether the bound graphics pipeline failed to build, so the draws
    /// recorded after it must be dropped instead of reaching the driver without a pipeline.
    void SetGraphicsPipelineMissing(bool missing) {
        graphics_pipeline_missing = missing;
    }
    [[nodiscard]] bool GraphicsPipelineMissing() {
        if (graphics_pipeline_missing) {
            return true;
        }
        if (graphics_descriptor_set_missing) {
            draws_skipped_for_descriptor_sets.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    /// Worker thread only: whether the last descriptor set committed for graphics (or compute)
    /// could not be allocated, so the draws (or dispatches) that read it are dropped.
    void SetGraphicsDescriptorSetMissing(bool missing) {
        graphics_descriptor_set_missing = missing;
    }
    void SetComputeDescriptorSetMissing(bool missing) {
        compute_descriptor_set_missing = missing;
    }
    [[nodiscard]] bool ComputeDescriptorSetMissing() {
        if (compute_descriptor_set_missing) {
            draws_skipped_for_descriptor_sets.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
    [[nodiscard]] u64 DrawsSkippedForDescriptorSets() const {
        return draws_skipped_for_descriptor_sets.load(std::memory_order_relaxed);
    }

    /// Update the rescaling state. Returns true if the state has to be updated.
    bool UpdateRescaling(bool is_rescaling, bool mesh_layout);

    /// Returns true when the descriptor buffer chunk has to be bound into the command buffer.
    bool UpdateDescriptorBufferChunk(u32 descriptor_chunk);

    /// Invalidates current command buffer state except for render passes
    void InvalidateState();

    /// Assigns the query cache.
    void SetQueryCache(VideoCommon::QueryCacheBase<QueryCacheParams>& query_cache_) {
        query_cache = &query_cache_;
    }

    // Registers a callback to perform on queue submission.
    void RegisterOnSubmit(std::function<void()>&& func) {
        on_submit = std::move(func);
    }

    /// Commands recorded so far on the calling thread's side (log-only counters).
    [[nodiscard]] u64 RecordSerial() const noexcept {
        return record_serial;
    }

    /// Send work to a separate thread.
    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer, vk::CommandBuffer>
    void RecordWithUploadBuffer(T&& command) {
        if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
            VideoCommon::GpuSplit::CheckOwner("Scheduler::Record");
        }
        if (uploads_pending) {
            FlushUploads();
        }
        ++record_serial;
        if (chunk->Record(command)) {
            return;
        }
        DispatchWorkImpl(true);
        (void)chunk->Record(command);
    }

    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer>
    void Record(T&& c) {
        this->RecordWithUploadBuffer(
            [command = std::move(c)](vk::CommandBuffer cmdbuf, vk::CommandBuffer) {
                command(cmdbuf);
            });
    }

    /// PERF-42, on the worker thread inside a recorded command: the barrier that orders this
    /// submission's reordered uploads after earlier submissions, once per submission.
    void UploadBarrierOnce(vk::CommandBuffer upload_cmdbuf);

    /// DUFOLIUM_PERF_PREPASS_UPLOADS=1 (PERF-43), read once.
    [[nodiscard]] static bool PrePassUploads();
    /// DUFOLIUM_TEST_UPLOAD_FOLD_PASS_END=1, read once: a pass end's barrier also covers what an
    /// upload batch's read barrier orders (all graphics, compute and transfer work before
    /// transfers), and a batch recorded right after it, with nothing between, skips its own:
    /// one sync point instead of two where a pass restart has in-order uploads before it.
    [[nodiscard]] static bool UploadFoldPassEnd();
    void NoteUploadFold(bool folded);

    /// DUFOLIUM_PERF_MESH_HOIST=1 (a hot switch, latched per pass by MeshHoistInPass): mesh emulation dispatches recorded ahead of the
    /// open pass (TryRecordBeforePass) instead of ending it.
    [[nodiscard]] static bool MeshHoist();
    /// MeshHoist() as read when the current (or last) render pass began: every mesh draw of one
    /// pass takes the same path, whenever the hot switch flips.
    [[nodiscard]] bool MeshHoistInPass() const {
        return mesh_hoist_pass;
    }

    /// Counts mesh emulation dispatches hoisted or not (a failed try), logged every 10 s.
    static void CountMeshHoist(bool hoisted);

    /// Records `command` (compute only, no render pass commands) to run just before the active
    /// pass begins, after that slot's uploads. Fails when no pass is active, its begin was already
    /// recorded to the command buffer, or the slot is off.
    bool TryRecordBeforePass(std::function<void(vk::CommandBuffer)>&& command);

    /// PERF-43: records stream-buffer uploads ahead of the active render pass's begin, so they do
    /// not end it. Fails (the caller ends the pass as before) when no pass is active, the pass
    /// was already recorded to the command buffer, or a destination overlaps bytes a command
    /// since the last pass end used.
    [[nodiscard]] bool TryRecordPrePassUpload(VkBuffer src, VkBuffer dst,
                                              std::span<const VkBufferCopy> copies);

    /// PERF-43: a buffer range commands recorded from now on use (Buffer::MarkUsage).
    void NotePassUse(VkBuffer buffer, u64 offset, u64 size);

    /// Consecutive in-order staging uploads share barriers until their destinations overlap,
    /// a source depends on a pending copy, or the batch is full. Call outside a render pass.
    void RecordUpload(VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> copies);

    [[nodiscard]] bool RecordedSinceSubmit() const noexcept {
        return record_serial != submitted_serial || uploads_pending || deferred_clear.framebuffer;
    }

    void CountSkippedFlush() const;

    /// Whether the recording thread submitted `tick` within 20 ms.
    [[nodiscard]] bool WaitForSubmission(u64 tick) const {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds{20};
        while (tick >= master_semaphore->CurrentTick()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds{100});
        }
        return true;
    }

    /// Returns the current command buffer tick.
    [[nodiscard]] u64 CurrentTick() const noexcept {
        return master_semaphore->CurrentTick();
    }

    /// Changes whenever recorded command buffer state may have been reset (InvalidateState, the
    /// end of a render pass), so a binding recorded at the same epoch is still bound.
    [[nodiscard]] u64 RecordingEpoch() const noexcept {
        return recording_epoch;
    }

    /// Returns true when a tick has been triggered by the GPU.
    [[nodiscard]] bool IsFree(u64 tick) const noexcept {
        return master_semaphore->IsFree(tick);
    }

    /// Waits at most timeout_ns for a submitted tick, without flushing; true if the GPU reached
    /// it. A tick not submitted yet returns false at once.
    [[nodiscard]] bool WaitFor(u64 tick, u64 timeout_ns) {
        if (master_semaphore->IsFree(tick)) {
            return true;
        }
        if (tick >= master_semaphore->CurrentTick()) {
            return false;
        }
        return master_semaphore->WaitFor(tick, timeout_ns);
    }

    /// Waits for the given GPU tick, optionally pacing frames. Threads other than the one that
    /// records (the async present thread) pass may_flush = false: flushing from there records
    /// into the current chunk while that thread does (corrupt command buffers, crashes). They
    /// wait for the recording thread to submit the tick instead, and give up after 20 ms (it may
    /// be waiting for them).
    void Wait(u64 tick, double target_fps = 0.0, bool may_flush = true) {
        const bool trace = Common::FrameTraceSwitch::Enabled() && target_fps > 0.0;
        const auto trace_start = trace ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};
        if (tick > 0 && (may_flush || WaitForSubmission(tick))) {
            if (tick >= master_semaphore->CurrentTick()) {
                Flush();
            }
            VideoCommon::Nx2Crumbs::Scope crumb{VideoCommon::Nx2Crumbs::Phase::SchedulerWait,
                                                static_cast<u32>(tick)};
            master_semaphore->Wait(tick);
        }
        const auto trace_waited = trace ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
        double trace_requested_ms{};
        double trace_sleep_ms{};
        double trace_slept_ms{};
        if (Settings::values.use_speed_limit.GetValue() && target_fps > 0.0) {
            auto now = std::chrono::steady_clock::now();
            if (last_target_fps != target_fps) {
                frame_interval = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / target_fps));
                max_frame_count = static_cast<int>(0.1 * target_fps);
                last_target_fps = target_fps;
                frame_counter = 0;
                start_time = now;
            }
            frame_counter++;
            auto target_time = start_time + frame_interval * frame_counter;
            if (target_time >= now) {
                constexpr auto spin_tail = std::chrono::milliseconds(1);
                auto sleep_time = target_time - now;
                if (trace) {
                    trace_requested_ms =
                        std::chrono::duration<double, std::milli>(sleep_time).count();
                }
                if (sleep_time > spin_tail * 2) {
                    if (trace) {
                        trace_sleep_ms =
                            std::chrono::duration<double, std::milli>(sleep_time - spin_tail).count();
                    }
                    const auto sleep_start = trace ? std::chrono::steady_clock::now()
                                                   : std::chrono::steady_clock::time_point{};
                    std::this_thread::sleep_for(sleep_time - spin_tail);
                    if (trace) {
                        trace_slept_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - sleep_start).count();
                    }
                }
                while (std::chrono::steady_clock::now() < target_time) {
                    std::this_thread::yield();
                }
            } else if (frame_counter > max_frame_count) {
                frame_counter = 0;
                start_time = now;
            }
        }
        if (trace) {
            static thread_local Common::FrameTraceSwitch::RateLimit rate;
            const auto end = std::chrono::steady_clock::now();
            if (rate.Ready(end)) {
                LOG_INFO(Render_Vulkan,
                         "TRACE host_pace target_fps={} enabled={} may_flush={} "
                         "cpu_wait_wall_ms={:.3f} pace_requested_ms={:.3f} "
                         "sleep_requested_ms={:.3f} sleep_actual_wall_ms={:.3f} "
                         "pace_actual_wall_ms={:.3f}",
                         target_fps, Settings::values.use_speed_limit.GetValue(), may_flush,
                         std::chrono::duration<double, std::milli>(trace_waited - trace_start).count(),
                         trace_requested_ms, trace_sleep_ms, trace_slept_ms,
                         std::chrono::duration<double, std::milli>(end - trace_waited).count());
            }
        }
    }

    /// Returns the master timeline semaphore.
    [[nodiscard]] MasterSemaphore& GetMasterSemaphore() const noexcept {
        return *master_semaphore;
    }

    std::mutex submit_mutex;

private:
    std::chrono::steady_clock::time_point last_flush{};
    std::chrono::steady_clock::time_point next_idle_gpu_check{};
    bool flush_pending{};

    class Command {
    public:
        virtual ~Command() = default;

        virtual void Execute(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) const = 0;

        Command* GetNext() const {
            return next;
        }

        void SetNext(Command* next_) {
            next = next_;
        }

    private:
        Command* next = nullptr;
    };

    template <typename T>
    class TypedCommand final : public Command {
    public:
        explicit TypedCommand(T&& command_) : command{std::move(command_)} {}
        ~TypedCommand() override = default;

        TypedCommand(TypedCommand&&) = delete;
        TypedCommand& operator=(TypedCommand&&) = delete;

        void Execute(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) const override {

            command(cmdbuf, upload_cmdbuf);
        }

    private:
        T command;
    };

    class CommandChunk final {
    public:
        void ExecuteAll(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf);

        template <typename T>
        bool Record(T& command) {
            using FuncType = TypedCommand<T>;
            static_assert(sizeof(FuncType) < sizeof(data), "Lambda is too large");

            command_offset = Common::AlignUp(command_offset, alignof(FuncType));
            if (command_offset > sizeof(data) - sizeof(FuncType)) {
                return false;
            }
            Command* const current_last = last;
            last = new (data.data() + command_offset) FuncType(std::move(command));

            if (current_last) {
                current_last->SetNext(last);
            } else {
                first = last;
            }
            command_offset += sizeof(FuncType);
            return true;
        }

        void MarkSubmit() {
            submit = true;
        }

        bool Empty() const {
            return command_offset == 0;
        }

        bool HasSubmit() const {
            return submit;
        }

    private:
        Command* first = nullptr;
        Command* last = nullptr;

        size_t command_offset = 0;
        bool submit = false;
        alignas(std::max_align_t) std::array<u8, 0x8000> data{};
    };

    struct State {
        VkRenderPass renderpass{};
        /// Load-op variant equivalent of the active pass: the framebuffer's base render pass when
        /// a clear-only variant was begun, so later draws on the same framebuffer keep using it.
        VkRenderPass base_renderpass{};
        /// The active render pass may have written its depth/stencil attachment (clear load op,
        /// clear attachments or a draw with depth/stencil writes) since it began.
        bool renderpass_depth_written{};
        VkFramebuffer framebuffer{};
        VkExtent2D render_area = {0, 0};
        GraphicsPipeline* graphics_pipeline = nullptr;
        bool is_rescaling = false;
        bool rescaling_defined = false;
        bool mesh_layout = false;
        bool needs_state_enable_refresh = false;
        u32 descriptor_buffer_chunk = 0;
        bool descriptor_buffer_bound = false;
    };

    struct DeferredClear {
        const Framebuffer* framebuffer = nullptr;
        u32 color_clear_mask = 0;
        std::array<VkClearValue, 8> color_values{};
        bool depth_stencil = false;
        VkClearValue depth_stencil_value{};
    };

    /// Begins a render pass for the given framebuffer, optionally with clear values.
    void BeginRenderPassImpl(const Framebuffer* framebuffer, VkRenderPass renderpass,
                             const VkClearValue* clear_values, u32 clear_value_count);

    /// If a deferred clear is pending.
    void RealizeDeferredClear();

    void WorkerThread(std::stop_token stop_token);

    void AllocateWorkerCommandBuffer();

    void TraceGpuSubmission();
    /// DUFOLIUM_GPU_TIME: times every submission from its first command to its last and logs
    /// the sum every 10 s.
    void BeginGpuTime();
    void CollectGpuTime();
    void ReportWorkTimes();
    void TraceShader(u64 hash, u32 stage);
    [[nodiscard]] bool ShouldScissorProbe(u64 fragment_hash) const;

    u64 SubmitExecution(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore);

    void AllocateNewContext();

    void EndPendingOperations();
    void FlushUploads();

    void EndRenderPass();
    void RecordAfterPassCommands();

    void AcquireNewChunk();

    const Device& device;
    PassTimer pass_timer; ///< PERF-11, scheduler thread
    const char* pass_end_file{}; ///< PERF-11b: the call site that ended the last pass
    u32 pass_end_line{};
    StateTracker& state_tracker;

    std::unique_ptr<MasterSemaphore> master_semaphore;
    FragmentBarrierState fragment_barrier;
    bool render_pass_has_stores{};
    /// Transform feedback began since the last pass end recorded its output barrier (PERF-18b).
    bool transform_feedback_since_barrier{};
    bool compute_writes_pending{};
    bool graphics_pipeline_missing{};
    /// DIAG-1: commands recorded once the active render pass ends.
    std::vector<std::function<void(vk::CommandBuffer)>> after_pass_commands;
    /// DUFOLIUM_DEFER_WFI_QUERY_SYNC: copies waiting in after_pass_commands, and their ranges
    bool deferred_sync_owed{};
    std::vector<std::pair<u64, u64>> deferred_sync_ranges;
    void SettleDeferredQuerySync();
    bool graphics_descriptor_set_missing{};
    bool compute_descriptor_set_missing{};
    std::atomic<u64> draws_skipped_for_descriptor_sets{};
    u64 render_pass_serial{};

    /// PERF-43: uploads that run just before the active pass begins. The worker runs them once
    /// when it reaches the pass begin; until then the recording thread may add to them.
    struct PrePassSlot {
        struct Copy {
            VkBuffer src;
            VkBuffer dst;
            VkBufferCopy region;
        };
        std::mutex mutex;
        bool ran = false;
        std::vector<Copy> copies;
        /// DUFOLIUM_PERF_MESH_HOIST: commands run after the copies.
        std::vector<std::function<void(vk::CommandBuffer)>> commands;
        void Run(vk::CommandBuffer cmdbuf);
    };
    struct PassUse {
        VkBuffer buffer;
        u64 begin;
        u64 end;
    };
    std::shared_ptr<PrePassSlot> pre_pass_uploads;
    /// PERF-42, worker thread: the current upload command buffer has its ordering barrier.
    bool upload_barrier_done{};
    /// UploadFoldPassEnd: record_serial of the last pass end barrier, and fold counts.
    u64 fold_serial = ~u64{0};
    u64 fold_batches{}, fold_folded{}, fold_since_ns{};
    /// Buffer ranges used since the last pass end (a superset of what the active pass reads).
    std::vector<PassUse> pass_uses;
    bool pass_uses_overflow{};

    std::unique_ptr<CommandPool> command_pool;

    vk::QueryPool gpu_time_pool;
    static constexpr u32 GpuTimeSlots = 256;
    std::array<u64, GpuTimeSlots> gpu_time_ticks{};
    u32 gpu_time_oldest{};
    u32 gpu_time_next{};
    bool gpu_time_recording{};
    u32 gpu_time_bits{};
    float gpu_time_period{};
    double gpu_time_busy_ms{};
    double gpu_time_longest_ms{};
    u64 gpu_time_submits{};
    u64 gpu_time_untimed{};
    u64 gpu_time_frames{};
    std::chrono::steady_clock::time_point gpu_time_window{};

    vk::QueryPool trace_query_pool;
    static constexpr u32 TraceMaxSubmissions = 512;
    struct SubmissionTrace {
        struct ShaderUse {
            u64 hash{};
            u32 stage{};
        };
        u64 tick{};
        u32 draw_attempts{};
        u32 dispatch_attempts{};
        u32 num_shaders{};
        u32 untracked_uses{};
        u64 cpu_submit_ns{}; ///< Timeline mode: the host's steady clock at the submit
        u32 frame{};         ///< Timeline mode: the frame of the window, from 0
        bool waits{};        ///< The submission waits on a semaphore
        std::array<ShaderUse, 32> shaders{};
    };
    SubmissionTrace trace_work;
    std::vector<SubmissionTrace> trace_submissions;
    /// DUFOLIUM_HANG_WATCH: pipelines recorded into the last submissions, for a stalled wait.
    struct HangPipeline {
        std::array<u64, 6> hashes{}; ///< Graphics stages 0-5; compute uses hashes[5] = 0, kind 1
        u32 compute{};
        u32 uses{}; ///< Draws or dispatches recorded with it in the submission
    };
    struct HangSubmission {
        u64 tick{};
        bool waits{};
        u32 uses{}; ///< Draws and dispatches in the submission
        std::vector<HangPipeline> pipelines;
        std::string note; ///< DUFOLIUM_HANG_WATCH_SPLIT: the split draws' and dispatches' lines
    };
    void LogProcessMemory(u64 signal_value);
    u64 memory_log_submits{};
    std::chrono::steady_clock::time_point memory_log_last{std::chrono::steady_clock::now()};
    void HangRecord(const std::array<u64, 6>& hashes, bool compute);
    void ReportStall(u64 tick, u64 gpu_tick, u64 next_tick, u64 waited_s);
    void ReportLossWork();
    static std::string FormatHangPipelines(const HangSubmission& submission, size_t max);
    std::vector<HangPipeline> hang_work; ///< Worker thread: the submission being recorded
    u32 hang_work_uses{};
    std::string hang_work_note;
    std::mutex hang_mutex;
    std::deque<HangSubmission> hang_submissions;
    /// Logs when the GPU tick stops advancing while work is pending, whoever waits for it.
    void HangWatchdog(std::stop_token token);
    static constexpr u32 TraceMaxWork = 4096;
    struct WorkTrace {
        u64 hash{};
        u64 fragment_hash{};
        /// Dispatch grid, or vertex and instance counts of a draw; zero when indirect.
        std::array<u32, 3> size{};
    };
    vk::QueryPool trace_work_pool;
    vk::QueryPool trace_work_stats_pool;
    std::vector<WorkTrace> trace_work_items;
    /// Vulkan writes pipeline statistics in the order of their bits, lowest first.
    struct WorkStatsTrace {
        u64 vertex_invocations{};
        u64 clipping_primitives{};
        u64 fragment_invocations{};
        u64 available{};
    };
    std::vector<WorkStatsTrace> trace_work_stats;
    std::vector<u64> scissor_probe_hashes;
    u32 trace_work_count{};
    Common::FrameTraceSwitch::RateLimit trace_gpu_rate;
    u64 trace_gpu_tick{};
    u64 trace_frame_end{};
    u64 trace_sample_frame{};
    u32 trace_gpu_count{};
    u64 trace_gpu_skipped{};
    u32 trace_timestamp_bits{};
    float trace_timestamp_period{};
    bool trace_gpu_recording{};
    bool trace_gpu_sampling{};
    bool trace_gpu_pending{};
    bool trace_gpu_failed{};
    static constexpr u32 TraceTimelineFrames = 3;
    u32 trace_frames_left{}; ///< Frame ends still to come in the sampled window
    u32 trace_window_frame{};

    VideoCommon::QueryCacheBase<QueryCacheParams>* query_cache = nullptr;

    vk::CommandBuffer current_cmdbuf;
    vk::CommandBuffer current_upload_cmdbuf;
    std::unique_ptr<UploadBatch> upload_batch;
    bool uploads_pending{};
    u64 record_serial{};
    u64 submitted_serial{};

    DeferredClear deferred_clear;

    std::unique_ptr<CommandChunk> chunk;
    std::function<void()> on_submit;

    State state;
    u64 recording_epoch = 0;

    u32 num_renderpass_images = 0;
    std::array<VkImage, 9> renderpass_images{};
    std::array<VkImageSubresourceRange, 9> renderpass_image_ranges{};

    std::queue<std::unique_ptr<CommandChunk>> work_queue;
    std::vector<std::unique_ptr<CommandChunk>> chunk_reserve;
    std::mutex execution_mutex;
    std::mutex reserve_mutex;
    std::mutex queue_mutex;
    /// The worker waits on this for work (signalled only when worker_waiting is set).
    std::condition_variable_any work_cv;
    /// Signalled when the worker pops the last queued chunk while WaitWorker calls wait for it.
    std::condition_variable_any drain_cv;
    u32 drain_waiters{}; ///< WaitWorker calls blocked on drain_cv (guarded by queue_mutex)
    bool worker_waiting{}; ///< The worker is waiting for work (guarded by queue_mutex)
    std::jthread worker_thread;

    std::chrono::steady_clock::duration frame_interval{};
    std::chrono::steady_clock::time_point start_time{};
    double last_target_fps{};
    u64 max_frame_count{};
    u64 frame_counter{};

    std::jthread hang_watchdog; ///< Last: stops before the members it reads are destroyed
};

} // namespace Vulkan
