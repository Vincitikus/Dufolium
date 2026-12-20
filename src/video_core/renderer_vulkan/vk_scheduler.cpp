// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <optional>
#include <array>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <algorithm>
#include <vector>
#include <string_view>
#include <string>
#include <cstdio>
#if defined(__ANDROID__) || defined(__linux__)
#include <malloc.h>
#endif
#include <filesystem>
#include <ctime>
#include <map>
#include <mutex>
#include <thread>

#include <fmt/ranges.h>
#include <utility>

#include <fmt/format.h>

#include "video_core/nx2_wait_reasons.h"
#include "video_core/renderer_vulkan/vk_query_cache.h"

#include "common/title_defaults.h"
#include "common/fs/path_util.h"
#include "common/hot_switch.h"
#include "common/logging.h"
#include "common/settings.h"
#include "common/cpu_frame_trace.h"
#include "common/thread.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "video_core/nx2_profile.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_vulkan/vk_command_pool.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_image_watch.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/upload_batch.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

namespace {
std::atomic<u64> g_profile_submits{};
std::atomic<u64> g_profile_renderpasses{};
std::atomic<u64> g_profile_finishes{};
std::atomic<u64> g_profile_skipped_flushes{};
std::atomic<u64> g_profile_finish_ns{};
std::atomic<u64> g_profile_window_start{};
std::mutex g_profile_end_mutex;
std::map<std::string, u64> g_profile_ends;
/// Finishes by caller: count and nanoseconds waited.
std::map<std::string, std::pair<u64, u64>> g_profile_finish_sites;

std::string ProfileSite(const char* file, u32 line) {
    std::string_view name{file};
    if (const auto slash = name.find_last_of("/\\"); slash != std::string_view::npos) {
        name.remove_prefix(slash + 1);
    }
    return fmt::format("{}:{}", name, line);
}

void CountRenderPassEnd(const char* file, u32 line) {
    if (!VideoCommon::Nx2Profile::Enabled()) {
        return;
    }
    std::scoped_lock lock{g_profile_end_mutex};
    ++g_profile_ends[ProfileSite(file, line)];
}

void ReportSubmitCounts() {
    const u64 now = VideoCommon::Nx2Profile::Now();
    u64 start = g_profile_window_start.load(std::memory_order_relaxed);
    if (start == 0) {
        g_profile_window_start.compare_exchange_strong(start, now);
        return;
    }
    if (now - start < 10'000'000'000ULL ||
        !g_profile_window_start.compare_exchange_strong(start, now)) {
        return;
    }
    const double seconds = static_cast<double>(now - start) / 1e9;
    LOG_INFO(Render_Vulkan,
             "Scheduler per second: {:.0f} submits, {:.0f} render passes, {:.0f} finishes "
             "waiting {:.1f} ms, skipped_flushes={:.0f}",
             static_cast<double>(g_profile_submits.exchange(0)) / seconds,
             static_cast<double>(g_profile_renderpasses.exchange(0)) / seconds,
             static_cast<double>(g_profile_finishes.exchange(0)) / seconds,
             static_cast<double>(g_profile_finish_ns.exchange(0)) / 1e6 / seconds,
             static_cast<double>(g_profile_skipped_flushes.exchange(0)) / seconds);
    std::vector<std::pair<u64, std::string>> ends;
    {
        std::scoped_lock lock{g_profile_end_mutex};
        for (const auto& [site, count] : g_profile_ends) {
            ends.emplace_back(count, site);
        }
        g_profile_ends.clear();
    }
    std::sort(ends.rbegin(), ends.rend());
    for (size_t i = 0; i < ends.size() && i < 16; ++i) {
        LOG_INFO(Render_Vulkan, "Render pass ends {:.0f}/s at {}",
                 static_cast<double>(ends[i].first) / seconds, ends[i].second);
    }
    std::vector<std::pair<std::pair<u64, u64>, std::string>> finishes;
    {
        std::scoped_lock lock{g_profile_end_mutex};
        for (const auto& [site, totals] : g_profile_finish_sites) {
            finishes.emplace_back(std::make_pair(totals.second, totals.first), site);
        }
        g_profile_finish_sites.clear();
    }
    std::sort(finishes.rbegin(), finishes.rend());
    for (size_t i = 0; i < finishes.size() && i < 8; ++i) {
        LOG_INFO(Render_Vulkan, "Finishes {:.0f}/s waiting {:.1f} ms/s at {}",
                 static_cast<double>(finishes[i].first.second) / seconds,
                 static_cast<double>(finishes[i].first.first) / 1e6 / seconds,
                 finishes[i].second);
    }
}

std::vector<u64> ParseHashListEnv(const char* env_name, size_t max_entries) {
    std::vector<u64> list;
    if (const char* value = std::getenv(env_name)) {
        list.reserve(max_entries);
        for (char* end = nullptr; *value && list.size() < max_entries;
             value = *end ? end + 1 : end) {
            list.push_back(std::strtoull(value, &end, 16));
            if (end == value) {
                break;
            }
        }
    }
    return list;
}
}

void Scheduler::CommandChunk::ExecuteAll(vk::CommandBuffer cmdbuf,
                                         vk::CommandBuffer upload_cmdbuf) {
    auto command = first;
    while (command != nullptr) {
        auto next = command->GetNext();
        command->Execute(cmdbuf, upload_cmdbuf);
        command->~Command();
        command = next;
    }
    submit = false;
    command_offset = 0;
    first = nullptr;
    last = nullptr;
}

Scheduler::Scheduler(const Device& device_, StateTracker& state_tracker_)
    : device{device_}, state_tracker{state_tracker_},
      master_semaphore{std::make_unique<MasterSemaphore>(device)},
      command_pool{std::make_unique<CommandPool>(*master_semaphore, device)},
      upload_batch{std::make_unique<UploadBatch>()} {
    if (MasterSemaphore::HangWatchEnabled()) {
        master_semaphore->on_stall = [this](u64 tick, u64 gpu_tick, u64 next_tick, u64 waited_s) {
            ReportStall(tick, gpu_tick, next_tick, waited_s);
        };
        hang_watchdog = std::jthread([this](std::stop_token token) { HangWatchdog(token); });
        device.SetLossReporter([this] { ReportLossWork(); });
    }

    const bool draw_stats_requested = std::getenv("DUFOLIUM_DRAW_STATS") != nullptr;
    scissor_probe_hashes = ParseHashListEnv("DUFOLIUM_SCISSOR_PROBE", 16);

    if (std::getenv("DUFOLIUM_GPU_TIME") != nullptr) {
        const auto physical = device.GetPhysical();
        gpu_time_bits =
            physical.GetQueueFamilyProperties()[device.GetGraphicsFamily()].timestampValidBits;
        gpu_time_period = physical.GetProperties().limits.timestampPeriod;
        if (gpu_time_bits != 0 && gpu_time_bits <= 64 && gpu_time_period > 0) {
            try {
                gpu_time_pool = device.GetLogical().CreateQueryPool({
                    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .queryType = VK_QUERY_TYPE_TIMESTAMP,
                    .queryCount = GpuTimeSlots * 2,
                    .pipelineStatistics = 0,
                });
            } catch (const vk::Exception& error) {
                LOG_WARNING(Render_Vulkan, "DUFOLIUM_GPU_TIME: query pool failed: {}",
                            error.what());
            }
        } else {
            LOG_WARNING(Render_Vulkan, "DUFOLIUM_GPU_TIME: no timestamps on the graphics queue");
        }
    }

    if (Common::FrameTraceSwitch::Enabled()) {
        const auto physical = device.GetPhysical();
        trace_timestamp_bits =
            physical.GetQueueFamilyProperties()[device.GetGraphicsFamily()].timestampValidBits;
        trace_timestamp_period = physical.GetProperties().limits.timestampPeriod;
        if (trace_timestamp_bits != 0 && trace_timestamp_bits <= 64 && trace_timestamp_period > 0) {
            try {
                trace_query_pool = device.GetLogical().CreateQueryPool({
                    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .queryType = VK_QUERY_TYPE_TIMESTAMP,
                    .queryCount = TraceMaxSubmissions * 2,
                    .pipelineStatistics = 0,
                });
                trace_submissions.resize(TraceMaxSubmissions);
                trace_work_pool = device.GetLogical().CreateQueryPool({
                    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .queryType = VK_QUERY_TYPE_TIMESTAMP,
                    .queryCount = TraceMaxWork * 2,
                    .pipelineStatistics = 0,
                });
                trace_work_items.resize(TraceMaxWork);
                if (draw_stats_requested) {
                    if (device.SupportsPipelineStatisticsQuery()) {
                        try {
                            trace_work_stats_pool = device.GetLogical().CreateQueryPool({
                                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                .pNext = nullptr,
                                .flags = 0,
                                .queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS,
                                .queryCount = TraceMaxWork,
                                .pipelineStatistics =
                                    VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
                                    VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
                                    VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT,
                            });
                            trace_work_stats.resize(TraceMaxWork);
                        } catch (const vk::Exception& error) {
                            LOG_WARNING(Render_Vulkan,
                                        "DUFOLIUM_DRAW_STATS disabled: query pool failed: {}",
                                        error.what());
                        }
                    } else {
                        LOG_WARNING(
                            Render_Vulkan,
                            "DUFOLIUM_DRAW_STATS disabled: pipelineStatisticsQuery unsupported");
                    }
                }
            } catch (const vk::Exception& error) {
                LOG_WARNING(Render_Vulkan, "TRACE gpu_timestamp unavailable: {}", error.what());
            }
        } else {
            LOG_INFO(Render_Vulkan, "TRACE gpu_timestamp unsupported: valid_bits={} period_ns={}",
                     trace_timestamp_bits, trace_timestamp_period);
        }
    }

    AcquireNewChunk();
    AllocateWorkerCommandBuffer();
    worker_thread = std::jthread([this](std::stop_token token) { WorkerThread(token); });
}

Scheduler::~Scheduler() {
    if (MasterSemaphore::HangWatchEnabled()) {
        device.SetLossReporter({});
    }
    if (trace_query_pool) {
        WaitWorker();
        worker_thread.request_stop();
        worker_thread.join();
        if (trace_gpu_tick != 0) {
            master_semaphore->Wait(trace_gpu_tick);
        }
    }
}

u64 Scheduler::Flush(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore,
                     std::source_location location) {
    if (state.renderpass) {
        CountRenderPassEnd(location.file_name(), location.line());
        pass_end_file = location.file_name(); // PERF-11b: what ended the pass
        pass_end_line = location.line();
    }
    // PERF-25: submissions by the site that asked for them.
    VideoCommon::Nx2Profile::CountSiteHere(0, location, "submit");
    if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
        VideoCommon::GpuSplit::CheckOwner("Scheduler::Flush");
    }
    // When flushing, we only send data to the worker thread; no waiting is necessary.
    const u64 signal_value = SubmitExecution(signal_semaphore, wait_semaphore);
    AllocateNewContext();
    submitted_serial = record_serial;
    last_flush = std::chrono::steady_clock::now();
    flush_pending = false;
    return signal_value;
}

bool Scheduler::DeferFlush() {
    // Fences come one per compute release: ~11,500 a second in another game's
    // fights, each a queue submission (~22,000 a second with the others), which
    // kept the Vulkan worker busy submitting. Batched within 500 us: ~10-15% more fps there.
    // Command list copies after dispatches were ~9,000 more a second, of which the front waited
    // for about 5%.
    static const s64 interval_us = [] {
        const char* value = std::getenv("DUFOLIUM_FENCE_FLUSH_US");
        if (value != nullptr) {
            return static_cast<s64>(std::atoll(value));
        }
        return s64{500};
    }();
    if (interval_us <= 0 || !VideoCommon::GpuSplit::OnBackThread() ||
        std::chrono::steady_clock::now() - last_flush >= std::chrono::microseconds{interval_us}) {
        return false;
    }
    flush_pending = true;
    return true;
}

bool Scheduler::IdleGpuAwaitsWork(bool in_pass) {
    // Submit recorded work early
    // when the GPU has run out of it, at most one semaphore read per 100 us while it is busy.
    // Not inside a render pass (that would end it) and not with a deferred clear pending.
    static constexpr auto age = std::chrono::microseconds{100};
    if ((!in_pass && state.renderpass != VK_NULL_HANDLE) || deferred_clear.framebuffer ||
        !RecordedSinceSubmit()) {
        return false;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - last_flush < age || now < next_idle_gpu_check) {
        return false;
    }
    next_idle_gpu_check = now + age;
    const u64 last_submitted = CurrentTick() - 1;
    if (!IsFree(last_submitted)) {
        master_semaphore->Refresh();
    }
    return IsFree(last_submitted);
}

void Scheduler::FlushDeferred() {
    // DUFOLIUM_PERF_SUBMIT_ON_SUSPEND: every channel waits, so what is recorded goes to the
    // host GPU now (GpuSplit::RequestSubmitOnSuspend).
    const bool on_suspend = VideoCommon::GpuSplit::Get().TakeSubmitOnSuspend();
    if (flush_pending) {
        Flush();
    } else if (on_suspend && RecordedSinceSubmit()) [[unlikely]] {
        Common::HotSwitch::Used(Common::HotSwitch::Id::SubmitOnSuspend);
        VideoCommon::Nx2WaitReasons::g_suspend_submits.fetch_add(1, std::memory_order_relaxed);
        Flush();
    }
}

bool Scheduler::WaitSubmitted(u64 tick) {
    if (IsSubmitted(tick)) {
        return true;
    }
    auto& split = VideoCommon::GpuSplit::Get();
    split.RequestIdleHook();
    // No time limit: the back can spend seconds on one entry (a large shader's translation),
    // and a fence reported as submitted before it is would release its downloads too early.
    const auto start = std::chrono::steady_clock::now();
    auto next_log = start + std::chrono::seconds{2};
    for (u32 spins = 0; !IsSubmitted(tick); ++spins) {
        if (!split.BackRunning()) {
            return IsSubmitted(tick);
        }
        if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
            next_log = now + std::chrono::seconds{2};
            LOG_WARNING(Render_Vulkan, "Waited {} s for the GPU thread to submit tick {}",
                        std::chrono::duration_cast<std::chrono::seconds>(now - start).count(),
                        tick);
            split.RequestIdleHook();
        }
        if (spins < 64) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds{50});
        }
    }
    return true;
}

void Scheduler::Finish(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore,
                       std::source_location location) {
    VideoCommon::Nx2Crumbs::Scope crumb{VideoCommon::Nx2Crumbs::Phase::SchedulerFinish};
    if (state.renderpass) {
        CountRenderPassEnd(location.file_name(), location.line());
        pass_end_file = location.file_name(); // PERF-11b: what ended the pass
        pass_end_line = location.line();
    }
    if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
        VideoCommon::GpuSplit::CheckOwner("Scheduler::Finish");
    }
    // When finishing, we need to wait for the submission to have executed on the device.
    const u64 presubmit_tick = CurrentTick();
    const bool profile = VideoCommon::Nx2Profile::Enabled();
    const u64 start = profile ? VideoCommon::Nx2Profile::Now() : 0;
    const u64 wait_start = VideoCommon::Nx2WaitReasons::Enabled()
                               ? VideoCommon::Nx2WaitReasons::NowNs()
                               : 0; // PERF-34
    SubmitExecution(signal_semaphore, wait_semaphore);
    Wait(presubmit_tick);
    if (wait_start != 0) {
        const u64 waited = VideoCommon::Nx2WaitReasons::NowNs() - wait_start;
        VideoCommon::Nx2WaitReasons::Add(VideoCommon::Nx2WaitReasons::Reason::Finish, waited);
        VideoCommon::Nx2WaitReasons::AddFinishSite(location.file_name(), location.line(), waited);
    }
    AllocateNewContext();
    submitted_serial = record_serial;
    last_flush = std::chrono::steady_clock::now();
    flush_pending = false;
    if (profile) {
        const u64 waited = VideoCommon::Nx2Profile::Now() - start;
        g_profile_finishes.fetch_add(1, std::memory_order_relaxed);
        g_profile_finish_ns.fetch_add(waited, std::memory_order_relaxed);
        std::scoped_lock lock{g_profile_end_mutex};
        auto& site = g_profile_finish_sites[ProfileSite(location.file_name(), location.line())];
        ++site.first;
        site.second += waited;
    }
}

void Scheduler::WaitWorker() {
    VideoCommon::Nx2WaitReasons::Scope waited{VideoCommon::Nx2WaitReasons::Reason::WorkerDrain};
    DispatchWork();

    // Ensure the queue is drained.
    {
        std::unique_lock ql{queue_mutex};
        ++drain_waiters;
        drain_cv.wait(ql, [this] { return work_queue.empty(); });
        --drain_waiters;
    }

    // Now wait for execution to finish.
    std::scoped_lock el{execution_mutex};
}

void Scheduler::MarkFrameEnd(u64 frame) {
    if (Common::FrameTraceSwitch::Enabled()) {
        Record([this, frame](vk::CommandBuffer) { trace_frame_end = frame; });
    }
    if (gpu_time_pool) {
        Record([this](vk::CommandBuffer) { ++gpu_time_frames; });
    }
}

void Scheduler::DispatchWork() {
    DispatchWorkImpl(false);
}

bool Scheduler::LazyWorkerWake() {
    // DUFOLIUM_PERF_LAZY_WORKER_WAKE=1: a chunk handed over because it filled up (big vertex
    // buffer and vertex input records, several a draw) wakes a sleeping worker only every
    // LazyWakeChunks chunks. Any other hand-off (a flush, a submit, a wait for the worker) wakes
    // it at once, with all the chunks queued until then. A hot switch (Common::HotSwitch):
    // chunks left unwoken are woken by the next hand-off either way.
    return Common::HotSwitch::On(Common::HotSwitch::Id::LazyWorkerWake);
}

void Scheduler::DispatchWorkImpl(bool chunk_full) {
    if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
        VideoCommon::GpuSplit::CheckOwner("Scheduler::DispatchWork");
    }
    if (uploads_pending) {
        // The worker must receive everything recorded so far.
        FlushUploads();
    }
    const bool pushing = chunk && !chunk->Empty();
    if (!pushing && unwoken_chunks == 0) {
        return;
    }
    // Waking the worker is a system call (~2% of the GPU thread at one dispatch per 8
    // draws): skip it while the worker is still busy, it pops the queue before waiting.
    bool waiting;
    {
        std::scoped_lock ql{queue_mutex};
        if (pushing) {
            work_queue.push(std::move(chunk));
        }
        waiting = worker_waiting;
    }
    bool wake = waiting;
    if (wake && chunk_full && LazyWorkerWake() && unwoken_chunks + 1 < LazyWakeChunks) {
        ++unwoken_chunks; // the worker sleeps on them until a later hand-off wakes it
        wake = false;
        Common::HotSwitch::Used(Common::HotSwitch::Id::LazyWorkerWake);
    } else {
        unwoken_chunks = 0; // woken now, or awake and popping the queue before it waits
    }
    if (wake) {
        work_cv.notify_one();
    }
    if (pushing) {
        AcquireNewChunk();
    }
}

void Scheduler::RecordUpload(VkBuffer src, VkBuffer dst, std::span<const VkBufferCopy> copies) {
    if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
        VideoCommon::GpuSplit::CheckOwner("Scheduler::RecordUpload");
    }
    // Check each region so even a single upload larger than the capacity stays bounded, and
    // overlapping regions within that upload cannot enter the same batch.
    for (const VkBufferCopy& copy : copies) {
        const std::span<const VkBufferCopy> region{&copy, 1};
        if (uploads_pending && !upload_batch->CanAdd(src, dst, region)) {
            FlushUploads();
        }
        upload_batch->Add(src, dst, region);
        uploads_pending = true;
    }
}

u32 Scheduler::TimerBeginWork(PassTimer::Kind kind, u64 key) {
    pass_timer.Init(device);
    if (!pass_timer.Enabled()) {
        return PassTimer::NoSlot;
    }
    const u32 slot = pass_timer.BeginWork(CurrentTick(), kind, key);
    if (slot != PassTimer::NoSlot) {
        Record([pool = pass_timer.Pool(), slot](vk::CommandBuffer cmdbuf) {
            cmdbuf.ResetQueryPool(pool, slot * 2, 2);
            cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, slot * 2);
        });
    }
    return slot;
}

void Scheduler::TimerEndWork(u32 slot) {
    if (slot == PassTimer::NoSlot) {
        return;
    }
    Record([pool = pass_timer.Pool(), slot](vk::CommandBuffer cmdbuf) {
        cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, slot * 2 + 1);
    });
}

void Scheduler::CountSkippedFlush() const {
    if (VideoCommon::Nx2Profile::Enabled()) {
        g_profile_skipped_flushes.fetch_add(1, std::memory_order_relaxed);
    }
}

void Scheduler::BeginRenderPassImpl(const Framebuffer* framebuffer, VkRenderPass renderpass,
                                    const VkClearValue* clear_values, u32 clear_value_count) {
    if (VideoCommon::Nx2Profile::Enabled()) {
        g_profile_renderpasses.fetch_add(1, std::memory_order_relaxed);
    }
    const VkFramebuffer framebuffer_handle = framebuffer->Handle();
    const VkExtent2D render_area = framebuffer->RenderArea();
    ++render_pass_serial;
    state.renderpass = renderpass;
    state.base_renderpass = renderpass;
    state.renderpass_depth_written = false;
    state.framebuffer = framebuffer_handle;
    state.render_area = render_area;

    if (GPU::Logging::IsActive() && Settings::values.gpu_log_vulkan_calls.GetValue()) {
        const std::string render_pass_info =
            fmt::format("renderArea={}x{}, numImages={}", render_area.width, render_area.height,
                        framebuffer->NumImages());
        GPU::Logging::GPULogger::GetInstance().LogRenderPassBegin(render_pass_info);
    }

    std::array<VkClearValue, 9> values{};
    for (u32 i = 0; i < clear_value_count && i < values.size(); ++i) {
        values[i] = clear_values[i];
    }
    const bool after_compute = std::exchange(compute_writes_pending, false);
    // PERF-11: a timestamp before the pass begins (DUFOLIUM_GPU_PROFILE only).
    pass_timer.Init(device);
    u32 timer_slot = PassTimer::NoSlot;
    if (pass_timer.Enabled()) {
        const auto& key = framebuffer->RenderPassKeyBase();
        const auto format_of = [](VideoCore::Surface::PixelFormat format) {
            return format == VideoCore::Surface::PixelFormat::Invalid ? 0xffffU
                                                                      : static_cast<u32>(format);
        };
        timer_slot = pass_timer.BeginPass(
            CurrentTick(), render_area, format_of(key.color_formats[0]),
            format_of(key.depth_format),
            reinterpret_cast<u64>(static_cast<VkFramebuffer>(framebuffer_handle)),
            clear_value_count != 0, key.color_discard_mask != 0 || key.depth_stencil_discard,
            std::exchange(pass_end_file, nullptr), std::exchange(pass_end_line, 0U));
    }
    const VkQueryPool timer_pool = pass_timer.Enabled() ? pass_timer.Pool() : VkQueryPool{};
    mesh_hoist_pass = MeshHoist(); // latched for the whole pass (a hot switch)
    if (PrePassUploads() || mesh_hoist_pass) {
        // PERF-43: a slot just before the pass begins, for uploads recorded during the pass
        // (and, with DUFOLIUM_PERF_MESH_HOIST, mesh emulation dispatches).
        pre_pass_uploads = std::make_shared<PrePassSlot>();
        Record([slot = pre_pass_uploads](vk::CommandBuffer cmdbuf) { slot->Run(cmdbuf); });
    }
    Record([renderpass, framebuffer_handle, render_area, values, clear_value_count,
            after_compute, timer_slot, timer_pool](vk::CommandBuffer cmdbuf) {
        const VkRenderPassBeginInfo renderpass_bi{
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .pNext = nullptr,
            .renderPass = renderpass,
            .framebuffer = framebuffer_handle,
            .renderArea =
                {
                    .offset = {.x = 0, .y = 0},
                    .extent = render_area,
                },
            .clearValueCount = clear_value_count,
            .pClearValues = clear_value_count != 0 ? values.data() : nullptr,
        };
        if (after_compute) {
            // Draws read compute output as indirect arguments, vertices and resources; nothing
            // else orders those reads after the dispatch.
            static constexpr VkMemoryBarrier COMPUTE_TO_GRAPHICS{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, 0, COMPUTE_TO_GRAPHICS);
        }
        if (timer_slot != PassTimer::NoSlot) {
            cmdbuf.ResetQueryPool(timer_pool, timer_slot * 2, 2);
            cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timer_pool, timer_slot * 2);
        }
        cmdbuf.BeginRenderPass(renderpass_bi, VK_SUBPASS_CONTENTS_INLINE);
    });
    num_renderpass_images = framebuffer->NumImages();
    renderpass_images = framebuffer->Images();
    renderpass_image_ranges = framebuffer->ImageRanges();
    framebuffer->MarkResolveShadowsUpToDate();
}

void Scheduler::RealizeDeferredClear() {
    if (deferred_clear.framebuffer == nullptr) {
        return;
    }
    const DeferredClear dc = deferred_clear;
    deferred_clear = {};

    std::array<VkClearValue, 9> clear_values{};
    u32 count = 0;
    const RenderPassKey& base = dc.framebuffer->RenderPassKeyBase();
    for (u32 slot = 0; slot < 8; ++slot) {
        if (base.color_formats[slot] == VideoCore::Surface::PixelFormat::Invalid) {
            continue;
        }
        clear_values[count++] = dc.color_values[slot];
    }
    if (base.depth_format != VideoCore::Surface::PixelFormat::Invalid) {
        clear_values[count++] = dc.depth_stencil_value;
    }
    const u32 color_discard_mask =
        dc.framebuffer->DiscardsMsaaColor() ? dc.color_clear_mask : 0u;
    const bool depth_stencil_discard =
        dc.depth_stencil && dc.framebuffer->DiscardsMsaaDepthStencil();
    const VkRenderPass renderpass = dc.framebuffer->RenderPassVariant(
        dc.color_clear_mask, dc.depth_stencil, color_discard_mask, depth_stencil_discard);
    EndRenderPass();
    BeginRenderPassImpl(dc.framebuffer, renderpass, clear_values.data(), count);
    // A variant that only clears differs from the base pass in load ops alone, so it is
    // compatible and the next draws on this framebuffer can stay in it instead of ending it and
    // reloading the attachments. Variants that discard on store are not equivalent.
    if (color_discard_mask == 0 && !depth_stencil_discard) {
        state.base_renderpass = dc.framebuffer->RenderPass();
    }
    if (dc.depth_stencil) {
        MarkRenderPassDepthWrite();
    }
}

bool Scheduler::DeferColorClear(const Framebuffer* framebuffer, u32 rt_slot,
                                const VkClearValue& value) {
    if (IsRenderPassActive()) {
        return false;
    }
    if (deferred_clear.framebuffer != nullptr && deferred_clear.framebuffer != framebuffer) {
        RealizeDeferredClear();
        EndRenderPass();
    }
    deferred_clear.framebuffer = framebuffer;
    deferred_clear.color_clear_mask |= 1u << rt_slot;
    deferred_clear.color_values[rt_slot] = value;
    return true;
}

bool Scheduler::DeferDepthStencilClear(const Framebuffer* framebuffer, const VkClearValue& value) {
    if (IsRenderPassActive()) {
        return false;
    }
    if (deferred_clear.framebuffer != nullptr && deferred_clear.framebuffer != framebuffer) {
        RealizeDeferredClear();
        EndRenderPass();
    }
    deferred_clear.framebuffer = framebuffer;
    deferred_clear.depth_stencil = true;
    deferred_clear.depth_stencil_value = value;
    return true;
}

void Scheduler::FlushDeferredClear() {
    if (deferred_clear.framebuffer == nullptr) {
        return;
    }
    RealizeDeferredClear();
    EndRenderPass();
}

bool Scheduler::IsRenderPassActiveOn(const Framebuffer* framebuffer) const {
    const VkExtent2D render_area = framebuffer->RenderArea();
    return state.renderpass != VK_NULL_HANDLE && framebuffer->Handle() == state.framebuffer &&
           render_area.width == state.render_area.width &&
           render_area.height == state.render_area.height;
}

void Scheduler::RequestRenderpass(const Framebuffer* framebuffer, std::source_location location) {
    if (deferred_clear.framebuffer == framebuffer) {
        RealizeDeferredClear();
        return;
    }
    const VkRenderPass renderpass = framebuffer->RenderPass();
    const VkFramebuffer framebuffer_handle = framebuffer->Handle();
    const VkExtent2D render_area = framebuffer->RenderArea();
    // A draw continues the active pass whenever the same framebuffer and area are bound. The
    // render-pass *variant* (a deferred clear's loadOp=CLEAR form) is only meaningful at begin -
    // loadOps are applied once, and the base/variant passes are render-pass-compatible (only
    // loadOp/storeOp differ). Comparing the exact handle here made every draw after a deferred
    // clear restart the pass and re-LOAD what was just CLEARed (~118 MB of attachment traffic per
    // world-target turn). The framebuffer handle already fixes the attachment structure and key,
    // so it is the correct identity to compare.
    if (state.renderpass && framebuffer_handle == state.framebuffer &&
        render_area.width == state.render_area.width &&
        render_area.height == state.render_area.height) {
        return;
    }
    if (state.renderpass) {
        CountRenderPassEnd(location.file_name(), location.line());
        pass_end_file = location.file_name(); // PERF-11b: what ended the pass
        pass_end_line = location.line();
    }
    // Ends any active pass and realizes a deferred clear
    EndRenderPass();
    BeginRenderPassImpl(framebuffer, renderpass, nullptr, 0);
}

void Scheduler::RequestOutsideRenderPassOperationContext(std::source_location location) {
    if (state.renderpass) {
        CountRenderPassEnd(location.file_name(), location.line());
        pass_end_file = location.file_name(); // PERF-11b: what ended the pass
        pass_end_line = location.line();
    }
    EndRenderPass();
}

bool Scheduler::UpdateGraphicsPipeline(GraphicsPipeline* pipeline) {
    if (state.graphics_pipeline == pipeline) {
        if (pipeline && pipeline->UsesExtendedDynamicState() &&
            state.needs_state_enable_refresh) {
            state_tracker.InvalidateStateEnableFlag();
            state.needs_state_enable_refresh = false;
        }
        return false;
    }

    state.graphics_pipeline = pipeline;

    if (!pipeline) {
        return true;
    }

    if (!pipeline->UsesExtendedDynamicState()) {
        state.needs_state_enable_refresh = true;
    } else if (state.needs_state_enable_refresh) {
        state_tracker.InvalidateStateEnableFlag();
        state.needs_state_enable_refresh = false;
    }

    return true;
}

bool Scheduler::UpdateRescaling(bool is_rescaling, bool mesh_layout) {
    if (state.rescaling_defined && is_rescaling == state.is_rescaling &&
        mesh_layout == state.mesh_layout) {
        return false;
    }
    state.rescaling_defined = true;
    state.is_rescaling = is_rescaling;
    state.mesh_layout = mesh_layout;
    return true;
}

bool Scheduler::UpdateDescriptorBufferChunk(u32 descriptor_chunk) {
    if (state.descriptor_buffer_bound && descriptor_chunk == state.descriptor_buffer_chunk) {
        return false;
    }
    state.descriptor_buffer_bound = true;
    state.descriptor_buffer_chunk = descriptor_chunk;
    return true;
}

void Scheduler::WorkerThread(std::stop_token stop_token) {
    Common::SetCurrentThreadName("VulkanWorker");
    const Common::TitleDefaults::GameThreadMark game_thread_mark;
    const Common::CpuFrameTrace::Registration trace_thread{Common::CpuFrameTrace::Role::VulkanWorker};
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Critical);
    Common::ApplyTestNice("worker"); // DUFOLIUM_TEST_NICE (a test)
    Common::SetCurrentThreadToPerformanceCores();

    const auto TryPopQueue{[this](auto& work) -> bool {
        if (work_queue.empty()) {
            return false;
        }

        work = std::move(work_queue.front());
        work_queue.pop();
        // Only WaitWorker waits for the queue to drain; skip the notify (a futex call on bionic
        // even without waiters) on every other pop.
        if (work_queue.empty() && drain_waiters != 0) {
            drain_cv.notify_all();
        }
        return true;
    }};

    while (!stop_token.stop_requested()) {
        std::unique_ptr<CommandChunk> work;

        {
            std::unique_lock lk{queue_mutex};

            // Wait for work. Only block (and register a stop callback, which the stop-token wait
            // does on every call) when nothing is queued already.
            if (!TryPopQueue(work)) {
                work_cv.wait(lk, stop_token, [&] {
                    worker_waiting = !TryPopQueue(work);
                    return !worker_waiting;
                });
                worker_waiting = false;
            }

            // If we've been asked to stop, we're done.
            if (stop_token.stop_requested()) {
                return;
            }

            // Exchange lock ownership so that we take the execution lock before
            // the queue lock goes out of scope. This allows us to force execution
            // to complete in the next step.
            void(std::exchange(lk, std::unique_lock{execution_mutex}));

            // Perform the work, tracking whether the chunk was a submission
            // before executing.
            const bool has_submit = work->HasSubmit();
            work->ExecuteAll(current_cmdbuf, current_upload_cmdbuf);

            // If the chunk was a submission, reallocate the command buffer.
            if (has_submit) {
                AllocateWorkerCommandBuffer();
            }
        }

        {
            std::scoped_lock rl{reserve_mutex};

            // Recycle the chunk back to the reserve.
            chunk_reserve.emplace_back(std::move(work));
        }
    }
}

void Scheduler::AllocateWorkerCommandBuffer() {
    current_cmdbuf = vk::CommandBuffer(command_pool->Commit(), device.GetDispatchLoader());
    current_cmdbuf.Begin({
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    });
    current_upload_cmdbuf = vk::CommandBuffer(command_pool->Commit(), device.GetDispatchLoader());
    current_upload_cmdbuf.Begin({
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    });
    // PERF-42: the upload command buffer orders its first reordered copy after earlier work
    // (UploadBarrierOnce), only when this submission has one.
    upload_barrier_done = false;
    if (trace_query_pool && !trace_gpu_failed) {
        TraceGpuSubmission();
    }
    if (gpu_time_pool) {
        BeginGpuTime();
    }
}

void Scheduler::BeginGpuTime() {
    CollectGpuTime();
    if ((gpu_time_next + 1) % GpuTimeSlots == gpu_time_oldest) {
        ++gpu_time_untimed;
        gpu_time_recording = false;
        return;
    }
    current_upload_cmdbuf.ResetQueryPool(*gpu_time_pool, gpu_time_next * 2, 2);
    current_upload_cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, *gpu_time_pool,
                                         gpu_time_next * 2);
    gpu_time_recording = true;
}

void Scheduler::CollectGpuTime() {
    if (gpu_time_oldest != gpu_time_next) {
        master_semaphore->Refresh();
    }
    while (gpu_time_oldest != gpu_time_next &&
           master_semaphore->IsFree(gpu_time_ticks[gpu_time_oldest])) {
        struct Result {
            u64 timestamp;
            u64 available;
        };
        std::array<Result, 2> results{};
        const VkResult result = device.GetLogical().GetQueryResults(
            *gpu_time_pool, gpu_time_oldest * 2, 2, sizeof(results), results.data(),
            sizeof(Result), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if (result == VK_NOT_READY || (result == VK_SUCCESS && (results[0].available == 0 ||
                                                                 results[1].available == 0))) {
            break;
        }
        if (result == VK_SUCCESS) {
            const u64 ticks = Common::FrameTraceSwitch::TimestampDelta(
                results[0].timestamp, results[1].timestamp, gpu_time_bits);
            const double ms = static_cast<double>(ticks) * gpu_time_period / 1e6;
            gpu_time_busy_ms += ms;
            gpu_time_longest_ms = std::max(gpu_time_longest_ms, ms);
            ++gpu_time_submits;
        }
        gpu_time_oldest = (gpu_time_oldest + 1) % GpuTimeSlots;
    }
    const auto now = std::chrono::steady_clock::now();
    if (gpu_time_window == std::chrono::steady_clock::time_point{}) {
        gpu_time_window = now;
        return;
    }
    const double seconds = std::chrono::duration<double>(now - gpu_time_window).count();
    if (seconds < 10.0) {
        return;
    }
    LOG_INFO(Render_Vulkan,
             "GPU time per second: {:.0f} ms busy in {:.0f} submissions, longest {:.1f} ms, {} "
             "untimed; {:.1f} frames/s, {:.1f} ms of GPU time each",
             gpu_time_busy_ms / seconds, static_cast<double>(gpu_time_submits) / seconds,
             gpu_time_longest_ms, gpu_time_untimed,
             static_cast<double>(gpu_time_frames) / seconds,
             gpu_time_frames == 0 ? 0.0
                                  : gpu_time_busy_ms / static_cast<double>(gpu_time_frames));
    gpu_time_window = now;
    gpu_time_busy_ms = 0.0;
    gpu_time_longest_ms = 0.0;
    gpu_time_submits = 0;
    gpu_time_untimed = 0;
    gpu_time_frames = 0;
}

void Scheduler::TraceShader(u64 hash, u32 stage) {
    if (hash == 0) {
        return;
    }
    for (u32 i = 0; i < trace_work.num_shaders; ++i) {
        if (trace_work.shaders[i].hash == hash && trace_work.shaders[i].stage == stage) {
            return;
        }
    }
    if (trace_work.num_shaders == trace_work.shaders.size()) {
        ++trace_work.untracked_uses;
        return;
    }
    trace_work.shaders[trace_work.num_shaders++] = {hash, stage};
}

void Scheduler::TraceGraphicsPipeline(const std::array<u64, 6>& hashes) {
    const bool hang_watch = MasterSemaphore::HangWatchEnabled();
    if (!trace_query_pool && !hang_watch) {
        return;
    }
    Record([this, hashes, hang_watch](vk::CommandBuffer) {
        if (hang_watch) {
            HangRecord(hashes, false);
        }
        if (!trace_gpu_recording) {
            return;
        }
        ++trace_work.draw_attempts;
        for (u32 stage = 0; stage < hashes.size(); ++stage) {
            TraceShader(hashes[stage], stage);
        }
    });
}

void Scheduler::TraceComputePipeline(u64 hash) {
    const bool hang_watch = MasterSemaphore::HangWatchEnabled();
    if (!trace_query_pool && !hang_watch) {
        return;
    }
    Record([this, hash, hang_watch](vk::CommandBuffer) {
        if (hang_watch) {
            HangRecord({hash, 0, 0, 0, 0, 0}, true);
        }
        if (!trace_gpu_recording) {
            return;
        }
        ++trace_work.dispatch_attempts;
        TraceShader(hash, 6);
    });
}

// P718N: one line every 30 s on the submitting thread: the process's memory by kind, the
// command buffers made, the submissions not yet finished and the submissions since the last line.
void Scheduler::LogProcessMemory(u64 signal_value) {
    ++memory_log_submits;
    const auto now = std::chrono::steady_clock::now();
    if (now - memory_log_last < std::chrono::seconds{30}) {
        return;
    }
    const double seconds =
        std::chrono::duration<double>(now - memory_log_last).count();
    memory_log_last = now;
    std::string status;
    if (std::FILE* const file = std::fopen("/proc/self/status", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), file)) {
            const std::string_view text{line};
            for (const std::string_view key : {"VmRSS:", "RssAnon:", "RssFile:", "RssShmem:",
                                               "VmSwap:"}) {
                if (text.starts_with(key)) {
                    std::string value{text.substr(key.size())};
                    std::erase(value, '\n');
                    const size_t start = value.find_first_not_of(" \t");
                    status += fmt::format(" {} {}", key.substr(0, key.size() - 1),
                                          start == std::string::npos ? value : value.substr(start));
                }
            }
        }
        std::fclose(file);
    }
#if defined(__ANDROID__) || defined(__linux__)
    const struct mallinfo heap = mallinfo();
    const u64 native_heap_kib = static_cast<u64>(heap.uordblks) >> 10;
#else
    const u64 native_heap_kib = 0;
#endif
    const u64 gpu_tick = master_semaphore->KnownGpuTick();
    LOG_INFO(Render_Vulkan,
             "Process memory:{}; native heap {} KiB in use; command buffers made {}; submissions "
             "unfinished {} (last {} , GPU at {}); {} submissions in the last {:.0f} s",
             status, native_heap_kib, command_pool ? command_pool->ResourceCount() : 0,
             signal_value > gpu_tick ? signal_value - gpu_tick : 0, signal_value, gpu_tick,
             memory_log_submits, seconds);
    memory_log_submits = 0;
}

void Scheduler::HangNote(std::string note) {
    if (!MasterSemaphore::HangWatchEnabled()) {
        return;
    }
    Record([this, note = std::move(note)](vk::CommandBuffer) {
        if (hang_work_note.size() < 4096) {
            hang_work_note += hang_work_note.empty() ? note : "; " + note;
        }
    });
}

void Scheduler::HangRecord(const std::array<u64, 6>& hashes, bool compute) {
    ++hang_work_uses;
    for (HangPipeline& known : hang_work) {
        if (known.hashes == hashes && known.compute == (compute ? 1U : 0U)) {
            ++known.uses;
            return;
        }
    }
    if (hang_work.size() < 64) {
        hang_work.push_back({hashes, compute ? 1U : 0U, 1});
    }
}

// The pipelines of a submission, most used first: "s0:<hash>+s4:<hash> x12".
std::string Scheduler::FormatHangPipelines(const HangSubmission& submission, size_t max) {
    std::vector<const HangPipeline*> sorted;
    sorted.reserve(submission.pipelines.size());
    for (const HangPipeline& pipeline : submission.pipelines) {
        sorted.push_back(&pipeline);
    }
    std::ranges::stable_sort(sorted, [](const HangPipeline* a, const HangPipeline* b) {
        return a->uses > b->uses;
    });
    std::string text;
    for (size_t i = 0; i < sorted.size() && i < max; ++i) {
        const HangPipeline& pipeline = *sorted[i];
        std::string name;
        if (pipeline.compute != 0) {
            name = fmt::format("s6:{:016x}", pipeline.hashes[0]);
        } else {
            for (u32 stage = 0; stage < pipeline.hashes.size(); ++stage) {
                if (pipeline.hashes[stage] != 0) {
                    name += fmt::format("{}s{}:{:016x}", name.empty() ? "" : "+", stage,
                                        pipeline.hashes[stage]);
                }
            }
        }
        text += fmt::format("{}{} x{}", text.empty() ? "" : " ", name, pipeline.uses);
    }
    if (sorted.size() > max) {
        text += fmt::format(" (+{} more)", sorted.size() - max);
    }
    return text;
}

// At the first device loss: the submissions the GPU had not finished (the hung one is the
// first), with the pipelines each was recorded with, most used first.
void Scheduler::ReportLossWork() {
    // No refresh here: after a loss the driver signals every pending submission (P718H2 on
    // O1 then reported all ticks finished). The last tick seen before the loss is the evidence.
    const u64 gpu_tick = master_semaphore->KnownGpuTick();
    const u64 next_tick = master_semaphore->CurrentTick();
    std::scoped_lock lock{hang_mutex};
    const u64 last_submitted = hang_submissions.empty() ? 0 : hang_submissions.back().tick;
    // Each line goes to the log and to hang-watch.txt in the log folder, which the log's own
    // rotation at the next launch does not touch (capped at 1 MiB, then one .old copy).
    char stamp[32]{};
    const std::time_t now_time = std::time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%d %H:%M:%S", std::localtime(&now_time));
    std::string report = fmt::format("=== Hang watch report, {} ===\n", stamp);
    const auto emit = [&report](std::string line) {
        LOG_CRITICAL(Render_Vulkan, "Hang watch at device loss: {}", line);
        report += line;
        report += '\n';
    };
    emit(fmt::format("last finished GPU tick {}, last submitted {}, next to record {}; GPU "
                     "threads: {}",
                     gpu_tick, last_submitted, next_tick, VideoCommon::Nx2Crumbs::Describe()));
    emit(fmt::format("GPU tick advances, newest first: {}", master_semaphore->DescribeTickJumps()));
    // The last 40 submissions: the device loss may have marked the hung ones finished.
    u32 listed = 0;
    const size_t first = hang_submissions.size() > 40 ? hang_submissions.size() - 40 : 0;
    for (size_t index = first; index < hang_submissions.size(); ++index) {
        const HangSubmission& submission = hang_submissions[index];
        emit(fmt::format("{} tick {}{} ({} uses, {} pipelines): {}",
                         submission.tick <= gpu_tick ? "finished" : "UNFINISHED", submission.tick,
                         submission.waits ? " waits on a semaphore" : "", submission.uses,
                         submission.pipelines.size(), FormatHangPipelines(submission, 64)));
        if (!submission.note.empty()) {
            emit(fmt::format("tick {} split work: {}", submission.tick, submission.note));
        }
        if (++listed == 40) {
            break;
        }
    }
    std::error_code ec;
    const auto path = Common::FS::GetDufoliumPath(Common::FS::DufoliumPath::LogDir) /
                      "hang-watch.txt";
    if (std::filesystem::exists(path, ec) && std::filesystem::file_size(path, ec) > (1U << 20)) {
        auto old = path;
        old += ".old";
        std::filesystem::rename(path, old, ec);
    }
    if (std::FILE* const file = std::fopen(path.string().c_str(), "ab")) {
        std::fwrite(report.data(), 1, report.size(), file);
        std::fclose(file);
    }
}

// A stall the waits cannot report: the GPU tick stops while work is pending, or a waiter is
// stuck where no timeout reaches it. Logged once 5 s in, then every 15 s.
void Scheduler::HangWatchdog(std::stop_token token) {
    Common::SetCurrentThreadName("HangWatchdog");
    u64 last_gpu_tick = 0;
    auto last_change = std::chrono::steady_clock::now();
    auto next_report = last_change;
    while (!token.stop_requested()) {
        std::this_thread::sleep_for(std::chrono::seconds{1});
        master_semaphore->Refresh();
        const u64 gpu_tick = master_semaphore->KnownGpuTick();
        const u64 next_tick = master_semaphore->CurrentTick();
        const auto now = std::chrono::steady_clock::now();
        // Nothing submitted yet (the title is still loading): not a stall.
        if (gpu_tick != last_gpu_tick || next_tick <= 1) {
            last_gpu_tick = gpu_tick;
            last_change = now;
            continue;
        }
        if (now - last_change < std::chrono::seconds{5} || now < next_report) {
            continue;
        }
        next_report = now + std::chrono::seconds{15};
        bool worker_idle{};
        {
            std::scoped_lock lock{queue_mutex};
            worker_idle = worker_waiting && work_queue.empty();
        }
        const auto still = std::chrono::duration_cast<std::chrono::seconds>(now - last_change);
        // Ticks up to next_tick - 1 have been handed to the worker; the GPU being at
        // next_tick - 1 means every submission finished and the stall is on the CPU side.
        const bool gpu_pending = gpu_tick + 1 < next_tick;
        LOG_WARNING(Render_Vulkan,
                    "Hang watchdog: the GPU tick has been {} for {} s; next to record {}, worker "
                    "{}, {}",
                    gpu_tick, still.count(), next_tick,
                    worker_idle ? "idle with nothing queued" : "busy or with work queued",
                    gpu_pending ? "submitted GPU work is unfinished"
                                : "every submission finished (the stall is not on the GPU)");
        // DUF-156: where each GPU thread is, from its breadcrumbs.
        LOG_WARNING(Render_Vulkan, "Hang watchdog: GPU threads: {}",
                    VideoCommon::Nx2Crumbs::Describe());
        if (gpu_pending) {
            ReportStall(next_tick - 1, gpu_tick, next_tick, 0);
        } else if (worker_idle) {
            std::scoped_lock lock{VideoCore::g_cpu_side_stall_mutex};
            if (VideoCore::g_cpu_side_stall_handler) {
                VideoCore::g_cpu_side_stall_handler(static_cast<u64>(still.count()));
            }
        }
    }
}

// The submissions the GPU has not finished, with the pipelines each was recorded with.
void Scheduler::ReportStall(u64 tick, u64 gpu_tick, u64 next_tick, u64 waited_s) {
    std::scoped_lock lock{hang_mutex};
    const u64 last_submitted = hang_submissions.empty() ? 0 : hang_submissions.back().tick;
    LOG_WARNING(Render_Vulkan,
                "Hang watch: waited {} s for GPU tick {}; the GPU is at tick {}, the last "
                "submitted tick is {}, the next to record is {}",
                waited_s, tick, gpu_tick, last_submitted, next_tick);
    if (waited_s > 3) {
        return;
    }
    for (const HangSubmission& submission : hang_submissions) {
        if (submission.tick <= gpu_tick) {
            continue;
        }
        LOG_WARNING(Render_Vulkan,
                    "Hang watch: unfinished tick {}{} ({} uses, {} pipelines): {}",
                    submission.tick, submission.waits ? " waits on a semaphore" : "",
                    submission.uses, submission.pipelines.size(),
                    FormatHangPipelines(submission, 64));
    }
}

bool Scheduler::ShouldScissorProbeHash(u64 fragment_hash) const {
    return !scissor_probe_hashes.empty() &&
           std::find(scissor_probe_hashes.begin(), scissor_probe_hashes.end(), fragment_hash) !=
               scissor_probe_hashes.end();
}

bool Scheduler::ShouldScissorProbe(u64 fragment_hash) const {
    return fragment_hash != 0 && ShouldScissorProbeHash(fragment_hash) &&
           (trace_sample_frame & 1) != 0;
}

void Scheduler::ReportWorkTimes() {
    const u32 count = trace_work_count;
    trace_work_count = 0;
    if (count == 0) {
        return;
    }
    struct Result {
        u64 timestamp;
        u64 available;
    };
    std::vector<Result> results(count * 2);
    const auto result = device.GetLogical().GetQueryResults(
        *trace_work_pool, 0, count * 2, results.size() * sizeof(Result), results.data(),
        sizeof(Result), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (result != VK_SUCCESS) {
        return;
    }
    if (trace_work_stats_pool) {
        const auto stats_result = device.GetLogical().GetQueryResults(
            *trace_work_stats_pool, 0, count, count * sizeof(WorkStatsTrace),
            trace_work_stats.data(), sizeof(WorkStatsTrace),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        // Dispatches are timed without a statistics query, so their queries stay unavailable.
        if (stats_result != VK_SUCCESS && stats_result != VK_NOT_READY) {
            trace_work_stats_pool.reset();
            trace_work_stats.clear();
            LOG_WARNING(Render_Vulkan, "DUFOLIUM_DRAW_STATS disabled: query result {}",
                        static_cast<int>(stats_result));
        }
    }
    struct Totals {
        double total_ms{};
        double max_ms{};
        u32 count{};
        std::array<u32, 3> max_size{};
        u64 frag{};
        u64 vert{};
        u64 prims{};
        u64 max_frag{};
        double max_frag_ms{};
    };
    std::map<std::pair<u64, u64>, Totals> by_shaders;
    double total_ms{};
    bool stats_available{};
    for (u32 i = 0; i < count; ++i) {
        if (results[i * 2].available == 0 || results[i * 2 + 1].available == 0) {
            continue;
        }
        const double ms = static_cast<double>(Common::FrameTraceSwitch::TimestampDelta(
                              results[i * 2].timestamp, results[i * 2 + 1].timestamp,
                              trace_timestamp_bits)) *
                          trace_timestamp_period / 1e6;
        const WorkTrace& item = trace_work_items[i];
        Totals& totals = by_shaders[{item.hash, item.fragment_hash}];
        totals.total_ms += ms;
        ++totals.count;
        if (ms > totals.max_ms) {
            totals.max_ms = ms;
            totals.max_size = item.size;
        }
        if (trace_work_stats_pool && trace_work_stats[i].available != 0) {
            const auto& stats = trace_work_stats[i];
            totals.frag += stats.fragment_invocations;
            totals.vert += stats.vertex_invocations;
            totals.prims += stats.clipping_primitives;
            if (stats.fragment_invocations > totals.max_frag) {
                totals.max_frag = stats.fragment_invocations;
                totals.max_frag_ms = ms;
            }
            stats_available = true;
        }
        total_ms += ms;
    }
    std::vector<std::pair<std::pair<u64, u64>, Totals>> sorted(by_shaders.begin(),
                                                               by_shaders.end());
    std::ranges::sort(sorted, std::greater<>{},
                      [](const auto& entry) { return entry.second.total_ms; });
    if (sorted.size() > 8) {
        sorted.resize(8);
    }
    std::string slowest;
    for (const auto& [shaders, totals] : sorted) {
        const auto& [hash, fragment_hash] = shaders;
        slowest += fragment_hash == 0
                       ? fmt::format(" s6:{:016x}", hash)
                       : fmt::format(" s1:{:016x}+s5:{:016x}", hash, fragment_hash);
        slowest += fmt::format("={:.3f}ms/{}x(max {:.3f}ms size {}x{}x{})", totals.total_ms,
                               totals.count, totals.max_ms, totals.max_size[0],
                               totals.max_size[1], totals.max_size[2]);
        if (stats_available) {
            const double ns_per_frag = totals.frag == 0 ? 0.0 : totals.total_ms * 1e6 / totals.frag;
            slowest += fmt::format(" frag={} vert={} prims={} max_frag={} ns_per_frag={:.2f}",
                                   totals.frag, totals.vert, totals.prims, totals.max_frag,
                                   ns_per_frag);
        }
    }
    LOG_INFO(Render_Vulkan,
             "TRACE gpu_work renderer_frame={} timed={} timed_sum_ms={:.3f} probe={} slowest:{}",
             trace_sample_frame, count, total_ms, (trace_sample_frame & 1) ? 1 : 0, slowest);
}

void Scheduler::TraceGpuSubmission() {
    if (trace_gpu_pending) {
        master_semaphore->Refresh();
        if (!master_semaphore->IsFree(trace_gpu_tick)) {
            return;
        }
        struct Result {
            u64 timestamp;
            u64 available;
        };
        std::array<Result, TraceMaxSubmissions * 2> results{};
        const auto result = device.GetLogical().GetQueryResults(
            *trace_query_pool, 0, trace_gpu_count * 2, trace_gpu_count * 2 * sizeof(Result),
            results.data(), sizeof(Result),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if (result == VK_NOT_READY) {
            return;
        }
        if (result != VK_SUCCESS) {
            LOG_WARNING(Render_Vulkan, "TRACE gpu_timestamp disabled: query result {}",
                        static_cast<int>(result));
            trace_gpu_failed = true;
            return;
        }
        double total_ms{};
        std::array<std::pair<double, u32>, 4> slowest{};
        for (u32 i = 0; i < trace_gpu_count * 2; i += 2) {
            if (results[i].available == 0 || results[i + 1].available == 0) {
                return;
            }
            const auto ticks = Common::FrameTraceSwitch::TimestampDelta(
                results[i].timestamp, results[i + 1].timestamp, trace_timestamp_bits);
            const double duration_ms = static_cast<double>(ticks) * trace_timestamp_period / 1e6;
            total_ms += duration_ms;
            if (duration_ms >= 10.0 && duration_ms > slowest.back().first) {
                slowest.back() = {duration_ms, i / 2};
                std::ranges::sort(slowest, std::greater<>{});
            }
        }
        const double span_ms = trace_gpu_skipped == 0
            ? static_cast<double>(Common::FrameTraceSwitch::TimestampDelta(
                  results[0].timestamp, results[trace_gpu_count * 2 - 1].timestamp,
                  trace_timestamp_bits)) * trace_timestamp_period / 1e6
            : -1.0;
        LOG_INFO(Render_Vulkan,
                 "TRACE gpu_frame renderer_frame={} last_submission_tick={} "
                 "gpu_frame_span_ms={:.3f} gpu_submission_sum_ms={:.3f} "
                 "measured_submissions={} dropped_submissions={} "
                 "valid_bits={} period_ns={}",
                 trace_sample_frame, trace_gpu_tick, span_ms, total_ms, trace_gpu_count,
                 trace_gpu_skipped, trace_timestamp_bits, trace_timestamp_period);
        for (const auto& [duration_ms, index] : slowest) {
            if (duration_ms < 10.0) {
                continue;
            }
            const auto& work = trace_submissions[index];
            std::string shaders;
            for (u32 i = 0; i < work.num_shaders; ++i) {
                const auto& shader = work.shaders[i];
                shaders += fmt::format("{}s{}:{:016x}", shaders.empty() ? "" : ",",
                                       shader.stage, shader.hash);
            }
            LOG_INFO(Render_Vulkan,
                     "TRACE gpu_submission renderer_frame={} tick={} gpu_ms={:.3f} "
                     "draw_attempts={} dispatch_attempts={} shaders={} untracked_uses={}",
                     trace_sample_frame, work.tick, duration_ms, work.draw_attempts,
                     work.dispatch_attempts, shaders, work.untracked_uses);
        }
        if (Common::FrameTraceSwitch::Timeline()) {
            for (u32 i = 0; i < trace_gpu_count; ++i) {
                const auto& work = trace_submissions[i];
                LOG_INFO(Render_Vulkan,
                         "TRACE gpu_timeline renderer_frame={} frame={} submission={} "
                         "cpu_submit_ns={} gpu_begin_ns={} gpu_end_ns={} waits={} draws={} "
                         "dispatches={}",
                         trace_sample_frame, work.frame, i, work.cpu_submit_ns,
                         Common::FrameTraceSwitch::TimestampNs(results[i * 2].timestamp,
                                                            trace_timestamp_bits,
                                                            trace_timestamp_period),
                         Common::FrameTraceSwitch::TimestampNs(results[i * 2 + 1].timestamp,
                                                            trace_timestamp_bits,
                                                            trace_timestamp_period),
                         work.waits ? 1 : 0, work.draw_attempts, work.dispatch_attempts);
            }
        }
        ReportWorkTimes();
        trace_gpu_tick = 0;
        trace_gpu_count = 0;
        trace_gpu_skipped = 0;
        trace_gpu_pending = false;
        trace_gpu_rate.next = std::chrono::steady_clock::now() + std::chrono::seconds{1};
    }
    if (!trace_gpu_sampling || trace_gpu_count == TraceMaxSubmissions) {
        return;
    }
    current_upload_cmdbuf.ResetQueryPool(*trace_query_pool, trace_gpu_count * 2, 2);
    if (trace_gpu_count == 0 && trace_work_pool) {
        // Draws are timed inside render passes, where queries cannot be reset.
        current_upload_cmdbuf.ResetQueryPool(*trace_work_pool, 0, TraceMaxWork * 2);
        if (trace_work_stats_pool) {
            current_upload_cmdbuf.ResetQueryPool(*trace_work_stats_pool, 0, TraceMaxWork);
        }
    }
    current_upload_cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, *trace_query_pool,
                                        trace_gpu_count * 2);
    trace_gpu_recording = true;
}

u64 Scheduler::SubmitExecution(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore) {
    VideoCommon::Nx2WaitReasons::NoteSubmit(); // log only
    if (VideoCommon::Nx2Profile::Enabled()) {
        g_profile_submits.fetch_add(1, std::memory_order_relaxed);
        ReportSubmitCounts();
        pass_timer.Collect([this](u64 tick) { return IsFree(tick); }); // PERF-11
    }
    EndPendingOperations();
    InvalidateState();

    const u64 signal_value = master_semaphore->NextTick();
    RecordWithUploadBuffer([signal_semaphore, wait_semaphore, signal_value,
                            this](vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) {
        static constexpr VkMemoryBarrier WRITE_BARRIER{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        upload_cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, WRITE_BARRIER);
        upload_cmdbuf.End();
        if (gpu_time_recording) {
            cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *gpu_time_pool,
                                  gpu_time_next * 2 + 1);
            gpu_time_ticks[gpu_time_next] = signal_value;
            gpu_time_next = (gpu_time_next + 1) % GpuTimeSlots;
            gpu_time_recording = false;
        }
        bool timed = false;
        if (trace_gpu_recording) {
            cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *trace_query_pool,
                                 trace_gpu_count * 2 + 1);
            trace_gpu_tick = signal_value;
            trace_work.tick = signal_value;
            trace_work.frame = trace_window_frame;
            trace_work.waits = wait_semaphore != VK_NULL_HANDLE;
            trace_submissions[trace_gpu_count] = trace_work;
            ++trace_gpu_count;
            trace_gpu_recording = false;
            timed = true;
        } else if (trace_gpu_sampling) {
            ++trace_gpu_skipped;
        }
        if (trace_query_pool) {
            trace_work = {};
        }
        {
            // What the host reads once this submission is done (the storage write extents
            // native shaders report, BufferCache::ProcessWriteExtents): visible to it then.
            const VkMemoryBarrier host_read{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                   0, host_read);
        }
        cmdbuf.End();

        if (MasterSemaphore::HangWatchEnabled()) {
            std::scoped_lock hang_lock{hang_mutex};
            hang_submissions.push_back({signal_value, wait_semaphore != VK_NULL_HANDLE,
                                        hang_work_uses, std::move(hang_work),
                                        std::move(hang_work_note)});
            hang_work.clear();
            hang_work_note.clear();
            hang_work_uses = 0;
            if (hang_submissions.size() > 64) {
                hang_submissions.pop_front();
            }
        }

        if (on_submit) {
            on_submit();
        }
        LogProcessMemory(signal_value);

        std::scoped_lock lock{submit_mutex};
        if (timed && Common::FrameTraceSwitch::Timeline()) {
            trace_submissions[trace_gpu_count - 1].cpu_submit_ns =
                Common::FrameTraceSwitch::SteadyNs();
        }
        switch (const VkResult result = master_semaphore->SubmitQueue(
                    cmdbuf, upload_cmdbuf, signal_semaphore, wait_semaphore, signal_value)) {
        case VK_SUCCESS:
            // Log successful queue submission
            if (GPU::Logging::IsActive() &&
                Settings::values.gpu_log_vulkan_calls.GetValue()) {
                GPU::Logging::GPULogger::GetInstance().LogVulkanCall(
                    "vkQueueSubmit", "", VK_SUCCESS);
            }
            break;
        case VK_ERROR_DEVICE_LOST:
            device.ReportLoss();
            [[fallthrough]];
        default:
            vk::Check(result);
            break;
        }
        if (trace_frame_end != 0) {
            if (trace_gpu_sampling && trace_frames_left > 1) {
                --trace_frames_left;
                ++trace_window_frame;
            } else if (trace_gpu_sampling) {
                trace_gpu_pending = true;
                trace_gpu_sampling = false;
            }
            if (trace_query_pool && !trace_gpu_failed && !trace_gpu_pending &&
                !trace_gpu_sampling && trace_gpu_rate.Ready(std::chrono::steady_clock::now())) {
                trace_sample_frame = trace_frame_end + 1;
                trace_gpu_sampling = true;
                trace_frames_left = Common::FrameTraceSwitch::Timeline() ? TraceTimelineFrames : 1;
                trace_window_frame = 0;
            }
            trace_frame_end = 0;
        }
    });
    chunk->MarkSubmit();
    DispatchWork();
    return signal_value;
}

void Scheduler::AllocateNewContext() {
    // Enable counters once again. These are disabled when a command buffer is finished.
}

void Scheduler::InvalidateState() {
    ++recording_epoch;
    state.graphics_pipeline = nullptr;
    state.rescaling_defined = false;
    state.descriptor_buffer_bound = false;
    state_tracker.InvalidateCommandBufferState();
}

void Scheduler::EndPendingOperations() {
    FlushUploads();
    // Pause, don't reset: a submission can land between a guest's counter reset and its report,
    // and resetting here would drop the samples counted so far (the report then reads too low).
    query_cache->CounterClose(VideoCommon::QueryType::ZPassPixelCount64);
    EndRenderPass();
}

void Scheduler::FlushUploads() {
    if (!uploads_pending || upload_batch->Empty()) {
        uploads_pending = false;
        upload_batch->copies.clear();
        upload_batch->groups.clear();
        return;
    }
    // Copy the vectors so the recording thread retains their capacity while the worker uses them.
    const bool skip_read = UploadFoldPassEnd() && record_serial == fold_serial;
    if (UploadFoldPassEnd()) [[unlikely]] {
        NoteUploadFold(skip_read);
    }
    auto command = [copies = upload_batch->copies, groups = upload_batch->groups, skip_read](
                       vk::CommandBuffer cmdbuf) {
        UploadBatch::Record(cmdbuf, copies, groups, skip_read);
    };
    upload_batch->copies.clear();
    upload_batch->groups.clear();
    uploads_pending = false;
    Record(std::move(command));
}

bool Scheduler::UploadFoldPassEnd() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_UPLOAD_FOLD_PASS_END");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan,
                 "Upload read barriers folded into pass end barriers: {} "
                 "(DUFOLIUM_TEST_UPLOAD_FOLD_PASS_END)",
                 enabled ? "on" : "off");
        return enabled;
    }();
    return on;
}

void Scheduler::NoteUploadFold(bool folded) {
    ++fold_batches;
    fold_folded += folded ? 1 : 0;
    const u64 now = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count());
    if (fold_since_ns == 0) {
        fold_since_ns = now;
        return;
    }
    if (now - fold_since_ns < 10'000'000'000ULL) {
        return;
    }
    const double secs = static_cast<double>(now - fold_since_ns) / 1e9;
    LOG_INFO(Render_Vulkan,
             "Upload fold 10 s: {:.0f} in-order upload batches/s, {:.0f}/s right after a pass "
             "end (read barrier folded)",
             fold_batches / secs, fold_folded / secs);
    fold_batches = 0;
    fold_folded = 0;
    fold_since_ns = now;
}

bool Scheduler::PassEndOneBarrier() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_PASS_END_ONE_BARRIER");
        const bool enabled = value != nullptr && value[0] == '1';
        if (enabled) {
            LOG_INFO(Render_Vulkan, "Pass end barriers in one call (PERF-69): on");
        }
        return enabled;
    }();
    return on;
}

bool Scheduler::SkipIdleXfbBarrier() {
    // PERF-18b: the transform feedback output barrier at a pass end orders transform feedback
    // writes before vertex input and transfers. Without transform feedback since the last one,
    // it has nothing to order.
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_SKIP_XFB_BARRIER");
        const bool enabled = value != nullptr && value[0] == '1';
        if (enabled) {
            LOG_INFO(Render_Vulkan, "Pass end transform feedback barrier only after transform "
                                    "feedback (PERF-18b): on");
        }
        return enabled;
    }();
    return on;
}

void Scheduler::UploadBarrierOnce(vk::CommandBuffer upload_cmdbuf) {
    // DUFOLIUM_PERF_SUBMIT_USAGE=1 (PERF-42): uploads to bytes that only earlier submissions used
    // go to this upload command buffer, so its copies wait for that earlier work (reads and
    // writes) to finish first. One barrier per submission that has such a copy (it was one per
    // submission: ~2,400 a second in town, most with no copy after them).
    if (std::exchange(upload_barrier_done, true)) {
        return;
    }
    static constexpr VkMemoryBarrier EARLIER_WORK_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
    };
    upload_cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                  VK_PIPELINE_STAGE_TRANSFER_BIT, 0, EARLIER_WORK_BARRIER);
}

bool Scheduler::PrePassUploads() {
    // DUFOLIUM_PERF_PREPASS_UPLOADS=1 (PERF-43): an upload recorded inside a render pass whose
    // destination no command since the last pass end used runs just before the pass begins
    // instead of ending the pass (and reloading its attachments) to run in order.
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_PREPASS_UPLOADS");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan, "Perf uploads ahead of the render pass: {} "
                                "(DUFOLIUM_PERF_PREPASS_UPLOADS)",
                 enabled ? "on" : "off");
        return enabled;
    }();
    return on;
}

void Scheduler::NotePassUse(VkBuffer buffer, u64 offset, u64 size) {
    if (pass_uses_overflow) {
        return;
    }
    const u64 end = offset + size;
    // Draws bind the same ranges again and again: merge into the last few entries only (a
    // full scan per binding was ~1.9% of the GPU back thread). Unmerged repeats only cost
    // TryRecordPrePassUpload, which scans every entry, a few times per pass.
    static constexpr size_t MergeWindow = 8;
    const size_t first = pass_uses.size() > MergeWindow ? pass_uses.size() - MergeWindow : 0;
    for (size_t i = pass_uses.size(); i-- > first;) {
        PassUse& use = pass_uses[i];
        if (use.buffer == buffer && use.begin <= end && offset <= use.end) {
            use.begin = (std::min)(use.begin, offset);
            use.end = (std::max)(use.end, end);
            return;
        }
    }
    static constexpr size_t MaxPassUses = 512;
    if (pass_uses.size() >= MaxPassUses) {
        pass_uses_overflow = true; // too many to check: uploads end the pass as before
        return;
    }
    pass_uses.push_back({buffer, offset, end});
}

bool Scheduler::TryRecordPrePassUpload(VkBuffer src, VkBuffer dst,
                                       std::span<const VkBufferCopy> copies) {
    if (!PrePassUploads() || !pre_pass_uploads || !state.renderpass || pass_uses_overflow ||
        copies.empty()) {
        return false;
    }
    for (const VkBufferCopy& copy : copies) {
        const u64 begin = copy.dstOffset;
        const u64 end = copy.dstOffset + copy.size;
        for (const PassUse& use : pass_uses) {
            if (use.buffer == dst && begin < use.end && use.begin < end) {
                return false; // a draw since the pass began (or before it) uses these bytes
            }
        }
    }
    std::scoped_lock lock{pre_pass_uploads->mutex};
    if (pre_pass_uploads->ran) {
        return false; // the worker already recorded the pass begin
    }
    for (const VkBufferCopy& copy : copies) {
        pre_pass_uploads->copies.push_back({src, dst, copy});
    }
    return true;
}

bool Scheduler::MeshHoist() {
    // A hot switch (Common::HotSwitch), latched at each pass begin (MeshHoistInPass): a flip
    // takes effect at the next pass begin, so one pass never mixes hoisted and in-order draws.
    return Common::HotSwitch::On(Common::HotSwitch::Id::MeshHoist);
}

void Scheduler::CountMeshHoist(bool hoisted) {
    static std::atomic<u64> hoists{};
    static std::atomic<u64> misses{};
    static std::atomic<s64> next_log{};
    (hoisted ? hoists : misses).fetch_add(1, std::memory_order_relaxed);
    if (hoisted) {
        Common::HotSwitch::Used(Common::HotSwitch::Id::MeshHoist);
    }
    const s64 now = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 due = next_log.load(std::memory_order_relaxed);
    if (due == 0) {
        next_log.compare_exchange_strong(due, now + 10);
        return;
    }
    if (now >= due && next_log.compare_exchange_strong(due, now + 10)) {
        LOG_INFO(Render_Vulkan,
                 "Mesh emulation dispatches in 10 s: {} ahead of the open pass, {} ended it "
                 "(its begin already recorded)",
                 hoists.exchange(0), misses.exchange(0));
    }
}

bool Scheduler::TryRecordBeforePass(std::function<void(vk::CommandBuffer)>&& command) {
    if (!mesh_hoist_pass || !pre_pass_uploads || !state.renderpass) {
        return false;
    }
    std::scoped_lock lock{pre_pass_uploads->mutex};
    if (pre_pass_uploads->ran) {
        return false; // the worker already recorded the pass begin
    }
    pre_pass_uploads->commands.push_back(std::move(command));
    return true;
}

void Scheduler::PrePassSlot::Run(vk::CommandBuffer cmdbuf) {
    std::scoped_lock lock{mutex};
    ran = true;
    const auto run_commands = [&] {
        for (auto& command : commands) {
            command(cmdbuf);
        }
        commands.clear();
    };
    if (copies.empty()) {
        run_commands();
        return;
    }
    // Same barriers as an in-order upload: after earlier work, before everything later.
    static constexpr VkMemoryBarrier READ_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
    };
    static constexpr VkMemoryBarrier WRITE_BARRIER{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, READ_BARRIER);
    size_t first = 0;
    for (size_t i = 1; i <= copies.size(); ++i) {
        if (i < copies.size() && copies[i].src == copies[first].src &&
            copies[i].dst == copies[first].dst) {
            continue;
        }
        std::vector<VkBufferCopy> regions;
        regions.reserve(i - first);
        for (size_t j = first; j < i; ++j) {
            regions.push_back(copies[j].region);
        }
        cmdbuf.CopyBuffer(copies[first].src, copies[first].dst, regions);
        first = i;
    }
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                           vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, 0, WRITE_BARRIER);
    run_commands();
}

bool Scheduler::WfiKeepPass() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_WFI_KEEP_PASS");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan, "Perf wait-for-idle keeps the render pass: {} "
                                "(DUFOLIUM_PERF_WFI_KEEP_PASS)",
                 enabled ? "on" : "off");
        return enabled;
    }();
    return on;
}

bool Scheduler::NoteWfiStoreBreak() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_WFI_STORE_BREAK");
        const bool enabled = value == nullptr || value[0] != '0';
        LOG_INFO(Render_Vulkan,
                 "Wait-for-idle store break: {} (DUFOLIUM_TEST_WFI_STORE_BREAK)",
                 !enabled ? "off (=0)"
                 : value == nullptr
                     ? "on (default), a storage-writing draw ends a pass with a barrier pending"
                     : "on, a storage-writing draw ends a pass with a barrier pending");
        return enabled;
    }();
    if (!on) {
        return false;
    }
    static std::atomic<u64> breaks{};
    const u64 count = breaks.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count <= 8 || (count & (count - 1)) == 0) {
        LOG_INFO(Render_Vulkan,
                 "Wait-for-idle store break: {} passes ended before a storage-writing draw "
                 "(DUFOLIUM_TEST_WFI_STORE_BREAK)",
                 count);
    }
    return true;
}

void Scheduler::EndRenderPass()
    {
        RealizeDeferredClear();
        if (!state.renderpass) {
            RecordAfterPassCommands();
            if (deferred_sync_owed) {
                SettleDeferredQuerySync();
            }
            return;
        }
        ++recording_epoch;
        if (pre_pass_uploads) {
            pre_pass_uploads.reset();
        }
        pass_uses.clear();
        pass_uses_overflow = false;
        // PERF-15b: a wait-for-idle kept inside this pass gets its full barrier after the pass.
        const bool deferred_wfi = WfiKeepPass() && fragment_barrier.Pending();
        fragment_barrier.Reset();
        render_pass_has_stores = false;
        ++render_pass_serial;

        query_cache->CounterClose(VideoCommon::QueryType::StreamingByteCount);

        // Log render pass end
        if (GPU::Logging::IsActive() &&
            Settings::values.gpu_log_vulkan_calls.GetValue()) {
            GPU::Logging::GPULogger::GetInstance().LogRenderPassEnd();
        }

        query_cache->CounterEnable(VideoCommon::QueryType::ZPassPixelCount64, false);
        query_cache->NotifySegment(false);
        if (ImageWatchEnabled()) {
            ImageWatchPassEnd(
                fmt::format("images={} stores={} depth_written={}", num_renderpass_images,
                            render_pass_has_stores, state.renderpass_depth_written));
        }

        const u32 timer_end = pass_timer.EndPass(CurrentTick()); // PERF-11
        const VkQueryPool timer_pool = pass_timer.Enabled() ? pass_timer.Pool() : VkQueryPool{};
        const bool fold_uploads = UploadFoldPassEnd();
        Record([num_images = num_renderpass_images, timer_end, timer_pool, deferred_wfi,
                       fold_uploads,
                       images = renderpass_images,
                       ranges = renderpass_image_ranges,
                       has_transform_feedback = device.IsExtTransformFeedbackSupported() &&
                                                (!SkipIdleXfbBarrier() ||
                                                 std::exchange(transform_feedback_since_barrier,
                                                               false))](
                          vk::CommandBuffer cmdbuf) {
            std::array<VkImageMemoryBarrier, 9> barriers;
            for (size_t i = 0; i < num_images; ++i) {
                const VkImageSubresourceRange& range = ranges[i];
                const bool is_color = (range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
                const bool is_depth_stencil = (range.aspectMask
                                              & (VK_IMAGE_ASPECT_DEPTH_BIT
                                                 | VK_IMAGE_ASPECT_STENCIL_BIT)) !=0;

                VkAccessFlags src_access = 0;

                if (is_color)
                    src_access |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                else if (is_depth_stencil)
                    src_access |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                else
                    src_access |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                                  | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

                barriers[i] = VkImageMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = src_access,
                        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                                         | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT
                                         | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                                         | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                                         | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = images[i],
                        .subresourceRange = range,
                };
            }
            cmdbuf.EndRenderPass();
            if (timer_end != PassTimer::NoSlot) {
                cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timer_pool,
                                      timer_end * 2 + 1);
            }
            if (PassEndOneBarrier()) {
                // PERF-69: the pass end's barriers in one call. One sync point instead of two or
                // three back to back (the profile: the transform feedback one followed the image
                // one 3,555 times a second, with nothing between).
                std::array<VkMemoryBarrier, 3> memory{};
                size_t num_memory = 0;
                VkPipelineStageFlags src = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                VkPipelineStageFlags dst = vk::PIPELINE_STAGE_GRAPHICS_COMPUTE;
                if (deferred_wfi) {
                    memory[num_memory++] = VkMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                    };
                    src |= VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                    dst |= VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                }
                if (fold_uploads) {
                    // What an upload batch's read barrier would order (UploadFoldPassEnd).
                    memory[num_memory++] = VkMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                        .dstAccessMask =
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    };
                    src |= vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER;
                    dst |= VK_PIPELINE_STAGE_TRANSFER_BIT;
                }
                if (has_transform_feedback) {
                    memory[num_memory++] = VkMemoryBarrier{
                        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                        .pNext = nullptr,
                        .srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT,
                        .dstAccessMask =
                            VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    };
                    src |= VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT;
                    dst |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
                }
                if (num_images != 0 || num_memory != 0) {
                    cmdbuf.PipelineBarrier(src, dst, 0, vk::Span(memory.data(), num_memory), {},
                                           vk::Span(barriers.data(), num_images));
                }
                return;
            }
            if (deferred_wfi) {
                // The barrier RasterizerVulkan::WaitForIdle would have recorded: later work waits
                // for everything before and sees its writes.
                static constexpr VkMemoryBarrier WFI_BARRIER{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, WFI_BARRIER);
            }
            if (fold_uploads) [[unlikely]] {
                // UploadFoldPassEnd: the image barriers and an upload batch's read barrier in
                // one sync point.
                static constexpr VkMemoryBarrier FOLD_READ_BARRIER{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                };
                cmdbuf.PipelineBarrier(vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                                       vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, 0,
                                       vk::Span(&FOLD_READ_BARRIER, 1), {},
                                       vk::Span(barriers.data(), num_images));
            } else {
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, vk::PIPELINE_STAGE_GRAPHICS_COMPUTE,
                                       0, nullptr, nullptr, vk::Span(barriers.data(), num_images));
            }
            if (has_transform_feedback) {
                static constexpr VkMemoryBarrier XFB_OUTPUT_BARRIER{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT,
                    .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT,
                                       VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, XFB_OUTPUT_BARRIER);
            }
        });

        if (fold_uploads) [[unlikely]] {
            fold_serial = record_serial; // the barrier just recorded
        }
        state.renderpass = VkRenderPass{};
        state.base_renderpass = VkRenderPass{};
        num_renderpass_images = 0;
        RecordAfterPassCommands();
        if (deferred_sync_owed) {
            SettleDeferredQuerySync();
        }
    }

namespace {
/// DUFOLIUM_DEFER_WFI_QUERY_SYNC counts for the 10 s line (recording thread only)
struct DeferredSyncCounts {
    u64 deferred{};  ///< wait-for-idle syncs moved to the pass end
    u64 at_end{};    ///< passes that ended on their own with copies waiting (no extra end)
    std::array<u64, static_cast<size_t>(Scheduler::DeferredSyncForce::Count)> forced{};
    std::chrono::steady_clock::time_point window_start{};
};
DeferredSyncCounts g_deferred_sync;
std::optional<Scheduler::DeferredSyncForce> g_deferred_sync_forcing;

void ReportDeferredSync() {
    auto& c = g_deferred_sync;
    const auto now = std::chrono::steady_clock::now();
    if (c.window_start == std::chrono::steady_clock::time_point{}) {
        c.window_start = now;
        return;
    }
    if (now - c.window_start < std::chrono::seconds{10}) {
        return;
    }
    const double seconds = std::chrono::duration<double>(now - c.window_start).count();
    LOG_INFO(Render_Vulkan,
             "Deferred WFI query sync (DUFOLIUM_DEFER_WFI_QUERY_SYNC) in {:.0f} s: {} deferred, "
             "{} flushed at a natural pass end, {} forced by a draw over a synced range, {} "
             "forced by conditional rendering",
             seconds, c.deferred, c.at_end,
             c.forced[static_cast<size_t>(Scheduler::DeferredSyncForce::Draw)],
             c.forced[static_cast<size_t>(Scheduler::DeferredSyncForce::Conditional)]);
    c = DeferredSyncCounts{};
    c.window_start = now;
}
} // Anonymous namespace

bool Scheduler::DeferWfiQuerySync() {
    static const bool on = [] {
        // Default on (speed group SPD-3, flat = win); DUFOLIUM_DEFER_WFI_QUERY_SYNC=0 turns it off.
        const char* const value = std::getenv("DUFOLIUM_DEFER_WFI_QUERY_SYNC");
        const bool enabled = value == nullptr || value[0] != '0';
        LOG_INFO(Render_Vulkan,
                 "DUFOLIUM_DEFER_WFI_QUERY_SYNC: wait-for-idle query copies inside a pass run "
                 "when the pass ends: {}",
                 enabled ? "on (default)" : "off (=0)");
        return enabled;
    }();
    return on;
}

void Scheduler::NoteDeferredQuerySync() {
    deferred_sync_owed = true;
    ++g_deferred_sync.deferred;
}

void Scheduler::ForceDeferredQuerySync(DeferredSyncForce reason, std::source_location location) {
    if (!deferred_sync_owed) {
        return;
    }
    g_deferred_sync_forcing = reason;
    RequestOutsideRenderPassOperationContext(location);
    g_deferred_sync_forcing.reset();
}

void Scheduler::SettleDeferredQuerySync() {
    deferred_sync_owed = false;
    deferred_sync_ranges.clear();
    if (g_deferred_sync_forcing) {
        ++g_deferred_sync.forced[static_cast<size_t>(*g_deferred_sync_forcing)];
    } else {
        ++g_deferred_sync.at_end;
    }
    ReportDeferredSync();
}

void Scheduler::RecordAfterPassCommands() {
    if (after_pass_commands.empty()) [[likely]] {
        return;
    }
    auto commands = std::move(after_pass_commands);
    after_pass_commands.clear();
    for (auto& command : commands) {
        Record([command = std::move(command)](vk::CommandBuffer cmdbuf) { command(cmdbuf); });
    }
}


void Scheduler::AcquireNewChunk() {
    std::scoped_lock rl{reserve_mutex};

    if (chunk_reserve.empty()) {
        // If we don't have anything reserved, we need to make a new chunk.
        chunk = std::make_unique<CommandChunk>();
    } else {
        // Otherwise, we can just take from the reserve.
        chunk = std::move(chunk_reserve.back());
        chunk_reserve.pop_back();
    }
}

} // namespace Vulkan
