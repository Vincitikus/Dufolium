// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <chrono>
#include <thread>

#include <sys/prctl.h>
#if defined(__linux__)
#include <sched.h>
#endif
#include <cstdlib>

#include "common/title_defaults.h"
#include "common/assert.h"
#include "common/cpu_frame_trace.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/thread.h"
#include "core/core.h"
#include "core/frontend/graphics_context.h"
#include "video_core/control/scheduler.h"
#include "video_core/dma_pusher.h"
#include "video_core/gpu.h"
#include "video_core/gpu_thread.h"
#include "video_core/nx2_wait_reasons.h"
#include "video_core/gpu_split.h"
#include "video_core/nx2.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/nx2_crumbs.h"
#include "video_core/nx2_profile.h"
#include "video_core/host1x/host1x.h"
#include "video_core/renderer_base.h"

namespace VideoCommon::GPUThread {

namespace {

// Tells a CPU thread waiting in PushCommand that its command ran.
void SignalCommand(SynchState& state, u64 fence, bool block) {
    state.signaled_fence.store(fence);
    if (block) {
        // We have to lock the write_lock to ensure that the condition_variable wait not get a
        // race between the check and the lock itself.
        std::scoped_lock lk{state.write_lock};
        state.cv.notify_all();
    }
}

} // Anonymous namespace

ThreadManager::ThreadManager(Core::System& system_)
    : system{system_}
{}

ThreadManager::~ThreadManager() = default;

void ThreadManager::StartThread(VideoCore::RendererBase& renderer, Core::Frontend::GraphicsContext& context, Tegra::Control::Scheduler& scheduler) {
    rasterizer = renderer.ReadRasterizer();
    // PERF-5, read before the thread starts so every notifier sees it set.
    if (static bool read{}; !read) {
        read = true;
        const char* const event_wake = std::getenv("DUFOLIUM_PERF_EVENT_WAKE");
        Tegra::g_nx2_event_wake = event_wake != nullptr && event_wake[0] == '1';
        LOG_INFO(HW_GPU, "Perf event wake: {} (DUFOLIUM_PERF_EVENT_WAKE)",
                 Tegra::g_nx2_event_wake ? "on" : "off");
    }
    thread = std::jthread([&](std::stop_token stop_token) {
        const Common::CpuFrameTrace::Registration cpu_trace{Common::CpuFrameTrace::Role::GpuCommand};
        Common::SetCurrentThreadName("GPU");
        const Common::TitleDefaults::GameThreadMark game_thread_mark;
        VideoCommon::GpuSplit::MarkGpuThread();
        VideoCommon::Nx2Crumbs::RegisterThread("GPU");
        // The pending-channel polls below sleep 50 us; the default timer slack adds up to 50 more.
        prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
        Common::SetCurrentThreadPriority(Common::ThreadPriority::Critical);
        Common::ApplyTestNice("front"); // DUFOLIUM_TEST_NICE (a test)
        Common::SetCurrentThreadToPrimeCore(1);
        if (Settings::values.pin_gpu_threads.GetValue()) {
            Common::PinCurrentThread(Common::PinnedRole::GpuFront);
        }
        system.RegisterHostThread();

        auto current_context = context.Acquire();
        CommandDataContainer next;
        // When a pending channel last moved or a command arrived (see the polling below).
        auto last_progress = std::chrono::steady_clock::now();
        namespace Profile = VideoCommon::Nx2Profile;
        auto& split = VideoCommon::GpuSplit::Get();
        // PERF-5 (DUFOLIUM_PERF_EVENT_WAKE): for PendingPoll after the
        // last progress the thread spins, looking at the words the channels wait on every
        // WordCheckPeriod and polling the channels in full every PendingPollPeriod; then it
        // blocks in the OS 500 us at a time. A wake (new command, GPU latch, list copy tick) ends
        // either at once.
        constexpr std::chrono::nanoseconds PendingPoll = std::chrono::microseconds{500};
        constexpr std::chrono::nanoseconds PendingPollPeriod = std::chrono::microseconds{20};
        constexpr std::chrono::nanoseconds WordCheckPeriod = std::chrono::microseconds{2};
        // In the order of Nx2WaitReasons::WaitEnd.
        enum class WaitEnd { None, Woken, Stored, PollTimedOut, SleepTimedOut };
        WaitEnd last_wait = WaitEnd::None;
        // DUFOLIUM_PERF_SUBMIT_ON_SUSPEND: asked once per run of waits, until a channel resumes.
        bool submit_on_suspend_asked = false;
        const auto submit_on_suspend = [&split, &submit_on_suspend_asked] {
            if (submit_on_suspend_asked) [[likely]] {
                return;
            }
            submit_on_suspend_asked = true;
            if (Common::HotSwitch::On(Common::HotSwitch::Id::SubmitOnSuspend)) [[unlikely]] {
                split.RequestSubmitOnSuspend();
            }
        };
        auto& wake = Tegra::Nx2PendingWake::Get();
        auto& waiters = Tegra::Nx2SemaphoreWaiters::Get();
        auto& acquire_stats = VideoCommon::g_acquire_stats;
        while (!stop_token.stop_requested()) {
            Profile::Report();
            split.MaybeStart(system);
            if (Tegra::g_nx2_event_wake && scheduler.HasPendingChannels()) {
                // Arm before looking: a wake after it ends the next wait.
                wake.Arm();
                bool resumed = false;
                {
                    Profile::Scope scope{Profile::Zone::ResumePending};
                    resumed = scheduler.ResumePending(system.GPU());
                }
                if (resumed) {
                    submit_on_suspend_asked = false;
                    VideoCommon::Nx2WaitReasons::PendingResumed(static_cast<VideoCommon::Nx2WaitReasons::WaitEnd>(last_wait));
                }
                const bool popped = state.queue.TryPop(next);
                if (resumed || popped) {
                    if (last_wait == WaitEnd::PollTimedOut) {
                        VideoCommon::Count(acquire_stats.front_found_polling);
                    } else if (last_wait == WaitEnd::SleepTimedOut) {
                        VideoCommon::Count(acquire_stats.front_found_late);
                    }
                    last_wait = WaitEnd::None;
                    last_progress = std::chrono::steady_clock::now();
                }
                if (!popped) {
                    if (!scheduler.HasPendingChannels()) {
                        continue;
                    }
                    submit_on_suspend();
                    Profile::Scope scope{Profile::Zone::PendingSleep};
                    VideoCommon::Nx2WaitReasons::PendingWaitScope pending_wait{[&split] {
                        return split.Active() ? split.SentPosition() - split.RanPosition() : u64{};
                    }};
                    VideoCommon::Nx2WaitReasons::FrontWaitScope both_waiting{
                        VideoCommon::Nx2WaitReasons::FrontWait::Pending};
                    const auto now = std::chrono::steady_clock::now();
                    bool woken = false;
                    if (now - last_progress < PendingPoll) {
                        VideoCommon::Count(acquire_stats.front_polls);
                        last_wait = WaitEnd::PollTimedOut;
                        const auto poll_end =
                            std::min(now + PendingPollPeriod, last_progress + PendingPoll);
                        auto until = now;
                        do {
                            until = std::min(std::chrono::steady_clock::now() + WordCheckPeriod,
                                             poll_end);
                            if (wake.Poll(until)) {
                                woken = true;
                                break;
                            }
                            if (waiters.WordStored()) {
                                VideoCommon::Count(acquire_stats.front_stored);
                                last_wait = WaitEnd::Stored;
                                break;
                            }
                        } while (until < poll_end);
                    } else {
                        VideoCommon::Count(acquire_stats.front_sleeps);
                        last_wait = WaitEnd::SleepTimedOut;
                        woken = wake.Sleep(std::chrono::microseconds{500});
                    }
                    if (woken) {
                        VideoCommon::Count(acquire_stats.front_woken);
                        last_wait = WaitEnd::Woken;
                    }
                    continue;
                }
            } else if (scheduler.HasPendingChannels()) {
                // Suspended channels wait on semaphores the CPU releases: poll them meanwhile.
                bool resumed = false;
                {
                    Profile::Scope scope{Profile::Zone::ResumePending};
                    resumed = scheduler.ResumePending(system.GPU());
                }
                if (resumed) {
                    submit_on_suspend_asked = false;
                    VideoCommon::Nx2WaitReasons::PendingResumed(VideoCommon::Nx2WaitReasons::WaitEnd::None);
                    last_progress = std::chrono::steady_clock::now();
                }
                if (!state.queue.TryPop(next)) {
                    if (!scheduler.HasPendingChannels()) {
                        continue;
                    }
                    // The CPU usually releases the semaphore soon after: poll for half a
                    // millisecond, then in short sleeps. A game waits here ~330 times a
                    // second and its present waits for the work behind them: with 1 ms sleeps the
                    // present waited ~17 ms a frame in forest village, with 50 us ~1 ms. A channel
                    // still waiting after 2 s (menus, loading) goes back to 1 ms sleeps.
                    submit_on_suspend();
                    Profile::Scope scope{Profile::Zone::PendingSleep};
                    VideoCommon::Nx2WaitReasons::PendingWaitScope pending_wait{[&split] {
                        return split.Active() ? split.SentPosition() - split.RanPosition() : u64{};
                    }};
                    VideoCommon::Nx2WaitReasons::FrontWaitScope both_waiting{
                        VideoCommon::Nx2WaitReasons::FrontWait::Pending};
                    VideoCommon::Nx2Crumbs::Scope crumb{VideoCommon::Nx2Crumbs::Phase::FrontPendingSleep};
                    const auto waited = std::chrono::steady_clock::now() - last_progress;
                    if (waited < std::chrono::microseconds{500}) {
                        std::this_thread::yield();
                    } else if (waited < std::chrono::seconds{2}) {
                        std::this_thread::sleep_for(std::chrono::microseconds{50});
                    } else {
                        std::this_thread::sleep_for(std::chrono::milliseconds{1});
                    }
                    continue;
                }
            } else {
                Profile::Scope scope{Profile::Zone::Idle};
                VideoCommon::Nx2WaitReasons::FrontWaitScope both_waiting{
                    VideoCommon::Nx2WaitReasons::FrontWait::Idle};
                VideoCommon::Nx2Crumbs::Scope crumb{VideoCommon::Nx2Crumbs::Phase::FrontIdle};
                state.queue.PopWait(next, stop_token);
            }
            if (stop_token.stop_requested()) {
                break;
            }
            VideoCommon::Nx2Crumbs::Enter(VideoCommon::Nx2Crumbs::Phase::FrontCommand,
                                          static_cast<u32>(next.data.index()));
            if (split.Active()) {
                // Only command lists are parsed here; everything else runs on the back thread
                // in order, and so does the signal that the command ran.
                auto* const rasterizer_ptr = renderer.ReadRasterizer();
                if (auto* submit_list = std::get_if<SubmitListCommand>(&next.data)) {
                    Profile::Scope scope{Profile::Zone::Push};
                    // Guest writes collected for the GPU thread (deferred NCE stores, HLE
                    // writes) were made before this submission: apply them before its commands.
                    split.Defer([rasterizer_ptr] {
                        Tegra::nx2_gather_before_list = true;
                        rasterizer_ptr->InvalidateGPUCache();
                        Tegra::nx2_gather_before_list = false;
                    });
                    scheduler.Push(system.GPU(), submit_list->channel, std::move(submit_list->entries));
                } else if (std::holds_alternative<GPUTickCommand>(next.data)) {
                    // TickWork ends fast draw reuse itself when it runs a request.
                    split.Defer([gpu = &system.GPU()] { gpu->TickWork(); },
                                VideoCommon::GpuSplit::FastDrawNeutral);
                } else if (auto* run = std::get_if<RunCommand>(&next.data)) {
                    if (run->before_later_reads) {
                        // GPU memory maps unmap caches (UnmapMemory downloads): the back's state.
                        split.DeferFunction(std::move(run->func));
                        split.Drain(VideoCommon::DrainSite::Map);
                    } else {
                        split.DeferFunction(std::move(run->func));
                    }
                } else if (const auto* flush = std::get_if<FlushRegionCommand>(&next.data)) {
                    split.Defer([rasterizer_ptr, addr = flush->addr, size = flush->size] {
                        rasterizer_ptr->FlushRegion(addr, size);
                    });
                } else if (const auto* invalidate = std::get_if<InvalidateRegionCommand>(&next.data)) {
                    split.Defer([rasterizer_ptr, addr = invalidate->addr, size = invalidate->size] {
                        rasterizer_ptr->OnCacheInvalidation(addr, size);
                    });
                } else {
                    ASSERT(false);
                }
                split.Defer([state_ptr = &state, fence = next.fence, block = next.block] {
                    SignalCommand(*state_ptr, fence, block);
                }, VideoCommon::GpuSplit::FastDrawNeutral);
                split.Publish();
                last_progress = std::chrono::steady_clock::now();
                continue;
            }
            // Match split Call boundaries before callbacks, flushes and invalidations, and
            // conservatively end reuse at each submitted list, including channel changes.
            VideoCommon::Nx2FastDraw::BreakUnsplit(VideoCommon::Nx2FastDraw::Reason::Call);
            if (auto* submit_list = std::get_if<SubmitListCommand>(&next.data)) {
                Profile::Scope scope{Profile::Zone::Push};
                Tegra::nx2_gather_before_list = true;
                renderer.ReadRasterizer()->InvalidateGPUCache();
                Tegra::nx2_gather_before_list = false;
                scheduler.Push(system.GPU(), submit_list->channel, std::move(submit_list->entries));
            } else if (std::holds_alternative<GPUTickCommand>(next.data)) {
                Profile::Scope scope{Profile::Zone::Tick};
                system.GPU().TickWork();
            } else if (auto* run = std::get_if<RunCommand>(&next.data)) {
                Profile::Scope scope{Profile::Zone::Run};
                run->func();
            } else if (const auto* flush = std::get_if<FlushRegionCommand>(&next.data)) {
                Profile::Scope scope{Profile::Zone::FlushInvalidate};
                renderer.ReadRasterizer()->FlushRegion(flush->addr, flush->size);
            } else if (const auto* invalidate = std::get_if<InvalidateRegionCommand>(&next.data)) {
                Profile::Scope scope{Profile::Zone::FlushInvalidate};
                renderer.ReadRasterizer()->OnCacheInvalidation(invalidate->addr, invalidate->size);
            } else {
                ASSERT(false);
            }
            SignalCommand(state, next.fence, next.block);
            last_progress = std::chrono::steady_clock::now();
        }
    });
}

void ThreadManager::SubmitList(s32 channel, Tegra::CommandList&& entries, bool is_async) {
    PushCommand(SubmitListCommand(channel, std::move(entries)), false, is_async);
}

void ThreadManager::FlushRegion(DAddr addr, u64 size, bool is_async) {
    if (!is_async) {
        // Always flush with synchronous GPU mode
        PushCommand(FlushRegionCommand(addr, size), false, is_async);
    }
}

void ThreadManager::TickGPU(bool is_async) {
    PushCommand(GPUTickCommand(), false, is_async);
}

void ThreadManager::Run(std::function<void()>&& func, bool is_async, bool before_later_reads) {
    PushCommand(RunCommand{std::move(func), before_later_reads}, false, is_async);
}

void ThreadManager::InvalidateRegion(DAddr addr, u64 size) {
    rasterizer->OnCacheInvalidation(addr, size);
}

void ThreadManager::FlushAndInvalidateRegion(DAddr addr, u64 size, bool is_async) {
    if (Settings::IsGPULevelHighAt(Settings::HighGate::FlushOnInvalidate)) {
        if (!is_async) {
            PushCommand(FlushRegionCommand(addr, size), false, is_async);
        } else {
            auto& gpu = system.GPU();
            const u64 fence = gpu.RequestFlush(addr, size);
            TickGPU(is_async);
            gpu.WaitForSyncOperation(fence);
        }
    }
    rasterizer->OnCacheInvalidation(addr, size);
}

u64 ThreadManager::PushCommand(CommandData&& command_data, bool block, bool is_async) {
    if (!is_async) {
        // In synchronous GPU mode, block the caller until the command has executed
        block = true;
    }

    std::unique_lock lk(state.write_lock);
    const u64 fence{++state.last_fence};
    state.queue.EmplaceWait(std::move(command_data), fence, block);
    if (Tegra::g_nx2_event_wake) {
        Tegra::Nx2PendingWake::Get().Notify(); // PERF-5
    }

    if (block) {
        state.cv.wait(lk, thread.get_stop_token(), [this, fence] {
            return fence <= state.signaled_fence.load(std::memory_order_relaxed);
        });
    }

    return fence;
}

void ThreadManager::NotifyShutdown() {
    if (thread.joinable()) {
        thread.request_stop();
        thread.join();
    }
    VideoCommon::GpuSplit::Get().Stop();
}

} // namespace VideoCommon::GPUThread
