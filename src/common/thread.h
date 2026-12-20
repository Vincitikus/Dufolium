// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2013 Dolphin Emulator Project
// SPDX-FileCopyrightText: 2014 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <string>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include "common/common_types.h"
#include "common/polyfill_thread.h"

namespace Common {

class Event {
public:
    void Set() {
        std::scoped_lock lk{mutex};
        if (!is_set) {
            is_set = true;
            condvar.notify_one();
        }
    }

    void Wait() {
        std::unique_lock lk{mutex};
        condvar.wait(lk, [&] { return is_set.load(); });
        is_set = false;
    }

    bool WaitFor(const std::chrono::nanoseconds time);

    template<class Clock, class Duration>
    bool WaitUntil(const std::chrono::time_point<Clock, Duration> time) {
        std::unique_lock lk{mutex};
        if (!condvar.wait_until(lk, time, [this] { return is_set.load(); }))
            return false;
        is_set = false;
        return true;
    }

    void Reset() {
        std::unique_lock lk{mutex};
        // no other action required, since wait loops on the predicate and any lingering signal will
        // get cleared on the first iteration
        is_set = false;
    }

    [[nodiscard]] bool IsSet() const {
        return is_set;
    }

private:
    alignas(64) std::atomic<bool> is_set{false};
    std::condition_variable condvar;
    std::mutex mutex;
};

class Barrier {
public:
    explicit Barrier(std::size_t count_) : count(count_) {}

    /// Blocks until all "count" threads have called Sync()
    bool Sync(std::stop_token token = {}) {
        std::unique_lock lk{mutex};
        const std::size_t current_generation = generation;

        if (++waiting == count) {
            generation++;
            waiting = 0;
            condvar.notify_all();
            return true;
        } else {
            condvar.wait(lk, token,
                        [this, current_generation] { return current_generation != generation; });
            return !token.stop_requested();
        }
    }

private:
    std::condition_variable_any condvar;
    std::mutex mutex;
    std::size_t count;
    std::size_t waiting = 0;
    std::size_t generation = 0; // Incremented once each time the barrier is used
};

enum class ThreadPriority : u32 {
    Low = 0,
    Normal = 1,
    High = 2,
    VeryHigh = 3,
    Critical = 4,
};

enum class ThreadPlacement : u32 {
    Default = 0,
    Background = 1,
    Efficiency = 2,
};

void SetCurrentThreadPriority(ThreadPriority new_priority);
/// DUFOLIUM_TEST_NICE=role:nice,... (a test, read once): sets this thread's nice value when its
/// role is listed, after its usual priority. Roles: fence (GPUFencingThread), worker
/// (VulkanWorker), timing (HostTiming), front (GPU), back (GPUBack), core0 to core5, and native
/// (see StartTestNiceScan). Unlisted roles (and no variable) keep their priority.
void ApplyTestNice(const char* role);
/// DUFOLIUM_TEST_NICE lists `role`.
bool TestNiceListed(const char* role);
/// DUFOLIUM_THREAD_MAP=1 (log only) runs the same scans without changing any nice.
/// Role `native` (a test): every thread named "NativeEmulation" (the frontend's emulation thread
/// and the unnamed threads it created, driver ones included), found in /proc at 2, 5, 15, 30 and
/// 60 s, gets that nice; the 2 s and 60 s scans log every thread's id and name. Once.
void StartTestNiceScan();
/// With DUFOLIUM_THREAD_MAP=1 or role `native` listed: logs the calling thread's id beside `what` (unnamed threads of ours
/// that would otherwise show only as NativeEmulation in a trace).
void LogTestNiceThread(const char* what);
void SetCurrentThreadName(const char* name);
void SetCurrentThreadToPerformanceCores();
/// Android: the GPU back (rank 0) or front (rank 1) thread on its own fastest core, if the SoC
/// has one or two cores faster than the rest; otherwise the performance cores.
void SetCurrentThreadToPrimeCore(u32 rank);
/// The CPUs the calling thread may run on, for logs ("cpu6 cpu7").
[[nodiscard]] std::string CurrentThreadAffinityText();
void SetCurrentThreadToEfficiencyCores();
void SetCurrentThreadToBackgroundWork();
void SetCurrentThreadToAllCores();

enum class PinnedRole : u32 { GpuFront, GpuBack, GuestCore };

/// The experimental pin_gpu_threads setting (Windows and Linux): the split GPU thread's front and
/// back each get a physical performance core of their own and the guest cores keep off those two.
/// Skipped, with one log line, on CPUs with too few cores, with DUFOLIUM_HYBRID_CORES=0 (Windows), and
/// on other hosts.
void PinCurrentThread(PinnedRole role);

/// Test switches: the calling thread on that one CPU. Kept across RefreshThreadPolicies, which
/// would otherwise put the thread back on its core group. False if the kernel refused.
bool PinCurrentThreadToCpu(u32 cpu);

void RefreshThreadPolicies();
void PollThreadPolicies();

} // namespace Common
