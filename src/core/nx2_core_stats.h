// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string>

#include <fmt/format.h>
#include <sched.h>
#include <time.h>

#include "common/common_types.h"
#include "common/logging.h"

/// PERF-10: what each guest core's host thread does, logged every 10 s with DUFOLIUM_GPU_PROFILE
/// (log only): its host CPU time, its idle time, the host CPUs it was seen on, and the time guest
/// threads it ran spent blocked in synchronization calls (WaitSynchronization, ArbitrateLock,
/// WaitProcessWideKeyAtomic) and nvhost event waits. Off: one bool test at each site.
namespace Core::Nx2CoreStats {

constexpr size_t MaxCores = 8;
constexpr size_t MaxHostCpus = 16;

enum class Wait : size_t { Sync, Lock, CondVar, NvhostEvent, Count };

struct CoreCounters {
    std::atomic<u64> idle_ns{};
    std::atomic<u64> idles{};
    std::atomic<u64> cpu_ns{}; ///< The thread's CPU time, as its own thread last read it
    std::array<std::atomic<u64>, MaxHostCpus> seen_on{};
    std::array<std::atomic<u64>, static_cast<size_t>(Wait::Count)> wait_ns{};
    std::array<std::atomic<u64>, static_cast<size_t>(Wait::Count)> waits{};
};

inline std::array<CoreCounters, MaxCores> g_cores;
/// The guest core whose host thread this is (CpuManager::RunThread), -1 elsewhere.
inline thread_local int t_core = -1;

[[nodiscard]] inline bool Enabled() {
    static const bool on = [] {
        // PERF-34: DUFOLIUM_PERF_WAIT_REASONS=1 turns this line on without the profiler too.
        const char* const reasons = std::getenv("DUFOLIUM_PERF_WAIT_REASONS");
        if (reasons != nullptr && reasons[0] == '1') {
            return true;
        }
        const char* const value = std::getenv("DUFOLIUM_GPU_PROFILE");
        return value != nullptr && value[0] != '0';
    }();
    return on;
}

[[nodiscard]] inline u64 NowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

/// On the core's own thread: where it runs now, and its CPU time so far.
inline void Sample(int core) {
    if (core < 0 || static_cast<size_t>(core) >= MaxCores) {
        return;
    }
    auto& counters = g_cores[static_cast<size_t>(core)];
    if (const int cpu = sched_getcpu(); cpu >= 0 && static_cast<size_t>(cpu) < MaxHostCpus) {
        counters.seen_on[static_cast<size_t>(cpu)].fetch_add(1, std::memory_order_relaxed);
    }
    timespec time{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time) == 0) {
        counters.cpu_ns.store(static_cast<u64>(time.tv_sec) * 1'000'000'000ULL +
                                  static_cast<u64>(time.tv_nsec),
                              std::memory_order_relaxed);
    }
}

inline void AddIdle(int core, u64 ns) {
    if (core < 0 || static_cast<size_t>(core) >= MaxCores) {
        return;
    }
    auto& counters = g_cores[static_cast<size_t>(core)];
    counters.idle_ns.fetch_add(ns, std::memory_order_relaxed);
    counters.idles.fetch_add(1, std::memory_order_relaxed);
}

/// Times a guest synchronization call from entry to return, charged to the core it entered on
/// (the guest thread may resume on another).
class WaitScope {
public:
    explicit WaitScope(Wait kind_) : kind{kind_} {
        if (Enabled()) {
            core = t_core;
            start = NowNs();
            Sample(core);
        }
    }
    ~WaitScope() {
        if (core < 0 || static_cast<size_t>(core) >= MaxCores) {
            return;
        }
        auto& counters = g_cores[static_cast<size_t>(core)];
        counters.wait_ns[static_cast<size_t>(kind)].fetch_add(NowNs() - start,
                                                              std::memory_order_relaxed);
        counters.waits[static_cast<size_t>(kind)].fetch_add(1, std::memory_order_relaxed);
    }
    WaitScope(const WaitScope&) = delete;
    WaitScope& operator=(const WaitScope&) = delete;

private:
    Wait kind;
    int core = -1;
    u64 start{};
};

/// Any core thread: logs the last 10 s, at most every 10 s.
inline void MaybeReport() {
    static std::atomic<u64> last{};
    static std::array<u64, MaxCores> last_cpu{};
    const u64 now = NowNs();
    u64 previous = last.load(std::memory_order_relaxed);
    if (previous == 0) {
        last.compare_exchange_strong(previous, now);
        return;
    }
    if (now - previous < 10'000'000'000ULL || !last.compare_exchange_strong(previous, now)) {
        return;
    }
    const double seconds = static_cast<double>(now - previous) / 1e9;
    const auto take = [](std::atomic<u64>& counter) {
        return counter.exchange(0, std::memory_order_relaxed);
    };
    for (size_t core = 0; core < MaxCores; ++core) {
        auto& counters = g_cores[core];
        const u64 cpu = counters.cpu_ns.load(std::memory_order_relaxed);
        if (cpu == 0) {
            continue;
        }
        const u64 cpu_delta = cpu - last_cpu[core];
        last_cpu[core] = cpu;
        const u64 idle_ns = take(counters.idle_ns);
        const u64 idles = take(counters.idles);
        std::string seen;
        for (size_t host = 0; host < MaxHostCpus; ++host) {
            if (const u64 count = take(counters.seen_on[host]); count != 0) {
                seen += fmt::format(" cpu{}:{}", host, count);
            }
        }
        std::array<double, static_cast<size_t>(Wait::Count)> wait_ms{};
        std::array<u64, static_cast<size_t>(Wait::Count)> waits{};
        for (size_t kind = 0; kind < wait_ms.size(); ++kind) {
            wait_ms[kind] = static_cast<double>(take(counters.wait_ns[kind])) / 1e6 / seconds;
            waits[kind] = take(counters.waits[kind]);
        }
        LOG_INFO(Core,
                 "Guest core {} per second (PERF-10): host CPU {:.1f} ms, idle {:.1f} ms ({:.0f} "
                 "idles); guest waits: synchronization {:.1f} ms ({}), lock {:.1f} ms ({}), "
                 "condition variable {:.1f} ms ({}), nvhost event waits {} in 10 s; seen on{}",
                 core, static_cast<double>(cpu_delta) / 1e6 / seconds,
                 static_cast<double>(idle_ns) / 1e6 / seconds, static_cast<double>(idles) / seconds,
                 wait_ms[0], waits[0], wait_ms[1], waits[1], wait_ms[2], waits[2], waits[3],
                 seen.empty() ? " (no sample)" : seen);
    }
}

} // namespace Core::Nx2CoreStats
