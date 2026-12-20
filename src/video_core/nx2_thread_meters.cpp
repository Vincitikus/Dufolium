// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#include <fmt/format.h>

#include "common/logging.h"
#include "common/thread.h"
#include "video_core/nx2_profile.h"
#include "video_core/nx2_thread_meters.h"

namespace VideoCommon::Nx2ThreadMeters {

namespace {
std::array<std::atomic<u64>, static_cast<size_t>(BurnSite::Count)> g_burn_count{};
std::array<std::atomic<u64>, static_cast<size_t>(BurnSite::Count)> g_burned_ns{};
} // Anonymous namespace

namespace {
constexpr size_t MeterCpus = 16;
std::array<std::array<std::atomic<u64>, MeterCpus>, static_cast<size_t>(CoreRole::Count)> g_cpu_hits{};
std::once_flag g_core_meter_started;

void CoreMeterThread() {
    Common::SetCurrentThreadName("CoreMeter");
    struct Policy {
        std::string path;
        int id{};
        u64 sum{};
        u64 lowest{~u64{0}};
        u64 highest{};
        u64 samples{};
    };
    std::vector<Policy> policies;
    for (int id = 0; id < static_cast<int>(MeterCpus); ++id) {
        std::string path =
            fmt::format("/sys/devices/system/cpu/cpufreq/policy{}/scaling_cur_freq", id);
        if (std::FILE* const file = std::fopen(path.c_str(), "r")) {
            std::fclose(file);
            policies.push_back(Policy{.path = std::move(path), .id = id});
        }
    }
    static const char* const roles[]{"front", "back"};
    for (u32 tick = 1;; ++tick) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        for (Policy& policy : policies) {
            if (std::FILE* const file = std::fopen(policy.path.c_str(), "r")) {
                unsigned long long khz = 0;
                if (std::fscanf(file, "%llu", &khz) == 1) {
                    policy.sum += khz;
                    policy.lowest = (std::min<u64>)(policy.lowest, khz);
                    policy.highest = (std::max<u64>)(policy.highest, khz);
                    ++policy.samples;
                }
                std::fclose(file);
            }
        }
        if (tick % 100 != 0) {
            continue;
        }
        std::string cores;
        for (size_t role = 0; role < g_cpu_hits.size(); ++role) {
            u64 total = 0;
            for (const auto& hits : g_cpu_hits[role]) {
                total += hits.load(std::memory_order_relaxed);
            }
            cores += fmt::format("{}{}:", role == 0 ? "" : " | ", roles[role]);
            for (size_t cpu = 0; cpu < MeterCpus; ++cpu) {
                const u64 hits = g_cpu_hits[role][cpu].exchange(0, std::memory_order_relaxed);
                if (hits != 0) {
                    cores += fmt::format(" cpu{} {:.0f}%", cpu,
                                         100.0 * static_cast<double>(hits) /
                                             static_cast<double>(total));
                }
            }
            if (total == 0) {
                cores += " no samples";
            }
        }
        std::string clocks;
        for (Policy& policy : policies) {
            if (policy.samples != 0) {
                clocks += fmt::format("{}policy{} mean {:.0f} MHz (min {:.0f}, max {:.0f})",
                                      clocks.empty() ? "" : ", ", policy.id,
                                      static_cast<double>(policy.sum) /
                                          static_cast<double>(policy.samples) / 1e3,
                                      static_cast<double>(policy.lowest) / 1e3,
                                      static_cast<double>(policy.highest) / 1e3);
            }
            policy.sum = policy.samples = policy.highest = 0;
            policy.lowest = ~u64{0};
        }
        LOG_INFO(HW_GPU, "Core meter (DUFOLIUM_PERF_CORE_METER): ran on: {} || clocks: {}", cores,
                 clocks.empty() ? std::string{"cpufreq not readable"} : clocks);
    }
}
} // Anonymous namespace

void NoteCpuSlow(CoreRole role) {
    static thread_local u32 calls{};
    if ((++calls & 63) != 0) {
        return;
    }
    std::call_once(g_core_meter_started, [] { std::thread(CoreMeterThread).detach(); });
#if defined(__linux__)
    const int cpu = sched_getcpu();
    if (cpu >= 0) {
        g_cpu_hits[static_cast<size_t>(role)][static_cast<size_t>(cpu) % MeterCpus].fetch_add(
            1, std::memory_order_relaxed);
    }
#endif
}

void BurnSlow(BurnSite site, u64 ns) {
    const u64 start = Nx2Profile::Now();
    u64 now = start;
    while (now - start < ns) {
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
        now = Nx2Profile::Now();
    }
    g_burn_count[static_cast<size_t>(site)].fetch_add(1, std::memory_order_relaxed);
    g_burned_ns[static_cast<size_t>(site)].fetch_add(now - start, std::memory_order_relaxed);
    // Every 10 s.
    static std::atomic<u64> window_start{};
    u64 begin = window_start.load(std::memory_order_relaxed);
    if (begin == 0) {
        window_start.compare_exchange_strong(begin, now, std::memory_order_relaxed);
        return;
    }
    if (now - begin < 10'000'000'000ULL ||
        !window_start.compare_exchange_strong(begin, now, std::memory_order_relaxed)) {
        return;
    }
    const double seconds = static_cast<double>(now - begin) / 1e9;
    static const char* const names[]{"front", "draw"};
    std::string text;
    for (size_t i = 0; i < g_burn_ns.size(); ++i) {
        const u64 count = g_burn_count[i].exchange(0, std::memory_order_relaxed);
        const u64 burned = g_burned_ns[i].exchange(0, std::memory_order_relaxed);
        text += fmt::format("{}{} {} ns x {:.0f}/s = {:.1f} ms/s", i == 0 ? "" : ", ", names[i],
                            g_burn_ns[i], static_cast<double>(count) / seconds,
                            static_cast<double>(burned) / seconds / 1e6);
    }
    LOG_INFO(HW_GPU, "Test burn (DUFOLIUM_TEST_BURN_*_NS): {}", text);
}

} // namespace VideoCommon::Nx2ThreadMeters
