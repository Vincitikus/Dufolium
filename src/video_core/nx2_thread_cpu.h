// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/thread.h"
#include "video_core/nx2_wait_reasons.h"

#if defined(__linux__)
#include <dirent.h>
#include <unistd.h>
#endif

/// PERF-33 (DUFOLIUM_PERF_THREAD_CPU=1, log only, works without DUFOLIUM_GPU_PROFILE): every 10 s,
/// the CPU time per second of each of the process's threads, by thread name (threads that share a
/// name are summed, with their count): the GPU front ("GPU"), its back ("GPUBack"), the Vulkan
/// scheduler worker ("VulkanWorker"), the guest cores, shader workers and the rest. Read from
/// /proc/self/task/<tid>/stat by a thread of its own, once per 10 s: nothing runs on the measured
/// threads. Resolution: the kernel's clock tick (10 ms), so about 1 ms/s over 10 s.
namespace VideoCommon::Nx2ThreadCpu {

#if defined(__linux__)

struct Sample {
    std::string name;
    u64 ticks{}; ///< utime + stime
};

/// Each thread's name and CPU ticks so far.
inline std::unordered_map<int, Sample> ReadTasks() {
    std::unordered_map<int, Sample> tasks;
    DIR* const dir = opendir("/proc/self/task");
    if (dir == nullptr) {
        return tasks;
    }
    while (const dirent* const entry = readdir(dir)) {
        if (entry->d_name[0] < '0' || entry->d_name[0] > '9') {
            continue;
        }
        const int tid = std::atoi(entry->d_name);
        char path[64];
        std::snprintf(path, sizeof(path), "/proc/self/task/%d/stat", tid);
        std::FILE* const file = std::fopen(path, "r");
        if (file == nullptr) {
            continue;
        }
        char buffer[512];
        const size_t size = std::fread(buffer, 1, sizeof(buffer) - 1, file);
        std::fclose(file);
        buffer[size] = '\0';
        // "tid (name) state ...": the name may hold spaces and parentheses; it ends at the last ')'.
        const char* const open = std::strchr(buffer, '(');
        const char* const close = std::strrchr(buffer, ')');
        if (open == nullptr || close == nullptr || close < open) {
            continue;
        }
        // Fields after the name, from 3 (state): utime is 14, stime 15.
        const char* field = close + 1;
        u64 utime{};
        u64 stime{};
        for (int index = 3; index <= 15 && *field != '\0'; ++index) {
            while (*field == ' ') {
                ++field;
            }
            if (index == 14) {
                utime = std::strtoull(field, nullptr, 10);
            } else if (index == 15) {
                stime = std::strtoull(field, nullptr, 10);
            }
            const char* const next = std::strchr(field, ' ');
            if (next == nullptr) {
                break;
            }
            field = next;
        }
        tasks.emplace(tid, Sample{std::string(open + 1, close), utime + stime});
    }
    closedir(dir);
    return tasks;
}

inline void ReportLoop() {
    Common::SetCurrentThreadName("Nx2ThreadCpu");
    const long hz = std::max(sysconf(_SC_CLK_TCK), 1L);
    auto previous = ReadTasks();
    auto previous_time = std::chrono::steady_clock::now();
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds{10});
        auto tasks = ReadTasks();
        const auto now = std::chrono::steady_clock::now();
        const double seconds =
            std::max(std::chrono::duration<double>(now - previous_time).count(), 0.001);
        // By name: ms of CPU per second of wall time, and how many threads.
        std::map<std::string, std::pair<double, u32>> by_name;
        double total{};
        for (const auto& [tid, sample] : tasks) {
            const auto before = previous.find(tid);
            // A thread new in this window counts from its start.
            const u64 start = before != previous.end() && before->second.ticks <= sample.ticks
                                  ? before->second.ticks
                                  : 0;
            const double ms = static_cast<double>(sample.ticks - start) * 1000.0 /
                              static_cast<double>(hz) / seconds;
            auto& group = by_name[sample.name];
            group.first += ms;
            ++group.second;
            total += ms;
        }
        std::vector<std::pair<std::string, std::pair<double, u32>>> sorted(by_name.begin(),
                                                                            by_name.end());
        std::ranges::sort(sorted, [](const auto& a, const auto& b) {
            return a.second.first > b.second.first;
        });
        std::string text;
        for (size_t i = 0; i < sorted.size() && i < 24; ++i) {
            const auto& [name, group] = sorted[i];
            if (group.first < 1.0) {
                break;
            }
            // One thread: its busy share of the wall time; several: the sum, with the count.
            text += group.second == 1
                        ? fmt::format(" {} {:.0f} ms ({:.0f}%),", name, group.first,
                                      group.first / 10.0)
                        : fmt::format(" {} x{} {:.0f} ms,", name, group.second, group.first);
        }
        if (!text.empty()) {
            text.pop_back();
        }
        if (std::getenv("DUFOLIUM_PERF_THREAD_CPU") != nullptr) {
            LOG_INFO(HW_GPU, "Thread CPU per second (PERF-33, {:.1f} s): total {:.0f} ms |{}",
                     seconds, total, text);
        }
        if (Nx2WaitReasons::Enabled()) {
            LOG_INFO(HW_GPU, "Wait reasons per second (PERF-34, {:.1f} s):{}", seconds,
                     Nx2WaitReasons::TakeReport(seconds));
        }
        previous = std::move(tasks);
        previous_time = now;
    }
}

#endif

/// Starts the reporting thread once, if DUFOLIUM_PERF_THREAD_CPU=1 (VideoCore::CreateGPU).
inline void Start() {
    const char* const value = std::getenv("DUFOLIUM_PERF_THREAD_CPU");
    if ((value == nullptr || value[0] != '1') && !Nx2WaitReasons::Enabled()) {
        return;
    }
#if defined(__linux__)
    static std::once_flag once;
    std::call_once(once, [] {
        LOG_INFO(HW_GPU, "Thread CPU / wait reasons lines (PERF-33/34): on, every 10 s");
        std::thread(ReportLoop).detach();
    });
#else
    LOG_INFO(HW_GPU, "Thread CPU line (PERF-33): needs /proc (Linux, Android)");
#endif
}

} // namespace VideoCommon::Nx2ThreadCpu
