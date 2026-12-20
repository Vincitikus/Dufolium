// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>

#include "common/logging.h"
#include "common/switch_use.h"

namespace Common::SwitchUse {
namespace {

constexpr std::size_t NumIds = static_cast<std::size_t>(Id::Count);

constexpr std::array<const char*, NumIds> Names{
    "MULTI_RANGE_RETIRE_FRAMES", "BUFFER_IDLE_COLLECT_FRAMES", "IMAGE_RECYCLE_CAP_MIB",
    "SPARSE_DEPTH_TILES",        "SGSR_ONE_TARGET",            "BUFFER_CACHE_MIB",
    "PIPELINE_CACHE_REBASE",     "DESTROY_EMPTY_POOLS",        "IDLE_PIPELINES_S",
    "IMAGE_RECYCLE_TTL_S",       "PERF_BACK_CUTS",             "PERF_DRAW_WAIT_URGENT",
    "PERF_UNIFORM_GMEM",         "PERF_SYNCPT_POLL_US",        "PERF_SYNCPT_POLL_US_ACKS",
    "FRAMES_AHEAD",              "FRAMES_AHEAD_BEHIND",        "PERF_ENGINE_RELEASES",
    "PERF_FAST_DRAW_MORE",       "PERF_FAST_DRAW_REGCOUNT",    "PERF_FAST_DRAW_QUERIES",
    "PERF_SYNCPT_PUSH",
};

std::array<std::atomic<bool>, NumIds> g_armed{};
std::array<std::atomic<u64>, NumIds> g_count{};
std::atomic<bool> g_started{};

void Report() {
    u64 minutes = 0;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds{60});
        ++minutes;
        std::string line;
        for (std::size_t i = 0; i < NumIds; ++i) {
            if (!g_armed[i].load(std::memory_order_relaxed)) {
                continue;
            }
            line += ' ';
            line += Names[i];
            line += '=';
            line += std::to_string(g_count[i].load(std::memory_order_relaxed));
        }
        LOG_INFO(Common, "Switch use (60 s, minute {}):{}", minutes, line);
    }
}

} // Anonymous namespace

void AddOneThread(Id id) {
    const auto index = static_cast<std::size_t>(id);
    if (index < NumIds && g_armed[index].load(std::memory_order_relaxed)) {
        g_count[index].store(g_count[index].load(std::memory_order_relaxed) + 1,
                             std::memory_order_relaxed);
    }
}

void Arm(Id id) {
    const auto index = static_cast<std::size_t>(id);
    if (index >= NumIds || g_armed[index].exchange(true, std::memory_order_relaxed)) {
        return;
    }
    LOG_INFO(Common, "Switch use: {} armed, its use count goes in the 60 s line", Names[index]);
    if (!g_started.exchange(true, std::memory_order_acq_rel)) {
        std::thread{Report}.detach();
    }
}

void Add(Id id, u64 n) {
    const auto index = static_cast<std::size_t>(id);
    if (index < NumIds && g_armed[index].load(std::memory_order_relaxed)) {
        g_count[index].fetch_add(n, std::memory_order_relaxed);
    }
}

} // namespace Common::SwitchUse
