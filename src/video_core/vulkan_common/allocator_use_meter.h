// SPDX-FileCopyrightText: Copyright 2026 Dufolium Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdlib>
#include <functional>
#include <thread>

#include "common/common_types.h"
#include "common/logging.h"

namespace Vulkan::AllocatorUse {

/// DUFOLIUM_ALLOCATOR_USE_METER=1 (log only, off by default): the memory allocator is created
/// without its own locks, so its calls must never run on two threads at once. With the meter, each
/// call that changes allocator state notes its thread; a call that starts while another thread is
/// inside one is counted and named (first 20, then at powers of two).
[[nodiscard]] inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_ALLOCATOR_USE_METER");
        const bool on = value != nullptr && value[0] == '1';
        if (value != nullptr) {
            LOG_INFO(Render_Vulkan,
                     "Allocator use meter: {} (DUFOLIUM_ALLOCATOR_USE_METER={}), names allocator "
                     "calls that overlap on two threads",
                     on ? "on" : "off", value);
        }
        return on;
    }();
    return enabled;
}

inline std::atomic<u32> g_inside{};
inline std::atomic<u64> g_owner{};
inline std::atomic<const char*> g_owner_call{};
inline std::atomic<u64> g_calls{};
inline std::atomic<u64> g_overlaps{};
inline thread_local u32 t_depth{};

struct Scope {
    explicit Scope(const char* call) : on{Enabled()} {
        if (!on) [[likely]] {
            return;
        }
        if (t_depth++ != 0) {
            return; // a call inside a call of this thread
        }
        const u64 self = std::hash<std::thread::id>{}(std::this_thread::get_id());
        const u64 calls = g_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (g_inside.fetch_add(1, std::memory_order_acq_rel) != 0) {
            const u64 overlaps = g_overlaps.fetch_add(1, std::memory_order_relaxed) + 1;
            if (overlaps <= 20 || (overlaps & (overlaps - 1)) == 0) {
                const char* const other = g_owner_call.load(std::memory_order_relaxed);
                LOG_WARNING(Render_Vulkan,
                            "Allocator use meter: {} started on thread {:#x} while {} was "
                            "running on thread {:#x} ({} overlaps in {} calls)",
                            call, self, other != nullptr ? other : "another call",
                            g_owner.load(std::memory_order_relaxed), overlaps, calls);
            }
        }
        g_owner.store(self, std::memory_order_relaxed);
        g_owner_call.store(call, std::memory_order_relaxed);
        if ((calls & 0xFFFFF) == 0) {
            LOG_INFO(Render_Vulkan, "Allocator use meter: {} overlaps in {} calls",
                     g_overlaps.load(std::memory_order_relaxed), calls);
        }
    }
    ~Scope() {
        if (on && --t_depth == 0) {
            g_inside.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

    const bool on;
};

} // namespace Vulkan::AllocatorUse
