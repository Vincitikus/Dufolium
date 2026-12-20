// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <chrono>

#include "common/common_types.h"
#include "common/logging.h"

namespace VideoCommon {

/// A restart switch's proof that it fires: counted only on the switch's own path (never while it
/// is off), logged at most every 10 s as "<name>: N of M <what> per s (P%)".
class SwitchUseCounter {
public:
    constexpr SwitchUseCounter(const char* name_, const char* what_) : name{name_}, what{what_} {}

    void Note(bool hit) {
        const u64 count = total.fetch_add(1, std::memory_order_relaxed) + 1;
        if (hit) {
            hits.fetch_add(1, std::memory_order_relaxed);
        }
        if ((count & 1023) == 0) {
            MaybeReport();
        }
    }

private:
    void MaybeReport() {
        const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
        s64 start = window_start.load(std::memory_order_relaxed);
        if (start == 0) {
            window_start.compare_exchange_strong(start, now, std::memory_order_relaxed);
            return;
        }
        if (now - start < 10'000'000'000LL ||
            !window_start.compare_exchange_strong(start, now, std::memory_order_relaxed)) {
            return;
        }
        const u64 window_hits = hits.exchange(0, std::memory_order_relaxed);
        const u64 window_total = total.exchange(0, std::memory_order_relaxed);
        const double seconds = static_cast<double>(now - start) / 1e9;
        LOG_INFO(HW_GPU, "{}: {:.0f} of {:.0f} {} per s ({:.1f}%)", name,
                 static_cast<double>(window_hits) / seconds,
                 static_cast<double>(window_total) / seconds, what,
                 window_total != 0 ? 100.0 * static_cast<double>(window_hits) /
                                         static_cast<double>(window_total)
                                   : 0.0);
    }

    const char* name;
    const char* what;
    std::atomic<u64> hits{};
    std::atomic<u64> total{};
    std::atomic<s64> window_start{};
};

} // namespace VideoCommon
