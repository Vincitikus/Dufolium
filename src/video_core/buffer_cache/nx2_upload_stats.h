// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>

#include "common/common_types.h"
#include "common/logging.h"

// DUFOLIUM_UPLOAD_STATS=1 (DUF-171 C): every 10 s, buffer uploads by origin (guest memory sync or
// inline data) and whether they could go to the pre-pass upload command buffer or had to end the
// render pass (destination already used in this command buffer). Off when unset.
namespace Nx2UploadStats {
enum class Origin : u32 { Mapped, Inline, Count };

inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_UPLOAD_STATS");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

/// PERF-42/43: whether draw indirect buffers count as used, so neither moves an upload into them
/// ahead of a draw that reads them (DUFOLIUM_PERF_SUBMIT_USAGE or DUFOLIUM_PERF_PREPASS_UPLOADS).
inline bool MarkIndirectUsage() {
    static const bool on = [] {
        const auto set = [](const char* name) {
            const char* const value = std::getenv(name);
            return value != nullptr && value[0] == '1';
        };
        return set("DUFOLIUM_PERF_SUBMIT_USAGE") || set("DUFOLIUM_PERF_PREPASS_UPLOADS");
    }();
    return on;
}

/// PERF-43: uploads counted as ending the pass that instead ran ahead of it.
inline std::atomic<u64>& PrePassCount() {
    static std::atomic<u64> count{};
    return count;
}

inline void NotePrePass(size_t copies) {
    if (Enabled()) {
        PrePassCount().fetch_add(copies != 0 ? 1 : 0, std::memory_order_relaxed);
    }
}

inline void Note(Origin origin, bool reordered, u64 bytes) {
    if (!Enabled()) {
        return;
    }
    static std::array<std::atomic<u64>, 4> counts{};
    static std::array<std::atomic<u64>, 4> sizes{};
    static std::atomic<s64> window{0};
    const size_t index = static_cast<size_t>(origin) * 2 + (reordered ? 0 : 1);
    counts[index].fetch_add(1, std::memory_order_relaxed);
    sizes[index].fetch_add(bytes, std::memory_order_relaxed);
    const s64 now = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 start = window.load(std::memory_order_relaxed);
    if (start == 0) {
        window.compare_exchange_strong(start, now);
        return;
    }
    if (now - start < 10 || !window.compare_exchange_strong(start, now)) {
        return;
    }
    const double seconds = static_cast<double>(now - start);
    std::array<u64, 4> c{};
    std::array<u64, 4> b{};
    for (size_t i = 0; i < 4; ++i) {
        c[i] = counts[i].exchange(0);
        b[i] = sizes[i].exchange(0);
    }
    LOG_INFO(HW_GPU,
             "Buffer uploads per second: guest-memory sync {:.0f} pre-pass ({:.0f} KiB) and {:.0f} "
             "ending the pass ({:.0f} KiB); inline data {:.0f} pre-pass ({:.0f} KiB) and {:.0f} "
             "ending the pass ({:.0f} KiB)",
             c[0] / seconds, b[0] / 1024.0 / seconds, c[1] / seconds, b[1] / 1024.0 / seconds,
             c[2] / seconds, b[2] / 1024.0 / seconds, c[3] / seconds, b[3] / 1024.0 / seconds);
    const u64 pre_pass = PrePassCount().exchange(0);
    if (pre_pass != 0) {
        LOG_INFO(HW_GPU, "Buffer uploads per second counted as ending the pass that ran ahead of "
                         "it instead (PERF-43): {:.0f}",
                 pre_pass / seconds);
    }
}
} // namespace Nx2UploadStats
