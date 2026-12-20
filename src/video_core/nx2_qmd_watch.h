// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <mutex>
#include <string_view>

#include "common/common_types.h"
#include "video_core/nx2_profile.h"

/// PERF-30 (DUFOLIUM_GPU_PROFILE only, log only): whether anyone waits on a native compute QMD
/// release before the fence after it. Each release (kepler_compute.cpp's QMD release callback)
/// is remembered with the fence count when it was queued and the time; its fence operation marks
/// it written. A later wait on the same word (a puller semaphore acquire, or a split waiter) is
/// counted once per release, by whether it came before the release's fence ran or after it, and
/// before or after any later fence was signaled, with the gap since the release was queued.
namespace VideoCommon::Nx2QmdWatch {

inline std::atomic<u64> g_fences{}; ///< Fences signaled (FenceManager::SignalFence)

struct Entry {
    DAddr address{};
    u64 fence{};       ///< g_fences when the release was queued (its fence is the next one)
    u64 queued_ns{};
    u64 written_ns{};  ///< 0 until the fence operation wrote it
    bool waited{};
    bool used{};
};

struct State {
    std::mutex mutex;
    std::array<Entry, 64> ring{};
    size_t next{};
};

inline State& Get() {
    static State state;
    return state;
}

inline u64 NowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

/// A QMD release to `address` is queued as a fence operation.
inline void NoteRelease(DAddr address) {
    if (!Nx2Profile::Enabled()) {
        return;
    }
    State& state = Get();
    Nx2Profile::CountSite("QMD release queued", 0);
    std::scoped_lock lock{state.mutex};
    state.ring[state.next++ % state.ring.size()] = Entry{
        .address = address & ~DAddr{3},
        .fence = g_fences.load(std::memory_order_relaxed),
        .queued_ns = NowNs(),
        .used = true,
    };
}

/// The fence operation of a release to `address` wrote it.
inline void NoteWritten(DAddr address) {
    if (!Nx2Profile::Enabled()) {
        return;
    }
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    for (Entry& entry : state.ring) {
        if (entry.used && entry.address == (address & ~DAddr{3}) && entry.written_ns == 0) {
            entry.written_ns = NowNs();
            break;
        }
    }
}

/// Someone waits on the word at `address` (`who` names the wait in the counted sites).
inline void NoteWait(DAddr address, std::string_view who) {
    if (!Nx2Profile::Enabled()) {
        return;
    }
    const u64 now = NowNs();
    const u64 fences = g_fences.load(std::memory_order_relaxed);
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    for (Entry& entry : state.ring) {
        if (!entry.used || entry.waited || entry.address != (address & ~DAddr{3})) {
            continue;
        }
        entry.waited = true;
        // The release's own fence is the first one after it was queued.
        const bool later_fence = fences > entry.fence + 1;
        const std::string_view when =
            entry.written_ns == 0
                ? (later_fence ? "QMD release waited: before written, after a later fence"
                               : "QMD release waited: before written, before the next fence")
                : (later_fence ? "QMD release waited: after written, after a later fence"
                               : "QMD release waited: after written, before the next fence");
        // Count and the gap since the release was queued (as the site's ms).
        Nx2Profile::AddSiteTimeSlow(when, now - entry.queued_ns);
        Nx2Profile::CountSite(who, 0);
        return;
    }
}

} // namespace VideoCommon::Nx2QmdWatch
