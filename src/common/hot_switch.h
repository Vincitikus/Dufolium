// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstddef>

#include "common/common_types.h"

/// Test switches that may change while the game runs. Each starts from its environment variable;
/// with DUFOLIUM_HOT_FILE set (the Android frontend sets files/hot.txt), a thread re-reads that
/// file every DUFOLIUM_HOT_POLL_MS (default 1000) and applies its KEY=0/1 lines to the switches
/// listed here, logging every flip ("Hot switch X: 0 -> 1"). A key removed from the file goes
/// back to its environment value. Without DUFOLIUM_HOT_FILE nothing is re-read (users).
///
/// Guardrails for test runs:
/// - This list is the registry of hot switches. Any other key in the file (a switch read once at
///   boot: shader translation, pipeline keys, cache versions, setup) is refused with
///   "Hot switch KEY refused: needs restart" and never applied; set those in the environment.
/// - While the file exists, "Hot switches active: K=v (n uses),..." is logged every second, so a
///   runner can match each measured window with the state and see that the switch took.
/// - Every hot switch's reader calls Used() on the path it changes; the 1 s line above and a
///   10 s line ("Hot switch uses in 10 s: ...") show the counts, rising while a switch is on and
///   flat while off. A switch latched per pass (mesh hoist) changes at the next pass begin.
/// - Each flip line carries the switch's uses since its previous flip, and NoteFrame() logs frame
///   times every 250 ms with the switch mask.
/// - Only switches whose readers stay correct when the value changes between two calls belong
///   here: a reader that needs one value for a whole draw or batch reads On() once and keeps it.
namespace Common::HotSwitch {

enum class Id : u32 {
    ThreadIdNoTls,          ///< DUFOLIUM_PERF_THREAD_ID_NO_TLS
    MeshHoist,              ///< DUFOLIUM_PERF_MESH_HOIST
    ClearDeferSwitch,       ///< DUFOLIUM_PERF_CLEAR_DEFER_SWITCH
    SyncpointNotifyWaiters, ///< DUFOLIUM_PERF_SYNCPOINT_NOTIFY_WAITERS
    LazyWorkerWake,         ///< DUFOLIUM_PERF_LAZY_WORKER_WAKE
    TlsFreeCaches,          ///< DUFOLIUM_PERF_TLS_FREE_CACHES
    DeferProtect,           ///< DUFOLIUM_DEFER_PROTECT
    UboCompareInPlace,      ///< DUFOLIUM_PERF_UBO_COMPARE_IN_PLACE
    VertexBindCompact,      ///< DUFOLIUM_PERF_VERTEX_BIND_COMPACT
    FastDrawParamTable,     ///< DUFOLIUM_PERF_FAST_DRAW_PARAM_TABLE
    NullRender,             ///< DUFOLIUM_NULL_RENDER
    SubmitOnSuspend,        ///< DUFOLIUM_PERF_SUBMIT_ON_SUSPEND
    RingRunLoop,            ///< DUFOLIUM_PERF_RING_RUN_LOOP
    PipelineOnce,           ///< DUFOLIUM_PERF_PIPELINE_ONCE (the draw reuses PrepareDraw's pipeline)
    Count,
};

inline constexpr std::array<const char*, static_cast<size_t>(Id::Count)> Names{
    "DUFOLIUM_PERF_THREAD_ID_NO_TLS", "DUFOLIUM_PERF_MESH_HOIST",
    "DUFOLIUM_PERF_CLEAR_DEFER_SWITCH", "DUFOLIUM_PERF_SYNCPOINT_NOTIFY_WAITERS",
    "DUFOLIUM_PERF_LAZY_WORKER_WAKE", "DUFOLIUM_PERF_TLS_FREE_CACHES",
    "DUFOLIUM_DEFER_PROTECT", "DUFOLIUM_PERF_UBO_COMPARE_IN_PLACE",
    "DUFOLIUM_PERF_VERTEX_BIND_COMPACT", "DUFOLIUM_PERF_FAST_DRAW_PARAM_TABLE",
    "DUFOLIUM_NULL_RENDER", "DUFOLIUM_PERF_SUBMIT_ON_SUSPEND",
    "DUFOLIUM_PERF_RING_RUN_LOOP", "DUFOLIUM_PERF_PIPELINE_ONCE"};

inline std::array<std::atomic<u8>, static_cast<size_t>(Id::Count)> g_values{};
inline std::atomic<bool> g_ready{};

/// One use counter per switch, each on its own cache line.
struct alignas(64) UseCounter {
    std::atomic<u64> value{};
};
inline std::array<UseCounter, static_cast<size_t>(Id::Count)> g_uses{};

/// Reads the environment, starts the file thread when DUFOLIUM_HOT_FILE is set. Once.
void Init();

/// The switch's current value.
[[nodiscard]] inline bool On(Id id) {
    if (!g_ready.load(std::memory_order_acquire)) [[unlikely]] {
        Init();
    }
    return g_values[static_cast<size_t>(id)].load(std::memory_order_relaxed) != 0;
}

/// With DUFOLIUM_HOT_FILE set, call once per presented frame (one thread): logs "Frame times in
/// 250 ms: n frames, average, max, hot switches 0x<mask>" (bit i = Id i), so a short flip window
/// has several clean frame-time lines. Does nothing without the file.
void NoteFrame();

/// Counts one use of the switch's changed path (a plain load and store: callers are mostly one
/// thread, and a lost count between two threads does not matter for a 10 s rate).
inline void Used(Id id) {
    auto& counter = g_uses[static_cast<size_t>(id)].value;
    counter.store(counter.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
}

} // namespace Common::HotSwitch
