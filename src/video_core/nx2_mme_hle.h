// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"

/// PERF-32 (DUFOLIUM_PERF_MME_CBUF_HLE, default 0): the split front's constant buffer macro path.
/// Which macros it applies to comes from what their code can write (TuringMacroInterpreter::
/// AnalyzeEffects), never from the code's words.
///
/// 1: (a) A macro's runs of constant buffer select, data and bind writes go to the back as one
///        entry (Maxwell3D::ApplyHleBatch) instead of one entry per write.
///    (b) A draw macro (it can write only draw, index, base vertex/instance, the constant buffer
///        offset and data) ends by writing its base vertex/instance registers and their constant
///        buffer copy back to 0 after the draw. The front holds that tail and drops it when later
///        macro writes replace every register and word of it before anything can read them, else
///        it sends it as it would have run (Maxwell3D::FrontHleFlushReset).
/// 2: verify. (a) runs as in 1, and the back compares the registers after each batch with the
///    front's. (b) sends the tail as usual and, where 1 would have dropped or sent it, the back
///    compares its registers and the constant buffer words with what 1 would have left.
namespace VideoCommon::Nx2MmeHle {

inline int Mode() {
    static const int mode = [] {
        const char* value = std::getenv("DUFOLIUM_PERF_MME_CBUF_HLE");
        return value == nullptr ? 0 : std::atoi(value);
    }();
    return mode;
}

/// Why a held tail was sent (or, in verify, checked) instead of dropped.
enum class Flush : u32 {
    Executable,   ///< A macro wrote an executable method it can be read by (a draw among them)
    DataBefore,   ///< Constant buffer data before the offset was written again
    DataUnmapped, ///< Constant buffer data at an address the front can't place
    Read,         ///< A macro read a register
    Other,        ///< Anything else sent to the back, or a wait for it
    Count,
};
inline constexpr std::array<const char*, static_cast<size_t>(Flush::Count)> flush_names{
    "executable method", "data before the offset", "unplaced data", "register read", "other work"};

/// Why a draw macro's tail wasn't held.
enum class Skip : u32 {
    NoTail,     ///< Nothing after its last draw
    Shape,      ///< Other writes than base vertex/instance, one offset and its data
    Replay,     ///< Shadow RAM replay mode
    Placement,  ///< Data past the buffer, across a page, or unmapped
    BackOwned,  ///< A register a macro the back ran may hold
    Count,
};
inline constexpr std::array<const char*, static_cast<size_t>(Skip::Count)> skip_names{
    "no tail", "other writes", "replay", "placement", "back-owned"};

// Front counters (the split's front thread only).
inline u64 g_batches{};
inline u64 g_batched_writes{};
inline u64 g_holds{};
inline u64 g_drops{};
inline u64 g_dropped_writes{};
inline std::array<u64, static_cast<size_t>(Flush::Count)> g_flushes{};
inline std::array<u64, static_cast<size_t>(Skip::Count)> g_skips{};
// Back counters (verify).
inline std::atomic<u64> g_checks{};
inline std::atomic<u64> g_mismatches{};

inline void Report() {
    static auto next = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    const auto now = std::chrono::steady_clock::now();
    if (now < next) {
        return;
    }
    next = now + std::chrono::seconds{10};
    std::string flushes;
    for (size_t i = 0; i < g_flushes.size(); ++i) {
        flushes += fmt::format(" {} {},", flush_names[i], g_flushes[i]);
    }
    flushes.pop_back();
    std::string skips;
    for (size_t i = 0; i < g_skips.size(); ++i) {
        skips += fmt::format(" {} {},", skip_names[i], g_skips[i]);
    }
    skips.pop_back();
    LOG_INFO(HW_GPU,
             "Macro cbuf HLE (PERF-32, mode {}) in 10 s: {} batches of {} writes | draw tails: {} "
             "held, {} dropped ({} writes), sent:{} | not held:{} | verify (in all): {} checks, "
             "{} mismatches",
             Mode(), g_batches, g_batched_writes, g_holds, g_drops, g_dropped_writes, flushes,
             skips, g_checks.load(std::memory_order_relaxed),
             g_mismatches.load(std::memory_order_relaxed));
    g_batches = 0;
    g_batched_writes = 0;
    g_holds = 0;
    g_drops = 0;
    g_dropped_writes = 0;
    g_flushes = {};
    g_skips = {};
}

} // namespace VideoCommon::Nx2MmeHle
