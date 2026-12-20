// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstddef>

#include <sys/types.h>

#include "common/common_types.h"
#include "common/hang_report.h"

namespace Core {
class System;
}

// DUFOLIUM_GUEST_PC_SAMPLE=<ms> (default off): every <ms> milliseconds, each NCE core that is
// running guest code gets a signal whose handler records the guest PC and LR it interrupted.
// Each second, a "Guest PC" line per busy core gives its share of ticks in guest code and the
// hottest 256-byte ranges of main (main+offset) and its hottest callers (LR). It tells where a
// busy guest core is, e.g. whether the loader core sits in the game's zstd decode.
namespace Core::GuestPcSampler {

constexpr size_t MaxCores = 8;

/// Whether each core's host thread is in guest code now (set around NCE's entry to it).
inline std::array<std::atomic<bool>, MaxCores> g_in_guest{};

inline void SetInGuest(size_t core, bool in_guest) {
    if (core < MaxCores) {
        g_in_guest[core].store(in_guest, std::memory_order_relaxed);
    }
}

/// DUFOLIUM_HANG_REPORT=<seconds> (log only, default off): when no frame is presented for
/// <seconds> (Common::HangReport), one report: the GPU split state, pending syncpoints and
/// queued releases, then three snapshots 300 ms apart of each core in guest code: PC and LR
/// (main+offset), SP, x0-x30, the 8 bytes at each register that holds a mapped guest address
/// (what a polling loop reads). No code bytes are logged. Rearmed once frames
/// come again, at most 3 reports a run.

/// Data aborts NCE could not handle and skipped (pc += 4, HandleFailedGuestFault): the first 8,
/// with the fault address, and the first one's registers. Always kept (only failed faults pay);
/// the hang report logs them.
struct SkippedFault {
    std::atomic<u64> pc{};
    std::atomic<u64> lr{};
    std::atomic<u64> address{};
};
inline std::array<SkippedFault, 8> g_skipped_faults{};
inline std::array<std::atomic<u64>, 31> g_first_skipped_regs{};
inline std::atomic<u64> g_skipped_count{};

/// From the fault handler: no locks, no allocation.
inline void NoteSkippedFault(u64 pc, u64 lr, u64 address, const u64* regs) {
    const u64 index = g_skipped_count.fetch_add(1, std::memory_order_relaxed);
    if (index >= g_skipped_faults.size()) {
        return;
    }
    g_skipped_faults[index].pc.store(pc, std::memory_order_relaxed);
    g_skipped_faults[index].lr.store(lr, std::memory_order_relaxed);
    g_skipped_faults[index].address.store(address, std::memory_order_relaxed);
    if (index == 0) {
        for (size_t reg = 0; reg < g_first_skipped_regs.size(); ++reg) {
            g_first_skipped_regs[reg].store(regs[reg], std::memory_order_relaxed);
        }
    }
}

/// What sends a core's host thread through a signal handler while its guest thread stays at one
/// address, per core, for the hang report (log only). A guest instruction that faults again and
/// again without progress shows as a long run at one pc and page with the count climbing.
struct CoreSignals {
    /// Guest access faults (a store or load on a page we protect) and what was decided.
    std::atomic<u64> access{};
    std::atomic<u64> access_store_done{}; ///< the store was carried out by us, pc moved on
    std::atomic<u64> access_retried{};    ///< the page was released, the instruction runs again
    std::atomic<u64> access_handed_on{};  ///< not ours: skipped or stopped (HandleFailedGuestFault)
    std::atomic<u64> access_pc{};
    std::atomic<u64> access_page{};
    std::atomic<u32> access_last{}; ///< AccessStoreDone, AccessRetried or AccessHandedOn
    std::atomic<u64> access_thread{}; ///< The guest thread's id at the last access fault
    std::atomic<bool> access_read{};  ///< The last access fault was a load
    std::atomic<u64> access_run{};  ///< faults in a row at that pc and page
    std::atomic<u64> access_longest_run{};
    /// Alignment faults: the instruction is carried out by the interpreter, or handed on.
    std::atomic<u64> alignment{};
    std::atomic<u64> alignment_handed_on{};
    std::atomic<u64> alignment_pc{};
    /// Entries to guest code and why each ended (kept only with DUFOLIUM_HANG_REPORT set).
    std::atomic<u64> runs{};
    std::atomic<u64> runs_by_signal{}; ///< entered through the exception level change signal
    std::atomic<u64> ended_svc{};
    std::atomic<u64> ended_break{}; ///< interrupted by another thread (BreakLoop)
    std::atomic<u64> ended_other{};
};
inline std::array<CoreSignals, MaxCores> g_core_signals{};

inline constexpr u32 AccessStoreDone = 1;
inline constexpr u32 AccessRetried = 2;
inline constexpr u32 AccessHandedOn = 3;

/// From the access fault handler, on the core's own host thread: no locks, no allocation.
/// Always kept, as the skipped faults are (a fault costs far more than these stores).
inline void NoteAccessFault(size_t core, u64 pc, u64 page, u32 decided, u64 thread_id,
                            bool read) {
    if (core >= MaxCores) {
        return;
    }
    CoreSignals& signals = g_core_signals[core];
    signals.access.fetch_add(1, std::memory_order_relaxed);
    (decided == AccessStoreDone ? signals.access_store_done
     : decided == AccessRetried ? signals.access_retried
                                : signals.access_handed_on)
        .fetch_add(1, std::memory_order_relaxed);
    const bool same = signals.access_pc.load(std::memory_order_relaxed) == pc &&
                      signals.access_page.load(std::memory_order_relaxed) == page;
    const u64 run = same ? signals.access_run.load(std::memory_order_relaxed) + 1 : 1;
    signals.access_run.store(run, std::memory_order_relaxed);
    if (run > signals.access_longest_run.load(std::memory_order_relaxed)) {
        signals.access_longest_run.store(run, std::memory_order_relaxed);
    }
    signals.access_pc.store(pc, std::memory_order_relaxed);
    signals.access_page.store(page, std::memory_order_relaxed);
    signals.access_last.store(decided, std::memory_order_relaxed);
    signals.access_thread.store(thread_id, std::memory_order_relaxed);
    signals.access_read.store(read, std::memory_order_relaxed);
}

/// From the alignment fault handler: as above.
inline void NoteAlignmentFault(size_t core, u64 pc, bool handed_on) {
    if (core >= MaxCores) {
        return;
    }
    CoreSignals& signals = g_core_signals[core];
    signals.alignment.fetch_add(1, std::memory_order_relaxed);
    signals.alignment_handed_on.fetch_add(handed_on ? 1 : 0, std::memory_order_relaxed);
    signals.alignment_pc.store(pc, std::memory_order_relaxed);
}

/// After each stretch of guest code (not in a handler). `halt`: the halt reason bits.
inline void NoteGuestRun(size_t core, bool by_signal, u64 halt) {
    if (!Common::HangReport::WaitsEnabled() || core >= MaxCores) [[likely]] {
        return;
    }
    constexpr u64 break_loop = 0x02000000;
    constexpr u64 supervisor_call = 0x04000000;
    CoreSignals& signals = g_core_signals[core];
    signals.runs.fetch_add(1, std::memory_order_relaxed);
    signals.runs_by_signal.fetch_add(by_signal ? 1 : 0, std::memory_order_relaxed);
    ((halt & supervisor_call) != 0 ? signals.ended_svc
     : (halt & break_loop) != 0    ? signals.ended_break
                                   : signals.ended_other)
        .fetch_add(1, std::memory_order_relaxed);
}

/// The sampling signal, or -1 when both switches are off. NCE's handlers block it, and it blocks
/// theirs, so neither handler ever runs inside the other.
int Signal();

/// A core's host thread, from its own thread (it has its signal stack by then). The first call
/// of a game start starts the sampler and the hang report's watcher, for the switches that are on.
void RegisterCore(Core::System& system, size_t core, pid_t thread_id);

/// DUFOLIUM_TEST_FAULT_STORM=1 (log only, default off): each second, a core whose guest thread
/// faulted over 100,000 times at one pc and page is logged (thread, page, pc, load or store, what
/// the handler decided, whether the page's heap mapping is evicted, and DUFOLIUM_NCE_FAULT_MAP's
/// counts). Its thread also runs with DUFOLIUM_NCE_FAULT_MAP=1 alone, for that switch's counts.
[[nodiscard]] bool FaultStormEnabled();

/// Ends the sampler's and the watcher's threads and waits for them. The system's shutdown calls
/// it before it stops or frees anything: a report reads the GPU, Host1x and the kernel's threads,
/// and with no frame presented after a shutdown the watcher would report into what is gone
/// (an abort on a destroyed mutex 5 s after an exit). Nothing to do when neither runs.
void Stop();

} // namespace Core::GuestPcSampler
