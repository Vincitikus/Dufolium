// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// DUFOLIUM_PROTECT_STATS=1: counts and times the page protect and unprotect calls the device
// memory manager makes as GPU caches mark and unmark guest pages, and logs a summary every 5 s.
// Measure only: it changes no behaviour. "Churn" counts pages protected again within 100 ms of
// being unprotected, which is what keeping the protection for a few frames would have saved.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <string>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/protect_time.h"

namespace Core::Nx2ProtectStats {

inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_PROTECT_STATS");
        const bool on = value != nullptr && value[0] == '1';
        if (on) {
            LOG_INFO(Core, "DUFOLIUM_PROTECT_STATS=1: protect/unprotect summary every 5 s");
        }
        return on;
    }();
    return enabled;
}

enum class ProtectClass : size_t {
    GpuWritten, ///< The GPU modified the page (sticky pages exclude these)
    Recent,     ///< CPU-written within 3 frames or faulted this period, but not sticky
    Cold,       ///< None of the above
    Unstuck,    ///< A sticky page the GPU wrote, protected again
};

/// Which cache asked for a change of a page's cached count (log only).
enum class Owner : size_t {
    Other,
    Buffers,      ///< The buffer cache's word managers
    ImageTrack,   ///< The texture cache starts tracking an image
    ImageUntrack, ///< The texture cache stops tracking an image
    DroppedMark,  ///< The texture cache marks the pages of a dropped GPU-written image
    DroppedClear, ///< ... and clears that mark
    Shaders,      ///< The shader cache
    Count,
};
inline constexpr std::array<const char*, static_cast<size_t>(Owner::Count)> OwnerNames{
    "other", "buffers", "image track", "image untrack", "dropped mark", "dropped clear", "shaders",
};

struct Counter {
    std::atomic<u64> calls{};
    std::atomic<u64> bytes{};
    std::atomic<u64> ns{};
    std::atomic<u64> max_ns{};
};

struct OwnerCounter {
    std::atomic<u64> updates{};       ///< count changes asked
    std::atomic<u64> protects{};      ///< protect calls they made (a page's count went 0 to 1)
    std::atomic<u64> unprotects{};    ///< unprotect calls they made (a count went to 0)
    std::atomic<u64> protect_pages{};
    std::atomic<u64> unprotect_pages{};
};

/// A guest page and how often it was protected in the period. Direct-mapped: two busy pages
/// sharing a slot lose counts to each other.
struct HotPage {
    std::atomic<u64> page{};
    std::atomic<u32> count{};
    std::atomic<u32> owner{}; ///< Owner of the last protect, or Owner::Count for a reprotect
};

struct State {
    static constexpr size_t HOT_SIZE = 1U << 12;
    std::array<HotPage, HOT_SIZE> hot{};
    std::array<OwnerCounter, static_cast<size_t>(Owner::Count)> owners;
    Counter protect;
    Counter unprotect;
    Counter reprotect; // ReprotectIfCached
    std::atomic<u64> churn_pages{};
    /// The protect (and reprotect) time spent on churned pages: each call's time split over its
    /// pages. With the unprotect that came before each, what keeping hot pages unprotected saves.
    std::atomic<u64> churn_protect_ns{};
    std::atomic<u64> churn_calls_whole{}; ///< protect calls whose every page churned
    /// Guest write faults the NCE handler resolved by invalidating the page, and their handler
    /// time (it includes the unprotect each one makes; signal delivery and return are not timed).
    std::atomic<u64> faults{};
    std::atomic<u64> fault_ns{};
    /// Of fault_ns: before InvalidateNCE (the GPU-page store check), InvalidateNCE itself (with
    /// its unprotect or deferred-write queueing), and after it (the fault window, any test burn).
    std::atomic<u64> fault_before_ns{};
    std::atomic<u64> fault_invalidate_ns{};
    /// Pages the buffer cache's word managers protect again, by why sticky pages didn't keep
    /// them unprotected (WordManager::CountProtect).
    std::array<std::atomic<u64>, 4> protect_class{};
    std::atomic<u64> next_report_ns{};
    // Direct-mapped: guest page -> steady time (ns) it was last unprotected. Collisions only
    // lose or invent a few churn counts.
    static constexpr size_t TABLE_SIZE = 1U << 14;
    std::array<std::atomic<u64>, TABLE_SIZE> unprotected_at{};
    // Device page -> steady time (ns) the buffer cache last marked it GPU-written.
    // 2^21 pages cover 8 GiB of device addresses without two pages sharing a slot (zero pages
    // until touched).
    static constexpr size_t GPU_TABLE_SIZE = 1U << 21;
    std::array<std::atomic<u64>, GPU_TABLE_SIZE> gpu_written_at{};
    /// "GPU-written now" pages protected again, by the age of that mark: under 50 ms, under 1 s,
    /// older, and never seen marked while the stats ran (or over the 1024 pages a mark stamps).
    std::array<std::atomic<u64>, 4> gpu_age{};
};

inline State& Get() {
    static State state;
    return state;
}

inline thread_local Owner t_owner = Owner::Other;

/// Names the cache behind the count changes made in its scope (DUFOLIUM_PROTECT_STATS=1 only).
struct OwnerScope {
    explicit OwnerScope(Owner owner) {
        if (Enabled()) [[unlikely]] {
            active = true;
            previous = t_owner;
            t_owner = owner;
        }
    }
    ~OwnerScope() {
        if (active) [[unlikely]] {
            t_owner = previous;
        }
    }
    OwnerScope(const OwnerScope&) = delete;
    OwnerScope& operator=(const OwnerScope&) = delete;

    bool active{};
    Owner previous{};
};

/// A change of the cached count of some pages was asked (it protects only where a count
/// crosses between 0 and 1).
inline void NoteUpdate() {
    if (Enabled()) [[unlikely]] {
        Get().owners[static_cast<size_t>(t_owner)].updates.fetch_add(1,
                                                                    std::memory_order_relaxed);
    }
}

inline u64 NowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

inline void Add(Counter& counter, u64 bytes, u64 ns) {
    counter.calls.fetch_add(1, std::memory_order_relaxed);
    counter.bytes.fetch_add(bytes, std::memory_order_relaxed);
    counter.ns.fetch_add(ns, std::memory_order_relaxed);
    u64 seen = counter.max_ns.load(std::memory_order_relaxed);
    while (ns > seen && !counter.max_ns.compare_exchange_weak(seen, ns, std::memory_order_relaxed)) {
    }
}

inline void Report(State& state, u64 now) {
    u64 due = state.next_report_ns.load(std::memory_order_relaxed);
    if (due == 0) {
        state.next_report_ns.compare_exchange_strong(due, now + 5'000'000'000ULL,
                                                     std::memory_order_relaxed);
        return;
    }
    if (now < due || !state.next_report_ns.compare_exchange_strong(
                         due, now + 5'000'000'000ULL, std::memory_order_relaxed)) {
        return;
    }
    const auto take = [](Counter& c, u64& calls, u64& kib, u64& us, u64& max_us) {
        calls = c.calls.exchange(0, std::memory_order_relaxed);
        kib = c.bytes.exchange(0, std::memory_order_relaxed) >> 10;
        us = c.ns.exchange(0, std::memory_order_relaxed) / 1000;
        max_us = c.max_ns.exchange(0, std::memory_order_relaxed) / 1000;
    };
    u64 pc, pk, pu, pm, uc, uk, uu, um, rc, rk, ru, rm;
    take(state.protect, pc, pk, pu, pm);
    take(state.unprotect, uc, uk, uu, um);
    take(state.reprotect, rc, rk, ru, rm);
    const u64 churn = state.churn_pages.exchange(0, std::memory_order_relaxed);
    const u64 churn_protect_us = state.churn_protect_ns.exchange(0, std::memory_order_relaxed) / 1000;
    const u64 churn_whole = state.churn_calls_whole.exchange(0, std::memory_order_relaxed);
    const u64 faults = state.faults.exchange(0, std::memory_order_relaxed);
    const u64 fault_us = state.fault_ns.exchange(0, std::memory_order_relaxed) / 1000;
    const u64 fault_before_us = state.fault_before_ns.exchange(0, std::memory_order_relaxed) / 1000;
    const u64 fault_invalidate_us =
        state.fault_invalidate_ns.exchange(0, std::memory_order_relaxed) / 1000;
    // The unprotects before those protects, at this period's mean unprotect time a page, and the
    // churned pages' share of the write-fault handler time (pages released ahead of a fault take
    // no fault, so this share is an upper bound when the fault window is on).
    const u64 unprotect_pages = uk / 4;
    const u64 churn_unprotect_us = unprotect_pages == 0 ? 0 : uu * churn / unprotect_pages;
    const u64 churn_fault_us =
        unprotect_pages == 0 ? 0 : fault_us * std::min(churn, unprotect_pages) / unprotect_pages;
    LOG_INFO(Core,
             "Protect stats 5s: churned pages cost, back thread: {} us of protect time ({} calls "
             "wholly churned); guest threads: about {} us of unprotect syscalls, and about {} us "
             "of write-fault handler time ({} faults, {} us mean, handler includes its unprotect, "
             "signal delivery not timed)",
             churn_protect_us, churn_whole, churn_unprotect_us, churn_fault_us, faults,
             faults == 0 ? 0.0 : double(fault_us) / double(faults));
    LOG_INFO(Core,
             "Protect stats 5s: write-fault handler {} us in all: {} us before InvalidateNCE, {} "
             "us in it, {} us after (fault window, test burn)",
             fault_us, fault_before_us, fault_invalidate_us,
             fault_us - std::min(fault_us, fault_before_us + fault_invalidate_us));
    {
        std::string by_owner;
        for (size_t i = 0; i < state.owners.size(); ++i) {
            OwnerCounter& owner = state.owners[i];
            const u64 updates = owner.updates.exchange(0, std::memory_order_relaxed);
            const u64 protects = owner.protects.exchange(0, std::memory_order_relaxed);
            const u64 unprotects = owner.unprotects.exchange(0, std::memory_order_relaxed);
            const u64 protect_pages = owner.protect_pages.exchange(0, std::memory_order_relaxed);
            const u64 unprotect_pages =
                owner.unprotect_pages.exchange(0, std::memory_order_relaxed);
            if (updates == 0 && protects == 0 && unprotects == 0) {
                continue;
            }
            by_owner += fmt::format("{}{}: {} count changes, {} protect calls ({} pages), {} "
                                    "unprotect calls ({} pages)",
                                    by_owner.empty() ? "" : "; ", OwnerNames[i], updates, protects,
                                    protect_pages, unprotects, unprotect_pages);
        }
        LOG_INFO(Core, "Protect stats 5s by cache (count changes, not the reprotects after "
                       "gathered writes): {}",
                 by_owner.empty() ? "none" : by_owner);
    }
    {
        struct Top {
            u64 page;
            u32 count;
            u32 owner;
        };
        std::array<Top, 16> top{};
        u64 pages_seen = 0;
        u64 pages_repeated = 0;
        for (HotPage& slot : state.hot) {
            const u32 count = slot.count.exchange(0, std::memory_order_relaxed);
            if (count == 0) {
                continue;
            }
            ++pages_seen;
            pages_repeated += count >= 10 ? 1 : 0;
            const Top entry{slot.page.load(std::memory_order_relaxed), count,
                            slot.owner.load(std::memory_order_relaxed)};
            auto least = std::ranges::min_element(top, {}, &Top::count);
            if (entry.count > least->count) {
                *least = entry;
            }
        }
        std::ranges::sort(top, std::greater{}, &Top::count);
        std::string list;
        for (const Top& entry : top) {
            if (entry.count == 0) {
                break;
            }
            list += fmt::format("{}{:#x} x{} ({})", list.empty() ? "" : ", ", entry.page << 12,
                                entry.count,
                                entry.owner < OwnerNames.size() ? OwnerNames[entry.owner]
                                                                : "after a gathered write");
        }
        LOG_INFO(Core,
                 "Protect stats 5s: {} guest pages protected (first page of each call), {} of "
                 "them 10 times or more; most protected, with who protected last: {}",
                 pages_seen, pages_repeated, list.empty() ? "none" : list);
    }
    std::array<u64, 4> classes{};
    for (size_t i = 0; i < classes.size(); ++i) {
        classes[i] = state.protect_class[i].exchange(0, std::memory_order_relaxed);
    }
    std::array<u64, 4> ages{};
    for (size_t i = 0; i < ages.size(); ++i) {
        ages[i] = state.gpu_age[i].exchange(0, std::memory_order_relaxed);
    }
    LOG_INFO(Core,
             "Protect stats 5s: GPU-written pages protected again by age of their last GPU-written "
             "mark: {} under 50 ms, {} under 1 s, {} older, {} never marked in this run",
             ages[0], ages[1], ages[2], ages[3]);
    LOG_INFO(Core,
             "Protect stats 5s: protect {} calls {} KiB {} us (max {}), unprotect {} calls {} "
             "KiB {} us (max {}), reprotect {} calls {} KiB {} us (max {}), churn {} pages "
             "protected within 100 ms of unprotect; buffer pages protected again: {} GPU-written "
             "now, {} written recently by the CPU (not sticky), {} cold, {} sticky pages the GPU "
             "wrote",
             pc, pk, pu, pm, uc, uk, uu, um, rc, rk, ru, rm, churn,
             classes[size_t(ProtectClass::GpuWritten)], classes[size_t(ProtectClass::Recent)],
             classes[size_t(ProtectClass::Cold)], classes[size_t(ProtectClass::Unstuck)]);
}

/// Counts `pages` protected again for `reason` (DUFOLIUM_PROTECT_STATS=1 only).
inline void CountProtect(ProtectClass reason, u64 pages) {
    if (pages != 0) {
        Get().protect_class[size_t(reason)].fetch_add(pages, std::memory_order_relaxed);
    }
}

/// The buffer cache marked [addr, addr + size) GPU-written (DUFOLIUM_PROTECT_STATS=1 only).
inline void NoteGpuWrite(u64 addr, u64 size) {
    State& state = Get();
    const u64 now = NowNs();
    const u64 first_page = addr >> 12;
    const u64 pages = std::min<u64>(((addr & 4095) + size + 4095) >> 12, 1024);
    for (u64 i = 0; i < pages; ++i) {
        state.gpu_written_at[(first_page + i) & (State::GPU_TABLE_SIZE - 1)].store(
            now, std::memory_order_relaxed);
    }
}

/// Counts a GPU-written page protected again by the age of its mark.
inline void CountGpuAge(u64 addr) {
    State& state = Get();
    const u64 at =
        state.gpu_written_at[(addr >> 12) & (State::GPU_TABLE_SIZE - 1)].load(std::memory_order_relaxed);
    const u64 age = NowNs() - at;
    const size_t bucket = at == 0 ? 3 : age < 50'000'000ULL ? 0 : age < 1'000'000'000ULL ? 1 : 2;
    state.gpu_age[bucket].fetch_add(1, std::memory_order_relaxed);
}

/// Counts a guest write fault resolved by invalidating its page, begun at `begin` (NowNs()).
inline void NoteFault(u64 begin, u64 invalidate_begin, u64 invalidate_end) {
    State& state = Get();
    state.faults.fetch_add(1, std::memory_order_relaxed);
    state.fault_ns.fetch_add(NowNs() - begin, std::memory_order_relaxed);
    state.fault_before_ns.fetch_add(invalidate_begin - begin, std::memory_order_relaxed);
    state.fault_invalidate_ns.fetch_add(invalidate_end - invalidate_begin,
                                        std::memory_order_relaxed);
}

/// Runs mark(), which protects (cache true) or unprotects [vaddr, vaddr + size), and records it.
template <typename Mark>
inline void Timed(bool cache, bool reprotect, u64 vaddr, size_t size, Mark&& mark) {
    if (!Enabled()) [[likely]] {
        mark();
        return;
    }
    State& state = Get();
    const u64 begin = NowNs();
    {
        const Common::ProtectTime::SiteScope site{reprotect
                                                      ? Common::ProtectTime::Site::Reprotect
                                                      : Common::ProtectTime::Site::RegionCached};
        mark();
    }
    const u64 end = NowNs();
    Add(reprotect ? state.reprotect : (cache ? state.protect : state.unprotect), size,
        end - begin);
    if (cache) {
        const u64 page = vaddr >> 12;
        HotPage& slot = state.hot[page & (State::HOT_SIZE - 1)];
        if (slot.page.exchange(page, std::memory_order_relaxed) != page) {
            slot.count.store(0, std::memory_order_relaxed);
        }
        slot.count.fetch_add(1, std::memory_order_relaxed);
        slot.owner.store(static_cast<u32>(reprotect ? Owner::Count : t_owner),
                         std::memory_order_relaxed);
    }
    if (!reprotect) {
        OwnerCounter& owner = state.owners[static_cast<size_t>(t_owner)];
        (cache ? owner.protects : owner.unprotects).fetch_add(1, std::memory_order_relaxed);
        (cache ? owner.protect_pages : owner.unprotect_pages)
            .fetch_add((static_cast<u64>(size) + 4095) >> 12, std::memory_order_relaxed);
    }
    // At most 64 pages a call feed the churn table.
    const u64 first_page = vaddr >> 12;
    const u64 all_pages = std::max<u64>((static_cast<u64>(size) + 4095) >> 12, 1);
    const u64 pages = std::min<u64>(all_pages, 64);
    u64 churned = 0;
    for (u64 i = 0; i < pages; ++i) {
        auto& slot = state.unprotected_at[(first_page + i) & (State::TABLE_SIZE - 1)];
        if (cache) {
            const u64 at = slot.exchange(0, std::memory_order_relaxed);
            if (at != 0 && end - at <= 100'000'000ULL) {
                state.churn_pages.fetch_add(1, std::memory_order_relaxed);
                ++churned;
            }
        } else {
            slot.store(end, std::memory_order_relaxed);
        }
    }
    if (churned != 0) {
        // Split over every page of the call: pages past the 64 checked count as not churned.
        state.churn_protect_ns.fetch_add((end - begin) * churned / all_pages,
                                         std::memory_order_relaxed);
        state.churn_calls_whole.fetch_add(churned == all_pages ? 1 : 0, std::memory_order_relaxed);
    }
    Report(state, end);
}

} // namespace Core::Nx2ProtectStats
