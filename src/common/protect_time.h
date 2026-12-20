// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// DUFOLIUM_PROTECT_STATS=1 (log only), every 5 s from a thread of its own:
// - the time spent inside the page protection system calls, by who asked, and inside the map and
//   unmap calls of guest memory, in all and per frame (does it grow as the process ages and its
//   mapping count rises?);
// - each thread's page faults (minor and major) and its user and system CPU time, by thread name,
//   from /proc/self/task/<tid>/stat (do guest cores or the GPU threads start waiting on swap?).

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/thread.h"

#if defined(__linux__)
#include <dirent.h>
#include <unistd.h>
#endif

namespace Common::ProtectTime {

[[nodiscard]] inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_PROTECT_STATS");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

/// Who asked for a protection change (the innermost scope on the calling thread).
enum class Site : size_t {
    Other,
    RegionCached, ///< A GPU cache's count of a page crossed between 0 and 1
    Reprotect,    ///< Pages protected again after their gathered writes were applied
    NceDefer,     ///< A guest write fault unprotected one page and queued it
    Map,          ///< Not a protect: guest memory mapped (a separate heap page coming back too)
    Unmap,        ///< Not a protect: guest memory unmapped
    Count,
};
inline constexpr std::array<const char*, static_cast<size_t>(Site::Count)> SiteNames{
    "other protects",     "region cached",  "reprotect after gathered writes",
    "guest write defer",  "map calls",      "unmap calls",
};

struct SiteCounter {
    std::atomic<u64> calls{};
    std::atomic<u64> ns{};
    std::atomic<u64> max_ns{};
};

struct State {
    std::array<SiteCounter, static_cast<size_t>(Site::Count)> sites;
    std::atomic<u64> frames{};
    std::atomic<u64> frame_number{}; ///< renderer frames since the start
};

inline State& Get() {
    static State state;
    return state;
}

inline thread_local Site t_site = Site::Other;

/// The parts of one deferred guest write fault, filled in on the faulting thread by the code it
/// runs through (the heap tracker, the protect call) while `active`.
struct FaultParts {
    bool active{};
    u64 lock_ns{};    ///< waiting for the heap tracker's rebuild lock and its map lock
    u64 tree_ns{};    ///< splitting and looking up separate-heap records, lock held
    u64 protect_ns{}; ///< inside the protect system call
};
inline thread_local FaultParts t_fault;

struct FaultTotals {
    std::atomic<u64> calls{};
    std::atomic<u64> walk_ns{};  ///< alias walk and the GPU-written buffer query
    std::atomic<u64> lock_ns{};
    std::atomic<u64> tree_ns{};
    std::atomic<u64> protect_ns{};
    std::atomic<u64> queue_ns{}; ///< pushing the pages on the core's queue
    std::atomic<u64> rest_ns{};  ///< the protect step's time outside the three parts above
    std::atomic<u64> sync_calls{}; ///< faults that took the synchronous invalidation instead
    std::atomic<u64> sync_ns{};
    std::atomic<u64> splits{};   ///< separate-heap records added by splits
    std::atomic<s64> records{};  ///< separate-heap records, as last seen
};
inline FaultTotals& Faults() {
    static FaultTotals totals;
    return totals;
}

/// Guest write faults by guest thread. Filled from the fault handler: no lock, a slot per thread
/// id (two threads sharing a slot lose counts to each other).
struct FaultThread {
    std::atomic<u64> id{};
    std::atomic<u64> faults{};
    std::atomic<s32> priority{};
    std::atomic<s32> core{};
};
inline std::array<FaultThread, 64>& FaultThreads() {
    static std::array<FaultThread, 64> threads;
    return threads;
}
inline void NoteFaultThread(u64 id, s32 priority, s32 core) {
    FaultThread& slot = FaultThreads()[id & 63];
    if (slot.id.exchange(id, std::memory_order_relaxed) != id) {
        slot.faults.store(0, std::memory_order_relaxed);
    }
    slot.priority.store(priority, std::memory_order_relaxed);
    slot.core.store(core, std::memory_order_relaxed);
    slot.faults.fetch_add(1, std::memory_order_relaxed);
}

/// The gathers of deferred guest writes. One thread at a time calls NoteGather (the caller's
/// gather lock); the report takes the mutex only to read.
struct GatherState {
    std::mutex mutex;
    u64 sequence{};  ///< gathers that found pages, since the start
    u64 gathers{};   ///< ... in this window
    u64 empty{};     ///< gathers that found none, in this window
    u64 pages{};     ///< pages gathered in this window (distinct within each gather)
    u64 pages_max{};
    u64 page_frames{}; ///< (page, frame) pairs in this window: a page counts once a frame
    /// Page -> the numbers of the last 4 renderer frames it was gathered in (newest first, + 1
    /// so that 0 means none).
    std::unordered_map<u64, std::array<u64, 4>> seen;
};
inline GatherState& Gathers() {
    static GatherState state;
    return state;
}
inline void NoteGather(std::span<const u64> pages) {
    GatherState& state = Gathers();
    std::scoped_lock lock{state.mutex};
    if (pages.empty()) {
        ++state.empty;
        return;
    }
    ++state.sequence;
    ++state.gathers;
    state.pages += pages.size();
    state.pages_max = (std::max<u64>)(state.pages_max, pages.size());
    const u64 frame = Get().frame_number.load(std::memory_order_relaxed) + 1;
    for (const u64 page : pages) {
        auto& history = state.seen[page];
        if (history[0] != frame) {
            history = {frame, history[0], history[1], history[2]};
            ++state.page_frames;
        }
    }
}

/// A deferred guest write fault ended: begin, after the walk, after the protect, now.
inline void NoteDeferredFault(u64 begin, u64 walked, u64 protected_at) {
    const u64 end = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count());
    FaultParts& parts = t_fault;
    FaultTotals& totals = Faults();
    const u64 step = protected_at - walked;
    const u64 known = parts.lock_ns + parts.tree_ns + parts.protect_ns;
    totals.calls.fetch_add(1, std::memory_order_relaxed);
    totals.walk_ns.fetch_add(walked - begin, std::memory_order_relaxed);
    totals.lock_ns.fetch_add(parts.lock_ns, std::memory_order_relaxed);
    totals.tree_ns.fetch_add(parts.tree_ns, std::memory_order_relaxed);
    totals.protect_ns.fetch_add(parts.protect_ns, std::memory_order_relaxed);
    totals.queue_ns.fetch_add(end - protected_at, std::memory_order_relaxed);
    totals.rest_ns.fetch_add(step > known ? step - known : 0, std::memory_order_relaxed);
    parts = FaultParts{};
}

struct SiteScope {
    explicit SiteScope(Site site) {
        if (Enabled()) [[unlikely]] {
            active = true;
            previous = t_site;
            t_site = site;
        }
    }
    ~SiteScope() {
        if (active) [[unlikely]] {
            t_site = previous;
        }
    }
    SiteScope(const SiteScope&) = delete;
    SiteScope& operator=(const SiteScope&) = delete;

    bool active{};
    Site previous{};
};

[[nodiscard]] inline u64 NowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

/// Call with NowNs() taken before the system call (only when Enabled()).
inline void Note(Site site, u64 begin_ns) {
    const u64 ns = NowNs() - begin_ns;
    if (t_fault.active) {
        t_fault.protect_ns += ns;
    }
    SiteCounter& counter = Get().sites[static_cast<size_t>(site)];
    counter.calls.fetch_add(1, std::memory_order_relaxed);
    counter.ns.fetch_add(ns, std::memory_order_relaxed);
    u64 seen = counter.max_ns.load(std::memory_order_relaxed);
    while (ns > seen &&
           !counter.max_ns.compare_exchange_weak(seen, ns, std::memory_order_relaxed)) {
    }
}

/// One frame of the renderer ended.
inline void NoteFrame() {
    if (Enabled()) [[unlikely]] {
        Get().frames.fetch_add(1, std::memory_order_relaxed);
        Get().frame_number.fetch_add(1, std::memory_order_relaxed);
    }
}

#if defined(__linux__)

struct ThreadSample {
    std::string name;
    u64 minor{};
    u64 major{};
    u64 user{};
    u64 system{};
};

inline std::unordered_map<int, ThreadSample> ReadThreads() {
    std::unordered_map<int, ThreadSample> threads;
    DIR* const dir = opendir("/proc/self/task");
    if (dir == nullptr) {
        return threads;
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
        // "tid (name) state ...": the name ends at the last ')'.
        const char* const open = std::strchr(buffer, '(');
        const char* const close = std::strrchr(buffer, ')');
        if (open == nullptr || close == nullptr || close < open) {
            continue;
        }
        ThreadSample sample{.name = std::string(open + 1, close)};
        // Fields after the name, from 3 (state): minflt 10, majflt 12, utime 14, stime 15.
        const char* field = close + 1;
        for (int index = 3; index <= 15 && *field != '\0'; ++index) {
            while (*field == ' ') {
                ++field;
            }
            const u64 value = std::strtoull(field, nullptr, 10);
            if (index == 10) {
                sample.minor = value;
            } else if (index == 12) {
                sample.major = value;
            } else if (index == 14) {
                sample.user = value;
            } else if (index == 15) {
                sample.system = value;
            }
            const char* const next = std::strchr(field, ' ');
            if (next == nullptr) {
                break;
            }
            field = next;
        }
        threads.emplace(tid, std::move(sample));
    }
    closedir(dir);
    return threads;
}

inline void ReportLoop() {
    Common::SetCurrentThreadName("ProtectTime");
    const double hz = static_cast<double>((std::max)(sysconf(_SC_CLK_TCK), 1L));
    auto previous = ReadThreads();
    auto previous_time = std::chrono::steady_clock::now();
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds{5});
        State& state = Get();
        const auto now = std::chrono::steady_clock::now();
        const double seconds =
            (std::max)(std::chrono::duration<double>(now - previous_time).count(), 0.001);
        const u64 frames = state.frames.exchange(0, std::memory_order_relaxed);
        std::string text;
        u64 protect_calls = 0;
        u64 all_calls = 0;
        double protect_ms = 0.0;
        double all_ms = 0.0;
        for (size_t i = 0; i < state.sites.size(); ++i) {
            SiteCounter& counter = state.sites[i];
            const u64 calls = counter.calls.exchange(0, std::memory_order_relaxed);
            const double ms =
                static_cast<double>(counter.ns.exchange(0, std::memory_order_relaxed)) / 1e6;
            const double max_ms =
                static_cast<double>(counter.max_ns.exchange(0, std::memory_order_relaxed)) / 1e6;
            all_calls += calls;
            all_ms += ms;
            if (i != static_cast<size_t>(Site::Map) && i != static_cast<size_t>(Site::Unmap)) {
                protect_calls += calls;
                protect_ms += ms;
            }
            if (calls == 0) {
                continue;
            }
            text += fmt::format("{}{}: {} calls, {:.2f} ms, longest {:.3f} ms, mean {:.1f} us",
                                text.empty() ? "" : "; ", SiteNames[i], calls, ms, max_ms,
                                ms * 1000.0 / static_cast<double>(calls));
        }
        const double per_frame = frames != 0 ? 1.0 / static_cast<double>(frames) : 0.0;
        LOG_INFO(Core,
                 "Protect time {:.1f} s, {} frames: protect calls {} taking {:.2f} ms in all "
                 "({:.1f} calls and {:.3f} ms a frame), with map and unmap {} calls taking {:.2f} "
                 "ms ({:.3f} ms a frame); {}",
                 seconds, frames, protect_calls, protect_ms,
                 static_cast<double>(protect_calls) * per_frame, protect_ms * per_frame, all_calls,
                 all_ms, all_ms * per_frame, text.empty() ? "no calls" : text);

        {
            FaultTotals& f = Faults();
            const auto take_ms = [](std::atomic<u64>& value) {
                return static_cast<double>(value.exchange(0, std::memory_order_relaxed)) / 1e6;
            };
            const u64 calls = f.calls.exchange(0, std::memory_order_relaxed);
            const double walk = take_ms(f.walk_ns);
            const double lock = take_ms(f.lock_ns);
            const double tree = take_ms(f.tree_ns);
            const double protect = take_ms(f.protect_ns);
            const double queue = take_ms(f.queue_ns);
            const double rest = take_ms(f.rest_ns);
            const u64 sync_calls = f.sync_calls.exchange(0, std::memory_order_relaxed);
            const double sync = take_ms(f.sync_ns);
            LOG_INFO(Core,
                     "Write fault parts {:.1f} s: {} deferred faults, {:.2f} ms in all: alias walk "
                     "and GPU-written query {:.2f}, lock waits {:.2f}, record split and lookup "
                     "{:.2f}, protect call {:.2f}, queue push {:.2f}, rest of the protect step "
                     "{:.2f} ms; {} took the synchronous invalidation, {:.2f} ms; separate-heap "
                     "records {} now, {} added by splits",
                     seconds, calls, walk + lock + tree + protect + queue + rest, walk, lock, tree,
                     protect, queue, rest, sync_calls, sync,
                     f.records.load(std::memory_order_relaxed),
                     f.splits.exchange(0, std::memory_order_relaxed));
        }

        {
            struct Row {
                u64 id;
                u64 faults;
                s32 priority;
                s32 core;
            };
            std::vector<Row> rows;
            u64 all_faults = 0;
            for (FaultThread& slot : FaultThreads()) {
                const u64 faults = slot.faults.exchange(0, std::memory_order_relaxed);
                if (faults == 0) {
                    continue;
                }
                all_faults += faults;
                rows.push_back(Row{slot.id.load(std::memory_order_relaxed), faults,
                                   slot.priority.load(std::memory_order_relaxed),
                                   slot.core.load(std::memory_order_relaxed)});
            }
            std::ranges::sort(rows, std::greater{}, &Row::faults);
            std::string by_thread;
            for (size_t i = 0; i < rows.size() && i < 6; ++i) {
                by_thread += fmt::format("{}thread {} (priority {}, core {}) {}",
                                         by_thread.empty() ? "" : ", ", rows[i].id,
                                         rows[i].priority, rows[i].core, rows[i].faults);
            }
            GatherState& g = Gathers();
            u64 gathers = 0;
            u64 empty = 0;
            u64 pages = 0;
            u64 pages_max = 0;
            u64 steady = 0;
            u64 page_frames = 0;
            size_t tracked = 0;
            const u64 frame = Get().frame_number.load(std::memory_order_relaxed) + 1;
            {
                std::scoped_lock lock{g.mutex};
                gathers = std::exchange(g.gathers, 0);
                empty = std::exchange(g.empty, 0);
                pages = std::exchange(g.pages, 0);
                pages_max = std::exchange(g.pages_max, 0);
                page_frames = std::exchange(g.page_frames, 0);
                // In at least 4 of the last 5 frames: the 4th newest is within the last 5.
                for (auto it = g.seen.begin(); it != g.seen.end();) {
                    const auto& history = it->second;
                    steady += history[3] != 0 && history[3] + 4 >= frame ? 1 : 0;
                    // Forget pages no gather has seen for a long while.
                    if (history[0] + 3'000 < frame) {
                        it = g.seen.erase(it);
                    } else {
                        ++it;
                    }
                }
                tracked = g.seen.size();
            }
            LOG_INFO(Core,
                     "Write faults by guest thread {:.1f} s: {} in {} threads; {}. Gathers: {:.0f} "
                     "a second with pages and {:.0f} without, {:.1f} distinct pages a gather "
                     "(most {}); {:.1f} distinct pages a frame, {} pages were gathered in at "
                     "least 4 of the last 5 frames, {} pages seen in the last 3000 frames",
                     seconds, all_faults, rows.size(), by_thread.empty() ? "none" : by_thread,
                     static_cast<double>(gathers) / seconds, static_cast<double>(empty) / seconds,
                     gathers != 0 ? static_cast<double>(pages) / static_cast<double>(gathers) : 0.0,
                     pages_max,
                     frames != 0 ? static_cast<double>(page_frames) / static_cast<double>(frames)
                                 : 0.0,
                     steady, tracked);
        }

        auto threads = ReadThreads();
        struct Group {
            u32 count{};
            u64 minor{};
            u64 major{};
            u64 user{};
            u64 system{};
        };
        std::map<std::string, Group> by_name;
        Group total;
        for (const auto& [tid, sample] : threads) {
            const auto before = previous.find(tid);
            // A thread new in this window counts from its start.
            const ThreadSample zero{};
            const ThreadSample& from =
                before != previous.end() && before->second.user <= sample.user &&
                        before->second.minor <= sample.minor
                    ? before->second
                    : zero;
            Group& group = by_name[sample.name];
            ++group.count;
            group.minor += sample.minor - from.minor;
            group.major += sample.major - (std::min)(from.major, sample.major);
            group.user += sample.user - from.user;
            group.system += sample.system - (std::min)(from.system, sample.system);
        }
        std::vector<std::pair<std::string, Group>> sorted(by_name.begin(), by_name.end());
        std::ranges::sort(sorted, [](const auto& a, const auto& b) {
            return a.second.user + a.second.system > b.second.user + b.second.system;
        });
        std::string list;
        size_t shown = 0;
        for (const auto& [name, group] : sorted) {
            total.minor += group.minor;
            total.major += group.major;
            total.user += group.user;
            total.system += group.system;
            // The busiest 24 names, and any name with a major fault.
            if ((shown >= 24 || group.user + group.system == 0) && group.major == 0) {
                continue;
            }
            ++shown;
            list += fmt::format("{}{}{}: user {:.0f} system {:.0f} ms/s, faults {} minor {} major",
                                list.empty() ? "" : "; ", name,
                                group.count == 1 ? std::string{} : fmt::format(" x{}", group.count),
                                static_cast<double>(group.user) * 1000.0 / hz / seconds,
                                static_cast<double>(group.system) * 1000.0 / hz / seconds,
                                group.minor, group.major);
        }
        LOG_INFO(Core,
                 "Thread faults {:.1f} s: all threads user {:.0f} system {:.0f} ms/s, {} minor {} "
                 "major faults; {}",
                 seconds, static_cast<double>(total.user) * 1000.0 / hz / seconds,
                 static_cast<double>(total.system) * 1000.0 / hz / seconds, total.minor,
                 total.major, list.empty() ? "no thread ran" : list);
        previous = std::move(threads);
        previous_time = now;
    }
}

#endif

/// Starts the reporting thread once, if DUFOLIUM_PROTECT_STATS=1 (VideoCore::CreateGPU).
inline void Start() {
    if (!Enabled()) {
        return;
    }
#if defined(__linux__)
    static std::once_flag once;
    std::call_once(once, [] {
        LOG_INFO(Core, "Protect time and thread faults lines (DUFOLIUM_PROTECT_STATS): on, every "
                       "5 s");
        std::thread(ReportLoop).detach();
    });
#endif
}

} // namespace Common::ProtectTime
