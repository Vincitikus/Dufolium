// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// DUFOLIUM_PROTECT_STATS=1 (log only): who marks buffer memory GPU-written, and whether the
// downloads that follow bring anything guest memory did not already hold. Every 5 s:
// - per marking site (the function that bound the buffer for writing, and its source line): calls,
//   bytes, the smallest and largest range, and its most marked ranges (device addresses);
// - downloads written to guest memory: ranges and bytes equal to what guest memory held, ranges
//   and bytes that differed, and bytes left out because the CPU wrote there meanwhile;
// - the compute storage binds by kind (pointer with no size or sized binding, write mark below the
//   binding or not, write extents tracked or not): what was bound and what was marked, and the
//   compute shaders (by hash) whose binds marked the most;
// - per 4 KiB page, what a rule "a page whose last N downloads were all equal is not downloaded"
//   would have saved and lost (N = 4 and 16). Nothing is skipped: this only counts.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "core/nx2_protect_stats.h"

namespace VideoCommon::Nx2GpuMarkStats {

[[nodiscard]] inline bool Enabled() {
    return Core::Nx2ProtectStats::Enabled();
}

struct Range {
    u64 addr{};
    u64 size{};
    u64 count{};
};

struct Site {
    u32 line{};
    std::string name;
    u64 calls{};
    u64 bytes{};
    u64 size_min{~u64{0}};
    u64 size_max{};
    std::vector<Range> ranges; ///< the first 32 distinct ranges of the window
    u64 other_ranges{};        ///< calls on ranges past those 32
};

/// Compute storage binds of one kind.
struct BindKind {
    u64 calls{};
    u64 bound{};
    u64 marked{};
    u64 tracked{}; ///< calls whose binding has write extents tracked by its shader
};

/// What skipping pages equal `streak` times in a row would have done.
struct Shadow {
    u64 saved_bytes{};  ///< downloaded again and equal again
    u64 lost_parts{};   ///< page parts that differed
    u64 lost_bytes{};   ///< bytes that differed in them
};

inline constexpr std::array<u32, 2> SHADOW_STREAKS{4, 16};

/// Written compute storage binds of one compute shader.
struct ShaderBinds {
    u64 hash{};
    u64 binds{};
    u64 bound{};
    u64 marked{};
    u64 size_max{};
};

/// The compute shader whose buffers the calling thread is binding (0: not known).
inline u64& CurrentComputeShader() {
    static thread_local u64 hash{};
    return hash;
}

struct State {
    std::mutex mutex;
    std::array<BindKind, 4> binds{}; ///< [native * 2 + mark below the binding]
    std::unordered_map<u64, ShaderBinds> shaders;
    std::mutex page_mutex;
    std::unordered_map<u64, u32> page_streaks; ///< page -> equal downloads in a row
    std::array<Shadow, SHADOW_STREAKS.size()> shadow{};
    u64 pages_reset{};
    std::vector<Site> sites;
    std::chrono::steady_clock::time_point since{};
    std::atomic<u64> equal_ranges{};
    std::atomic<u64> equal_bytes{};
    std::atomic<u64> changed_ranges{};
    std::atomic<u64> changed_bytes{};
    std::atomic<u64> changed_bytes_exact{}; ///< bytes that differ inside the changed ranges
    std::atomic<u64> skipped_bytes{};
};

inline State& Get() {
    static State state;
    return state;
}

/// "... BufferCache<P>::BindHostComputeStorageBuffers() [P = ...]" -> the function's own name.
[[nodiscard]] inline std::string ShortName(const char* function) {
    const std::string_view text{function != nullptr ? function : ""};
    const size_t paren = text.find('(');
    if (paren == std::string_view::npos) {
        return std::string{text};
    }
    const size_t colons = text.rfind("::", paren);
    const size_t begin = colons == std::string_view::npos ? 0 : colons + 2;
    return std::string{text.substr(begin, paren - begin)};
}

inline void Report(State& state, std::chrono::steady_clock::time_point now, double seconds) {
    std::ranges::sort(state.sites, std::greater{}, &Site::bytes);
    std::string text;
    for (Site& site : state.sites) {
        if (site.calls == 0) {
            continue;
        }
        std::ranges::sort(site.ranges, std::greater{}, &Range::count);
        std::string top;
        for (size_t i = 0; i < site.ranges.size() && i < 4; ++i) {
            top += fmt::format("{}{:#x}+{:#x} x{}", top.empty() ? "" : ", ", site.ranges[i].addr,
                               site.ranges[i].size, site.ranges[i].count);
        }
        text += fmt::format("{}{} (line {}): {} calls, {} KiB, ranges {:#x} to {:#x} bytes, {} "
                            "distinct{}; most marked: {}",
                            text.empty() ? "" : " | ", site.name, site.line, site.calls,
                            site.bytes >> 10, site.size_min, site.size_max, site.ranges.size(),
                            site.other_ranges != 0 ? " and more" : "", top);
        site.calls = 0;
        site.bytes = 0;
        site.size_min = ~u64{0};
        site.size_max = 0;
        site.ranges.clear();
        site.other_ranges = 0;
    }
    LOG_INFO(HW_GPU, "GPU-written marks {:.1f} s by site (device addresses): {}", seconds,
             text.empty() ? "none" : text);
    LOG_INFO(HW_GPU,
             "GPU-written downloads {:.1f} s: {} ranges ({} KiB) equal to guest memory already, "
             "{} ranges ({} KiB) differed ({} KiB of their bytes differ), {} KiB left out for "
             "newer CPU writes",
             seconds, state.equal_ranges.exchange(0, std::memory_order_relaxed),
             state.equal_bytes.exchange(0, std::memory_order_relaxed) >> 10,
             state.changed_ranges.exchange(0, std::memory_order_relaxed),
             state.changed_bytes.exchange(0, std::memory_order_relaxed) >> 10,
             state.changed_bytes_exact.exchange(0, std::memory_order_relaxed) >> 10,
             state.skipped_bytes.exchange(0, std::memory_order_relaxed) >> 10);
    static constexpr std::array<const char*, 4> KINDS{
        "sized binding, marked whole",
        "sized binding, mark below the binding",
        "pointer with no size, marked whole",
        "pointer with no size, mark below the binding",
    };
    std::string binds;
    for (size_t i = 0; i < state.binds.size(); ++i) {
        BindKind& kind = state.binds[i];
        if (kind.calls == 0) {
            continue;
        }
        binds += fmt::format("{}{}: {} binds, {} KiB bound, {} KiB marked, {} with write extents "
                             "tracked",
                             binds.empty() ? "" : " | ", KINDS[i], kind.calls, kind.bound >> 10,
                             kind.marked >> 10, kind.tracked);
        kind = BindKind{};
    }
    LOG_INFO(HW_GPU, "GPU-written compute binds {:.1f} s: {}", seconds,
             binds.empty() ? "none" : binds);
    std::vector<ShaderBinds> shaders;
    shaders.reserve(state.shaders.size());
    for (const auto& [hash, entry] : state.shaders) {
        shaders.push_back(entry);
    }
    state.shaders.clear();
    std::ranges::sort(shaders, std::greater{}, &ShaderBinds::marked);
    std::string names;
    for (size_t i = 0; i < shaders.size() && i < 8; ++i) {
        names += fmt::format("{}{:016x}: {} binds, {} KiB bound, {} KiB marked, largest binding "
                             "{:#x}",
                             names.empty() ? "" : " | ", shaders[i].hash, shaders[i].binds,
                             shaders[i].bound >> 10, shaders[i].marked >> 10,
                             shaders[i].size_max);
    }
    LOG_INFO(HW_GPU,
             "GPU-written compute binds {:.1f} s by compute shader ({} shaders, most marked "
             "first): {}",
             seconds, shaders.size(), names.empty() ? "none" : names);
    std::string shadow;
    size_t pages{};
    u64 resets{};
    {
        std::scoped_lock page_lock{state.page_mutex};
        for (size_t i = 0; i < state.shadow.size(); ++i) {
            Shadow& entry = state.shadow[i];
            shadow += fmt::format("{}after {} equal downloads in a row: {} KiB equal again, {} "
                                  "page parts differed ({} bytes differ)",
                                  shadow.empty() ? "" : " | ", SHADOW_STREAKS[i],
                                  entry.saved_bytes >> 10, entry.lost_parts, entry.lost_bytes);
            entry = Shadow{};
        }
        pages = state.page_streaks.size();
        resets = state.pages_reset;
    }
    LOG_INFO(HW_GPU,
             "GPU-written downloads by 4 KiB page {:.1f} s (counted only, nothing skipped): {}; "
             "{} pages followed, table emptied {} times",
             seconds, shadow, pages, resets);
    state.since = now;
}

/// A compute storage buffer was bound for writing: `size` bytes bound, `marked` marked.
inline void NoteComputeBind(bool native, u64 size, u64 marked, bool tracked) {
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    BindKind& kind = state.binds[(native ? 2 : 0) + (marked < size ? 1 : 0)];
    ++kind.calls;
    kind.bound += size;
    kind.marked += marked;
    kind.tracked += tracked ? 1 : 0;
    const u64 hash = CurrentComputeShader();
    ShaderBinds& shader = state.shaders[hash];
    shader.hash = hash;
    ++shader.binds;
    shader.bound += size;
    shader.marked += marked;
    shader.size_max = (std::max)(shader.size_max, size);
}

/// A range was marked GPU-written by the caller at `line` of `function`.
inline void NoteMark(u32 line, const char* function, u64 addr, u64 size) {
    State& state = Get();
    std::scoped_lock lock{state.mutex};
    auto site = std::ranges::find(state.sites, line, &Site::line);
    if (site == state.sites.end()) {
        state.sites.push_back(Site{.line = line, .name = ShortName(function)});
        site = state.sites.end() - 1;
    }
    ++site->calls;
    site->bytes += size;
    site->size_min = (std::min)(site->size_min, size);
    site->size_max = (std::max)(site->size_max, size);
    const auto range = std::ranges::find_if(site->ranges, [&](const Range& entry) {
        return entry.addr == addr && entry.size == size;
    });
    if (range != site->ranges.end()) {
        ++range->count;
    } else if (site->ranges.size() < 32) {
        site->ranges.push_back(Range{addr, size, 1});
    } else {
        ++site->other_ranges;
    }
    const auto now = std::chrono::steady_clock::now();
    if (state.since == std::chrono::steady_clock::time_point{}) {
        state.since = now;
        return;
    }
    const double seconds = std::chrono::duration<double>(now - state.since).count();
    if (seconds >= 5.0) {
        Report(state, now, seconds);
    }
}

/// The same download by 4 KiB page: what the "equal N times in a row" rule would have done.
inline void NoteDownloadPages(State& state, u64 addr, const u8* guest, const u8* downloaded,
                              u64 size) {
    std::scoped_lock lock{state.page_mutex};
    if (state.page_streaks.size() > (size_t{1} << 18)) {
        state.page_streaks.clear();
        ++state.pages_reset;
    }
    u64 done = 0;
    while (done < size) {
        const u64 at = addr + done;
        const u64 part = (std::min)(size - done, 0x1000 - (at & 0xfff));
        u64 differ = 0;
        if (std::memcmp(guest + done, downloaded + done, part) != 0) {
            for (u64 i = 0; i < part; ++i) {
                differ += guest[done + i] != downloaded[done + i] ? 1 : 0;
            }
        }
        u32& streak = state.page_streaks[at >> 12];
        for (size_t i = 0; i < SHADOW_STREAKS.size(); ++i) {
            if (streak < SHADOW_STREAKS[i]) {
                continue;
            }
            if (differ == 0) {
                state.shadow[i].saved_bytes += part;
            } else {
                ++state.shadow[i].lost_parts;
                state.shadow[i].lost_bytes += differ;
            }
        }
        streak = differ == 0 ? streak + 1 : 0;
        done += part;
    }
}

/// A download of `size` bytes is about to be written over `guest` (what guest memory holds now)
/// at device address `addr`.
inline void NoteDownload(u64 addr, const u8* guest, const u8* downloaded, u64 size) {
    State& state = Get();
    NoteDownloadPages(state, addr, guest, downloaded, size);
    if (std::memcmp(guest, downloaded, size) == 0) {
        state.equal_ranges.fetch_add(1, std::memory_order_relaxed);
        state.equal_bytes.fetch_add(size, std::memory_order_relaxed);
        return;
    }
    u64 differ = 0;
    for (u64 i = 0; i < size; ++i) {
        differ += guest[i] != downloaded[i] ? 1 : 0;
    }
    state.changed_ranges.fetch_add(1, std::memory_order_relaxed);
    state.changed_bytes.fetch_add(size, std::memory_order_relaxed);
    state.changed_bytes_exact.fetch_add(differ, std::memory_order_relaxed);
}

inline void NoteSkipped(u64 size) {
    Get().skipped_bytes.fetch_add(size, std::memory_order_relaxed);
}

} // namespace VideoCommon::Nx2GpuMarkStats
