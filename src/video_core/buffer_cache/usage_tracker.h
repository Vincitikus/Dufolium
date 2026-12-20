// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <span>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/nx2_perf.h"

namespace VideoCommon {

class UsageTracker {
    // PAGE_SHIFT is a macro on FreeBSD
    static constexpr size_t BUFFER_BYTES_PER_BITSHIFT = 6;
    static constexpr size_t BUFFER_PAGE_SHIFT = 6 + BUFFER_BYTES_PER_BITSHIFT;
    static constexpr size_t BUFFER_PAGE_BYTES = 1 << BUFFER_PAGE_SHIFT;
public:
    explicit UsageTracker(size_t size) {
        const size_t num_pages = (size >> BUFFER_PAGE_SHIFT) + 1;
        pages.resize(num_pages, 0ULL);
    }

    void Reset() noexcept {
        // TickFrame resets every idle buffer each frame; most were already reset and untouched.
        if (has_usage) {
            std::ranges::fill(pages, 0ULL);
            has_usage = false;
        }
        recent.fill({~u64{0}, 0});
        full_begin = 0;
        full_end = 0;
    }

    /// Marks the 64-byte units overlapping the byte range [offset, offset + size) as used.
    void Track(u64 offset, u64 size) noexcept {
        // Tracking is idempotent until Reset: skip ranges tracked just before. Draws bind the
        // same (often multi-megabyte) storage buffers again and again, and each Track wrote a
        // word per 4 KiB of the range.
        for (const auto& [recent_offset, recent_size] : recent) {
            if (recent_offset == offset && recent_size == size) {
                return;
            }
        }
        tracked = true;
        recent[recent_cursor++ % recent.size()] = {offset, size};
        UnitSpan span;
        if (!ComputeSpan(offset, size, span)) {
            return;
        }
        has_usage = true;
        if (span.first_page == span.last_page) {
            pages[span.first_page] |= BitRange(span.first_bit, span.last_bit);
            return;
        }
        pages[span.first_page] |= BitRange(span.first_bit, 63);
        FillPages(span.first_page + 1, span.last_page);
        pages[span.last_page] |= BitRange(0, span.last_bit);
    }

    /// Returns true if any 64-byte unit overlapping [offset, offset + size) was tracked. Rounds
    /// outward like Track, so it never misses a tracked byte in the queried range.
    [[nodiscard]] bool IsUsed(u64 offset, u64 size) const noexcept {
        UnitSpan span;
        if (!ComputeSpan(offset, size, span)) {
            return false;
        }
        if (span.first_page == span.last_page) {
            return (pages[span.first_page] & BitRange(span.first_bit, span.last_bit)) != 0;
        }
        if ((pages[span.first_page] & BitRange(span.first_bit, 63)) != 0) {
            return true;
        }
        for (size_t i = span.first_page + 1; i < span.last_page; i++) {
            if (pages[i] != 0) {
                return true;
            }
        }
        return (pages[span.last_page] & BitRange(0, span.last_bit)) != 0;
    }

    [[nodiscard]] std::span<const u64> Pages() const noexcept {
        return pages;
    }

private:
    void FillPages(size_t begin, size_t end) noexcept {
        if (begin >= end) {
            return;
        }
        // Pages in [full_begin, full_end) are all ones already (only Reset clears a page): fill
        // around that run and grow it. Keeps tracking a multi-megabyte binding O(1) once filled.
        if (end < full_begin || begin > full_end) {
            std::fill(pages.begin() + begin, pages.begin() + end, ~u64{0});
            if (end - begin > full_end - full_begin) {
                full_begin = begin;
                full_end = end;
            }
            return;
        }
        if (Nx2Perf::Verify()) {
            static std::atomic<u32> logged{};
            const size_t check_begin = (std::max)(begin, full_begin);
            const size_t check_end = (std::min)(end, full_end);
            if (!std::all_of(pages.begin() + check_begin, pages.begin() + check_end,
                             [](u64 page) { return page == ~u64{0}; }) &&
                logged.fetch_add(1, std::memory_order_relaxed) < 64) {
                LOG_ERROR(HW_GPU, "Nx2Perf draw-binds: usage pages {}..{} not all tracked",
                          check_begin, check_end);
            }
            std::fill(pages.begin() + begin, pages.begin() + end, ~u64{0});
        } else {
            if (begin < full_begin) {
                std::fill(pages.begin() + begin, pages.begin() + full_begin, ~u64{0});
            }
            if (end > full_end) {
                std::fill(pages.begin() + full_end, pages.begin() + end, ~u64{0});
            }
        }
        full_begin = (std::min)(begin, full_begin);
        full_end = (std::max)(end, full_end);
    }

    static constexpr u64 UNITS_PER_PAGE_SHIFT = BUFFER_PAGE_SHIFT - BUFFER_BYTES_PER_BITSHIFT;
    static constexpr u64 UNITS_PER_PAGE_MASK = (1ULL << UNITS_PER_PAGE_SHIFT) - 1;

    /// Pages and in-page bits touched by a byte range; bits are inclusive.
    struct UnitSpan {
        size_t first_page;
        size_t last_page;
        u64 first_bit;
        u64 last_bit;
    };

    /// Bits [first, last] of a word, both inclusive and in [0, 63].
    static constexpr u64 BitRange(u64 first, u64 last) noexcept {
        return (~u64{0} >> (63 - last)) & (~u64{0} << first);
    }

    /// Rounds the half-open byte range [offset, offset + size) outward to 64-byte units, clamped
    /// to the tracked size. Returns false when the range is empty or entirely out of range.
    bool ComputeSpan(u64 offset, u64 size, UnitSpan& span) const noexcept {
        if (size == 0 || pages.empty()) {
            return false;
        }
        const u64 max_unit = (u64(pages.size()) << UNITS_PER_PAGE_SHIFT) - 1;
        const u64 first_unit = offset >> BUFFER_BYTES_PER_BITSHIFT;
        if (first_unit > max_unit) {
            return false;
        }
        const u64 end = offset + size < offset ? ~u64{0} : offset + size; // saturate on overflow
        const u64 last_unit = (std::min)((end - 1) >> BUFFER_BYTES_PER_BITSHIFT, max_unit);
        span.first_page = size_t(first_unit >> UNITS_PER_PAGE_SHIFT);
        span.last_page = size_t(last_unit >> UNITS_PER_PAGE_SHIFT);
        span.first_bit = first_unit & UNITS_PER_PAGE_MASK;
        span.last_bit = last_unit & UNITS_PER_PAGE_MASK;
        return true;
    }

private:
    std::vector<u64> pages;
    /// Whether anything was tracked since the last Reset (pages are all zero otherwise).
    bool has_usage = false;
    /// Ranges tracked last, (offset, size).
    std::array<std::pair<u64, u64>, 4> recent{{{~u64{0}, 0}, {~u64{0}, 0}, {~u64{0}, 0}, {~u64{0}, 0}}};
    size_t recent_cursor{};
    /// Pages known to be all ones (FillPages).
    size_t full_begin{};
    size_t full_end{};
    bool tracked{};
};

} // namespace VideoCommon
