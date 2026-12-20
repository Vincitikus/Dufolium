// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/common_funcs.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/logging.h"
#include "core/nx2_protect_stats.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2_perf.h"

namespace VideoCommon {

constexpr u64 PAGES_PER_WORD = 64;
constexpr u64 BYTES_PER_PAGE = Core::DEVICE_PAGESIZE;
constexpr u64 BYTES_PER_WORD = PAGES_PER_WORD * BYTES_PER_PAGE;

enum class Type {
    CPU,
    GPU,
    CachedCPU,
    Untracked,
    Preflushable,
    Sticky,      ///< CPU-written in frame after frame: left unprotected and marked CPU modified
                 ///< again at every command submission (MemoryTrackerBase::RedirtySticky)
    WrittenCur,  ///< CPU-written pages this frame (sticky candidates)
    WrittenPrev1, ///< CPU-written pages one frame ago
    WrittenPrev2, ///< ... two frames ago
    WrittenPrev3, ///< ... three frames ago (games double-buffer their per-frame data, so a page
                  ///< written every other frame must count: a game's remaining faults)
    WrittenPeriod, ///< Pages a CPU write faulted on since the region's last sticky drop: a
                   ///< second fault makes the page sticky, however many frames apart
    Max
};

/// DUFOLIUM_DEFER_PROTECT=1 (off by default): page untracking a thread applies itself once it
/// drops the buffer cache's lock
/// (RasterizerVulkan::OnCPUWrite): changing a page's host protection is a system call, and every
/// other thread drawing or reading waited for it. Only untracking waits: a page protected a little
/// longer traps a write that then finds it untracked, but a page tracked late lets a write through
/// unseen.
class DeferredPageCaching {
public:
    using Ranges = std::vector<std::pair<VAddr, size_t>>;
    using Apply = void (*)(void* tracker, std::span<const std::pair<VAddr, size_t>>, s32 delta);

    void Add(void* tracker, Apply apply, std::span<const std::pair<VAddr, size_t>> ranges,
             s32 delta) {
        batches.push_back(Batch{tracker, apply, delta, collected.size(), ranges.size()});
        collected.insert(collected.end(), ranges.begin(), ranges.end());
    }

    /// In the order they were made: one page can be untracked and tracked again in between.
    void ApplyAll() {
        for (const Batch& batch : batches) {
            batch.apply(batch.tracker,
                        std::span<const std::pair<VAddr, size_t>>(collected).subspan(batch.begin,
                                                                                    batch.count),
                        batch.delta);
        }
        batches.clear();
        collected.clear();
    }

    [[nodiscard]] bool Empty() const {
        return batches.empty();
    }

private:
    struct Batch {
        void* tracker;
        Apply apply;
        s32 delta;
        size_t begin;
        size_t count;
    };
    std::vector<Batch> batches;
    Ranges collected;
};

/// Set while the calling thread collects its page tracking changes instead of applying them.
inline thread_local DeferredPageCaching* t_deferred_page_caching{};

template <class DeviceTracker, size_t stack_words, size_t size_bytes>
struct WordManager {
    /// Changed page runs, in ascending address order and already coalesced. Callers walk words in
    /// ascending order and IteratePages walks bits in ascending order, so appending keeps the list
    /// sorted; merging on append joins runs that continue across a word boundary. Kept on the
    /// stack: most changes are a handful of runs.
    using CollectedRanges = boost::container::small_vector<std::pair<VAddr, size_t>, 16>;

    static constexpr size_t num_words = Common::DivCeil(size_bytes, BYTES_PER_WORD);
    static_assert(num_words <= 64, "clean_words holds a bit per word");

    explicit WordManager(VAddr cpu_addr_, DeviceTracker& tracker_) : tracker{&tracker_}, cpu_addr{cpu_addr_} {
        std::fill_n(heap.data() + size_t(Type::CPU) * num_words, num_words, ~u64{0});
        std::fill_n(heap.data() + size_t(Type::Untracked) * num_words, num_words, ~u64{0});
        // Clean up tailing bits
        u64 const last_word_size = size_bytes % BYTES_PER_WORD;
        u64 const last_local_page = Common::DivCeil(last_word_size, BYTES_PER_PAGE);
        u64 const shift = (PAGES_PER_WORD - last_local_page) % PAGES_PER_WORD;
        u64 const last_word = (~u64{0} << shift) >> shift;
        heap[num_words * size_t(Type::CPU) + num_words - 1] = last_word;
        heap[num_words * size_t(Type::Untracked) + num_words - 1] = last_word;
        for (size_t index = 0; index < num_words; ++index) {
            NoteCleanWord(index);
        }
    }
    explicit WordManager() = default;

    static u64 ExtractBits(u64 word, size_t page_start, size_t page_end) {
        constexpr size_t number_bits = sizeof(u64) * 8;
        const size_t limit_page_end = number_bits - (std::min)(page_end, number_bits);
        u64 bits = (word >> page_start) << page_start;
        bits = (bits << limit_page_end) >> limit_page_end;
        return bits;
    }

    static std::pair<size_t, size_t> GetWordPage(VAddr address) {
        const size_t converted_address = size_t(address);
        const size_t word_number = converted_address / BYTES_PER_WORD;
        const size_t amount_pages = converted_address % BYTES_PER_WORD;
        return std::make_pair(word_number, amount_pages / BYTES_PER_PAGE);
    }

    template <typename Func>
    void IterateWords(size_t offset, size_t size, Func&& func) const {
        using FuncReturn = std::invoke_result_t<Func, std::size_t, u64>;
        const size_t start = size_t(std::max<s64>(s64(offset), 0LL));
        const size_t end = size_t(std::max<s64>(s64(offset + size), 0LL));
        if (!(start >= size_bytes || end <= start)) {
            auto [start_word, start_page] = GetWordPage(start);
            auto [end_word, end_page] = GetWordPage(end + BYTES_PER_PAGE - 1ULL);
            start_word = (std::min)(start_word, num_words);
            end_word = (std::min)(end_word, num_words);
            const size_t diff = end_word - start_word;
            end_word += (end_page + PAGES_PER_WORD - 1ULL) / PAGES_PER_WORD;
            end_word = (std::min)(end_word, num_words);
            end_page += diff * PAGES_PER_WORD;
            constexpr u64 base_mask{~0ULL};
            for (size_t word_index = start_word; word_index < end_word; word_index++) {
                const u64 mask = ExtractBits(base_mask, start_page, end_page);
                start_page = 0;
                end_page -= PAGES_PER_WORD;
                if constexpr (std::is_same_v<FuncReturn, bool>) { // bool return
                    if (func(word_index, mask))
                        return;
                } else {
                    func(word_index, mask);
                }
            }
        }
    }

    template <typename Func>
    void IteratePages(u64 mask, Func&& func) const {
        size_t offset = 0;
        while (mask != 0) {
            const size_t empty_bits = std::countr_zero(mask);
            offset += empty_bits;
            mask = mask >> empty_bits;

            const size_t continuous_bits = std::countr_one(mask);
            func(offset, continuous_bits);
            mask = continuous_bits < PAGES_PER_WORD ? (mask >> continuous_bits) : 0;
            offset += continuous_bits;
        }
    }

    /// DUFOLIUM_PROTECT_STATS=1: classifies `protect`, pages of word `index` about to be
    /// protected again, by why sticky pages didn't keep them unprotected.
    void CountProtect(size_t index, u64 protect) noexcept {
        if (protect == 0 || !Core::Nx2ProtectStats::Enabled()) [[likely]] {
            return;
        }
        using Core::Nx2ProtectStats::ProtectClass;
        const u64 gpu = Span(Type::GPU)[index] & protect;
        const u64 recent = (Span(Type::WrittenPrev1)[index] | Span(Type::WrittenPrev2)[index] |
                            Span(Type::WrittenPrev3)[index] | Span(Type::WrittenCur)[index] |
                            Span(Type::WrittenPeriod)[index]) &
                           protect & ~gpu;
        Core::Nx2ProtectStats::CountProtect(ProtectClass::GpuWritten, std::popcount(gpu));
        for (u64 bits = gpu; bits != 0; bits &= bits - 1) {
            Core::Nx2ProtectStats::CountGpuAge(
                cpu_addr + (index * PAGES_PER_WORD + std::countr_zero(bits)) * BYTES_PER_PAGE);
        }
        Core::Nx2ProtectStats::CountProtect(ProtectClass::Recent, std::popcount(recent));
        Core::Nx2ProtectStats::CountProtect(ProtectClass::Cold,
                                            std::popcount(protect & ~gpu & ~recent));
    }

    /// @brief Change the state of a range of pages
    /// @param type          Type of the page
    /// @param enable        If enabling or disabling
    /// @param dirty_addr    Base address to mark or unmark as modified
    /// @param size          Size in bytes to mark or unmark as modified
    void ChangeRegionState(Type type, bool enable, u64 dirty_addr, u64 size) noexcept {
        std::span<u64> state_words = Span(type);
        [[maybe_unused]] std::span<u64> untracked_words = Span(Type::Untracked);
        [[maybe_unused]] std::span<u64> cached_words = Span(Type::CachedCPU);
        [[maybe_unused]] std::span<u64> sticky_words = Span(Type::Sticky);
        if (type == Type::GPU && enable && Core::Nx2ProtectStats::Enabled()) [[unlikely]] {
            Core::Nx2ProtectStats::NoteGpuWrite(dirty_addr, size);
        }
        CollectedRanges ranges;
        CollectedRanges retrack;
        IterateWords(dirty_addr - cpu_addr, size, [&](size_t index, u64 mask) {
            // Sticky pages stay untracked when their CPU state is cleared.
            const u64 keep = (type == Type::CPU || type == Type::CachedCPU) && !enable
                                 ? sticky_words[index] & mask
                                 : 0;
            if (type == Type::CPU || type == Type::CachedCPU) {
                if (!enable) {
                    CountProtect(index, untracked_words[index] & mask & ~keep);
                }
                CollectChangedRanges(!enable, index, untracked_words[index], mask & ~keep, ranges);
            }
            if (type == Type::CPU && enable) {
                // Written in this frame and one of the last three, or faulted on twice since the
                // last drop: make it sticky, unless the GPU writes it. Pages rewritten every 4 to
                // 120 frames took a protect and a fault each time (a game: ~25,000 protection calls
                // a second).
                auto written_cur = Span(Type::WrittenCur);
                auto written_period = Span(Type::WrittenPeriod);
                const u64 recent = Span(Type::WrittenPrev1)[index] |
                                   Span(Type::WrittenPrev2)[index] |
                                   Span(Type::WrittenPrev3)[index];
                const u64 faulted = ~untracked_words[index] & mask;
                written_cur[index] |= mask;
                sticky_words[index] |= ((recent & mask) | (written_period[index] & faulted)) &
                                       ~Span(Type::GPU)[index];
                written_period[index] |= faulted;
            }
            if (type == Type::GPU && enable && (sticky_words[index] & mask) != 0) {
                // GPU data must be seen by CPU reads again: protect the page as before.
                const u64 unstick = sticky_words[index] & mask;
                sticky_words[index] &= ~unstick;
                const u64 again = unstick & untracked_words[index] &
                                  ~Span(Type::CPU)[index] & ~cached_words[index];
                if (Core::Nx2ProtectStats::Enabled()) [[unlikely]] {
                    Core::Nx2ProtectStats::CountProtect(
                        Core::Nx2ProtectStats::ProtectClass::Unstuck,
                        std::popcount(untracked_words[index] & again));
                }
                CollectChangedRanges(true, index, untracked_words[index], again, retrack);
                untracked_words[index] &= ~again;
                NoteCleanWord(index);
            }
            if (enable) {
                state_words[index] |= mask;
                if (type == Type::CPU || type == Type::CachedCPU)
                    untracked_words[index] |= mask;
                if (type == Type::CPU)
                    cached_words[index] &= ~mask;
            } else {
                if (type == Type::CPU)
                    cached_words[index] &= ~(state_words[index] & mask);
                state_words[index] &= ~mask;
                if (type == Type::CPU || type == Type::CachedCPU)
                    untracked_words[index] &= ~(mask & ~keep);
            }
            if (type == Type::CPU || type == Type::CachedCPU) {
                NoteCleanWord(index);
            }
        });
        if (!ranges.empty()) {
            ApplyCollectedRanges(ranges, (!enable) ? 1 : -1);
        }
        if (!retrack.empty()) {
            ApplyCollectedRanges(retrack, 1);
        }
    }

    /// @brief Loop over each page in the given range.
    /// Turn off those bits and notify the tracker if needed. Call the given function on each turned off range.
    /// @param type            Type of the address
    /// @param clear           Whetever to clear
    /// @param query_cpu_range Base CPU address to loop over
    /// @param size            Size in bytes of the CPU range to loop over
    /// @param func            Function to call for each turned off region
    template <typename Func>
    void ForEachModifiedRange(Type type, bool clear, VAddr query_cpu_range, s64 size, Func&& func) {
        //static_assert(type != Type::Untracked);
        std::span<u64> state_words = Span(type);
        std::span<u64> untracked_words = Span(Type::Untracked);
        std::span<u64> cached_words = Span(Type::CachedCPU);
        size_t const offset = query_cpu_range - cpu_addr;
        bool pending = false;
        size_t pending_offset{};
        size_t pending_pointer{};
        const auto release = [&]() {
            func(cpu_addr + pending_offset * BYTES_PER_PAGE,
                 (pending_pointer - pending_offset) * BYTES_PER_PAGE);
        };
        CollectedRanges ranges;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            if (type == Type::GPU)
                mask &= ~untracked_words[index];
            const u64 word = state_words[index] & mask;
            if (word == 0 &&
                (!clear || ((type != Type::CPU && type != Type::CachedCPU) ||
                            (untracked_words[index] & mask) == 0))) {
                return;
            }
            if (clear) {
                // An upload leaves sticky pages untracked: no fault on the next CPU write.
                const u64 keep = (type == Type::CPU || type == Type::CachedCPU)
                                     ? Span(Type::Sticky)[index] & mask
                                     : 0;
                if (type == Type::CPU || type == Type::CachedCPU) {
                    CountProtect(index, untracked_words[index] & mask & ~keep);
                    CollectChangedRanges(true, index, untracked_words[index], mask & ~keep, ranges);
                }
                state_words[index] &= ~mask;
                if (type == Type::CPU || type == Type::CachedCPU)
                    untracked_words[index] &= ~(mask & ~keep);
                if (type == Type::CPU)
                    cached_words[index] &= ~word;
                if (type == Type::CPU || type == Type::CachedCPU)
                    NoteCleanWord(index);
            }
            const size_t base_offset = index * PAGES_PER_WORD;
            IteratePages(word, [&](size_t pages_offset, size_t pages_size) {
                if (!pending) {
                    pending_offset = base_offset + pages_offset;
                    pending_pointer = base_offset + pages_offset + pages_size;
                    pending = true;
                } else if (pending_pointer == base_offset + pages_offset) {
                    pending_pointer += pages_size;
                } else {
                    func(cpu_addr + pending_offset * BYTES_PER_PAGE, (pending_pointer - pending_offset) * BYTES_PER_PAGE);
                    pending_offset = base_offset + pages_offset;
                    pending_pointer = base_offset + pages_offset + pages_size;
                }
            });
        });
        if (pending) {
            release();
        }
        if (!ranges.empty()) {
            ApplyCollectedRanges(ranges, 1);
        }
    }

    /// @brief Returns true when a region has been modified
    /// @param type   Type of region
    /// @param offset Offset in bytes from the start of the buffer
    /// @param size   Size in bytes of the region to query for modifications
    [[nodiscard]] bool IsRegionModified(Type type, u64 offset, u64 size) const noexcept {
        //static_assert(type != Type::Untracked);
        const std::span<const u64> state_words = Span(type);
        const std::span<const u64> untracked_words = Span(Type::Untracked);
        bool result = false;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            if (type == Type::GPU)
                mask &= ~untracked_words[index];
            return (state_words[index] & mask) != 0 ? (result = true) : false;
        });
        return result;
    }

    /// @brief Returns a begin end pair with the inclusive modified region
    /// @param offset Offset in bytes from the start of the buffer
    /// @param size   Size in bytes of the region to query for modifications
    [[nodiscard]] std::pair<u64, u64> ModifiedRegion(Type type, u64 offset, u64 size) const noexcept {
        //static_assert(type != Type::Untracked);
        const std::span<const u64> state_words = Span(type);
        const std::span<const u64> untracked_words = Span(Type::Untracked);
        u64 begin = (std::numeric_limits<u64>::max)(), end = 0;
        IterateWords(offset, size, [&](size_t index, u64 mask) {
            if (type == Type::GPU)
                mask &= ~untracked_words[index];
            const u64 word = state_words[index] & mask;
            if (word != 0) {
                const u64 local_page_begin = std::countr_zero(word);
                const u64 local_page_end = PAGES_PER_WORD - std::countl_zero(word);
                const u64 page_index = index * PAGES_PER_WORD;
                begin = (std::min)(begin, page_index + local_page_begin);
                end = page_index + local_page_end;
            }
        });
        return begin < end ? std::make_pair<u64, u64>(begin * BYTES_PER_PAGE, end * BYTES_PER_PAGE)
            : std::make_pair<u64, u64>(0, 0);
    }

    /// Marks every sticky page CPU modified again (they are untracked, so the CPU may have
    /// written them since their last upload). Returns whether the manager has sticky pages.
    bool RedirtySticky() noexcept {
        const auto sticky_words = Span(Type::Sticky);
        const auto cpu_words = Span(Type::CPU);
        const auto untracked_words = Span(Type::Untracked);
        bool any = false;
        for (size_t index = 0; index < num_words; ++index) {
            if (const u64 sticky = sticky_words[index]; sticky != 0) {
                cpu_words[index] |= sticky;
                untracked_words[index] |= sticky;
                // Taken as written this frame: a sticky page never faults, so its history would
                // empty and a page dropped by RollStickyFrame needed two faults to re-qualify.
                Span(Type::WrittenCur)[index] |= sticky;
                NoteCleanWord(index);
                any = true;
            }
        }
        return any;
    }

    /// Ends a frame for sticky detection. With drop, every sticky page goes back to normal
    /// tracking: it stays CPU modified, so its next upload protects it again. Returns whether
    /// the manager still has sticky pages or CPU writes to watch. Adds its sticky pages to
    /// sticky_pages.
    bool RollStickyFrame(bool drop, u64& sticky_pages) noexcept {
        if (drop) {
            RedirtySticky();
            std::ranges::fill(Span(Type::Sticky), u64{0});
            std::ranges::fill(Span(Type::WrittenPeriod), u64{0});
        }
        const auto cur = Span(Type::WrittenCur);
        const auto prev1 = Span(Type::WrittenPrev1);
        const auto prev2 = Span(Type::WrittenPrev2);
        const auto prev3 = Span(Type::WrittenPrev3);
        const auto period = Span(Type::WrittenPeriod);
        const auto sticky = Span(Type::Sticky);
        bool any = false;
        for (size_t index = 0; index < num_words; ++index) {
            prev3[index] = prev2[index];
            prev2[index] = prev1[index];
            prev1[index] = cur[index];
            cur[index] = 0;
            sticky_pages += std::popcount(sticky[index]);
            any |= (prev1[index] | prev2[index] | prev3[index] | period[index] | sticky[index]) != 0;
        }
        return any;
    }

    void FlushCachedWrites() noexcept {
        auto const cached_words = Span(Type::CachedCPU);
        auto const untracked_words = Span(Type::Untracked);
        auto const cpu_words = Span(Type::CPU);
        CollectedRanges ranges;
        for (u64 word_index = 0; word_index < num_words; ++word_index) {
            const u64 cached_bits = cached_words[word_index];
            CollectChangedRanges(false, word_index, untracked_words[word_index], cached_bits, ranges);
            untracked_words[word_index] |= cached_bits;
            cpu_words[word_index] |= cached_bits;
            cached_words[word_index] = 0;
            NoteCleanWord(word_index);
        }
        if (!ranges.empty()) {
            ApplyCollectedRanges(ranges, -1);
        }
    }

    /// @brief Notify tracker about changes in the CPU tracking state of a word in the buffer
    /// @param add_to_tracker If add to tracker (selects changed bits)
    /// @param word_index     Index to the word to notify to the tracker
    /// @param current_bits   Current state of the word
    /// @param new_bits       New state of the word
    /// @tparam add_to_tracker True when the tracker should start tracking the new pages
    void CollectChangedRanges(bool add_to_tracker, u64 word_index, u64 current_bits, u64 new_bits, CollectedRanges& out_ranges) const {
        u64 changed_bits = (add_to_tracker ? current_bits : ~current_bits) & new_bits;
        VAddr addr = cpu_addr + word_index * BYTES_PER_WORD;
        IteratePages(changed_bits, [&](size_t offset, size_t size) {
            const VAddr range_addr = addr + offset * BYTES_PER_PAGE;
            const size_t range_size = size * BYTES_PER_PAGE;
            if (!out_ranges.empty() &&
                out_ranges.back().first + out_ranges.back().second == range_addr) {
                out_ranges.back().second += range_size;
            } else {
                out_ranges.emplace_back(range_addr, range_size);
            }
        });
    }

    void ApplyCollectedRanges(CollectedRanges& ranges, int delta) const {
        if (ranges.empty())
            return;
        // CollectChangedRanges already produced sorted, separated runs: the device tracker's
        // batch takes its no-copy path for them, so no sort or coalesce here.
        if (Nx2Perf::Verify()) {
            static std::atomic<u32> logged{};
            const bool separated =
                std::ranges::adjacent_find(ranges, [](const auto& a, const auto& b) {
                    return a.first > b.first || a.first + a.second >= b.first;
                }) == ranges.end();
            if (!separated && logged.fetch_add(1, std::memory_order_relaxed) < 64) {
                LOG_ERROR(HW_GPU,
                          "Nx2Perf texture-writes: tracker runs from {:#x} not sorted and coalesced",
                          ranges.front().first);
            }
        }
        if (t_deferred_page_caching != nullptr) {
            // DUFOLIUM_DEFER_PROTECT (RasterizerVulkan::OnCPUWrite): applied once the buffer
            // cache lock is dropped. Only untracking may wait; tracking is applied at once.
            ASSERT_MSG(delta < 0, "deferred page caching was asked to track pages");
            if (delta < 0) {
                t_deferred_page_caching->Add(
                    tracker,
                    [](void* deferred_tracker, std::span<const std::pair<VAddr, size_t>> runs,
                       s32 run_delta) {
                        static_cast<DeviceTracker*>(deferred_tracker)
                            ->UpdatePagesCachedBatch(runs, run_delta);
                    },
                    std::span<const std::pair<VAddr, size_t>>(ranges.data(), ranges.size()),
                    delta);
                ranges.clear();
                return;
            }
        }
        tracker->UpdatePagesCachedBatch(
            std::span<const std::pair<VAddr, size_t>>(ranges.data(), ranges.size()), delta);
        ranges.clear();
    }

    /// Merges the contiguous neighbours of sorted, disjoint runs where they lie (no copy).
    static void CoalesceInPlace(CollectedRanges& ranges) noexcept {
        size_t last = 0;
        for (size_t i = 1; i < ranges.size(); ++i) {
            if (ranges[last].first + ranges[last].second == ranges[i].first) {
                ranges[last].second += ranges[i].second;
            } else {
                ranges[++last] = ranges[i];
            }
        }
        ranges.resize(last + 1);
    }

    /// @brief Notify tracker about changes in the CPU tracking state of a word in the buffer
    /// @param add_to_tracker True when the tracker should start tracking the new pages
    /// @param word_index   Index to the word to notify to the tracker
    /// @param current_bits Current state of the word
    /// @param new_bits     New state of the word
    void NotifyRasterizer(bool add_to_tracker, u64 word_index, u64 current_bits, u64 new_bits) const {
        u64 changed_bits = (add_to_tracker ? current_bits : ~current_bits) & new_bits;
        VAddr addr = cpu_addr + word_index * BYTES_PER_WORD;
        const Core::Nx2ProtectStats::OwnerScope owner{Core::Nx2ProtectStats::Owner::Buffers};
        IteratePages(changed_bits, [&](size_t offset, size_t size) {
            tracker->UpdatePagesCachedCount(addr + offset * BYTES_PER_PAGE, size * BYTES_PER_PAGE, add_to_tracker ? 1 : -1);
        });
    }

    std::span<u64> Span(Type type) noexcept {
        return std::span<u64>(heap.data() + num_words * size_t(type), num_words);
    }

    std::span<const u64> Span(Type type) const noexcept {
        return std::span<const u64>(heap.data() + num_words * size_t(type), num_words);
    }

    /// Words of [first_word, last_word] that are not clean, one bit each. A clean word has no CPU
    /// or Untracked page, so an upload over it finds and changes nothing.
    [[nodiscard]] u64 DirtyWords(size_t first_word, size_t last_word) const noexcept {
        const u64 mask = (~u64{0} >> (63 - (last_word - first_word))) << first_word;
        return mask & ~clean_words;
    }

    /// Recounts the clean words: true when clean_words matches the CPU and Untracked words.
    [[nodiscard]] bool CleanWordsHold() const noexcept {
        const std::span<const u64> cpu_words = Span(Type::CPU);
        const std::span<const u64> untracked_words = Span(Type::Untracked);
        for (size_t index = 0; index < num_words; ++index) {
            const bool clean = (cpu_words[index] | untracked_words[index]) == 0;
            if (((clean_words >> index) & 1) != u64{clean}) {
                return false;
            }
        }
        return true;
    }

    void NoteCleanWord(size_t index) noexcept {
        const bool clean = (heap[index] | heap[num_words * size_t(Type::Untracked) + index]) == 0;
        clean_words = (clean_words & ~(u64{1} << index)) | (u64{clean} << index);
    }

    std::array<u64, size_t(Type::Max) * num_words> heap = {};
    /// Bit per word, set while the word has no CPU and no Untracked page (DirtyWords). Every
    /// change to those words updates it: a per-word form of PR #161's upload_words count.
    u64 clean_words = 0;
    DeviceTracker* tracker = nullptr;
    VAddr cpu_addr = 0;
};

} // namespace VideoCommon
