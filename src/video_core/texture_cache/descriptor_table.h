// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/assert.h"
#include "common/logging.h"
#include "core/memory.h"
#include "video_core/memory_manager.h"
#include "video_core/rasterizer_interface.h"

namespace VideoCommon {

/// Log only: the limit a game set against the table made for it (the first refreshes).
inline void LogDescriptorTableRefresh(u32 limit, u64 entry_bytes, u64 entries, bool exact) {
    LOG_INFO(HW_GPU,
             "Descriptor table refresh: limit {}, entries of {} bytes, table of {} entries "
             "({} KiB); DUFOLIUM_TEST_DESCRIPTOR_TABLE_EXACT {}",
             limit, entry_bytes, entries, entries * entry_bytes >> 10, exact ? 1 : 0);
}

template <typename T, typename Id = u32>
class DescriptorTable {
public:
    [[nodiscard]] bool Synchronize(GPUVAddr gpu_addr, u32 limit) noexcept {
        // Called once per draw/dispatch: drop the page pointer so mapping changes are picked up.
        cached_page = INVALID_PAGE;
        bool ret = !(current_gpu_addr == gpu_addr && current_limit == limit);
        if (ret) {
            Refresh(gpu_addr, limit);
        }
        return ret;
    }

    void Invalidate() noexcept {
        // Cleared on the next read: the texture cache invalidates every channel's tables for
        // each image it deletes, dozens of times a frame while its collector runs.
        invalidated = true;
        cached_page = INVALID_PAGE;
        ++changes;
    }

    std::span<Id> LiveBoundIds() noexcept {
        return std::span{bound_ids}.first(
            (std::min)(bound_ids.size(), size_t{current_limit} + 1));
    }

    template <class MemoryManager>
    [[nodiscard]] std::pair<T, bool> Read(const MemoryManager& gpu_memory, u32 index) noexcept {
        DEBUG_ASSERT(index <= current_limit);
        if (invalidated) {
            ClearReadDescriptors();
            invalidated = false;
        }
        const GPUVAddr gpu_addr = current_gpu_addr + index * sizeof(T);
        std::pair<T, bool> result;
        // This runs for every texture and sampler of every draw. An entry within one page is
        // contiguous in host memory, so a single page lookup replaces the generic block read.
        // Translate the containing page once per draw rather than once per entry: a draw's
        // bound descriptors sit in a few pages, and each GetPointer is a GPU page-table walk.
        const bool one_page =
            (gpu_addr & Core::Memory::DUFOLIUM_PAGEMASK) + sizeof(T) <= Core::Memory::DUFOLIUM_PAGESIZE;
        const GPUVAddr page = gpu_addr & ~GPUVAddr{Core::Memory::DUFOLIUM_PAGEMASK};
        if (one_page && page != cached_page) {
            cached_page = page;
            cached_ptr = gpu_memory.GetPointer(page);
        }
        if (const u8* const host = one_page && cached_ptr != nullptr
                                       ? cached_ptr + (gpu_addr & Core::Memory::DUFOLIUM_PAGEMASK)
                                       : nullptr) {
            std::memcpy(std::addressof(result.first), host, sizeof(T));
        } else {
            gpu_memory.ReadBlockUnsafe(gpu_addr, std::addressof(result.first), sizeof(T));
        }
        if ((read_descriptors[index / 64] & (1ULL << (index % 64))) != 0) {
            result.second = result.first != descriptors[index];
        } else {
            read_descriptors[index / 64] |= 1ULL << (index % 64);
            result.second = true;
        }
        if (result.second) {
            descriptors[index] = result.first;
        }
        return result;
    }

    void Refresh(GPUVAddr gpu_addr, u32 limit) noexcept {
        current_gpu_addr = gpu_addr;
        current_limit = limit;
        ++changes;
        // another game reallocates a lot of times, so use aggressive pre-alloc sizes
        // std::vector<T> by default uses quadratic growth, but that isn't even enough to satisfy brothership
        const size_t num_descriptors = ((limit + 0x80000) & (~0x7ffff)) + 1;
        read_descriptors.resize(Common::DivCeil(num_descriptors, 64U));
        ClearReadDescriptors();
        invalidated = false;
        // DUFOLIUM_TEST_DESCRIPTOR_TABLE_EXACT=1 (a test, restart): the tables keep the same
        // capacity but only hold the entries up to the limit. A resize writes zeros over every
        // entry, so a table of half a million entries is 16 MiB in memory even when the game's
        // limit is a few thousand; reserved capacity that is never written costs nothing. Only
        // entries up to the limit are ever read (Read, LiveBoundIds).
        static const bool exact = [] {
            const char* const value = std::getenv("DUFOLIUM_TEST_DESCRIPTOR_TABLE_EXACT");
            return value != nullptr && value[0] == '1';
        }();
        static std::atomic<u32> logged{};
        if (logged.load(std::memory_order_relaxed) < 24 &&
            logged.fetch_add(1, std::memory_order_relaxed) < 24) {
            LogDescriptorTableRefresh(limit, sizeof(T), num_descriptors, exact);
        }
        if (exact) {
            descriptors.reserve(num_descriptors);
            bound_ids.reserve(num_descriptors);
            descriptors.resize(size_t{limit} + 1);
            bound_ids.resize(size_t{limit} + 1, Id{0});
            return;
        }
        descriptors.resize(num_descriptors);
        bound_ids.resize(num_descriptors, Id{0});
    }

    std::vector<u64> read_descriptors;
    std::vector<T> descriptors;
    std::vector<Id> bound_ids;
    GPUVAddr current_gpu_addr{};
    u32 current_limit{};
    bool invalidated{}; ///< read_descriptors is to be cleared before the next read
    static constexpr GPUVAddr INVALID_PAGE = ~GPUVAddr{0};
    GPUVAddr cached_page = INVALID_PAGE; ///< page of cached_ptr, dropped on every Synchronize
    const u8* cached_ptr = nullptr;
    /// Bumped by every Invalidate and Refresh: the ids and descriptors read before are only good
    /// while it stays the same.
    u64 changes{};

private:
    void ClearReadDescriptors() noexcept {
        // Reserved capacity is not addressable. A later limit increase clears its new range.
        const size_t words = (std::min)(read_descriptors.size(), size_t{current_limit} / 64 + 1);
        std::fill_n(read_descriptors.begin(), words, u64{0});
        const size_t ids = (std::min)(bound_ids.size(), size_t{current_limit} + 1);
        std::fill_n(bound_ids.begin(), ids, Id{0});
    }
};

} // namespace VideoCommon
