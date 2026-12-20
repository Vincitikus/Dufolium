// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <string>

#include <fcntl.h>
#include <unistd.h>

#include <fmt/format.h>

#include "common/heap_tracker.h"
#include "common/host_memory.h"
#include "common/logging.h"
#include "common/protect_time.h"
#include "common/assert.h"

namespace Common {

namespace {

s64 GetMaxPermissibleResidentMapCount() {
    // Default value.
    s64 value = 65530;

    // Try to read how many mappings we can make.
    std::ifstream s("/proc/sys/vm/max_map_count");
    s >> value;

    // Print, for debug.
    LOG_INFO(HW_Memory, "Current maximum map count: {}", value);

    // Allow 20000 maps for other code and to account for split inaccuracy.
    return std::max<s64>(value - 20000, 0);
}

// DUFOLIUM_PERF_HEAP_REAL_MAPS=N (a test, restart; unset or 0 = off): the tracker's budget
// counts only its own resident maps and assumes 20000 for everything else. The splits page
// protection makes and the mappings of other owners are outside that count, so the process can
// reach the kernel's limit while the tracker is under its budget. With N, the process's own
// mapping count is read at most every 2 s, and the tracker drops half of its resident maps when
// fewer than N mappings are left under the limit.
s64 RealMapsMargin() {
    static const s64 margin = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_HEAP_REAL_MAPS");
        const s64 parsed = value != nullptr ? std::strtoll(value, nullptr, 10) : 0;
        LOG_INFO(HW_Memory, "Separate heap maps dropped by the process's real mapping count: {}",
                 parsed > 0 ? fmt::format("when fewer than {} are left under the limit "
                                          "(DUFOLIUM_PERF_HEAP_REAL_MAPS)",
                                          parsed)
                            : std::string{"off (default)"});
        return std::max<s64>(parsed, 0);
    }();
    return margin;
}

/// The lines of /proc/self/maps, or -1.
s64 CountOwnMappings() {
    const int fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return -1;
    }
    s64 lines = 0;
    std::array<char, 1 << 16> buffer;
    for (;;) {
        const ssize_t got = read(fd, buffer.data(), buffer.size());
        if (got <= 0) {
            break;
        }
        lines += std::count(buffer.data(), buffer.data() + got, '\n');
    }
    close(fd);
    return lines;
}

s64 SteadyMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

} // namespace

HeapTracker::HeapTracker(Common::HostMemory& buffer)
    : m_buffer(buffer), m_max_resident_map_count(GetMaxPermissibleResidentMapCount()),
      m_max_map_count(m_max_resident_map_count + 20000) {
    RealMapsMargin();
}
HeapTracker::~HeapTracker() = default;

void HeapTracker::Map(size_t virtual_offset, size_t host_offset, size_t length,
                      MemoryPermission perm, bool is_separate_heap) {
    if (MapsCensusEnabled() && is_separate_heap) [[unlikely]] {
        g_maps_census.map_separate_heap.fetch_add(1, std::memory_order_relaxed);
    }
    // When mapping other memory, map pages immediately.
    if (!is_separate_heap) {
        m_buffer.Map(virtual_offset, host_offset, length, perm, false);
        return;
    }

    {
        // We are mapping part of a separate heap.
        std::scoped_lock lk{m_lock};

        auto* const map = new SeparateHeapMap{
            .vaddr = virtual_offset,
            .paddr = host_offset,
            .size = length,
            .tick = m_tick++,
            .perm = perm,
            .is_resident = false,
        };

        // Insert into mappings.
        m_map_count++;
        m_mappings.insert(*map);
    }

    // Finally, map.
    this->DeferredMapSeparateHeap(virtual_offset);
}

void HeapTracker::Unmap(size_t virtual_offset, size_t size, bool is_separate_heap) {
    // If this is a separate heap...
    if (is_separate_heap) {
        std::scoped_lock lk{m_lock};

        const SeparateHeapMap key{
            .vaddr = virtual_offset,
        };

        // Split at the boundaries of the region we are removing.
        this->SplitHeapMapLocked(virtual_offset);
        this->SplitHeapMapLocked(virtual_offset + size);

        // Erase all mappings in range.
        auto it = m_mappings.find(key);
        while (it != m_mappings.end() && it->vaddr < virtual_offset + size) {
            // Get underlying item.
            auto* const item = std::addressof(*it);

            // If resident, erase from resident map.
            if (item->is_resident) {
                ASSERT(--m_resident_map_count >= 0);
                m_resident_mappings.erase(m_resident_mappings.iterator_to(*item));
            }

            // Erase from map.
            ASSERT(--m_map_count >= 0);
            it = m_mappings.erase(it);

            // Free the item.
            delete item;
        }
    }

    // Unmap pages.
    m_buffer.Unmap(virtual_offset, size, false);
}

void HeapTracker::CheckRealMapCount() {
    const s64 margin = RealMapsMargin();
    if (margin == 0) [[likely]] {
        return;
    }
    // A look at the clock every 64 calls, the mapping count at most every 2 s.
    if ((m_real_calls.fetch_add(1, std::memory_order_relaxed) & 63) != 0) {
        return;
    }
    const s64 now = SteadyMs();
    s64 due = m_real_next_check.load(std::memory_order_relaxed);
    if (now < due ||
        !m_real_next_check.compare_exchange_strong(due, now + 2000, std::memory_order_relaxed)) {
        return;
    }
    const s64 before = CountOwnMappings();
    if (before < 0 || before + margin <= m_max_map_count) {
        return;
    }
    s64 resident_before = 0;
    s64 resident_after = 0;
    {
        std::scoped_lock lk{m_lock};
        resident_before = m_resident_map_count;
    }
    // DUFOLIUM_TEST_HEAP_DROP_BATCH=N (a test, restart; unset or 0 = off): instead of half of
    // the resident maps (about 12000 unmaps, 50-185 ms, every 2 s while the count stays high),
    // drop only the overshoot past the margin plus N.
    static const s64 batch = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_HEAP_DROP_BATCH");
        const s64 n = value != nullptr ? std::max<s64>(std::strtoll(value, nullptr, 10), 0) : 0;
        LOG_INFO(HW_Memory, "Separate heap drop by the real mapping count: {} "
                            "(DUFOLIUM_TEST_HEAP_DROP_BATCH)",
                 n != 0 ? fmt::format("the overshoot plus {}", n) : std::string{"half"});
        return n;
    }();
    if (resident_before != 0) {
        if (batch != 0) {
            this->EvictSeparateHeapMaps(
                static_cast<size_t>(before + margin - m_max_map_count + batch));
        } else {
            this->RebuildSeparateHeapAddressSpace();
        }
        std::scoped_lock lk{m_lock};
        resident_after = m_resident_map_count;
    }
    static std::atomic<u32> rebuilds{};
    LOG_INFO(HW_Memory,
             "Separate heap maps dropped by the real mapping count (#{}): {} mappings of {} "
             "before, {} after; resident separate-heap maps {} before, {} after (the tracker's "
             "own budget is {}); took {} ms",
             ++rebuilds, before, m_max_map_count, CountOwnMappings(), resident_before,
             resident_after, m_max_resident_map_count, SteadyMs() - now);
}

bool HeapTracker::Protect(size_t virtual_offset, size_t size, MemoryPermission perm,
                          MapCaller caller, bool may_fail) {
    // Before the shared lock in ProtectOnce: a rebuild takes it exclusively.
    this->CheckRealMapCount();

    this->ProtectOnce(virtual_offset, size, perm, caller);
    if (!HostMemory::TakeProtectFailure()) [[likely]] {
        return true;
    }
    // DUFOLIUM_PERF_PROTECT_SURVIVE: the kernel had no mapping left for the split. Drop half of
    // the resident separate-heap maps (they come back on their next fault) and set the whole
    // range again.
    static std::atomic<u32> failures{};
    static std::atomic<u32> unrecovered{};
    s64 resident_before = 0;
    {
        std::scoped_lock lk{m_lock};
        resident_before = m_resident_map_count;
    }
    this->RebuildSeparateHeapAddressSpace();
    this->ProtectOnce(virtual_offset, size, perm, caller);
    const bool recovered = !HostMemory::TakeProtectFailure();
    s64 resident_after = 0;
    {
        std::scoped_lock lk{m_lock};
        resident_after = m_resident_map_count;
    }
    LOG_WARNING(HW_Memory,
                "Page protection failed for want of mappings (#{}), offset {:#x} size {:#x}: "
                "resident separate-heap maps {} dropped to {}, second try {} ({} not recovered so "
                "far)",
                ++failures, virtual_offset, size, resident_before, resident_after,
                recovered ? "succeeded" : "FAILED", recovered ? unrecovered.load() : ++unrecovered);
    ASSERT_MSG(recovered || may_fail, "mprotect failed for want of mappings after a rebuild");
    return recovered;
}

void HeapTracker::ProtectOnce(size_t virtual_offset, size_t size, MemoryPermission perm,
                              MapCaller caller) {
    // DUFOLIUM_PROTECT_STATS: the parts of a deferred guest write fault (log only).
    ProtectTime::FaultParts& parts = ProtectTime::t_fault;
    const bool timed = parts.active;
    u64 mark = timed ? ProtectTime::NowNs() : 0;
    const auto lap = [&](u64& into) {
        if (timed) [[unlikely]] {
            const u64 now = ProtectTime::NowNs();
            into += now - mark;
            mark = now;
        }
    };

    // Ensure no rebuild occurs while reprotecting.
    std::shared_lock lk{m_rebuild_lock};
    lap(parts.lock_ns);

    // Split at the boundaries of the region we are reprotecting.
    {
        std::scoped_lock split_lock{m_lock};
        lap(parts.lock_ns);
        this->SplitHeapMapLocked(virtual_offset);
        this->SplitHeapMapLocked(virtual_offset + size);
        if (timed) [[unlikely]] {
            ProtectTime::Faults().records.store(m_map_count, std::memory_order_relaxed);
        }
        lap(parts.tree_ns);
    }

    // Declare tracking variables.
    const VAddr end = virtual_offset + size;
    VAddr cur = virtual_offset;

    while (cur < end) {
        VAddr next = cur;
        bool should_protect = false;

        {
            if (timed) [[unlikely]] {
                mark = ProtectTime::NowNs();
            }
            std::scoped_lock lk2{m_lock};
            lap(parts.lock_ns);

            const SeparateHeapMap key{
                .vaddr = next,
            };

            // Try to get the next mapping corresponding to this address.
            const auto it = m_mappings.nfind(key);

            if (it == m_mappings.end()) {
                // There are no separate heap mappings remaining.
                next = end;
                should_protect = true;
            } else if (it->vaddr == cur) {
                // We are in range.
                // Update permission bits.
                it->perm = perm;

                // Determine next address and whether we should protect.
                next = cur + it->size;
                should_protect = it->is_resident;
            } else /* if (it->vaddr > cur) */ {
                // We weren't in range, but there is a block coming up that will be.
                next = it->vaddr;
                should_protect = true;
            }
            lap(parts.tree_ns);
        }

        // Clamp to end.
        next = (std::min)(next, end);
        // Reprotect, if we need to.
        if (should_protect) {
            m_buffer.Protect(cur, next - cur, perm, caller);
        }

        // Advance.
        cur = next;
    }
}

bool HeapTracker::DeferredMapSeparateHeap(u8* fault_address) {
    if (m_buffer.IsInVirtualRange(fault_address)) {
        return this->DeferredMapSeparateHeap(fault_address - m_buffer.VirtualBasePointer());
    }

    return false;
}

bool HeapTracker::DeferredMapSeparateHeap(size_t virtual_offset) {
    bool rebuild_required = false;

    {
        std::scoped_lock lk{m_lock};

        // Check to ensure this was a non-resident separate heap mapping.
        const auto it = this->GetNearestHeapMapLocked(virtual_offset);
        if (it == m_mappings.end() || it->is_resident) {
            return false;
        }

        // Update tick before possible rebuild.
        it->tick = m_tick++;

        // Check if we need to rebuild.
        if (m_resident_map_count > m_max_resident_map_count) {
            rebuild_required = true;
        }

        // Map the area.
        m_buffer.Map(it->vaddr, it->paddr, it->size, it->perm, false);

        // This map is now resident.
        it->is_resident = true;
        m_resident_map_count++;
        m_resident_mappings.insert(*it);
        if (MapsCensusEnabled()) [[unlikely]] {
            PublishCensus();
        }
    }

    if (rebuild_required) {
        // A rebuild was required, so perform it now.
        this->RebuildSeparateHeapAddressSpace();
    } else {
        this->CheckRealMapCount();
    }

    return true;
}

bool HeapTracker::IsEvictedSeparateHeap(size_t virtual_offset) {
    std::scoped_lock lk{m_lock};
    const auto it = this->GetNearestHeapMapLocked(virtual_offset);
    return it != m_mappings.end() && !it->is_resident;
}

void HeapTracker::EvictSeparateHeapMaps(size_t evict_count) {
    std::scoped_lock lk{m_rebuild_lock, m_lock};

    auto it = m_resident_mappings.begin();
    size_t evicted = 0;
    for (; evicted < evict_count && it != m_resident_mappings.end(); ++evicted) {
        it->is_resident = false;
        m_buffer.Unmap(it->vaddr, it->size, false);
        ASSERT(--m_resident_map_count >= 0);
        it = m_resident_mappings.erase(it);
    }
    if (MapsCensusEnabled()) [[unlikely]] {
        g_maps_census.heap_rebuilds.fetch_add(1, std::memory_order_relaxed);
        g_maps_census.heap_evictions.fetch_add(evicted, std::memory_order_relaxed);
        PublishCensus();
    }
}

void HeapTracker::RebuildSeparateHeapAddressSpace() {
    std::scoped_lock lk{m_rebuild_lock, m_lock};

    if (m_resident_mappings.empty()) {
        return;
    }

    // Dump half of the mappings.
    //
    // Despite being worse in theory, this has proven to be better in practice than more
    // regularly dumping a smaller amount, because it significantly reduces average case
    // lock contention.
    std::size_t const desired_count = (std::min)(m_resident_map_count, m_max_resident_map_count) / 2;
    std::size_t const evict_count = m_resident_map_count - desired_count;
    auto it = m_resident_mappings.begin();

    for (size_t i = 0; i < evict_count && it != m_resident_mappings.end(); i++) {
        // Unmark and unmap.
        it->is_resident = false;
        m_buffer.Unmap(it->vaddr, it->size, false);

        // Advance.
        ASSERT(--m_resident_map_count >= 0);
        it = m_resident_mappings.erase(it);
    }
    if (MapsCensusEnabled()) [[unlikely]] {
        g_maps_census.heap_rebuilds.fetch_add(1, std::memory_order_relaxed);
        g_maps_census.heap_evictions.fetch_add(evict_count, std::memory_order_relaxed);
        PublishCensus();
    }
}

void HeapTracker::PublishCensus() const {
    g_maps_census.heap_resident.store(m_resident_map_count, std::memory_order_relaxed);
    g_maps_census.heap_maps.store(m_map_count, std::memory_order_relaxed);
    g_maps_census.heap_limit.store(m_max_resident_map_count, std::memory_order_relaxed);
}

void HeapTracker::SplitHeapMap(VAddr offset, size_t size) {
    std::scoped_lock lk{m_lock};

    this->SplitHeapMapLocked(offset);
    this->SplitHeapMapLocked(offset + size);
}

void HeapTracker::SplitHeapMapLocked(VAddr offset) {
    const auto it = this->GetNearestHeapMapLocked(offset);
    if (it == m_mappings.end() || it->vaddr == offset) {
        // Not contained or no split required.
        return;
    }

    // Cache the original values.
    auto* const left = std::addressof(*it);
    const size_t orig_size = left->size;

    // Adjust the left map.
    const size_t left_size = offset - left->vaddr;
    left->size = left_size;

    // Create the new right map.
    auto* const right = new SeparateHeapMap{
        .vaddr = left->vaddr + left_size,
        .paddr = left->paddr + left_size,
        .size = orig_size - left_size,
        .tick = left->tick,
        .perm = left->perm,
        .is_resident = left->is_resident,
    };

    // Insert the new right map.
    m_map_count++;
    if (ProtectTime::Enabled()) [[unlikely]] {
        ProtectTime::Faults().splits.fetch_add(1, std::memory_order_relaxed);
    }
    m_mappings.insert(*right);

    // If resident, also insert into resident map.
    if (right->is_resident) {
        m_resident_map_count++;
        m_resident_mappings.insert(*right);
    }
}

HeapTracker::AddrTree::iterator HeapTracker::GetNearestHeapMapLocked(VAddr offset) {
    const SeparateHeapMap key{
        .vaddr = offset,
    };

    return m_mappings.find(key);
}

} // namespace Common
