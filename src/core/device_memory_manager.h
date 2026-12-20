// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <source_location>
#include <vector>
#include <span>

#include <sys/mman.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/range_mutex.h"
#include "common/scratch_buffer.h"
#include "common/thread_worker.h"
#include "common/sparse_large_vector.h"

namespace Core {

/// DUFOLIUM_TEST_DEVICE_CACHED_PAGES_LAZY (default on, memory leftovers MMB-1, flat = win; =0
/// turns it off): make the device cached-page
/// counter table (16 MiB for the GPU's 36-bit device space) from untouched anonymous pages
/// instead of zero-filling it, so only counter pages that are written hold RAM.
inline bool DeviceCachedPagesLazy() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_DEVICE_CACHED_PAGES_LAZY");
        const bool result = value == nullptr || value[0] != '0';
        LOG_INFO(HW_Memory,
                 "Device cached pages lazy: {} (DUFOLIUM_TEST_DEVICE_CACHED_PAGES_LAZY={})",
                 result ? (value == nullptr ? "on (default)" : "on") : "off (=0)",
                 value != nullptr ? value : "unset");
        return result;
    }();
    return on;
}


/// Device reads that hit unmapped pages (they return zeros); reported by the Nx2 GPU profiler.
inline std::atomic<u64> g_unmapped_device_reads{};
inline std::atomic<u64> g_unmapped_device_read_bytes{};

constexpr size_t DEVICE_PAGEBITS = 12ULL;
constexpr size_t DEVICE_PAGESIZE = 1ULL << DEVICE_PAGEBITS;
constexpr size_t DEVICE_PAGEMASK = DEVICE_PAGESIZE - 1ULL;

class DeviceMemory;

namespace Memory {
class Memory;
}

template <typename DTraits>
struct DeviceMemoryManagerAllocator;

struct Asid {
    size_t id;
};

template <typename Traits>
class DeviceMemoryManager {
    using DeviceInterface = typename Traits::DeviceInterface;
    using DeviceMethods = typename Traits::DeviceMethods;

public:
    DeviceMemoryManager(const DeviceMemory& device_memory);
    ~DeviceMemoryManager();

    static constexpr bool HAS_FLUSH_INVALIDATION = true;
    static constexpr size_t AS_BITS = Traits::device_virtual_bits;

    void BindInterface(DeviceInterface* device_inter);

    DAddr Allocate(size_t size);
    void AllocateFixed(DAddr start, size_t size);
    void Free(DAddr start, size_t size);

    void Map(DAddr address, VAddr virtual_address, size_t size, Asid asid, bool track = false);

    void Unmap(DAddr address, size_t size);

    void TrackContinuityImpl(DAddr address, VAddr virtual_address, size_t size, Asid asid);
    void TrackContinuity(DAddr address, VAddr virtual_address, size_t size, Asid asid) {
        std::scoped_lock lk(mapping_guard);
        TrackContinuityImpl(address, virtual_address, size, asid);
    }

    /// Changes whenever Map or Unmap ran: host pointers GetPointer returned before are only good
    /// while it stays the same.
    [[nodiscard]] u64 TranslationGeneration() const noexcept {
        return translation_generation.load(std::memory_order_acquire);
    }

    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER: the backing offset (physical address) of a host
    /// pointer GetPointer returned.
    template <typename T>
    [[nodiscard]] PAddr BackingOffset(const T* ptr) const {
        return GetRawPhysicalAddr(ptr);
    }

    // Write / Read
    template <typename T>
    T* GetPointer(DAddr address);

    template <typename T>
    const T* GetPointer(DAddr address) const;

    template <typename Func>
    void ApplyOpOnPAddr(PAddr address, Common::ScratchBuffer<u32>& buffer, Func&& operation) {
        DAddr subbits = DAddr(address & page_mask);
        const u32 base = compressed_device_addr[(address >> page_bits)];
        if ((base >> MULTI_FLAG_BITS) == 0) [[likely]] {
            const DAddr d_address = (DAddr(base) << page_bits) + subbits;
            operation(d_address);
            return;
        }
        InnerGatherDeviceAddresses(buffer, address);
        for (u32 value : buffer) {
            operation((DAddr(value) << page_bits) + subbits);
        }
    }

    /// Whether p points into the emulated physical memory, the only memory with device addresses.
    bool IsPhysicalPointer(const u8* p) const {
        return (GetRawPhysicalAddr(p) >> page_bits) < compressed_device_addr.size();
    }

    template <typename Func>
    void ApplyOpOnPointer(const u8* p, Common::ScratchBuffer<u32>& buffer, Func&& operation) {
        PAddr address = GetRawPhysicalAddr<u8>(p);
        ApplyOpOnPAddr(address, buffer, operation);
    }

    /// The process address space id and guest virtual address a device page was mapped from
    /// (Map's virtual_address), or {0, 0} when unmapped.
    std::pair<size_t, VAddr> GetCPUBackingFromDAddr(DAddr address) {
        const auto [asid, vaddr] = ExtractCPUBacking(address >> page_bits);
        return {asid.id, vaddr + (address & page_mask)};
    }

    PAddr GetPhysicalRawAddressFromDAddr(DAddr address) const {
        PAddr subbits = PAddr(address & page_mask);
        auto paddr = tracked_entries[(address >> page_bits)].compressed_physical_ptr;
        if (paddr == 0) {
            return 0;
        }
        return (PAddr(paddr - 1) << page_bits) + subbits;
    }

    template <typename T>
    void Write(DAddr address, T value);

    template <typename T>
    T Read(DAddr address) const;

    u8* GetSpan(const DAddr src_addr, const std::size_t size);
    const u8* GetSpan(const DAddr src_addr, const std::size_t size) const;

    void ReadBlock(DAddr address, void* dest_pointer, size_t size,
                   std::source_location caller = std::source_location::current());
    void ReadBlockUnsafe(DAddr address, void* dest_pointer, size_t size,
                         std::source_location caller = std::source_location::current());
    void WriteBlock(DAddr address, const void* src_pointer, size_t size);
    void WriteBlockUnsafe(DAddr address, const void* src_pointer, size_t size);

    Asid RegisterProcess(Memory::Memory* memory);
    void UnregisterProcess(Asid id);

    void UpdatePagesCachedCount(DAddr addr, size_t size, s32 delta);

    /// Whether every page of [addr, addr + size) is cached: guest CPU writes to it reach the
    /// rasterizer instead of landing unseen.
    [[nodiscard]] bool IsRangeCached(DAddr addr, size_t size) const;

    /// Protects again the pages of [addr, addr + size) that are still cached: a deferred NCE
    /// write unprotected them before the caches let go of them.
    void ReprotectIfCached(DAddr addr, size_t size);
    /// Log aid: pages of the range whose device mapping points at other host memory than the
    /// guest process maps at their CPU address now (0: all current). Pages with no CPU backing
    /// recorded are skipped. `first` gets the first such device address.
    [[nodiscard]] u64 StaleBackingPages(DAddr addr, size_t size, DAddr* first = nullptr);
    /// DUFOLIUM_TEST_UPLOAD_HOLES (log aid): bytes of the range whose backing page the host
    /// kernel does not hold (never written or punched), so reading them commits fresh zero pages.
    [[nodiscard]] u64 BackingHoleBytes(DAddr addr, size_t size) const;
    /// DUFOLIUM_TEST_UPLOAD_HOLE_SKIP: whether every page of the range is such a hole; stops at
    /// the first page that is not (unbacked device pages count as not a hole).
    [[nodiscard]] bool BackingAllHoles(DAddr addr, size_t size) const;
    /// DUFOLIUM_TEST_HOLE_RUNS_AS_ZERO: ReadBlockUnsafe that writes zeros for backing pages the
    /// host kernel holds none of instead of reading (committing) them; pages outside the backing
    /// take ReadBlockUnsafe. Same bytes. Returns the bytes zero-filled without a read.
    u64 ReadBlockHolesAsZero(DAddr addr, void* dest, size_t size);
    /// The copy of WriteBlock/WriteBlockUnsafe into one backing chunk: a memcpy, or with
    /// DUFOLIUM_TEST_ZERO_WRITES_INTO_HOLES a copy that leaves zeros out of never-held pages.
    void CopyIntoGuest(u8* dst, const void* src, size_t size);
    /// DUFOLIUM_TEST_DEVICE_CACHED_PAGES_LAZY (log aid): bytes of the cached-page counter table
    /// the kernel holds in RAM now, and the table's full size.
    [[nodiscard]] std::pair<u64, u64> CachedPagesResidentBytes() const;

    // New batch API to update multiple ranges with a single lock acquisition.
    void UpdatePagesCachedBatch(std::span<const std::pair<DAddr, size_t>> ranges, s32 delta);

    /// Held by a thread from before it drops the lock it untracked pages under until it has
    /// applied their count changes (RasterizerVulkan::OnCPUWrite). Unmap waits for every holder
    /// after invalidating the range: a change applied once the page has no backing is lost, and
    /// the page would keep its count and never be protected again.
    void BeginDeferredCachedUpdates() {
        deferred_cached_updates.fetch_add(1, std::memory_order_relaxed);
    }
    void EndDeferredCachedUpdates() {
        deferred_cached_updates.fetch_sub(1, std::memory_order_release);
    }

    /// Traps the next guest CPU read of these pages, to learn which GPU writes the CPU reads.
    void ArmReadTraps(DAddr addr, size_t size);

    /// DUFOLIUM_TEST_TEXEL_READ_CENSUS meter: counts the first guest CPU read of these pages.
    void ArmTexelReadCensus(DAddr addr, size_t size);

private:
    struct TranslationEntry {
        DAddr guest_page{};
        u8* host_ptr{};
    };

    /// A thread's last four page translations of one manager. Several threads read through
    /// them (the GPU thread, the fencing thread, service threads): one cache shared by all was
    /// cleared by Map on a service thread between the GPU thread's null check of an entry and
    /// its use, and the GPU thread copied from address 0 (title 1 crashed every few minutes).
    struct TranslationCache {
        const void* owner{};
        u64 generation{};
        std::array<TranslationEntry, 4> slots{};
        u32 cursor{};
    };
    static inline thread_local TranslationCache t_cache{};

    /// This thread's translations, emptied when Map or Unmap ran since they were made.
    TranslationCache& Translations() {
        const u64 current = translation_generation.load(std::memory_order_acquire);
        if (t_cache.owner != this || t_cache.generation != current) {
            t_cache = TranslationCache{.owner = this, .generation = current};
        }
        return t_cache;
    }

    // Internal helper that performs the update assuming the caller already holds the necessary lock.
    void UpdatePagesCachedCountNoLock(DAddr addr, size_t size, s32 delta);

private:
    static constexpr size_t device_virtual_bits = Traits::device_virtual_bits;
    static constexpr size_t device_as_size = 1ULL << device_virtual_bits;
    static constexpr size_t physical_min_bits = 32;
    static constexpr size_t physical_max_bits = 35; // covers the 12 GiB layout plus nx2 graphics server memory
    static constexpr size_t page_bits = 12;
    static constexpr size_t page_size = 1ULL << page_bits;
    static constexpr size_t page_mask = page_size - 1ULL;
    static constexpr u32 physical_address_base = 1U << page_bits;
    static constexpr u32 MULTI_FLAG_BITS = 31;
    static constexpr u32 MULTI_FLAG = 1U << MULTI_FLAG_BITS;
    static constexpr u32 MULTI_MASK = ~MULTI_FLAG;

    template <typename T>
    T* GetPointerFromRaw(PAddr addr) {
        return reinterpret_cast<T*>(physical_base + addr);
    }

    template <typename T>
    const T* GetPointerFromRaw(PAddr addr) const {
        return reinterpret_cast<T*>(physical_base + addr);
    }

    template <typename T>
    PAddr GetRawPhysicalAddr(const T* ptr) const {
        return static_cast<PAddr>(reinterpret_cast<uintptr_t>(ptr) - physical_base);
    }

    void WalkBlock(const DAddr addr, const std::size_t size, auto on_unmapped, auto on_memory,
                   auto increment);

    void CutContinuityAt(size_t page);

    void InnerGatherDeviceAddresses(Common::ScratchBuffer<u32>& buffer, PAddr address);

    std::unique_ptr<DeviceMemoryManagerAllocator<Traits>> impl;

    const uintptr_t physical_base;
    const DeviceMemory* device_memory_ptr;
    DeviceInterface* device_inter;

    struct TrackedEntry {
        VAddr cpu_backing_address;
        u32 continuity_tracker;
        u32 compressed_physical_ptr;
    };
    Common::SparseLargeVector<u32> compressed_device_addr;
    Common::SparseLargeVector<TrackedEntry> tracked_entries;

    // Process memory interfaces

    std::deque<size_t> id_pool;
    std::deque<Memory::Memory*> registered_processes;

    // Memory protection management

    static constexpr size_t guest_max_as_bits = 39;
    static constexpr size_t guest_as_size = 1ULL << guest_max_as_bits;
    static constexpr size_t guest_mask = guest_as_size - 1ULL;
    static constexpr size_t asid_start_bit = guest_max_as_bits;

    std::pair<Asid, VAddr> ExtractCPUBacking(size_t page_index) {
        auto content = tracked_entries[page_index].cpu_backing_address;
        const VAddr address = content & guest_mask;
        const Asid asid{static_cast<size_t>(content >> asid_start_bit)};
        return std::make_pair(asid, address);
    }

    constexpr void InsertCPUBacking(size_t page_index, VAddr address, Asid asid) {
        tracked_entries.GetUnchecked(page_index).cpu_backing_address = address | (asid.id << asid_start_bit);
    }

    std::atomic<u64> translation_generation{1}; ///< Bumped by Map and Unmap
    using CounterType = u8;
    using CounterAtomicType = std::atomic_uint8_t;
    static constexpr size_t subentries = 8 / sizeof(CounterType);
    static constexpr size_t subentries_mask = subentries - 1;
    static constexpr size_t subentries_shift =
        std::countr_zero(sizeof(u64)) - std::countr_zero(sizeof(CounterType));
    class CounterEntry final {
    public:
        CounterEntry() = default;

        CounterAtomicType& Count(std::size_t page) {
            return values[page & subentries_mask];
        }

        const CounterAtomicType& Count(std::size_t page) const {
            return values[page & subentries_mask];
        }

    private:
        std::array<CounterAtomicType, subentries> values{};
    };
    static_assert(sizeof(CounterEntry) == subentries * sizeof(CounterType),
                  "CounterEntry should be 8 bytes!");

    static constexpr size_t num_counter_entries =
        (1ULL << (device_virtual_bits - page_bits)) / subentries;
    using CachedPages = std::array<CounterEntry, num_counter_entries>;
    /// DUFOLIUM_TEST_DEVICE_CACHED_PAGES_LAZY: `mapped` = the table is an anonymous mapping whose
    /// pages the kernel gives as zero on first touch, so untouched counters cost no RAM.
    struct CachedPagesDeleter {
        bool mapped{};
        void operator()(CachedPages* pages) const noexcept {
            if (mapped) {
                munmap(pages, sizeof(CachedPages));
            } else {
                delete pages;
            }
        }
    };
    std::unique_ptr<CachedPages, CachedPagesDeleter> cached_pages;
    Common::RangeMutex counter_guard;
    std::mutex mapping_guard;
    std::atomic<u32> deferred_cached_updates{};


};

} // namespace Core
