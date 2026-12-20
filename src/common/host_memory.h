// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <utility>
#include <vector>

#include <array>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <optional>
#include <utility>
#include "common/common_funcs.h"
#include "common/common_types.h"

namespace Common {

enum class MemoryPermission : u32 {
    Read = 1 << 0,
    Write = 1 << 1,
    ReadWrite = Read | Write,
    Execute = 1 << 2,
};
DECLARE_ENUM_FLAG_OPERATORS(MemoryPermission)

/// HostMemory::Protect calls since start, and the bytes they changed.
inline std::atomic<u64> g_protect_calls{0};
inline std::atomic<u64> g_protect_bytes{0};

struct ProcessMappings {
    u64 count{}; ///< Lines of /proc/self/maps (0 where it can't be read)
    u64 limit{}; ///< vm.max_map_count (0 where it can't be read)
};

/// The process's memory mappings and the kernel's limit on them (Linux and Android).
[[nodiscard]] ProcessMappings ReadProcessMappings();

/// Who asked HostMemory::Protect to change protections (DUFOLIUM_MAPS_CENSUS meter).
enum class MapCaller : u8 {
    Other,
    RegionProtect,    ///< Memory::ProtectRegion
    RegionDebug,      ///< MarkRegionDebug
    RegionCached,     ///< RasterizerMarkRegionCached (GPU write tracking)
    NceReadTrap,      ///< HandleNceRead
    NceReadReprotect, ///< ReprotectNceReads
    ReadTrapArm,      ///< RasterizerArmReadTraps
    ReadTrapProtect,  ///< ProtectArmedPages
    ReadTrapDisarm,   ///< DisarmReadTraps
    NceWriteDefer,    ///< DeferNceWrite
    CodeMemory,       ///< KProcess code and patch protections
    TexelCensus,      ///< Texel read census meter (Memory)
    Count,
};

/// DUFOLIUM_MAPS_CENSUS=1: a meter (off by default) counting mapping changes by caller and, once a
/// minute, logging the process's mappings by kind, protection and size.
[[nodiscard]] inline bool MapsCensusEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_MAPS_CENSUS");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

/// Counts since start, read by LogMapsCensus (which logs the change since its previous line).
struct MapsCensusCounters {
    std::atomic<u64> map_calls{};
    std::atomic<u64> unmap_calls{};
    std::atomic<u64> map_separate_heap{};
    std::atomic<u64> sys_mmap{};
    std::atomic<u64> sys_mprotect{};
    std::array<std::atomic<u64>, static_cast<size_t>(MapCaller::Count)> protect{};
    // Separate heap (HeapTracker): resident maps now, its limit, and evictions since start.
    std::atomic<s64> heap_resident{};
    std::atomic<s64> heap_maps{};
    std::atomic<s64> heap_limit{};
    std::atomic<u64> heap_rebuilds{};
    std::atomic<u64> heap_evictions{};
    // Pages of dropped GPU-written images kept write-protected (texture cache), and the runs
    // they form, published by the texture cache once a minute.
    std::atomic<u64> stale_pages{};
    std::atomic<u64> stale_runs{};
    // Guest physical memory handed to MapPhysicalMemory (KMemoryManager::AllocateForProcess):
    // calls, pages, the blocks they came in, blocks of one page, and blocks that start where the
    // block before (in this call or the last one) ended. Each block that does not continue the
    // one before it is a new backing offset, so the mapping cannot merge with its neighbour.
    std::atomic<u64> phys_alloc_calls{};
    std::atomic<u64> phys_alloc_pages{};
    std::atomic<u64> phys_alloc_blocks{};
    std::atomic<u64> phys_alloc_single_page_blocks{};
    std::atomic<u64> phys_alloc_continuing_blocks{};
    // DUFOLIUM_TEST_PHYS_JOIN: allocations taken right after the previous one, taken as one
    // contiguous range elsewhere, and left to the usual path.
    std::atomic<u64> phys_join_after{};
    std::atomic<u64> phys_join_whole{};
    std::atomic<u64> phys_join_usual{};
};
inline MapsCensusCounters g_maps_census;

/// Reads /proc/self/maps and logs the mappings by kind, protection and size class, plus the
/// counters since the previous call. Runs on the calling thread (a few ms at 60k mappings).
void LogMapsCensus();

/**
 * A low level linear memory buffer, which supports multiple mappings
 * Its purpose is to rebuild a given sparse memory layout, including mirrors.
 */
class HostMemory;
void LogGuestBackingSwap();

class HostMemory {
public:
    explicit HostMemory(size_t backing_size_, size_t virtual_size_);
    ~HostMemory();

    /**
     * Copy constructors. They shall return a copy of the buffer without the mappings.
     * TODO: Implement them with COW if needed.
     */
    HostMemory(const HostMemory& other) = delete;
    HostMemory& operator=(const HostMemory& other) = delete;

    /**
     * Move constructors. They will move the buffer and the mappings to the new object.
     */
    HostMemory(HostMemory&& other) noexcept;
    HostMemory& operator=(HostMemory&& other) noexcept;

    void Map(size_t virtual_offset, size_t host_offset, size_t length, MemoryPermission perms,
             bool separate_heap);

    void Unmap(size_t virtual_offset, size_t length, bool separate_heap);

    void Protect(size_t virtual_offset, size_t length, MemoryPermission perms,
                 MapCaller caller = MapCaller::Other);

    /// DUFOLIUM_PERF_PROTECT_SURVIVE=1 (a test): a Protect that failed for want of mappings
    /// returns instead of stopping the process.
    [[nodiscard]] static bool ProtectSurviveEnabled();
    /// Whether a Protect on this thread failed that way since the last call; clears it.
    [[nodiscard]] static bool TakeProtectFailure();

    void EnableDirectMappedAddress();

    /// Clears guest memory being handed out. Memory still zero since it was created (or since its
    /// last full clear) is skipped: clearing it only made the host give every page real memory.
    void ClearBackingRegion(size_t physical_offset, size_t length, u32 fill_value);

    /// Pages the kernel hands out (cleared or not).
    void MarkUsed(size_t physical_offset, size_t length);

    /// Pages given back to the kernel: their contents are no longer known to be zero.
    void MarkDirty(size_t physical_offset, size_t length);
    /// Releases whole free granules back to the kernel without touching partial granules.
    void DecommitBackingRegion(size_t physical_offset, size_t length);
    /// Returns and resets bytes reclaimed by hole punching since the previous call.
    [[nodiscard]] u64 ConsumePunchedBytes();
    /// DUFOLIUM_TEST_UPLOAD_HOLES: bytes of [physical_offset, +length) the kernel holds no page
    /// for (never written or punched; they read as zero, and a read through a mapping commits
    /// them). 0 when the backing has no file.
    [[nodiscard]] u64 HoleBytes(size_t physical_offset, size_t length) const;
    /// Whether the kernel holds no page in [physical_offset, +length): one SEEK_DATA.
    [[nodiscard]] bool IsAllHole(size_t physical_offset, size_t length) const;
    /// DUFOLIUM_TEST_HOLE_RUNS_AS_ZERO: copies [physical_offset, +length) of the backing to dest,
    /// writing zeros for the pages the kernel holds no page for instead of reading them (a read
    /// would commit a fresh zero page). Returns the bytes zero-filled that way.
    u64 CopyHolesAsZero(size_t physical_offset, u8* dest, size_t length) const;
    /// DUFOLIUM_TEST_ZERO_WRITES_INTO_HOLES: writes src to [physical_offset, +length) of the
    /// backing, leaving out zero bytes that land on pages the kernel holds none of (they read as
    /// zero already; writing would commit them). Same bytes. Returns the bytes left out.
    u64 CopyIntoSkippingZeroHoles(size_t physical_offset, const u8* src, size_t length) const;

    /// A new kernel on this memory: everything a previous one used may hold data.
    void ForgetContents();

    [[nodiscard]] u8* BackingBasePointer() noexcept {
        return backing_base;
    }
    [[nodiscard]] const u8* BackingBasePointer() const noexcept {
        return backing_base;
    }
    [[nodiscard]] size_t BackingSize() const noexcept {
        return backing_size;
    }

    [[nodiscard]] u8* VirtualBasePointer() noexcept {
        return virtual_base;
    }
    [[nodiscard]] const u8* VirtualBasePointer() const noexcept {
        return virtual_base;
    }

    /// Host address where guest virtual offset `virtual_offset` is mapped, as Map places it
    /// (with a direct-mapped guest the guest address is the host address, not virtual_base + it).
    [[nodiscard]] const u8* GuestViewPointer(size_t virtual_offset) const noexcept;

    [[nodiscard]] size_t VirtualSize() const noexcept {
        return virtual_size;
    }

    bool IsInVirtualRange(void* address) const noexcept {
        return address >= virtual_base && address < virtual_base + virtual_size;
    }

private:
    void Swap(HostMemory& other) noexcept;

    friend class HostMemoryTestAccess;
    friend void LogGuestBackingSwap();
    struct AllocationTestControl {
        size_t backing_size;
        size_t virtual_size;
        bool fail_fastmem;
        bool fail_fallback;
        size_t fastmem_attempts{};
        size_t fallback_attempts{};
    };
    static thread_local AllocationTestControl* allocation_test_control;

    size_t backing_size{};
    size_t virtual_size{};

    // Low level handler for the platform dependent memory routines
    class Impl;
    std::unique_ptr<Impl> impl;
    u8* backing_base{};
    u8* virtual_base{};
    size_t virtual_base_offset{};

    static constexpr size_t GranuleShift = 16; ///< 64 KiB of backing per state byte
    static constexpr u8 GranuleUsed = 1 << 0;   ///< Handed out at least once
    static constexpr u8 GranuleDirty = 1 << 1;  ///< May hold non-zero data
    std::unique_ptr<std::atomic<u8>[]> granules;
    size_t num_granules{};
    std::atomic<u64> punched_bytes{};
    // Windows requires it for kernels whom lack proper support for some functions!
    bool fallback_buffer{false};
};

/// DUFOLIUM_TEST_HOLE_RUNS_AS_ZERO=1 (unset or 0 = off; read once): texture and buffer uploads of
/// 64 KiB and up read guest pages the host holds no page for as zeros (no read, so no page is
/// committed), page run by page run, in place of a plain read.
[[nodiscard]] bool HoleRunsAsZero();

/// DUFOLIUM_TEST_HOLE_RUNS_AS_ZERO: counts one upload read (texture or buffer) and logs the sums
/// every 10 s. Thread safe.
void NoteHoleRunsRead(bool texture, u64 bytes, u64 zeroed, u64 ns);

/// DUFOLIUM_TEST_ZERO_WRITES_INTO_HOLES=1 (unset or 0 = off; read once): the emulator's own writes
/// of 4 KiB and up into guest memory (GPU downloads, write-backs, DMA) leave out zero bytes that
/// land on pages the host holds none of, so writing zeros commits no page.
[[nodiscard]] bool ZeroWritesIntoHoles();

/// DUFOLIUM_TEST_ZERO_WRITES_INTO_HOLES: counts one write and logs the sums every 10 s.
void NoteZeroWritesIntoHoles(u64 bytes, u64 skipped, u64 ns);

/// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q10: logs the guest memory file's holes, bytes in RAM and
/// bytes in swap. Slow (a full mincore and SEEK_HOLE walk): call off the GPU and CPU threads.
void LogGuestBackingSwap();

} // namespace Common
