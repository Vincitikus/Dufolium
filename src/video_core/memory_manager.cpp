// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <mutex>
#include <cstdlib>
#include <string_view>

#include <sys/mman.h>

#include "common/nx2_our_writes.h"
#include "common/hot_switch.h"
#include "common/thread_slots.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging.h"
#include "core/core.h"
#include "core/hle/kernel/k_page_table.h"
#include "core/hle/kernel/k_process.h"
#include "memory_manager.h"
#include "video_core/guest_memory.h"
#include "video_core/nx2.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/nx2_perf.h"
#include "video_core/host1x/host1x.h"
#include "video_core/invalidation_accumulator.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_crumbs.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"
#include "video_core/texture_cache/util.h"

namespace Tegra {
namespace {
/// DUFOLIUM_TEST_REMAP_NOTIFY: a GMMU map over pages that are already mapped, to another device
/// address, changes no entry type, so the caches were not told and images and buffers found by
/// GPU address stay tied to the old pages. =1 counts and logs such remaps; =2 also tells the
/// caches (ModifyGPUMemory), as for an entry type change. Unset or 0: off.
int RemapNotifyMode() {
    static const int mode = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_REMAP_NOTIFY");
        const int parsed = value != nullptr ? std::atoi(value) : 0;
        const int clamped = parsed < 0 ? 0 : (parsed > 2 ? 2 : parsed);
        LOG_INFO(HW_GPU, "GPU remap notify: {}",
                 clamped == 2   ? "on, caches told (DUFOLIUM_TEST_REMAP_NOTIFY=2)"
                 : clamped == 1 ? "log only (DUFOLIUM_TEST_REMAP_NOTIFY=1)"
                                : "off (default)");
        return clamped;
    }();
    return mode;
}

/// One line per map call that moved mapped pages to another device address (at most 32 per
/// 10 s), and a 10 s total.
void NoteRemap(GPUVAddr gpu_addr, u64 size, GPUVAddr first_gpu, DAddr old_dev, DAddr new_dev,
               u64 pages, u64 page_size, bool big) {
    static std::mutex log_mutex;
    static std::chrono::steady_clock::time_point window{};
    static u64 lines{}, calls{}, total_pages{}, total_bytes{};
    std::scoped_lock lock{log_mutex};
    const auto now = std::chrono::steady_clock::now();
    if (now - window >= std::chrono::seconds{10}) {
        if (calls != 0) {
            LOG_INFO(HW_GPU,
                     "GPU remaps in the last window (10 s or more): {} map calls moved {} mapped pages ({} MiB) to "
                     "another device address; caches told: {}",
                     calls, total_pages, total_bytes >> 20,
                     RemapNotifyMode() == 2 ? "yes" : "no");
        }
        window = now;
        lines = calls = total_pages = total_bytes = 0;
    }
    ++calls;
    total_pages += pages;
    total_bytes += pages * page_size;
    if (lines < 32) {
        ++lines;
        LOG_INFO(HW_GPU,
                 "GPU remap: map {:#x}+{:#x} ({} pages) moved {} mapped pages to another device "
                 "address, first {:#x}: {:#x} -> {:#x}",
                 gpu_addr, size, big ? "big" : "small", pages, first_gpu, old_dev, new_dev);
    }
}
} // namespace

bool MemoryManager::IsShuttingDown() const {
    return system.IsShuttingDown();
}

using Tegra::Memory::GuestMemoryFlags;

std::atomic<size_t> MemoryManager::unique_identifier_generator{};

MemoryManager::MemoryManager(Core::System& system_, MaxwellDeviceMemoryManager& memory_, u64 address_space_bits_, GPUVAddr split_address_, u64 big_page_bits_, u64 page_bits_)
    : system{system_}, memory{memory_}, address_space_bits{address_space_bits_}
    , split_address{split_address_}, page_bits{page_bits_}, big_page_bits{big_page_bits_}
    , entries{}, big_entries{}
    , page_table{address_space_bits, address_space_bits + page_bits - 38, page_bits != big_page_bits ? page_bits : 0}
    , kind_map{PTEKind::INVALID}, unique_identifier{unique_identifier_generator.fetch_add(1, std::memory_order_acq_rel)}
    , accumulator{}
{
    address_space_size = 1ULL << address_space_bits;
    page_size = 1ULL << page_bits;
    page_mask = page_size - 1ULL;
    big_page_size = 1ULL << big_page_bits;
    big_page_mask = big_page_size - 1ULL;
    const u64 page_table_bits = address_space_bits - page_bits;
    const u64 big_page_table_bits = address_space_bits - big_page_bits;
    const u64 page_table_size = 1ULL << page_table_bits;
    const u64 big_page_table_size = 1ULL << big_page_table_bits;
    page_table_mask = page_table_size - 1;
    big_page_table_mask = big_page_table_size - 1;

    big_page_table_dev.ResizeAndClear(big_page_table_size);
    // DUFOLIUM_TEST_GPU_TABLE_LAZY=1: read per address space (after the env file is applied).
    const char* const lazy_env = std::getenv("DUFOLIUM_TEST_GPU_TABLE_LAZY");
    lazy_page_types = lazy_env != nullptr && std::string_view{lazy_env} == "1";
    big_entries.Resize(big_page_table_size / 32, lazy_page_types);
    big_page_continuous.resize(big_page_table_size / continuous_bits, 0);
    entries.Resize(page_table_size / 32, lazy_page_types);
    LOG_INFO(HW_GPU,
             "GPU page-type table lazy: {} (DUFOLIUM_TEST_GPU_TABLE_LAZY), address space {}: "
             "{:.1f} MiB small + {:.1f} MiB big page words",
             lazy_page_types ? "on" : "off", unique_identifier,
             static_cast<double>(entries.Bytes()) / (1024.0 * 1024.0),
             static_cast<double>(big_entries.Bytes()) / (1024.0 * 1024.0));
}

MemoryManager::PageTypeWords::~PageTypeWords() {
    if (mapped != nullptr) {
        munmap(mapped, mapped_bytes);
    }
}

void MemoryManager::PageTypeWords::Resize(std::size_t count_, bool lazy_) {
    count = count_;
    lazy = false;
    if (lazy_) {
        mapped_bytes = Common::AlignUp(count * sizeof(u64), Common::HostPageSize);
        void* const base = mmap(nullptr, mapped_bytes, PROT_READ | PROT_WRITE,
                                MAP_ANONYMOUS | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
        if (base != MAP_FAILED) {
            mapped = static_cast<u64*>(base);
            touched = std::vector<std::atomic<u64>>((mapped_bytes / Common::HostPageSize + 63) / 64);
            lazy = true;
            return;
        }
        LOG_ERROR(HW_GPU, "GPU page-type table lazy: mmap of {} bytes failed, dense instead",
                  mapped_bytes);
        mapped_bytes = 0;
    }
    dense.resize(count, 0);
}

/// Counter: written host pages of the lazy page-type words, at the first and every 64th.
void MemoryManager::NoteLazyCommit() {
    const std::size_t pages =
        (entries.TouchedBytes() + big_entries.TouchedBytes()) / Common::HostPageSize;
    if (pages == 1 || pages % 64 == 0) {
        LOG_INFO(HW_GPU,
                 "GPU page-type table lazy: address space {} written {} KiB of {:.1f} MiB",
                 unique_identifier, pages * Common::HostPageSize / 1024,
                 static_cast<double>(entries.Bytes() + big_entries.Bytes()) / (1024.0 * 1024.0));
    }
}

MemoryManager::MemoryManager(Core::System& system_, u64 address_space_bits_, GPUVAddr split_address_, u64 big_page_bits_, u64 page_bits_)
    : MemoryManager(system_, system_.Host1x().MemoryManager(), address_space_bits_, split_address_, big_page_bits_, page_bits_)
{}

void MemoryManager::SetNativeSyncpointShim(GPUVAddr address) {
    native_syncpoint_shim.store(address, std::memory_order_release);
}

MemoryManager::~MemoryManager() = default;

MemoryManager::EntryType MemoryManager::GetEntry(size_t position, bool is_big_page) const {
    if (is_big_page) {
        position = position >> big_page_bits;
        const u64 entry_mask = big_entries.Get(position / 32);
        const size_t sub_index = position % 32;
        return static_cast<EntryType>((entry_mask >> (2 * sub_index)) & 0x03ULL);
    } else {
        position = position >> page_bits;
        const u64 entry_mask = entries.Get(position / 32);
        const size_t sub_index = position % 32;
        return static_cast<EntryType>((entry_mask >> (2 * sub_index)) & 0x03ULL);
    }
}

void MemoryManager::SetEntry(size_t position, MemoryManager::EntryType entry, bool is_big_page) {
    if (is_big_page) {
        position = position >> big_page_bits;
        const u64 entry_mask = big_entries.Get(position / 32);
        const size_t sub_index = position % 32;
        const u64 value =
            (~(3ULL << sub_index * 2) & entry_mask) | (static_cast<u64>(entry) << sub_index * 2);
        // Lazy: an unchanged word is not written, so freeing a free range commits no page.
        if ((!lazy_page_types || value != entry_mask) && big_entries.Set(position / 32, value)) {
            NoteLazyCommit();
        }
    } else {
        position = position >> page_bits;
        const u64 entry_mask = entries.Get(position / 32);
        const size_t sub_index = position % 32;
        const u64 value =
            (~(3ULL << sub_index * 2) & entry_mask) | (static_cast<u64>(entry) << sub_index * 2);
        if ((!lazy_page_types || value != entry_mask) && entries.Set(position / 32, value)) {
            NoteLazyCommit();
        }
    }
}

PTEKind MemoryManager::GetPageKind(GPUVAddr gpu_addr) const {
    std::unique_lock<std::mutex> lock(guard);
    return kind_map.GetValueAt(gpu_addr);
}

inline bool MemoryManager::IsBigPageContinuous(size_t big_page_index) const {
    const u64 entry_mask = big_page_continuous[big_page_index / continuous_bits];
    const size_t sub_index = big_page_index % continuous_bits;
    return ((entry_mask >> sub_index) & 0x1ULL) != 0;
}

inline void MemoryManager::SetBigPageContinuous(size_t big_page_index, bool value) {
    const u64 continuous_mask = big_page_continuous[big_page_index / continuous_bits];
    const size_t sub_index = big_page_index % continuous_bits;
    big_page_continuous[big_page_index / continuous_bits] =
        (~(1ULL << sub_index) & continuous_mask) | (value ? 1ULL << sub_index : 0);
}

/// Maps, reserves, or frees small pages in [gpu_addr, +size). A range that does not lie
/// entirely in the address space is left unchanged.
GPUVAddr MemoryManager::PageTableOp(GPUVAddr gpu_addr, [[maybe_unused]] DAddr dev_addr, size_t size, PTEKind kind, MemoryManager::EntryType entry_type) {
    if (size != 0 && (!IsWithinGPUAddressRange(gpu_addr) || size > address_space_size - gpu_addr)) {
        LOG_ERROR(HW_GPU, "GPU mapping {:#x}+{:#x} is outside the {:#x}-byte address space",
                  gpu_addr, size, address_space_size);
        return gpu_addr;
    }
    [[maybe_unused]] u64 remaining_size{size};
    if (entry_type == EntryType::Mapped) {
        page_table.ReserveRange(gpu_addr, size);
    }
    // The caches hear about each run of pages whose entry changed in one call, not page by page
    // (a 1.45 GB Switch 2 region made ~370,000 texture cache scans).
    GPUVAddr modified_start{};
    u64 modified_size{};
    const auto flush_modified = [&] {
        if (modified_size != 0) {
            rasterizer->ModifyGPUMemory(unique_identifier, modified_start, modified_size);
            modified_size = 0;
        }
    };
    const int remap_mode = entry_type == EntryType::Mapped ? RemapNotifyMode() : 0;
    u64 remap_pages{};
    GPUVAddr remap_first{};
    DAddr remap_old{};
    for (u64 offset{}; offset < size; offset += page_size) {
        const GPUVAddr current_gpu_addr = gpu_addr + offset;
        [[maybe_unused]] const auto current_entry_type = GetEntry(current_gpu_addr, false);
        SetEntry(current_gpu_addr, entry_type, false);
        bool remapped = false;
        if (remap_mode != 0 && current_entry_type == EntryType::Mapped) [[unlikely]] {
            const u32 old_value = page_table[PageEntryIndex(current_gpu_addr, false)];
            const u32 new_value = static_cast<u32>((dev_addr + offset) >> cpu_page_bits);
            if (old_value != new_value) {
                if (remap_pages++ == 0) {
                    remap_first = current_gpu_addr;
                    remap_old = static_cast<DAddr>(old_value) << cpu_page_bits;
                }
                remapped = remap_mode == 2;
            }
        }
        if (current_entry_type != entry_type || remapped) {
            if (modified_size == 0) {
                modified_start = current_gpu_addr;
            }
            modified_size += page_size;
        } else {
            flush_modified();
        }
        if (entry_type == EntryType::Mapped) {
            const DAddr current_dev_addr = dev_addr + offset;
            const auto index = PageEntryIndex(current_gpu_addr, false);
            const u32 sub_value = static_cast<u32>(current_dev_addr >> cpu_page_bits);
            page_table[index] = sub_value;
        }
        remaining_size -= page_size;
    }
    flush_modified();
    if (remap_pages != 0) [[unlikely]] {
        NoteRemap(gpu_addr, size, remap_first, remap_old,
                  dev_addr + (remap_first - gpu_addr), remap_pages, page_size, false);
    }
    {
        std::unique_lock<std::mutex> lock(guard);
        kind_map.Map(gpu_addr, gpu_addr + size, kind);
    }
    UpdateContinuousRuns(gpu_addr, size);
    map_serial.fetch_add(1, std::memory_order_release);
    return gpu_addr;
}

/// Maps, reserves, or frees big pages in [gpu_addr, +size). A range that does not lie
/// entirely in the address space is left unchanged.
GPUVAddr MemoryManager::BigPageTableOp(GPUVAddr gpu_addr, [[maybe_unused]] DAddr dev_addr, size_t size, PTEKind kind, MemoryManager::EntryType entry_type) {
    if (size != 0 && (!IsWithinGPUAddressRange(gpu_addr) || size > address_space_size - gpu_addr)) {
        LOG_ERROR(HW_GPU, "GPU mapping {:#x}+{:#x} is outside the {:#x}-byte address space",
                  gpu_addr, size, address_space_size);
        return gpu_addr;
    }
    [[maybe_unused]] u64 remaining_size{size};
    GPUVAddr modified_start{};
    u64 modified_size{};
    const auto flush_modified = [&] {
        if (modified_size != 0) {
            rasterizer->ModifyGPUMemory(unique_identifier, modified_start, modified_size);
            modified_size = 0;
        }
    };
    const int remap_mode = entry_type == EntryType::Mapped ? RemapNotifyMode() : 0;
    u64 remap_pages{};
    GPUVAddr remap_first{};
    DAddr remap_old{};
    for (u64 offset{}; offset < size; offset += big_page_size) {
        const GPUVAddr current_gpu_addr = gpu_addr + offset;
        [[maybe_unused]] const auto current_entry_type = GetEntry(current_gpu_addr, true);
        SetEntry(current_gpu_addr, entry_type, true);
        bool remapped = false;
        if (remap_mode != 0 && current_entry_type == EntryType::Mapped) [[unlikely]] {
            const u32 old_value = big_page_table_dev[PageEntryIndex(current_gpu_addr, true)];
            const u32 new_value = static_cast<u32>((dev_addr + offset) >> cpu_page_bits);
            if (old_value != new_value) {
                if (remap_pages++ == 0) {
                    remap_first = current_gpu_addr;
                    remap_old = static_cast<DAddr>(old_value) << cpu_page_bits;
                }
                remapped = remap_mode == 2;
            }
        }
        if (current_entry_type != entry_type || remapped) {
            if (modified_size == 0) {
                modified_start = current_gpu_addr;
            }
            modified_size += big_page_size;
        } else {
            flush_modified();
        }
        if (entry_type == EntryType::Mapped) {
            const DAddr current_dev_addr = dev_addr + offset;
            const auto index = PageEntryIndex(current_gpu_addr, true);
            const u32 sub_value = static_cast<u32>(current_dev_addr >> cpu_page_bits);
            big_page_table_dev.Set(index, sub_value);
            const bool is_continuous = ([&] {
                uintptr_t base_ptr{
                    reinterpret_cast<uintptr_t>(memory.GetPointer<u8>(current_dev_addr))};
                if (base_ptr == 0) {
                    return false;
                }
                for (DAddr start_cpu = current_dev_addr + page_size;
                     start_cpu < current_dev_addr + big_page_size; start_cpu += page_size) {
                    base_ptr += page_size;
                    auto next_ptr = reinterpret_cast<uintptr_t>(memory.GetPointer<u8>(start_cpu));
                    if (next_ptr == 0 || base_ptr != next_ptr) {
                        return false;
                    }
                }
                return true;
            })();
            SetBigPageContinuous(index, is_continuous);
        }
        remaining_size -= big_page_size;
    }
    flush_modified();
    if (remap_pages != 0) [[unlikely]] {
        NoteRemap(gpu_addr, size, remap_first, remap_old,
                  dev_addr + (remap_first - gpu_addr), remap_pages, big_page_size, true);
    }
    {
        std::unique_lock<std::mutex> lock(guard);
        kind_map.Map(gpu_addr, gpu_addr + size, kind);
    }
    UpdateContinuousRuns(gpu_addr, size);
    map_serial.fetch_add(1, std::memory_order_release);
    return gpu_addr;
}

void MemoryManager::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
}

GPUVAddr MemoryManager::Map(GPUVAddr gpu_addr, DAddr dev_addr, std::size_t size, PTEKind kind, bool is_big_pages) {
    if (is_big_pages)
        return BigPageTableOp(gpu_addr, dev_addr, size, kind, EntryType::Mapped);
    return PageTableOp(gpu_addr, dev_addr, size, kind, EntryType::Mapped);
}

GPUVAddr MemoryManager::MapSparse(GPUVAddr gpu_addr, std::size_t size, bool is_big_pages) {
    if (is_big_pages)
        return BigPageTableOp(gpu_addr, 0, size, PTEKind::INVALID, EntryType::Reserved);
    return PageTableOp(gpu_addr, 0, size, PTEKind::INVALID, EntryType::Reserved);
}

void MemoryManager::Unmap(GPUVAddr gpu_addr, std::size_t size) {
    if (size == 0) {
        return;
    }
    GetSubmappedRangeImpl<false>(gpu_addr, size, page_stash);

    for (const auto& [map_addr, map_size] : page_stash) {
        rasterizer->UnmapMemory(map_addr, map_size);
    }
    page_stash.clear();

    BigPageTableOp(gpu_addr, 0, size, PTEKind::INVALID, EntryType::Free);
    PageTableOp(gpu_addr, 0, size, PTEKind::INVALID, EntryType::Free);
}

std::optional<DAddr> MemoryManager::GpuToCpuAddress(GPUVAddr gpu_addr) const {
    if (!IsWithinGPUAddressRange(gpu_addr)) [[unlikely]] {
        return std::nullopt;
    }
    DAddr dev_addr;
    if (GetEntry(gpu_addr, true) != EntryType::Mapped) [[unlikely]] {
        if (GetEntry(gpu_addr, false) != EntryType::Mapped)
            return std::nullopt;
        dev_addr = (DAddr(page_table[PageEntryIndex(gpu_addr, false)]) << cpu_page_bits) +
                   (gpu_addr & page_mask);
    } else {
        dev_addr = (DAddr(big_page_table_dev[PageEntryIndex(gpu_addr, true)]) << cpu_page_bits) +
                   (gpu_addr & big_page_mask);
    }
    if ((dev_addr >> MaxwellDeviceMemoryManager::AS_BITS) != 0) {
        LOG_ERROR(HW_GPU, "GPU address {:#x} maps outside the device space, to {:#x}", gpu_addr,
                  dev_addr);
        return std::nullopt;
    }
    return dev_addr;
}

std::optional<DAddr> MemoryManager::GpuToCpuAddress(GPUVAddr addr, std::size_t size) const {
    size_t page_index{addr >> page_bits};
    const size_t page_last{(addr + size + page_size - 1) >> page_bits};
    while (page_index < page_last) {
        const auto page_addr{GpuToCpuAddress(page_index << page_bits)};
        if (page_addr) {
            return page_addr;
        }
        ++page_index;
    }
    return std::nullopt;
}

template <typename T>
T MemoryManager::Read(GPUVAddr addr) const {
    if constexpr (sizeof(T) == sizeof(u32)) {
        const auto shim = native_syncpoint_shim.load(std::memory_order_acquire);
        if (shim && addr >= shim && addr - shim < NumShimSyncpoints * sizeof(u32) &&
            Common::IsAligned(addr - shim, sizeof(u32))) {
            return static_cast<T>(system.Host1x().GetSyncpointManager().GetGuestSyncpointValue(
                static_cast<u32>((addr - shim) / sizeof(u32))));
        }
    }

    if (auto page_pointer{GetPointer(addr)}; page_pointer) {
        // NOTE: Avoid adding any extra logic to this fast-path block
        T value;
        std::memcpy(&value, page_pointer, sizeof(T));
        return value;
    }

    static std::atomic<u32> reported{};
    if (reported.fetch_add(1) < 16) {
        LOG_ERROR(HW_GPU, "Read{} of unmapped GPU address {:#x}", sizeof(T) * 8, addr);
    }

    return {};
}

template <typename T>
void MemoryManager::Write(GPUVAddr addr, T data) {
    // Log only (DUFOLIUM_PERF_WAIT_REASONS): a write that latches no waiting channel. The range
    // is taken as contiguous from its first byte, which is enough for a count.
    if (Tegra::Nx2SemaphoreWaiters::Get().WatchingWrites()) [[unlikely]] {
        if (const auto address = GpuToCpuAddress(addr)) {
            Tegra::Nx2SemaphoreWaiters::Get().NoteRangeWrite(
                *address, sizeof(T), VideoCommon::Nx2WaitReasons::WordWriter::OtherGpuSide);
        }
    }
    // A download for a guest read not yet in guest memory would land over this write later.
    if (VideoCore::g_read_downloads.load(std::memory_order_relaxed) != 0) {
        if (const auto address = GpuToCpuAddress(addr);
            address && rasterizer != nullptr &&
            VideoCore::ReadDownloadsMayCover(*address, sizeof(T))) {
            if (VideoCore::ReadCheckWrites::Enabled()) {
                VideoCore::ReadCheckWrites::Note(*address, sizeof(T),
                                                 "MemoryManager::Write (a semaphore or report)");
            }
            rasterizer->FinishRead(*address, sizeof(T));
        }
    }
    if (auto page_pointer{GetPointer(addr)}; page_pointer) {
        // NOTE: Avoid adding any extra logic to this fast-path block
        std::memcpy(page_pointer, &data, sizeof(T));
        return;
    }
    // A Switch 2 sparse block nobody wrote yet gets its memory now.
    Tegra::Nx2BackSparseWrite(addr, sizeof(T), &data);
    if (auto page_pointer{GetPointer(addr)}; page_pointer) {
        std::memcpy(page_pointer, &data, sizeof(T));
        return;
    }

    ASSERT(false);
}

template u8 MemoryManager::Read<u8>(GPUVAddr addr) const;
template u16 MemoryManager::Read<u16>(GPUVAddr addr) const;
template u32 MemoryManager::Read<u32>(GPUVAddr addr) const;
template u64 MemoryManager::Read<u64>(GPUVAddr addr) const;
template void MemoryManager::Write<u8>(GPUVAddr addr, u8 data);
template void MemoryManager::Write<u16>(GPUVAddr addr, u16 data);
template void MemoryManager::Write<u32>(GPUVAddr addr, u32 data);
template void MemoryManager::Write<u64>(GPUVAddr addr, u64 data);

u8* MemoryManager::GetPointer(GPUVAddr gpu_addr) {
    const auto address{GpuToCpuAddress(gpu_addr)};
    if (!address) {
        return {};
    }

    return memory.GetPointer<u8>(*address);
}

const u8* MemoryManager::GetPointer(GPUVAddr gpu_addr) const {
    const auto address{GpuToCpuAddress(gpu_addr)};
    if (!address) {
        return {};
    }

    return memory.GetPointer<u8>(*address);
}

template <typename FuncMapped, typename FuncReserved, typename FuncUnmapped>
inline void MemoryManager::MemoryOperation(GPUVAddr gpu_src_addr, std::size_t size, bool is_big_page, FuncMapped&& func_mapped, FuncReserved&& func_reserved, FuncUnmapped&& func_unmapped) const {
    if (!IsWithinGPUAddressRange(gpu_src_addr) || size > address_space_size - gpu_src_addr) {
        return;
    }
    using FuncMappedReturn =
        typename std::invoke_result<FuncMapped, std::size_t, std::size_t, std::size_t>::type;
    using FuncReservedReturn =
        typename std::invoke_result<FuncReserved, std::size_t, std::size_t, std::size_t>::type;
    using FuncUnmappedReturn =
        typename std::invoke_result<FuncUnmapped, std::size_t, std::size_t, std::size_t>::type;
    static constexpr bool BOOL_BREAK_MAPPED = std::is_same_v<FuncMappedReturn, bool>;
    static constexpr bool BOOL_BREAK_RESERVED = std::is_same_v<FuncReservedReturn, bool>;
    static constexpr bool BOOL_BREAK_UNMAPPED = std::is_same_v<FuncUnmappedReturn, bool>;
    u64 used_page_size;
    u64 used_page_mask;
    u64 used_page_bits;
    if (is_big_page) {
        used_page_size = big_page_size;
        used_page_mask = big_page_mask;
        used_page_bits = big_page_bits;
    } else {
        used_page_size = page_size;
        used_page_mask = page_mask;
        used_page_bits = page_bits;
    }
    std::size_t remaining_size{size};
    std::size_t page_index{gpu_src_addr >> used_page_bits};
    std::size_t page_offset{gpu_src_addr & used_page_mask};
    GPUVAddr current_address = gpu_src_addr;

    while (remaining_size > 0) {
        const std::size_t copy_amount{
            (std::min)(static_cast<std::size_t>(used_page_size) - page_offset, remaining_size)};
        auto entry = GetEntry(current_address, is_big_page);
        if (entry == EntryType::Mapped) [[likely]] {
            if constexpr (BOOL_BREAK_MAPPED) {
                if (func_mapped(page_index, page_offset, copy_amount)) {
                    return;
                }
            } else {
                func_mapped(page_index, page_offset, copy_amount);
            }

        } else if (entry == EntryType::Reserved) {
            if constexpr (BOOL_BREAK_RESERVED) {
                if (func_reserved(page_index, page_offset, copy_amount)) {
                    return;
                }
            } else {
                func_reserved(page_index, page_offset, copy_amount);
            }

        } else [[unlikely]] {
            if constexpr (BOOL_BREAK_UNMAPPED) {
                if (func_unmapped(page_index, page_offset, copy_amount)) {
                    return;
                }
            } else {
                func_unmapped(page_index, page_offset, copy_amount);
            }
        }
        page_index++;
        page_offset = 0;
        remaining_size -= copy_amount;
        current_address += copy_amount;
    }
}

void MemoryManager::ReadBlockImpl(GPUVAddr gpu_src_addr, void* dest_buffer, std::size_t size, [[maybe_unused]] VideoCommon::CacheType which, bool unsafe,
                                  std::source_location caller) const {
    if (!IsWithinGPUAddressRange(gpu_src_addr) || size > address_space_size - gpu_src_addr) {
        std::memset(dest_buffer, 0, size);
        return;
    }
    auto set_to_zero = [&]([[maybe_unused]] std::size_t page_index, [[maybe_unused]] std::size_t offset, std::size_t copy_amount) {
        std::memset(dest_buffer, 0, copy_amount);
        dest_buffer = static_cast<u8*>(dest_buffer) + copy_amount;
    };
    auto mapped_normal = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(page_table[page_index]) << cpu_page_bits) + offset;
        if (!unsafe) {
            VideoCommon::Nx2Crumbs::Scope crumb{VideoCommon::Nx2Crumbs::Phase::GuestReadFlush,
                                                static_cast<u32>(copy_amount)};
            rasterizer->FlushRegion(dev_addr_base, copy_amount, which);
        }
        // A device page without memory (a sparse block nobody wrote yet) reads zero.
        if (const u8* physical = memory.GetPointer<u8>(dev_addr_base)) [[likely]] {
            std::memcpy(dest_buffer, physical, copy_amount);
        } else {
            std::memset(dest_buffer, 0, copy_amount);
        }
        dest_buffer = static_cast<u8*>(dest_buffer) + copy_amount;
    };
    auto mapped_big = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        if (!unsafe) {
            VideoCommon::Nx2Crumbs::Scope crumb{VideoCommon::Nx2Crumbs::Phase::GuestReadFlush,
                                                static_cast<u32>(copy_amount)};
            rasterizer->FlushRegion(dev_addr_base, copy_amount, which);
        }
        // A continuous big page may still have no host memory (a Switch 2 region backed as it is
        // written, while its backing is pending): the per-page copy handles that.
        u8* const physical = IsBigPageContinuous(page_index) ? memory.GetPointer<u8>(dev_addr_base)
                                                             : nullptr;
        if (physical != nullptr) [[likely]] {
            std::memcpy(dest_buffer, physical, copy_amount);
        } else {
            memory.ReadBlockUnsafe(dev_addr_base, dest_buffer, copy_amount, caller);
        }
        dest_buffer = static_cast<u8*>(dest_buffer) + copy_amount;
    };
    auto read_short_pages = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, mapped_normal, set_to_zero, set_to_zero);
    };
    MemoryOperation(gpu_src_addr, size, true, mapped_big, set_to_zero, read_short_pages);
}

void MemoryManager::ReadBlock(GPUVAddr gpu_src_addr, void* dest_buffer, std::size_t size, VideoCommon::CacheType which,
                              std::source_location caller) const {
    ReadBlockImpl(gpu_src_addr, dest_buffer, size, which, false, caller);
}

void MemoryManager::ReadBlockUnsafe(GPUVAddr gpu_src_addr, void* dest_buffer, const std::size_t size,
                                    std::source_location caller) const {
    // Small reads within one 4 KiB page (texture and sampler descriptors, several per draw): one
    // translation and a copy, as Read<T> does, instead of the page walk (~3% of the GPU thread
    // in title 1). Anything else, unmapped or sparse pages included, takes the full path.
    constexpr std::size_t SmallPage = 0x1000;
    if (size <= SmallPage && (gpu_src_addr & (SmallPage - 1)) + size <= SmallPage) {
        if (const u8* const pointer = GetPointer(gpu_src_addr)) {
            std::memcpy(dest_buffer, pointer, size);
            return;
        }
    }
    ReadBlockImpl(gpu_src_addr, dest_buffer, size, VideoCommon::CacheType::None, true, caller);
}

void MemoryManager::ReadWordsUnsafe(GPUVAddr gpu_src_addr, u32* dest, std::size_t count,
                                    std::source_location caller) const {
    const std::size_t size = count * sizeof(u32);
    const auto shim = native_syncpoint_shim.load(std::memory_order_acquire);
    if (shim && gpu_src_addr < shim + NumShimSyncpoints * sizeof(u32) && gpu_src_addr + size > shim) {
        for (std::size_t i = 0; i < count; ++i) {
            dest[i] = Read<u32>(gpu_src_addr + i * sizeof(u32));
        }
        return;
    }
    ReadBlockUnsafe(gpu_src_addr, dest, size, caller);
}

void MemoryManager::WriteBlockImpl(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size, [[maybe_unused]] VideoCommon::CacheType which, bool unsafe) {
    // Log only (DUFOLIUM_PERF_WAIT_REASONS): a write that latches no waiting channel. The range
    // is taken as contiguous from its first byte, which is enough for a count.
    if (Tegra::Nx2SemaphoreWaiters::Get().WatchingWrites()) [[unlikely]] {
        if (const auto address = GpuToCpuAddress(gpu_dest_addr)) {
            Tegra::Nx2SemaphoreWaiters::Get().NoteRangeWrite(
                *address, size, VideoCommon::Nx2WaitReasons::WordWriter::OtherGpuSide);
        }
    }
    // Give Switch 2 sparse pages the write lands on their memory first (otherwise it is dropped).
    Tegra::Nx2BackSparseWrite(gpu_dest_addr, size, src_buffer);
    auto just_advance = [&]([[maybe_unused]] std::size_t page_index, [[maybe_unused]] std::size_t offset, std::size_t copy_amount) {
        src_buffer = static_cast<const u8*>(src_buffer) + copy_amount;
    };
    // A download for a guest read not yet in guest memory would land over this write later.
    const auto finish_reads = [this, unsafe](DAddr dev_addr, std::size_t amount) {
        if (VideoCore::g_read_downloads.load(std::memory_order_relaxed) != 0) {
            if (rasterizer != nullptr && VideoCore::ReadDownloadsMayCover(dev_addr, amount)) {
                if (VideoCore::ReadCheckWrites::Enabled()) {
                    VideoCore::ReadCheckWrites::Note(
                        dev_addr, amount,
                        unsafe ? "MemoryManager::WriteBlockUnsafe/Cached (inline-to-memory or "
                                 "constant buffer data)"
                               : "MemoryManager::WriteBlock");
                }
                rasterizer->FinishRead(dev_addr, amount);
            }
        }
    };
    auto mapped_normal = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(page_table[page_index]) << cpu_page_bits) + offset;
        finish_reads(dev_addr_base, copy_amount);
        if (!unsafe) {
            rasterizer->PrepareRegionWrite(dev_addr_base, copy_amount, which);
        }
        if (u8* physical = memory.GetPointer<u8>(dev_addr_base)) [[likely]] {
            std::memcpy(physical, src_buffer, copy_amount);
            if (unsafe) {
                Common::Nx2OurWrites::Note(dev_addr_base, copy_amount);
            }
        }
        // After the copy: the buffer cache may upload the written bytes from guest memory.
        if (!unsafe) {
            rasterizer->InvalidateRegion(dev_addr_base, copy_amount, which);
        }
        src_buffer = static_cast<const u8*>(src_buffer) + copy_amount;
    };
    auto mapped_big = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        finish_reads(dev_addr_base, copy_amount);
        if (!unsafe) {
            rasterizer->PrepareRegionWrite(dev_addr_base, copy_amount, which);
        }
        u8* const physical = IsBigPageContinuous(page_index) ? memory.GetPointer<u8>(dev_addr_base)
                                                             : nullptr;
        if (physical != nullptr) [[likely]] {
            std::memcpy(physical, src_buffer, copy_amount);
            if (unsafe) {
                Common::Nx2OurWrites::Note(dev_addr_base, copy_amount);
            }
        } else {
            memory.WriteBlockUnsafe(dev_addr_base, src_buffer, copy_amount);
        }
        if (!unsafe) {
            rasterizer->InvalidateRegion(dev_addr_base, copy_amount, which);
        }
        src_buffer = static_cast<const u8*>(src_buffer) + copy_amount;
    };
    auto write_short_pages = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, mapped_normal, just_advance, just_advance);
    };
    MemoryOperation(gpu_dest_addr, size, true, mapped_big, just_advance, write_short_pages);
}

void MemoryManager::WriteBlock(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size, VideoCommon::CacheType which) {
    WriteBlockImpl(gpu_dest_addr, src_buffer, size, which, false);
}

void MemoryManager::WriteBlockUnsafe(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size) {
    WriteBlockImpl(gpu_dest_addr, src_buffer, size, VideoCommon::CacheType::None, true);
}

bool MemoryManager::ConstantDataUnchanged(GPUVAddr gpu_addr, const void* data,
                                          std::size_t size) const {
    constexpr u64 PageSize = 0x1000; // the smallest GPU page, within one device page
    const auto* src = static_cast<const u8*>(data);
    const GPUVAddr end = gpu_addr + size;
    for (GPUVAddr page = gpu_addr; page < end;) {
        const GPUVAddr page_end = (std::min)(end, (page & ~(PageSize - 1)) + PageSize);
        const std::size_t amount = static_cast<std::size_t>(page_end - page);
        const std::optional<DAddr> device = GpuToCpuAddress(page);
        if (!device || Tegra::Nx2MayBeGpuWritten(*device, amount)) {
            return false;
        }
        const u8* const physical = memory.GetPointer<u8>(*device);
        if (physical == nullptr || std::memcmp(physical, src, amount) != 0) {
            return false;
        }
        src += amount;
        page = page_end;
    }
    // After the comparison: a change landing while it ran is still counted here.
    if (!VideoCommon::Nx2FastDraw::HandleMemoryUnchanged() ||
        !system.ApplicationMemory().NoNceWritesQueued()) {
        return false;
    }
    for (GPUVAddr page = gpu_addr; page < end;) {
        const GPUVAddr page_end = (std::min)(end, (page & ~(PageSize - 1)) + PageSize);
        const std::optional<DAddr> device = GpuToCpuAddress(page);
        if (!device || !memory.IsRangeCached(*device, static_cast<std::size_t>(page_end - page))) {
            return false;
        }
        page = page_end;
    }
    return true;
}

void MemoryManager::WriteBlockCached(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size) {
    WriteBlockImpl(gpu_dest_addr, src_buffer, size, VideoCommon::CacheType::None, true);
    accumulator.Add(gpu_dest_addr, size);
}

void MemoryManager::WriteWordsCached(GPUVAddr gpu_dest_addr, const u32* words, std::size_t count) {
    const std::size_t size = count * sizeof(u32);
    // Words on Switch 2 sparse memory go one at a time, as Nx2BackSparseWrite saw them.
    if (gpu_dest_addr + size > Tegra::g_nx2_sparse_low.load(std::memory_order_relaxed) &&
        gpu_dest_addr < Tegra::g_nx2_sparse_high.load(std::memory_order_relaxed)) {
        for (std::size_t i = 0; i < count; ++i) {
            WriteBlockCached(gpu_dest_addr + i * sizeof(u32), words + i, sizeof(u32));
        }
        return;
    }
    WriteBlockImpl(gpu_dest_addr, words, size, VideoCommon::CacheType::None, true);
    // The accumulator merges word by word differently from one range: keep its ranges.
    for (std::size_t i = 0; i < count; ++i) {
        accumulator.Add(gpu_dest_addr + i * sizeof(u32), sizeof(u32));
    }
}

void MemoryManager::FlushRegion(GPUVAddr gpu_addr, size_t size,
                                VideoCommon::CacheType which) const {
    static const bool coalesce_flushes = [] {
        const char* const value = std::getenv("DUFOLIUM_FLUSH_COALESCE");
        return value == nullptr || std::string_view{value} != "0";
    }();
    auto do_nothing = [&]([[maybe_unused]] std::size_t page_index,
                          [[maybe_unused]] std::size_t offset,
                          [[maybe_unused]] std::size_t copy_amount) {};

    DAddr pending_addr{};
    size_t pending_size{};
    bool has_pending{};
    const auto flush_pending = [&] {
        if (has_pending) {
            rasterizer->FlushRegion(pending_addr, pending_size, which);
            has_pending = false;
        }
    };
    const auto flush_mapped = [&](DAddr dev_addr_base, std::size_t copy_amount) {
        if (!coalesce_flushes) {
            rasterizer->FlushRegion(dev_addr_base, copy_amount, which);
            return;
        }
        if (has_pending && dev_addr_base == pending_addr + pending_size) {
            pending_size += copy_amount;
            return;
        }
        flush_pending();
        pending_addr = dev_addr_base;
        pending_size = copy_amount;
        has_pending = true;
    };

    auto mapped_normal = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(page_table[page_index]) << cpu_page_bits) + offset;
        flush_mapped(dev_addr_base, copy_amount);
    };
    auto mapped_big = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        flush_mapped(dev_addr_base, copy_amount);
    };
    auto flush_short_pages = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, mapped_normal, do_nothing, do_nothing);
    };
    MemoryOperation(gpu_addr, size, true, mapped_big, do_nothing, flush_short_pages);
    flush_pending();
}

bool MemoryManager::IsMemoryDirty(GPUVAddr gpu_addr, size_t size,
                                  VideoCommon::CacheType which) const {
    bool result = false;
    auto do_nothing = [&]([[maybe_unused]] std::size_t page_index,
                          [[maybe_unused]] std::size_t offset,
                          [[maybe_unused]] std::size_t copy_amount) { return false; };

    auto mapped_normal = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(page_table[page_index]) << cpu_page_bits) + offset;
        result |= rasterizer->MustFlushRegion(dev_addr_base, copy_amount, which);
        return result;
    };
    auto mapped_big = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        result |= rasterizer->MustFlushRegion(dev_addr_base, copy_amount, which);
        return result;
    };
    auto check_short_pages = [&](std::size_t page_index, std::size_t offset,
                                 std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, mapped_normal, do_nothing, do_nothing);
        return result;
    };
    MemoryOperation(gpu_addr, size, true, mapped_big, do_nothing, check_short_pages);
    return result;
}

bool MemoryManager::MayHoldGpuWrittenBuffers(GPUVAddr gpu_addr, size_t size) const {
    bool result = false;
    auto do_nothing = [&]([[maybe_unused]] std::size_t page_index,
                          [[maybe_unused]] std::size_t offset,
                          [[maybe_unused]] std::size_t copy_amount) { return false; };
    auto mapped_normal = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(page_table[page_index]) << cpu_page_bits) + offset;
        result |= rasterizer->MayHoldGpuWrittenBuffers(dev_addr_base, copy_amount);
        return result;
    };
    auto mapped_big = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        result |= rasterizer->MayHoldGpuWrittenBuffers(dev_addr_base, copy_amount);
        return result;
    };
    auto check_short_pages = [&](std::size_t page_index, std::size_t offset,
                                 std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, mapped_normal, do_nothing, do_nothing);
        return result;
    };
    MemoryOperation(gpu_addr, size, true, mapped_big, do_nothing, check_short_pages);
    return result;
}

size_t MemoryManager::MaxContinuousRange(GPUVAddr gpu_addr, size_t size) const {
    // Native storage buffers ask this for up to 8 MiB on each bind, ~90,000 times a second in
    // a game's forest village: answer from the runs kept at map time instead of walking pages.
    size_t result = 0;
    if (IsWithinGPUAddressRange(gpu_addr) && size <= address_space_size - gpu_addr) {
        const auto& runs = CurrentSnapshot().runs;
        const auto it = std::upper_bound(
            runs.begin(), runs.end(), gpu_addr,
            [](GPUVAddr address, const MappingSnapshot::Run& run) { return address < run.begin; });
        if (it != runs.begin() && gpu_addr < std::prev(it)->end) {
            result = (std::min<size_t>)(size, std::prev(it)->end - gpu_addr);
        }
    }
    if (VideoCommon::Nx2Perf::Verify()) {
        const size_t expected = MaxContinuousRangeUncached(gpu_addr, size);
        static std::atomic<u32> logged{};
        if (expected != result && logged.fetch_add(1, std::memory_order_relaxed) < 64) {
            LOG_ERROR(HW_GPU,
                      "Nx2Perf mapping runs: MaxContinuousRange({:#x}, {:#x}) = {:#x}, walk {:#x}",
                      gpu_addr, size, result, expected);
        }
        return expected;
    }
    return result;
}

void MemoryManager::UpdateContinuousRuns(GPUVAddr gpu_addr, size_t size) {
    // Every entry the operation set lies in these big pages; the walk reads nothing else there.
    const GPUVAddr begin = gpu_addr & ~big_page_mask;
    const GPUVAddr end =
        (std::min)(Common::AlignUp(gpu_addr + size, big_page_size), address_space_size);
    if (size == 0 || begin >= end) {
        return;
    }
    std::vector<std::pair<GPUVAddr, ContinuousRun>> rebuilt;
    const auto add = [&](GPUVAddr address, u64 length, DAddr device_addr) {
        if (!rebuilt.empty()) {
            auto& [run_begin, run] = rebuilt.back();
            if (run.end == address && run.device_addr + (run.end - run_begin) == device_addr) {
                run.end += length;
                return;
            }
        }
        rebuilt.push_back({address, {address + length, device_addr}});
    };
    std::scoped_lock lock{runs_guard};
    // Runs that overlap or touch [begin, end) are cut at its edges and merged again.
    auto it = continuous_runs.lower_bound(begin);
    if (it != continuous_runs.begin() && std::prev(it)->second.end >= begin) {
        --it;
    }
    if (it != continuous_runs.end() && it->first < begin) {
        add(it->first, begin - it->first, it->second.device_addr);
    }
    std::optional<std::pair<GPUVAddr, ContinuousRun>> tail;
    while (it != continuous_runs.end() && it->first <= end) {
        if (it->second.end > end) {
            tail = {end, {it->second.end, it->second.device_addr + (end - it->first)}};
        }
        it = continuous_runs.erase(it);
    }
    for (GPUVAddr page = begin; page < end; page += big_page_size) {
        const EntryType big_entry = GetEntry(page, true);
        if (big_entry == EntryType::Mapped) {
            add(page, big_page_size,
                DAddr(big_page_table_dev[PageEntryIndex(page, true)]) << cpu_page_bits);
        } else if (big_entry == EntryType::Free) {
            for (GPUVAddr small = page; small < page + big_page_size; small += page_size) {
                if (GetEntry(small, false) == EntryType::Mapped) {
                    add(small, page_size,
                        DAddr(page_table[PageEntryIndex(small, false)]) << cpu_page_bits);
                }
            }
        }
    }
    if (tail) {
        add(tail->first, tail->second.end - tail->first, tail->second.device_addr);
    }
    for (const auto& run : rebuilt) {
        continuous_runs.insert(continuous_runs.end(), run);
    }
}

const MemoryManager::MappingSnapshot& MemoryManager::CurrentSnapshot() const {
    struct View {
        size_t owner;
        u64 serial;
        std::shared_ptr<const MappingSnapshot> snapshot;
    };
    // DUFOLIUM_PERF_TLS_FREE_CACHES=1 (a hot switch, Common::HotSwitch): the views are kept in
    // slots found by thread pointer (Common::ThreadSlots), not a thread_local. Both copies check
    // owner and serial, so a flip only costs a rebuilt view.
    using Views = std::array<View, 4>;
    thread_local Views tls_views{};
    static Common::ThreadSlots<Views, 8> slot_views;
    Views* views = nullptr;
    if (Common::HotSwitch::On(Common::HotSwitch::Id::TlsFreeCaches)) {
        views = slot_views.Get();
        if (views != nullptr) {
            Common::HotSwitch::Used(Common::HotSwitch::Id::TlsFreeCaches);
        }
    }
    if (views == nullptr) {
        views = &tls_views;
    }
    View& view = (*views)[unique_identifier % views->size()];
    const u64 serial = map_serial.load(std::memory_order_acquire);
    if (view.owner == unique_identifier + 1 && view.serial == serial) {
        return *view.snapshot;
    }
    std::scoped_lock lock{runs_guard};
    if (!snapshot || snapshot_serial != serial) {
        auto next = std::make_shared<MappingSnapshot>();
        next->runs.reserve(continuous_runs.size());
        for (const auto& [begin, run] : continuous_runs) {
            next->runs.push_back({begin, run.end});
        }
        {
            std::unique_lock<std::mutex> kind_lock(guard);
            kind_map.ForEachRange(
                [&](s64 start, PTEKind kind) { next->kinds.emplace_back(start, kind); });
        }
        snapshot = std::move(next);
        snapshot_serial = serial;
    }
    view = {unique_identifier + 1, serial, snapshot};
    return *view.snapshot;
}

size_t MemoryManager::MaxContinuousRangeUncached(GPUVAddr gpu_addr, size_t size) const {
    std::optional<DAddr> old_page_addr{};
    size_t range_so_far = 0;
    bool result{false};
    auto fail = [&]([[maybe_unused]] std::size_t page_index, [[maybe_unused]] std::size_t offset,
                    std::size_t copy_amount) {
        result = true;
        return true;
    };
    auto short_check = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(page_table[page_index]) << cpu_page_bits) + offset;
        if (old_page_addr && *old_page_addr != dev_addr_base) {
            result = true;
            return true;
        }
        range_so_far += copy_amount;
        old_page_addr = {dev_addr_base + copy_amount};
        return false;
    };
    auto big_check = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        if (old_page_addr && *old_page_addr != dev_addr_base) {
            return true;
        }
        range_so_far += copy_amount;
        old_page_addr = {dev_addr_base + copy_amount};
        return false;
    };
    auto check_short_pages = [&](std::size_t page_index, std::size_t offset,
                                 std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, short_check, fail, fail);
        return result;
    };
    MemoryOperation(gpu_addr, size, true, big_check, fail, check_short_pages);
    return range_so_far;
}

size_t MemoryManager::GetMemoryLayoutSize(GPUVAddr gpu_addr,
                                          [[maybe_unused]] size_t max_size) const {
    // RangeMap::GetContinuousSizeFrom on the snapshot's copy of the kind map, without its lock.
    size_t result = 0;
    const s64 address = static_cast<s64>(gpu_addr);
    const auto& kinds = CurrentSnapshot().kinds;
    auto it = std::upper_bound(kinds.begin(), kinds.end(), address,
                               [](s64 key, const auto& range) { return key < range.first; });
    if (address >= 0 && it != kinds.begin() && std::prev(it)->second != PTEKind::INVALID) {
        result = it == kinds.end()
                     ? static_cast<size_t>((std::numeric_limits<s64>::max)() - address)
                     : static_cast<size_t>(it->first - address);
    }
    if (VideoCommon::Nx2Perf::Verify()) {
        const size_t expected = GetMemoryLayoutSizeUncached(gpu_addr);
        static std::atomic<u32> logged{};
        if (expected != result && logged.fetch_add(1, std::memory_order_relaxed) < 64) {
            LOG_ERROR(HW_GPU,
                      "Nx2Perf mapping runs: GetMemoryLayoutSize({:#x}) = {:#x}, kind map {:#x}",
                      gpu_addr, result, expected);
        }
        return expected;
    }
    return result;
}

size_t MemoryManager::GetMemoryLayoutSizeUncached(GPUVAddr gpu_addr) const {
    std::unique_lock<std::mutex> lock(guard);
    return kind_map.GetContinuousSizeFrom(gpu_addr);
}

void MemoryManager::InvalidateRegion(GPUVAddr gpu_addr, size_t size,
                                     VideoCommon::CacheType which) const {
    auto do_nothing = [&]([[maybe_unused]] std::size_t page_index,
                          [[maybe_unused]] std::size_t offset,
                          [[maybe_unused]] std::size_t copy_amount) {};

    auto mapped_normal = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(page_table[page_index]) << cpu_page_bits) + offset;
        rasterizer->InvalidateRegion(dev_addr_base, copy_amount, which);
    };
    auto mapped_big = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base = (DAddr(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        rasterizer->InvalidateRegion(dev_addr_base, copy_amount, which);
    };
    auto invalidate_short_pages = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, mapped_normal, do_nothing, do_nothing);
    };
    MemoryOperation(gpu_addr, size, true, mapped_big, do_nothing, invalidate_short_pages);
}

void MemoryManager::CopyBlock(GPUVAddr gpu_dest_addr, GPUVAddr gpu_src_addr, std::size_t size,
                              VideoCommon::CacheType which) {
    Tegra::Memory::GpuGuestMemoryScoped<u8, GuestMemoryFlags::SafeReadWrite> data(
        *this, gpu_src_addr, size);
    data.SetAddressAndSize(gpu_dest_addr, size);
    FlushRegion(gpu_dest_addr, size, which);
}

bool MemoryManager::IsGranularRange(GPUVAddr gpu_addr, std::size_t size) const {
    if (!IsWithinGPUAddressRange(gpu_addr) || size > address_space_size - gpu_addr) {
        return false;
    }
    if (GetEntry(gpu_addr, true) == EntryType::Mapped) [[likely]] {
        size_t page_index = gpu_addr >> big_page_bits;
        if (IsBigPageContinuous(page_index)) [[likely]] {
            const std::size_t page{(page_index & big_page_mask) + size};
            return page <= big_page_size;
        }
        const std::size_t page{(gpu_addr & Core::DEVICE_PAGEMASK) + size};
        return page <= Core::DEVICE_PAGESIZE;
    }
    if (GetEntry(gpu_addr, false) != EntryType::Mapped) {
        return false;
    }
    const std::size_t page{(gpu_addr & Core::DEVICE_PAGEMASK) + size};
    return page <= Core::DEVICE_PAGESIZE;
}

bool MemoryManager::IsContinuousRange(GPUVAddr gpu_addr, std::size_t size) const {
    if (!IsWithinGPUAddressRange(gpu_addr) || size > address_space_size - gpu_addr) {
        return false;
    }
    std::optional<DAddr> old_page_addr{};
    bool result{true};
    auto fail = [&]([[maybe_unused]] std::size_t page_index, [[maybe_unused]] std::size_t offset,
                    std::size_t copy_amount) {
        result = false;
        return true;
    };
    auto short_check = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(page_table[page_index]) << cpu_page_bits) + offset;
        if (old_page_addr && *old_page_addr != dev_addr_base) {
            result = false;
            return true;
        }
        old_page_addr = {dev_addr_base + copy_amount};
        return false;
    };
    auto big_check = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        if (old_page_addr && *old_page_addr != dev_addr_base) {
            result = false;
            return true;
        }
        old_page_addr = {dev_addr_base + copy_amount};
        return false;
    };
    auto check_short_pages = [&](std::size_t page_index, std::size_t offset,
                                 std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, short_check, fail, fail);
        return !result;
    };
    MemoryOperation(gpu_addr, size, true, big_check, fail, check_short_pages);
    return result;
}

bool MemoryManager::IsFullyMappedRange(GPUVAddr gpu_addr, std::size_t size) const {
    if (!IsWithinGPUAddressRange(gpu_addr) || size > address_space_size - gpu_addr) {
        return false;
    }
    bool result{true};
    auto fail = [&]([[maybe_unused]] std::size_t page_index, [[maybe_unused]] std::size_t offset,
                    [[maybe_unused]] std::size_t copy_amount) {
        result = false;
        return true;
    };
    auto pass = [&]([[maybe_unused]] std::size_t page_index, [[maybe_unused]] std::size_t offset,
                    [[maybe_unused]] std::size_t copy_amount) { return false; };
    auto check_short_pages = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, pass, pass, fail);
        return !result;
    };
    MemoryOperation(gpu_addr, size, true, pass, fail, check_short_pages);
    return result;
}

boost::container::small_vector<std::pair<GPUVAddr, std::size_t>, 32>
MemoryManager::GetSubmappedRange(GPUVAddr gpu_addr, std::size_t size) const {
    boost::container::small_vector<std::pair<GPUVAddr, std::size_t>, 32> result{};
    GetSubmappedRangeImpl<true>(gpu_addr, size, result);
    return result;
}

boost::container::small_vector<std::pair<DAddr, std::size_t>, 32>
MemoryManager::GetSubmappedDeviceRange(GPUVAddr gpu_addr, std::size_t size) const {
    boost::container::small_vector<std::pair<DAddr, std::size_t>, 32> result{};
    if (IsWithinGPUAddressRange(gpu_addr)) {
        GetSubmappedRangeImpl<false>(gpu_addr, (std::min)(size, address_space_size - gpu_addr),
                                     result);
    }
    return result;
}

template <bool is_gpu_address>
void MemoryManager::GetSubmappedRangeImpl(GPUVAddr gpu_addr, std::size_t size, boost::container::small_vector<std::pair<std::conditional_t<is_gpu_address, GPUVAddr, DAddr>, std::size_t>, 32>& result)
    const {
    std::optional<std::pair<std::conditional_t<is_gpu_address, GPUVAddr, DAddr>, std::size_t>> last_segment{};
    std::optional<DAddr> old_page_addr{};
    const auto split = [&last_segment, &result]([[maybe_unused]] std::size_t page_index,
                                                [[maybe_unused]] std::size_t offset,
                                                [[maybe_unused]] std::size_t copy_amount) {
        if (last_segment) {
            result.push_back(*last_segment);
            last_segment = std::nullopt;
        }
    };
    const auto extend_size_big = [this, &split, &old_page_addr,
                                  &last_segment](std::size_t page_index, std::size_t offset,
                                                 std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(big_page_table_dev[page_index]) << cpu_page_bits) + offset;
        if (old_page_addr) {
            if (*old_page_addr != dev_addr_base) {
                split(0, 0, 0);
            }
        }
        old_page_addr = {dev_addr_base + copy_amount};
        if (!last_segment) {
            if constexpr (is_gpu_address) {
                const GPUVAddr new_base_addr = (page_index << big_page_bits) + offset;
                last_segment = {new_base_addr, copy_amount};
            } else {
                last_segment = {dev_addr_base, copy_amount};
            }
        } else {
            last_segment->second += copy_amount;
        }
    };
    const auto extend_size_short = [this, &split, &old_page_addr,
                                    &last_segment](std::size_t page_index, std::size_t offset,
                                                   std::size_t copy_amount) {
        const DAddr dev_addr_base =
            (static_cast<DAddr>(page_table[page_index]) << cpu_page_bits) + offset;
        if (old_page_addr) {
            if (*old_page_addr != dev_addr_base) {
                split(0, 0, 0);
            }
        }
        old_page_addr = {dev_addr_base + copy_amount};
        if (!last_segment) {
            if constexpr (is_gpu_address) {
                const GPUVAddr new_base_addr = (page_index << page_bits) + offset;
                last_segment = {new_base_addr, copy_amount};
            } else {
                last_segment = {dev_addr_base, copy_amount};
            }
        } else {
            last_segment->second += copy_amount;
        }
    };
    auto do_short_pages = [&](std::size_t page_index, std::size_t offset, std::size_t copy_amount) {
        GPUVAddr base = (page_index << big_page_bits) + offset;
        MemoryOperation(base, copy_amount, false, extend_size_short, split, split);
    };
    MemoryOperation(gpu_addr, size, true, extend_size_big, split, do_short_pages);
    split(0, 0, 0);
}

void MemoryManager::FlushCaching() {
    // Flush from the invalidate accumulator
    if (accumulator.InvalidateAll([this](GPUVAddr addr, size_t size) {
        GetSubmappedRangeImpl<false>(addr, size, page_stash2);
    })) {
        rasterizer->InnerInvalidation(page_stash2);
        page_stash2.clear();
    }
}

const u8* MemoryManager::GetSpan(const GPUVAddr src_addr, const std::size_t size) const {
    if (!IsContinuousRange(src_addr, size)) {
        return nullptr;
    }
    auto dev_addr = GpuToCpuAddress(src_addr);
    if (dev_addr) {
        return memory.GetSpan(*dev_addr, size);
    }
    return nullptr;
}

u8* MemoryManager::GetSpan(const GPUVAddr src_addr, const std::size_t size) {
    if (!IsContinuousRange(src_addr, size)) {
        return nullptr;
    }
    auto dev_addr = GpuToCpuAddress(src_addr);
    if (dev_addr) {
        return memory.GetSpan(*dev_addr, size);
    }
    return nullptr;
}

} // namespace Tegra
