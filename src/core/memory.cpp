// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2015 Citra Emulator Project
// SPDX-FileCopyrightText: 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <atomic>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <map>
#include <set>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/assert.h"
#include "common/atomic_ops.h"
#include "common/common_types.h"
#include "common/title_key.h"
#include "common/heap_tracker.h"
#include "common/logging.h"
#include "common/page_table.h"
#include "common/protect_time.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/swap.h"
#include "common/title_path_log.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/gpu_dirty_memory_manager.h"
#include "core/hardware_properties.h"
#include "core/hle/kernel/k_page_table.h"
#include "core/hle/kernel/k_process.h"
#include "core/memory.h"
#include "video_core/gpu.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/host1x/host1x.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/rasterizer_download_area.h"

namespace Core::Memory {

u32& UnmappedReadFlag() {
    thread_local u32 flag{};
    return flag;
}

static inline bool AddressSpaceContains(const Common::PageTable& table, const Common::ProcessAddress addr, const std::size_t size) {
    const Common::ProcessAddress max_addr = 1ULL << table.GetAddressSpaceBits();
    return addr + size >= addr && addr + size <= max_addr;
}

// Implementation class used to keep the specifics of the memory subsystem hidden
// from outside classes. This also allows modification to the internals of the memory
// subsystem without needing to rebuild all files that make use of the memory interface.
struct Memory::Impl {
    explicit Impl(Core::System& system_) : system{system_} {}

    void SetCurrentPageTable(Kernel::KProcess& process) {
        current_page_table = &process.GetPageTable().GetImpl();

        if (process.IsApplication() && Settings::IsFastmemEnabled()) {
            current_page_table->fastmem_arena = system.DeviceMemory().buffer.VirtualBasePointer();
        } else {
            current_page_table->fastmem_arena = nullptr;
        }

        heap_tracker.emplace(system.DeviceMemory().buffer);
        host_buffer = std::addressof(*heap_tracker);
    }

    void MapMemoryRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                         Common::PhysicalAddress target, Common::MemoryPermission perms,
                         bool separate_heap) {
        ASSERT_MSG((size & DUFOLIUM_PAGEMASK) == 0, "non-page aligned size: {:016X}", size);
        ASSERT_MSG((base & DUFOLIUM_PAGEMASK) == 0, "non-page aligned base: {:016X}", GetInteger(base));
        ASSERT_MSG(target >= DramMemoryMap::Base, "Out of bounds target: {:016X}",
                   GetInteger(target));
        MapPages(page_table, base / DUFOLIUM_PAGESIZE, size / DUFOLIUM_PAGESIZE, target,
                 Common::PageType::Memory);

        if (current_page_table->fastmem_arena) {
            host_buffer->Map(GetInteger(base), GetInteger(target) - DramMemoryMap::Base, size, perms, separate_heap);
        }
        if (const RemapHook hook = g_remap_hook.load(std::memory_order_acquire)) [[unlikely]] {
            hook(g_remap_hook_context.load(std::memory_order_acquire), GetInteger(base), size);
        }
    }

    void UnmapRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                     bool separate_heap) {
        ASSERT_MSG((size & DUFOLIUM_PAGEMASK) == 0, "non-page aligned size: {:016X}", size);
        ASSERT_MSG((base & DUFOLIUM_PAGEMASK) == 0, "non-page aligned base: {:016X}", GetInteger(base));
        MapPages(page_table, base / DUFOLIUM_PAGESIZE, size / DUFOLIUM_PAGESIZE, 0,
                 Common::PageType::Unmapped);

        if (current_page_table->fastmem_arena) {
            host_buffer->Unmap(GetInteger(base), size, separate_heap);
        }
    }

    void ProtectRegion(Common::PageTable& page_table, VAddr vaddr, u64 size,
                       Common::MemoryPermission perms) {
        ASSERT_MSG((size & DUFOLIUM_PAGEMASK) == 0, "non-page aligned size: {:016X}", size);
        ASSERT_MSG((vaddr & DUFOLIUM_PAGEMASK) == 0, "non-page aligned base: {:016X}", vaddr);

        if (!current_page_table->fastmem_arena) {
            return;
        }

        u64 protect_bytes = 0, protect_begin = 0;

        current_page_table->entries.CommitRegion(vaddr >> DUFOLIUM_PAGEBITS, (vaddr + size) >> DUFOLIUM_PAGEBITS);
        for (u64 addr = vaddr; addr < vaddr + size; addr += DUFOLIUM_PAGESIZE) {
            const Common::PageType page_type = current_page_table->entries.GetUnchecked(addr >> DUFOLIUM_PAGEBITS).Type();
            switch (page_type) {
            case Common::PageType::RasterizerCachedMemory:
                if (protect_bytes > 0) {
                    host_buffer->Protect(protect_begin, protect_bytes, perms, Common::MapCaller::RegionProtect);
                    protect_bytes = 0;
                }
                break;
            default:
                if (protect_bytes == 0)
                    protect_begin = addr;
                protect_bytes += DUFOLIUM_PAGESIZE;
            }
        }

        if (protect_bytes > 0) {
            host_buffer->Protect(protect_begin, protect_bytes, perms, Common::MapCaller::RegionProtect);
        }
    }

    [[nodiscard]] u8* GetPointerFromRasterizerCachedMemory(u64 vaddr) const {
        if (u64 paddr = current_page_table->entries[vaddr >> DUFOLIUM_PAGEBITS].Pointer(true); paddr)
            return reinterpret_cast<u8*>(paddr) + vaddr;
        return {};
    }

    [[nodiscard]] u8* GetPointerFromDebugMemory(u64 vaddr) const {
        if (u64 paddr = current_page_table->entries[vaddr >> DUFOLIUM_PAGEBITS].Pointer(true); paddr)
            return reinterpret_cast<u8*>(paddr) + vaddr;
        return {};
    }

    u8 Read8(const Common::ProcessAddress addr) {
        return Read<u8>(addr);
    }

    u16 Read16(const Common::ProcessAddress addr) {
        if ((addr & 1) == 0) {
            return Read<u16_le>(addr);
        } else {
            const u32 a{Read<u8>(addr)};
            const u32 b{Read<u8>(addr + sizeof(u8))};
            return static_cast<u16>((b << 8) | a);
        }
    }

    u32 Read32(const Common::ProcessAddress addr) {
        if ((addr & 3) == 0) {
            return Read<u32_le>(addr);
        } else {
            const u32 a{Read16(addr)};
            const u32 b{Read16(addr + sizeof(u16))};
            return (b << 16) | a;
        }
    }

    bool Read32Acquire(const Common::ProcessAddress addr, u32& value) {
        value = 0;
        if (!current_page_table || (addr & 3) != 0) {
            return false;
        }
        auto* pointer = GetPointerImpl(GetInteger(addr), [] {}, [&] {
            HandleRasterizerDownload(GetInteger(addr), sizeof(u32));
        });
        if (!pointer) {
            return false;
        }
        u32_le actual{};
        static_cast<void>(Common::AtomicCompareAndSwap(reinterpret_cast<u32_le*>(pointer),
                                                     u32_le{0}, u32_le{0}, actual));
        value = actual;
        return true;
    }

    u64 Read64(const Common::ProcessAddress addr) {
        if ((addr & 7) == 0) {
            return Read<u64_le>(addr);
        } else {
            const u32 a{Read32(addr)};
            const u32 b{Read32(addr + sizeof(u32))};
            return (static_cast<u64>(b) << 32) | a;
        }
    }

    void Write8(const Common::ProcessAddress addr, const u8 data) {
        Write<u8>(addr, data);
    }

    void Write16(const Common::ProcessAddress addr, const u16 data) {
        if ((addr & 1) == 0) {
            Write<u16_le>(addr, data);
        } else {
            Write<u8>(addr, static_cast<u8>(data));
            Write<u8>(addr + sizeof(u8), static_cast<u8>(data >> 8));
        }
    }

    void Write32(const Common::ProcessAddress addr, const u32 data) {
        if ((addr & 3) == 0) {
            Write<u32_le>(addr, data);
        } else {
            Write16(addr, static_cast<u16>(data));
            Write16(addr + sizeof(u16), static_cast<u16>(data >> 16));
        }
    }

    void Write64(const Common::ProcessAddress addr, const u64 data) {
        if ((addr & 7) == 0) {
            Write<u64_le>(addr, data);
        } else {
            Write32(addr, static_cast<u32>(data));
            Write32(addr + sizeof(u32), static_cast<u32>(data >> 32));
        }
    }

    bool WriteExclusive8(const Common::ProcessAddress addr, const u8 data, const u8 expected) {
        return WriteExclusive<u8>(addr, data, expected);
    }

    bool WriteExclusive16(const Common::ProcessAddress addr, const u16 data, const u16 expected) {
        return WriteExclusive<u16_le>(addr, data, expected);
    }

    bool WriteExclusive32(const Common::ProcessAddress addr, const u32 data, const u32 expected) {
        return WriteExclusive<u32_le>(addr, data, expected);
    }

    bool WriteExclusive64(const Common::ProcessAddress addr, const u64 data, const u64 expected) {
        return WriteExclusive<u64_le>(addr, data, expected);
    }

    std::string ReadCString(Common::ProcessAddress vaddr, std::size_t max_length) {
        std::string string;
        string.reserve(max_length);
        for (std::size_t i = 0; i < max_length; ++i) {
            const char c = Read<s8>(vaddr);
            if (c == '\0') {
                break;
            }
            string.push_back(c);
            ++vaddr;
        }
        string.shrink_to_fit();
        return string;
    }

    template<typename F1, typename F2, typename F3>
    inline bool WalkBlock(const Common::ProcessAddress addr, const std::size_t size, F1&& on_unmapped, F2&& on_memory, F3&& on_rasterizer) {
        std::size_t offset = 0;
        if (!AddressSpaceContains(*current_page_table, addr, size)) {
            on_unmapped(offset, size, addr);
            return false;
        }
        std::size_t remaining_size = size;
        std::size_t page_index = addr >> DUFOLIUM_PAGEBITS;
        std::size_t page_offset = addr & DUFOLIUM_PAGEMASK;
        bool user_accessible = true;

        current_page_table->entries.CommitRegion(page_index, page_index + (size >> DUFOLIUM_PAGEBITS) + 1);
        while (remaining_size != 0) {
            const std::size_t copy_amount = (std::min)(std::size_t(DUFOLIUM_PAGESIZE) - page_offset, remaining_size);
            const auto current_vaddr = u64((page_index << DUFOLIUM_PAGEBITS) + page_offset);
            const auto [pointer, type, _] = current_page_table->entries.GetUnchecked(page_index).PointerTypeBlock();
            switch (type) {
            case Common::PageType::Unmapped: {
                user_accessible = false;
                on_unmapped(offset, copy_amount, current_vaddr);
                break;
            }
            case Common::PageType::Memory: {
                u8* mem_ptr = reinterpret_cast<u8*>(pointer + page_offset + (page_index << DUFOLIUM_PAGEBITS));
                on_memory(offset, copy_amount, mem_ptr);
                break;
            }
            case Common::PageType::DebugMemory: {
                u8* const mem_ptr = GetPointerFromDebugMemory(current_vaddr);
                on_memory(offset, copy_amount, mem_ptr);
                break;
            }
            case Common::PageType::RasterizerCachedMemory: {
                u8* const host_ptr = GetPointerFromRasterizerCachedMemory(current_vaddr);
                on_rasterizer(current_vaddr, offset, copy_amount, host_ptr);
                break;
            }
            default:
                UNREACHABLE();
            }
            page_index++;
            page_offset = 0;
            offset += copy_amount;
            remaining_size -= copy_amount;
        }
        return user_accessible;
    }

    bool ReadBlockImpl(const Common::ProcessAddress addr, void* buffer, const std::size_t size, bool unsafe) {
        return WalkBlock(addr, size,
        [addr, size, &buffer](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(addr), size);
            std::memset(reinterpret_cast<u8*>(buffer) + offset, 0, copy_amount);
        },
        [&](const std::size_t offset, const std::size_t copy_amount, const u8* const ptr) {
            std::memcpy(reinterpret_cast<u8*>(buffer) + offset, ptr, copy_amount);
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, const u8* const ptr) {
            if (!unsafe) {
                HandleRasterizerDownload(GetInteger(current_vaddr), copy_amount);
            }
            std::memcpy(reinterpret_cast<u8*>(buffer) + offset, ptr, copy_amount);
        });
    }

    [[nodiscard]] inline const u8* GetSpan(const VAddr addr, const std::size_t size) const noexcept {
        const auto first = current_page_table->entries[addr >> DUFOLIUM_PAGEBITS].Block();
        const auto last = current_page_table->entries[(addr + size) >> DUFOLIUM_PAGEBITS].Block();
        if (Common::PageTable::PageEntryData::CanFastSpan(first, last)) {
            return GetPointerSilent(addr);
        }
        if (first != Common::PageTable::PageEntryData::INVALID_BLOCK_ID &&
            last != Common::PageTable::PageEntryData::INVALID_BLOCK_ID) {
            return nullptr;
        }
        return GetContiguousSpan(addr, size);
    }
    [[nodiscard]] inline u8* GetSpan(const VAddr addr, const std::size_t size) noexcept {
        const auto first = current_page_table->entries[addr >> DUFOLIUM_PAGEBITS].Block();
        const auto last = current_page_table->entries[(addr + size) >> DUFOLIUM_PAGEBITS].Block();
        if (Common::PageTable::PageEntryData::CanFastSpan(first, last)) {
            return GetPointerSilent(addr);
        }
        if (first != Common::PageTable::PageEntryData::INVALID_BLOCK_ID &&
            last != Common::PageTable::PageEntryData::INVALID_BLOCK_ID) {
            return nullptr;
        }
        return GetContiguousSpan(addr, size);
    }

    bool WriteBlockImpl(const Common::ProcessAddress addr, const void* buffer, const std::size_t size, bool unsafe) {
        return WalkBlock(addr, size,
        [addr, size](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(addr), size);
        },
        [&](const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            std::memcpy(ptr, reinterpret_cast<u8 const*>(buffer) + offset, copy_amount);
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            if (!unsafe) {
                HandleRasterizerWrite(GetInteger(current_vaddr), copy_amount);
            } else {
                // The caches aren't told, but equal constant buffer data must be.
                VideoCommon::Nx2FastDraw::BeginMemoryChange();
            }
            std::memcpy(ptr, reinterpret_cast<u8 const*>(buffer) + offset, copy_amount);
            EndRasterizerWrite();
        });
    }

    bool ZeroBlock(const Common::ProcessAddress addr, const std::size_t size) {
        return WalkBlock(addr, size,
        [addr, size](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(addr), size);
        },
        [=](const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            std::memset(ptr, 0, copy_amount);
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            HandleRasterizerWrite(GetInteger(current_vaddr), copy_amount);
            std::memset(ptr, 0, copy_amount);
            EndRasterizerWrite();
        });
    }

    bool CopyBlock(Common::ProcessAddress dest_addr, Common::ProcessAddress src_addr, const std::size_t size) {
        return WalkBlock(dest_addr, size,
        [&](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
            LOG_ERROR(HW_Memory, "Unmapped @ {:#016x} (start address = {:#016x}, size = {})", GetInteger(current_vaddr), GetInteger(src_addr), size);
            ZeroBlock(dest_addr + offset, copy_amount);
        },
        [&](const std::size_t offset, const std::size_t copy_amount, const u8* const ptr) {
            WriteBlockImpl(dest_addr + offset, ptr, copy_amount, false);
        },
        [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const ptr) {
            HandleRasterizerDownload(GetInteger(current_vaddr), copy_amount);
            WriteBlockImpl(dest_addr + offset, ptr, copy_amount, false);
        });
    }

    template <typename Callback>
    Result PerformCacheOperation(Common::ProcessAddress dest_addr, std::size_t size, Callback&& cb) {
        bool had_unmapped = false;
        WalkBlock(dest_addr, size,
            [&](const std::size_t offset, const std::size_t copy_amount, const Common::ProcessAddress current_vaddr) {
                LOG_ERROR(HW_Memory, "Unmapped @ {:#018X}", GetInteger(current_vaddr));
                had_unmapped = true;
            },
            [](const std::size_t offset, const std::size_t copy_amount, u8* const host_ptr) {},
            [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t copy_amount, u8* const host_ptr) { cb(current_vaddr, offset, copy_amount); }
        );
        return had_unmapped ? Kernel::ResultInvalidCurrentMemory : ResultSuccess;
    }

    Result InvalidateDataCache(Common::ProcessAddress dest_addr, std::size_t size) {
        auto on_rasterizer = [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t block_size) {
            // dc ivac: Invalidate to point of coherency
            // GPU flush -> CPU invalidate
            HandleRasterizerDownload(GetInteger(current_vaddr), block_size);
        };
        return PerformCacheOperation(dest_addr, size, on_rasterizer);
    }

    Result StoreDataCache(Common::ProcessAddress dest_addr, std::size_t size) {
        auto on_rasterizer = [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t block_size) {
            // dc cvac: Store to point of coherency
            // CPU flush -> GPU invalidate
            HandleRasterizerWrite(GetInteger(current_vaddr), block_size);
            EndRasterizerWrite();
        };
        return PerformCacheOperation(dest_addr, size, on_rasterizer);
    }

    Result FlushDataCache(Common::ProcessAddress dest_addr, std::size_t size) {
        auto on_rasterizer = [&](const Common::ProcessAddress current_vaddr, const std::size_t offset, const std::size_t block_size) {
            // dc civac: Store to point of coherency, and invalidate from cache
            // CPU flush -> GPU invalidate
            HandleRasterizerWrite(GetInteger(current_vaddr), block_size);
            EndRasterizerWrite();
        };
        return PerformCacheOperation(dest_addr, size, on_rasterizer);
    }

    void MarkRegionDebug(u64 vaddr, u64 size, bool debug) {
        if (vaddr == 0 || !AddressSpaceContains(*current_page_table, vaddr, size)) {
            return;
        }

        if (current_page_table->fastmem_arena) {
            const auto perm{debug ? Common::MemoryPermission{}
                                  : Common::MemoryPermission::ReadWrite};
            host_buffer->Protect(vaddr, size, perm, Common::MapCaller::RegionDebug);
        }

        // Iterate over a contiguous CPU address space, marking/unmarking the region.
        // The region is at a granularity of CPU pages.

        const u64 num_pages = ((vaddr + size - 1) >> DUFOLIUM_PAGEBITS) - (vaddr >> DUFOLIUM_PAGEBITS) + 1;

        current_page_table->entries.CommitRegion(vaddr >> DUFOLIUM_PAGEBITS, (vaddr >> DUFOLIUM_PAGEBITS) + num_pages);
        for (u64 i = 0; i < num_pages; ++i, vaddr += DUFOLIUM_PAGESIZE) {
            auto& entry = current_page_table->entries.GetUnchecked(vaddr >> DUFOLIUM_PAGEBITS);
            const auto [pointer, type, block] = entry.PointerTypeBlock(true);
            if (debug) {
                // Switch page type to debug if now debug
                switch (type) {
                case Common::PageType::Unmapped:
                    ASSERT(false && "Attempted to mark unmapped pages as debug");
                    break;
                case Common::PageType::RasterizerCachedMemory:
                case Common::PageType::DebugMemory:
                    // Page is already marked.
                    break;
                case Common::PageType::Memory:
                    entry.MarkDebug(pointer, block);
                    break;
                default:
                    UNREACHABLE();
                }
            } else {
                // Switch page type to non-debug if now non-debug
                switch (type) {
                case Common::PageType::Unmapped:
                    ASSERT(false && "Attempted to mark unmapped pages as non-debug");
                    break;
                case Common::PageType::RasterizerCachedMemory:
                case Common::PageType::Memory:
                    // Don't mess with already non-debug or rasterizer memory.
                    break;
                case Common::PageType::DebugMemory: {
                    entry.Store(false, Common::PageType::Memory, block, pointer);
                    break;
                }
                default:
                    UNREACHABLE();
                }
            }
        }
    }

    /// Pages a cache counts but whose write protection could not be set: reported written at
    /// the next gather, which protects them again if it can.
    void QueueUnprotectedPages(u64 vaddr, u64 size) {
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        static std::atomic<u64> queued_pages{};
        Common::ScratchBuffer<u32> scratch;
        std::vector<DAddr> pages;
        const u64 end = vaddr + size;
        for (u64 page = vaddr & ~u64{DUFOLIUM_PAGEMASK}; page < end; page += DUFOLIUM_PAGESIZE) {
            u8* const p = GetPointerSilent(Common::ProcessAddress{page});
            if (p == nullptr || !gpu_device_memory->IsPhysicalPointer(p)) {
                continue;
            }
            gpu_device_memory->ApplyOpOnPointer(p, scratch, [&](DAddr address) {
                pages.push_back(address & ~DAddr{DUFOLIUM_PAGEMASK});
            });
        }
        {
            auto& queue = nce_dirty[0];
            std::scoped_lock lock{queue.mutex};
            queue.pages.insert(queue.pages.end(), pages.begin(), pages.end());
            nce_queued.fetch_add(pages.size(), std::memory_order_release);
        }
        LOG_WARNING(HW_Memory,
                    "Cache protection not set for {:#x} size {:#x}: {} device pages will be "
                    "reported written at the next gather ({} so far)",
                    vaddr, size, pages.size(), queued_pages.fetch_add(pages.size()) + pages.size());
    }

    void RasterizerMarkRegionCached(u64 vaddr, u64 size, bool cached) {
        if (vaddr == 0 || !AddressSpaceContains(*current_page_table, vaddr, size)) {
            return;
        }
        const u64 vaddr_begin = vaddr;

        if (current_page_table->fastmem_arena) {
            Common::MemoryPermission perm{};
            // DUFOLIUM_NO_REACTIVE=1 drops the read traps on Switch 2 programs. Opt-in: without
            // them a CPU read of GPU-written memory can see stale data.
            static const bool nx2_no_reactive = [] {
                const char* value = std::getenv("DUFOLIUM_NO_REACTIVE");
                return value != nullptr && value[0] == '1';
            }();
            const bool reactive_flushing =
                Settings::ReactiveFlushingEnabled() &&
                !(nx2_no_reactive && Settings::CurrentProgramIsSwitch2());
            if (!reactive_flushing || !cached) {
                perm |= Common::MemoryPermission::Read;
            }
            if (!cached) {
                perm |= Common::MemoryPermission::Write;
            }
            // DUFOLIUM_PERF_PROTECT_SURVIVE: where a cache's protection could not be set, the
            // pages go to the gathered-write queue, as after a deferred write fault: the next
            // gather reports them written to the caches and tries the protection again.
            if (!host_buffer->Protect(vaddr, size, perm, Common::MapCaller::RegionCached, cached)) [[unlikely]] {
                QueueUnprotectedPages(vaddr, size);
            }
            if (cached && perm != Common::MemoryPermission{}) {
                ProtectArmedPages(vaddr, size);
            }
        }

        // Iterate over a contiguous CPU address space, which corresponds to the specified GPU
        // address space, marking the region as un/cached. The region is marked un/cached at a
        // granularity of CPU pages, hence why we iterate on a CPU page basis (note: GPU page size
        // is different). This assumes the specified GPU address region is contiguous as well.

        const u64 num_pages = ((vaddr + size - 1) >> DUFOLIUM_PAGEBITS) - (vaddr >> DUFOLIUM_PAGEBITS) + 1;
        current_page_table->entries.CommitRegion(vaddr >> DUFOLIUM_PAGEBITS, (vaddr >> DUFOLIUM_PAGEBITS) + num_pages);
        for (u64 i = 0; i < num_pages; ++i, vaddr += DUFOLIUM_PAGESIZE) {
            auto& entry = current_page_table->entries.GetUnchecked(vaddr >> DUFOLIUM_PAGEBITS);
            const Common::PageType page_type = entry.Type();
            if (cached) {
                // Switch page type to cached if now cached
                switch (page_type) {
                case Common::PageType::Unmapped:
                    // It is not necessary for a process to have this region mapped into its address
                    // space, for example, a system module need not have a VRAM mapping.
                    break;
                case Common::PageType::DebugMemory:
                case Common::PageType::Memory:
                    entry.MarkRasterizerCached();
                    break;
                case Common::PageType::RasterizerCachedMemory:
                    // There can be more than one GPU region mapped per CPU region, so it's common
                    // that this area is already marked as cached.
                    break;
                default:
                    UNREACHABLE();
                }
            } else {
                // Switch page type to uncached if now uncached
                switch (page_type) {
                case Common::PageType::Unmapped: // NOLINT(bugprone-branch-clone)
                    // It is not necessary for a process to have this region mapped into its address
                    // space, for example, a system module need not have a VRAM mapping.
                    break;
                case Common::PageType::DebugMemory:
                case Common::PageType::Memory:
                    // There can be more than one GPU region mapped per CPU region, so it's common
                    // that this area is already unmarked as cached.
                    break;
                case Common::PageType::RasterizerCachedMemory: {
                    if (auto [ptr, _, block] = entry.PointerTypeBlock(true); ptr == 0) {
                        // It's possible that this function has been called while updating the
                        // pagetable after unmapping a VMA. In that case the underlying VMA will no
                        // longer exist, and we should just leave the pagetable entry blank.
                        entry.Store(false, Common::PageType::Unmapped, block, 0);
                    } else {
                        entry.Store(false, Common::PageType::Memory, block, ptr);
                    }
                    break;
                }
                default:
                    UNREACHABLE();
                }
            }
        }
        // After the page types changed: either an arm that is scanning sees the new type, or this
        // load sees it scanning and the hook waits for it on the census mutex.
        if (TexelCensusRequested()) [[unlikely]] {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (texel_census_arming.load(std::memory_order_seq_cst) != 0 ||
                texel_census_runs_armed.load(std::memory_order_seq_cst) != 0) {
                TexelCensusRegionCached(vaddr_begin, size, cached);
            }
        }
    }

    /// Read traps replace reactive flushing's blanket read protection of every cached page: only
    /// pages the GPU writes are protected, and each one only until its first read
    /// (DUFOLIUM_READ_TRAPS=0 turns them off). Under NCE they need its loads handled as reads
    /// (NceReadsEnabled), else every fault is taken as a write.
    bool ReadTrapsEnabled() const {
        static const bool disabled = [] {
            const char* value = std::getenv("DUFOLIUM_READ_TRAPS");
            return value != nullptr && value[0] == '0';
        }();
        return !disabled && current_page_table->fastmem_arena &&
               !Settings::ReactiveFlushingEnabled() &&
               (Settings::values.cpu_backend.GetValue() != Settings::CpuBackend::Nce ||
                NceReadsEnabled());
    }

    /// NCE takes a guest load from a GPU-cached page as a read, as a JIT's slow path does: the
    /// GPU's data is downloaded and the page handed to the CPU for reading only. Taken as a
    /// write, the load threw away what the GPU had drawn there and re-uploaded guest memory over
    /// it (a game's sky was solid black on phones). On for that game only, the one it was
    /// measured on; DUFOLIUM_NCE_READS=0 turns it off, =1 turns it on for every game.
    static bool NceReadsEnabled() {
        static constexpr Common::TitleKey SkyReadbackTitle{0xb8e0847b63e43e94ULL};
        static const int forced = [] {
            const char* value = std::getenv("DUFOLIUM_NCE_READS");
            return value == nullptr ? -1 : (value[0] == '0' ? 0 : 1);
        }();
        if (forced == 1) {
            return true;
        }
        if (forced == -1 && Settings::GetCurrentProgramID() == SkyReadbackTitle) {
            DUFOLIUM_TITLE_PATH_ENGAGED("NCE reads for one title");
            return true;
        }
        return false;
    }

    bool PageIsRasterizerCached(u64 base) const {
        return AddressSpaceContains(*current_page_table, base, DUFOLIUM_PAGESIZE) &&
               std::as_const(current_page_table->entries)[base >> DUFOLIUM_PAGEBITS].Type() ==
                   Common::PageType::RasterizerCachedMemory;
    }

    bool HandleNceRead(u64 vaddr) {
        if (!current_page_table->fastmem_arena || !NceReadsEnabled()) {
            return false;
        }
        const u64 base = Common::AlignDown(vaddr, DUFOLIUM_PAGESIZE);
        if (!PageIsRasterizerCached(base)) {
            return false;
        }
        HandleRasterizerDownload(base, DUFOLIUM_PAGESIZE);
        DisarmReadTraps(base, DUFOLIUM_PAGESIZE);
        nce_reads_handled.fetch_add(1, std::memory_order_relaxed);
        std::scoped_lock lk{nce_read_mutex};
        if (!PageIsRasterizerCached(base)) {
            // Handed back to the CPU meanwhile: its permissions are already the CPU's.
            return true;
        }
        // Writes stay trapped, so the GPU caches still see them.
        host_buffer->Protect(base, DUFOLIUM_PAGESIZE, Common::MemoryPermission::Read, Common::MapCaller::NceReadTrap);
        if (Settings::ReactiveFlushingEnabled()) {
            // Reactive flushing reads every GPU write: take the page back at the next present.
            nce_read_pages.push_back(base);
        }
        return true;
    }

    /// Takes read permission back from the pages HandleNceRead handed out, so that the GPU's later
    /// writes reach the CPU's next reads (reactive flushing only, once per present).
    void ReprotectNceReads() {
        std::scoped_lock lk{nce_read_mutex};
        for (const u64 base : nce_read_pages) {
            if (PageIsRasterizerCached(base)) {
                host_buffer->Protect(base, DUFOLIUM_PAGESIZE, Common::MemoryPermission{}, Common::MapCaller::NceReadReprotect);
            }
        }
        nce_read_pages.clear();
    }

    void RasterizerArmReadTraps(u64 vaddr, u64 size) {
        // Clean cached read areas also need invalidation when reactive flushing is enabled.
        read_trap_generation.fetch_add(1, std::memory_order_release);
        if (vaddr == 0 || size == 0 || !AddressSpaceContains(*current_page_table, vaddr, size) ||
            !ReadTrapsEnabled()) {
            return;
        }
        const u64 page_end = ((vaddr + size - 1) >> DUFOLIUM_PAGEBITS) + 1;
        std::scoped_lock lk{read_trap_mutex};
        u64 run_begin = 0;
        u64 run_pages = 0;
        const auto protect_run = [&] {
            if (run_pages > 0) {
                // Reads that hit a cached read area must not skip the flush of a new trap.
                read_trap_generation.fetch_add(1, std::memory_order_release);
                host_buffer->Protect(run_begin << DUFOLIUM_PAGEBITS, run_pages << DUFOLIUM_PAGEBITS,
                                     Common::MemoryPermission{}, Common::MapCaller::ReadTrapArm);
                run_pages = 0;
            }
        };
        for (u64 page = vaddr >> DUFOLIUM_PAGEBITS; page != page_end; ++page) {
            const bool cached = std::as_const(current_page_table->entries)[page].Type() ==
                                Common::PageType::RasterizerCachedMemory;
            armed_read_trap_count.fetch_add(1, std::memory_order_relaxed);
            if (!cached || !armed_read_traps.insert(page).second) {
                armed_read_trap_count.fetch_sub(1, std::memory_order_relaxed);
                protect_run();
                continue;
            }
            if (run_pages == 0) {
                run_begin = page;
            }
            ++run_pages;
        }
        protect_run();
    }

    bool ReadTrapArmed(u64 vaddr, u64 size) {
        if (armed_read_trap_count.load(std::memory_order_relaxed) == 0) {
            return false;
        }
        std::scoped_lock lk{read_trap_mutex};
        const auto it = armed_read_traps.lower_bound(vaddr >> DUFOLIUM_PAGEBITS);
        return it != armed_read_traps.end() && *it <= ((vaddr + size - 1) >> DUFOLIUM_PAGEBITS);
    }

    /// Takes read permission away again from armed pages that were just cached again.
    void ProtectArmedPages(u64 vaddr, u64 size) {
        if (armed_read_trap_count.load(std::memory_order_relaxed) == 0) {
            return;
        }
        std::scoped_lock lk{read_trap_mutex};
        const u64 page_end = ((vaddr + size - 1) >> DUFOLIUM_PAGEBITS) + 1;
        for (auto it = armed_read_traps.lower_bound(vaddr >> DUFOLIUM_PAGEBITS);
             it != armed_read_traps.end() && *it < page_end; ++it) {
            host_buffer->Protect(*it << DUFOLIUM_PAGEBITS, DUFOLIUM_PAGESIZE, Common::MemoryPermission{}, Common::MapCaller::ReadTrapProtect);
        }
    }

    /// A slow-path read of a cached page: its trap, if any, has done its job.
    void DisarmReadTraps(u64 vaddr, size_t size) {
        if (armed_read_trap_count.load(std::memory_order_relaxed) == 0) {
            return;
        }
        std::scoped_lock lk{read_trap_mutex};
        const u64 page_end = ((vaddr + size - 1) >> DUFOLIUM_PAGEBITS) + 1;
        auto it = armed_read_traps.lower_bound(vaddr >> DUFOLIUM_PAGEBITS);
        while (it != armed_read_traps.end() && *it < page_end) {
            // Still cached (this read came through the rasterizer path): writes stay trapped.
            host_buffer->Protect(*it << DUFOLIUM_PAGEBITS, DUFOLIUM_PAGESIZE,
                                 Common::MemoryPermission::Read, Common::MapCaller::ReadTrapDisarm);
            it = armed_read_traps.erase(it);
            armed_read_trap_count.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    /// DUFOLIUM_TEST_TEXEL_READ_CENSUS=1 (meter, test only): which guest CPU code reads a
    /// texture's guest copy after its upload, and how long after. Each uploaded image's cached
    /// pages lose read permission (writes were already trapped); the first guest load from any of
    /// them is counted with its age and pc, and the whole image range gets read permission back.
    /// Only where cached pages are readable today (NCE, no reactive flushing, no read traps, no
    /// NCE reads), so no other path takes these faults. Host threads read through the backing
    /// mapping and are not counted.
    struct TexelCensusRun {
        u64 end_page;
        u64 arm_ns;
    };

    static u64 CensusNowNs() {
        return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count());
    }

    static bool TexelCensusRequested() {
        static const bool requested = [] {
            const char* value = std::getenv("DUFOLIUM_TEST_TEXEL_READ_CENSUS");
            return value != nullptr && value[0] == '1';
        }();
        return requested;
    }

    bool TexelCensusActive() {
        if (!TexelCensusRequested() || current_page_table == nullptr) {
            return false;
        }
        const bool fastmem = current_page_table->fastmem_arena != nullptr;
        const bool nce = Settings::values.cpu_backend.GetValue() == Settings::CpuBackend::Nce;
        const bool reactive = Settings::ReactiveFlushingEnabled();
        const bool read_traps = ReadTrapsEnabled();
        const bool nce_reads = NceReadsEnabled();
        const bool active = fastmem && nce && !reactive && !read_traps && !nce_reads;
        if (!texel_census_echoed.exchange(true, std::memory_order_relaxed)) {
            LOG_INFO(HW_Memory,
                     "Texel read census (DUFOLIUM_TEST_TEXEL_READ_CENSUS=1): {} (fastmem {}, NCE "
                     "{}, reactive flushing {}, read traps {}, NCE reads {})",
                     active ? "on" : "off, needs fastmem + NCE and no other read trapping",
                     fastmem ? 1 : 0, nce ? 1 : 0, reactive ? 1 : 0, read_traps ? 1 : 0,
                     nce_reads ? 1 : 0);
        }
        return active;
    }

    /// Protects the pages of [begin_page, end_page) whose type is `type` with perm, run by run.
    void TexelCensusProtectCached(u64 begin_page, u64 end_page, Common::MemoryPermission perm,
                                  Common::PageType type =
                                      Common::PageType::RasterizerCachedMemory) {
        u64 run_begin = 0;
        u64 run_pages = 0;
        const auto flush = [&] {
            if (run_pages != 0) {
                host_buffer->Protect(run_begin << DUFOLIUM_PAGEBITS, run_pages << DUFOLIUM_PAGEBITS,
                                     perm, Common::MapCaller::TexelCensus);
                run_pages = 0;
            }
        };
        for (u64 page = begin_page; page != end_page; ++page) {
            if (!AddressSpaceContains(*current_page_table, page << DUFOLIUM_PAGEBITS,
                                      DUFOLIUM_PAGESIZE) ||
                std::as_const(current_page_table->entries)[page].Type() != type) {
                flush();
                continue;
            }
            if (run_pages == 0) {
                run_begin = page;
            }
            ++run_pages;
        }
        flush();
    }

    void ArmTexelReadCensus(u64 vaddr, u64 size) {
        if (vaddr == 0 || size == 0 || !TexelCensusActive() ||
            !AddressSpaceContains(*current_page_table, vaddr, size)) {
            return;
        }
        const u64 begin_page = vaddr >> DUFOLIUM_PAGEBITS;
        const u64 end_page = ((vaddr + size - 1) >> DUFOLIUM_PAGEBITS) + 1;
        const u64 now = CensusNowNs();
        // Raised before the page scan (see the hook in RasterizerMarkRegionCached).
        texel_census_arming.fetch_add(1, std::memory_order_seq_cst);
        SCOPE_EXIT {
            texel_census_arming.fetch_sub(1, std::memory_order_seq_cst);
        };
        {
            std::scoped_lock lk{texel_census_mutex};
            auto it = texel_census_runs.lower_bound(begin_page);
            const bool overlaps =
                (it != texel_census_runs.end() && it->first < end_page) ||
                (it != texel_census_runs.begin() && std::prev(it)->second.end_page > begin_page);
            if (overlaps) {
                ++texel_census.overlap_skips;
            } else if (texel_census_runs.size() >= TexelCensusMaxRuns) {
                // Each armed run splits the guest mapping: stay far from the mapping limit.
                ++texel_census.cap_skips;
            } else {
                // One run per stretch of cached pages; pages not cached (yet) stay out.
                u64 run_begin = 0;
                u64 run_pages = 0;
                const auto arm_run = [&] {
                    if (run_pages != 0 && texel_census_runs.size() >= TexelCensusMaxRuns) {
                        ++texel_census.cap_skips;
                        run_pages = 0;
                    }
                    if (run_pages != 0) {
                        texel_census_runs.emplace(run_begin,
                                                  TexelCensusRun{run_begin + run_pages, now});
                        host_buffer->Protect(run_begin << DUFOLIUM_PAGEBITS,
                                             run_pages << DUFOLIUM_PAGEBITS,
                                             Common::MemoryPermission{},
                                             Common::MapCaller::TexelCensus);
                        texel_census.armed_pages += run_pages;
                        ++texel_census.armed_runs;
                        texel_census_runs_armed.fetch_add(1, std::memory_order_relaxed);
                        run_pages = 0;
                    }
                };
                for (u64 page = begin_page; page != end_page; ++page) {
                    if (!PageIsRasterizerCached(page << DUFOLIUM_PAGEBITS)) {
                        ++texel_census.uncached_skips;
                        arm_run();
                        continue;
                    }
                    if (run_pages == 0) {
                        run_begin = page;
                    }
                    ++run_pages;
                }
                arm_run();
            }
        }
        MaybeReportTexelCensus(now);
    }

    bool HandleTexelCensusRead(u64 vaddr, u64 pc) {
        if (texel_census_runs_armed.load(std::memory_order_relaxed) == 0) {
            return false;
        }
        const u64 page = vaddr >> DUFOLIUM_PAGEBITS;
        const u64 now = CensusNowNs();
        {
            std::scoped_lock lk{texel_census_mutex};
            auto it = texel_census_runs.upper_bound(page);
            if (it == texel_census_runs.begin()) {
                return false;
            }
            --it;
            if (page >= it->second.end_page) {
                return false;
            }
            const u64 run_begin = it->first;
            const TexelCensusRun run = it->second;
            texel_census_runs.erase(it);
            texel_census_runs_armed.fetch_sub(1, std::memory_order_relaxed);
            // Cached pages of the run are readable again; writes stay trapped.
            TexelCensusProtectCached(run_begin, run.end_page, Common::MemoryPermission::Read);
            if (!PageIsRasterizerCached(page << DUFOLIUM_PAGEBITS)) {
                // Not a texture page any more: its uncached pages get the permission uncaching
                // gives them, and the normal path takes this fault.
                TexelCensusProtectCached(run_begin, run.end_page,
                                         Common::MemoryPermission::ReadWrite,
                                         Common::PageType::Memory);
                ++texel_census.stale_faults;
                return false;
            }
            const u64 age_ms = (now - run.arm_ns) / 1'000'000;
            const size_t bucket = age_ms < 1'000    ? 0
                                  : age_ms < 10'000 ? 1
                                  : age_ms < 60'000 ? 2
                                                    : 3;
            texel_census.read_pages[bucket] += run.end_page - run_begin;
            ++texel_census.read_faults;
            if (texel_census_pcs.size() < 4096 || texel_census_pcs.contains(pc)) {
                ++texel_census_pcs[pc];
            }
        }
        MaybeReportTexelCensus(now);
        return true;
    }

    /// Called at the end of RasterizerMarkRegionCached while runs are armed.
    void TexelCensusRegionCached(u64 vaddr, u64 size, bool cached) {
        const u64 begin_page = vaddr >> DUFOLIUM_PAGEBITS;
        const u64 end_page = ((vaddr + size - 1) >> DUFOLIUM_PAGEBITS) + 1;
        std::scoped_lock lk{texel_census_mutex};
        auto it = texel_census_runs.upper_bound(begin_page);
        if (it != texel_census_runs.begin() && std::prev(it)->second.end_page > begin_page) {
            --it;
        }
        while (it != texel_census_runs.end() && it->first < end_page) {
            const u64 run_begin = it->first;
            const u64 run_end = it->second.end_page;
            const u64 lo = (std::max)(run_begin, begin_page);
            const u64 hi = (std::min)(run_end, end_page);
            if (cached) {
                // Another tracker cached these pages again and gave read permission back.
                host_buffer->Protect(lo << DUFOLIUM_PAGEBITS, (hi - lo) << DUFOLIUM_PAGEBITS,
                                     Common::MemoryPermission{}, Common::MapCaller::TexelCensus);
                ++it;
                continue;
            }
            // Written or no longer tracked before any guest read: the run leaves the census.
            // Uncached pages get the permission the uncaching gave them (an arm may have run
            // between its Protect and its page type change); the rest of the run stays readable.
            texel_census.dropped_pages += run_end - run_begin;
            it = texel_census_runs.erase(it);
            texel_census_runs_armed.fetch_sub(1, std::memory_order_relaxed);
            host_buffer->Protect(lo << DUFOLIUM_PAGEBITS, (hi - lo) << DUFOLIUM_PAGEBITS,
                                 Common::MemoryPermission::ReadWrite,
                                 Common::MapCaller::TexelCensus);
            if (run_begin < lo) {
                TexelCensusProtectCached(run_begin, lo, Common::MemoryPermission::Read);
            }
            if (hi < run_end) {
                TexelCensusProtectCached(hi, run_end, Common::MemoryPermission::Read);
            }
        }
    }

    void MaybeReportTexelCensus(u64 now) {
        u64 next = texel_census_next_report_ns.load(std::memory_order_relaxed);
        if (next == 0) {
            texel_census_next_report_ns.compare_exchange_strong(next, now + 60'000'000'000ULL,
                                                                std::memory_order_relaxed);
            return;
        }
        if (now < next || !texel_census_next_report_ns.compare_exchange_strong(
                              next, now + 60'000'000'000ULL, std::memory_order_relaxed)) {
            return;
        }
        std::scoped_lock lk{texel_census_mutex};
        std::array<u64, 4> unread{};
        u64 unread_runs = 0;
        for (const auto& [begin, run] : texel_census_runs) {
            const u64 age_s = (now - run.arm_ns) / 1'000'000'000ULL;
            const size_t bucket = age_s < 10 ? 0 : age_s < 60 ? 1 : age_s < 300 ? 2 : 3;
            unread[bucket] += run.end_page - begin;
            ++unread_runs;
        }
        std::vector<std::pair<u64, u64>> pcs(texel_census_pcs.begin(), texel_census_pcs.end());
        const size_t top = (std::min)(pcs.size(), size_t{8});
        std::partial_sort(pcs.begin(), pcs.begin() + top, pcs.end(),
                          [](const auto& a, const auto& b) { return a.second > b.second; });
        std::string top_pcs;
        for (size_t i = 0; i < top; ++i) {
            top_pcs += fmt::format("{}{:#x} x{}", i == 0 ? "" : ", ", pcs[i].first, pcs[i].second);
        }
        const auto mib = [](u64 pages) { return (pages << DUFOLIUM_PAGEBITS) >> 20; };
        auto& c = texel_census;
        LOG_INFO(HW_Memory,
                 "Texel read census since boot: armed {} MiB in {} runs ({} overlap skips, {} "
                 "cap skips at {} runs, {} uncached pages skipped); read by guest after upload "
                 "{} MiB in {} faults (age <1 s {}, 1-10 s {}, 10-60 s {}, >60 s {} MiB), {} "
                 "stale faults; dropped unread (written or untracked) {} MiB; unread now {} MiB "
                 "in {} runs (age <10 s {}, 10-60 s {}, 1-5 min {}, >5 min {} MiB); meter holds "
                 "{} KiB; top read pcs: {}",
                 mib(c.armed_pages), c.armed_runs, c.overlap_skips, c.cap_skips,
                 TexelCensusMaxRuns, c.uncached_skips,
                 mib(c.read_pages[0] + c.read_pages[1] + c.read_pages[2] + c.read_pages[3]),
                 c.read_faults, mib(c.read_pages[0]), mib(c.read_pages[1]), mib(c.read_pages[2]),
                 mib(c.read_pages[3]), c.stale_faults, mib(c.dropped_pages),
                 mib(unread[0] + unread[1] + unread[2] + unread[3]), unread_runs, mib(unread[0]),
                 mib(unread[1]), mib(unread[2]), mib(unread[3]),
                 (unread_runs * 64 + texel_census_pcs.size() * 48) >> 10,
                 top_pcs.empty() ? "none" : top_pcs);
    }

    /**
     * Maps a region of pages as a specific type.
     *
     * @param page_table The page table to use to perform the mapping.
     * @param base       The base address to begin mapping at.
     * @param size       The total size of the range in bytes.
     * @param target     The target address to begin mapping from.
     * @param type       The page type to map the memory as.
     */
    void MapPages(Common::PageTable& page_table, Common::ProcessAddress base_address, u64 size,
                  Common::PhysicalAddress target, Common::PageType type) {
        auto base = GetInteger(base_address);

        LOG_DEBUG(HW_Memory, "Mapping {:016X} onto {:016X}-{:016X}", GetInteger(target),
                  base * DUFOLIUM_PAGESIZE, (base + size) * DUFOLIUM_PAGESIZE);

        const auto end = base + size;
        ASSERT_MSG(end <= page_table.entries.size(), "out of range mapping at {:016X}", base + page_table.entries.size());

        if (!target) {
            ASSERT_MSG(type != Common::PageType::Memory,
                       "Mapping memory page without a pointer @ {:016x}", base * DUFOLIUM_PAGESIZE);

            page_table.entries.ZeroRegion(base, end);
        } else {
            u64 mapping_id = block_count.load(std::memory_order_relaxed);
            constexpr u64 exhausted_count =
                u64{Common::PageTable::PageEntryData::INVALID_BLOCK_ID} + 1;
            while (mapping_id < exhausted_count &&
                   !block_count.compare_exchange_weak(mapping_id, mapping_id + 1,
                                                      std::memory_order_relaxed)) {
            }
            const u16 current_block =
                Common::PageTable::PageEntryData::BlockIdForMapping(mapping_id);
            if (mapping_id == Common::PageTable::PageEntryData::INVALID_BLOCK_ID) {
                LOG_WARNING(HW_Memory,
                            "Page table block ids are exhausted; validating spans page by page");
            }

            page_table.entries.CommitRegion(base, end);
            while (base != end) {
                auto host_ptr = reinterpret_cast<u64>(system.DeviceMemory().GetPointer<u8>(target)) - (base << DUFOLIUM_PAGEBITS);;
                auto& entry = page_table.entries.GetUnchecked(base);

                entry.Store(false, type, current_block, host_ptr);
                ASSERT_MSG(page_table.entries[base].Pointer(),
                           "memory mapping base yield a nullptr within the table");

                base += 1;
                target += DUFOLIUM_PAGESIZE;
            }
        }
    }

    template<typename F, typename G>
    [[nodiscard]] u8* GetPointerImpl(u64 vaddr, F&& on_unmapped, G&& on_rasterizer) const {
        // AARCH64 masks the upper 16 bit of all memory accesses
        vaddr &= 0xffffffffffffULL;
        if (AddressSpaceContains(*current_page_table, vaddr, 1)) [[likely]] {
            // Avoid adding any extra logic to this fast-path block
            const auto raw = current_page_table->entries[vaddr >> DUFOLIUM_PAGEBITS].Raw();
            if (auto pointer = Common::PageTable::PageEntryData::ExtractPointer(raw); pointer) [[likely]] {
                return reinterpret_cast<u8*>(pointer + vaddr);
            } else {
                switch (static_cast<Common::PageType>(raw.type)) {
                case Common::PageType::Memory:
                    ASSERT_MSG(false, "Mapped memory page without a pointer @ {:#016x}", vaddr);
                    return nullptr;
                case Common::PageType::DebugMemory:
                    return GetPointerFromDebugMemory(vaddr);
                case Common::PageType::RasterizerCachedMemory: {
                    u8* const host_ptr{GetPointerFromRasterizerCachedMemory(vaddr)};
                    on_rasterizer();
                    return host_ptr;
                }
                case Common::PageType::Unmapped: [[unlikely]] {
                    on_unmapped();
                    return nullptr;
                }
                default:
                    UNREACHABLE();
                }
                return nullptr;
            }
        } else {
            on_unmapped();
            return nullptr;
        }
    }

    [[nodiscard]] u8* GetPointer(const Common::ProcessAddress vaddr) const {
        return GetPointerImpl(
            GetInteger(vaddr),
            [vaddr]() {
                LOG_ERROR(HW_Memory, "Unmapped GetPointer @ {:#016x}", GetInteger(vaddr));
            },
            []() {});
    }

    [[nodiscard]] u8* GetPointerSilent(const Common::ProcessAddress vaddr) const {
        return GetPointerImpl(
            GetInteger(vaddr), []() {}, []() {});
    }

    [[nodiscard]] u8* GetContiguousSpan(VAddr addr, std::size_t size) const noexcept {
        u8* const base = GetPointerSilent(addr);
        if (base == nullptr) {
            return nullptr;
        }

        const VAddr end = addr + size;
        const VAddr first_page = ((addr >> DUFOLIUM_PAGEBITS) + 1) << DUFOLIUM_PAGEBITS;
        const std::uintptr_t base_ptr = reinterpret_cast<std::uintptr_t>(base);
        for (VAddr page = first_page; page < end; page += DUFOLIUM_PAGESIZE) {
            const std::uintptr_t expected = base_ptr + (page - addr);
            if (reinterpret_cast<std::uintptr_t>(GetPointerSilent(page)) != expected) {
                return nullptr;
            }
        }
        return base;
    }

    /// @brief Reads a particular data type out of memory at the given virtual address.
    /// @param vaddr The virtual address to read the data type from.
    /// @tparam T The data type to read out of memory.
    /// @returns The instance of T read from the specified virtual address.
    template <typename T>
    inline T Read(Common::ProcessAddress vaddr) noexcept requires(std::is_trivially_copyable_v<T>) {
        const u64 addr = GetInteger(vaddr);
        if (auto const ptr = GetPointerImpl(addr, [addr]() {
            // A guest spinning on a bad pointer reads unmapped memory tens of thousands of times
            // a second: keep the first ones and then a sample.
            static std::atomic<u64> unmapped_reads{};
            if (const u64 count = unmapped_reads.fetch_add(1); count < 1000 || count % 100000 == 0) {
                LOG_ERROR(HW_Memory, "Unmapped Read{} @ {:#016x} (#{})", sizeof(T) * 8, addr, count);
            }
            ++UnmappedReadFlag();
        }, [&]() {
            if (!ReadTrapsEnabled() || ReadTrapArmed(addr & 0xffffffffffffULL, sizeof(T))) {
                HandleRasterizerDownload(addr, sizeof(T));
            }
        }); ptr) [[likely]] {
            // It may be tempting to rewrite this particular section to use "reinterpret_cast";
            // afterall, it's trivially copyable so surely it can be copied ov- Alignment.
            // Remember, alignment. memcpy() will deal with all the alignment extremely fast.
            T result{};
            std::memcpy(&result, ptr, sizeof(T));
            return result;
        }
        return T{};
    }

    /// @brief Writes a particular data type to memory at the given virtual address.
    /// @param vaddr The virtual address to write the data type to.
    /// @tparam T The data type to write to memory.
    template <typename T>
    inline void Write(Common::ProcessAddress vaddr, const T data) noexcept requires(std::is_trivially_copyable_v<T>) {
        const u64 addr = GetInteger(vaddr);
        bool rasterizer_write = false;
        if (auto const ptr = GetPointerImpl(addr, [addr, data]() {
            LOG_ERROR(HW_Memory, "Unmapped Write{} @ {:#016x} = {:#016x}", sizeof(T) * 8, addr, u64(data));
        }, [&]() { HandleRasterizerWrite(addr, sizeof(T)); rasterizer_write = true; }); ptr) [[likely]]
            std::memcpy(ptr, &data, sizeof(T));
        if (rasterizer_write) [[unlikely]] {
            EndRasterizerWrite();
        }
    }

    template <typename T>
    bool WriteExclusive(Common::ProcessAddress vaddr, const T data, const T expected) {
        bool rasterizer_write = false;
        u8* const ptr = GetPointerImpl(
            GetInteger(vaddr),
            [vaddr, data]() {
                LOG_ERROR(HW_Memory, "Unmapped WriteExclusive{} @ {:#016x} = {:#016x}",
                          sizeof(T) * 8, GetInteger(vaddr), static_cast<u64>(data));
            },
            [&]() {
                HandleRasterizerWrite(GetInteger(vaddr), sizeof(T));
                rasterizer_write = true;
            });
        SCOPE_EXIT {
            if (rasterizer_write) {
                EndRasterizerWrite();
            }
        };
        if (ptr) {
            return Common::AtomicCompareAndSwap(reinterpret_cast<T*>(ptr), data, expected);
        }
        return true;
    }

    bool WriteExclusive128(Common::ProcessAddress vaddr, const u128 data, const u128 expected) {
        bool rasterizer_write = false;
        u8* const ptr = GetPointerImpl(
            GetInteger(vaddr),
            [vaddr, data]() {
                LOG_ERROR(HW_Memory, "Unmapped WriteExclusive128 @ {:#016x} = {:#016x}{:016X}",
                          GetInteger(vaddr), static_cast<u64>(data[1]), static_cast<u64>(data[0]));
            },
            [&]() {
                HandleRasterizerWrite(GetInteger(vaddr), sizeof(u128));
                rasterizer_write = true;
            });
        SCOPE_EXIT {
            if (rasterizer_write) {
                EndRasterizerWrite();
            }
        };
        if (ptr) {
            return Common::AtomicCompareAndSwap(reinterpret_cast<u64*>(ptr), data, expected);
        }
        return true;
    }

    /// A rasterizer-cached page whose host pointer is outside the emulated physical memory has no
    /// device address to flush or invalidate (its lookup used to read far out of bounds).
    void ReportForeignPointer(VAddr v_address, const u8* p) const {
        static std::atomic<u32> reported{};
        if (reported.fetch_add(1, std::memory_order_relaxed) >= 16) {
            return;
        }
        const auto raw =
            current_page_table->entries[(v_address & 0xffffffffffffULL) >> DUFOLIUM_PAGEBITS].Raw();
        LOG_ERROR(HW_Memory,
                  "Rasterizer access at {:#x}: host pointer {} is outside the emulated physical "
                  "memory at {} (page type {}, block {})",
                  v_address, fmt::ptr(p),
                  fmt::ptr(system.DeviceMemory().buffer.BackingBasePointer()),
                  static_cast<u32>(raw.type), static_cast<u32>(raw.block));
    }

    void HandleRasterizerDownload(VAddr v_address, size_t size) {
        const auto* p = GetPointerImpl(
            v_address, []() {}, []() {});
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        if (!gpu_device_memory->IsPhysicalPointer(p)) [[unlikely]] {
            ReportForeignPointer(v_address, p);
            return;
        }
        const size_t core = system.GetCurrentHostThreadID();
        if (core >= Core::Hardware::NUM_CPU_CORES) {
            // A service thread has no slot in the arrays below, and it does not use a slot of a
            // core. It keeps no area, so it asks on each read.
            if (static std::atomic_flag logged; !logged.test_and_set(std::memory_order_relaxed)) {
                LOG_INFO(HW_Memory, "Read of cached guest memory from a thread that is not a core");
            }
            Common::ScratchBuffer<u32> scratch;
            gpu_device_memory->ApplyOpOnPointer(p, scratch, [&](DAddr address) {
                DisarmReadTraps(v_address, size);
                (void)system.GPU().OnCPURead(address, size);
            });
            return;
        }
        auto& current_area = rasterizer_read_areas[core];
        if (const u64 generation = read_trap_generation.load(std::memory_order_acquire);
            read_area_generations[core] != generation) {
            current_area = {};
            read_area_generations[core] = generation;
        }
        gpu_device_memory->ApplyOpOnPointer(p, scratch_buffers[core], [&](DAddr address) {
            const DAddr end_address = address + size;
            if (current_area.start_address <= address && end_address <= current_area.end_address)
                [[likely]] {
                return;
            }
            DisarmReadTraps(v_address, size);
            current_area = system.GPU().OnCPURead(address, size);
        });
    }

    /// Callers store the bytes after this and call EndRasterizerWrite once they landed.
    void HandleRasterizerWrite(VAddr v_address, size_t size) {
        VideoCommon::Nx2FastDraw::BeginMemoryChange();
        const auto* p = GetPointerImpl(
            v_address, []() {}, []() {});
        constexpr size_t sys_core = Core::Hardware::NUM_CPU_CORES - 1;
        const size_t core = (std::min)(system.GetCurrentHostThreadID(),
                                     sys_core); // any other calls threads go to syscore.
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        if (!gpu_device_memory->IsPhysicalPointer(p)) [[unlikely]] {
            ReportForeignPointer(v_address, p);
            return;
        }
        // Guard on sys_core;
        if (core == sys_core) [[unlikely]] {
            sys_core_guard.lock();
        }
        SCOPE_EXIT {
            if (core == sys_core) [[unlikely]] {
                sys_core_guard.unlock();
            }
        };
        gpu_device_memory->ApplyOpOnPointer(p, scratch_buffers[core], [&](DAddr address) {
            auto& current_area = rasterizer_write_areas[core];
            PAddr subaddress = address >> DUFOLIUM_PAGEBITS;
            // Performance note:
            // It may not be a good idea to assume accesses are within the same subaddress (i.e same page)
            // It is often the case the games like to access wildly different addresses. Hence why I propose
            // we should let the compiler just do it's thing...
            if (current_area.last_address != subaddress) {
                // Short circuit the need to check for address/size
                auto const do_collection = (address != 0 && size != 0)
                    && system.GPU().OnCPUWrite(address, size);
                if (do_collection) {
                    current_area.last_address = subaddress;
                } else {
                    return;
                }
            }
            gpu_dirty_managers[core].Collect(address, size);
            // A download writing to guest memory here may have looked at the collected writes
            // before this one: its bytes would land over the ones stored after this returns.
            VideoCore::DownloadLanding::Await(address, size);
        });
    }

    void EndRasterizerWrite() {
        VideoCommon::Nx2FastDraw::EndMemoryChange();
    }

    struct GPUDirtyState {
        PAddr last_address;
    };

    void InvalidateGPUMemory(u8* p, size_t size) {
        // NCE stores the bytes once the trap returns: flagged before they land.
        VideoCommon::Nx2FastDraw::BeginMemoryChange();
        VideoCommon::Nx2FastDraw::EndMemoryChange();
        constexpr size_t sys_core = Core::Hardware::NUM_CPU_CORES - 1;
        const size_t core = (std::min)(system.GetCurrentHostThreadID(),
                                     sys_core); // any other calls threads go to syscore.
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        // Guard on sys_core;
        if (core == sys_core) [[unlikely]] {
            sys_core_guard.lock();
        }
        SCOPE_EXIT {
            if (core == sys_core) [[unlikely]] {
                sys_core_guard.unlock();
            }
        };
        auto& gpu = system.GPU();
        gpu_device_memory->ApplyOpOnPointer(
            p, scratch_buffers[core], [&](DAddr address) { gpu.InvalidateRegion(address, size, true); });
    }

    size_t InvalidateGPUMemoryAhead(u64 vaddr, size_t max_size) {
        // Collect guest pages that are rasterizer cached and backed by contiguous host memory.
        u8* base = nullptr;
        size_t size = 0;
        while (size < max_size) {
            const u64 page = vaddr + size;
            if (!AddressSpaceContains(*current_page_table, page, DUFOLIUM_PAGESIZE)) {
                break;
            }
            const auto raw = current_page_table->entries[page >> DUFOLIUM_PAGEBITS].Raw();
            if (static_cast<Common::PageType>(raw.type) !=
                Common::PageType::RasterizerCachedMemory) {
                break;
            }
            u8* const ptr = GetPointerFromRasterizerCachedMemory(page);
            if (ptr == nullptr || (base != nullptr && ptr != base + size)) {
                break;
            }
            base = base ? base : ptr;
            size += DUFOLIUM_PAGESIZE;
        }
        if (size == 0) {
            return 0;
        }

        constexpr size_t sys_core = Core::Hardware::NUM_CPU_CORES - 1;
        const size_t core = (std::min)(system.GetCurrentHostThreadID(), sys_core);
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        if (!gpu_device_memory->IsPhysicalPointer(base)) [[unlikely]] {
            return 0;
        }
        if (core == sys_core) [[unlikely]] {
            sys_core_guard.lock();
        }
        SCOPE_EXIT {
            if (core == sys_core) [[unlikely]] {
                sys_core_guard.unlock();
            }
        };

        // Keep only the prefix that maps to a single, contiguous device range.
        DAddr device_base = 0;
        size_t device_size = 0;
        while (device_size < size) {
            u32 count = 0;
            DAddr device_addr = 0;
            gpu_device_memory->ApplyOpOnPointer(base + device_size, scratch_buffers[core],
                                                [&](DAddr address) {
                                                    ++count;
                                                    device_addr = address;
                                                });
            if (count != 1 || (device_size != 0 && device_addr != device_base + device_size)) {
                break;
            }
            device_base = device_size == 0 ? device_addr : device_base;
            device_size += DUFOLIUM_PAGESIZE;
        }
        if (device_size == 0 || !system.GPU().OnCPUWriteSpeculative(device_base, device_size)) {
            return 0;
        }
        return device_size;
    }

    bool HasGpuWrittenData(u8* p, size_t size) {
        constexpr size_t sys_core = Core::Hardware::NUM_CPU_CORES - 1;
        const size_t core = (std::min)(system.GetCurrentHostThreadID(), sys_core);
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        if (!gpu_device_memory->IsPhysicalPointer(p)) [[unlikely]] {
            return false;
        }
        if (core == sys_core) [[unlikely]] {
            sys_core_guard.lock();
        }
        SCOPE_EXIT {
            if (core == sys_core) [[unlikely]] {
                sys_core_guard.unlock();
            }
        };
        bool written = false;
        auto& gpu = system.GPU();
        gpu_device_memory->ApplyOpOnPointer(p, scratch_buffers[core], [&](DAddr address) {
            written = written || gpu.HasGpuWrittenBuffers(address, size);
        });
        return written;
    }

    /// A guest store faulted on a GPU-tracked page. When no device page behind it holds GPU
    /// data, unprotect it and queue it for the GPU thread instead of invalidating the caches
    /// here: that took both cache locks (held by the GPU thread through every draw) and ran
    /// ~400 times a frame in a game, the same ~500 pages each frame.
    bool DeferNceWrite(u64 vaddr, u8* p) {
        if (!current_page_table->fastmem_arena) {
            return false;
        }
        // DUFOLIUM_PROTECT_STATS: the parts of this fault's time (log only).
        const bool parts_on = Common::ProtectTime::Enabled();
        const u64 parts_begin = parts_on ? Common::ProtectTime::NowNs() : 0;
        constexpr size_t sys_core = Core::Hardware::NUM_CPU_CORES - 1;
        const size_t core = (std::min)(system.GetCurrentHostThreadID(), sys_core);
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        if (!gpu_device_memory->IsPhysicalPointer(p)) [[unlikely]] {
            return false;
        }
        if (core == sys_core) [[unlikely]] {
            sys_core_guard.lock();
        }
        SCOPE_EXIT {
            if (core == sys_core) [[unlikely]] {
                sys_core_guard.unlock();
            }
        };
        auto& gpu = system.GPU();
        std::array<DAddr, 4> pages{};
        size_t page_count = 0;
        bool clean = true;
        gpu_device_memory->ApplyOpOnPointer(p, scratch_buffers[core], [&](DAddr address) {
            const DAddr page = address & ~DAddr{DUFOLIUM_PAGEMASK};
            clean = clean && page_count < pages.size() &&
                    !gpu.HasGpuWrittenBuffers(page, DUFOLIUM_PAGESIZE);
            if (page_count < pages.size()) {
                pages[page_count++] = page;
            }
        });
        if (!clean || page_count == 0) {
            return false;
        }
        // Unprotect first, queue second: a gather in between leaves the page unqueued but the
        // queue entry below brings it back to the next one, which covers every store since.
        // DUFOLIUM_CBUF_EQUAL_SKIP: flagged, and the queue keeps equal data counting until the
        // gather, which flags again once it reprotected the page.
        VideoCommon::Nx2FastDraw::BeginMemoryChange();
        SCOPE_EXIT {
            VideoCommon::Nx2FastDraw::EndMemoryChange();
        };
        u64 parts_walked = 0;
        u64 parts_protected = 0;
        {
            const Common::ProtectTime::SiteScope site{Common::ProtectTime::Site::NceDefer};
            if (parts_on) [[unlikely]] {
                Common::ProtectTime::t_fault = Common::ProtectTime::FaultParts{.active = true};
                parts_walked = Common::ProtectTime::NowNs();
            }
            host_buffer->Protect(vaddr & ~u64{DUFOLIUM_PAGEMASK}, DUFOLIUM_PAGESIZE,
                                 Common::MemoryPermission::ReadWrite, Common::MapCaller::NceWriteDefer);
            if (parts_on) [[unlikely]] {
                parts_protected = Common::ProtectTime::NowNs();
                Common::ProtectTime::t_fault.active = false;
            }
        }
        {
            auto& queue = nce_dirty[core];
            std::scoped_lock lock{queue.mutex};
            for (size_t i = 0; i < page_count; ++i) {
                if (queue.pages.empty() || queue.pages.back() != pages[i]) {
                    queue.pages.push_back(pages[i]);
                    nce_queued.fetch_add(1, std::memory_order_release);
                }
            }
        }
        if (parts_on) [[unlikely]] {
            Common::ProtectTime::NoteDeferredFault(parts_begin, parts_walked, parts_protected);
        }
        return true;
    }

    [[nodiscard]] bool NoNceWritesQueued() const noexcept {
        return nce_queued.load(std::memory_order_acquire) == 0;
    }

    void GatherNceWrites(std::function<void(u64, size_t)>& apply,
                         std::vector<std::pair<DAddr, size_t>>* deferred) {
        std::scoped_lock gather_lock{nce_gather_mutex};
        // Stores to the gathered pages land until each is reprotected below: flagged after.
        VideoCommon::Nx2FastDraw::BeginMemoryChange();
        SCOPE_EXIT {
            VideoCommon::Nx2FastDraw::EndMemoryChange(!nce_gathered.empty());
        };
        nce_gathered.clear();
        for (auto& queue : nce_dirty) {
            std::scoped_lock lock{queue.mutex};
            nce_gathered.insert(nce_gathered.end(), queue.pages.begin(), queue.pages.end());
            nce_queued.fetch_sub(queue.pages.size(), std::memory_order_relaxed);
            queue.pages.clear();
        }
        if (nce_gathered.empty()) {
            if (Common::ProtectTime::Enabled()) [[unlikely]] {
                Common::ProtectTime::NoteGather({});
            }
            return;
        }
        std::ranges::sort(nce_gathered);
        const auto [first, last] = std::ranges::unique(nce_gathered);
        nce_gathered.erase(first, last);
        if (Common::ProtectTime::Enabled()) [[unlikely]] {
            Common::ProtectTime::NoteGather(nce_gathered);
        }
        // DUFOLIUM_PERF_NCE_RUNS=1 (PERF-44): apply and reprotect runs of adjacent pages at once
        // instead of page by page. At every fence (~2,000 a second in town) this was ~3.7% of the
        // GPU back thread: a buffer cache walk and an mprotect for each written page.
        static const bool runs = [] {
            const char* const value = std::getenv("DUFOLIUM_PERF_NCE_RUNS");
            const bool on = value != nullptr && value[0] == '1';
            LOG_INFO(HW_Memory, "Perf NCE written pages applied in runs: {} (DUFOLIUM_PERF_NCE_RUNS)",
                     on ? "on" : "off");
            return on;
        }();
        if (runs) {
            size_t index = 0;
            while (index < nce_gathered.size()) {
                const DAddr begin = nce_gathered[index];
                DAddr end = begin + DUFOLIUM_PAGESIZE;
                ++index;
                while (index < nce_gathered.size() && nce_gathered[index] == end) {
                    end += DUFOLIUM_PAGESIZE;
                    ++index;
                }
                apply(begin, static_cast<size_t>(end - begin));
                if (deferred != nullptr) {
                    deferred->emplace_back(begin, static_cast<size_t>(end - begin));
                } else {
                    gpu_device_memory->ReprotectIfCached(begin, static_cast<size_t>(end - begin));
                }
            }
            return;
        }
        for (const DAddr page : nce_gathered) {
            apply(page, DUFOLIUM_PAGESIZE);
        }
        if (deferred != nullptr) {
            for (const DAddr page : nce_gathered) {
                deferred->emplace_back(page, DUFOLIUM_PAGESIZE);
            }
            return;
        }
        // Pages still cached (another cache keeps tracking them) must fault again on the next
        // store; the rest stay writable until a cache tracks them again.
        for (const DAddr page : nce_gathered) {
            gpu_device_memory->ReprotectIfCached(page, DUFOLIUM_PAGESIZE);
        }
    }

    struct NceDirtyQueue {
        std::mutex mutex;
        std::vector<DAddr> pages;
    };
    std::array<NceDirtyQueue, Core::Hardware::NUM_CPU_CORES> nce_dirty;
    /// Pages in nce_dirty, for NoNceWritesQueued (raised after each push, under its queue's lock).
    std::atomic<size_t> nce_queued{};
    std::mutex nce_gather_mutex;
    std::vector<DAddr> nce_gathered;

    bool TryInvalidateGPUMemoryNow(u8* p, size_t size) {
        constexpr size_t sys_core = Core::Hardware::NUM_CPU_CORES - 1;
        const size_t core = (std::min)(system.GetCurrentHostThreadID(), sys_core);
        if (!gpu_device_memory) [[unlikely]] {
            gpu_device_memory = &system.Host1x().MemoryManager();
        }
        if (!gpu_device_memory->IsPhysicalPointer(p)) [[unlikely]] {
            return false;
        }
        if (core == sys_core) [[unlikely]] {
            sys_core_guard.lock();
        }
        SCOPE_EXIT {
            if (core == sys_core) [[unlikely]] {
                sys_core_guard.unlock();
            }
        };
        bool released = true;
        auto& gpu = system.GPU();
        gpu_device_memory->ApplyOpOnPointer(p, scratch_buffers[core], [&](DAddr address) {
            released = released && gpu.TryInvalidateRegionNow(address, size);
        });
        return released;
    }

    Core::System& system;
    Tegra::MaxwellDeviceMemoryManager* gpu_device_memory{};
    Common::PageTable* current_page_table = nullptr;

    std::array<VideoCore::RasterizerDownloadArea, Core::Hardware::NUM_CPU_CORES> rasterizer_read_areas{};
    std::array<u64, Core::Hardware::NUM_CPU_CORES> read_area_generations{};
    std::atomic<u64> read_trap_generation{};
    std::set<u64> armed_read_traps;
    std::atomic<size_t> armed_read_trap_count{};
    std::mutex read_trap_mutex;
    std::vector<u64> nce_read_pages;
    std::mutex nce_read_mutex;
    std::atomic<u64> nce_reads_handled{};
    struct TexelCensusCounters {
        u64 armed_pages = 0;
        u64 armed_runs = 0;
        u64 overlap_skips = 0;
        u64 cap_skips = 0;
        u64 uncached_skips = 0;
        std::array<u64, 4> read_pages{};
        u64 read_faults = 0;
        u64 stale_faults = 0;
        u64 dropped_pages = 0;
    };
    std::map<u64, TexelCensusRun> texel_census_runs;
    std::map<u64, u64> texel_census_pcs;
    TexelCensusCounters texel_census;
    std::atomic<size_t> texel_census_runs_armed{};
    std::atomic<u32> texel_census_arming{};
    static constexpr size_t TexelCensusMaxRuns = 8192;
    std::atomic<u64> texel_census_next_report_ns{};
    std::atomic_bool texel_census_echoed{};
    std::mutex texel_census_mutex;
    std::atomic<u64> nce_loads_as_writes{};
    std::atomic<u64> nce_loads_as_writes_gpu_written{};
    std::atomic<u32> nce_loads_as_writes_logged{};
    std::array<GPUDirtyState, Core::Hardware::NUM_CPU_CORES> rasterizer_write_areas{};
    std::array<Common::ScratchBuffer<u32>, Core::Hardware::NUM_CPU_CORES> scratch_buffers{};
    std::span<Core::GPUDirtyMemoryManager> gpu_dirty_managers;
    std::mutex sys_core_guard;
    std::optional<Common::HeapTracker> heap_tracker;
    Common::HeapTracker* host_buffer{};
    std::atomic<u64> block_count = 0;
};

Memory::Memory(Core::System& system_) : system{system_} {
    Reset();
    [[maybe_unused]] const bool fault_map = NceFaultMapEnabled(); // Echo, outside any handler
}

bool Memory::NceFaultMapEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_NCE_FAULT_MAP");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(HW_Memory, "NCE fault map: {} (DUFOLIUM_NCE_FAULT_MAP)", on ? "on" : "off");
        return on;
    }();
    return enabled;
}

namespace {
std::atomic<u64> g_fault_map_calls{};
std::atomic<u64> g_fault_map_mapped{};
std::array<std::atomic<u64>, 64> g_fault_map_recent{}; ///< Pages mapped back, newest last
} // Anonymous namespace

Memory::NceFaultMapCounts Memory::NceFaultMapUse() const {
    return {g_fault_map_calls.load(std::memory_order_relaxed),
            g_fault_map_mapped.load(std::memory_order_relaxed)};
}

bool Memory::NceFaultMapRecentlyMapped(u64 page) const {
    return std::ranges::any_of(g_fault_map_recent, [page](const std::atomic<u64>& recent) {
        return recent.load(std::memory_order_relaxed) == page;
    });
}

bool Memory::IsEvictedSeparateHeap(Common::ProcessAddress vaddr) {
    return impl->host_buffer != nullptr && impl->host_buffer->IsEvictedSeparateHeap(
                                               GetInteger(vaddr) & ~DUFOLIUM_PAGEMASK);
}

Memory::~Memory() = default;

void Memory::Reset() {
    impl = std::make_unique<Impl>(system);
}

void Memory::SetCurrentPageTable(Kernel::KProcess& process) {
    impl->SetCurrentPageTable(process);
}

void Memory::MapMemoryRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                             Common::PhysicalAddress target, Common::MemoryPermission perms,
                             bool separate_heap) {
    impl->MapMemoryRegion(page_table, base, size, target, perms, separate_heap);
}

void Memory::UnmapRegion(Common::PageTable& page_table, Common::ProcessAddress base, u64 size,
                         bool separate_heap) {
    impl->UnmapRegion(page_table, base, size, separate_heap);
}

void Memory::ProtectRegion(Common::PageTable& page_table, Common::ProcessAddress vaddr, u64 size,
                           Common::MemoryPermission perms) {
    impl->ProtectRegion(page_table, GetInteger(vaddr), size, perms);
}

bool Memory::IsValidVirtualAddress(const Common::ProcessAddress vaddr) const {
    const auto& page_table = *impl->current_page_table;
    const size_t page = vaddr >> DUFOLIUM_PAGEBITS;
    if (page >= page_table.entries.size()) {
        return false;
    }
    const auto [pointer, type, _] = page_table.entries[page].PointerTypeBlock();
    return pointer != 0 || type == Common::PageType::RasterizerCachedMemory ||
           type == Common::PageType::DebugMemory;
}

bool Memory::IsValidVirtualAddressRange(Common::ProcessAddress base, u64 size) const {
    Common::ProcessAddress end = base + size;
    if (end < base) {
        return false;
    }
    Common::ProcessAddress page = Common::AlignDown(GetInteger(base), DUFOLIUM_PAGESIZE);

    for (; page < end; page += DUFOLIUM_PAGESIZE) {
        if (!IsValidVirtualAddress(page)) {
            return false;
        }
    }

    return true;
}

u8* Memory::GetPointer(Common::ProcessAddress vaddr) {
    return impl->GetPointer(vaddr);
}

u8* Memory::GetPointerSilent(Common::ProcessAddress vaddr) {
    return impl->GetPointerSilent(vaddr);
}

const u8* Memory::GetPointer(Common::ProcessAddress vaddr) const {
    return impl->GetPointer(vaddr);
}

u8 Memory::Read8(const Common::ProcessAddress addr) {
    return impl->Read8(addr);
}

u16 Memory::Read16(const Common::ProcessAddress addr) {
    return impl->Read16(addr);
}

u32 Memory::Read32(const Common::ProcessAddress addr) {
    return impl->Read32(addr);
}

bool Memory::Read32Acquire(const Common::ProcessAddress addr, u32& value) {
    return impl->Read32Acquire(addr, value);
}

u64 Memory::Read64(const Common::ProcessAddress addr) {
    return impl->Read64(addr);
}

void Memory::Write8(Common::ProcessAddress addr, u8 data) {
    impl->Write8(addr, data);
}

void Memory::Write16(Common::ProcessAddress addr, u16 data) {
    impl->Write16(addr, data);
}

void Memory::Write32(Common::ProcessAddress addr, u32 data) {
    impl->Write32(addr, data);
}

void Memory::Write64(Common::ProcessAddress addr, u64 data) {
    impl->Write64(addr, data);
}

bool Memory::WriteExclusive8(Common::ProcessAddress addr, u8 data, u8 expected) {
    return impl->WriteExclusive8(addr, data, expected);
}

bool Memory::WriteExclusive16(Common::ProcessAddress addr, u16 data, u16 expected) {
    return impl->WriteExclusive16(addr, data, expected);
}

bool Memory::WriteExclusive32(Common::ProcessAddress addr, u32 data, u32 expected) {
    return impl->WriteExclusive32(addr, data, expected);
}

bool Memory::WriteExclusive64(Common::ProcessAddress addr, u64 data, u64 expected) {
    return impl->WriteExclusive64(addr, data, expected);
}

bool Memory::WriteExclusive128(Common::ProcessAddress addr, u128 data, u128 expected) {
    return impl->WriteExclusive128(addr, data, expected);
}

std::string Memory::ReadCString(Common::ProcessAddress vaddr, std::size_t max_length) {
    return impl->ReadCString(vaddr, max_length);
}

bool Memory::ReadBlock(const Common::ProcessAddress src_addr, void* dest_buffer,
                       const std::size_t size) {
    return impl->ReadBlockImpl(src_addr, dest_buffer, size, false);
}

bool Memory::ReadBlockUnsafe(const Common::ProcessAddress src_addr, void* dest_buffer,
                             const std::size_t size) {
    return impl->ReadBlockImpl(src_addr, dest_buffer, size, true);
}

const u8* Memory::GetSpan(const VAddr src_addr, const std::size_t size) const {
    return impl->GetSpan(src_addr, size);
}

u8* Memory::GetSpan(const VAddr src_addr, const std::size_t size) {
    return impl->GetSpan(src_addr, size);
}

bool Memory::WriteBlock(const Common::ProcessAddress dest_addr, const void* src_buffer,
                        const std::size_t size) {
    return impl->WriteBlockImpl(dest_addr, src_buffer, size, false);
}

bool Memory::WriteBlockUnsafe(const Common::ProcessAddress dest_addr, const void* src_buffer,
                              const std::size_t size) {
    return impl->WriteBlockImpl(dest_addr, src_buffer, size, true);
}

bool Memory::CopyBlock(Common::ProcessAddress dest_addr, Common::ProcessAddress src_addr,
                       const std::size_t size) {
    return impl->CopyBlock(dest_addr, src_addr, size);
}

bool Memory::ZeroBlock(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->ZeroBlock(dest_addr, size);
}

void Memory::SetGPUDirtyManagers(std::span<Core::GPUDirtyMemoryManager> managers) {
    impl->gpu_dirty_managers = managers;
}

Result Memory::InvalidateDataCache(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->InvalidateDataCache(dest_addr, size);
}

Result Memory::StoreDataCache(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->StoreDataCache(dest_addr, size);
}

Result Memory::FlushDataCache(Common::ProcessAddress dest_addr, const std::size_t size) {
    return impl->FlushDataCache(dest_addr, size);
}

void Memory::RasterizerMarkRegionCached(Common::ProcessAddress vaddr, u64 size, bool cached) {
    impl->RasterizerMarkRegionCached(GetInteger(vaddr), size, cached);
}

void Memory::RasterizerArmReadTraps(Common::ProcessAddress vaddr, u64 size) {
    impl->RasterizerArmReadTraps(GetInteger(vaddr), size);
}

void Memory::ArmTexelReadCensus(Common::ProcessAddress vaddr, u64 size) {
    impl->ArmTexelReadCensus(GetInteger(vaddr), size);
}

bool Memory::TexelReadCensusArmed() const {
    return impl->texel_census_runs_armed.load(std::memory_order_relaxed) != 0;
}

bool Memory::HandleTexelCensusRead(Common::ProcessAddress vaddr, u64 pc) {
    return impl->HandleTexelCensusRead(GetInteger(vaddr), pc);
}

void Memory::MarkRegionDebug(Common::ProcessAddress vaddr, u64 size, bool debug) {
    impl->MarkRegionDebug(GetInteger(vaddr), size, debug);
}

bool Memory::InvalidateNCE(Common::ProcessAddress vaddr, size_t size) {
    [[maybe_unused]] bool mapped = true;
    [[maybe_unused]] bool rasterizer = false;

    u8* const ptr = impl->GetPointerImpl(
        GetInteger(vaddr),
        [&] {
            LOG_ERROR(HW_Memory, "Unmapped InvalidateNCE for {} bytes @ {:#x}", size,
                      GetInteger(vaddr));
            mapped = false;
        },
        [&] { rasterizer = true; });
    if (rasterizer) {
        if (!Settings::values.nce_deferred_writes.GetValue() ||
            !impl->DeferNceWrite(GetInteger(vaddr), ptr)) {
            const u64 sync_begin =
                Common::ProtectTime::Enabled() ? Common::ProtectTime::NowNs() : 0;
            impl->InvalidateGPUMemory(ptr, size);
            if (sync_begin != 0) [[unlikely]] {
                auto& faults = Common::ProtectTime::Faults();
                faults.sync_calls.fetch_add(1, std::memory_order_relaxed);
                faults.sync_ns.fetch_add(Common::ProtectTime::NowNs() - sync_begin,
                                         std::memory_order_relaxed);
            }
        }
        // DUFOLIUM_NCE_FAULT_MAP=1: a GPU-tracked page whose separate heap mapping was evicted
        // (HeapTracker keeps only so many resident) stays unmapped after the unprotect above,
        // which only records the new permission. A deferred write leaves the page marked cached
        // until the GPU thread gathers it, so the store faults here again, forever, while that
        // thread waits (a core spinning in the fault handler). Map it back with the permission
        // just set, as the fault of an untracked page does below.
        // Read and echoed at construction, never first here in the fault handler.
        if (NceFaultMapEnabled()) {
            g_fault_map_calls.fetch_add(1, std::memory_order_relaxed);
            if (impl->host_buffer->DeferredMapSeparateHeap(GetInteger(vaddr))) {
                const u64 index = g_fault_map_mapped.fetch_add(1, std::memory_order_relaxed);
                g_fault_map_recent[index % g_fault_map_recent.size()].store(
                    GetInteger(vaddr), std::memory_order_relaxed);
            }
        }
    }

    if (!rasterizer && mapped) {
        impl->host_buffer->DeferredMapSeparateHeap(GetInteger(vaddr));
    }

    return mapped && ptr != nullptr;
}

void Memory::GatherNceWrites(std::function<void(u64, size_t)>& apply,
                             std::vector<std::pair<DAddr, size_t>>* deferred) {
    impl->GatherNceWrites(apply, deferred);
}

void Memory::ReprotectNcePages(std::span<const std::pair<DAddr, size_t>> ranges) {
    if (ranges.empty()) {
        return;
    }
    // As at the end of a gather: stores to these pages land unnoticed until each is protected.
    VideoCommon::Nx2FastDraw::BeginMemoryChange();
    SCOPE_EXIT {
        VideoCommon::Nx2FastDraw::EndMemoryChange(true);
    };
    for (const auto& [address, size] : ranges) {
        impl->gpu_device_memory->ReprotectIfCached(address, size);
    }
}

bool Memory::NoNceWritesQueued() const {
    return impl->NoNceWritesQueued();
}

size_t Memory::InvalidateNCEAhead(Common::ProcessAddress vaddr, size_t max_size) {
    return impl->InvalidateGPUMemoryAhead(GetInteger(vaddr), max_size);
}

bool Memory::HandleNceRead(Common::ProcessAddress vaddr) {
    return impl->HandleNceRead(GetInteger(vaddr));
}

void Memory::ReprotectNceReads() {
    impl->ReprotectNceReads();
}

bool Memory::NceLoadCountEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("DUFOLIUM_NCE_LOAD_COUNT");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

void Memory::NoteNceLoadAsWrite(Common::ProcessAddress vaddr, u64 pc) {
    const u64 base = Common::AlignDown(GetInteger(vaddr), DUFOLIUM_PAGESIZE);
    bool cached = false;
    u8* const ptr = impl->GetPointerImpl(base, [] {}, [&] { cached = true; });
    if (!cached || ptr == nullptr) {
        return;
    }
    impl->nce_loads_as_writes.fetch_add(1, std::memory_order_relaxed);
    const bool gpu_written = impl->HasGpuWrittenData(ptr, DUFOLIUM_PAGESIZE);
    if (gpu_written) {
        impl->nce_loads_as_writes_gpu_written.fetch_add(1, std::memory_order_relaxed);
    }
    if (impl->nce_loads_as_writes_logged.fetch_add(1, std::memory_order_relaxed) < 32) {
        LOG_INFO(HW_Memory,
                 "NCE load taken as a write: page {:#x} pc {:#x} gpu-written {}", base, pc,
                 gpu_written ? 1 : 0);
    }
}

u64 Memory::NceLoadsAsWrites() const {
    return impl->nce_loads_as_writes.load(std::memory_order_relaxed);
}

u64 Memory::NceLoadsAsWritesGpuWritten() const {
    return impl->nce_loads_as_writes_gpu_written.load(std::memory_order_relaxed);
}

bool Memory::NceReadsActive() const {
    return Impl::NceReadsEnabled();
}

u64 Memory::NceReadsHandled() const {
    return impl->nce_reads_handled.load(std::memory_order_relaxed);
}

bool Memory::HasGpuWrittenDataNCE(Common::ProcessAddress vaddr, size_t size) {
    bool rasterizer = false;
    u8* const ptr = impl->GetPointerImpl(
        GetInteger(vaddr), [] {}, [&] { rasterizer = true; });
    return rasterizer && ptr != nullptr && impl->HasGpuWrittenData(ptr, size);
}

bool Memory::TryInvalidateNowNCE(Common::ProcessAddress vaddr, size_t size) {
    bool rasterizer = false;
    u8* const ptr = impl->GetPointerImpl(
        GetInteger(vaddr), [] {}, [&] { rasterizer = true; });
    return rasterizer && ptr != nullptr && impl->TryInvalidateGPUMemoryNow(ptr, size);
}

bool Memory::InvalidateSeparateHeap(void* fault_address) {
    return impl->host_buffer->DeferredMapSeparateHeap(static_cast<u8*>(fault_address));
}

} // namespace Core::Memory
