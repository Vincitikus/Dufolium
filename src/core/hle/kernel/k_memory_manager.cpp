// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <sys/mman.h>
#include <unistd.h>

#include "common/alignment.h"
#include "common/thread.h"
#include "common/assert.h"
#include "common/host_memory.h"
#include "common/memory_detect.h"
#include "common/memory_holders_meter.h"
#include "common/scope_exit.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/hle/kernel/initial_process.h"
#include "core/hle/kernel/k_memory_manager.h"
#include "core/hle/kernel/k_page_group.h"
#include "core/hle/kernel/k_page_table.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/svc_results.h"

namespace Kernel {

namespace {

constexpr KMemoryManager::Pool GetPoolFromMemoryRegionType(u32 type) {
    if ((type | KMemoryRegionType_DramApplicationPool) == type) {
        return KMemoryManager::Pool::Application;
    } else if ((type | KMemoryRegionType_DramAppletPool) == type) {
        return KMemoryManager::Pool::Applet;
    } else if ((type | KMemoryRegionType_DramSystemPool) == type) {
        return KMemoryManager::Pool::System;
    } else if ((type | KMemoryRegionType_DramSystemNonSecurePool) == type) {
        return KMemoryManager::Pool::SystemNonSecure;
    } else {
        UNREACHABLE_MSG("InvalidMemoryRegionType for conversion to Pool");
    }
}

[[nodiscard]] bool IsRamCensusEnabled() {
    static const bool census = [] {
        const char* value = std::getenv("DUFOLIUM_RAM_CENSUS");
        return value != nullptr && value[0] == '1';
    }();
    return census;
}

} // namespace

KMemoryManager::KMemoryManager(Core::System& system)
    : m_system{system}, m_memory_layout{system.Kernel().MemoryLayout()},
      m_pool_locks{
          KLightLock{system.Kernel()},
          KLightLock{system.Kernel()},
          KLightLock{system.Kernel()},
          KLightLock{system.Kernel()},
      } {}

KMemoryManager::~KMemoryManager() {
    StopRamCensusThread();
}

void KMemoryManager::Initialize(KVirtualAddress management_region, size_t management_region_size) {
    // Memory a previous kernel handed out may still hold its data.
    m_system.DeviceMemory().buffer.ForgetContents();

    // Clear the management region to zero.
    const KVirtualAddress management_region_end = management_region + management_region_size;
    // std::memset(GetVoidPointer(management_region), 0, management_region_size);

    // Reset our manager count.
    m_num_managers = 0;

    // Traverse the virtual memory layout tree, initializing each manager as appropriate.
    while (m_num_managers != MaxManagerCount) {
        // Locate the region that should initialize the current manager.
        KPhysicalAddress region_address = 0;
        size_t region_size = 0;
        Pool region_pool = Pool::Count;
        for (const auto& it : m_system.Kernel().MemoryLayout().GetPhysicalMemoryRegionTree()) {
            // We only care about regions that we need to create managers for.
            if (!it.IsDerivedFrom(KMemoryRegionType_DramUserPool)) {
                continue;
            }

            // We want to initialize the managers in order.
            if (it.GetAttributes() != m_num_managers) {
                continue;
            }

            const KPhysicalAddress cur_start = it.GetAddress();
            const KPhysicalAddress cur_end = it.GetEndAddress();

            // Validate the region.
            ASSERT(cur_end != 0);
            ASSERT(cur_start != 0);
            ASSERT(it.GetSize() > 0);

            // Update the region's extents.
            if (region_address == 0) {
                region_address = cur_start;
                region_size = it.GetSize();
                region_pool = GetPoolFromMemoryRegionType(it.GetType());
            } else {
                ASSERT(cur_start == region_address + region_size);

                // Update the size.
                region_size = cur_end - region_address;
                ASSERT(GetPoolFromMemoryRegionType(it.GetType()) == region_pool);
            }
        }

        // If we didn't find a region, we're done.
        if (region_size == 0) {
            break;
        }

        // Initialize a new manager for the region.
        Impl* manager = std::addressof(m_managers[m_num_managers++]);
        ASSERT(m_num_managers <= m_managers.size());

        const size_t cur_size = manager->Initialize(region_address, region_size, management_region,
                                                    management_region_end, region_pool);
        management_region += cur_size;
        ASSERT(management_region <= management_region_end);

        // Insert the manager into the pool list.
        const auto region_pool_index = static_cast<u32>(region_pool);
        if (m_pool_managers_tail[region_pool_index] == nullptr) {
            m_pool_managers_head[region_pool_index] = manager;
        } else {
            m_pool_managers_tail[region_pool_index]->SetNext(manager);
            manager->SetPrev(m_pool_managers_tail[region_pool_index]);
        }
        m_pool_managers_tail[region_pool_index] = manager;
    }

    // Free each region to its corresponding heap.
    size_t reserved_sizes[MaxManagerCount] = {};
    const KPhysicalAddress ini_start = GetInitialProcessBinaryPhysicalAddress();
    const size_t ini_size = GetInitialProcessBinarySize();
    const KPhysicalAddress ini_end = ini_start + ini_size;
    const KPhysicalAddress ini_last = ini_end - 1;
    for (const auto& it : m_system.Kernel().MemoryLayout().GetPhysicalMemoryRegionTree()) {
        if (it.IsDerivedFrom(KMemoryRegionType_DramUserPool)) {
            // Get the manager for the region.
            auto& manager = m_managers[it.GetAttributes()];

            const KPhysicalAddress cur_start = it.GetAddress();
            const KPhysicalAddress cur_last = it.GetLastAddress();
            const KPhysicalAddress cur_end = it.GetEndAddress();

            if (cur_start <= ini_start && ini_last <= cur_last) {
                // Free memory before the ini to the heap.
                if (cur_start != ini_start) {
                    manager.Free(cur_start, (ini_start - cur_start) / PageSize);
                }

                // Open/reserve the ini memory.
                manager.OpenFirst(ini_start, ini_size / PageSize);
                reserved_sizes[it.GetAttributes()] += ini_size;

                // Free memory after the ini to the heap.
                if (ini_last != cur_last) {
                    ASSERT(cur_end != 0);
                    manager.Free(ini_end, (cur_end - ini_end) / PageSize);
                }
            } else {
                // Ensure there's no partial overlap with the ini image.
                if (cur_start <= ini_last) {
                    ASSERT(cur_last < ini_start);
                } else {
                    // Otherwise, check the region for general validity.
                    ASSERT(cur_end != 0);
                }

                // Free the memory to the heap.
                manager.Free(cur_start, it.GetSize() / PageSize);
            }
        }
    }

    // Update the used size for all managers.
    for (size_t i = 0; i < m_num_managers; ++i) {
        m_managers[i].SetInitialUsedHeapSize(reserved_sizes[i]);
    }

    StartRamCensusThread();
}

Result KMemoryManager::InitializeOptimizedMemory(u64 process_id, Pool pool) {
    const u32 pool_index = static_cast<u32>(pool);

    // Lock the pool.
    KScopedLightLock lk(m_pool_locks[pool_index]);

    // Check that we don't already have an optimized process.
    R_UNLESS(!m_has_optimized_process[pool_index], ResultBusy);

    // Set the optimized process id.
    m_optimized_process_ids[pool_index] = process_id;
    m_has_optimized_process[pool_index] = true;

    // Clear the management area for the optimized process.
    for (auto* manager = this->GetFirstManager(pool, Direction::FromFront); manager != nullptr;
         manager = this->GetNextManager(manager, Direction::FromFront)) {
        manager->InitializeOptimizedMemory(m_system.Kernel());
    }

    R_SUCCEED();
}

void KMemoryManager::FinalizeOptimizedMemory(u64 process_id, Pool pool) {
    const u32 pool_index = static_cast<u32>(pool);

    // Lock the pool.
    KScopedLightLock lk(m_pool_locks[pool_index]);

    // If the process was optimized, clear it.
    if (m_has_optimized_process[pool_index] && m_optimized_process_ids[pool_index] == process_id) {
        m_has_optimized_process[pool_index] = false;
    }
}

KPhysicalAddress KMemoryManager::AllocateAndOpenContinuous(size_t num_pages, size_t align_pages,
                                                           u32 option) {
    // Early return if we're allocating no pages.
    if (num_pages == 0) {
        return 0;
    }

    // Lock the pool that we're allocating from.
    const auto [pool, dir] = DecodeOption(option);
    KScopedLightLock lk(m_pool_locks[static_cast<std::size_t>(pool)]);

    // Choose a heap based on our page size request.
    const s32 heap_index = KPageHeap::GetAlignedBlockIndex(num_pages, align_pages);

    // Loop, trying to iterate from each block.
    Impl* chosen_manager = nullptr;
    KPhysicalAddress allocated_block = 0;
    for (chosen_manager = this->GetFirstManager(pool, dir); chosen_manager != nullptr;
         chosen_manager = this->GetNextManager(chosen_manager, dir)) {
        allocated_block = chosen_manager->AllocateAligned(heap_index, num_pages, align_pages);
        if (allocated_block != 0) {
            break;
        }
    }

    // If we failed to allocate, quit now.
    if (allocated_block == 0) {
        return 0;
    }

    // Maintain the optimized memory bitmap, if we should.
    if (m_has_optimized_process[static_cast<size_t>(pool)]) {
        chosen_manager->TrackUnoptimizedAllocation(m_system.Kernel(), allocated_block, num_pages);
    }

    // Open the first reference to the pages.
    chosen_manager->OpenFirst(allocated_block, num_pages);
    this->MarkUsed(allocated_block, num_pages);

    return allocated_block;
}

void KMemoryManager::MarkUsed(KPhysicalAddress address, size_t num_pages) {
    m_system.DeviceMemory().buffer.MarkUsed(GetInteger(address) - Core::DramMemoryMap::Base,
                                            num_pages * PageSize);
}

void KMemoryManager::MarkDirty(KPhysicalAddress address, size_t num_pages) {
    m_system.DeviceMemory().buffer.MarkDirty(GetInteger(address) - Core::DramMemoryMap::Base,
                                             num_pages * PageSize);
}

bool KMemoryManager::CloseDirtyFreedOnly() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_CLOSE_DIRTY_FREED_ONLY");
        const bool enabled = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(Kernel, "Close dirty marks: {} (DUFOLIUM_TEST_CLOSE_DIRTY_FREED_ONLY)",
                 enabled ? "freed pages only, pages still referenced are marked at their own "
                           "last close"
                         : "whole closed range (default)");
        return enabled;
    }();
    return on;
}

void KMemoryManager::NoteCloseDirtyLeftOut(size_t num_pages) {
    static std::atomic<u64> window_pages{};
    static std::atomic<u64> total_pages{};
    static std::atomic<u64> closes{};
    static std::atomic<s64> next_log{};
    window_pages.fetch_add(num_pages, std::memory_order_relaxed);
    total_pages.fetch_add(num_pages, std::memory_order_relaxed);
    closes.fetch_add(1, std::memory_order_relaxed);
    constexpr s64 Window = 10'000'000'000;
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 due = next_log.load(std::memory_order_relaxed);
    if ((due == 0 || now >= due) &&
        next_log.compare_exchange_strong(due, now + Window, std::memory_order_relaxed)) {
        LOG_INFO(Kernel,
                 "Close dirty marks left out in 10 s (DUFOLIUM_TEST_CLOSE_DIRTY_FREED_ONLY): {} "
                 "KiB of closed pages still referenced ({} MiB since start, {} closes)",
                 (window_pages.exchange(0, std::memory_order_relaxed) * PageSize) >> 10,
                 (total_pages.load(std::memory_order_relaxed) * PageSize) >> 20,
                 closes.load(std::memory_order_relaxed));
    }
}

void KMemoryManager::DecommitFreedRun(KPhysicalAddress address, size_t num_pages) {
    m_system.DeviceMemory().buffer.DecommitBackingRegion(
        GetInteger(address) - Core::DramMemoryMap::Base, num_pages * PageSize);
}

void KMemoryManager::RegisterGraphicsServerBacking(KPhysicalAddress address, size_t num_pages) {
    if (num_pages == 0) {
        return;
    }
    const size_t start_page = (GetInteger(address) - Core::DramMemoryMap::Base) / PageSize;
    std::scoped_lock lk{m_graphics_server_ranges_mutex};
    m_graphics_server_ranges.emplace_back(start_page, num_pages);
}

void KMemoryManager::UnregisterGraphicsServerBacking(KPhysicalAddress address, size_t num_pages) {
    if (num_pages == 0) {
        return;
    }
    const size_t start_page = (GetInteger(address) - Core::DramMemoryMap::Base) / PageSize;
    std::scoped_lock lk{m_graphics_server_ranges_mutex};
    const auto it = std::find(m_graphics_server_ranges.begin(), m_graphics_server_ranges.end(),
                              std::pair<size_t, size_t>{start_page, num_pages});
    if (it != m_graphics_server_ranges.end()) {
        m_graphics_server_ranges.erase(it);
    }
}

std::vector<u8> KMemoryManager::BuildGraphicsServerMask(size_t resident_pages) const {
    std::vector<u8> mask(resident_pages, 0);
    std::scoped_lock lk{m_graphics_server_ranges_mutex};
    for (const auto& [start_page, num_pages] : m_graphics_server_ranges) {
        const size_t end_page = (std::min)(resident_pages, start_page + num_pages);
        for (size_t page = start_page; page < end_page; ++page) {
            mask[page] = 1;
        }
    }
    return mask;
}

void KMemoryManager::StartRamCensusThread() {
    if ((!IsRamCensusEnabled() && !Common::MemoryHoldersMeter::Enabled()) ||
        m_ram_census_thread.joinable()) {
        return;
    }
    m_stop_ram_census.store(false, std::memory_order_release);
    m_ram_census_thread = std::thread([this] { RunRamCensusLoop(); });
}

void KMemoryManager::StopRamCensusThread() {
    m_stop_ram_census.store(true, std::memory_order_release);
    if (m_ram_census_thread.joinable()) {
        m_ram_census_thread.join();
    }
}

namespace {

struct MappingOwner {
    size_t count{};
    size_t bytes{};
};

std::string MappingOwnerName(std::string_view perms, std::string_view path) {
    if (path.empty()) {
        return fmt::format("[anon {}]", perms);
    }
    constexpr std::string_view deleted_suffix = " (deleted)";
    if (path.ends_with(deleted_suffix)) {
        path.remove_suffix(deleted_suffix.size());
    }
    if (path.front() == '[') {
        return std::string{path};
    }
    const size_t slash = path.rfind('/');
    return std::string{slash == std::string_view::npos ? path : path.substr(slash + 1)};
}

// Counts /proc/self/maps lines; when grouping, also logs the owners holding the most mappings.
size_t CensusMappings(bool group) {
    std::FILE* const maps = std::fopen("/proc/self/maps", "r");
    if (maps == nullptr) {
        return 0;
    }
    std::string text;
    std::array<char, 16384> chunk;
    size_t read;
    while ((read = std::fread(chunk.data(), 1, chunk.size(), maps)) > 0) {
        text.append(chunk.data(), read);
    }
    std::fclose(maps);

    const size_t mappings = static_cast<size_t>(std::count(text.begin(), text.end(), '\n'));
    if (!group) {
        return mappings;
    }

    std::unordered_map<std::string, MappingOwner> owners;
    std::unordered_map<std::string, size_t> host_view_perms;
    size_t host_runs = 0;
    size_t host_perm_splits = 0;
    size_t host_offset_splits = 0;
    size_t host_other_splits = 0;
    bool prev_host_view = false;
    u64 prev_host_stop = 0;
    u64 prev_host_offset_end = 0;
    std::string_view prev_host_perms;
    const std::string_view all{text};
    size_t pos = 0;
    while (pos < all.size()) {
        size_t end = all.find('\n', pos);
        if (end == std::string_view::npos) {
            end = all.size();
        }
        const std::string_view line = all.substr(pos, end - pos);
        pos = end + 1;

        // Fields: range, perms, offset, dev, inode, then the optional path.
        std::array<std::string_view, 5> fields;
        size_t p = 0;
        for (auto& field : fields) {
            while (p < line.size() && line[p] == ' ') {
                ++p;
            }
            size_t q = line.find(' ', p);
            if (q == std::string_view::npos) {
                q = line.size();
            }
            field = line.substr(p, q - p);
            p = q;
        }
        while (p < line.size() && line[p] == ' ') {
            ++p;
        }
        const std::string_view range = fields[0];
        const size_t dash = range.find('-');
        if (dash == std::string_view::npos) {
            continue;
        }
        const u64 start = std::strtoull(std::string{range.substr(0, dash)}.c_str(), nullptr, 16);
        const u64 stop = std::strtoull(std::string{range.substr(dash + 1)}.c_str(), nullptr, 16);
        std::string name = MappingOwnerName(fields[1], line.substr(p));
        const bool is_host_memory = name == "memfd:HostMemory";
        if (is_host_memory) {
            // The kernel merges neighbouring views unless their permissions or file offsets
            // differ, so this says which one keeps guest memory split.
            const u64 offset = std::strtoull(std::string{fields[2]}.c_str(), nullptr, 16);
            ++host_view_perms[std::string{fields[1]}];
            if (prev_host_view && prev_host_stop == start) {
                if (prev_host_perms != fields[1]) {
                    ++host_perm_splits;
                } else if (prev_host_offset_end != offset) {
                    ++host_offset_splits;
                } else {
                    ++host_other_splits;
                }
            } else {
                ++host_runs;
            }
            prev_host_stop = stop;
            prev_host_perms = fields[1];
            prev_host_offset_end = offset + (stop - start);
        }
        prev_host_view = is_host_memory;
        MappingOwner& owner = owners[std::move(name)];
        ++owner.count;
        owner.bytes += stop > start ? static_cast<size_t>(stop - start) : 0;
    }

    std::vector<std::pair<std::string_view, MappingOwner>> sorted;
    sorted.reserve(owners.size());
    for (const auto& [name, owner] : owners) {
        sorted.emplace_back(name, owner);
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return a.second.count > b.second.count; });
    std::string top;
    const size_t shown = (std::min)(sorted.size(), size_t{14});
    for (size_t i = 0; i < shown; ++i) {
        fmt::format_to(std::back_inserter(top), " {}={}/{}M", sorted[i].first,
                       sorted[i].second.count, sorted[i].second.bytes >> 20);
    }
    LOG_INFO(Common_Memory, "RAM census maps: total={} owners={}{}", mappings, owners.size(),
             top);
    std::string perms;
    for (const auto& [perm, count] : host_view_perms) {
        fmt::format_to(std::back_inserter(perms), " {}={}", perm, count);
    }
    LOG_INFO(Common_Memory,
             "RAM census host views: runs={} perm_splits={} offset_splits={} other_splits={}{}",
             host_runs, host_perm_splits, host_offset_splits, host_other_splits, perms);
    return mappings;
}

struct ProcessRss {
    u64 anon{};
    u64 file{};
    u64 shmem{};
    u64 swap{};
};

/// The Rss and swap lines of /proc/self/status, in bytes.
ProcessRss ReadProcessRss() {
    ProcessRss rss;
    std::FILE* const file = std::fopen("/proc/self/status", "r");
    if (file == nullptr) {
        return rss;
    }
    char line[128];
    unsigned long long kib = 0;
    while (std::fgets(line, sizeof(line), file) != nullptr) {
        if (std::sscanf(line, "RssAnon: %llu kB", &kib) == 1) {
            rss.anon = kib << 10;
        } else if (std::sscanf(line, "RssFile: %llu kB", &kib) == 1) {
            rss.file = kib << 10;
        } else if (std::sscanf(line, "RssShmem: %llu kB", &kib) == 1) {
            rss.shmem = kib << 10;
        } else if (std::sscanf(line, "VmSwap: %llu kB", &kib) == 1) {
            rss.swap = kib << 10;
        }
    }
    std::fclose(file);
    return rss;
}

bool RamCensusFast() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_RAM_CENSUS_FAST");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(Common_Memory, "RAM census every 2 s while memory is low: {}",
                 on ? "on (DUFOLIUM_RAM_CENSUS_FAST=1)" : "off (default)");
        return on;
    }();
    return enabled;
}

/// DUFOLIUM_TEST_MEMORY_HOLDERS_METER: the application's resident guest memory by memory state,
/// read with mincore through the guest view (a page mapped at two guest addresses counts twice).
void LogGameRamByState(Core::System& system, Common::HostMemory& host_memory, size_t page_size,
                       size_t punched_mib) {
    const auto begin = std::chrono::steady_clock::now();
    u8* const virtual_base = host_memory.VirtualBasePointer();
    const size_t virtual_size = host_memory.VirtualSize();
    KProcess* const process = system.ApplicationProcess();
    if (virtual_base == nullptr || virtual_size == 0 || process == nullptr) {
        LOG_INFO(Common_Memory,
                 "Memory holders: game RAM by state not read ({}) "
                 "(DUFOLIUM_TEST_MEMORY_HOLDERS_METER)",
                 process == nullptr ? "no application process" : "no guest view");
        return;
    }
    constexpr size_t NumStates = 0x18;
    std::array<u64, NumStates + 1> resident_bytes{}; // the last one: states past Insecure
    std::array<u64, NumStates + 1> mapped_bytes{};
    std::vector<unsigned char> residency;
    size_t blocks = 0;
    size_t unreadable = 0;
    uintptr_t address = 0;
    while (blocks < (size_t{1} << 20)) {
        KMemoryInfo info{};
        Svc::PageInfo page_info{};
        if (process->GetPageTable().QueryInfo(&info, &page_info, address) != ResultSuccess) {
            break;
        }
        ++blocks;
        const uintptr_t start = info.GetAddress();
        const size_t size = info.GetSize();
        const auto state = static_cast<u32>(info.GetState()) & static_cast<u32>(KMemoryState::Mask);
        const bool mapped = (static_cast<u32>(info.GetState()) &
                             static_cast<u32>(KMemoryState::FlagMapped)) != 0;
        if (mapped && size != 0 && start + size <= virtual_size) {
            const size_t slot = (std::min)(static_cast<size_t>(state), NumStates);
            mapped_bytes[slot] += size;
            residency.resize(size / page_size);
            // The guest view as Map placed it: with a direct-mapped guest (NCE) guest addresses
            // are host addresses, and virtual_base + start pointed at nothing (every state read 0).
            void* const view = const_cast<u8*>(host_memory.GuestViewPointer(start));
            if (mincore(view, size, residency.data()) == 0) {
                u64 pages = 0;
                for (const unsigned char page : residency) {
                    pages += page & 0x1;
                }
                resident_bytes[slot] += pages * page_size;
            } else {
                ++unreadable;
            }
        }
        const uintptr_t end = start + size;
        if (size == 0 || end <= address) {
            break;
        }
        address = end;
    }
    static constexpr std::array<const char*, NumStates + 1> names{
        "Free", "Io", "Static", "Code", "CodeData", "Normal", "Shared", "Alias", "AliasCode",
        "AliasCodeData", "Ipc", "Stack", "ThreadLocal", "Transferred", "SharedTransferred",
        "SharedCode", "Inaccessible", "NonSecureIpc", "NonDeviceIpc", "Kernel", "GeneratedCode",
        "CodeOut", "Coverage", "Insecure", "Other"};
    std::string by_state;
    u64 total = 0;
    for (size_t slot = 0; slot < resident_bytes.size(); ++slot) {
        if (mapped_bytes[slot] == 0) {
            continue;
        }
        total += resident_bytes[slot];
        fmt::format_to(std::back_inserter(by_state), " {}={}/{}", names[slot],
                       resident_bytes[slot] >> 20, mapped_bytes[slot] >> 20);
    }
    residency = {};
    LOG_INFO(Common_Memory,
             "Memory holders: game RAM resident by guest state, MiB resident/mapped:{}; total {} "
             "MiB; punched since the last line {} MiB; {} blocks, {} unreadable, read in {} ms "
             "(DUFOLIUM_TEST_MEMORY_HOLDERS_METER)",
             by_state, total >> 20, punched_mib, blocks, unreadable,
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - begin)
                 .count());
}

} // Anonymous namespace

void KMemoryManager::RunRamCensusLoop() {
    Common::LogTestNiceThread("the RAM census thread");
    auto& host_memory = m_system.DeviceMemory().buffer;
    u8* const backing = host_memory.BackingBasePointer();
    const size_t backing_size = host_memory.BackingSize();
    if (backing == nullptr || backing_size == 0) {
        return;
    }
    const long page_size_long = sysconf(_SC_PAGESIZE);
    if (page_size_long <= 0) {
        return;
    }
    const size_t page_size = static_cast<size_t>(page_size_long);
    const size_t resident_pages = backing_size / page_size;
    if (resident_pages == 0) {
        return;
    }
    std::vector<unsigned char> resident(resident_pages);
    size_t census_count = 0;
    bool fast_census = false;
    size_t last_punched_mib = 0;
    while (!m_stop_ram_census.load(std::memory_order_acquire)) {
        if (mincore(backing, resident_pages * page_size, resident.data()) == 0) {
            const std::vector<u8> graphics_server_mask = BuildGraphicsServerMask(resident_pages);
            size_t free_resident_pages = 0;
            size_t allocated_resident_pages = 0;
            size_t graphics_server_resident_pages = 0;
            for (size_t i = 0; i < m_num_managers; ++i) {
                KScopedLightLock lk(m_pool_locks[static_cast<size_t>(m_managers[i].GetPool())]);
                m_managers[i].AccumulateResidentPages(resident.data(), resident_pages, graphics_server_mask,
                                                     free_resident_pages, allocated_resident_pages,
                                                     graphics_server_resident_pages);
            }
            const size_t free_mib = (free_resident_pages * page_size) >> 20;
            const size_t allocated_mib = (allocated_resident_pages * page_size) >> 20;
            const size_t graphics_server_mib = (graphics_server_resident_pages * page_size) >> 20;
            const size_t punched_mib = host_memory.ConsumePunchedBytes() >> 20;
            last_punched_mib = punched_mib;
            // T-167: RssShmem was ~2 GB over free+alloc+gsv. RssShmem counts every mapping of a
            // page (the backing view and each guest view), so the census also gives the memfd's
            // own resident total, the part outside the pools, and the process's Rss lines.
            size_t backing_resident_pages = 0;
            for (size_t page = 0; page < resident_pages; ++page) {
                backing_resident_pages += resident[page] & 0x1;
            }
            const size_t backing_mib = (backing_resident_pages * page_size) >> 20;
            const size_t pooled_mib = free_mib + allocated_mib + graphics_server_mib;
            const ProcessRss rss = ReadProcessRss();
            if (fast_census) {
                LOG_INFO(Common_Memory,
                         "RAM census: free={} MiB alloc={} MiB gsv={} MiB punched+={} MiB "
                         "memfd={} MiB (outside pools {} MiB) RssAnon={} RssFile={} RssShmem={} "
                         "VmSwap={} MiB",
                         free_mib, allocated_mib, graphics_server_mib, punched_mib, backing_mib,
                         backing_mib - (std::min)(backing_mib, pooled_mib), rss.anon >> 20,
                         rss.file >> 20, rss.shmem >> 20, rss.swap >> 20);
            } else {
                const bool group_maps = census_count % 2 == 0;
                const size_t mappings = CensusMappings(group_maps);
                LOG_INFO(Common_Memory,
                         "RAM census: free={} MiB alloc={} MiB gsv={} MiB punched+={} MiB maps={} "
                         "memfd={} MiB (outside pools {} MiB) RssAnon={} RssFile={} RssShmem={} "
                         "VmSwap={} MiB",
                         free_mib, allocated_mib, graphics_server_mib, punched_mib, mappings,
                         backing_mib, backing_mib - (std::min)(backing_mib, pooled_mib),
                         rss.anon >> 20, rss.file >> 20, rss.shmem >> 20, rss.swap >> 20);
            }
        }
        if (Common::MemoryHoldersMeter::Enabled()) [[unlikely]] {
            LogGameRamByState(m_system, host_memory, page_size, last_punched_mib);
        }
        ++census_count;
        // DUFOLIUM_RAM_CENSUS_FAST=1: every 2 s (without the mappings walk) while the host is
        // low on memory, so the census sees a load's last seconds.
        // DUFOLIUM_TEST_MEMORY_HOLDERS_METER: every 10 s.
        const int period = Common::MemoryHoldersMeter::Enabled() ? 10 : 30;
        for (int i = 0; i < period; ++i) {
            if (m_stop_ram_census.load(std::memory_order_acquire)) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::seconds(1));
            fast_census = RamCensusFast() && i >= 1 && Common::IsHostLowOnMemory();
            if (fast_census) {
                break;
            }
        }
    }
}

Result KMemoryManager::AllocatePageGroupImpl(KPageGroup* out, size_t num_pages, Pool pool,
                                             Direction dir, bool unoptimized, bool random) {
    // Choose a heap based on our page size request.
    const s32 heap_index = KPageHeap::GetBlockIndex(num_pages);
    R_UNLESS(0 <= heap_index, ResultOutOfMemory);

    // Ensure that we don't leave anything un-freed.
    ON_RESULT_FAILURE {
        for (const auto& it : *out) {
            auto& manager = this->GetManager(it.GetAddress());
            const size_t node_num_pages = std::min<u64>(
                it.GetNumPages(), (manager.GetEndAddress() - it.GetAddress()) / PageSize);
            manager.Free(it.GetAddress(), node_num_pages);
        }
        out->Finalize();
    };

    // Keep allocating until we've allocated all our pages.
    for (s32 index = heap_index; index >= 0 && num_pages > 0; index--) {
        const size_t pages_per_alloc = KPageHeap::GetBlockNumPages(index);
        for (Impl* cur_manager = this->GetFirstManager(pool, dir); cur_manager != nullptr;
             cur_manager = this->GetNextManager(cur_manager, dir)) {
            while (num_pages >= pages_per_alloc) {
                // Allocate a block.
                KPhysicalAddress allocated_block = cur_manager->AllocateBlock(index, random);
                if (allocated_block == 0) {
                    break;
                }

                // Ensure we don't leak the block if we fail.
                ON_RESULT_FAILURE_2 {
                    cur_manager->Free(allocated_block, pages_per_alloc);
                };

                // Add the block to our group.
                R_TRY(out->AddBlock(allocated_block, pages_per_alloc));

                // Maintain the optimized memory bitmap, if we should.
                if (unoptimized) {
                    cur_manager->TrackUnoptimizedAllocation(m_system.Kernel(), allocated_block,
                                                            pages_per_alloc);
                }

                num_pages -= pages_per_alloc;
            }
        }
    }

    // Only succeed if we allocated as many pages as we wanted.
    R_UNLESS(num_pages == 0, ResultOutOfMemory);

    for (const auto& block : *out) {
        this->MarkUsed(block.GetAddress(), block.GetNumPages());
    }

    // We succeeded!
    R_SUCCEED();
}

bool KMemoryManager::AllocateJoined(KPageGroup* out, size_t num_pages, Pool pool, Direction dir,
                                    bool unoptimized) {
    // Called with the pool's lock held.
    KPhysicalAddress& last_end = m_join_last_end[static_cast<size_t>(pool)];
    Impl* manager = nullptr;
    KPhysicalAddress got{};
    bool after = false;
    if (last_end != 0) {
        for (Impl* cur = this->GetFirstManager(pool, dir); cur != nullptr;
             cur = this->GetNextManager(cur, dir)) {
            if (last_end >= cur->GetAddress() && last_end < cur->GetEndAddress()) {
                if (cur->AllocateAt(last_end, num_pages)) {
                    manager = cur;
                    got = last_end;
                    after = true;
                }
                break;
            }
        }
    }
    if (got == 0) {
        for (Impl* cur = this->GetFirstManager(pool, dir); cur != nullptr;
             cur = this->GetNextManager(cur, dir)) {
            if (const KPhysicalAddress addr = cur->AllocateContiguous(num_pages); addr != 0) {
                manager = cur;
                got = addr;
                break;
            }
        }
    }
    if (got == 0) {
        return false;
    }
    if (out->AddBlock(got, num_pages).IsError()) {
        manager->Free(got, num_pages);
        out->Finalize();
        return false;
    }
    if (unoptimized) {
        manager->TrackUnoptimizedAllocation(m_system.Kernel(), got, num_pages);
    }
    this->MarkUsed(got, num_pages);
    last_end = got + num_pages * PageSize;
    (after ? Common::g_maps_census.phys_join_after : Common::g_maps_census.phys_join_whole)
        .fetch_add(1, std::memory_order_relaxed);
    return true;
}

Result KMemoryManager::AllocateAndOpen(KPageGroup* out, size_t num_pages, u32 option) {
    ASSERT(out != nullptr);
    ASSERT(out->GetNumPages() == 0);

    // Early return if we're allocating no pages.
    R_SUCCEED_IF(num_pages == 0);

    // Lock the pool that we're allocating from.
    const auto [pool, dir] = DecodeOption(option);
    KScopedLightLock lk(m_pool_locks[static_cast<size_t>(pool)]);

    // Allocate the page group.
    // Keep backing offsets monotonic for contiguous guest allocations.
    R_TRY(this->AllocatePageGroupImpl(out, num_pages, pool, dir,
                                      m_has_optimized_process[static_cast<size_t>(pool)], false));

    // Open the first reference to the pages.
    for (const auto& block : *out) {
        KPhysicalAddress cur_address = block.GetAddress();
        size_t remaining_pages = block.GetNumPages();
        while (remaining_pages > 0) {
            // Get the manager for the current address.
            auto& manager = this->GetManager(cur_address);

            // Process part or all of the block.
            const size_t cur_pages =
                (std::min)(remaining_pages, manager.GetPageOffsetToEnd(cur_address));
            manager.OpenFirst(cur_address, cur_pages);

            // Advance.
            cur_address += cur_pages * PageSize;
            remaining_pages -= cur_pages;
        }
    }

    R_SUCCEED();
}

Result KMemoryManager::AllocateForProcess(KPageGroup* out, size_t num_pages, u32 option,
                                          u64 process_id, u8 fill_pattern) {
    ASSERT(out != nullptr);
    ASSERT(out->GetNumPages() == 0);

    // Decode the option.
    const auto [pool, dir] = DecodeOption(option);

    // Allocate the memory.
    bool optimized;
    {
        // Lock the pool that we're allocating from.
        KScopedLightLock lk(m_pool_locks[static_cast<size_t>(pool)]);

        // Check if we have an optimized process.
        const bool has_optimized = m_has_optimized_process[static_cast<size_t>(pool)];
        const bool is_optimized = m_optimized_process_ids[static_cast<size_t>(pool)] == process_id;

        // Allocate the page group.
        // DUFOLIUM_TEST_PHYS_JOIN=1 (a test, restart; unset or 0 = off): the usual path cuts a
        // request into power-of-two blocks, each from the lowest free block of its size, so one
        // request's pages and the next request's land apart and each piece needs a host mapping
        // of its own. With it on, a request first takes the pages right after the previous
        // one's, then one contiguous range, and only then the usual path.
        static const bool join = [] {
            const char* const value = std::getenv("DUFOLIUM_TEST_PHYS_JOIN");
            const bool on = value != nullptr && value[0] == '1';
            LOG_INFO(Kernel, "Process memory requests joined into contiguous pages: {} "
                             "(DUFOLIUM_TEST_PHYS_JOIN)",
                     on ? "on" : "off");
            return on;
        }();
        const bool unoptimized = has_optimized && !is_optimized;
        if (!join || !this->AllocateJoined(out, num_pages, pool, dir, unoptimized)) {
            R_TRY(this->AllocatePageGroupImpl(out, num_pages, pool, dir, unoptimized, false));
            if (join) {
                Common::g_maps_census.phys_join_usual.fetch_add(1, std::memory_order_relaxed);
                KPhysicalAddress end{};
                for (const auto& block : *out) {
                    end = block.GetAddress() + block.GetNumPages() * PageSize;
                }
                m_join_last_end[static_cast<size_t>(pool)] = end;
            }
        }

        // DUFOLIUM_MAPS_CENSUS: how the pages came (counts only, under the pool lock).
        if (Common::MapsCensusEnabled()) [[unlikely]] {
            static KPhysicalAddress last_end{};
            auto& census = Common::g_maps_census;
            census.phys_alloc_calls.fetch_add(1, std::memory_order_relaxed);
            census.phys_alloc_pages.fetch_add(num_pages, std::memory_order_relaxed);
            for (const auto& block : *out) {
                census.phys_alloc_blocks.fetch_add(1, std::memory_order_relaxed);
                if (block.GetNumPages() == 1) {
                    census.phys_alloc_single_page_blocks.fetch_add(1, std::memory_order_relaxed);
                }
                if (block.GetAddress() == last_end) {
                    census.phys_alloc_continuing_blocks.fetch_add(1, std::memory_order_relaxed);
                }
                last_end = block.GetAddress() + block.GetNumPages() * PageSize;
            }
        }

        // Set whether we should optimize.
        optimized = has_optimized && is_optimized;
    }

    // Perform optimized memory tracking, if we should.
    if (optimized) {
        // Iterate over the allocated blocks.
        for (const auto& block : *out) {
            // Get the block extents.
            const KPhysicalAddress block_address = block.GetAddress();
            const size_t block_pages = block.GetNumPages();

            // If it has no pages, we don't need to do anything.
            if (block_pages == 0) {
                continue;
            }

            // Fill all the pages that we need to fill.
            bool any_new = false;
            {
                KPhysicalAddress cur_address = block_address;
                size_t remaining_pages = block_pages;
                while (remaining_pages > 0) {
                    // Get the manager for the current address.
                    auto& manager = this->GetManager(cur_address);

                    // Process part or all of the block.
                    const size_t cur_pages =
                        (std::min)(remaining_pages, manager.GetPageOffsetToEnd(cur_address));
                    any_new = manager.ProcessOptimizedAllocation(m_system.Kernel(), cur_address,
                                                                 cur_pages, fill_pattern);

                    // Advance.
                    cur_address += cur_pages * PageSize;
                    remaining_pages -= cur_pages;
                }
            }

            // If there are new pages, update tracking for the allocation.
            if (any_new) {
                // Update tracking for the allocation.
                KPhysicalAddress cur_address = block_address;
                size_t remaining_pages = block_pages;
                while (remaining_pages > 0) {
                    // Get the manager for the current address.
                    auto& manager = this->GetManager(cur_address);

                    // Lock the pool for the manager.
                    KScopedLightLock lk(m_pool_locks[static_cast<size_t>(manager.GetPool())]);

                    // Track some or all of the current pages.
                    const size_t cur_pages =
                        (std::min)(remaining_pages, manager.GetPageOffsetToEnd(cur_address));
                    manager.TrackOptimizedAllocation(m_system.Kernel(), cur_address, cur_pages);

                    // Advance.
                    cur_address += cur_pages * PageSize;
                    remaining_pages -= cur_pages;
                }
            }
        }
    } else {
        // Set all the allocated memory.
        for (const auto& block : *out) {
            m_system.DeviceMemory().buffer.ClearBackingRegion(GetInteger(block.GetAddress()) -
                                                                  Core::DramMemoryMap::Base,
                                                              block.GetSize(), fill_pattern);
        }
    }

    R_SUCCEED();
}

size_t KMemoryManager::Impl::Initialize(KPhysicalAddress address, size_t size,
                                        KVirtualAddress management, KVirtualAddress management_end,
                                        Pool p) {
    // Calculate management sizes.
    const size_t ref_count_size = (size / PageSize) * sizeof(u16);
    const size_t optimize_map_size = CalculateOptimizedProcessOverheadSize(size);
    const size_t manager_size = Common::AlignUp(optimize_map_size + ref_count_size, PageSize);
    const size_t page_heap_size = KPageHeap::CalculateManagementOverheadSize(size);
    const size_t total_management_size = manager_size + page_heap_size;
    ASSERT(manager_size <= total_management_size);
    ASSERT(management + total_management_size <= management_end);
    ASSERT(Common::IsAligned(total_management_size, PageSize));

    // Setup region.
    m_pool = p;
    m_management_region = management;
    // DUFOLIUM_TEST_KERNEL_REFCOUNT_EXACT=1 (a test, restart): one count per page of this
    // manager's own heap. Every index is GetPageOffset() inside m_heap (Open, OpenFirst, Close,
    // AccumulateResidentPages), so the counts past the heap's page count are never read; sized for
    // the whole DRAM, each manager's zero-filled vector holds the whole DRAM's count (u16 per page).
    static const bool exact_counts = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_KERNEL_REFCOUNT_EXACT");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(Kernel, "Kernel page reference counts sized to each heap = {} "
                         "(DUFOLIUM_TEST_KERNEL_REFCOUNT_EXACT, a test)",
                 on ? 1 : 0);
        return on;
    }();
    const size_t whole_count =
        Kernel::Board::Nintendo::Nx::KSystemControl::Init::GetIntendedMemorySize() / PageSize;
    if (!exact_counts) {
        m_page_reference_counts.resize(whole_count);
    }
    ASSERT(Common::IsAligned(GetInteger(m_management_region), PageSize));

    // Initialize the manager's KPageHeap.
    m_heap.Initialize(address, size, management + manager_size, page_heap_size);
    if (exact_counts) {
        const size_t own_count = (std::max)(size, m_heap.GetSize()) / PageSize;
        m_page_reference_counts.resize(own_count);
        LOG_INFO(Kernel, "Kernel page reference counts: pool {} heap {} MiB, {} counts ({} KiB) "
                         "instead of {} ({} KiB)",
                 static_cast<u32>(p), size >> 20, own_count, (own_count * sizeof(RefCount)) >> 10,
                 whole_count, (whole_count * sizeof(RefCount)) >> 10);
    }

    return total_management_size;
}

void KMemoryManager::Impl::InitializeOptimizedMemory(KernelCore& kernel) {
    auto optimize_pa = KPageTable::GetHeapPhysicalAddress(kernel, m_management_region);
    auto* optimize_map = kernel.System().DeviceMemory().GetPointer<u64>(optimize_pa);

    std::memset(optimize_map, 0, CalculateOptimizedProcessOverheadSize(m_heap.GetSize()));
}

void KMemoryManager::Impl::TrackUnoptimizedAllocation(KernelCore& kernel, KPhysicalAddress block,
                                                      size_t num_pages) {
    auto optimize_pa = KPageTable::GetHeapPhysicalAddress(kernel, m_management_region);
    auto* optimize_map = kernel.System().DeviceMemory().GetPointer<u64>(optimize_pa);

    // Get the range we're tracking.
    size_t offset = this->GetPageOffset(block);
    const size_t last = offset + num_pages - 1;

    // Track.
    while (offset <= last) {
        // Mark the page as not being optimized-allocated.
        optimize_map[offset / Common::BitSize<u64>()] &=
            ~(u64(1) << (offset % Common::BitSize<u64>()));

        offset++;
    }
}

void KMemoryManager::Impl::TrackOptimizedAllocation(KernelCore& kernel, KPhysicalAddress block,
                                                    size_t num_pages) {
    auto optimize_pa = KPageTable::GetHeapPhysicalAddress(kernel, m_management_region);
    auto* optimize_map = kernel.System().DeviceMemory().GetPointer<u64>(optimize_pa);

    // Get the range we're tracking.
    size_t offset = this->GetPageOffset(block);
    const size_t last = offset + num_pages - 1;

    // Track.
    while (offset <= last) {
        // Mark the page as being optimized-allocated.
        optimize_map[offset / Common::BitSize<u64>()] |=
            (u64(1) << (offset % Common::BitSize<u64>()));

        offset++;
    }
}

bool KMemoryManager::Impl::ProcessOptimizedAllocation(KernelCore& kernel, KPhysicalAddress block,
                                                      size_t num_pages, u8 fill_pattern) {
    auto& device_memory = kernel.System().DeviceMemory();
    auto optimize_pa = KPageTable::GetHeapPhysicalAddress(kernel, m_management_region);
    auto* optimize_map = device_memory.GetPointer<u64>(optimize_pa);

    // We want to return whether any pages were newly allocated.
    bool any_new = false;

    // Get the range we're processing.
    size_t offset = this->GetPageOffset(block);
    const size_t last = offset + num_pages - 1;

    // Process.
    while (offset <= last) {
        // Check if the page has been optimized-allocated before.
        if ((optimize_map[offset / Common::BitSize<u64>()] &
             (u64(1) << (offset % Common::BitSize<u64>()))) == 0) {
            // If not, it's new.
            any_new = true;

            // Fill the page (a zero fill skips pages that are still zero).
            device_memory.buffer.ClearBackingRegion(
                GetInteger(m_heap.GetAddress()) + offset * PageSize - Core::DramMemoryMap::Base,
                PageSize, fill_pattern);
        }

        offset++;
    }

    // Return the number of pages we processed.
    return any_new;
}

void KMemoryManager::Impl::AccumulateResidentPages(
    const unsigned char* resident, size_t resident_pages, const std::vector<u8>& graphics_server_page_mask,
    size_t& free_resident_pages, size_t& allocated_resident_pages,
    size_t& graphics_server_resident_pages) const {
    const size_t base_page = (GetInteger(m_heap.GetAddress()) - Core::DramMemoryMap::Base) / PageSize;
    const size_t page_count = m_heap.GetSize() / PageSize;
    for (size_t i = 0; i < page_count; ++i) {
        const size_t global_page = base_page + i;
        if (global_page >= resident_pages || (resident[global_page] & 0x1) == 0) {
            continue;
        }
        if (global_page < graphics_server_page_mask.size() && graphics_server_page_mask[global_page] != 0) {
            graphics_server_resident_pages++;
        } else if (m_page_reference_counts[i] == 0) {
            free_resident_pages++;
        } else {
            allocated_resident_pages++;
        }
    }
}

size_t KMemoryManager::Impl::CalculateManagementOverheadSize(size_t region_size) {
    const size_t ref_count_size = (region_size / PageSize) * sizeof(u16);
    const size_t optimize_map_size =
        (Common::AlignUp((region_size / PageSize), Common::BitSize<u64>()) /
         Common::BitSize<u64>()) *
        sizeof(u64);
    const size_t manager_meta_size = Common::AlignUp(optimize_map_size + ref_count_size, PageSize);
    const size_t page_heap_size = KPageHeap::CalculateManagementOverheadSize(region_size);
    return manager_meta_size + page_heap_size;
}

} // namespace Kernel
