// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <pthread.h>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/switch_use.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/common_types.h"
#include "common/literals.h"
#include "common/logging.h"
#include <ranges>
#include "video_core/vulkan_common/unbacked_fallback.h"
#include "video_core/vulkan_common/allocator_use_meter.h"
#include "video_core/vulkan_common/vma.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/gpu_logging/gpu_logging.h"
#include "common/settings.h"

namespace Vulkan {
namespace {

constexpr u32 AllocationCensusMaxSites = 128;

struct AllocationCensusSlot {
    std::atomic<u64> bytes{};
    std::atomic<u64> allocations{};
    const char* file_name{};
    u32 line{};
};

std::array<AllocationCensusSlot, AllocationCensusMaxSites> allocation_census_slots{};
std::mutex allocation_census_mutex;
std::unordered_map<std::string, u32> allocation_census_site_ids;
std::atomic<u32> allocation_census_registered_sites{};
std::atomic<u64> allocation_census_unknown_bytes{};
std::atomic<u64> allocation_census_unknown_allocations{};

u32 GetAllocationCensusSiteId(const std::source_location& location) {
    const std::string_view full_file = location.file_name();
    const u32 line = location.line();
    std::string key{full_file};
    key.push_back(':');
    key += std::to_string(line);
    {
        std::scoped_lock lock{allocation_census_mutex};
        if (const auto it = allocation_census_site_ids.find(key);
            it != allocation_census_site_ids.end()) {
            return it->second;
        }
        if (allocation_census_site_ids.size() >= AllocationCensusMaxSites) {
            return 0;
        }
        const u32 id = static_cast<u32>(allocation_census_site_ids.size()) + 1;
        allocation_census_site_ids.emplace(key, id);
        AllocationCensusSlot& slot = allocation_census_slots[id - 1];
        slot.file_name = location.file_name();
        slot.line = line;
        allocation_census_registered_sites.store(static_cast<u32>(allocation_census_site_ids.size()),
                                                 std::memory_order_relaxed);
        return id;
    }
}

u32 SiteIdFromUserData(void* user_data) {
    const uintptr_t value = reinterpret_cast<uintptr_t>(user_data);
    if (value == 0 || value > AllocationCensusMaxSites) {
        return 0;
    }
    return static_cast<u32>(value);
}

void AddAllocationCensus(u32 site_id, u64 bytes, u64 allocations) {
    if (site_id == 0) {
        allocation_census_unknown_bytes.fetch_add(bytes, std::memory_order_relaxed);
        allocation_census_unknown_allocations.fetch_add(allocations, std::memory_order_relaxed);
        return;
    }
    AllocationCensusSlot& slot = allocation_census_slots[site_id - 1];
    slot.bytes.fetch_add(bytes, std::memory_order_relaxed);
    slot.allocations.fetch_add(allocations, std::memory_order_relaxed);
}

void SubAllocationCensus(u32 site_id, u64 bytes, u64 allocations) {
    if (site_id == 0) {
        allocation_census_unknown_bytes.fetch_sub(bytes, std::memory_order_relaxed);
        allocation_census_unknown_allocations.fetch_sub(allocations, std::memory_order_relaxed);
        return;
    }
    AllocationCensusSlot& slot = allocation_census_slots[site_id - 1];
    slot.bytes.fetch_sub(bytes, std::memory_order_relaxed);
    slot.allocations.fetch_sub(allocations, std::memory_order_relaxed);
}

// Helpers translating MemoryUsage to flags/usage

    [[maybe_unused]] VkMemoryPropertyFlags MemoryUsagePropertyFlags(MemoryUsage usage) {
        switch (usage) {
            case MemoryUsage::DeviceLocal:
                return VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            case MemoryUsage::Upload:
                return VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            case MemoryUsage::Download:
                return VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            case MemoryUsage::Stream:
                return VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        }
        ASSERT_MSG(false, "Invalid memory usage={}", usage);
        return VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    }

    [[nodiscard]] VkMemoryPropertyFlags MemoryUsagePreferredVmaFlags(MemoryUsage usage) {
        if (usage == MemoryUsage::Download) {
            return VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        }
        return usage != MemoryUsage::DeviceLocal ? VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                                    : VkMemoryPropertyFlagBits{};
    }

    [[nodiscard]] VmaAllocationCreateFlags MemoryUsageVmaFlags(MemoryUsage usage) {
        switch (usage) {
            case MemoryUsage::Upload:
            case MemoryUsage::Stream:
                return VMA_ALLOCATION_CREATE_MAPPED_BIT |
                        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
            case MemoryUsage::Download:
                return VMA_ALLOCATION_CREATE_MAPPED_BIT |
                        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
            case MemoryUsage::DeviceLocal:
                return {};
        }
        return {};
    }

    [[nodiscard]] VmaMemoryUsage MemoryUsageVma(MemoryUsage usage) {
        switch (usage) {
            case MemoryUsage::DeviceLocal:
            case MemoryUsage::Stream:
                return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
            case MemoryUsage::Upload:
            case MemoryUsage::Download:
                return VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        }
        return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    }

/// PERF-45 (DUFOLIUM_PERF_IMAGE_RECYCLE=1): render targets the game makes and drops frame after
/// frame (town: ~12 a frame, 91% from clears) each took a dedicated allocation, a new kernel
/// buffer object with zeroed pages (~5.5% of the GPU back thread). Released images of 8 MiB or
/// more wait here, with their memory, for an image of the same creation info: at most
/// RecycleCapBytesOf() and RecycleTtl(), and all of them go when an allocation fails.
[[nodiscard]] bool ImageRecycleEnabled() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_IMAGE_RECYCLE");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan, "Perf image recycling: {} (DUFOLIUM_PERF_IMAGE_RECYCLE)",
                 enabled ? "on" : "off");
        return enabled;
    }();
    return on;
}

/// DUFOLIUM_PERF_IMAGE_RECYCLE_MIN_KIB (default 8192): the smallest image kept. Lower it for
/// small render targets made and dropped every frame.
[[nodiscard]] u64 RecycleMinBytes() {
    static const u64 min_bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_IMAGE_RECYCLE_MIN_KIB");
        const u64 kib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        const u64 bytes = kib != 0 ? (std::min)(kib, u64{160} << 10) << 10 : u64{8} << 20;
        if (value != nullptr) {
            LOG_INFO(Render_Vulkan, "Perf image recycling: images of {} KiB or more kept "
                     "(DUFOLIUM_PERF_IMAGE_RECYCLE_MIN_KIB)", bytes >> 10);
        }
        return bytes;
    }();
    return min_bytes;
}
/// DUFOLIUM_TEST_IMAGE_RECYCLE_CAP_MIB=<n> (a test, restart): the most device memory released
/// images may hold while they wait for reuse, in MiB (unset or 0: 160 as before).
[[nodiscard]] u64 RecycleCapBytesOf() {
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_IMAGE_RECYCLE_CAP_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        const u64 cap = mib != 0 ? mib : 160;
        if (mib != 0) {
            Common::SwitchUse::Arm(Common::SwitchUse::Id::ImageRecycleCapMib);
        }
        LOG_INFO(Render_Vulkan,
                 "Perf image recycling: released images waiting for reuse hold at most {} MiB "
                 "(DUFOLIUM_TEST_IMAGE_RECYCLE_CAP_MIB={})",
                 cap, value != nullptr ? value : "unset");
        return cap << 20;
    }();
    return bytes;
}
constexpr auto DefaultRecycleTtl = std::chrono::seconds{3};
/// DUFOLIUM_TEST_IMAGE_RECYCLE_TTL_S=<n> (a test, restart, 4..30): released images wait n
/// seconds for reuse instead of 3. Area reloads delete the old area's images ~5 s before the
/// new area makes its ~1000 (main24/loop2-area-load-frame-1219.md), so at 3 s they are gone.
/// Unset, 0 or out of range: 3 s as before. Still bounded by the cap and dropped on a failed
/// allocation.
[[nodiscard]] std::chrono::seconds RecycleTtl() {
    static const std::chrono::seconds ttl = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_IMAGE_RECYCLE_TTL_S");
        const u64 s = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        const bool on = s >= 4 && s <= 30;
        if (on) {
            Common::SwitchUse::Arm(Common::SwitchUse::Id::ImageRecycleTtlS);
        }
        LOG_INFO(Render_Vulkan,
                 "Perf image recycling: released images wait at most {} s for reuse "
                 "(DUFOLIUM_TEST_IMAGE_RECYCLE_TTL_S={})",
                 on ? s : u64{3}, value != nullptr ? value : "unset");
        return on ? std::chrono::seconds{s} : DefaultRecycleTtl;
    }();
    return ttl;
}

/// What makes two images interchangeable, or 0 for an image that is never recycled.
[[nodiscard]] u64 RecycleKey(const VkImageCreateInfo& ci) {
    if ((ci.flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                     VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_ALIAS_BIT)) != 0 ||
        ci.sharingMode != VK_SHARING_MODE_EXCLUSIVE) {
        return 0;
    }
    u64 hash = 0xcbf29ce484222325ULL;
    const auto mix = [&hash](u64 value) {
        hash ^= value;
        hash *= 0x100000001b3ULL;
        hash ^= hash >> 29;
    };
    mix(ci.flags);
    mix(ci.imageType);
    mix(ci.format);
    mix(ci.extent.width);
    mix(ci.extent.height);
    mix(ci.extent.depth);
    mix(ci.mipLevels);
    mix(ci.arrayLayers);
    mix(ci.samples);
    mix(ci.tiling);
    mix(ci.usage);
    mix(ci.initialLayout);
    for (const auto* next = static_cast<const VkBaseInStructure*>(ci.pNext); next != nullptr;
         next = next->pNext) {
        if (next->sType != VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
            return 0; // unknown extension structs: not recycled
        }
        const auto* list = reinterpret_cast<const VkImageFormatListCreateInfo*>(next);
        mix(0xF0F0ULL + list->viewFormatCount);
        for (u32 i = 0; i < list->viewFormatCount; ++i) {
            mix(list->pViewFormats[i]);
        }
    }
    return hash == 0 ? 1 : hash;
}

/// The creation info without the extent: two images that differ only in size (log only).
[[nodiscard]] u64 RecycleShape(const VkImageCreateInfo& ci) {
    VkImageCreateInfo shape = ci;
    shape.extent = VkExtent3D{1, 1, 1};
    return RecycleKey(shape);
}

struct RecycledImage {
    VmaAllocator allocator;
    VkImage handle;
    VmaAllocation allocation;
    VkImageUsageFlags usage;
    u64 key;
    u64 bytes;
    std::chrono::steady_clock::time_point released;
};

struct ImageRecycler {
    std::mutex mutex;
    std::vector<RecycledImage> entries; ///< Oldest first
    u64 bytes = 0;
    VkDevice owner = nullptr;
    const vk::DeviceDispatch* dld = nullptr;
    u64 reused = 0;
    u64 kept = 0;
    /// Why an image that could be recycled was made new (log only): nothing waiting, only images
    /// of its format and usage in another size, nothing of its format and usage; and after
    /// making it, whether it was too small to keep when released.
    u64 miss_empty = 0;
    u64 miss_other_size = 0;
    u64 miss_other_shape = 0;
    std::atomic<u64> made_small{};
    std::atomic<u64> made_small_bytes{};
    u64 released_large = 0;
    u64 evicted = 0;
    u64 expired = 0;
    std::unordered_map<u64, u64> shape_of_key; ///< recycle key -> RecycleShape
    std::chrono::steady_clock::time_point window{};

    /// Destroys an entry for real (with the memory census), the mutex held.
    void Destroy(const RecycledImage& entry) {
        bytes -= entry.bytes;
        vk::Image doomed(entry.handle, entry.usage, owner, entry.allocator, entry.allocation, *dld);
    }

    void ExpireLocked(std::chrono::steady_clock::time_point now) {
        size_t drop = 0;
        while (drop < entries.size() && now - entries[drop].released > RecycleTtl()) {
            Destroy(entries[drop]);
            ++drop;
            ++expired;
        }
        entries.erase(entries.begin(), entries.begin() + static_cast<std::ptrdiff_t>(drop));
    }

    void Flush() {
        std::scoped_lock lock{mutex};
        for (const RecycledImage& entry : entries) {
            Destroy(entry);
        }
        entries.clear();
    }

    void ReportLocked(std::chrono::steady_clock::time_point now) {
        if (window == std::chrono::steady_clock::time_point{}) {
            window = now;
            return;
        }
        const double seconds = std::chrono::duration<double>(now - window).count();
        if (seconds < 10.0) {
            return;
        }
        LOG_INFO(Render_Vulkan,
                 "Image recycling per second: {:.1f} kept, {:.1f} reused; {} waiting, {} MiB",
                 static_cast<double>(kept) / seconds, static_cast<double>(reused) / seconds,
                 entries.size(), bytes >> 20);
        const u64 small = made_small.exchange(0, std::memory_order_relaxed);
        const u64 small_bytes = made_small_bytes.exchange(0, std::memory_order_relaxed);
        LOG_INFO(Render_Vulkan,
                 "Image recycling misses per second: {:.1f} nothing waiting, {:.1f} only other "
                 "sizes of the same format and usage waiting, {:.1f} nothing of that format and "
                 "usage; made new below the {} KiB minimum (never kept): {:.1f} (mean {} KiB); "
                 "released over the cap {:.1f}, evicted for the cap {:.1f}, expired {:.1f}",
                 static_cast<double>(miss_empty) / seconds,
                 static_cast<double>(miss_other_size) / seconds,
                 static_cast<double>(miss_other_shape) / seconds, RecycleMinBytes() >> 10,
                 static_cast<double>(small) / seconds, small == 0 ? 0 : (small_bytes / small) >> 10,
                 static_cast<double>(released_large) / seconds,
                 static_cast<double>(evicted) / seconds, static_cast<double>(expired) / seconds);
        kept = reused = 0;
        miss_empty = miss_other_size = miss_other_shape = 0;
        released_large = evicted = expired = 0;
        window = now;
    }
};

ImageRecycler g_recycler;

/// DUFOLIUM_GPU_PROFILE (log only): time to make an image or a buffer on the calling thread, by
/// kind and by size, logged every 10 s.
struct CreateTimer {
    static constexpr size_t Kinds = 3; // new image, recycled image, buffer
    static constexpr size_t Buckets = 6; // <256 KiB, <1 MiB, <4 MiB, <8 MiB, <16 MiB, more
    std::array<std::array<std::atomic<u64>, Buckets>, Kinds> count{};
    std::array<std::array<std::atomic<u64>, Buckets>, Kinds> ns{};
    std::array<std::array<std::atomic<u64>, Buckets>, Kinds> max_ns{};
    std::atomic<s64> window_ns{};
    /// New images of 4 MiB or more (4-8 MiB, 8 MiB and up): why the recycler had none
    /// (LargeMiss), and whether VMA took a new memory block for them; count and time.
    enum LargeMiss : size_t { NothingWaiting, OtherSizes, OtherShape, NotRecyclable, MissKinds };
    std::array<std::array<std::atomic<u64>, MissKinds>, 2> large_miss{};
    std::array<std::array<std::atomic<u64>, MissKinds>, 2> large_miss_ns{};
    std::array<std::atomic<u64>, 2> large_new_block{};
    std::array<std::atomic<u64>, 2> large_new_block_ns{};

    void NoteLarge(u64 bytes, size_t miss, bool new_block, s64 start) {
        if (bytes < (u64{4} << 20)) {
            return;
        }
        const size_t size_class = bytes < (u64{8} << 20) ? 0 : 1;
        const u64 took = static_cast<u64>(Now() - start);
        large_miss[size_class][miss].fetch_add(1, std::memory_order_relaxed);
        large_miss_ns[size_class][miss].fetch_add(took, std::memory_order_relaxed);
        if (new_block) {
            large_new_block[size_class].fetch_add(1, std::memory_order_relaxed);
            large_new_block_ns[size_class].fetch_add(took, std::memory_order_relaxed);
        }
    }

    static bool On() {
        static const bool on = [] {
            const char* const value = std::getenv("DUFOLIUM_GPU_PROFILE");
            return value != nullptr && value[0] != '0';
        }();
        return on;
    }
    static s64 Now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    void Note(size_t kind, u64 bytes, s64 start) {
        const s64 now = Now();
        const u64 took = static_cast<u64>(now - start);
        const size_t bucket = bytes < (u64{256} << 10) ? 0
                              : bytes < (u64{1} << 20) ? 1
                              : bytes < (u64{4} << 20) ? 2
                              : bytes < (u64{8} << 20)  ? 3
                              : bytes < (u64{16} << 20) ? 4
                                                        : 5;
        count[kind][bucket].fetch_add(1, std::memory_order_relaxed);
        ns[kind][bucket].fetch_add(took, std::memory_order_relaxed);
        u64 seen = max_ns[kind][bucket].load(std::memory_order_relaxed);
        while (took > seen &&
               !max_ns[kind][bucket].compare_exchange_weak(seen, took, std::memory_order_relaxed)) {
        }
        s64 window = window_ns.load(std::memory_order_relaxed);
        if (window == 0) {
            window_ns.compare_exchange_strong(window, now, std::memory_order_relaxed);
            return;
        }
        if (now - window < 10'000'000'000LL ||
            !window_ns.compare_exchange_strong(window, now, std::memory_order_relaxed)) {
            return;
        }
        const double seconds = static_cast<double>(now - window) / 1e9;
        static constexpr std::array<const char*, Kinds> kind_names{"new image", "recycled image",
                                                                   "buffer"};
        static constexpr std::array<const char*, Buckets> bucket_names{
            "<256K", "<1M", "<4M", "<8M", "<16M", ">=16M"};
        std::string text;
        for (size_t k = 0; k < Kinds; ++k) {
            u64 kind_count = 0;
            u64 kind_ns = 0;
            std::string parts;
            for (size_t b = 0; b < Buckets; ++b) {
                const u64 c = count[k][b].exchange(0, std::memory_order_relaxed);
                const u64 t = ns[k][b].exchange(0, std::memory_order_relaxed);
                const u64 m = max_ns[k][b].exchange(0, std::memory_order_relaxed);
                kind_count += c;
                kind_ns += t;
                if (c != 0) {
                    parts += fmt::format(" {} {:.1f}/s mean {:.1f} us max {:.0f} us;",
                                         bucket_names[b], static_cast<double>(c) / seconds,
                                         static_cast<double>(t) / 1e3 / static_cast<double>(c),
                                         static_cast<double>(m) / 1e3);
                }
            }
            text += fmt::format(" {}: {:.1f}/s, {:.2f} ms/s;{}", kind_names[k],
                                static_cast<double>(kind_count) / seconds,
                                static_cast<double>(kind_ns) / 1e6 / seconds, parts);
        }
        LOG_INFO(Render_Vulkan, "Create time (PERF-11b, all threads, {:.1f} s):{}", seconds, text);
        static constexpr std::array<const char*, MissKinds> miss_names{
            "nothing waiting", "only other sizes of its format and usage waiting",
            "nothing of its format and usage", "not recyclable (dedicated or recycling off)"};
        static constexpr std::array<const char*, 2> class_names{"4-8 MiB", "8 MiB and up"};
        std::string large;
        for (size_t c = 0; c < 2; ++c) {
            large += fmt::format(" {}:", class_names[c]);
            for (size_t m = 0; m < MissKinds; ++m) {
                const u64 n = large_miss[c][m].exchange(0, std::memory_order_relaxed);
                const u64 t = large_miss_ns[c][m].exchange(0, std::memory_order_relaxed);
                large += fmt::format(" {} {:.1f}/s {:.2f} ms/s;", miss_names[m],
                                     static_cast<double>(n) / seconds,
                                     static_cast<double>(t) / 1e6 / seconds);
            }
            const u64 n = large_new_block[c].exchange(0, std::memory_order_relaxed);
            const u64 t = large_new_block_ns[c].exchange(0, std::memory_order_relaxed);
            large += fmt::format(" of all those, a new memory block {:.1f}/s {:.2f} ms/s;",
                                 static_cast<double>(n) / seconds,
                                 static_cast<double>(t) / 1e6 / seconds);
        }
        LOG_INFO(Render_Vulkan, "New images of 4 MiB or more, by recycling miss (log only):{}",
                 large);
    }
};
CreateTimer g_create_timer;

/// DUFOLIUM_GPU_PROFILE (log only): the first 200 buffers of 16 MiB or more, with where and on
/// which thread they were made and how long it took.
void NoteLargeBufferCreate(u64 bytes, MemoryUsage usage, s64 start,
                           const std::source_location& location) {
    if (bytes < (u64{16} << 20)) {
        return;
    }
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) >= 200) {
        return;
    }
    std::array<char, 16> name{};
    pthread_getname_np(pthread_self(), name.data(), name.size());
    std::string_view file{location.file_name()};
    if (const size_t slash = file.find_last_of("/\\"); slash != std::string_view::npos) {
        file.remove_prefix(slash + 1);
    }
    LOG_INFO(Render_Vulkan, "Large buffer made: {} MiB, usage {}, {:.2f} ms on {} at {}:{}",
             bytes >> 20, static_cast<int>(usage),
             static_cast<double>(CreateTimer::Now() - start) / 1e6, name.data(), file,
             location.line());
}

bool RecycleImageHook(VmaAllocator allocator, VkImage image, VmaAllocation allocation,
                      VkImageUsageFlags usage, u64 key) noexcept {
    VmaAllocationInfo info{};
    vmaGetAllocationInfo(allocator, allocation, &info);
    if (info.size < RecycleMinBytes() || info.size > RecycleCapBytesOf()) {
        if (info.size > RecycleCapBytesOf()) {
            std::scoped_lock lock{g_recycler.mutex};
            ++g_recycler.released_large;
            Common::SwitchUse::Add(Common::SwitchUse::Id::ImageRecycleCapMib);
        }
        return false;
    }
    const auto now = std::chrono::steady_clock::now();
    std::scoped_lock lock{g_recycler.mutex};
    g_recycler.ExpireLocked(now);
    while (!g_recycler.entries.empty() && g_recycler.bytes + info.size > RecycleCapBytesOf()) {
        g_recycler.Destroy(g_recycler.entries.front());
        g_recycler.entries.erase(g_recycler.entries.begin());
        ++g_recycler.evicted;
        Common::SwitchUse::Add(Common::SwitchUse::Id::ImageRecycleCapMib);
    }
    g_recycler.entries.push_back({allocator, image, allocation, usage, key, info.size, now});
    g_recycler.bytes += info.size;
    ++g_recycler.kept;
    g_recycler.ReportLocked(now);
    return true;
}

/// A waiting image made with the same creation info, newest first.
[[nodiscard]] std::optional<RecycledImage> TakeRecycled(u64 key, u64 shape, size_t* miss) {
    const auto now = std::chrono::steady_clock::now();
    std::scoped_lock lock{g_recycler.mutex};
    g_recycler.ExpireLocked(now);
    if (g_recycler.shape_of_key.size() < 4096) {
        g_recycler.shape_of_key.emplace(key, shape);
    }
    for (size_t i = g_recycler.entries.size(); i-- > 0;) {
        if (g_recycler.entries[i].key == key) {
            RecycledImage entry = g_recycler.entries[i];
            g_recycler.entries.erase(g_recycler.entries.begin() + static_cast<std::ptrdiff_t>(i));
            g_recycler.bytes -= entry.bytes;
            ++g_recycler.reused;
            if (now - entry.released > DefaultRecycleTtl) {
                // Use count: a reuse the 3 s default would have missed (no-op unless armed).
                Common::SwitchUse::Add(Common::SwitchUse::Id::ImageRecycleTtlS);
            }
            g_recycler.ReportLocked(now);
            return entry;
        }
    }
    if (g_recycler.entries.empty()) {
        ++g_recycler.miss_empty;
        *miss = CreateTimer::NothingWaiting;
    } else if (std::ranges::any_of(g_recycler.entries, [&](const RecycledImage& entry) {
                   const auto it = g_recycler.shape_of_key.find(entry.key);
                   return it != g_recycler.shape_of_key.end() && it->second == shape;
               })) {
        ++g_recycler.miss_other_size;
        *miss = CreateTimer::OtherSizes;
    } else {
        ++g_recycler.miss_other_shape;
        *miss = CreateTimer::OtherShape;
    }
    g_recycler.ReportLocked(now);
    return std::nullopt;
}

/// DUFOLIUM_TEST_STAGING_POOL=1 (default off): staging buffers (StagingBufferPool) of up to half a
/// block go to a VMA pool of their own (Device::SeparatePool::Staging, 16 MiB blocks). In the
/// default blocks, images made in the same seconds share their blocks and keep them after the
/// staging buffers are freed.
bool StagingPoolEnabled() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_STAGING_POOL");
        const bool enabled = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(Render_Vulkan, "Staging buffers in their own pool: {}",
                 enabled ? "on, buffers up to 8 MiB in 16 MiB blocks (DUFOLIUM_TEST_STAGING_POOL)"
                         : "off (DUFOLIUM_TEST_STAGING_POOL unset or 0)");
        return enabled;
    }();
    return on;
}

std::atomic<u64> g_staging_pool_buffers{};
std::atomic<u64> g_staging_pool_bytes{};
std::atomic<u64> g_staging_pool_fallbacks{};
} // namespace

void TagAllocationForCensus(VmaAllocationCreateInfo& alloc_ci,
                            const std::source_location& location) {
    const u32 site_id = GetAllocationCensusSiteId(location);
    alloc_ci.pUserData = reinterpret_cast<void*>(static_cast<uintptr_t>(site_id));
}

void NoteAllocationCreatedForCensus(const VmaAllocationInfo& alloc_info) {
    AddAllocationCensus(SiteIdFromUserData(alloc_info.pUserData), alloc_info.size, 1);
    if (CreateTimer::On()) [[unlikely]] {
        NoteVmaAllocationCreated(alloc_info.deviceMemory, alloc_info.offset, alloc_info.size);
    }
}

void NoteAllocationFreedForCensus(const VmaAllocationInfo& alloc_info) {
    SubAllocationCensus(SiteIdFromUserData(alloc_info.pUserData), alloc_info.size, 1);
}

AllocationCensusTotals ReadAllocationCensusTotals(size_t max_sites) {
    AllocationCensusTotals totals{};
    totals.unknown_bytes = allocation_census_unknown_bytes.load(std::memory_order_relaxed);
    totals.unknown_allocations =
        allocation_census_unknown_allocations.load(std::memory_order_relaxed);
    totals.registered_sites = allocation_census_registered_sites.load(std::memory_order_relaxed);
    totals.sites.reserve(AllocationCensusMaxSites);
    for (u32 i = 0; i < AllocationCensusMaxSites; ++i) {
        const AllocationCensusSlot& slot = allocation_census_slots[i];
        const u64 bytes = slot.bytes.load(std::memory_order_relaxed);
        const u64 allocations = slot.allocations.load(std::memory_order_relaxed);
        if (slot.file_name == nullptr || bytes == 0 || allocations == 0) {
            continue;
        }
        totals.sites.push_back(AllocationCensusSite{
            .file_name = slot.file_name,
            .line = slot.line,
            .bytes = bytes,
            .allocations = allocations,
        });
        totals.total_bytes += bytes;
        totals.total_allocations += allocations;
    }
    totals.total_bytes += totals.unknown_bytes;
    totals.total_allocations += totals.unknown_allocations;
    std::sort(totals.sites.begin(), totals.sites.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.bytes > rhs.bytes;
    });
    if (totals.sites.size() > max_sites) {
        totals.sites.resize(max_sites);
    }
    return totals;
}

u64 VmaSlackPinsThresholdBytes() {
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_VMA_SLACK_PINS");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        if (mib != 0) {
            LOG_INFO(Render_Vulkan,
                     "Memory holders Q14b: on, VMA slack blocks described when unused block space "
                     "reaches {} MiB (DUFOLIUM_TEST_VMA_SLACK_PINS)",
                     mib);
        } else {
            LOG_INFO(Render_Vulkan,
                     "Memory holders Q14b: off (DUFOLIUM_TEST_VMA_SLACK_PINS unset or 0)");
        }
        return mib << 20;
    }();
    return bytes;
}

u64 VmaUnusedBlockBytes(VmaAllocator allocator) {
    if (allocator == nullptr) {
        return 0;
    }
    VmaTotalStatistics total{};
    vmaCalculateStatistics(allocator, &total);
    const VmaStatistics& s = total.total.statistics;
    return s.blockBytes > s.allocationBytes ? s.blockBytes - s.allocationBytes : 0;
}

namespace {
/// Meter Q14b: one block of VMA's detailed map (default pools only) and its live suballocations.
struct SlackPinsBlock {
    u32 memory_type{};
    u64 total{};
    u64 unused{};
    u64 largest_live{};
    std::vector<std::pair<u32, u64>> sites; // (kind << 16 | site id, bytes)
};

/// Reads the tokens of VMA's JSON stats string in order. The layout is VMA's own
/// (VmaAllocator_T::PrintDetailedMap, v3.3.0): "DefaultPools" { "Type N" { "Blocks" { "i" {
/// "TotalBytes", "UnusedBytes", ..., "Suballocations" [ { "Offset", "Type", "Size", "Usage",
/// "CustomData" } ] } }, "DedicatedAllocations" [ ... ] } }, then "CustomPools".
class SlackPinsReader {
public:
    explicit SlackPinsReader(std::string_view text_) : text{text_} {}

    enum class Token { End, Open, Close, String, Number };

    Token Next() {
        while (pos < text.size()) {
            const char c = text[pos];
            if (c == '{' || c == '[') {
                ++pos;
                return Token::Open;
            }
            if (c == '}' || c == ']') {
                ++pos;
                return Token::Close;
            }
            if (c == '"') {
                const size_t start = ++pos;
                while (pos < text.size() && text[pos] != '"') {
                    pos += text[pos] == '\\' ? 2 : 1;
                }
                string = text.substr(start, (std::min)(pos, text.size()) - start);
                ++pos;
                SkipSpace();
                is_key = pos < text.size() && text[pos] == ':';
                return Token::String;
            }
            if (c >= '0' && c <= '9') {
                number = 0;
                while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
                    number = number * 10 + static_cast<u64>(text[pos] - '0');
                    ++pos;
                }
                // Fractions and exponents (none in the map) end at the next separator.
                while (pos < text.size() && text[pos] != ',' && text[pos] != '}' &&
                       text[pos] != ']') {
                    ++pos;
                }
                return Token::Number;
            }
            ++pos; // ':' ',' spaces, true/false/null
        }
        return Token::End;
    }

    std::string_view string;
    u64 number{};
    bool is_key{};

private:
    void SkipSpace() {
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\n' || text[pos] == '\r' ||
                                     text[pos] == '\t')) {
            ++pos;
        }
    }

    std::string_view text;
    size_t pos{};
};

std::string SlackPinsSiteName(u32 site_id) {
    if (site_id == 0 || site_id > AllocationCensusMaxSites) {
        return "untagged";
    }
    const AllocationCensusSlot& slot = allocation_census_slots[site_id - 1];
    if (slot.file_name == nullptr) {
        return fmt::format("site {}", site_id);
    }
    std::string_view file{slot.file_name};
    if (const size_t slash = file.find_last_of("/\\"); slash != std::string_view::npos) {
        file.remove_prefix(slash + 1);
    }
    return fmt::format("{}:{}", file, slot.line);
}
} // namespace

std::string DescribeVmaSlackPins(VmaAllocator allocator) {
    if (allocator == nullptr) {
        return "no allocator";
    }
    char* stats = nullptr;
    vmaBuildStatsString(allocator, &stats, VK_TRUE);
    if (stats == nullptr) {
        return "no stats string";
    }
    const std::string_view text{stats};
    const size_t text_bytes = text.size();
    std::vector<SlackPinsBlock> blocks;

    // Live suballocation kinds: 0 render target image (colour/depth attachment usage), 1 other
    // image, 2 buffer, 3 other.
    struct Pending {
        bool open{};
        bool free{};
        u32 kind{3};
        u64 size{};
        u64 usage{};
        u32 site{};
    } pending;
    std::array<u64, 4> kind_bytes{};
    std::array<u64, 4> kind_count{};
    std::array<u64, 4> size_bucket_bytes{}; // <1 MiB, 1-4 MiB, 4-16 MiB, >=16 MiB
    std::array<u64, 4> size_bucket_count{};
    std::unordered_map<u64, std::pair<u64, u64>> groups; // (kind << 32 | site) -> bytes, count

    SlackPinsReader reader{text};
    bool in_default = false;
    bool in_dedicated = false;
    u32 memory_type = 0;
    std::string_view last_key;
    for (SlackPinsReader::Token token = reader.Next(); token != SlackPinsReader::Token::End;
         token = reader.Next()) {
        if (token == SlackPinsReader::Token::Open) {
            pending = Pending{.open = true};
            continue;
        }
        if (token == SlackPinsReader::Token::Close) {
            if (pending.open && in_default && !in_dedicated && !pending.free &&
                pending.size != 0 && !blocks.empty()) {
                // Usage comes after Type in the map, so render targets are told apart here.
                if (pending.kind == 1 &&
                    (pending.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0) {
                    pending.kind = 0;
                }
                SlackPinsBlock& block = blocks.back();
                block.sites.emplace_back((pending.kind << 16) | pending.site, pending.size);
                block.largest_live = (std::max)(block.largest_live, pending.size);
            }
            pending = Pending{};
            continue;
        }
        if (token == SlackPinsReader::Token::String && reader.is_key) {
            last_key = reader.string;
            if (last_key == "DefaultPools") {
                in_default = true;
            } else if (last_key == "CustomPools") {
                in_default = false;
            } else if (in_default && last_key.starts_with("Type ")) {
                memory_type = static_cast<u32>(
                    std::strtoul(std::string{last_key.substr(5)}.c_str(), nullptr, 10));
                in_dedicated = false;
            } else if (last_key == "DedicatedAllocations") {
                in_dedicated = true;
            }
            continue;
        }
        if (!in_default || in_dedicated) {
            continue;
        }
        if (token == SlackPinsReader::Token::Number) {
            if (last_key == "TotalBytes") {
                blocks.push_back(SlackPinsBlock{.memory_type = memory_type, .total = reader.number});
                pending = Pending{};
            } else if (last_key == "UnusedBytes" && !blocks.empty()) {
                blocks.back().unused = reader.number;
            } else if (last_key == "Size") {
                pending.size = reader.number;
            } else if (last_key == "Usage") {
                pending.usage = reader.number;
            }
            continue;
        }
        if (token == SlackPinsReader::Token::String) {
            if (last_key == "Type") {
                const std::string_view type = reader.string;
                pending.free = type == "FREE";
                pending.kind = type.starts_with("IMAGE") ? 1 : type == "BUFFER" ? 2 : 3;
            } else if (last_key == "CustomData") {
                const u64 value =
                    std::strtoull(std::string{reader.string}.c_str(), nullptr, 16);
                pending.site = value <= AllocationCensusMaxSites ? static_cast<u32>(value) : 0;
            }
        }
    }
    vmaFreeStatsString(allocator, stats);

    u64 slack_blocks = 0;
    u64 slack_total = 0;
    u64 slack_unused = 0;
    u64 other_blocks = 0;
    u64 other_total = 0;
    u64 other_unused = 0;
    std::vector<const SlackPinsBlock*> slack;
    for (const SlackPinsBlock& block : blocks) {
        if (block.unused * 4 < block.total) {
            ++other_blocks;
            other_total += block.total;
            other_unused += block.unused;
            continue;
        }
        ++slack_blocks;
        slack_total += block.total;
        slack_unused += block.unused;
        slack.push_back(&block);
        for (const auto& [kind_site, bytes] : block.sites) {
            const u32 kind = kind_site >> 16;
            const u32 site = kind_site & 0xffff;
            kind_bytes[kind] += bytes;
            ++kind_count[kind];
            const size_t bucket = bytes < (1ULL << 20)   ? 0
                                  : bytes < (4ULL << 20)  ? 1
                                  : bytes < (16ULL << 20) ? 2
                                                          : 3;
            size_bucket_bytes[bucket] += bytes;
            ++size_bucket_count[bucket];
            auto& group = groups[(u64{kind} << 32) | site];
            group.first += bytes;
            ++group.second;
        }
    }
    static constexpr std::array<const char*, 4> kind_names{"render-target images", "other images",
                                                           "buffers", "other"};
    std::string text_out = fmt::format(
        "default pools: {} blocks with a quarter or more unused: {} MiB, unused {} MiB; {} other "
        "blocks: {} MiB, unused {} MiB; map {} KiB. Live in the slack blocks:",
        slack_blocks, slack_total >> 20, slack_unused >> 20, other_blocks, other_total >> 20,
        other_unused >> 20, text_bytes >> 10);
    for (size_t kind = 0; kind < kind_names.size(); ++kind) {
        if (kind_count[kind] != 0) {
            text_out += fmt::format(" {} {} ({} KiB);", kind_names[kind], kind_count[kind],
                                    kind_bytes[kind] >> 10);
        }
    }
    static constexpr std::array<const char*, 4> bucket_names{"<1 MiB", "1-4 MiB", "4-16 MiB",
                                                             ">=16 MiB"};
    text_out += " sizes";
    for (size_t bucket = 0; bucket < bucket_names.size(); ++bucket) {
        text_out += fmt::format(" {} {} ({} KiB)", bucket_names[bucket], size_bucket_count[bucket],
                                size_bucket_bytes[bucket] >> 10);
    }
    std::vector<std::pair<u64, std::pair<u64, u64>>> sorted_groups(groups.begin(), groups.end());
    std::sort(sorted_groups.begin(), sorted_groups.end(),
              [](const auto& lhs, const auto& rhs) { return lhs.second.first > rhs.second.first; });
    text_out += "; by site:";
    for (size_t i = 0; i < (std::min<size_t>)(10, sorted_groups.size()); ++i) {
        const auto& [key, value] = sorted_groups[i];
        text_out += fmt::format(" {} {} {} ({} KiB);", kind_names[key >> 32],
                                SlackPinsSiteName(static_cast<u32>(key & 0xffff)), value.second,
                                value.first >> 10);
    }
    std::sort(slack.begin(), slack.end(),
              [](const SlackPinsBlock* lhs, const SlackPinsBlock* rhs) {
                  return lhs->unused > rhs->unused;
              });
    text_out += " most unused:";
    for (size_t i = 0; i < (std::min<size_t>)(6, slack.size()); ++i) {
        const SlackPinsBlock& block = *slack[i];
        text_out += fmt::format(" type {} {}/{} MiB unused, {} live, largest {} KiB;",
                                block.memory_type, block.unused >> 20, block.total >> 20,
                                block.sites.size(), block.largest_live >> 10);
    }
    return text_out;
}

//MemoryCommit is now VMA-backed
MemoryCommit::MemoryCommit(VmaAllocator alloc, VmaAllocation a,
                            const VmaAllocationInfo &info) noexcept
        : allocator{alloc}, allocation{a}, memory{info.deviceMemory},
            offset{info.offset}, size{info.size}, mapped_ptr{info.pMappedData} {
    // Log GPU memory allocation
    if (GPU::Logging::IsActive() &&
        Settings::values.gpu_log_memory_tracking.GetValue()) {
        GPU::Logging::GPULogger::GetInstance().LogMemoryAllocation(
            reinterpret_cast<uintptr_t>(memory),
            static_cast<u64>(size),
            0  // Memory property flags (not easily available from VMA)
        );
    }
}

MemoryCommit::~MemoryCommit() { Release(); }

MemoryCommit::MemoryCommit(MemoryCommit &&rhs) noexcept
        : allocator{std::exchange(rhs.allocator, nullptr)},
            allocation{std::exchange(rhs.allocation, nullptr)},
            memory{std::exchange(rhs.memory, VK_NULL_HANDLE)},
            offset{std::exchange(rhs.offset, 0)},
            size{std::exchange(rhs.size, 0)},
            mapped_ptr{std::exchange(rhs.mapped_ptr, nullptr)} {}

MemoryCommit &MemoryCommit::operator=(MemoryCommit &&rhs) noexcept {
    if (this != &rhs) {
        Release();
        allocator = std::exchange(rhs.allocator, nullptr);
        allocation = std::exchange(rhs.allocation, nullptr);
        memory = std::exchange(rhs.memory, VK_NULL_HANDLE);
        offset = std::exchange(rhs.offset, 0);
        size = std::exchange(rhs.size, 0);
        mapped_ptr = std::exchange(rhs.mapped_ptr, nullptr);
    }
    return *this;
}

std::span<u8> MemoryCommit::Map()
{
    AllocatorUse::Scope allocator_use{"a memory map"};
    if (!allocation) return {};
    if (!mapped_ptr) {
        if (vmaMapMemory(allocator, allocation, &mapped_ptr) != VK_SUCCESS) return {};
    }
    const size_t n = static_cast<size_t>(std::min<VkDeviceSize>(size,
                                                                (std::numeric_limits<size_t>::max)()));
    return std::span<u8>{static_cast<u8 *>(mapped_ptr), n};
}

std::span<const u8> MemoryCommit::Map() const
{
    if (!allocation) return {};
    if (!mapped_ptr) {
        void *p = nullptr;
        if (vmaMapMemory(allocator, allocation, &p) != VK_SUCCESS) return {};
        const_cast<MemoryCommit *>(this)->mapped_ptr = p;
    }
    const size_t n = static_cast<size_t>(std::min<VkDeviceSize>(size,
                                                                (std::numeric_limits<size_t>::max)()));
    return std::span<const u8>{static_cast<const u8 *>(mapped_ptr), n};
}

void MemoryCommit::Unmap()
{
    AllocatorUse::Scope allocator_use{"a memory unmap"};
    if (allocation && mapped_ptr) {
        vmaUnmapMemory(allocator, allocation);
        mapped_ptr = nullptr;
    }
}

void MemoryCommit::Release() {
    AllocatorUse::Scope allocator_use{"a memory release"};
    if (allocation && allocator) {
        // Log GPU memory deallocation
        if (GPU::Logging::IsActive() &&
            Settings::values.gpu_log_memory_tracking.GetValue() &&
            memory != VK_NULL_HANDLE) {
            GPU::Logging::GPULogger::GetInstance().LogMemoryDeallocation(
                reinterpret_cast<uintptr_t>(memory)
            );
        }

        if (mapped_ptr) {
            vmaUnmapMemory(allocator, allocation);
            mapped_ptr = nullptr;
        }
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(allocator, allocation, &info);
        NoteAllocationFreedForCensus(info);
        vmaFreeMemory(allocator, allocation);
    }
    allocation = nullptr;
    allocator = nullptr;
    memory = VK_NULL_HANDLE;
    offset = 0;
    size = 0;
}

MemoryAllocator::MemoryAllocator(const Device &device_)
        : device{device_}, allocator{device.GetAllocator()},
            properties{device_.GetPhysical().GetMemoryProperties().memoryProperties},
            buffer_image_granularity{
                    device_.GetPhysical().GetProperties().limits.bufferImageGranularity} {

    // Preserve the previous "RenderDoc small heap" trimming behavior that we had in original vma minus the heap bug
    if (device.HasDebuggingToolAttached())
    {
        using namespace Common::Literals;
        ForEachDeviceLocalHostVisibleHeap(device, [this](size_t heap_idx, VkMemoryHeap &heap) {
            if (heap.size <= 256_MiB) {
                for (u32 t = 0; t < properties.memoryTypeCount; ++t) {
                    if (properties.memoryTypes[t].heapIndex == heap_idx) {
                        valid_memory_types &= ~(1u << t);
                    }
                }
            }
        });
    }
    static_cast<void>(StagingPoolEnabled()); // boot echo
    static_cast<void>(VmaSlackPinsThresholdBytes()); // boot echo (meter Q14b)
}

MemoryAllocator::~MemoryAllocator() {
    // PERF-45: images waiting for reuse go before the allocator does.
    if (vk::g_image_recycle_hook == &RecycleImageHook) {
        vk::g_image_recycle_hook = nullptr;
    }
    g_recycler.Flush();
}

u64 ReadAllocationCensusBytes() {
    u64 bytes = allocation_census_unknown_bytes.load(std::memory_order_relaxed);
    for (const AllocationCensusSlot& slot : allocation_census_slots) {
        bytes += slot.bytes.load(std::memory_order_relaxed);
    }
    return bytes;
}

u64 ReadRecycledImageBytes() {
    std::scoped_lock lock{g_recycler.mutex};
    return g_recycler.bytes;
}

void MemoryAllocator::ReleaseRecycledImages() const {
    if (ImageRecycleEnabled()) {
        g_recycler.Flush();
    }
}

vk::Image MemoryAllocator::CreateImage(const VkImageCreateInfo& ci, bool dedicated,
                                       std::source_location location) const
{
    vk::Image image;
    vk::Check(AllocateImage(ci, dedicated, false, image, location));
    return image;
}

vk::Image MemoryAllocator::TryCreateImage(const VkImageCreateInfo& ci, bool dedicated,
                                          std::source_location location) const {
    vk::Image image;
    const VkResult result = AllocateImage(ci, dedicated, true, image, location);
    if (result != VK_ERROR_OUT_OF_DEVICE_MEMORY && result != VK_ERROR_OUT_OF_HOST_MEMORY) {
        vk::Check(result);
    }
    return image;
}

VkResult MemoryAllocator::AllocateImage(const VkImageCreateInfo& ci, bool dedicated, bool may_fail,
                                        vk::Image& image, std::source_location location) const {
    AllocatorUse::Scope allocator_use{"an image allocation"};
    const VmaAllocTag alloc_tag{VmaAllocTag::Kind::Image, ci.extent.width, ci.extent.height,
                                static_cast<u64>(ci.format), location};
    const s64 create_start = CreateTimer::On() ? CreateTimer::Now() : 0;
    VmaAllocationCreateInfo alloc_ci = {
            // Best fit: images freed by the thousand leave holes in the blocks, which new ones
            // should fill before VMA takes another block.
            .flags = static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT |
                                                           VMA_ALLOCATION_CREATE_STRATEGY_MIN_MEMORY_BIT) |
                     (dedicated ? VmaAllocationCreateFlags{VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT}
                               : VmaAllocationCreateFlags{0}),
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            .requiredFlags = 0,
            .preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            .memoryTypeBits = 0,
            .pool = VK_NULL_HANDLE,
            .pUserData = nullptr,
            .priority = 0.f,
    };
    TagAllocationForCensus(alloc_ci, location);

    // PERF-45: an image of the same shape released a moment ago, with its memory. Images the
    // caller asked to be dedicated skip it.
    const u64 recycle_key = ImageRecycleEnabled() && !dedicated ? RecycleKey(ci) : 0;
    size_t recycle_miss = CreateTimer::NotRecyclable;
    if (recycle_key != 0) {
        if (vk::g_image_recycle_hook == nullptr) {
            std::scoped_lock lock{g_recycler.mutex};
            g_recycler.owner = *device.GetLogical();
            g_recycler.dld = &device.GetDispatchLoader();
            vk::g_image_recycle_hook = &RecycleImageHook;
        }
        if (const std::optional<RecycledImage> reused =
                TakeRecycled(recycle_key, RecycleShape(ci), &recycle_miss)) {
            image = vk::Image(reused->handle, reused->usage, *device.GetLogical(),
                              reused->allocator, reused->allocation, device.GetDispatchLoader());
            image.SetRecycleKey(recycle_key);
            if (create_start != 0) {
                g_create_timer.Note(1, reused->bytes, create_start);
            }
            return VK_SUCCESS;
        }
    }

    VkImage handle{};
    VmaAllocation allocation{};
    VmaAllocationInfo alloc_info{};
    const u64 texels = u64{ci.extent.width} * ci.extent.height * ci.extent.depth * ci.arrayLayers;
    const bool huge = texels > MaxBackedImageTexels;
    // Profile only: memory blocks before the create, to see whether it took a new one.
    const auto block_count = [&] {
        std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
        vmaGetHeapBudgets(allocator, budgets.data());
        u64 blocks = 0;
        for (const VmaBudget& budget : budgets) {
            blocks += budget.statistics.blockCount;
        }
        return blocks;
    };
    const u64 blocks_before = create_start != 0 ? block_count() : 0;
    VkResult result =
        huge ? VK_ERROR_OUT_OF_DEVICE_MEMORY
             : vmaCreateImage(allocator, &ci, &alloc_ci, &handle, &allocation, &alloc_info);
    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !huge && ImageRecycleEnabled()) {
        // PERF-45: memory waiting for reuse comes back first.
        g_recycler.Flush();
        result = vmaCreateImage(allocator, &ci, &alloc_ci, &handle, &allocation, &alloc_info);
    }
    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !huge) {
        // Over the device memory budget (Switch 2 titles fill 8 GB cards): let the driver page
        // it out rather than failing the draw and aborting.
        static u32 logged{};
        if (logged++ < 32) {
            LOG_WARNING(Render_Vulkan,
                        "Image {}x{}x{} ({} levels, {} layers, format {}) is over the memory "
                        "budget; allocating it anyway",
                        ci.extent.width, ci.extent.height, ci.extent.depth, ci.mipLevels,
                        ci.arrayLayers, static_cast<u32>(ci.format));
        }
        pressure_events.fetch_add(1, std::memory_order_relaxed);
        VmaAllocationCreateInfo relaxed = alloc_ci;
        relaxed.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
        result = vmaCreateImage(allocator, &ci, &relaxed, &handle, &allocation, &alloc_info);
    }
    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !huge) {
        // Still out of device memory: a real image in host memory (slow, but valid) beats one
        // with nothing bound, which AMD's drivers do not survive being sampled.
        VmaAllocationCreateInfo host = alloc_ci;
        host.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
        host.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        host.preferredFlags = 0;
        result = vmaCreateImage(allocator, &ci, &host, &handle, &allocation, &alloc_info);
        static u32 host_logged{};
        if (result == VK_SUCCESS && host_logged++ < 16) {
            LOG_WARNING(Render_Vulkan,
                        "Image {}x{}x{} ({} levels, {} layers, format {}) is out of device memory; "
                        "placed in host memory",
                        ci.extent.width, ci.extent.height, ci.extent.depth, ci.mipLevels,
                        ci.arrayLayers, static_cast<u32>(ci.format));
        }
    }
    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !huge) {
        pressure_events.fetch_add(1, std::memory_order_relaxed);
    }
    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY && ci.imageType != VK_IMAGE_TYPE_1D &&
        UsesUnbackedFallback(texels, may_fail)) {
        // Too big to back at all, e.g. title 1's sparse virtual texture arrays (8192x8192,
        // 68 layers, ~23 GB): on the console only resident tiles have memory. Use an image with
        // nothing bound, so views and copies still work, instead of aborting. A smaller image
        // gets one only for a caller that would throw otherwise.
        if (vk::Image sparse = CreateUnbackedImage(ci, false, location)) {
            LOG_WARNING(Render_Vulkan,
                        "Image {}x{}x{} ({} levels, {} layers, format {}) does not fit; using an "
                        "unbacked sparse image",
                        ci.extent.width, ci.extent.height, ci.extent.depth, ci.mipLevels,
                        ci.arrayLayers, static_cast<u32>(ci.format));
            image = std::move(sparse);
            return VK_SUCCESS;
        }
    }
    if (result != VK_SUCCESS) {
        failed_images.fetch_add(1, std::memory_order_relaxed);
        static u32 failed_logged{};
        if (failed_logged == 0) {
            LogMemoryStatistics(device);
        }
        if (failed_logged++ < 32) {
            LOG_ERROR(Render_Vulkan, "Image {}x{}x{} ({} levels, {} layers, format {}) failed: {}",
                      ci.extent.width, ci.extent.height, ci.extent.depth, ci.mipLevels,
                      ci.arrayLayers, static_cast<u32>(ci.format), static_cast<int>(result));
        }
        return result;
    }
    NoteAllocationCreatedForCensus(alloc_info);
    NoteHostPlacement(allocation, alloc_info.size, true);

    // DUFOLIUM_GPU_PROFILE: images with 8 MiB or more of device memory, as the driver sized them.
    static const bool profile = [] {
        const char* const value = std::getenv("DUFOLIUM_GPU_PROFILE");
        return value != nullptr && value[0] != '0'; // =0 forces the profile off
    }();
    if (profile && alloc_info.size >= (u64{8} << 20)) {
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 200) {
            LOG_INFO(Render_Vulkan, "Image memory: {}x{}x{} levels {} layers {} format {}: {} MiB",
                     ci.extent.width, ci.extent.height, ci.extent.depth, ci.mipLevels,
                     ci.arrayLayers, static_cast<u32>(ci.format), alloc_info.size >> 20);
        }
    }

    // Log GPU memory allocation for images
    if (GPU::Logging::IsActive() &&
        Settings::values.gpu_log_memory_tracking.GetValue()) {
        GPU::Logging::GPULogger::GetInstance().LogMemoryAllocation(
            reinterpret_cast<uintptr_t>(alloc_info.deviceMemory),
            static_cast<u64>(alloc_info.size),
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        );
    }

    image = vk::Image(handle, ci.usage, *device.GetLogical(), allocator, allocation,
                      device.GetDispatchLoader());
    if (recycle_key != 0 && alloc_info.size >= RecycleMinBytes()) {
        image.SetRecycleKey(recycle_key);
    } else if (recycle_key != 0) {
        g_recycler.made_small.fetch_add(1, std::memory_order_relaxed);
        g_recycler.made_small_bytes.fetch_add(alloc_info.size, std::memory_order_relaxed);
    }
    if (create_start != 0) {
        g_create_timer.NoteLarge(alloc_info.size, recycle_miss, block_count() > blocks_before,
                                 create_start);
        g_create_timer.Note(0, alloc_info.size, create_start);
    }
    return VK_SUCCESS;
}

void MemoryAllocator::NoteHostPlacement(VmaAllocation allocation, VkDeviceSize size, bool is_image) const {
    if (allocation == VK_NULL_HANDLE || device.IsIntegrated()) {
        return;
    }
    VkMemoryPropertyFlags flags{};
    vmaGetAllocationMemoryProperties(allocator, allocation, &flags);
    if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
        return;
    }
    const u64 total = spilled_bytes.fetch_add(size, std::memory_order_relaxed) + size;
    spill_pending.fetch_add(size, std::memory_order_relaxed);
    constexpr s64 Interval = std::chrono::nanoseconds{std::chrono::seconds{2}}.count();
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    bool log = spill_logged.fetch_add(1, std::memory_order_relaxed) < 32;
    if (!log) {
        s64 last = last_spill_log.load(std::memory_order_relaxed);
        log = now - last >= Interval &&
              last_spill_log.compare_exchange_strong(last, now, std::memory_order_relaxed);
    }
    if (log) {
        LOG_WARNING(Render_Vulkan,
                    "Device-local {} of {} KiB placed in host memory (device heap over budget; "
                    "{} MiB so far)",
                    is_image ? "image" : "buffer", size >> 10, total >> 20);
    }
}

vk::Image MemoryAllocator::CreateUnbackedImage(const VkImageCreateInfo& ci, bool aliased,
                                               std::source_location) const {
    AllocatorUse::Scope allocator_use{"an unbacked image creation"};
    if (ci.imageType == VK_IMAGE_TYPE_1D) {
        return vk::Image{};
    }
    VkImageCreateInfo sparse_ci = ci;
    sparse_ci.flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
    if (aliased) {
        sparse_ci.flags |= VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
    }
    VkImage sparse{};
    if (device.GetDispatchLoader().vkCreateImage(*device.GetLogical(), &sparse_ci, nullptr,
                                                 &sparse) != VK_SUCCESS) {
        return vk::Image{};
    }
    return vk::Image(sparse, ci.usage, *device.GetLogical(), allocator, VK_NULL_HANDLE,
                     device.GetDispatchLoader());
}

VmaAllocation MemoryAllocator::AllocateSparseMemory(const VkMemoryRequirements &requirements,
                                                   VkDeviceMemory &memory,
                                                   VkDeviceSize &offset,
                                                   std::source_location location) const {
    AllocatorUse::Scope allocator_use{"a sparse memory allocation"};
    const VmaAllocTag alloc_tag{VmaAllocTag::Kind::Sparse, requirements.size, 0, 0, location};
    VmaAllocationCreateInfo alloc_ci{
        .flags = 0,
        .usage = VMA_MEMORY_USAGE_UNKNOWN,
        .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        .preferredFlags = 0,
        .memoryTypeBits = requirements.memoryTypeBits,
        .pool = VK_NULL_HANDLE,
        .pUserData = nullptr,
        .priority = 0.f,
    };
    TagAllocationForCensus(alloc_ci, location);
    VmaAllocation allocation{};
    VmaAllocationInfo info{};
    // In a pool of their own (see Device::SeparatePool); anything over half a block, or a pool
    // allocation that fails, takes the default blocks.
    u32 memory_type{};
    if (requirements.size <= Device::SeparatePoolBlockSize / 2 &&
        vmaFindMemoryTypeIndex(allocator, requirements.memoryTypeBits, &alloc_ci, &memory_type) ==
            VK_SUCCESS) {
        if (const VmaPool pool =
                device.GetSeparatePool(Device::SeparatePool::SparsePages, memory_type)) {
            VmaAllocationCreateInfo pool_ci = alloc_ci;
            pool_ci.pool = pool;
            if (vmaAllocateMemory(allocator, &requirements, &pool_ci, &allocation, &info) ==
                VK_SUCCESS) {
                NoteAllocationCreatedForCensus(info);
                memory = info.deviceMemory;
                offset = info.offset;
                return allocation;
            }
        }
    }
    if (vmaAllocateMemory(allocator, &requirements, &alloc_ci, &allocation, &info) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    NoteAllocationCreatedForCensus(info);
    memory = info.deviceMemory;
    offset = info.offset;
    return allocation;
}

void MemoryAllocator::FreeSparseMemory(VmaAllocation allocation) const {
    AllocatorUse::Scope allocator_use{"a sparse memory release"};
    if (allocation != VK_NULL_HANDLE) {
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(allocator, allocation, &info);
        NoteAllocationFreedForCensus(info);
        vmaFreeMemory(allocator, allocation);
    }
}

bool MemoryAllocator::CreateBufferInSeparatePool(const VkBufferCreateInfo& ci, MemoryUsage usage,
                                                 const VmaAllocationCreateInfo& alloc_ci,
                                                 VkBuffer& handle, VmaAllocation& allocation,
                                                 VmaAllocationInfo& alloc_info,
                                                 std::source_location location) const {
    // The buffer cache's buffers, churned by its collector: in a pool of their own (see
    // Device::SeparatePool). Anything over half a block takes the default blocks (dedicated).
    if (usage != MemoryUsage::DeviceLocal ||
        ci.size > Device::SeparatePoolBlockBytes(Device::SeparatePool::DeviceBuffers) / 2) {
        return false;
    }
    u32 memory_type{};
    {
        std::scoped_lock lk{buffer_type_mutex};
        const auto key = (u64{ci.usage} << 32) | ci.flags;
        if (const auto it = buffer_memory_types.find(key); it != buffer_memory_types.end()) {
            memory_type = it->second;
        } else if (vmaFindMemoryTypeIndexForBufferInfo(allocator, &ci, &alloc_ci, &memory_type) ==
                   VK_SUCCESS) {
            buffer_memory_types.emplace(key, memory_type);
        } else {
            return false;
        }
    }
    const VmaPool pool = device.GetSeparatePool(Device::SeparatePool::DeviceBuffers, memory_type);
    if (pool == VK_NULL_HANDLE) {
        return false;
    }
    VmaAllocationCreateInfo pool_ci = alloc_ci;
    TagAllocationForCensus(pool_ci, location);
    pool_ci.pool = pool;
    pool_ci.memoryTypeBits = 0;
    const bool created =
        vmaCreateBuffer(allocator, &ci, &pool_ci, &handle, &allocation, &alloc_info) == VK_SUCCESS;
    if (created) {
        NoteAllocationCreatedForCensus(alloc_info);
    }
    return created;
}

bool MemoryAllocator::CreateBufferInStagingPool(const VkBufferCreateInfo& ci, MemoryUsage usage,
                                                const VmaAllocationCreateInfo& alloc_ci,
                                                VkBuffer& handle, VmaAllocation& allocation,
                                                VmaAllocationInfo& alloc_info,
                                                std::source_location location) const {
    // DUFOLIUM_TEST_STAGING_POOL: anything over half a block keeps its own memory, as before.
    if (!StagingPoolEnabled() ||
        (usage != MemoryUsage::Upload && usage != MemoryUsage::DeviceLocal) ||
        ci.size > Device::SeparatePoolBlockBytes(Device::SeparatePool::Staging) / 2) {
        return false;
    }
    u32 memory_type{};
    {
        std::scoped_lock lk{buffer_type_mutex};
        const auto key = (u64{static_cast<u32>(usage)} << 32) | ci.usage;
        if (const auto it = staging_memory_types.find(key); it != staging_memory_types.end()) {
            memory_type = it->second;
        } else if (vmaFindMemoryTypeIndexForBufferInfo(allocator, &ci, &alloc_ci, &memory_type) ==
                   VK_SUCCESS) {
            staging_memory_types.emplace(key, memory_type);
        } else {
            g_staging_pool_fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }
    const VmaPool pool = device.GetSeparatePool(Device::SeparatePool::Staging, memory_type);
    if (pool == VK_NULL_HANDLE) {
        g_staging_pool_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    VmaAllocationCreateInfo pool_ci = alloc_ci;
    TagAllocationForCensus(pool_ci, location);
    pool_ci.pool = pool;
    pool_ci.memoryTypeBits = 0;
    if (vmaCreateBuffer(allocator, &ci, &pool_ci, &handle, &allocation, &alloc_info) !=
        VK_SUCCESS) {
        const u64 fallbacks = g_staging_pool_fallbacks.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((fallbacks & (fallbacks - 1)) == 0) {
            LOG_INFO(Render_Vulkan,
                     "Staging pool: a {} KiB buffer did not fit, made in the default blocks; {} "
                     "so far (DUFOLIUM_TEST_STAGING_POOL)",
                     ci.size >> 10, fallbacks);
        }
        handle = VK_NULL_HANDLE;
        allocation = VK_NULL_HANDLE;
        return false;
    }
    NoteAllocationCreatedForCensus(alloc_info);
    const u64 count = g_staging_pool_buffers.fetch_add(1, std::memory_order_relaxed) + 1;
    const u64 bytes =
        g_staging_pool_bytes.fetch_add(alloc_info.size, std::memory_order_relaxed) +
        alloc_info.size;
    if (count <= 4 || (count & (count - 1)) == 0) {
        LOG_INFO(Render_Vulkan,
                 "Staging pool: {} buffers made in it so far, {} MiB in all (this one {} KiB, "
                 "memory type {}), {} left to the default blocks (DUFOLIUM_TEST_STAGING_POOL)",
                 count, bytes >> 20, ci.size >> 10, memory_type,
                 g_staging_pool_fallbacks.load(std::memory_order_relaxed));
    }
    return true;
}

vk::Buffer MemoryAllocator::CreateStagingBuffer(const VkBufferCreateInfo& ci, MemoryUsage usage,
                                                std::source_location location) const {
    return CreateBufferIn(ci, usage, true, location);
}

vk::Buffer MemoryAllocator::CreateBuffer(const VkBufferCreateInfo& ci, MemoryUsage usage,
                                         std::source_location location) const {
    return CreateBufferIn(ci, usage, false, location);
}

vk::Buffer MemoryAllocator::CreateBufferIn(const VkBufferCreateInfo& ci, MemoryUsage usage,
                                           bool staging, std::source_location location) const {
    AllocatorUse::Scope allocator_use{"a buffer creation"};
    const VmaAllocTag alloc_tag{VmaAllocTag::Kind::Buffer, ci.size, ci.usage, 0, location};
    const s64 create_start = CreateTimer::On() ? CreateTimer::Now() : 0;
    // MESA will do memcpy() if not marked as host cached, so just force mark it for most buffers
    auto const anv_flags = (usage == MemoryUsage::Stream
        && device.GetDriverID() == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA)
        ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0;
    VmaAllocationCreateInfo alloc_ci = {
        .flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | MemoryUsageVmaFlags(usage),
        .usage = MemoryUsageVma(usage),
        .requiredFlags = 0,
        .preferredFlags = MemoryUsagePreferredVmaFlags(usage) | anv_flags,
        .memoryTypeBits = usage == MemoryUsage::Stream ? 0u : valid_memory_types,
        .pool = VK_NULL_HANDLE,
        .pUserData = nullptr,
        .priority = 0.f,
    };
    TagAllocationForCensus(alloc_ci, location);

    VkBuffer handle{};
    VmaAllocationInfo alloc_info{};
    VmaAllocation allocation{};
    VkMemoryPropertyFlags property_flags{};

    const bool in_staging_pool =
        staging &&
        CreateBufferInStagingPool(ci, usage, alloc_ci, handle, allocation, alloc_info, location);
    if (!in_staging_pool &&
        !CreateBufferInSeparatePool(ci, usage, alloc_ci, handle, allocation, alloc_info, location)) {
        vk::Check(vmaCreateBuffer(allocator, &ci, &alloc_ci, &handle, &allocation, &alloc_info));
        NoteAllocationCreatedForCensus(alloc_info);
    }
    vmaGetAllocationMemoryProperties(allocator, allocation, &property_flags);
    if (usage == MemoryUsage::DeviceLocal) {
        NoteHostPlacement(allocation, alloc_info.size, false);
    }

    // Log GPU memory allocation for buffers
    if (GPU::Logging::IsActive() &&
        Settings::values.gpu_log_memory_tracking.GetValue()) {
        GPU::Logging::GPULogger::GetInstance().LogMemoryAllocation(
            reinterpret_cast<uintptr_t>(alloc_info.deviceMemory),
            static_cast<u64>(alloc_info.size),
            property_flags
        );
    }

    u8 *data = reinterpret_cast<u8 *>(alloc_info.pMappedData);
    const std::span<u8> mapped_data = data ? std::span<u8>{data, ci.size} : std::span<u8>{};
    const bool is_coherent = (property_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;

    const vk::MemoryLocation memory_location{
        .memory = alloc_info.deviceMemory,
        .offset = alloc_info.offset,
        .memory_type = alloc_info.memoryType,
    };
    if (create_start != 0) {
        g_create_timer.Note(2, alloc_info.size, create_start);
        NoteLargeBufferCreate(alloc_info.size, usage, create_start, location);
    }
    return vk::Buffer(handle, *device.GetLogical(), allocator, allocation, mapped_data, is_coherent,
                      memory_location, device.GetDispatchLoader());
}

vk::Buffer MemoryAllocator::CreateBuffer(const VkBufferCreateInfo& ci, MemoryUsage usage,
                                         VkDeviceSize min_alignment,
                                         std::source_location location) const {
    AllocatorUse::Scope allocator_use{"a buffer creation"};
    const VmaAllocTag alloc_tag{VmaAllocTag::Kind::Buffer, ci.size, ci.usage, 0, location};
    if (min_alignment <= 1) {
        return CreateBuffer(ci, usage, location);
    }
    const s64 create_start = CreateTimer::On() ? CreateTimer::Now() : 0;
    VkMemoryPropertyFlags anv_flags = 0;
    if (usage == MemoryUsage::Stream &&
        device.GetDriverID() == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA) {
        anv_flags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    }
    u32 memory_type_bits = valid_memory_types;
    if (usage == MemoryUsage::Stream) {
        memory_type_bits = 0u;
    }
    VmaAllocationCreateInfo alloc_ci = {
        .flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | MemoryUsageVmaFlags(usage),
        .usage = MemoryUsageVma(usage),
        .requiredFlags = 0,
        .preferredFlags = MemoryUsagePreferredVmaFlags(usage) | anv_flags,
        .memoryTypeBits = memory_type_bits,
        .pool = VK_NULL_HANDLE,
        .pUserData = nullptr,
        .priority = 0.f,
    };
    TagAllocationForCensus(alloc_ci, location);

    VkBuffer handle{};
    VmaAllocationInfo alloc_info{};
    VmaAllocation allocation{};
    VkMemoryPropertyFlags property_flags{};

    vk::Check(vmaCreateBufferWithAlignment(allocator, &ci, &alloc_ci, min_alignment, &handle,
                                           &allocation, &alloc_info));
    NoteAllocationCreatedForCensus(alloc_info);
    vmaGetAllocationMemoryProperties(allocator, allocation, &property_flags);
    if (usage == MemoryUsage::DeviceLocal) {
        NoteHostPlacement(allocation, alloc_info.size, false);
    }

    u8 *data = reinterpret_cast<u8 *>(alloc_info.pMappedData);
    std::span<u8> mapped_data{};
    if (data) {
        mapped_data = std::span<u8>{data, ci.size};
    }
    const bool is_coherent = (property_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;

    const vk::MemoryLocation memory_location{
        .memory = alloc_info.deviceMemory,
        .offset = alloc_info.offset,
        .memory_type = alloc_info.memoryType,
    };
    if (create_start != 0) {
        g_create_timer.Note(2, alloc_info.size, create_start);
        NoteLargeBufferCreate(alloc_info.size, usage, create_start, location);
    }
    return vk::Buffer(handle, *device.GetLogical(), allocator, allocation, mapped_data, is_coherent,
                      memory_location, device.GetDispatchLoader());
}

MemoryCommit MemoryAllocator::Commit(const VkMemoryRequirements& reqs, MemoryUsage usage,
                                     std::source_location location)
{
    AllocatorUse::Scope allocator_use{"a memory commit"};
    const VmaAllocTag alloc_tag{VmaAllocTag::Kind::Commit, reqs.size, 0, 0, location};
    const auto vma_usage = MemoryUsageVma(usage);
    VmaAllocationCreateInfo ci{};
    ci.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | MemoryUsageVmaFlags(usage);
    ci.usage = vma_usage;
    ci.memoryTypeBits = reqs.memoryTypeBits & valid_memory_types;
    ci.requiredFlags = 0;
    ci.preferredFlags = MemoryUsagePreferredVmaFlags(usage);
    TagAllocationForCensus(ci, location);

    VmaAllocation a{};
    VmaAllocationInfo info{};

    VkResult res = vmaAllocateMemory(allocator, &reqs, &ci, &a, &info);

    if (res != VK_SUCCESS) {
        // Relax 1: drop budget constraint
        auto ci2 = ci;
        ci2.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
        res = vmaAllocateMemory(allocator, &reqs, &ci2, &a, &info);

        // Relax 2: if we preferred DEVICE_LOCAL, drop that preference
        if (res != VK_SUCCESS && (ci.preferredFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            auto ci3 = ci2;
            ci3.preferredFlags &= ~VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            res = vmaAllocateMemory(allocator, &reqs, &ci3, &a, &info);
        }
    }

    vk::Check(res);
    NoteAllocationCreatedForCensus(info);
    return MemoryCommit(allocator, a, info);
}

MemoryCommit MemoryAllocator::Commit(const vk::Buffer& buffer, MemoryUsage usage,
                                     std::source_location location) {
    AllocatorUse::Scope allocator_use{"a memory commit"};
    const VmaAllocTag alloc_tag{VmaAllocTag::Kind::Commit, 0, 0, 0, location};
    // Allocate memory appropriate for this buffer automatically
    const auto vma_usage = MemoryUsageVma(usage);

    VmaAllocationCreateInfo ci{};
    ci.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | MemoryUsageVmaFlags(usage);
    ci.usage = vma_usage;
    ci.requiredFlags = 0;
    ci.preferredFlags = MemoryUsagePreferredVmaFlags(usage);
    ci.pool = VK_NULL_HANDLE;
    ci.pUserData = nullptr;
    ci.priority = 0.0f;
    TagAllocationForCensus(ci, location);

    const VkBuffer raw = *buffer;

    VmaAllocation a{};
    VmaAllocationInfo info{};

    // Let VMA infer memory requirements from the buffer
    VkResult res = vmaAllocateMemoryForBuffer(allocator, raw, &ci, &a, &info);

    if (res != VK_SUCCESS) {
        auto ci2 = ci;
        ci2.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
        res = vmaAllocateMemoryForBuffer(allocator, raw, &ci2, &a, &info);

        if (res != VK_SUCCESS && (ci.preferredFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            auto ci3 = ci2;
            ci3.preferredFlags &= ~VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            res = vmaAllocateMemoryForBuffer(allocator, raw, &ci3, &a, &info);
        }
    }

    vk::Check(res);
    vk::Check(vmaBindBufferMemory2(allocator, a, 0, raw, nullptr));
    NoteAllocationCreatedForCensus(info);
    return MemoryCommit(allocator, a, info);
}

void LogMemoryStatistics(const Device& device) {
    const VmaAllocator allocator = device.GetAllocator();
    const VkPhysicalDeviceMemoryProperties* properties{};
    vmaGetMemoryProperties(allocator, &properties);
    VmaTotalStatistics stats{};
    vmaCalculateStatistics(allocator, &stats);
    for (u32 type = 0; type < properties->memoryTypeCount; ++type) {
        const VmaStatistics& s = stats.memoryType[type].statistics;
        if (s.blockCount == 0) {
            continue;
        }
        LOG_DEBUG(Render_Vulkan, "VMA type {} (heap {}, flags {:#x}): {} blocks {} MiB, {} allocations {} MiB",
                 type, properties->memoryTypes[type].heapIndex,
                 static_cast<u32>(properties->memoryTypes[type].propertyFlags), s.blockCount,
                 s.blockBytes >> 20, s.allocationCount, s.allocationBytes >> 20);
    }
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(allocator, budgets.data());
    for (u32 heap = 0; heap < properties->memoryHeapCount; ++heap) {
        LOG_INFO(Render_Vulkan, "VMA heap {}: usage {} MiB of budget {} MiB, VMA blocks {} MiB",
                 heap, budgets[heap].usage >> 20, budgets[heap].budget >> 20,
                 budgets[heap].statistics.blockBytes >> 20);
    }
}

} // namespace Vulkan
