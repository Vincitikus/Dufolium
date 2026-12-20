// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <climits>
#include <source_location>
#include <vector>

#include "common/common_types.h"

#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class Scheduler;

struct StagingBufferRef {
    VkBuffer buffer;
    VkDeviceAddress device_address;
    VkDeviceSize offset;
    std::span<u8> mapped_span;
    MemoryUsage usage;
    u32 log2_level;
    u64 index;
};

class StagingBufferPool {
public:
    static constexpr size_t NUM_SYNCS = 16;
    struct CensusTotals {
        u64 bytes{};
        size_t buffers{};
    };

    explicit StagingBufferPool(const Device& device, MemoryAllocator& memory_allocator,
                               Scheduler& scheduler);
    ~StagingBufferPool();

    /// `location`: the caller, named by DUFOLIUM_TEST_STAGING_MISS_LOG lines only.
    StagingBufferRef Request(size_t size, MemoryUsage usage, bool deferred = false,
                             std::source_location location = std::source_location::current());
    void FreeDeferred(StagingBufferRef& ref);

    [[nodiscard]] VkBuffer StreamBuf() const noexcept {
        return *stream_buffer;
    }

    [[nodiscard]] CensusTotals GetPooledTotals(MemoryUsage usage) const;

    void TickFrame();

    /// DUFOLIUM_LOW_ROOM_STAGING_WAIT: what a new buffer of 16 MiB or more left for the
    /// rasterizer when it was made with memory low in a frame that does not present. A wait for
    /// the GPU at the next draw start lets later requests reuse finished buffers.
    struct LowRoomWait {
        u64 room_mib;
        u64 stalled_ms;
        u64 buffer_mib;
    };
    /// DUFOLIUM_TEST_STAGING_INFLIGHT_MIB: the uploads recorded since the last submission passed
    /// the batch size; the rasterizer submits at the next draw start (FlushWork).
    [[nodiscard]] bool InflightBatchFlushWanted() const noexcept {
        return inflight_flush_wanted.load(std::memory_order_relaxed);
    }
    void ClearInflightBatchFlush() noexcept {
        inflight_flush_wanted.store(false, std::memory_order_relaxed);
    }
    [[nodiscard]] bool LowRoomWaitWanted() const noexcept {
        return low_room_wait_wanted.load(std::memory_order_relaxed);
    }
    /// DUFOLIUM_FREE_ROOM_FLOOR: a staging buffer of 8 MiB or more was made with free memory
    /// under the floor (VideoCommon::HostFreeLowFor). The rasterizer sweeps images at the next
    /// draw start and waits for the GPU there when that sweep found any (FlushWork).
    [[nodiscard]] bool LargeCreateLowRoomWanted() const noexcept {
        return large_create_low_room.load(std::memory_order_relaxed);
    }
    /// Clears the request and returns the device memory the buffer took, in bytes.
    [[nodiscard]] u64 TakeLargeCreateLowRoom() noexcept {
        large_create_low_room.store(false, std::memory_order_relaxed);
        return large_create_bytes.load(std::memory_order_relaxed);
    }
    /// Clears the request and returns what set it.
    [[nodiscard]] LowRoomWait TakeLowRoomWait() noexcept {
        low_room_wait_wanted.store(false, std::memory_order_relaxed);
        return {low_room_wait_room_mib.load(std::memory_order_relaxed),
                low_room_wait_stalled_ms.load(std::memory_order_relaxed),
                low_room_wait_buffer_mib.load(std::memory_order_relaxed)};
    }

private:
    struct StreamBufferCommit {
        size_t upper_bound;
        u64 tick;
    };

    struct StagingBuffer {
        vk::Buffer buffer;
        VkDeviceAddress device_address;
        std::span<u8> mapped_span;
        MemoryUsage usage;
        u32 log2_level;
        u64 index;
        u64 tick = 0;
        bool deferred{};
        u64 size{}; ///< bytes; 1 << log2_level unless DUFOLIUM_TEST_STAGING_ROUND_MIB rounded it

        StagingBufferRef Ref() const noexcept {
            return {
                .buffer = *buffer,
                .device_address = device_address,
                .offset = 0,
                .mapped_span = mapped_span,
                .usage = usage,
                .log2_level = log2_level,
                .index = index,
            };
        }
    };

    struct StagingBuffers {
        std::vector<StagingBuffer> entries;
        size_t delete_index = 0;
        size_t iterate_index = 0;
    };

    static constexpr size_t NUM_LEVELS = sizeof(size_t) * CHAR_BIT;
    using StagingBuffersCache = std::array<StagingBuffers, NUM_LEVELS>;

    StagingBufferRef GetStreamBuffer(size_t size);

    /// The tick a buffer handed out now is in use until.
    [[nodiscard]] u64 TagTick() const;

    bool AreRegionsActive(size_t region_begin, size_t region_end) const;

    StagingBufferRef GetStagingBuffer(size_t size, MemoryUsage usage, bool deferred = false);

    /// DUFOLIUM_TEST_STAGING_PLAY_WAIT_MS: with free memory under the floor, waits for the GPU
    /// on the oldest submitted buffer of this size that is still in use and takes it, inside a
    /// per-frame wait budget; nullopt when the rule does not apply or nothing was freed.
    std::optional<StagingBufferRef> WaitForInUseBuffer(size_t size, MemoryUsage usage);
    /// DUFOLIUM_TEST_STAGING_INFLIGHT_MIB: waits for submitted uploads while more than the cap
    /// is in flight; returns a reused buffer if the wait freed one that fits.
    std::optional<StagingBufferRef> WaitForInflightCap(size_t size, MemoryUsage usage);
    /// DUFOLIUM_TEST_STAGING_CAP_LEVEL: frees for the pooled cap; returns the bytes freed.
    u64 FreeForCapByLevel(StagingBuffersCache& cache, size_t size, u64 pooled, u64 cap);
    std::optional<StagingBufferRef> TryGetReservedBuffer(size_t size, MemoryUsage usage,
                                                         bool deferred);

    StagingBufferRef CreateStagingBuffer(size_t size, MemoryUsage usage, bool deferred);

    StagingBuffersCache& GetCache(MemoryUsage usage);

    void ReleaseCache(MemoryUsage usage);

    void ReleaseLevel(StagingBuffersCache& cache, size_t log2);
    /// DUFOLIUM_TEST_STAGING_LARGE_KEEP_MIB: the present sweep of idle 16 MiB+ buffers, keeping
    /// the newest up to the budget.
    void ReleaseLargeKeep();
    size_t Region(size_t iter) const noexcept {
        return iter / region_size;
    }

    const Device& device;
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;

    vk::Buffer stream_buffer;
    VkDeviceAddress stream_buffer_address{};
    std::span<u8> stream_pointer;
    VkDeviceSize stream_buffer_size;
    VkDeviceSize region_size;

    size_t iterator = 0;
    size_t used_iterator = 0;
    size_t free_iterator = 0;
    std::array<u64, NUM_SYNCS> sync_ticks{};

    StagingBuffersCache device_local_cache;
    StagingBuffersCache upload_cache;
    StagingBuffersCache download_cache;

    size_t current_delete_level = 0;
    /// DUFOLIUM_LOW_ROOM_STAGING_WAIT: the last present (steady clock, ns; 0 before the first).
    std::atomic<s64> last_present_ns{};
    std::atomic<bool> low_room_wait_wanted{};
    std::atomic<u64> low_room_wait_room_mib{};
    std::atomic<u64> low_room_wait_stalled_ms{};
    std::atomic<u64> low_room_wait_buffer_mib{};
    std::atomic<bool> large_create_low_room{};
    std::atomic<u64> large_create_bytes{};
    std::atomic<s64> large_create_mark_ns{};
    /// DUFOLIUM_TEST_STAGING_GUARD_STEP_MIB: bytes of small staging buffers made since the
    /// last guard run (owner thread only, like unique_ids).
    u64 guard_step_sum = 0;
    /// DUFOLIUM_TEST_STAGING_PLAY_WAIT_MS: the present the budget belongs to and the time
    /// waited since it (owner thread only).
    s64 play_wait_frame_ns = 0;
    u64 play_wait_spent_ns = 0;
    /// DUFOLIUM_TEST_STAGING_MISS_LOG: the caller of the request being served and the bytes the
    /// pooled cap freed since the last present (owner thread only).
    std::source_location request_location{};
    u64 cap_freed_since_present = 0;
    /// DUFOLIUM_TEST_STAGING_CAP_LEVEL counters (owner thread only).
    u64 cap_level_passes = 0;
    u64 cap_level_same_bytes = 0;
    u64 cap_level_oldest_bytes = 0;
    u64 cap_level_kept_bytes = 0;
    s64 cap_level_next_log_ns = 0;
    /// DUFOLIUM_TEST_STAGING_DOWNLOAD_KEEP_MIB counters (owner thread only).
    u64 download_made = 0;
    u64 download_made_bytes = 0;
    u64 download_keep_freed_bytes = 0;
    s64 download_keep_next_log_ns = 0;
    /// DUFOLIUM_TEST_STAGING_LARGE_KEEP_MIB counters (owner thread only).
    u64 large_made = 0;
    u64 large_made_bytes = 0;
    u64 large_reused = 0;
    u64 large_keep_freed_bytes = 0;
    u64 large_keep_kept_peak = 0;
    s64 large_keep_next_log_ns = 0;
    /// DUFOLIUM_TEST_STAGING_INFLIGHT_MIB state (owner thread only, but the flag).
    std::atomic<bool> inflight_flush_wanted{};
    u64 inflight_batch_tick = 0;
    u64 inflight_batch_bytes = 0;
    u64 inflight_batches = 0;
    u64 inflight_waits = 0;
    u64 inflight_wait_ns = 0;
    u64 inflight_reused = 0;
    u64 inflight_unsubmitted = 0;
    u64 inflight_peak_bytes = 0;
    s64 inflight_next_log_ns = 0;
    s64 inflight_frame_ns = 0;   ///< present the wait budget counts from
    u64 inflight_spent_ns = 0;   ///< cap waits since that present
    u64 inflight_over_budget = 0;
    u64 inflight_timeouts = 0;     ///< waits cut at the budget (buffer made instead)
    u64 inflight_wait_max_ns = 0;  ///< longest single cap wait
    u64 buffer_index = 0;
    u64 unique_ids{};
};

} // namespace Vulkan
