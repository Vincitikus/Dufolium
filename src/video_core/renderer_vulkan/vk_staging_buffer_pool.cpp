// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstddef>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <fmt/ranges.h>

#include "common/hitch_meter.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/bit_util.h"
#include "common/common_types.h"
#include "common/literals.h"
#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/protect_time.h"
#include "common/settings.h"
#include "video_core/nx2_profile.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/texture_cache/host_memory_limit.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {
namespace {

using namespace Common::Literals;

// DUFOLIUM_GPU_PROFILE: bytes held in pooled staging buffers, logged as they grow.
std::atomic<u64> g_staging_bytes{};
std::atomic<u64> g_staging_logged{};

// Maximum potential alignment of a Vulkan buffer
constexpr VkDeviceSize MAX_ALIGNMENT = 256;

// Stream buffer size in bytes
// *NIX drivers are more sensitive to increased buffers for streaming.
// Windows ones however, can intake bigger buffers and generally do not OOM.
// - GTX 960 on Windows will not OOM with 256mib
// - GT 1030 on ^NIX will OOM with 256mib
// 128 MiB on Windows too: 256 MiB sat mostly unused in device memory on Switch 2 titles.
constexpr VkDeviceSize MAX_STREAM_BUFFER_SIZE = 128_MiB;

// Unused space after the end of the stream buffer. Constant buffers are bound from it and the
// shaders declare each one at its full 64 KiB, so Metal checks 64 KiB from the binding offset
// against the end of the buffer ("argument c3[0] ... has space for 26624 bytes, but argument has a
// length(65536)"). The tail is never handed out, so every binding has the full 64 KiB behind it.
constexpr VkDeviceSize STREAM_BUFFER_TAIL = 64_KiB;

size_t GetStreamBufferSize(const Device& device) {
    if (!device.HasDebuggingToolAttached()) {
        if (device.IsIntegrated()) {
            // An integrated GPU's device-local host-visible heap can be no bigger than the stream
            // buffer (Radeon 780M: 256 MiB, 243 MiB budget), which then sat over that budget.
            // Leave a quarter of it free.
            VkDeviceSize heap_size = 0;
            ForEachDeviceLocalHostVisibleHeap(
                device, [&heap_size](size_t, VkMemoryHeap& heap) {
                    heap_size = (std::max)(heap_size, heap.size);
                });
            if (heap_size != 0 && heap_size <= MAX_STREAM_BUFFER_SIZE) {
                return Common::AlignUp(heap_size * 3 / 4, MAX_ALIGNMENT);
            }
        }
        return MAX_STREAM_BUFFER_SIZE;
    }

    VkDeviceSize size{0};
    bool has_device_local_host_visible_heap{};
    ForEachDeviceLocalHostVisibleHeap(device, [&size, &has_device_local_host_visible_heap](
                                                  size_t index, VkMemoryHeap& heap) {
        has_device_local_host_visible_heap = true;
        size = (std::max)(size, heap.size);
    });
    if (has_device_local_host_visible_heap) {
        // If rebar is not supported, cut the max heap size to 40%. This will allow 2 captures to be
        // loaded at the same time in RenderDoc. If rebar is supported, this shouldn't be an issue
        // as the heap will be much larger.
        if (size <= MAX_STREAM_BUFFER_SIZE) {
            size = size * 40 / 100;
        }
    } else {
        size = MAX_STREAM_BUFFER_SIZE;
    }
    return (std::min)(Common::AlignUp(size, MAX_ALIGNMENT), MAX_STREAM_BUFFER_SIZE);
}

bool StagingWaitFreeEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_STAGING_WAIT_FREE");
        const bool on = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(Render_Vulkan,
                 "Staging low-room wait also on free memory under the floor: {}",
                 on ? "on (DUFOLIUM_TEST_STAGING_WAIT_FREE)"
                    : "off (DUFOLIUM_TEST_STAGING_WAIT_FREE unset or 0)");
        return on;
    }();
    return enabled;
}

std::atomic<u32> g_staging_wait_free{};

/// DUFOLIUM_TEST_STAGING_GUARD_STEP_MIB=N (default off): staging buffers too small for the two
/// low-memory guards in CreateStagingBuffer (the GPU wait needs 16 MiB, the free-memory floor
/// 8 MiB) add their size to a running sum; each time the sum reaches N MiB, the guards run once
/// as for one buffer of N MiB (N is raised to 16 so both guards see it). 0 or unset = off.
u64 StagingGuardStepBytes() {
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_STAGING_GUARD_STEP_MIB");
        u64 mib = 0;
        if (value != nullptr && value[0] != '\0') {
            mib = std::strtoull(value, nullptr, 10);
        }
        if (mib != 0 && mib < 16) {
            mib = 16;
        }
        if (mib == 0) {
            LOG_INFO(Render_Vulkan, "Staging guard step for small buffers: off "
                                    "(DUFOLIUM_TEST_STAGING_GUARD_STEP_MIB unset or 0)");
        } else {
            LOG_INFO(Render_Vulkan,
                     "Staging guard step for small buffers: on, the low-memory guards run once "
                     "per {} MiB of new staging buffers under 8 MiB "
                     "(DUFOLIUM_TEST_STAGING_GUARD_STEP_MIB)",
                     mib);
        }
        return mib << 20;
    }();
    return bytes;
}

/// DUFOLIUM_TEST_STAGING_PLAY_WAIT_MS=N (default 4; =0 turns it off): an upload or device-local
/// staging buffer that finds no finished buffer to reuse, while free memory is under the floor
/// (VideoCommon::HostFreeLowFor), first waits for the GPU on the oldest submitted buffer of its
/// size still in use and takes that one instead of making a new one. The waits stop for the frame
/// once they add up to N ms since the last present; the work recorded this frame is never flushed
/// for it. The other staging guards need 250 ms without a present, so during play a burst of
/// 4 MiB buffers took a new 16 MiB block every four (O2 kill 12-19 09:18: 22 blocks in 0.5 s at
/// 150 MiB free).
u64 StagingPlayWaitBudgetNs() {
    static const u64 ns = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_STAGING_PLAY_WAIT_MS");
        const u64 ms = value != nullptr ? std::strtoull(value, nullptr, 10) : 4;
        if (ms == 0) {
            LOG_INFO(Render_Vulkan,
                     "Staging play wait: off (=0) (DUFOLIUM_TEST_STAGING_PLAY_WAIT_MS)");
        } else {
            LOG_INFO(Render_Vulkan,
                     "Staging play wait: on{}, with free memory under the floor a staging buffer "
                     "waits for one in use to finish, at most {} ms of waits per frame "
                     "(DUFOLIUM_TEST_STAGING_PLAY_WAIT_MS)",
                     value == nullptr ? " (default)" : "", ms);
        }
        return ms * 1'000'000;
    }();
    return ns;
}

/// DUFOLIUM_TEST_STAGING_MISS_LOG=1 (log only, default off): each staging buffer of 16 MiB or
/// more made because nothing in the pool could be reused (a miss) logs its caller and what its
/// size level held: entries, in use by the GPU, deferred, too small, and what the pooled cap
/// freed since the last present. The first 2,000 lines, then 100 per 10 s.
bool StagingMissLog() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_STAGING_MISS_LOG");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan, "Staging miss log: {} (DUFOLIUM_TEST_STAGING_MISS_LOG)",
                 enabled ? "on, misses of 16 MiB or more" : "off");
        return enabled;
    }();
    return on;
}

/// DUFOLIUM_TEST_STAGING_CAP_LEVEL (default on, memory leftovers MMB-1, flat = win; =0 turns it
/// off): when the pooled cap is reached and the
/// GPU wait left nothing to reuse, free only the requested size level's free buffers (none of
/// them fits), then the oldest free buffers of the other levels until the pool is under the cap,
/// instead of every free buffer of every level.
bool StagingCapLevel() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_STAGING_CAP_LEVEL");
        const bool enabled = value == nullptr || value[0] != '0';
        LOG_INFO(Render_Vulkan, "Staging cap by level: {} (DUFOLIUM_TEST_STAGING_CAP_LEVEL)",
                 enabled ? "on (default), frees the requested level, then the oldest until under "
                           "the cap"
                         : "off (=0)");
        return enabled;
    }();
    return on;
}

/// DUFOLIUM_TEST_STAGING_DOWNLOAD_KEEP_MIB=N (default 128, memory leftovers MMB-1, flat = win; =0
/// turns it off): the frame sweep keeps up to N MiB of
/// idle download (read-back) buffers per size level and frees only the idle ones past that, so
/// bursts of read-backs reuse them instead of making and freeing new ones every sweep.
u64 StagingDownloadKeepBytes() {
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_STAGING_DOWNLOAD_KEEP_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 128;
        if (mib == 0) {
            LOG_INFO(Render_Vulkan, "Staging download keep: off "
                                    "(DUFOLIUM_TEST_STAGING_DOWNLOAD_KEEP_MIB=0)");
        } else {
            LOG_INFO(Render_Vulkan,
                     "Staging download keep: on, up to {} MiB of idle download buffers per size "
                     "level stay for reuse (DUFOLIUM_TEST_STAGING_DOWNLOAD_KEEP_MIB{})",
                     mib, value == nullptr ? ", default" : "");
        }
        return mib << 20;
    }();
    return bytes;
}

/// DUFOLIUM_TEST_STAGING_LARGE_KEEP_MIB=N (default off; acts only with scene_memory_cap on): the
/// present sweep that frees every idle upload and device-local staging buffer of 16 MiB or more
/// keeps up to N MiB of them in all, the most recently used first, so a large request that comes
/// back frame after frame reuses its buffer instead of making and freeing a new one each frame.
u64 StagingLargeKeepBytes() {
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_STAGING_LARGE_KEEP_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        if (mib == 0) {
            LOG_INFO(Render_Vulkan, "Staging large keep: off "
                                    "(DUFOLIUM_TEST_STAGING_LARGE_KEEP_MIB unset or 0)");
        } else {
            LOG_INFO(Render_Vulkan,
                     "Staging large keep: on, up to {} MiB of idle upload/device-local buffers of "
                     "16 MiB or more stay for reuse at each present, most recently used first "
                     "(DUFOLIUM_TEST_STAGING_LARGE_KEEP_MIB; scene memory cap {})",
                     mib, Settings::SceneMemoryCapEnabled() ? "on" : "off, so it does nothing");
        }
        return mib << 20;
    }();
    return bytes;
}

/// DUFOLIUM_TEST_STAGING_INFLIGHT_MIB=C[,B[,T]] (default off; B 64 when not given; T = at most
/// T ms of cap waits per present, 0 or not given = no budget): upload and
/// device-local staging (not read-back, not deferred) asks the rasterizer to submit at the next
/// draw start once B MiB of it were recorded since the last submission, and before a new buffer
/// is made with more than C MiB of submitted staging still on the GPU, waits for the oldest
/// submission (no flush from here) and reuses what it freed. Whatever free memory reads.
struct StagingInflightCap {
    u64 cap_bytes = 0; ///< 0: off
    u64 batch_bytes = 0;
    u64 budget_ns = 0; ///< 0: no per-present budget
};
const StagingInflightCap& GetStagingInflightCap() {
    static const StagingInflightCap cap = [] {
        StagingInflightCap c{};
        // Default on (12-20, STIN on B4 flat with no regression, ledger 10:14 ET): unset means
        // 64,32,4. DUFOLIUM_TEST_STAGING_INFLIGHT_MIB=0 turns it off; other values as before.
        const char* const env = std::getenv("DUFOLIUM_TEST_STAGING_INFLIGHT_MIB");
        const bool is_default = env == nullptr || env[0] == '\0';
        const char* const value = is_default ? "64,32,4" : env;
        {
            char* end = nullptr;
            const u64 cap_mib = std::strtoull(value, &end, 10);
            u64 batch_mib = 64;
            u64 budget_ms = 0;
            if (end != nullptr && *end == ',') {
                batch_mib = std::strtoull(end + 1, &end, 10);
                if (end != nullptr && *end == ',') {
                    budget_ms = std::strtoull(end + 1, nullptr, 10);
                }
            }
            c.budget_ns = budget_ms * 1'000'000;
            if (cap_mib != 0 && batch_mib != 0) {
                c.cap_bytes = cap_mib << 20;
                c.batch_bytes = batch_mib << 20;
            }
        }
        if (c.cap_bytes == 0) {
            LOG_INFO(Render_Vulkan, "Staging in-flight cap: off "
                                    "(DUFOLIUM_TEST_STAGING_INFLIGHT_MIB=0)");
        } else {
            LOG_INFO(Render_Vulkan,
                     "Staging in-flight cap: on{}, a submission every {} MiB of uploads, waits "
                     "while more than {} MiB of submitted staging is on the GPU, wait budget {} "
                     "(DUFOLIUM_TEST_STAGING_INFLIGHT_MIB=0 turns it off)",
                     is_default ? " (default)" : "", c.batch_bytes >> 20, c.cap_bytes >> 20,
                     c.budget_ns != 0 ? fmt::format("{} ms per present", c.budget_ns / 1'000'000)
                                      : std::string{"none"});
        }
        return c;
    }();
    return cap;
}

u64 g_miss_lines{};
u64 g_miss_window_lines{};
s64 g_miss_window_ns{};

std::atomic<u64> g_play_wait_waits{};
std::atomic<u64> g_play_wait_ns{};
std::atomic<u64> g_play_wait_reused{};
std::atomic<u64> g_play_wait_reused_bytes{};
std::atomic<u64> g_play_wait_over_budget{};
std::atomic<u64> g_play_wait_nothing_in_use{};
std::atomic<s64> g_play_wait_next_log_ns{};

std::atomic<u64> g_guard_step_checks{};
std::atomic<u64> g_guard_step_bytes{};
std::atomic<u64> g_guard_step_waits{};
std::atomic<u64> g_guard_step_marks{};

} // Anonymous namespace

StagingBufferPool::StagingBufferPool(const Device& device_, MemoryAllocator& memory_allocator_,
                                     Scheduler& scheduler_)
    : device{device_}, memory_allocator{memory_allocator_}, scheduler{scheduler_},
      stream_buffer_size{GetStreamBufferSize(device)}, region_size{stream_buffer_size /
                                                                   StagingBufferPool::NUM_SYNCS} {
    VkBufferCreateInfo stream_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = stream_buffer_size + STREAM_BUFFER_TAIL,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (device.IsExtTransformFeedbackSupported()) {
        stream_ci.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        stream_ci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    stream_buffer = memory_allocator.CreateBuffer(stream_ci, MemoryUsage::Stream);
    if (device.HasDebuggingToolAttached()) {
        stream_buffer.SetObjectNameEXT("Stream Buffer");
    }
    if (device.IsBufferDeviceAddressSupported()) {
        stream_buffer_address = device.GetLogical().GetBufferDeviceAddress(*stream_buffer);
    }
    stream_pointer = stream_buffer.Mapped();
    ASSERT_MSG(!stream_pointer.empty(), "Stream buffer must be host visible!");
    static_cast<void>(StagingWaitFreeEnabled()); // boot echo
    static_cast<void>(StagingGuardStepBytes()); // boot echo
    static_cast<void>(StagingPlayWaitBudgetNs()); // boot echo
    static_cast<void>(StagingMissLog()); // boot echo
    static_cast<void>(StagingCapLevel()); // boot echo
    static_cast<void>(StagingDownloadKeepBytes()); // boot echo
    static_cast<void>(GetStagingInflightCap()); // boot echo
}

StagingBufferPool::~StagingBufferPool() = default;

u64 StagingBufferPool::FreeForCapByLevel(StagingBuffersCache& cache, size_t size, u64 pooled,
                                         u64 cap) {
    const auto can_free = [this](const StagingBuffer& entry) {
        return !entry.deferred && scheduler.IsFree(entry.tick);
    };
    const auto drop = [](StagingBuffers& level_cache, const std::vector<bool>& marked) {
        auto& entries = level_cache.entries;
        u64 freed = 0;
        size_t write = 0;
        for (size_t read = 0; read < entries.size(); ++read) {
            if (marked[read]) {
                freed += entries[read].size;
                continue;
            }
            if (write != read) {
                entries[write] = std::move(entries[read]);
            }
            ++write;
        }
        entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(write), entries.end());
        level_cache.delete_index = 0;
        level_cache.iterate_index = 0;
        return freed;
    };
    const size_t requested = Common::Log2Ceil(size);
    u64 freed_same = 0;
    u64 freed_oldest = 0;
    // 1) The requested level: the wait left nothing there that fits, so its free buffers go.
    if (requested < NUM_LEVELS) {
        StagingBuffers& level_cache = cache[requested];
        std::vector<bool> marked(level_cache.entries.size());
        bool any = false;
        for (size_t i = 0; i < level_cache.entries.size(); ++i) {
            marked[i] = can_free(level_cache.entries[i]);
            any |= marked[i];
        }
        if (any) {
            freed_same = drop(level_cache, marked);
        }
    }
    // 2) Other levels: oldest submission first, only until the new buffer fits under the cap.
    u64 left = pooled - freed_same;
    if (left + size > cap) {
        struct Candidate {
            u64 tick;
            size_t level;
            size_t index;
            u64 bytes;
        };
        std::vector<Candidate> candidates;
        for (size_t level = 0; level < NUM_LEVELS; ++level) {
            if (level == requested) {
                continue;
            }
            const auto& entries = cache[level].entries;
            for (size_t i = 0; i < entries.size(); ++i) {
                if (can_free(entries[i])) {
                    candidates.push_back({entries[i].tick, level, i, entries[i].size});
                }
            }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) { return a.tick < b.tick; });
        std::array<std::vector<bool>, NUM_LEVELS> marked{};
        for (const Candidate& candidate : candidates) {
            if (left + size <= cap) {
                break;
            }
            auto& level_marks = marked[candidate.level];
            if (level_marks.empty()) {
                level_marks.resize(cache[candidate.level].entries.size());
            }
            level_marks[candidate.index] = true;
            left -= candidate.bytes;
        }
        for (size_t level = 0; level < NUM_LEVELS; ++level) {
            if (!marked[level].empty()) {
                freed_oldest += drop(cache[level], marked[level]);
            }
        }
    }
    const u64 freed = freed_same + freed_oldest;
    if (VideoCommon::Nx2Profile::Enabled() && freed != 0) {
        g_staging_bytes.fetch_sub(freed);
    }
    // Counter: what the old rule would also have freed and this one kept.
    u64 kept_free = 0;
    for (size_t level = 0; level < NUM_LEVELS; ++level) {
        for (const StagingBuffer& entry : cache[level].entries) {
            kept_free += can_free(entry) ? entry.size : 0;
        }
    }
    ++cap_level_passes;
    cap_level_same_bytes += freed_same;
    cap_level_oldest_bytes += freed_oldest;
    cap_level_kept_bytes += kept_free;
    const s64 now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    if (now_ns >= cap_level_next_log_ns) {
        cap_level_next_log_ns = now_ns + s64{10'000'000'000};
        LOG_INFO(Render_Vulkan,
                 "Staging cap by level: {} passes; freed {} MiB at the requested level, {} MiB "
                 "oldest of other levels; kept free (old rule would free) {} MiB in all",
                 cap_level_passes, cap_level_same_bytes >> 20, cap_level_oldest_bytes >> 20,
                 cap_level_kept_bytes >> 20);
    }
    return freed;
}

namespace {
/// Bytes held by one level's buffers (each buffer's own size).
template <typename Entries>
u64 EntriesBytes(const Entries& entries) {
    u64 bytes = 0;
    for (const auto& entry : entries) {
        bytes += entry.size;
    }
    return bytes;
}

/// DUFOLIUM_TEST_STAGING_ROUND_MIB=<n> (off when unset or 0): a staging buffer over n MiB is made
/// at the next multiple of n MiB instead of the next power of two (a 288 MiB load upload took
/// 512 MiB). It stays in its power-of-two level and is reused only for requests it can hold.
u64 StagingRoundBytes() {
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_STAGING_ROUND_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        LOG_INFO(Render_Vulkan, "Staging rounding: {} (DUFOLIUM_TEST_STAGING_ROUND_MIB={})",
                 mib != 0 ? fmt::format("multiples of {} MiB over {} MiB", mib, mib)
                          : std::string{"off, powers of two"},
                 value != nullptr ? value : "unset");
        return mib << 20;
    }();
    return bytes;
}

std::atomic<u64> g_round_made{};
std::atomic<u64> g_round_bytes{};
std::atomic<u64> g_round_pow2_bytes{};
std::atomic<s64> g_round_next_log_ns{};
} // Anonymous namespace

StagingBufferPool::CensusTotals StagingBufferPool::GetPooledTotals(MemoryUsage usage) const {
    const auto& cache = [this, usage]() -> const StagingBuffersCache& {
        switch (usage) {
        case MemoryUsage::DeviceLocal:
            return device_local_cache;
        case MemoryUsage::Upload:
            return upload_cache;
        case MemoryUsage::Download:
            return download_cache;
        default:
            return upload_cache;
        }
    }();
    CensusTotals totals{};
    for (size_t level = 0; level < NUM_LEVELS; ++level) {
        const size_t count = cache[level].entries.size();
        totals.buffers += count;
        totals.bytes += EntriesBytes(cache[level].entries);
    }
    return totals;
}

StagingBufferRef StagingBufferPool::Request(size_t size, MemoryUsage usage, bool deferred,
                                            std::source_location location) {
    const Common::HitchMeter::ScopedSpan span{Common::HitchMeter::Span::Staging};
    request_location = location; // DUFOLIUM_TEST_STAGING_MISS_LOG
    if (!deferred && usage == MemoryUsage::Upload && size <= region_size) {
        return GetStreamBuffer(size);
    }
    return GetStagingBuffer(size, usage, deferred);
}

void StagingBufferPool::FreeDeferred(StagingBufferRef& ref) {
    auto& entries = GetCache(ref.usage)[ref.log2_level].entries;
    const auto is_this_one = [&ref](const StagingBuffer& entry) {
        return entry.index == ref.index;
    };
    auto it = std::find_if(entries.begin(), entries.end(), is_this_one);
    ASSERT(it != entries.end());
    ASSERT(it->deferred);
    it->tick = TagTick();
    it->deferred = false;
}

void StagingBufferPool::TickFrame() {
    Common::ProtectTime::NoteFrame();
    last_present_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count(),
                          std::memory_order_relaxed); // DUFOLIUM_LOW_ROOM_STAGING_WAIT
    cap_freed_since_present = 0;
    current_delete_level = (current_delete_level + 1) % NUM_LEVELS;

    ReleaseCache(MemoryUsage::DeviceLocal);
    ReleaseCache(MemoryUsage::Upload);
    ReleaseCache(MemoryUsage::Download);
    // Upload buffers of 16 MiB and up mostly carry a scene load's textures; visited one level a
    // frame, a game kept ~500 MiB of them after loading. Free them once the GPU is done
    // (scene_memory_cap). Download buffers that size are reused fence after fence by the copy-back.
    if (!Settings::SceneMemoryCapEnabled()) {
        return;
    }
    if (StagingLargeKeepBytes() != 0) [[unlikely]] {
        ReleaseLargeKeep();
        return;
    }
    for (size_t level = 24; level < NUM_LEVELS; ++level) {
        if (level != current_delete_level) {
            ReleaseLevel(device_local_cache, level);
            ReleaseLevel(upload_cache, level);
        }
    }
}

void StagingBufferPool::ReleaseLargeKeep() {
    // DUFOLIUM_TEST_STAGING_LARGE_KEEP_MIB: idle upload and device-local buffers of 16 MiB or
    // more, newest use first; the first ones up to the keep budget stay, the rest are freed as
    // the scene_memory_cap sweep frees them all.
    struct Idle {
        u64 tick;
        u64 size;
        u64 index;
    };
    std::vector<Idle> idle;
    for (StagingBuffersCache* const cache : {&device_local_cache, &upload_cache}) {
        for (size_t level = 24; level < NUM_LEVELS; ++level) {
            for (const StagingBuffer& entry : (*cache)[level].entries) {
                if (!entry.deferred && scheduler.IsFree(entry.tick)) {
                    idle.push_back({entry.tick, entry.size, entry.index});
                }
            }
        }
    }
    std::sort(idle.begin(), idle.end(),
              [](const Idle& a, const Idle& b) { return a.tick > b.tick; });
    const u64 keep = StagingLargeKeepBytes();
    u64 kept = 0;
    std::vector<u64> keep_ids;
    for (const Idle& entry : idle) {
        if (kept + entry.size <= keep) {
            kept += entry.size;
            keep_ids.push_back(entry.index);
        }
    }
    u64 freed_bytes = 0;
    for (StagingBuffersCache* const cache : {&device_local_cache, &upload_cache}) {
        for (size_t level = 24; level < NUM_LEVELS; ++level) {
            StagingBuffers& staging = (*cache)[level];
            std::erase_if(staging.entries, [this, &keep_ids, &freed_bytes](
                                               const StagingBuffer& entry) {
                if (entry.deferred || !scheduler.IsFree(entry.tick) ||
                    std::find(keep_ids.begin(), keep_ids.end(), entry.index) != keep_ids.end()) {
                    return false;
                }
                freed_bytes += entry.size;
                return true;
            });
            staging.delete_index = 0;
            if (staging.iterate_index > staging.entries.size()) {
                staging.iterate_index = 0;
            }
        }
    }
    if (VideoCommon::Nx2Profile::Enabled() && freed_bytes != 0) {
        g_staging_bytes.fetch_sub(freed_bytes);
    }
    large_keep_freed_bytes += freed_bytes;
    large_keep_kept_peak = (std::max)(large_keep_kept_peak, kept);
    const s64 now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    if (now_ns >= large_keep_next_log_ns) {
        large_keep_next_log_ns = now_ns + s64{10'000'000'000};
        u64 held = 0;
        for (size_t level = 24; level < NUM_LEVELS; ++level) {
            held += EntriesBytes(device_local_cache[level].entries) +
                    EntriesBytes(upload_cache[level].entries);
        }
        LOG_INFO(Render_Vulkan,
                 "Staging large keep: {} upload/device-local buffers of 16 MiB or more made ({} "
                 "MiB) so far, {} reused from the kept ones, {} MiB freed by the present sweep so "
                 "far, {} MiB idle kept now ({} MiB peak), {} MiB held at 16 MiB or more now "
                 "(DUFOLIUM_TEST_STAGING_LARGE_KEEP_MIB)",
                 large_made, large_made_bytes >> 20, large_reused, large_keep_freed_bytes >> 20,
                 kept >> 20, large_keep_kept_peak >> 20, held >> 20);
    }
}

u64 StagingBufferPool::TagTick() const {
    return scheduler.CurrentTick();
}

namespace {
/// DUFOLIUM_TEST_STREAM_WRAP_CHECK_FIRST (read once; on by default, =0 = off): at the stream
/// buffer's wrap, check the start regions before moving the cursor there, and leave it at the end
/// when they are still in use.
bool StreamWrapCheckFirst() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_STREAM_WRAP_CHECK_FIRST");
        const bool enabled = value == nullptr || value[0] != '0';
        LOG_INFO(Render_Vulkan, "Stream buffer wrap: {} (DUFOLIUM_TEST_STREAM_WRAP_CHECK_FIRST)",
                 enabled ? "start checked before the cursor moves (default)"
                         : "cursor moves before the start is checked (=0)");
        return enabled;
    }();
    return on;
}

/// Counts wraps that found the start still in use (both states). With the switch off, each one
/// leaves the start counted free while it is in use, so a later request can overwrite it.
void NoteStreamWrapBusy() {
    static std::atomic<u64> busy{};
    static std::atomic<s64> next_log{};
    const u64 count = busy.fetch_add(1, std::memory_order_relaxed) + 1;
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 due = next_log.load(std::memory_order_relaxed);
    if ((due == 0 || now >= due) &&
        next_log.compare_exchange_strong(due, now + 10'000'000'000, std::memory_order_relaxed)) {
        LOG_INFO(Render_Vulkan,
                 "Stream buffer wrap with the start in use: {} so far ({}; "
                 "DUFOLIUM_TEST_STREAM_WRAP_CHECK_FIRST)",
                 count, StreamWrapCheckFirst() ? "cursor kept at the end"
                                               : "start counted free, may be overwritten");
    }
}
} // Anonymous namespace

StagingBufferRef StagingBufferPool::GetStreamBuffer(size_t size) {
    if (AreRegionsActive(Region(free_iterator) + 1,
                         (std::min)(Region(iterator + size) + 1, NUM_SYNCS))) {
        // Avoid waiting for the previous usages to be free
        return GetStagingBuffer(size, MemoryUsage::Upload);
    }
    if (StreamWrapCheckFirst() && iterator + size >= stream_buffer_size &&
        AreRegionsActive(0, Region(size) + 1)) [[unlikely]] {
        // The cursor stays at the end and nothing is marked: the next request wraps and checks
        // again. Moving it first counted [0, size) as free, so the next request's check skipped
        // the start regions and could write over bytes whose copies had not run.
        NoteStreamWrapBusy();
        return GetStagingBuffer(size, MemoryUsage::Upload);
    }
    const u64 current_tick = TagTick();
    std::fill(sync_ticks.begin() + Region(used_iterator), sync_ticks.begin() + Region(iterator),
              current_tick);
    used_iterator = iterator;
    free_iterator = (std::max)(free_iterator, iterator + size);

    if (iterator + size >= stream_buffer_size) {
        std::fill(sync_ticks.begin() + Region(used_iterator), sync_ticks.begin() + NUM_SYNCS,
                  current_tick);
        const bool start_busy = AreRegionsActive(0, Region(size) + 1);
        if (start_busy) {
            NoteStreamWrapBusy();
        }
        used_iterator = 0;
        iterator = 0;
        free_iterator = size;

        if (start_busy) {
            // Avoid waiting for the previous usages to be free
            return GetStagingBuffer(size, MemoryUsage::Upload);
        }
    }
    const size_t offset = iterator;
    iterator = Common::AlignUp(iterator + size, MAX_ALIGNMENT);
    return StagingBufferRef{
        .buffer = *stream_buffer,
        .device_address = stream_buffer_address,
        .offset = static_cast<VkDeviceSize>(offset),
        .mapped_span = stream_pointer.subspan(offset, size),
        .usage{},
        .log2_level{},
        .index{},
    };
}

bool StagingBufferPool::AreRegionsActive(size_t region_begin, size_t region_end) const {
    const u64 gpu_tick = scheduler.GetMasterSemaphore().KnownGpuTick();
    return std::any_of(sync_ticks.begin() + region_begin, sync_ticks.begin() + region_end,
                       [gpu_tick](u64 sync_tick) { return gpu_tick < sync_tick; });
};

StagingBufferRef StagingBufferPool::GetStagingBuffer(size_t size, MemoryUsage usage,
                                                     bool deferred) {
    const bool inflight_cap = usage != MemoryUsage::Download && !deferred &&
                              GetStagingInflightCap().cap_bytes != 0;
    if (inflight_cap) [[unlikely]] {
        const u64 tick = scheduler.CurrentTick();
        if (tick != inflight_batch_tick) {
            inflight_batch_tick = tick;
            inflight_batch_bytes = 0;
        }
        inflight_batch_bytes += size;
        if (inflight_batch_bytes >= GetStagingInflightCap().batch_bytes &&
            !inflight_flush_wanted.load(std::memory_order_relaxed)) {
            inflight_flush_wanted.store(true, std::memory_order_relaxed);
            ++inflight_batches;
        }
    }
    if (const std::optional<StagingBufferRef> ref = TryGetReservedBuffer(size, usage, deferred)) {
        return *ref;
    }
    if (inflight_cap) [[unlikely]] {
        if (const std::optional<StagingBufferRef> ref = WaitForInflightCap(size, usage)) {
            return *ref;
        }
    }
    if (usage != MemoryUsage::Download && !deferred && StagingPlayWaitBudgetNs() != 0)
        [[unlikely]] {
        if (const std::optional<StagingBufferRef> ref = WaitForInUseBuffer(size, usage)) {
            return *ref;
        }
    }
    // a game loads a scene's textures in one frame: its uploads pooled ~400 MiB of
    // staging before any frame could free them, pushing a 12 GB phone's app over its memory.
    // Past the cap, wait for the GPU and reuse or free what it is done with.
    // (Download buffers are kept: the copy-back reuses them fence after fence.)
    static constexpr u64 MaxPooledBytes = u64{256} << 20;
    // scene_memory_cap: games that stream textures would wait for the GPU here all the time.
    if (usage != MemoryUsage::Download && !deferred && Settings::SceneMemoryCapEnabled()) {
        StagingBuffersCache& cache = GetCache(usage);
        u64 pooled = 0;
        for (size_t level = 0; level < NUM_LEVELS; ++level) {
            pooled += EntriesBytes(cache[level].entries);
        }
        if (pooled + size > MaxPooledBytes) {
            // Log only: what each wait at the cap costs and gives back. Printed at most every
            // 10 s, and only when the cap was reached.
            struct CapMeter {
                u64 waits{}, repeats{}, reused{}, freed_none{}, wait_ns{}, freed_bytes{};
                u64 deferred_peak{}, last_tick{~u64{0}};
                // DUFOLIUM_TEST_STAGING_CAP_OLDEST_WAIT: waits that stopped at the oldest busy
                // buffer's submission, their time, and the waits that still had to finish all.
                u64 oldest_waits{}, oldest_wait_ns{}, oldest_enough{}, all_in_recording{},
                    oldest_not_enough{};
                std::chrono::steady_clock::time_point next_log{};
            };
            static CapMeter meter;
            u64 deferred_bytes = 0;
            for (size_t level = 0; level < NUM_LEVELS; ++level) {
                for (const StagingBuffer& entry : cache[level].entries) {
                    deferred_bytes += entry.deferred ? entry.size : 0;
                }
            }
            meter.deferred_peak = (std::max)(meter.deferred_peak, deferred_bytes);
            ++meter.waits;
            meter.repeats += meter.last_tick == scheduler.CurrentTick() ? 1 : 0;
            // DUFOLIUM_TEST_STAGING_CAP_OLDEST_WAIT (default on: SOW half win 12-20 09:10 and
            // speed group SPD-3; =0 turns it off): the first wait at the cap in a
            // load took 137-157 ms (PLA-1, PLW-4, GVB-1 "Staging cap:" lines), because Finish
            // submits the current recording and waits for the whole GPU queue. Wait instead for
            // the oldest submitted tick among this pool's busy buffers (the request's size first,
            // then any size), without submitting. If the new buffer then still does not fit under
            // the cap after reuse and freeing, finish as before, so the pool never grows past
            // what the old wait allowed.
            static const bool oldest_wait_on = [] {
                const char* const value = std::getenv("DUFOLIUM_TEST_STAGING_CAP_OLDEST_WAIT");
                const bool on = value == nullptr || value[0] != '0';
                LOG_INFO(Render_Vulkan,
                         "Staging cap waits for the oldest busy buffer only: {}",
                         on ? "on (default)" : "off (DUFOLIUM_TEST_STAGING_CAP_OLDEST_WAIT=0)");
                return on;
            }();
            bool finish_all = true;
            if (oldest_wait_on) {
                const u64 submitted_end = scheduler.CurrentTick();
                const auto oldest_busy = [&](size_t first, size_t last) {
                    u64 oldest = ~u64{0};
                    for (size_t level = first; level < last; ++level) {
                        for (const StagingBuffer& entry : cache[level].entries) {
                            if (!entry.deferred && entry.tick < submitted_end &&
                                !scheduler.IsFree(entry.tick)) {
                                oldest = (std::min)(oldest, entry.tick);
                            }
                        }
                    }
                    return oldest;
                };
                const size_t want_level = Common::Log2Ceil(size);
                u64 target = want_level < NUM_LEVELS ? oldest_busy(want_level, want_level + 1)
                                                     : ~u64{0};
                if (target == ~u64{0}) {
                    target = oldest_busy(0, NUM_LEVELS);
                }
                if (target != ~u64{0}) {
                    finish_all = false;
                    const auto oldest_start = std::chrono::steady_clock::now();
                    scheduler.Wait(target);
                    meter.oldest_wait_ns += static_cast<u64>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - oldest_start)
                            .count());
                    ++meter.oldest_waits;
                } else {
                    ++meter.all_in_recording;
                }
            }
            const auto wait_start = std::chrono::steady_clock::now();
            if (finish_all) {
                scheduler.Finish();
            }
            const auto wait_end = std::chrono::steady_clock::now();
            meter.wait_ns += static_cast<u64>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(wait_end - wait_start)
                    .count());
            meter.last_tick = scheduler.CurrentTick();
            const auto report = [&] {
                if (wait_end < meter.next_log) {
                    return;
                }
                meter.next_log = wait_end + std::chrono::seconds{10};
                LOG_INFO(Render_Vulkan,
                         "Staging cap: {} waits for the GPU in all, {:.1f} ms; {} came with nothing "
                         "submitted since the wait before; {} ended in a reused buffer, {} freed "
                         "nothing; {} MiB freed; held for later use (cannot be freed): {} MiB peak",
                         meter.waits, static_cast<double>(meter.wait_ns) / 1e6, meter.repeats,
                         meter.reused, meter.freed_none, meter.freed_bytes >> 20,
                         meter.deferred_peak >> 20);
                if (oldest_wait_on) {
                    LOG_INFO(Render_Vulkan,
                             "Staging cap oldest-buffer waits: {} in all, {:.1f} ms, {} enough; "
                             "{} had every busy buffer in the current recording; {} freed too little "
                             "to fit under the cap, so they finished all",
                             meter.oldest_waits, static_cast<double>(meter.oldest_wait_ns) / 1e6,
                             meter.oldest_enough, meter.all_in_recording, meter.oldest_not_enough);
                }
            };
            // Frees after a wait: the requested level then oldest until under the cap
            // (STAGING_CAP_LEVEL), else every finished buffer. Returns the bytes freed.
            const auto free_finished = [&](u64 pooled_now) {
                if (StagingCapLevel()) [[unlikely]] {
                    return FreeForCapByLevel(cache, size, pooled_now, MaxPooledBytes);
                }
                u64 freed = 0;
                for (size_t level = 0; level < NUM_LEVELS; ++level) {
                    auto& entries = cache[level].entries;
                    const size_t old_size = entries.size();
                    const u64 old_bytes = EntriesBytes(entries);
                    std::erase_if(entries, [this](const StagingBuffer& entry) {
                        return !entry.deferred && scheduler.IsFree(entry.tick);
                    });
                    const u64 freed_level = old_bytes - EntriesBytes(entries);
                    if (VideoCommon::Nx2Profile::Enabled() && entries.size() < old_size) {
                        g_staging_bytes.fetch_sub(freed_level);
                    }
                    freed += freed_level;
                    cache[level].delete_index = 0;
                    cache[level].iterate_index = 0;
                }
                return freed;
            };
            if (const std::optional<StagingBufferRef> ref =
                    TryGetReservedBuffer(size, usage, deferred)) {
                ++meter.reused;
                meter.oldest_enough += finish_all ? 0 : 1;
                report();
                return *ref;
            }
            u64 freed_now = free_finished(pooled);
            if (!finish_all) {
                // Enough only if the new buffer then fits under the cap; one small buffer freed
                // must not let a large one past it.
                if (pooled - freed_now + size <= MaxPooledBytes) {
                    ++meter.oldest_enough;
                } else {
                    // The oldest buffer's submission gave back too little: wait as before.
                    ++meter.oldest_not_enough;
                    const auto all_start = std::chrono::steady_clock::now();
                    scheduler.Finish();
                    meter.wait_ns += static_cast<u64>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - all_start)
                            .count());
                    meter.last_tick = scheduler.CurrentTick();
                    if (const std::optional<StagingBufferRef> ref =
                            TryGetReservedBuffer(size, usage, deferred)) {
                        ++meter.reused;
                        meter.freed_bytes += freed_now;
                        cap_freed_since_present += freed_now;
                        report();
                        return *ref;
                    }
                    freed_now += free_finished(pooled - freed_now);
                }
            }
            meter.freed_bytes += freed_now;
            cap_freed_since_present += freed_now;
            meter.freed_none += freed_now == 0 ? 1 : 0;
            report();
        }
    }
    return CreateStagingBuffer(size, usage, deferred);
}

std::optional<StagingBufferRef> StagingBufferPool::WaitForInflightCap(size_t size,
                                                                      MemoryUsage usage) {
    const u64 cap = GetStagingInflightCap().cap_bytes;
    std::optional<StagingBufferRef> ref;
    for (int round = 0; round < 64; ++round) {
        const u64 current_tick = scheduler.CurrentTick();
        u64 in_flight = 0;
        u64 oldest = (std::numeric_limits<u64>::max)();
        for (const StagingBuffersCache* cache : {&upload_cache, &device_local_cache}) {
            for (size_t level = 0; level < NUM_LEVELS; ++level) {
                for (const StagingBuffer& entry : (*cache)[level].entries) {
                    if (entry.deferred || scheduler.IsFree(entry.tick)) {
                        continue;
                    }
                    in_flight += entry.size;
                    if (entry.tick < current_tick) {
                        oldest = (std::min)(oldest, entry.tick);
                    }
                }
            }
        }
        inflight_peak_bytes = (std::max)(inflight_peak_bytes, in_flight);
        if (in_flight + size <= cap) {
            break;
        }
        if (oldest == (std::numeric_limits<u64>::max)()) {
            // All of it is in the open submission (a load recording uploads with no draw in
            // between). Submit it here, as the pooled cap's Finish below does on this same path,
            // then wait for it in the next round.
            ++inflight_unsubmitted;
            if (round != 0) {
                break;
            }
            scheduler.Flush();
            inflight_flush_wanted.store(false, std::memory_order_relaxed);
            continue;
        }
        const u64 budget = GetStagingInflightCap().budget_ns;
        if (budget != 0) {
            const s64 present_ns = last_present_ns.load(std::memory_order_relaxed);
            if (present_ns != inflight_frame_ns) {
                inflight_frame_ns = present_ns;
                inflight_spent_ns = 0;
            }
            if (inflight_spent_ns >= budget) {
                ++inflight_over_budget; // over the budget: make the buffer instead of waiting
                break;
            }
        }
        const auto start = std::chrono::steady_clock::now();
        // With a budget, one wait lasts at most what is left of it: STI-1/STI-2 (64,32,4) had
        // single waits of 220-226 ms at the first remake and 825 ms at 369.5 s, because the
        // budget was only read before an unbounded wait. On a timeout the buffer is made.
        bool reached = true;
        if (budget != 0) {
            reached = scheduler.WaitFor(oldest, budget - inflight_spent_ns);
        } else {
            scheduler.Wait(oldest, 0.0, false);
        }
        ++inflight_waits;
        const u64 waited_ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                   std::chrono::steady_clock::now() - start)
                                                   .count());
        inflight_wait_ns += waited_ns;
        inflight_spent_ns += waited_ns;
        inflight_wait_max_ns = (std::max)(inflight_wait_max_ns, waited_ns);
        if (!reached) {
            ++inflight_timeouts;
            break;
        }
        ref = TryGetReservedBuffer(size, usage, false);
        if (ref) {
            ++inflight_reused;
            break;
        }
    }
    const s64 now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    if ((inflight_waits != 0 || inflight_over_budget != 0) && now_ns >= inflight_next_log_ns) {
        inflight_next_log_ns = now_ns + 10'000'000'000LL;
        LOG_INFO(Render_Vulkan,
                 "Staging in-flight cap: {} batch submissions asked, {} waits ({:.1f} ms in "
                 "all), {} buffers reused after a wait, {} times over the cap with nothing "
                 "submitted (submitted here), {} skipped over the wait budget, {} waits cut at the "
                 "budget, longest wait {:.1f} ms; peak {} MiB in flight "
                 "(DUFOLIUM_TEST_STAGING_INFLIGHT_MIB)",
                 inflight_batches, inflight_waits, static_cast<double>(inflight_wait_ns) / 1e6,
                 inflight_reused, inflight_unsubmitted, inflight_over_budget, inflight_timeouts,
                 static_cast<double>(inflight_wait_max_ns) / 1e6, inflight_peak_bytes >> 20);
    }
    return ref;
}

std::optional<StagingBufferRef> StagingBufferPool::WaitForInUseBuffer(size_t size,
                                                                      MemoryUsage usage) {
    const u64 budget_ns = StagingPlayWaitBudgetNs();
    const s64 present_ns = last_present_ns.load(std::memory_order_relaxed);
    if (present_ns != play_wait_frame_ns) {
        play_wait_frame_ns = present_ns;
        play_wait_spent_ns = 0;
    }
    if (play_wait_spent_ns >= budget_ns) {
        g_play_wait_over_budget.fetch_add(1, std::memory_order_relaxed);
        return std::nullopt;
    }
    // HostFreeLowFor reads free memory only for 16 MiB or more: a small buffer is read as one
    // VMA block.
    if (!VideoCommon::HostFreeLowFor(
            (std::max<u64>)(size, VideoCommon::LargeAllocationBytes))) {
        return std::nullopt;
    }
    // Only buffers of submitted work: waiting on this frame's own would need a flush.
    const u64 current_tick = scheduler.CurrentTick();
    u64 oldest = (std::numeric_limits<u64>::max)();
    for (const StagingBuffer& entry : GetCache(usage)[Common::Log2Ceil(size)].entries) {
        if (!entry.deferred && entry.size >= size && entry.tick < current_tick &&
            !scheduler.IsFree(entry.tick)) {
            oldest = (std::min)(oldest, entry.tick);
        }
    }
    if (oldest == (std::numeric_limits<u64>::max)()) {
        g_play_wait_nothing_in_use.fetch_add(1, std::memory_order_relaxed);
        return std::nullopt;
    }
    const auto start = std::chrono::steady_clock::now();
    scheduler.Wait(oldest, 0.0, false);
    const u64 waited_ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now() - start)
                                               .count());
    play_wait_spent_ns += waited_ns;
    const u64 waits = g_play_wait_waits.fetch_add(1, std::memory_order_relaxed) + 1;
    const u64 total_ns = g_play_wait_ns.fetch_add(waited_ns, std::memory_order_relaxed) + waited_ns;
    std::optional<StagingBufferRef> ref = TryGetReservedBuffer(size, usage, false);
    if (ref) {
        g_play_wait_reused.fetch_add(1, std::memory_order_relaxed);
        g_play_wait_reused_bytes.fetch_add(size, std::memory_order_relaxed);
    }
    const s64 now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    s64 due = g_play_wait_next_log_ns.load(std::memory_order_relaxed);
    if (waits <= 4 || (now_ns >= due && g_play_wait_next_log_ns.compare_exchange_strong(
                                            due, now_ns + 10'000'000'000LL,
                                            std::memory_order_relaxed))) {
        LOG_INFO(Render_Vulkan,
                 "Staging play wait: {} waits, {:.1f} ms in all (this one {:.2f} ms for a {} KiB "
                 "buffer, {}); {} buffers reused instead of made, {} MiB held back; {} skipped "
                 "over the frame budget, {} with no submitted buffer in use "
                 "(DUFOLIUM_TEST_STAGING_PLAY_WAIT_MS)",
                 waits, static_cast<double>(total_ns) / 1e6,
                 static_cast<double>(waited_ns) / 1e6, size >> 10, ref ? "reused" : "none freed",
                 g_play_wait_reused.load(std::memory_order_relaxed),
                 g_play_wait_reused_bytes.load(std::memory_order_relaxed) >> 20,
                 g_play_wait_over_budget.load(std::memory_order_relaxed),
                 g_play_wait_nothing_in_use.load(std::memory_order_relaxed));
    }
    return ref;
}

std::optional<StagingBufferRef> StagingBufferPool::TryGetReservedBuffer(size_t size,
                                                                        MemoryUsage usage,
                                                                        bool deferred) {
    StagingBuffers& cache_level = GetCache(usage)[Common::Log2Ceil(size)];

    const auto is_free = [this, size](const StagingBuffer& entry) {
        return !entry.deferred && entry.size >= size && scheduler.IsFree(entry.tick);
    };
    auto& entries = cache_level.entries;
    const auto hint_it = entries.begin() + cache_level.iterate_index;
    auto it = std::find_if(entries.begin() + cache_level.iterate_index, entries.end(), is_free);
    if (it == entries.end()) {
        it = std::find_if(entries.begin(), hint_it, is_free);
        if (it == hint_it) {
            return std::nullopt;
        }
    }
    cache_level.iterate_index = std::distance(entries.begin(), it) + 1;
    if (usage != MemoryUsage::Download && it->log2_level >= 24 && StagingLargeKeepBytes() != 0)
        [[unlikely]] {
        ++large_reused;
    }
    it->tick = deferred ? (std::numeric_limits<u64>::max)() : TagTick();
    ASSERT(!it->deferred);
    it->deferred = deferred;
    return it->Ref();
}

StagingBufferRef StagingBufferPool::CreateStagingBuffer(size_t size, MemoryUsage usage, bool deferred) {
    auto const log2_size = Common::Log2Ceil<u32>(u32(size));
    u64 alloc_size = u64{1} << log2_size;
    if (const u64 round = StagingRoundBytes(); round != 0 && size > round) [[unlikely]] {
        const u64 rounded = (static_cast<u64>(size) + round - 1) / round * round;
        if (rounded < alloc_size) {
            const u64 made = g_round_made.fetch_add(1, std::memory_order_relaxed) + 1;
            const u64 bytes = g_round_bytes.fetch_add(rounded, std::memory_order_relaxed) + rounded;
            const u64 pow2 =
                g_round_pow2_bytes.fetch_add(alloc_size, std::memory_order_relaxed) + alloc_size;
            alloc_size = rounded;
            const s64 now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count();
            s64 due = g_round_next_log_ns.load(std::memory_order_relaxed);
            if (now_ns >= due && g_round_next_log_ns.compare_exchange_strong(
                                     due, now_ns + 10'000'000'000LL, std::memory_order_relaxed)) {
                LOG_INFO(Render_Vulkan,
                         "Staging rounding: {} buffers made at multiples of {} MiB so far, {} MiB "
                         "instead of {} MiB as powers of two (DUFOLIUM_TEST_STAGING_ROUND_MIB)",
                         made, round >> 20, bytes >> 20, pow2 >> 20);
            }
        }
    }
    if (alloc_size >= (u64{16} << 20) && StagingMissLog()) [[unlikely]] {
        const s64 now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
        if (now_ns - g_miss_window_ns >= 10'000'000'000LL) {
            g_miss_window_ns = now_ns;
            g_miss_window_lines = 0;
        }
        if (g_miss_lines < 2000 || g_miss_window_lines < 100) {
            ++g_miss_lines;
            ++g_miss_window_lines;
            size_t entries = 0, in_use = 0, deferred_entries = 0, smaller = 0;
            for (const StagingBuffer& entry : GetCache(usage)[log2_size].entries) {
                ++entries;
                if (entry.deferred) {
                    ++deferred_entries;
                } else if (!scheduler.IsFree(entry.tick)) {
                    ++in_use;
                } else if (entry.size < size) {
                    ++smaller;
                }
            }
            u64 pooled = 0;
            for (size_t level = 0; level < NUM_LEVELS; ++level) {
                pooled += EntriesBytes(GetCache(usage)[level].entries);
            }
            const char* file = request_location.file_name();
            if (const char* const slash = std::strrchr(file, '/'); slash != nullptr) {
                file = slash + 1;
            }
            const s64 present_ns = last_present_ns.load(std::memory_order_relaxed);
            LOG_INFO(Render_Vulkan,
                     "Staging miss: a {} KiB {} buffer ({} KiB asked{}) made, asked at {}:{}; its "
                     "size level holds {} (in use by the GPU {}, deferred {}, free but smaller "
                     "{}); the pool holds {} MiB of this usage; the pooled cap freed {} MiB since "
                     "the last present {} ms ago; miss line {} (DUFOLIUM_TEST_STAGING_MISS_LOG)",
                     alloc_size >> 10,
                     usage == MemoryUsage::Upload        ? "upload"
                     : usage == MemoryUsage::DeviceLocal ? "device-local"
                     : usage == MemoryUsage::Download    ? "download"
                                                         : "stream",
                     size >> 10, deferred ? ", deferred" : "", file, request_location.line(),
                     entries, in_use, deferred_entries, smaller, pooled >> 20,
                     cap_freed_since_present >> 20,
                     present_ns != 0 ? (now_ns - present_ns) / 1'000'000 : -1, g_miss_lines);
        }
    }
    // DUFOLIUM_TEST_STAGING_GUARD_STEP_MIB: a buffer under both guard sizes adds to a running
    // sum; the buffer that brings the sum to the step runs the guards as for one step-sized
    // buffer. guard_log2 and guard_bytes stay this buffer's own when the switch is off.
    u32 guard_log2 = log2_size;
    u64 guard_bytes = alloc_size;
    bool guard_step = false;
    if (log2_size < 23 && usage != MemoryUsage::Download) {
        if (const u64 step = StagingGuardStepBytes(); step != 0) [[unlikely]] {
            guard_step_sum += alloc_size;
            if (guard_step_sum >= step) {
                guard_step = true;
                guard_bytes = guard_step_sum;
                guard_log2 = (std::max)(static_cast<u32>(Common::Log2Ceil<u64>(guard_step_sum)), u32{24});
                guard_step_sum = 0;
                g_guard_step_checks.fetch_add(1, std::memory_order_relaxed);
                g_guard_step_bytes.fetch_add(guard_bytes, std::memory_order_relaxed);
            }
        }
    }
    const bool wait_was_wanted = low_room_wait_wanted.load(std::memory_order_relaxed);
    const bool mark_was_wanted = large_create_low_room.load(std::memory_order_relaxed);
    // DUFOLIUM_LOW_ROOM_STAGING_WAIT=0 turns this off (default on). A buffer is reused only once
    // the GPU finished the submission that used it, and a scene load that stays in one frame for
    // seconds finishes none: every large upload took a new buffer. With no frame presented for
    // 250 ms and MemAvailable under the room line, the next draw start waits for the GPU
    // (RasterizerVulkan::FlushWork), so later requests reuse finished buffers. This buffer is
    // still made, and nothing is destroyed. Buffers of 16 MiB and up only (the sizes
    // scene_memory_cap frees at a present); download buffers are reused fence after fence.
    if (guard_log2 >= 24 && usage != MemoryUsage::Download) {
        static const bool low_room_wait = [] {
            const char* const value = std::getenv("DUFOLIUM_LOW_ROOM_STAGING_WAIT");
            const bool on = value == nullptr || value[0] != '0';
            LOG_INFO(Render_Vulkan, "Staging waits for the GPU before more large buffers when "
                                    "memory is low in a frame that does not present: {}",
                     on ? (value == nullptr ? "on (default; DUFOLIUM_LOW_ROOM_STAGING_WAIT=0 "
                                              "turns it off)"
                                            : "on (DUFOLIUM_LOW_ROOM_STAGING_WAIT)")
                        : "off (DUFOLIUM_LOW_ROOM_STAGING_WAIT=0)");
            return on;
        }();
        const s64 present_ns = last_present_ns.load(std::memory_order_relaxed);
        if (low_room_wait && present_ns != 0) {
            const s64 now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count();
            const s64 stalled_ms = (now_ns - present_ns) / 1'000'000;
            std::optional<u64> room;
            bool low = false;
            if (stalled_ms >= 250) {
                room = VideoCommon::HostRoom();
                low = room && *room < VideoCommon::HostRoomLine();
            }
            // DUFOLIUM_TEST_STAGING_WAIT_FREE=1 (default off): free memory under the floor
            // (HostFreeLowFor: MemFree, no file pages) also asks for this wait, presenting or not.
            // A kill came with MemAvailable 1025 MiB over a 1024 MiB line and 35 MiB free while
            // frames kept presenting, so the wait above never ran.
            if (!low && StagingWaitFreeEnabled() &&
                VideoCommon::HostFreeLowFor(guard_bytes)) {
                low = true;
                if (!room) {
                    room = VideoCommon::HostRoom();
                }
                const u32 count = g_staging_wait_free.fetch_add(1, std::memory_order_relaxed) + 1;
                if (count <= 8 || (count & (count - 1)) == 0) {
                    LOG_INFO(Render_Vulkan,
                             "Staging wait from free memory under the floor: a {} MiB buffer, {} "
                             "MiB available, {} ms since the last present; {} of this run "
                             "(DUFOLIUM_TEST_STAGING_WAIT_FREE)",
                             guard_bytes >> 20, room ? *room >> 20 : 0, stalled_ms,
                             count);
                }
            }
            if (low) {
                low_room_wait_room_mib.store(room ? *room >> 20 : 0, std::memory_order_relaxed);
                low_room_wait_stalled_ms.store(static_cast<u64>((std::max)(stalled_ms, s64{0})),
                                               std::memory_order_relaxed);
                low_room_wait_buffer_mib.store(guard_bytes >> 20,
                                               std::memory_order_relaxed);
                low_room_wait_wanted.store(true, std::memory_order_relaxed);
            }
        }
    }
    // DUFOLIUM_FREE_ROOM_FLOOR: staging buffers of 8 MiB and up read free memory and swap before
    // they are made (one size compare for smaller ones). The allocator took 16 MiB of device
    // memory for each 8 MiB staging buffer in the burst before the 18:52 kill (13 of them in
    // 0.7 s), so 8 MiB buffers are counted as LargeAllocationBytes. At most one mark per 250 ms
    // unless urgent (VideoCommon::LargeAllocationRead), as for images and buffers.
    if (guard_log2 >= 23 && usage != MemoryUsage::Download) {
        const u64 taken = (std::max)(guard_bytes, VideoCommon::LargeAllocationBytes);
        VideoCommon::LargeAllocationRead large_read{};
        if (VideoCommon::HostFreeLowFor(taken, &large_read)) [[unlikely]] {
            const s64 now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count();
            const s64 last_ns = large_create_mark_ns.load(std::memory_order_relaxed);
            if (large_read.urgent || last_ns == 0 || now_ns - last_ns >= 250'000'000) {
                large_create_mark_ns.store(now_ns, std::memory_order_relaxed);
                large_create_bytes.store(taken, std::memory_order_relaxed);
                large_create_low_room.store(true, std::memory_order_relaxed);
            }
        }
    }
    if (guard_step) [[unlikely]] {
        const bool waited = !wait_was_wanted && low_room_wait_wanted.load(std::memory_order_relaxed);
        const bool marked =
            !mark_was_wanted && large_create_low_room.load(std::memory_order_relaxed);
        const u64 waits = g_guard_step_waits.fetch_add(waited ? 1 : 0, std::memory_order_relaxed) +
                          (waited ? 1 : 0);
        const u64 marks = g_guard_step_marks.fetch_add(marked ? 1 : 0, std::memory_order_relaxed) +
                          (marked ? 1 : 0);
        const u64 checks = g_guard_step_checks.load(std::memory_order_relaxed);
        if (checks <= 4 || (checks & (checks - 1)) == 0 || waited || marked) {
            LOG_INFO(Render_Vulkan,
                     "Staging guard step: {} MiB of small staging buffers (this one {} KiB) ran the "
                     "low-memory guards; GPU wait asked {}, free-floor mark {}; {} checks over {} "
                     "MiB, {} waits, {} marks so far (DUFOLIUM_TEST_STAGING_GUARD_STEP_MIB)",
                     guard_bytes >> 20, alloc_size >> 10, waited ? "yes" : "no",
                     marked ? "yes" : "no", checks,
                     g_guard_step_bytes.load(std::memory_order_relaxed) >> 20, waits, marks);
        }
    }
    VkBufferCreateInfo buffer_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = alloc_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, // mesh emulation dispatch and draw arguments
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    if (device.IsExtTransformFeedbackSupported()) {
        buffer_ci.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT;
    }
    if (device.IsBufferDeviceAddressSupported()) {
        buffer_ci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    vk::Buffer buffer = memory_allocator.CreateStagingBuffer(buffer_ci, usage);
    if (device.HasDebuggingToolAttached()) {
        ++buffer_index;
        buffer.SetObjectNameEXT(fmt::format("Staging Buffer {}", buffer_index).c_str());
    }
    const std::span<u8> mapped_span = buffer.Mapped();
    const VkDeviceAddress buffer_address =
        device.IsBufferDeviceAddressSupported()
            ? device.GetLogical().GetBufferDeviceAddress(*buffer)
            : VkDeviceAddress{};
    if (usage != MemoryUsage::Download && log2_size >= 24 && StagingLargeKeepBytes() != 0)
        [[unlikely]] {
        ++large_made;
        large_made_bytes += alloc_size;
    }
    if (usage == MemoryUsage::Download && StagingDownloadKeepBytes() != 0) [[unlikely]] {
        ++download_made;
        download_made_bytes += alloc_size;
    }
    StagingBuffer& entry = GetCache(usage)[log2_size].entries.emplace_back(StagingBuffer{
        .buffer = std::move(buffer),
        .device_address = buffer_address,
        .mapped_span = mapped_span,
        .usage = usage,
        .log2_level = log2_size,
        .index = unique_ids++,
        .tick = deferred ? (std::numeric_limits<u64>::max)() : TagTick(),
        .deferred = deferred,
        .size = alloc_size,
    });
    if (VideoCommon::Nx2Profile::Enabled()) {
        const u64 bytes = g_staging_bytes.fetch_add(alloc_size) + alloc_size;
        if ((bytes >> 27) > (g_staging_logged.load() >> 27)) {
            g_staging_logged.store(bytes);
            LOG_INFO(Render_Vulkan, "Staging buffers: {} MiB pooled (new {} KiB, usage {})",
                     bytes >> 20, alloc_size >> 10, static_cast<u32>(usage));
        }
    }
    return entry.Ref();
}

StagingBufferPool::StagingBuffersCache& StagingBufferPool::GetCache(MemoryUsage usage) {
    switch (usage) {
    case MemoryUsage::DeviceLocal:
        return device_local_cache;
    case MemoryUsage::Upload:
        return upload_cache;
    case MemoryUsage::Download:
        return download_cache;
    default:
        ASSERT_MSG(false, "Invalid memory usage={}", usage);
        return upload_cache;
    }
}

void StagingBufferPool::ReleaseCache(MemoryUsage usage) {
    ReleaseLevel(GetCache(usage), current_delete_level);
}

void StagingBufferPool::ReleaseLevel(StagingBuffersCache& cache, size_t log2) {
    constexpr size_t deletions_per_tick = 16;
    auto& staging = cache[log2];
    auto& entries = staging.entries;
    const size_t old_size = entries.size();
    const u64 old_bytes = VideoCommon::Nx2Profile::Enabled() ? EntriesBytes(entries) : 0;

    // DUFOLIUM_TEST_STAGING_LARGE_KEEP_MIB: ReleaseLargeKeep frees these levels at each present.
    if (log2 >= 24 && &cache != &download_cache && StagingLargeKeepBytes() != 0 &&
        Settings::SceneMemoryCapEnabled()) [[unlikely]] {
        return;
    }

    // Keep two idle upload buffers per level up to 32 MiB (under 128 MiB in all). Each level is
    // swept every 64 frames, so after a pause each upload over 8 MiB (past the stream buffer's
    // regions) got a new dedicated allocation, written to for the first time (16 MiB on an
    // RTX 4080, idle system: 0.4 ms to create, 1.2 ms more for the first write).
    // With scene_memory_cap, uploads of 16 MiB and up are freed as soon as they are idle.
    const size_t KeepMaxLog2 = Settings::SceneMemoryCapEnabled() ? 23 : 25;
    constexpr size_t KeepPerLevel = 2;
    if (&cache == &upload_cache && log2 <= KeepMaxLog2) {
        size_t idle = 0;
        std::erase_if(entries, [this, &idle](const StagingBuffer& entry) {
            return scheduler.IsFree(entry.tick) && ++idle > KeepPerLevel;
        });
        staging.delete_index = 0;
        if (staging.iterate_index > entries.size()) {
            staging.iterate_index = 0;
        }
        return;
    }

    if (&cache == &download_cache && StagingDownloadKeepBytes() != 0) [[unlikely]] {
        const u64 keep = StagingDownloadKeepBytes();
        u64 kept = 0;
        u64 freed_bytes = 0;
        std::erase_if(entries, [this, keep, &kept, &freed_bytes](const StagingBuffer& entry) {
            if (entry.deferred || !scheduler.IsFree(entry.tick)) {
                return false;
            }
            if (kept + entry.size <= keep) {
                kept += entry.size;
                return false;
            }
            freed_bytes += entry.size;
            return true;
        });
        if (VideoCommon::Nx2Profile::Enabled() && freed_bytes != 0) {
            g_staging_bytes.fetch_sub(freed_bytes);
        }
        download_keep_freed_bytes += freed_bytes;
        staging.delete_index = 0;
        if (staging.iterate_index > entries.size()) {
            staging.iterate_index = 0;
        }
        const s64 now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
        if (now_ns >= download_keep_next_log_ns) {
            download_keep_next_log_ns = now_ns + s64{10'000'000'000};
            u64 held = 0;
            for (size_t level = 0; level < NUM_LEVELS; ++level) {
                held += EntriesBytes(download_cache[level].entries);
            }
            LOG_INFO(Render_Vulkan,
                     "Staging download keep: {} download buffers made ({} MiB) so far, {} MiB "
                     "freed by the sweep so far, {} MiB held now "
                     "(DUFOLIUM_TEST_STAGING_DOWNLOAD_KEEP_MIB)",
                     download_made, download_made_bytes >> 20, download_keep_freed_bytes >> 20,
                     held >> 20);
        }
        return;
    }

    const auto is_deletable = [this](const StagingBuffer& entry) {
        return scheduler.IsFree(entry.tick);
    };
    const size_t begin_offset = staging.delete_index;
    const size_t end_offset = (std::min)(begin_offset + deletions_per_tick, old_size);
    const auto begin = entries.begin() + begin_offset;
    const auto end = entries.begin() + end_offset;
    entries.erase(std::remove_if(begin, end, is_deletable), end);

    const size_t new_size = entries.size();
    if (VideoCommon::Nx2Profile::Enabled() && new_size < old_size) {
        g_staging_bytes.fetch_sub(old_bytes - EntriesBytes(entries));
        if (g_staging_bytes.load() < g_staging_logged.load()) {
            g_staging_logged.store(g_staging_bytes.load());
        }
    }
    staging.delete_index += deletions_per_tick;
    if (staging.delete_index >= new_size) {
        staging.delete_index = 0;
    }
    if (staging.iterate_index > new_size) {
        staging.iterate_index = 0;
    }
}

} // namespace Vulkan
