// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <variant>
#include <vector>
#include <chrono>
#include <boost/container/static_vector.hpp>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <cerrno>

#include "common/assert.h"
#include "common/logging.h"
#include "video_core/renderer_vulkan/descriptor_payload_growth.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

UpdateDescriptorQueue::UpdateDescriptorQueue(const Device& device_, size_t frame_payload_size_,
                                             bool supports_descriptor_buffer_)
    : device{device_}, frame_payload_size{frame_payload_size_},
      maximum_frame_payload_size{frame_payload_size_ * 4},
      supports_descriptor_buffer{supports_descriptor_buffer_},
      payload(std::make_unique_for_overwrite<DescriptorUpdateEntry[]>(frame_payload_size_ * FRAMES_IN_FLIGHT))
{
    payload_start = payload.get();
    payload_cursor = payload.get();
}

UpdateDescriptorQueue::~UpdateDescriptorQueue() = default;

namespace {
/// DUFOLIUM_TEST_DESC_PAYLOAD_STATS=1 (off when unset or 0): every 10 s each ticked descriptor
/// queue logs its per-frame entry high-water, mean, the Acquire resets and how much of its host
/// payload is resident (mincore). Log only; the off path reads one cached bool per frame.
bool PayloadStatsOn() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_DESC_PAYLOAD_STATS");
        const bool result = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(Render_Vulkan, "Descriptor payload stats: {} (DUFOLIUM_TEST_DESC_PAYLOAD_STATS={})",
                 result ? "on, every 10 s" : "off", value != nullptr ? value : "unset");
        return result;
    }();
    return on;
}

/// Resident bytes of [data, data + bytes) by mincore; 0 where mincore is not available.
u64 ResidentBytes(const void* data, size_t bytes) {
#if defined(__linux__) || defined(__ANDROID__)
    const long page_size = sysconf(_SC_PAGESIZE);
    if (data == nullptr || bytes == 0 || page_size <= 0) {
        return 0;
    }
    const uintptr_t page = static_cast<uintptr_t>(page_size);
    const uintptr_t begin = reinterpret_cast<uintptr_t>(data) & ~(page - 1);
    const uintptr_t end = (reinterpret_cast<uintptr_t>(data) + bytes + page - 1) & ~(page - 1);
    std::vector<unsigned char> vec((end - begin) / page);
    if (mincore(reinterpret_cast<void*>(begin), end - begin, vec.data()) != 0) {
        return 0;
    }
    u64 resident = 0;
    for (const unsigned char v : vec) {
        resident += (v & 1) ? page : 0;
    }
    return resident;
#else
    (void)data;
    (void)bytes;
    return 0;
#endif
}
} // namespace

void UpdateDescriptorQueue::PayloadStatsTick() {
    const size_t used = static_cast<size_t>(payload_cursor - payload_start);
    stats_window_max = (std::max)(stats_window_max, used);
    stats_all_max = (std::max)(stats_all_max, used);
    stats_window_entries += used;
    ++stats_window_frames;
    const u64 now = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count());
    if (stats_last_ns == 0) {
        stats_last_ns = now;
        return;
    }
    if (now - stats_last_ns < 10'000'000'000ULL) {
        return;
    }
    stats_last_ns = now;
    const size_t bytes = frame_payload_size * FRAMES_IN_FLIGHT * sizeof(DescriptorUpdateEntry);
    if (!PayloadStatsOn()) {
        stats_window_max = 0;
        stats_window_entries = 0;
        stats_window_frames = 0;
        return;
    }
    const u64 resident = ResidentBytes(payload.get(), bytes);
    LOG_INFO(Render_Vulkan,
             "Descriptor payload stats: queue {} entries/frame x {} frames, host {} KiB, resident "
             "{} KiB; per-frame entries max {} mean {} over {} frames (since start max {}); "
             "Acquire resets {}",
             frame_payload_size, FRAMES_IN_FLIGHT, bytes / 1024, resident / 1024, stats_window_max,
             stats_window_frames != 0 ? stats_window_entries / stats_window_frames : 0,
             stats_window_frames, stats_all_max, stats_drains);
    stats_window_max = 0;
    stats_window_entries = 0;
    stats_window_frames = 0;
}

void UpdateDescriptorQueue::TickFrame(Scheduler& scheduler) {
    // Descriptor payload frame guard: a frame's Record lambdas read its payload when the worker
    // runs them, so a worker FRAMES_IN_FLIGHT frames behind would record overwritten descriptors
    // (another draw's buffer and view handles). The reuse is always counted and logged;
    // DUFOLIUM_DESC_FRAME_GUARD=1 also waits for the worker before reusing the frame.
    static const bool guard = [] {
        const char* const value = std::getenv("DUFOLIUM_DESC_FRAME_GUARD");
        const bool on = value != nullptr && value[0] == '1';
        if (on) {
            LOG_INFO(Render_Vulkan, "DUFOLIUM_DESC_FRAME_GUARD: descriptor payload frames wait "
                                    "for the worker before reuse");
        }
        return on;
    }();
    if (PayloadStatsOn()) {
        PayloadStatsTick();
    }
    frame_end_tick[frame_index] = scheduler.CurrentTick();
    if (++frame_index >= FRAMES_IN_FLIGHT) {
        frame_index = 0;
    }
    const u64 needed = frame_end_tick[frame_index];
    const u64 submitted = scheduler.GetMasterSemaphore().QueueSubmittedTick();
    if (needed != 0 && submitted < needed) {
        static std::atomic<u64> reuses{};
        const u64 n = reuses.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0) {
            LOG_WARNING(Render_Vulkan,
                        "Descriptor payload frame reused before the worker recorded it (tick {} "
                        "not submitted, {} submitted): {} ({} so far)",
                        needed, submitted, guard ? "waited for the worker" : "NOT guarded", n);
        }
        if (guard) {
            scheduler.WaitWorker();
        }
    }
    payload_start = payload.get() + frame_index * frame_payload_size;
    payload_cursor = payload_start;
}

/// Reserve one batch, growing drained host storage when possible, otherwise reusing it safely.
void UpdateDescriptorQueue::Acquire(Scheduler& scheduler, size_t required_entries,
                                    bool use_descriptor_buffer_) {
    use_descriptor_buffer = supports_descriptor_buffer && use_descriptor_buffer_;
    static constexpr size_t DEFAULT_REQUIRED_ENTRIES = 0x400;
    const size_t reserve = required_entries > 0 ? required_entries : DEFAULT_REQUIRED_ENTRIES;
    if (reserve > maximum_frame_payload_size) {
        throw std::length_error("Descriptor reservation exceeds the bounded staging capacity");
    }
    const size_t used = static_cast<size_t>(std::distance(payload_start, payload_cursor));
    if (reserve > frame_payload_size || used > frame_payload_size - reserve) {
        if (PayloadStatsOn()) {
            stats_window_max = (std::max)(stats_window_max, used);
            stats_all_max = (std::max)(stats_all_max, used);
            stats_window_entries += used;
            ++stats_drains;
        }
        const size_t old_capacity = frame_payload_size;
        auto result = PayloadGrowthResult::AtLimit;
        if (!growth_disabled) {
            result = GrowDescriptorPayload(
                payload, frame_payload_size, maximum_frame_payload_size, FRAMES_IN_FLIGHT,
                (std::min)(used + reserve, maximum_frame_payload_size),
                [&] { scheduler.WaitWorker(); },
                [](size_t count) {
                    return std::make_unique_for_overwrite<DescriptorUpdateEntry[]>(count);
                });
        }
        if (result == PayloadGrowthResult::Grown) {
            LOG_INFO(Render_Vulkan,
                     "Descriptor payload grew: {} -> {} entries/frame, host storage {} MiB, used={}, reserve={}",
                     old_capacity, frame_payload_size,
                     frame_payload_size * FRAMES_IN_FLIGHT * sizeof(DescriptorUpdateEntry) / 1048576,
                     used, reserve);
        } else {
            growth_disabled |= result == PayloadGrowthResult::AllocationFailed;
            if (reserve > frame_payload_size) {
                throw std::bad_alloc{};
            }
            if (!fallback_reported) {
                LOG_WARNING(Render_Vulkan,
                            "Descriptor payload growth {} at {} entries/frame; using worker drain fallback",
                            growth_disabled ? "allocation failed" : "limit reached", frame_payload_size);
                fallback_reported = true;
            }
            scheduler.WaitWorker();
        }
        payload_start = payload.get() + frame_index * frame_payload_size;
        payload_cursor = payload_start;
    }
    upload_start = payload_cursor;
}

size_t UpdateDescriptorQueue::PayloadResidentBytes() const {
#ifdef __unix__
    if (!payload) {
        return 0;
    }
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        return 0;
    }
    const uintptr_t page = static_cast<uintptr_t>(page_size);
    const uintptr_t begin = (reinterpret_cast<uintptr_t>(payload.get()) + page - 1) & ~(page - 1);
    const uintptr_t end = (reinterpret_cast<uintptr_t>(payload.get()) + PayloadReservedBytes()) &
                          ~(page - 1);
    if (end <= begin) {
        return 0;
    }
    std::vector<unsigned char> resident((end - begin) / page);
    if (mincore(reinterpret_cast<void*>(begin), end - begin, resident.data()) != 0) {
        return 0;
    }
    size_t bytes = 0;
    for (const unsigned char flag : resident) {
        bytes += (flag & 1) != 0 ? page : 0;
    }
    return bytes;
#else
    return 0;
#endif
}

} // namespace Vulkan
