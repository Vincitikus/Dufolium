// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <string>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <queue>

#include "common/common_types.h"
#include "common/polyfill_thread.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;

class MasterSemaphore {
    using Waitable = std::pair<u64, vk::Fence>;

public:
    explicit MasterSemaphore(const Device& device);
    ~MasterSemaphore();

    /// Returns the current logical tick.
    [[nodiscard]] u64 CurrentTick() const noexcept {
        return current_tick.load(std::memory_order_acquire);
    }

    /// Returns the last known GPU tick.
    [[nodiscard]] u64 KnownGpuTick() const noexcept {
        return gpu_tick.load(std::memory_order_acquire);
    }

    /// DUFOLIUM_HANG_WATCH: the last advances of the known GPU tick and how long ago each was
    /// seen, newest first. A device loss signals every pending tick at once, so the advance at
    /// the loss names the submissions that had not finished.
    [[nodiscard]] std::string DescribeTickJumps() const;

    /// Returns true when a tick has been hit by the GPU.
    [[nodiscard]] bool IsFree(u64 tick) const noexcept {
        return KnownGpuTick() >= tick;
    }

    /// The newest tick vkQueueSubmit took: the worker has recorded every command up to it.
    [[nodiscard]] u64 QueueSubmittedTick() const noexcept {
        return queue_submitted_tick.load(std::memory_order_acquire);
    }

    /// Advance to the logical tick and return the old one
    [[nodiscard]] u64 NextTick() noexcept {
        return current_tick.fetch_add(1, std::memory_order_release);
    }

    /// Refresh the known GPU tick
    void Refresh();

    /// Waits for a tick to be hit on the GPU
    void Wait(u64 tick);

    /// Waits at most timeout_ns for a tick; true if the GPU reached it. Without timeline
    /// semaphores it polls the tick the fence wait thread raises, every 100 us.
    [[nodiscard]] bool WaitFor(u64 tick, u64 timeout_ns);

    /// DUFOLIUM_HANG_WATCH=1: a wait for a GPU tick that lasts more than a few seconds calls this
    /// (waited tick, tick the GPU reached, next tick to be submitted, seconds waited).
    static bool HangWatchEnabled();
    std::function<void(u64, u64, u64, u64)> on_stall;

    /// Submits the device graphics queue, updating the tick as necessary
    VkResult SubmitQueue(vk::CommandBuffer& cmdbuf, vk::CommandBuffer& upload_cmdbuf,
                         VkSemaphore signal_semaphore, VkSemaphore wait_semaphore, u64 host_tick);

private:
    VkResult SubmitQueueTimeline(vk::CommandBuffer& cmdbuf, vk::CommandBuffer& upload_cmdbuf,
                                 VkSemaphore signal_semaphore, VkSemaphore wait_semaphore,
                                 u64 host_tick);
    VkResult SubmitQueueFence(vk::CommandBuffer& cmdbuf, vk::CommandBuffer& upload_cmdbuf,
                              VkSemaphore signal_semaphore, VkSemaphore wait_semaphore,
                              u64 host_tick);

    void WaitThread(std::stop_token token);

    vk::Fence GetFreeFence();

private:
    const Device& device;             ///< Device.
    vk::Semaphore semaphore;          ///< Timeline semaphore.
    /// On their own cache lines: the GPU thread reads current_tick several times a draw, while
    /// threads refreshing gpu_tick would otherwise make each of those reads miss.
    alignas(64) std::atomic<u64> gpu_tick{0};     ///< Current known GPU tick.
    alignas(64) std::atomic<u64> current_tick{1}; ///< Current logical tick.
    struct TickJump {
        std::atomic<u64> from{};
        std::atomic<u64> to{};
        std::atomic<u64> ns{};
    };
    std::array<TickJump, 16> tick_jumps{};
    std::atomic<u32> tick_jump_next{0};
    void NoteTickJump(u64 from, u64 to);
    std::atomic<u64> queue_submitted_tick{0};      ///< Newest tick vkQueueSubmit took.
    alignas(64) std::mutex wait_mutex;
    std::mutex free_mutex;
    std::condition_variable_any wait_cv;
    std::queue<Waitable> wait_queue;  ///< Queue for the fences to be waited on by the wait thread.
    std::deque<vk::Fence> free_queue; ///< Holds available fences for submission.
    std::jthread debug_thread;        ///< Debug thread to workaround validation layer bugs.
    std::jthread wait_thread;         ///< Helper thread that waits for submitted fences.
    /// DUFOLIUM_GPU_GAP_METER=1 (log only): waits for each tick on the timeline semaphore to time
    /// the GPU's idle gaps before submissions (GapMeterNoteSubmit).
    std::jthread gap_thread;
    void GapMeterThread(std::stop_token token);
    void GapMeterNoteSubmit(u64 previous_tick);
};

} // namespace Vulkan
