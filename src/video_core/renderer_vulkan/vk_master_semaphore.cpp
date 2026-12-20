// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include <fmt/format.h>

#include <ranges>
#include "common/hitch_meter.h"
#include "common/nx2_atrace.h"
#include "common/thread.h"
#include "common/logging.h"
#include "common/settings.h"
#include "video_core/nx2.h"
#include "video_core/nx2_crumbs.h"
#include "video_core/nx2_wait_reasons.h"
#include "video_core/query_cache/query_lean.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

constexpr u64 FENCE_RESERVE_SIZE = 8;

namespace {
/// DUFOLIUM_GPU_GAP_METER=1 (log only, default off).
bool GapMeterOn() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_GPU_GAP_METER");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

u64 GapNowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

using VideoCommon::Nx2Crumbs::Phase;
constexpr size_t GapPhases = static_cast<size_t>(Phase::Count) + 1;

struct GapMeter {
    std::atomic<u64> submitted_tick{0}; ///< Newest tick submitted
    std::atomic<u64> done_tick{0};      ///< Newest tick the meter saw complete
    std::atomic<u64> done_ns{0};        ///< When the meter saw it complete
    /// Set when the GPU completed everything submitted: the front's and the back's phases then
    /// (front * GapPhases + back + 1; 0 = not drained).
    std::atomic<u32> drained_key{0};
    // Below: the submitting thread only.
    std::array<u64, GapPhases * GapPhases> gap_ns{};
    std::array<u64, GapPhases * GapPhases> gap_count{};
    u64 submits{};
    u64 idle_submits{};
    std::array<u64, 4> buckets{}; ///< gaps under 0.25 ms, under 1 ms, under 4 ms, longer
    u64 window_start{};
};
GapMeter g_gap;
} // Anonymous namespace

void MasterSemaphore::GapMeterThread(std::stop_token token) {
    u64 next = 1;
    while (!token.stop_requested()) {
        if (next > g_gap.submitted_tick.load(std::memory_order_acquire)) {
            // Nothing in flight: poll briefly for the next submission.
            std::this_thread::sleep_for(std::chrono::microseconds{50});
            continue;
        }
        if (!semaphore.Wait(next, 50'000'000)) {
            continue;
        }
        const u64 now = GapNowNs();
        const u64 reached = (std::max)(next, semaphore.GetCounter());
        g_gap.done_ns.store(now, std::memory_order_relaxed);
        g_gap.done_tick.store(reached, std::memory_order_release);
        if (reached >= g_gap.submitted_tick.load(std::memory_order_acquire)) {
            using VideoCommon::Nx2Crumbs::PhaseOf;
            const u32 front = static_cast<u32>(PhaseOf("GPU"));
            const u32 back = static_cast<u32>(PhaseOf("GPUBack"));
            g_gap.drained_key.store(front * GapPhases + back + 1, std::memory_order_release);
        }
        next = reached + 1;
    }
}

void MasterSemaphore::GapMeterNoteSubmit(u64 previous) {
    const u64 now = GapNowNs();
    GapMeter& meter = g_gap;
    ++meter.submits;
    const u32 key = meter.drained_key.exchange(0, std::memory_order_acq_rel);
    if (key != 0 && meter.done_tick.load(std::memory_order_acquire) >= previous) {
        const u64 done = meter.done_ns.load(std::memory_order_relaxed);
        const u64 gap = now > done ? now - done : 0;
        ++meter.idle_submits;
        meter.gap_ns[key - 1] += gap;
        ++meter.gap_count[key - 1];
        meter.buckets[gap < 250'000 ? 0 : gap < 1'000'000 ? 1 : gap < 4'000'000 ? 2 : 3] += 1;
    }
    if (meter.window_start == 0) {
        meter.window_start = now;
        return;
    }
    if (now - meter.window_start < 10'000'000'000ULL) {
        return;
    }
    const double seconds = static_cast<double>(now - meter.window_start) / 1e9;
    meter.window_start = now;
    u64 total = 0;
    std::vector<std::pair<u64, size_t>> order;
    for (size_t i = 0; i < meter.gap_ns.size(); ++i) {
        total += meter.gap_ns[i];
        if (meter.gap_ns[i] != 0) {
            order.emplace_back(meter.gap_ns[i], i);
        }
    }
    std::ranges::sort(order, std::greater{});
    std::string text;
    for (size_t i = 0; i < (std::min<size_t>)(order.size(), 6); ++i) {
        const size_t index = order[i].second;
        using VideoCommon::Nx2Crumbs::PhaseName;
        text += fmt::format("; front {} / back {}: {:.1f} ms/s ({:.0f}/s)",
                            PhaseName(static_cast<Phase>(index / GapPhases)),
                            PhaseName(static_cast<Phase>(index % GapPhases)),
                            static_cast<double>(order[i].first) / seconds / 1e6,
                            static_cast<double>(meter.gap_count[index]) / seconds);
    }
    LOG_INFO(Render_Vulkan,
             "GPU gap meter (DUFOLIUM_GPU_GAP_METER): {:.0f} submits/s, {:.0f}/s found the GPU "
             "idle, idle before them {:.1f} ms/s (gaps under 0.25 ms {}, under 1 ms {}, under 4 ms "
             "{}, longer {}; an upper bound: present submissions are not counted as work); by what "
             "the front and the back were doing when the GPU ran out{}",
             static_cast<double>(meter.submits) / seconds,
             static_cast<double>(meter.idle_submits) / seconds,
             static_cast<double>(total) / seconds / 1e6, meter.buckets[0], meter.buckets[1],
             meter.buckets[2], meter.buckets[3], text);
    meter.gap_ns.fill(0);
    meter.gap_count.fill(0);
    meter.buckets.fill(0);
    meter.submits = meter.idle_submits = 0;
}

MasterSemaphore::MasterSemaphore(const Device& device_) : device(device_) {
    if (!device.HasTimelineSemaphore()) {
        static constexpr VkFenceCreateInfo fence_ci{
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .pNext = nullptr, .flags = 0};
        free_queue.resize(FENCE_RESERVE_SIZE);
        std::ranges::generate(free_queue,
                              [&] { return device.GetLogical().CreateFence(fence_ci); });
        wait_thread = std::jthread([this](std::stop_token token) { WaitThread(token); });
        if (GapMeterOn()) {
            LOG_INFO(Render_Vulkan, "GPU gap meter on (DUFOLIUM_GPU_GAP_METER=1, fence path)");
        }
        return;
    }

    static constexpr VkSemaphoreTypeCreateInfo semaphore_type_ci{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .pNext = nullptr,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0,
    };
    static constexpr VkSemaphoreCreateInfo semaphore_ci{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &semaphore_type_ci,
        .flags = 0,
    };
    semaphore = device.GetLogical().CreateSemaphore(semaphore_ci);
    if (GapMeterOn()) {
        LOG_INFO(Render_Vulkan, "GPU gap meter on (DUFOLIUM_GPU_GAP_METER=1)");
        gap_thread = std::jthread([this](std::stop_token token) { GapMeterThread(token); });
    }

    if (!Settings::values.renderer_debug) {
        return;
    }
    // Validation layers have a bug where they fail to track resource usage when using timeline
    // semaphores and synchronizing with GetSemaphoreCounterValue. To workaround this issue, have
    // a separate thread waiting for each timeline semaphore value.
    debug_thread = std::jthread([this](std::stop_token stop_token) {
        u64 counter = 0;
        while (!stop_token.stop_requested()) {
            if (semaphore.Wait(counter, 10'000'000)) {
                ++counter;
            }
        }
    });
}

MasterSemaphore::~MasterSemaphore() = default;

void MasterSemaphore::Refresh() {
    if (!semaphore) {
        // If we don't support timeline semaphores, there's nothing to refresh
        return;
    }

    u64 this_tick{};
    u64 counter{};
    do {
        this_tick = gpu_tick.load(std::memory_order_acquire);
        counter = semaphore.GetCounter();
        // DUFOLIUM_PERF_QUERY_LEAN: unchanged, no store, which
        // would take the cache line from the threads reading it.
        if (counter < this_tick || (counter == this_tick && VideoCommon::QueryLean())) {
            return;
        }
    } while (!gpu_tick.compare_exchange_weak(this_tick, counter, std::memory_order_release,
                                             std::memory_order_relaxed));
    if (counter > this_tick && HangWatchEnabled()) {
        NoteTickJump(this_tick, counter);
    }
    if (Tegra::g_nx2_event_wake && counter > this_tick) {
        Tegra::Nx2PendingWake::Get().OnGpuTick(counter); // PERF-5
    }
}

void MasterSemaphore::NoteTickJump(u64 from, u64 to) {
    const u64 now = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
    TickJump& jump = tick_jumps[tick_jump_next.fetch_add(1, std::memory_order_relaxed) %
                                tick_jumps.size()];
    jump.ns.store(0, std::memory_order_relaxed);
    jump.from.store(from, std::memory_order_relaxed);
    jump.to.store(to, std::memory_order_relaxed);
    jump.ns.store(now, std::memory_order_release);
}

std::string MasterSemaphore::DescribeTickJumps() const {
    const u64 now = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
    const u32 next = tick_jump_next.load(std::memory_order_relaxed);
    std::string text;
    for (u32 i = 1; i <= tick_jumps.size() && i <= next; ++i) {
        const TickJump& jump = tick_jumps[(next - i) % tick_jumps.size()];
        const u64 ns = jump.ns.load(std::memory_order_acquire);
        if (ns == 0) {
            continue;
        }
        text += fmt::format("{}{}->{} {} ms ago", text.empty() ? "" : ", ",
                            jump.from.load(std::memory_order_relaxed),
                            jump.to.load(std::memory_order_relaxed),
                            now > ns ? (now - ns) / 1'000'000 : 0);
    }
    return text;
}

bool MasterSemaphore::HangWatchEnabled() {
    static const bool enabled = std::getenv("DUFOLIUM_HANG_WATCH") != nullptr;
    return enabled;
}

void MasterSemaphore::Wait(u64 tick) {
    const Common::HitchMeter::ScopedSpan span{Common::HitchMeter::Span::FenceWait};
    if (!semaphore) {
        // Fast check: already reached the requested tick?
        if (gpu_tick.load(std::memory_order_acquire) >= tick) {
            return;
        }

        u64 last_tick = gpu_tick.load(std::memory_order_relaxed);
        while (gpu_tick.load(std::memory_order_acquire) < tick) {
            gpu_tick.wait(last_tick, std::memory_order_acquire);
            last_tick = gpu_tick.load(std::memory_order_relaxed);
        }
        return;
    }

    // No need to wait if the GPU is ahead of the tick
    if (IsFree(tick)) {
        return;
    }

    // Update the GPU tick and try again
    Refresh();

    if (IsFree(tick)) {
        return;
    }

    // If none of the above is hit, fallback to a regular wait
    VideoCommon::Nx2WaitReasons::Scope waited{VideoCommon::Nx2WaitReasons::Reason::FenceWait};
    try {
        if (HangWatchEnabled()) {
            constexpr u64 interval_ns = 3'000'000'000ULL;
            for (u64 waited_s = 3; !semaphore.Wait(tick, interval_ns); waited_s += 3) {
                Refresh();
                if (on_stall && waited_s <= 30) {
                    on_stall(tick, KnownGpuTick(), CurrentTick(), waited_s);
                }
            }
        }
        while (!semaphore.Wait(tick)) {
        }
    } catch (const vk::Exception& exception) {
        // The throw ends the process; say why first (a device loss reached nothing else here).
        LOG_CRITICAL(Render_Vulkan, "Waiting for GPU tick {} failed: {}", tick, exception.what());
        throw;
    }

    Refresh();
}

bool MasterSemaphore::WaitFor(u64 tick, u64 timeout_ns) {
    if (IsFree(tick)) {
        return true;
    }
    Refresh();
    if (IsFree(tick)) {
        return true;
    }
    const Common::HitchMeter::ScopedSpan span{Common::HitchMeter::Span::FenceWait};
    VideoCommon::Nx2WaitReasons::Scope waited{VideoCommon::Nx2WaitReasons::Reason::FenceWait};
    if (!semaphore) {
        // Fence per submission (the Odins' Turnip default): the fence wait thread raises
        // gpu_tick, and an atomic wait has no timeout, so poll it every 100 us until the deadline.
        // Before, this returned at once here (O1 STC-1: 1186 waits of 0.0 ms, all cut).
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::nanoseconds{timeout_ns};
        while (gpu_tick.load(std::memory_order_acquire) < tick) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds{100});
        }
        return true;
    }
    bool reached = false;
    try {
        reached = semaphore.Wait(tick, timeout_ns);
    } catch (const vk::Exception& exception) {
        LOG_CRITICAL(Render_Vulkan, "Waiting for GPU tick {} failed: {}", tick, exception.what());
        throw;
    }
    Refresh();
    return reached || IsFree(tick);
}

VkResult MasterSemaphore::SubmitQueue(vk::CommandBuffer& cmdbuf, vk::CommandBuffer& upload_cmdbuf,
                                      VkSemaphore signal_semaphore, VkSemaphore wait_semaphore,
                                      u64 host_tick) {
    // DUFOLIUM_GPU_GAP_METER: the tick counts as submitted before vkQueueSubmit, so the meter
    // can't take the GPU for drained while this submission is on its way.
    const bool gap_meter = GapMeterOn();
    const u64 gap_previous =
        gap_meter ? g_gap.submitted_tick.exchange(host_tick, std::memory_order_acq_rel) : 0;
    const VkResult result =
        semaphore ? SubmitQueueTimeline(cmdbuf, upload_cmdbuf, signal_semaphore, wait_semaphore,
                                        host_tick)
                  : SubmitQueueFence(cmdbuf, upload_cmdbuf, signal_semaphore, wait_semaphore,
                                     host_tick);
    if (result == VK_SUCCESS) {
        if (gap_meter) [[unlikely]] {
            GapMeterNoteSubmit(gap_previous);
        }
        // Descriptor payload frame guard (UpdateDescriptorQueue::TickFrame)
        queue_submitted_tick.store(host_tick, std::memory_order_release);
    }
    return result;
}

static constexpr VkPipelineStageFlags wait_stage_mask = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;

VkResult MasterSemaphore::SubmitQueueTimeline(vk::CommandBuffer& cmdbuf,
                                              vk::CommandBuffer& upload_cmdbuf,
                                              VkSemaphore signal_semaphore,
                                              VkSemaphore wait_semaphore, u64 host_tick) {
    const VkSemaphore timeline_semaphore = *semaphore;

    if (device.HasSynchronization2()) {
        const std::array<VkCommandBufferSubmitInfo, 2> cmdbuffer_infos{{
            {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                .pNext = nullptr,
                .commandBuffer = *upload_cmdbuf,
                .deviceMask = 0,
            },
            {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                .pNext = nullptr,
                .commandBuffer = *cmdbuf,
                .deviceMask = 0,
            },
        }};

        std::array<VkSemaphoreSubmitInfo, 2> signal_infos{{
            {
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                .pNext = nullptr,
                .semaphore = timeline_semaphore,
                .value = host_tick,
                .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .deviceIndex = 0,
            },
            {},
        }};
        u32 num_signal_semaphores = 1;
        if (signal_semaphore) {
            signal_infos[1] = VkSemaphoreSubmitInfo{
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                .pNext = nullptr,
                .semaphore = signal_semaphore,
                .value = 0,
                .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .deviceIndex = 0,
            };
            num_signal_semaphores = 2;
        }

        const u32 num_wait_semaphores = wait_semaphore ? 1 : 0;
        const VkSemaphoreSubmitInfo wait_info{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .semaphore = wait_semaphore,
            .value = 0,
            .stageMask = static_cast<VkPipelineStageFlags2>(wait_stage_mask),
            .deviceIndex = 0,
        };

        const VkSubmitInfo2 submit_info2{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .pNext = nullptr,
            .flags = 0,
            .waitSemaphoreInfoCount = num_wait_semaphores,
            .pWaitSemaphoreInfos = num_wait_semaphores ? &wait_info : nullptr,
            .commandBufferInfoCount = static_cast<u32>(cmdbuffer_infos.size()),
            .pCommandBufferInfos = cmdbuffer_infos.data(),
            .signalSemaphoreInfoCount = num_signal_semaphores,
            .pSignalSemaphoreInfos = signal_infos.data(),
        };
        const auto result = [&] {
            Common::Nx2ATrace::Scope trace{"QueueSubmit"};
            return device.GetGraphicsQueue().Submit2(submit_info2);
        }();
        VideoCommon::Nx2WaitReasons::NoteQueueSubmit(); // log only
        return result;
    }

    const u32 num_signal_semaphores = signal_semaphore ? 2 : 1;
    const std::array signal_values{host_tick, u64(0)};
    const std::array signal_semaphores{timeline_semaphore, signal_semaphore};

    const std::array cmdbuffers{*upload_cmdbuf, *cmdbuf};

    const u32 num_wait_semaphores = wait_semaphore ? 1 : 0;
    // Pointers must be null when the count is zero (best-practices)
    const VkSemaphore* p_wait_sems =
        (num_wait_semaphores > 0) ? &wait_semaphore : nullptr;
    const VkPipelineStageFlags* p_wait_masks =
        (num_wait_semaphores > 0) ? &wait_stage_mask : nullptr;
    const VkSemaphore* p_signal_sems =
        (num_signal_semaphores > 0) ? signal_semaphores.data() : nullptr;
    const u64 wait_zero = 0; // dummy for binary wait
    const VkTimelineSemaphoreSubmitInfo timeline_si{
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .pNext = nullptr,
        .waitSemaphoreValueCount = num_wait_semaphores,
        .pWaitSemaphoreValues    = num_wait_semaphores ? &wait_zero : nullptr,
        .signalSemaphoreValueCount = num_signal_semaphores,
        .pSignalSemaphoreValues = signal_values.data(),
    };
    const VkSubmitInfo submit_info{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = &timeline_si,
        .waitSemaphoreCount = num_wait_semaphores,
        .pWaitSemaphores = p_wait_sems,
        .pWaitDstStageMask = p_wait_masks,
        .commandBufferCount = static_cast<u32>(cmdbuffers.size()),
        .pCommandBuffers = cmdbuffers.data(),
        .signalSemaphoreCount = num_signal_semaphores,
        .pSignalSemaphores = p_signal_sems,
    };

    const auto result = [&] {
        Common::Nx2ATrace::Scope trace{"QueueSubmit"};
        return device.GetGraphicsQueue().Submit(submit_info);
    }();
    VideoCommon::Nx2WaitReasons::NoteQueueSubmit(); // log only
    return result;
}

VkResult MasterSemaphore::SubmitQueueFence(vk::CommandBuffer& cmdbuf,
                                           vk::CommandBuffer& upload_cmdbuf,
                                           VkSemaphore signal_semaphore, VkSemaphore wait_semaphore,
                                           u64 host_tick) {
    if (device.HasSynchronization2()) {
        const std::array<VkCommandBufferSubmitInfo, 2> cmdbuffer_infos{{
            {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                .pNext = nullptr,
                .commandBuffer = *upload_cmdbuf,
                .deviceMask = 0,
            },
            {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                .pNext = nullptr,
                .commandBuffer = *cmdbuf,
                .deviceMask = 0,
            },
        }};

        const u32 num_signal_semaphores = signal_semaphore ? 1 : 0;
        const VkSemaphoreSubmitInfo signal_info{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .semaphore = signal_semaphore,
            .value = 0,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .deviceIndex = 0,
        };

        const u32 num_wait_semaphores = wait_semaphore ? 1 : 0;
        const VkSemaphoreSubmitInfo wait_info{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .semaphore = wait_semaphore,
            .value = 0,
            .stageMask = static_cast<VkPipelineStageFlags2>(wait_stage_mask),
            .deviceIndex = 0,
        };

        const VkSubmitInfo2 submit_info2{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .pNext = nullptr,
            .flags = 0,
            .waitSemaphoreInfoCount = num_wait_semaphores,
            .pWaitSemaphoreInfos = num_wait_semaphores ? &wait_info : nullptr,
            .commandBufferInfoCount = static_cast<u32>(cmdbuffer_infos.size()),
            .pCommandBufferInfos = cmdbuffer_infos.data(),
            .signalSemaphoreInfoCount = num_signal_semaphores,
            .pSignalSemaphoreInfos = num_signal_semaphores ? &signal_info : nullptr,
        };

        auto fence = GetFreeFence();
        auto result = [&] {
            Common::Nx2ATrace::Scope trace{"QueueSubmit"};
            return device.GetGraphicsQueue().Submit2(submit_info2, *fence);
        }();
        VideoCommon::Nx2WaitReasons::NoteQueueSubmit(); // log only

        if (result == VK_SUCCESS) {
            std::scoped_lock lock{wait_mutex};
            wait_queue.emplace(host_tick, std::move(fence));
            wait_cv.notify_one();
        }

        return result;
    }

    const u32 num_signal_semaphores = signal_semaphore ? 1 : 0;
    const u32 num_wait_semaphores = wait_semaphore ? 1 : 0;

    const VkSemaphore* p_wait_sems =
            (num_wait_semaphores > 0) ? &wait_semaphore : nullptr;
    const VkPipelineStageFlags* p_wait_masks =
        (num_wait_semaphores > 0) ? &wait_stage_mask : nullptr;
    const VkSemaphore* p_signal_sems =
        (num_signal_semaphores > 0) ? &signal_semaphore : nullptr;
    const std::array cmdbuffers{*upload_cmdbuf, *cmdbuf};

    const VkSubmitInfo submit_info{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = nullptr,
        .waitSemaphoreCount = num_wait_semaphores,
        .pWaitSemaphores = p_wait_sems,
        .pWaitDstStageMask = p_wait_masks,
        .commandBufferCount = static_cast<u32>(cmdbuffers.size()),
        .pCommandBuffers = cmdbuffers.data(),
        .signalSemaphoreCount = num_signal_semaphores,
        .pSignalSemaphores = p_signal_sems,
    };

    auto fence = GetFreeFence();
    auto result = [&] {
        Common::Nx2ATrace::Scope trace{"QueueSubmit"};
        return device.GetGraphicsQueue().Submit(submit_info, *fence);
    }();
    VideoCommon::Nx2WaitReasons::NoteQueueSubmit(); // log only

    if (result == VK_SUCCESS) {
        std::scoped_lock lock{wait_mutex};
        wait_queue.emplace(host_tick, std::move(fence));
        wait_cv.notify_one();
    }

    return result;
}

void MasterSemaphore::WaitThread(std::stop_token token) {
    Common::LogTestNiceThread("the fence wait thread (no timeline semaphores)");
    while (!token.stop_requested()) {
        u64 host_tick;
        vk::Fence fence;
        {
            std::unique_lock lock{wait_mutex};
            wait_cv.wait(lock, token, [this] { return !wait_queue.empty(); });
            if (token.stop_requested()) {
                return;
            }
            std::tie(host_tick, fence) = std::move(wait_queue.front());
            wait_queue.pop();
        }

        {
            Common::Nx2ATrace::Scope trace{"FenceThreadWait"}; // DUFOLIUM_ATRACE_WAITS
            fence.Wait();
        }
        if (GapMeterOn()) [[unlikely]] {
            // DUFOLIUM_GPU_GAP_METER on the fence path: this thread sees each completion.
            g_gap.done_ns.store(GapNowNs(), std::memory_order_relaxed);
            g_gap.done_tick.store(host_tick, std::memory_order_release);
            if (host_tick >= g_gap.submitted_tick.load(std::memory_order_acquire)) {
                using VideoCommon::Nx2Crumbs::PhaseOf;
                const u32 front = static_cast<u32>(PhaseOf("GPU"));
                const u32 back = static_cast<u32>(PhaseOf("GPUBack"));
                g_gap.drained_key.store(front * GapPhases + back + 1, std::memory_order_release);
            }
        }
        fence.Reset();

        {
            std::scoped_lock lock{free_mutex};
            free_queue.push_front(std::move(fence));
            const u64 previous_tick = gpu_tick.exchange(host_tick, std::memory_order_release);
            if (host_tick > previous_tick && HangWatchEnabled()) {
                NoteTickJump(previous_tick, host_tick);
            }
        }
        gpu_tick.notify_one();
        if (Tegra::g_nx2_event_wake) {
            Tegra::Nx2PendingWake::Get().OnGpuTick(host_tick); // PERF-5
        }
    }
}

vk::Fence MasterSemaphore::GetFreeFence() {
    std::scoped_lock lock{free_mutex};
    if (free_queue.empty()) {
        static constexpr VkFenceCreateInfo fence_ci{
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .pNext = nullptr, .flags = 0};
        return device.GetLogical().CreateFence(fence_ci);
    }

    auto fence = std::move(free_queue.back());
    free_queue.pop_back();
    return fence;
}

} // namespace Vulkan
