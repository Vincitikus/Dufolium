// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <optional>

#include "common/logging.h"
#include "common/memory_detect.h"

#include "video_core/renderer_vulkan/vk_command_pool.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

constexpr size_t COMMAND_BUFFER_POOL_SIZE = 4;

struct CommandPool::Pool {
    vk::CommandPool handle;
    vk::CommandBuffers cmdbufs;
    std::chrono::steady_clock::time_point last_used{};
};

namespace {

/// DUFOLIUM_TEST_CMDBUF_TRIM_S=<n> (restart; default 30, memory leftovers MMB-1, flat = win; =0
/// turns it off): the pool grew one page
/// of 4 command buffers each time all were in flight (a scene load) and never shrank, and the
/// next free buffer was taken round-robin, so every buffer kept being recorded. Each Turnip
/// command buffer keeps the last command-stream BO of each of its 7 streams through a reset
/// (tu_cs_reset; the reset flags are unused, tu_cmd_buffer.cc), sized by its largest recording.
/// With the switch on, the lowest free buffer is taken, and the last page is destroyed (its
/// command pool with it, which frees those BOs) once the GPU is done with it and it went unused
/// for n s; never under 2 pages. One check a second, on the thread that commits.
u64 TrimSeconds() {
    static const u64 seconds = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_CMDBUF_TRIM_S");
        const u64 s = value != nullptr ? std::strtoull(value, nullptr, 10) : 30;
        LOG_INFO(Render_Vulkan,
                 "Command buffer trim: {} (DUFOLIUM_TEST_CMDBUF_TRIM_S{})",
                 s != 0 ? fmt::format("on, last pages unused for {} s are destroyed", s)
                        : std::string{"off"},
                 value == nullptr ? ", default" : "");
        return s;
    }();
    return seconds;
}

constexpr size_t MinPages = 2;

} // Anonymous namespace

CommandPool::CommandPool(MasterSemaphore& master_semaphore_, const Device& device_)
    : ResourcePool(master_semaphore_, COMMAND_BUFFER_POOL_SIZE), device{device_} {
    SetLowestFirst(TrimSeconds() != 0);
}

CommandPool::~CommandPool() = default;

void CommandPool::Allocate(size_t begin, size_t end) {
    // Command buffers are going to be committed, recorded, executed every single usage cycle.
    // They are also going to be reset when committed.
    Pool& pool = pools.emplace_back();
    pool.handle = device.GetLogical().CreateCommandPool({
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags =
            VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = device.GetGraphicsFamily(),
    });
    pool.cmdbufs = pool.handle.Allocate(COMMAND_BUFFER_POOL_SIZE);
}

VkCommandBuffer CommandPool::Commit() {
    if (TrimSeconds() != 0) [[unlikely]] {
        Trim();
    }
    const size_t index = CommitResource();
    const auto pool_index = index / COMMAND_BUFFER_POOL_SIZE;
    const auto sub_index = index % COMMAND_BUFFER_POOL_SIZE;
    if (TrimSeconds() != 0) [[unlikely]] {
        pools[pool_index].last_used = std::chrono::steady_clock::now();
    }
    return pools[pool_index].cmdbufs[sub_index];
}

void CommandPool::Trim() {
    const auto now = std::chrono::steady_clock::now();
    if (now - last_trim_check < std::chrono::seconds{1}) {
        return;
    }
    last_trim_check = now;
    const auto idle = std::chrono::seconds{TrimSeconds()};
    size_t dropped = 0;
    std::optional<u64> kgsl_before;
    while (pools.size() > MinPages) {
        Pool& last = pools.back();
        const size_t begin = (pools.size() - 1) * COMMAND_BUFFER_POOL_SIZE;
        if (now - last.last_used < idle ||
            !RangeFree(begin, begin + COMMAND_BUFFER_POOL_SIZE)) {
            break;
        }
        if (dropped == 0) {
            kgsl_before = Common::GetProcessKgslBytes();
        }
        pools.pop_back(); // frees the command buffers, then destroys their pool
        DropTail(COMMAND_BUFFER_POOL_SIZE);
        ++dropped;
    }
    if (dropped == 0) {
        return;
    }
    trimmed_pages += dropped;
    const std::optional<u64> kgsl_after = Common::GetProcessKgslBytes();
    const s64 freed = kgsl_before && kgsl_after
                          ? static_cast<s64>(*kgsl_before) - static_cast<s64>(*kgsl_after)
                          : 0;
    trimmed_kgsl += freed;
    if (trim_logs++ < 64 || (trim_logs & (trim_logs - 1)) == 0) {
        LOG_INFO(Render_Vulkan,
                 "Command buffer trim: {} page(s) of {} destroyed, {} pages left; kgsl {} KiB "
                 "freed now, {} pages / {} KiB so far",
                 dropped, COMMAND_BUFFER_POOL_SIZE, pools.size(), freed >> 10, trimmed_pages,
                 trimmed_kgsl >> 10);
    }
}

} // namespace Vulkan
