// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <vector>

#include "common/alignment.h"
#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class Scheduler;

class DescriptorBufferRing final {
    static constexpr size_t FRAMES_IN_FLIGHT = 8;
    static constexpr VkDeviceSize TILER_FRAME_SIZE = 2 * 1024 * 1024;
    static constexpr VkDeviceSize DESKTOP_FRAME_SIZE = 4 * 1024 * 1024;
    /// DUFOLIUM_TEST_NO_MID_DRAW_SUBMIT: the most spare chunks made when frames run out.
    static constexpr size_t MAX_SPARE_CHUNKS = 24;
    static constexpr size_t NO_CHUNK = ~size_t{0};
    static constexpr u8 SPARE_FREE = 0xFF;

public:
    explicit DescriptorBufferRing(const Device& device_, MemoryAllocator& memory_allocator);
    ~DescriptorBufferRing();

    struct Allocation {
        u8* host{};
        VkDeviceSize offset{};
        u32 chunk{};
        u64 generation{};
    };

    [[nodiscard]] u64 CurrentGeneration() const noexcept {
        return generation;
    }

    /// Buffers were destroyed inside a frame: no pipeline may reuse descriptors it wrote before
    /// (they are matched by handle, and a new buffer can get a destroyed one's handle). The same
    /// step Allocate takes when the ring runs out mid-frame.
    void InvalidateReuse() noexcept {
        ++generation;
    }

    void TouchFrame(Scheduler& scheduler);

    [[nodiscard]] bool CanAllocate(VkDeviceSize size) const noexcept {
        return Common::AlignUp(size, alignment) <= chunk_capacity;
    }

    void TickFrame();

    [[nodiscard]] Allocation Allocate(Scheduler& scheduler, VkDeviceSize size);

    [[nodiscard]] VkDescriptorBufferBindingInfoEXT BindingInfo(u32 chunk) const noexcept;

    [[nodiscard]] bool IsValid() const noexcept {
        return !chunks.empty();
    }

private:
    /// DUFOLIUM_TEST_NO_MID_DRAW_SUBMIT=1: the frame that ran out continues in a spare chunk
    /// that no unfinished work uses (made when none is free). False when none could be had.
    [[nodiscard]] bool TakeSpareChunk();

    const Device& device;
    MemoryAllocator& memory_allocator;
    bool no_mid_draw_submit{};
    VkDeviceSize chunk_size{};
    size_t base_chunks{};
    /// The frame slot that uses each spare chunk, or SPARE_FREE. Freed when the slot is reused,
    /// after the wait for its last tick.
    std::array<u8, MAX_SPARE_CHUNKS> spare_owner{};
    size_t spare_count{};
    size_t spare_chunk{NO_CHUNK}; ///< the spare chunk this frame allocates from, if any
    u64 spare_takes{};
    u64 open_tick_waits{};
    std::vector<vk::Buffer> chunks;
    std::vector<VkDeviceAddress> chunk_addresses;
    std::vector<u8*> chunk_hosts;
    VkDeviceSize alignment{1};
    VkDeviceSize chunk_capacity{};
    size_t chunks_per_frame{};
    size_t frame_index{};
    size_t chunk_cursor{};
    VkDeviceSize cursor{};
    u64 generation{1};
    std::array<u64, FRAMES_IN_FLIGHT> frame_ticks{};
    bool frame_reused{};
};

} // namespace Vulkan
