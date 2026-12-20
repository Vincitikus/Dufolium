// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdlib>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging.h"
#include "video_core/renderer_vulkan/vk_descriptor_buffer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {

DescriptorBufferRing::DescriptorBufferRing(const Device& device_,
                                           MemoryAllocator& memory_allocator_)
    : device{device_}, memory_allocator{memory_allocator_} {
    spare_owner.fill(SPARE_FREE);
    if (!device.IsExtDescriptorBufferSupported() || !device.IsBufferDeviceAddressSupported()) {
        return;
    }
    const VkPhysicalDeviceDescriptorBufferPropertiesEXT& props{device.DescriptorBufferProperties()};
    alignment = std::max<VkDeviceSize>(props.descriptorBufferOffsetAlignment, 1);

    const VkDeviceSize max_bound{(std::min)({props.maxSamplerDescriptorBufferRange,
                                             props.maxResourceDescriptorBufferRange,
                                             props.samplerDescriptorBufferAddressSpaceSize,
                                             props.resourceDescriptorBufferAddressSpaceSize,
                                             props.descriptorBufferAddressSpaceSize})};
    const VkDeviceSize frame_size{device.IsTiler() ? TILER_FRAME_SIZE : DESKTOP_FRAME_SIZE};
    chunk_size = Common::AlignDown((std::min)(frame_size, max_bound), alignment);
    if (chunk_size <= alignment) {
        LOG_DEBUG(Render_Vulkan, "Descriptor buffer binding limit of {} is unusable, disabling",
                  max_bound);
        return;
    }
    chunk_capacity = chunk_size - alignment;
    chunks_per_frame = static_cast<size_t>(frame_size / chunk_size);

    const VkBufferCreateInfo buffer_ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = chunk_size,
        .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                 VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    const size_t total_chunks{chunks_per_frame * FRAMES_IN_FLIGHT};
    base_chunks = total_chunks;
    // DUFOLIUM_TEST_NO_MID_DRAW_SUBMIT=1 (a test, restart; off by default): a frame that uses up
    // its chunks continues in a spare chunk instead of waiting for the GPU, which submits in the
    // middle of a draw's setup. The room is reserved here because the worker thread reads the
    // addresses (BindingInfo) while this thread adds a chunk: the storage must never move.
    {
        const char* const value = std::getenv("DUFOLIUM_TEST_NO_MID_DRAW_SUBMIT");
        no_mid_draw_submit = value != nullptr && value[0] == '1' && value[1] == '\0';
    }
    const size_t reserved_chunks{total_chunks + (no_mid_draw_submit ? MAX_SPARE_CHUNKS : 0)};
    chunks.reserve(reserved_chunks);
    chunk_addresses.reserve(reserved_chunks);
    chunk_hosts.reserve(reserved_chunks);
    for (size_t index = 0; index < total_chunks; ++index) {
        vk::Buffer buffer{memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::Upload)};
        if (!buffer.IsHostVisible()) {
            LOG_DEBUG(Render_Vulkan, "Descriptor buffer is not host visible, disabling");
            chunks.clear();
            return;
        }
        if (!buffer.IsHostCoherent()) {
            LOG_DEBUG(Render_Vulkan, "Descriptor buffer is not host coherent, disabling");
            chunks.clear();
            return;
        }
        if (device.HasDebuggingToolAttached()) {
            buffer.SetObjectNameEXT("Descriptor buffer");
        }
        const VkDeviceAddress raw_address{device.GetLogical().GetBufferDeviceAddress(*buffer)};
        const VkDeviceAddress address{Common::AlignUp(raw_address, alignment)};
        chunk_addresses.push_back(address);
        chunk_hosts.push_back(buffer.Mapped().data() + (address - raw_address));
        chunks.push_back(std::move(buffer));
    }
    if (no_mid_draw_submit) {
        LOG_INFO(Render_Vulkan,
                 "Descriptor buffer ring: a frame that runs out continues in a spare chunk "
                 "instead of waiting for the GPU, up to {} chunks of {} KiB "
                 "(DUFOLIUM_TEST_NO_MID_DRAW_SUBMIT=1, a test)",
                 MAX_SPARE_CHUNKS, chunk_size >> 10);
    }
}

bool DescriptorBufferRing::TakeSpareChunk() {
    const auto taken = [this](size_t spare) {
        spare_owner[spare] = static_cast<u8>(frame_index);
        spare_chunk = base_chunks + spare;
        if (++spare_takes; (spare_takes & (spare_takes - 1)) == 0) {
            LOG_INFO(Render_Vulkan,
                     "Descriptor buffer ring ran out in a frame and continued in a spare chunk "
                     "instead of waiting for the GPU: {} times so far, {} spare chunks of {} KiB",
                     spare_takes, spare_count, chunk_size >> 10);
        }
        return true;
    };
    for (size_t spare = 0; spare < spare_count; ++spare) {
        if (spare_owner[spare] == SPARE_FREE) {
            return taken(spare);
        }
    }
    if (spare_count >= MAX_SPARE_CHUNKS) {
        return false;
    }
    const VkBufferCreateInfo buffer_ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = chunk_size,
        .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                 VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    try {
        vk::Buffer buffer{memory_allocator.CreateBuffer(buffer_ci, MemoryUsage::Upload)};
        if (!buffer.IsHostVisible() || !buffer.IsHostCoherent()) {
            return false;
        }
        const VkDeviceAddress raw_address{device.GetLogical().GetBufferDeviceAddress(*buffer)};
        const VkDeviceAddress address{Common::AlignUp(raw_address, alignment)};
        chunk_addresses.push_back(address);
        chunk_hosts.push_back(buffer.Mapped().data() + (address - raw_address));
        chunks.push_back(std::move(buffer));
    } catch (const vk::Exception&) {
        return false;
    }
    return taken(spare_count++);
}

DescriptorBufferRing::~DescriptorBufferRing() = default;

void DescriptorBufferRing::TickFrame() {
    if (++frame_index >= FRAMES_IN_FLIGHT) {
        frame_index = 0;
    }
    chunk_cursor = 0;
    spare_chunk = NO_CHUNK;
    cursor = 0;
    ++generation;
    frame_reused = true;
}

void DescriptorBufferRing::TouchFrame(Scheduler& scheduler) {
    frame_ticks[frame_index] = scheduler.CurrentTick();
}

DescriptorBufferRing::Allocation DescriptorBufferRing::Allocate(Scheduler& scheduler,
                                                                VkDeviceSize size) {
    ASSERT(!chunks.empty());
    if (!CanAllocate(size)) {
        LOG_DEBUG(Render_Vulkan, "Descriptor set of {} bytes exceeds chunk capacity {}", size,
                  chunk_capacity);
        return Allocation{};
    }
    const VkDeviceSize needed{Common::AlignUp(size, alignment)};
    if (frame_reused) {
        frame_reused = false;
        if (no_mid_draw_submit && frame_ticks[frame_index] != 0 &&
            frame_ticks[frame_index] >= scheduler.CurrentTick()) [[unlikely]] {
            // Log only: this wait submits too (no submission since this frame slot's last use).
            if (++open_tick_waits; (open_tick_waits & (open_tick_waits - 1)) == 0) {
                LOG_INFO(Render_Vulkan,
                         "Descriptor buffer ring: a frame's first set waited on the open "
                         "submission, which submits it: {} times so far",
                         open_tick_waits);
            }
        }
        scheduler.Wait(frame_ticks[frame_index]);
        // The GPU is done with this frame slot's last use: its spare chunks are free again.
        for (size_t spare = 0; spare < spare_count; ++spare) {
            if (spare_owner[spare] == frame_index) {
                spare_owner[spare] = SPARE_FREE;
            }
        }
    }
    if (cursor + needed > chunk_capacity) {
        if (spare_chunk == NO_CHUNK && chunk_cursor + 1 < chunks_per_frame) {
            ++chunk_cursor;
        } else if (no_mid_draw_submit && TakeSpareChunk()) {
            // Continues in a chunk no unfinished work uses: nothing is overwritten, so the
            // sets written so far stay valid (no new generation).
        } else {
            LOG_DEBUG(Render_Vulkan, "Descriptor buffer frame exhausted, stalling on the GPU");
            // Log only: a stall voids a descriptor-path lap. Logged on the 1st, 2nd, 4th... stall.
            static u64 stalls{};
            if (++stalls; (stalls & (stalls - 1)) == 0) {
                LOG_INFO(Render_Vulkan,
                         "Descriptor buffer ring ran out in a frame and waited for the GPU: {} "
                         "times so far (must be 0 in a lap)",
                         stalls);
            }
            scheduler.Finish();
            chunk_cursor = 0;
            ++generation;
            // Everything recorded so far has run: every spare chunk is free.
            spare_chunk = NO_CHUNK;
            spare_owner.fill(SPARE_FREE);
        }
        cursor = 0;
    }
    const size_t chunk{spare_chunk != NO_CHUNK ? spare_chunk
                                               : frame_index * chunks_per_frame + chunk_cursor};
    const VkDeviceSize offset{cursor};
    cursor += needed;
    frame_ticks[frame_index] = scheduler.CurrentTick();
    return Allocation{
        .host = chunk_hosts[chunk] + offset,
        .offset = offset,
        .chunk = static_cast<u32>(chunk),
        .generation = generation,
    };
}

VkDescriptorBufferBindingInfoEXT DescriptorBufferRing::BindingInfo(u32 chunk) const noexcept {
    return VkDescriptorBufferBindingInfoEXT{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
        .pNext = nullptr,
        .address = chunk_addresses[chunk],
        .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                 VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT,
    };
}

} // namespace Vulkan
