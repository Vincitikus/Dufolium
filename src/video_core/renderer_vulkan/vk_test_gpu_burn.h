// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// DUFOLIUM_TEST_BURN_GPU_US=<us> (test switch, restart, default 0 = off): once a frame, a compute
// dispatch of fixed GPU cost on the graphics queue, in line with the frame's own work (execution
// barriers before and after, so it neither overlaps nor is overlapped). Its workgroup count is
// adjusted every frame from timestamp queries so the dispatch takes about <us> of GPU time. With
// the CPU-side test burns this gives the GPU's slope: frame time added per GPU ms injected.
// A 10 s line reports the injected GPU ms/s, frames/s, and how many render passes the burn had
// to end (it is recorded at the frame tick, where none is open as a rule).

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>

#include "common/common_types.h"
#include "common/frame_trace_switch.h"
#include "common/logging.h"
#include "video_core/host_shaders/vulkan_turbo_mode_comp_spv.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::TestGpuBurn {

[[nodiscard]] inline u32 TargetUs() {
    static const u32 us = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_BURN_GPU_US");
        return value != nullptr ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 0U;
    }();
    return us;
}

class Burner {
public:
    Burner(const Device& device_, MemoryAllocator& allocator, Scheduler& scheduler_)
        : device{device_}, scheduler{scheduler_} {
        const auto physical = device.GetPhysical();
        timestamp_bits =
            physical.GetQueueFamilyProperties()[device.GetGraphicsFamily()].timestampValidBits;
        timestamp_period = physical.GetProperties().limits.timestampPeriod;
        if (timestamp_bits == 0 || timestamp_bits > 64 || timestamp_period <= 0.0f) {
            LOG_WARNING(Render_Vulkan, "DUFOLIUM_TEST_BURN_GPU_US: no timestamps; burn off");
            return;
        }
        try {
            const vk::Device& dev = device.GetLogical();
            buffer = allocator.CreateBuffer(
                VkBufferCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .size = BufferBytes,
                    .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    .queueFamilyIndexCount = 0,
                    .pQueueFamilyIndices = nullptr,
                },
                MemoryUsage::DeviceLocal);
            const VkDescriptorSetLayoutBinding binding{
                .binding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .pImmutableSamplers = nullptr,
            };
            set_layout = dev.CreateDescriptorSetLayout({
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .bindingCount = 1,
                .pBindings = &binding,
            });
            layout = dev.CreatePipelineLayout({
                .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .setLayoutCount = 1,
                .pSetLayouts = set_layout.address(),
                .pushConstantRangeCount = 0,
                .pPushConstantRanges = nullptr,
            });
            module = dev.CreateShaderModule({
                .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .codeSize = sizeof(VULKAN_TURBO_MODE_COMP_SPV),
                .pCode = VULKAN_TURBO_MODE_COMP_SPV,
            });
            pipeline = dev.CreateComputePipeline(
                {
                    .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .stage{
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        .pNext = nullptr,
                        .flags = 0,
                        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                        .module = *module,
                        .pName = "main",
                        .pSpecializationInfo = nullptr,
                    },
                    .layout = *layout,
                    .basePipelineHandle = VK_NULL_HANDLE,
                    .basePipelineIndex = 0,
                },
                VK_NULL_HANDLE);
            const VkDescriptorPoolSize pool_size{
                .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = 1,
            };
            pool = dev.CreateDescriptorPool({
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .maxSets = 1,
                .poolSizeCount = 1,
                .pPoolSizes = &pool_size,
            });
            sets = pool.Allocate({
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .pNext = nullptr,
                .descriptorPool = *pool,
                .descriptorSetCount = 1,
                .pSetLayouts = set_layout.address(),
            });
            const VkDescriptorBufferInfo buffer_info{
                .buffer = *buffer,
                .offset = 0,
                .range = BufferBytes,
            };
            const VkWriteDescriptorSet write{
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .pNext = nullptr,
                .dstSet = sets[0],
                .dstBinding = 0,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .pImageInfo = nullptr,
                .pBufferInfo = &buffer_info,
                .pTexelBufferView = nullptr,
            };
            dev.UpdateDescriptorSets(write, {});
            query_pool = dev.CreateQueryPool({
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .queryType = VK_QUERY_TYPE_TIMESTAMP,
                .queryCount = Slots * 2,
                .pipelineStatistics = 0,
            });
            ready = true;
            LOG_INFO(Render_Vulkan, "DUFOLIUM_TEST_BURN_GPU_US={}: GPU burn once a frame",
                     TargetUs());
        } catch (const vk::Exception& error) {
            LOG_WARNING(Render_Vulkan, "DUFOLIUM_TEST_BURN_GPU_US: setup failed: {}; burn off",
                        error.what());
        }
    }

    /// Once a frame, on the recording thread.
    void Tick() {
        if (!ready) {
            return;
        }
        Collect();
        if ((next + 1) % Slots == oldest) {
            ++skipped; // every slot still in flight
            return;
        }
        if (scheduler.IsRenderPassActive()) {
            ++passes_ended;
        }
        scheduler.RequestOutsideRenderPassOperationContext();
        const u32 slot = next;
        next = (next + 1) % Slots;
        slot_ticks[slot] = scheduler.CurrentTick();
        slot_groups[slot] = groups;
        scheduler.Record([this, slot, groups = groups](vk::CommandBuffer cmdbuf) {
            cmdbuf.ResetQueryPool(*query_pool, slot * 2, 2);
            // In line: nothing before overlaps the burn, nothing after starts before it ends.
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, *query_pool, slot * 2);
            cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline);
            const VkDescriptorSet set = sets[0];
            cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *layout, 0, set, {});
            cmdbuf.Dispatch(groups, 1, 1);
            cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *query_pool,
                                  slot * 2 + 1);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        });
        ++burns;
        Report();
    }

private:
    static constexpr u32 Slots = 16;
    static constexpr VkDeviceSize BufferBytes = 1u << 20;
    static constexpr u32 MaxGroups = 1u << 20;

    void Collect() {
        while (oldest != next && scheduler.IsFree(slot_ticks[oldest] + 1)) {
            struct Result {
                u64 timestamp;
                u64 available;
            };
            std::array<Result, 2> results{};
            const VkResult result = device.GetLogical().GetQueryResults(
                *query_pool, oldest * 2, 2, sizeof(results), results.data(), sizeof(Result),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
            if (result == VK_NOT_READY ||
                (result == VK_SUCCESS && (results[0].available == 0 || results[1].available == 0))) {
                break;
            }
            if (result == VK_SUCCESS) {
                const u64 ticks = Common::FrameTraceSwitch::TimestampDelta(
                    results[0].timestamp, results[1].timestamp, timestamp_bits);
                const double us = static_cast<double>(ticks) * timestamp_period / 1e3;
                measured_us += us;
                ++measured;
                // Steer the workgroup count toward the target, at most 2x a step.
                if (us > 1.0) {
                    const double scale =
                        std::clamp(static_cast<double>(TargetUs()) / us, 0.5, 2.0);
                    groups = std::clamp<u32>(
                        static_cast<u32>(static_cast<double>(slot_groups[oldest]) * scale), 1,
                        MaxGroups);
                } else {
                    groups = std::min(groups * 2, MaxGroups);
                }
            }
            oldest = (oldest + 1) % Slots;
        }
    }

    void Report() {
        const auto now = std::chrono::steady_clock::now();
        if (window == std::chrono::steady_clock::time_point{}) {
            window = now;
            return;
        }
        const double seconds = std::chrono::duration<double>(now - window).count();
        if (seconds < 10.0) {
            return;
        }
        window = now;
        LOG_INFO(Render_Vulkan,
                 "Test GPU burn (DUFOLIUM_TEST_BURN_GPU_US={}): {:.1f} burns/s, measured {:.0f} us "
                 "each = {:.1f} GPU ms/s injected, {} workgroups now; {} render passes ended by "
                 "it, {} frames skipped (slots in flight)",
                 TargetUs(), static_cast<double>(burns) / seconds,
                 measured != 0 ? measured_us / static_cast<double>(measured) : 0.0,
                 measured_us / seconds / 1e3, groups, passes_ended, skipped);
        burns = measured = passes_ended = skipped = 0;
        measured_us = 0.0;
    }

    const Device& device;
    Scheduler& scheduler;
    bool ready{};
    u32 timestamp_bits{};
    float timestamp_period{};
    vk::Buffer buffer;
    vk::DescriptorSetLayout set_layout;
    vk::PipelineLayout layout;
    vk::ShaderModule module;
    vk::Pipeline pipeline;
    vk::DescriptorPool pool;
    vk::DescriptorSets sets;
    vk::QueryPool query_pool;
    std::array<u64, Slots> slot_ticks{};
    std::array<u32, Slots> slot_groups{};
    u32 oldest{};
    u32 next{};
    u32 groups{256};
    u64 burns{};
    u64 measured{};
    double measured_us{};
    u64 passes_ended{};
    u64 skipped{};
    std::chrono::steady_clock::time_point window{};
};

} // namespace Vulkan::TestGpuBurn
