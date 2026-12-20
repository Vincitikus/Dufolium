// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/memory_holders_meter.h"
#include "video_core/vulkan_common/vk_enum_string_helper.h"
#include "video_core/vulkan_common/allocator_use_meter.h"
#include "video_core/vulkan_common/vma.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::vk {

namespace {
struct Nx2BarrierKeyHash {
    size_t operator()(const Nx2BarrierKey& key) const noexcept {
        u64 hash = reinterpret_cast<uintptr_t>(key.file) * 0x9e3779b97f4a7c15ULL;
        for (const u64 value :
             {u64{key.line}, u64{key.in_pass}, u64{key.since}, u64{key.kinds}, u64{key.dropped},
              u64{key.src_stage}, u64{key.dst_stage}, u64{key.src_access}, u64{key.dst_access}}) {
            hash = (hash ^ value) * 0x100000001b3ULL;
        }
        return static_cast<size_t>(hash);
    }
};

/// What a command buffer recorded, for the barrier profile and the merge (PERF-18).
struct Nx2CmdState {
    VkCommandBuffer handle{};
    bool in_pass{};
    u8 since{}; ///< bit 0 draws, bit 1 transfers, bit 2 other work since the last barrier
    // The last barrier recorded, when memory only.
    bool have_last{};
    VkPipelineStageFlags last_src{};
    VkPipelineStageFlags last_dst{};
    VkAccessFlags last_src_access{};
    VkAccessFlags last_dst_access{};
    // A barrier that made every earlier write visible to transfers was recorded, and since then
    // only transfers and barriers (pre_dst/pre_dst_access: what it made them visible to).
    bool pre_valid{};
    VkPipelineStageFlags pre_dst{};
    VkAccessFlags pre_dst_access{};
    // A transfer ran since the last barrier that orders transfers after transfers.
    bool uncovered{};
};

std::mutex nx2_barrier_mutex;
std::unordered_map<Nx2BarrierKey, u64, Nx2BarrierKeyHash> nx2_barriers;
std::mutex nx2_state_mutex;
std::array<Nx2CmdState, 16> nx2_states{};
size_t nx2_state_next{};

/// The state of `handle`; a handle not seen yet (or evicted) starts from nothing known.
Nx2CmdState& Nx2StateOf(VkCommandBuffer handle) {
    for (Nx2CmdState& state : nx2_states) {
        if (state.handle == handle) {
            return state;
        }
    }
    Nx2CmdState& state = nx2_states[nx2_state_next++ % nx2_states.size()];
    state = Nx2CmdState{.handle = handle};
    return state;
}

constexpr VkAccessFlags Nx2WriteAccess =
    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
    VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT |
    VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT | VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;

[[nodiscard]] bool Nx2CoversStages(VkPipelineStageFlags have, VkPipelineStageFlags want) {
    return (have & VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) != 0 || (want & ~have) == 0;
}
[[nodiscard]] bool Nx2CoversAccess(VkAccessFlags have, VkAccessFlags want) {
    if ((have & VK_ACCESS_MEMORY_WRITE_BIT) != 0) {
        have |= Nx2WriteAccess;
    }
    if ((have & VK_ACCESS_MEMORY_READ_BIT) != 0) {
        have |= ~Nx2WriteAccess;
    }
    return (want & ~have) == 0;
}

constexpr VkPipelineStageFlags Nx2AllWorkStages = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                                  VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr VkAccessFlags Nx2TransferAccess =
    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
} // Anonymous namespace

void Nx2TrackBegin(VkCommandBuffer handle) noexcept {
    std::scoped_lock lock{nx2_state_mutex};
    Nx2StateOf(handle) = Nx2CmdState{.handle = handle};
}

void Nx2TrackCmd(Nx2Cmd cmd, VkCommandBuffer handle) noexcept {
    const Nx2CmdClass kind = Nx2ClassOf(cmd);
    if (kind == Nx2CmdClass::State) {
        return;
    }
    std::scoped_lock lock{nx2_state_mutex};
    Nx2CmdState& state = Nx2StateOf(handle);
    if (cmd == Nx2Cmd::BeginRenderPass) {
        state.in_pass = true;
    } else if (cmd == Nx2Cmd::EndRenderPass) {
        state.in_pass = false;
    }
    state.have_last = false;
    switch (kind) {
    case Nx2CmdClass::Draw:
        state.since |= 1;
        state.pre_valid = false;
        break;
    case Nx2CmdClass::Transfer:
        state.since |= 2;
        state.uncovered = true;
        break;
    default:
        state.since |= 4;
        state.pre_valid = false;
        break;
    }
}

bool Nx2FilterBarrier(VkCommandBuffer handle, const char* file, u32 line,
                      VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                      VkAccessFlags src_access, VkAccessFlags dst_access, u8 kinds) noexcept {
    bool keep = true;
    Nx2BarrierKey key{
        .file = file,
        .line = line,
        .kinds = kinds,
        .src_stage = src_stage,
        .dst_stage = dst_stage,
        .src_access = src_access,
        .dst_access = dst_access,
    };
    {
        std::scoped_lock lock{nx2_state_mutex};
        Nx2CmdState& state = Nx2StateOf(handle);
        key.in_pass = state.in_pass;
        key.since = state.since;
        const bool memory_only = kinds == 1;
        if (g_nx2_barrier_merge && memory_only && !state.in_pass) {
            // 1. The last barrier, with no work in between, already does all of this one.
            const bool repeat = state.have_last && Nx2CoversStages(state.last_src, src_stage) &&
                                Nx2CoversStages(state.last_dst, dst_stage) &&
                                Nx2CoversAccess(state.last_src_access, src_access) &&
                                Nx2CoversAccess(state.last_dst_access, dst_access);
            // 2. A barrier before transfers, when an earlier one made every write visible to
            // transfers and only transfers ran since, each ordered by a transfer barrier.
            const bool for_transfers = Nx2CoversStages(VK_PIPELINE_STAGE_TRANSFER_BIT, dst_stage) &&
                                       (dst_stage & VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) == 0;
            const bool after_pre = for_transfers && state.pre_valid && !state.uncovered &&
                                   Nx2CoversStages(state.pre_dst, dst_stage) &&
                                   Nx2CoversAccess(state.pre_dst_access, dst_access);
            keep = !repeat && !after_pre;
        }
        key.dropped = !keep;
        if (keep) {
            state.since = 0;
            if (memory_only) {
                state.have_last = true;
                state.last_src = src_stage;
                state.last_dst = dst_stage;
                state.last_src_access = src_access;
                state.last_dst_access = dst_access;
                // Orders earlier transfers before later ones.
                if (Nx2CoversStages(src_stage, VK_PIPELINE_STAGE_TRANSFER_BIT) &&
                    Nx2CoversStages(dst_stage, VK_PIPELINE_STAGE_TRANSFER_BIT) &&
                    Nx2CoversAccess(src_access, VK_ACCESS_TRANSFER_WRITE_BIT) &&
                    Nx2CoversAccess(dst_access, Nx2TransferAccess)) {
                    state.uncovered = false;
                }
                // Makes every earlier write visible to transfers.
                if (Nx2CoversStages(src_stage, Nx2AllWorkStages) &&
                    (src_access & VK_ACCESS_MEMORY_WRITE_BIT) != 0 &&
                    Nx2CoversStages(dst_stage, VK_PIPELINE_STAGE_TRANSFER_BIT) &&
                    Nx2CoversAccess(dst_access, Nx2TransferAccess) && !state.uncovered) {
                    state.pre_valid = true;
                    state.pre_dst = dst_stage;
                    state.pre_dst_access = dst_access;
                }
            } else {
                // Buffer and image barriers (layout transitions): nothing assumed past them.
                state.have_last = false;
                state.pre_valid = false;
            }
        }
    }
    if (g_nx2_count_cmds) {
        std::scoped_lock lock{nx2_barrier_mutex};
        ++nx2_barriers[key];
    }
    return keep;
}
std::vector<std::pair<Nx2BarrierKey, u64>> Nx2TakeBarriers() {
    std::scoped_lock lock{nx2_barrier_mutex};
    std::vector<std::pair<Nx2BarrierKey, u64>> result(nx2_barriers.begin(), nx2_barriers.end());
    nx2_barriers.clear();
    return result;
}

namespace {

template <typename Func>
void SortPhysicalDevices(std::vector<VkPhysicalDevice>& devices, const InstanceDispatch& dld,
                         Func&& func) {
    // Calling GetProperties calls Vulkan more than needed. But they are supposed to be cheap
    // functions.
    std::stable_sort(devices.begin(), devices.end(),
                     [&dld, &func](VkPhysicalDevice lhs, VkPhysicalDevice rhs) {
                         return func(vk::PhysicalDevice(lhs, dld).GetProperties(),
                                     vk::PhysicalDevice(rhs, dld).GetProperties());
                     });
}

void SortPhysicalDevicesPerVendor(std::vector<VkPhysicalDevice>& devices,
                                  const InstanceDispatch& dld,
                                  std::initializer_list<u32> vendor_ids) {
    for (auto it = vendor_ids.end(); it != vendor_ids.begin();) {
        --it;
        SortPhysicalDevices(devices, dld, [id = *it](const auto& lhs, const auto& rhs) {
            return lhs.vendorID == id && rhs.vendorID != id;
        });
    }
}

bool IsMicrosoftDozen(const char* device_name) {
    return std::strstr(device_name, "Microsoft") != nullptr;
}

void SortPhysicalDevices(std::vector<VkPhysicalDevice>& devices, const InstanceDispatch& dld) {
    // Sort by name, this will set a base and make GPUs with higher numbers appear first
    // (e.g. GTX 1650 will intentionally be listed before a GTX 1080).
    SortPhysicalDevices(devices, dld, [](const auto& lhs, const auto& rhs) {
        return std::string_view{lhs.deviceName} > std::string_view{rhs.deviceName};
    });
    // Prefer discrete over non-discrete
    SortPhysicalDevices(devices, dld, [](const auto& lhs, const auto& rhs) {
        return lhs.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
               rhs.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    });
    // Prefer Nvidia over AMD, AMD over Intel, Intel over the rest.
    SortPhysicalDevicesPerVendor(devices, dld, {0x10DE, 0x1002, 0x8086});
    // Demote Microsoft's Dozen devices to the bottom.
    SortPhysicalDevices(
        devices, dld,
        [](const VkPhysicalDeviceProperties& lhs, const VkPhysicalDeviceProperties& rhs) {
            return IsMicrosoftDozen(rhs.deviceName) && !IsMicrosoftDozen(lhs.deviceName);
        });
}

template <typename T>
bool Proc(T& result, const InstanceDispatch& dld, const char* proc_name,
          VkInstance instance = nullptr) noexcept {
    result = reinterpret_cast<T>(dld.vkGetInstanceProcAddr(instance, proc_name));
    return result != nullptr;
}

template <typename T>
void Proc(T& result, const DeviceDispatch& dld, const char* proc_name, VkDevice device) noexcept {
    result = reinterpret_cast<T>(dld.vkGetDeviceProcAddr(device, proc_name));
}

void Load(VkDevice device, DeviceDispatch& dld) noexcept {
#define X(name) Proc(dld.name, dld, #name, device)
    X(vkAcquireNextImageKHR);
    X(vkAllocateCommandBuffers);
    X(vkAllocateDescriptorSets);
    X(vkAllocateMemory);
    X(vkBeginCommandBuffer);
    X(vkBindBufferMemory);
    X(vkBindImageMemory);
    X(vkCmdBeginConditionalRenderingEXT);
    X(vkCmdBeginQuery);
    X(vkCmdBeginRenderPass);
    X(vkCmdBeginTransformFeedbackEXT);
    X(vkCmdBeginDebugUtilsLabelEXT);
    X(vkCmdBindDescriptorSets);
    X(vkCmdBindIndexBuffer);
    X(vkCmdBindPipeline);
    X(vkCmdBindTransformFeedbackBuffersEXT);
    X(vkCmdBindVertexBuffers);
    X(vkCmdBlitImage);
    X(vkCmdClearAttachments);
    X(vkCmdClearColorImage);
    X(vkCmdCopyBuffer);
    X(vkCmdCopyBufferToImage);
    X(vkCmdCopyImage);
    X(vkCmdCopyImageToBuffer);
    X(vkCmdCopyQueryPoolResults);
    X(vkCmdDispatch);
    X(vkCmdDispatchIndirect);
    X(vkCmdDraw);
    X(vkCmdDrawIndexed);
    X(vkCmdDrawIndirect);
    X(vkCmdDrawIndexedIndirect);
    X(vkCmdDrawIndirectCount);
    X(vkCmdDrawIndexedIndirectCount);
    X(vkCmdDrawIndirectByteCountEXT);
    X(vkCmdDrawMeshTasksEXT);
    X(vkCmdEndConditionalRenderingEXT);
    X(vkCmdEndQuery);
    X(vkCmdEndRenderPass);
    X(vkCmdEndTransformFeedbackEXT);
    X(vkCmdEndDebugUtilsLabelEXT);
    X(vkCmdFillBuffer);
    X(vkCmdPipelineBarrier);
    X(vkCmdPipelineBarrier2);
    X(vkCmdPushConstants);
    X(vkCmdPushDescriptorSetWithTemplateKHR);
    X(vkCmdSetBlendConstants);
    X(vkCmdSetDepthBias);
    X(vkCmdSetDepthBias2EXT);
    X(vkCmdSetDepthBounds);
    X(vkCmdSetEvent);
    X(vkCmdSetScissor);
    X(vkCmdSetStencilCompareMask);
    X(vkCmdSetStencilReference);
    X(vkCmdSetStencilWriteMask);
    X(vkCmdSetViewport);
    X(vkCmdWaitEvents);
    X(vkCmdBindVertexBuffers2EXT);
    X(vkCmdSetCullModeEXT);
    X(vkCmdSetDepthBoundsTestEnableEXT);
    X(vkCmdSetDepthCompareOpEXT);
    X(vkCmdSetDepthTestEnableEXT);
    X(vkCmdSetDepthWriteEnableEXT);
    X(vkCmdSetPrimitiveRestartEnableEXT);
    X(vkCmdSetRasterizerDiscardEnableEXT);
    X(vkCmdSetAlphaToCoverageEnableEXT);
    X(vkCmdSetAlphaToOneEnableEXT);
    X(vkCmdSetConservativeRasterizationModeEXT);
    X(vkCmdSetLineRasterizationModeEXT);
    X(vkCmdSetLineStippleEnableEXT);
    X(vkCmdSetDepthBiasEnableEXT);
    X(vkCmdSetLogicOpEnableEXT);
    X(vkCmdSetDepthClampEnableEXT);
    X(vkCmdSetFrontFaceEXT);
    X(vkCmdSetLogicOpEXT);
    X(vkCmdSetPatchControlPointsEXT);
    X(vkCmdSetLineWidth);
    X(vkCmdSetPrimitiveTopologyEXT);
    X(vkCmdSetStencilOpEXT);
    X(vkCmdSetStencilTestEnableEXT);
    X(vkCmdSetVertexInputEXT);
    X(vkCmdSetColorWriteMaskEXT);
    X(vkCmdSetColorWriteEnableEXT);
    X(vkCmdSetColorBlendEnableEXT);
    X(vkCmdSetColorBlendEquationEXT);
    X(vkCmdResetQueryPool);
    X(vkCmdWriteTimestamp);
    X(vkCmdResolveImage);
    X(vkCreateBuffer);
    X(vkCreateBufferView);
    X(vkCreateCommandPool);
    X(vkCreateComputePipelines);
    X(vkCreateDescriptorPool);
    X(vkCreateDescriptorSetLayout);
    X(vkCreateDescriptorUpdateTemplate);
    X(vkCreateEvent);
    X(vkCreateFence);
    X(vkCreateFramebuffer);
    X(vkCreateGraphicsPipelines);
    X(vkCreateImage);
    X(vkCreateImageView);
    X(vkCreatePipelineCache);
    X(vkCreatePipelineLayout);
    X(vkCreateQueryPool);
    X(vkCreateRenderPass);
    X(vkCreateRenderPass2);
    X(vkCreateSampler);
    X(vkCreateSemaphore);
    X(vkCreateShaderModule);
    X(vkCreateSwapchainKHR);
    X(vkDestroyBuffer);
    X(vkDestroyBufferView);
    X(vkDestroyCommandPool);
    X(vkDestroyDescriptorPool);
    X(vkDestroyDescriptorSetLayout);
    X(vkDestroyDescriptorUpdateTemplate);
    X(vkDestroyEvent);
    X(vkDestroyFence);
    X(vkDestroyFramebuffer);
    X(vkDestroyImage);
    X(vkDestroyImageView);
    X(vkDestroyPipeline);
    X(vkDestroyPipelineCache);
    X(vkDestroyPipelineLayout);
    X(vkDestroyQueryPool);
    X(vkDestroyRenderPass);
    X(vkDestroySampler);
    X(vkDestroySemaphore);
    X(vkDestroyShaderModule);
    X(vkDestroySwapchainKHR);
    X(vkDeviceWaitIdle);
    X(vkEndCommandBuffer);
    X(vkFreeCommandBuffers);
    X(vkFreeDescriptorSets);
    X(vkFreeMemory);
    X(vkGetBufferMemoryRequirements2);
    X(vkGetDeviceQueue);
    X(vkGetEventStatus);
    X(vkGetFenceStatus);
    X(vkGetImageMemoryRequirements);
    X(vkGetImageSparseMemoryRequirements);
    X(vkGetPipelineCacheData);
    X(vkMergePipelineCaches);
    X(vkGetMemoryFdKHR);
    X(vkGetMemoryFdPropertiesKHR);
    X(vkGetQueryPoolResults);
    X(vkGetDeviceFaultInfoEXT);
    X(vkGetPipelineExecutablePropertiesKHR);
    X(vkGetPipelineExecutableStatisticsKHR);
    X(vkGetPipelineExecutableInternalRepresentationsKHR);
    X(vkGetSemaphoreCounterValue);
    X(vkMapMemory);
    X(vkQueueBindSparse);
    X(vkQueueSubmit);
    X(vkQueueSubmit2);
    X(vkResetFences);
    X(vkResetQueryPool);
    X(vkSetDebugUtilsObjectNameEXT);
    X(vkSetDebugUtilsObjectTagEXT);
    X(vkUnmapMemory);
    X(vkUpdateDescriptorSetWithTemplate);
    X(vkUpdateDescriptorSets);
    X(vkGetBufferDeviceAddress);
    X(vkGetDescriptorSetLayoutSizeEXT);
    X(vkGetDescriptorSetLayoutBindingOffsetEXT);
    X(vkGetDescriptorEXT);
    X(vkCmdBindDescriptorBuffersEXT);
    X(vkCmdSetDescriptorBufferOffsetsEXT);
    X(vkWaitForFences);
    X(vkWaitSemaphores);

    // Support for timeline semaphores is mandatory in Vulkan 1.2
    if (!dld.vkGetSemaphoreCounterValue) {
        Proc(dld.vkGetSemaphoreCounterValue, dld, "vkGetSemaphoreCounterValueKHR", device);
        Proc(dld.vkWaitSemaphores, dld, "vkWaitSemaphoresKHR", device);
    }

    // Support for host query reset is mandatory in Vulkan 1.2
    if (!dld.vkResetQueryPool) {
        Proc(dld.vkResetQueryPool, dld, "vkResetQueryPoolEXT", device);
    }

    // Support for draw indirect with count is optional in Vulkan 1.2
    if (!dld.vkCmdDrawIndirectCount) {
        Proc(dld.vkCmdDrawIndirectCount, dld, "vkCmdDrawIndirectCountKHR", device);
        Proc(dld.vkCmdDrawIndexedIndirectCount, dld, "vkCmdDrawIndexedIndirectCountKHR", device);
    }

    // Synchronization2 is core in Vulkan 1.3, otherwise requires VK_KHR_synchronization2
    if (!dld.vkCmdPipelineBarrier2) {
        Proc(dld.vkCmdPipelineBarrier2, dld, "vkCmdPipelineBarrier2KHR", device);
    }
    if (!dld.vkQueueSubmit2) {
        Proc(dld.vkQueueSubmit2, dld, "vkQueueSubmit2KHR", device);
    }

    if (!dld.vkCreateRenderPass2) {
        Proc(dld.vkCreateRenderPass2, dld, "vkCreateRenderPass2KHR", device);
    }
#undef X
}

template <typename T>
void SetObjectName(const DeviceDispatch* dld, VkDevice device, T handle, VkObjectType type,
                   const char* name) {
    const VkDebugUtilsObjectNameInfoEXT name_info{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
        .pNext = nullptr,
        .objectType = type,
        .objectHandle = reinterpret_cast<u64>(handle),
        .pObjectName = name,
    };
    if (dld->vkSetDebugUtilsObjectNameEXT) {
        Check(dld->vkSetDebugUtilsObjectNameEXT(device, &name_info));
    }
}

} // Anonymous namespace

bool Load(InstanceDispatch& dld) noexcept {
#define X(name) Proc(dld.name, dld, #name)
    return X(vkCreateInstance) && X(vkEnumerateInstanceExtensionProperties) &&
           X(vkEnumerateInstanceLayerProperties);
#undef X
}

bool Load(VkInstance instance, InstanceDispatch& dld) noexcept {
#define X(name) Proc(dld.name, dld, #name, instance)
    // These functions may fail to load depending on the enabled extensions.
    // Don't return a failure on these.
    X(vkCreateDebugUtilsMessengerEXT);
    X(vkCreateDebugReportCallbackEXT);
    X(vkDestroyDebugUtilsMessengerEXT);
    X(vkDestroyDebugReportCallbackEXT);
    X(vkDestroySurfaceKHR);
    X(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);
    X(vkGetPhysicalDeviceFeatures2);
    X(vkGetPhysicalDeviceFormatProperties2);
    X(vkGetPhysicalDeviceSparseImageFormatProperties);
    X(vkGetPhysicalDeviceProperties2);
    X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR);
    X(vkGetPhysicalDeviceSurfaceFormatsKHR);
    X(vkGetPhysicalDeviceSurfacePresentModesKHR);
    X(vkGetPhysicalDeviceSurfaceSupportKHR);
    X(vkGetPhysicalDeviceToolProperties);
    X(vkGetPhysicalDeviceExternalBufferProperties);
    X(vkGetSwapchainImagesKHR);
    X(vkQueuePresentKHR);

    return X(vkCreateDevice) && X(vkDestroyDevice) && X(vkDestroyDevice) &&
           X(vkEnumerateDeviceExtensionProperties) && X(vkEnumeratePhysicalDevices) &&
           X(vkGetDeviceProcAddr) && X(vkGetPhysicalDeviceFormatProperties) &&
           X(vkGetPhysicalDeviceMemoryProperties) && X(vkGetPhysicalDeviceMemoryProperties2) &&
           X(vkGetPhysicalDeviceProperties) && X(vkGetPhysicalDeviceQueueFamilyProperties);
#undef X
}

const char* Exception::what() const noexcept {
    return string_VkResult(result);
}

void Destroy(VkInstance instance, const InstanceDispatch& dld) noexcept {
    dld.vkDestroyInstance(instance, nullptr);
}

void Destroy(VkDevice device, const InstanceDispatch& dld) noexcept {
    dld.vkDestroyDevice(device, nullptr);
}

void Destroy(VkDevice device, VkBuffer handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroyBuffer(device, handle, nullptr);
}

namespace {

struct PoolCount {
    u64 allocated{};
    u64 capacity{};
};

struct ObjectCensus {
    std::atomic<u64> pipelines{};
    std::atomic<u64> shader_modules{};
    std::atomic<u64> descriptor_sets_freed{};
    std::mutex mutex;
    std::unordered_map<VkCommandPool, PoolCount> command_pools;
    std::unordered_map<VkDescriptorPool, PoolCount> descriptor_pools;
    std::unordered_map<VkQueryPool, PoolCount> query_pools;
};

ObjectCensus& Census() {
    static ObjectCensus census;
    return census;
}

template <typename Pool>
void CensusAdd(std::unordered_map<Pool, PoolCount>& pools, Pool pool, u64 allocated,
               u64 capacity) {
    std::scoped_lock lock{Census().mutex};
    PoolCount& count = pools[pool];
    count.allocated += allocated;
    count.capacity += capacity;
}

template <typename Pool>
void CensusRemove(std::unordered_map<Pool, PoolCount>& pools, Pool pool) {
    std::scoped_lock lock{Census().mutex};
    pools.erase(pool);
}

template <typename Pool>
PoolCount CensusSum(const std::unordered_map<Pool, PoolCount>& pools) {
    PoolCount sum;
    for (const auto& [pool, count] : pools) {
        sum.allocated += count.allocated;
        sum.capacity += count.capacity;
    }
    return sum;
}

struct KgslCostSlot {
    std::atomic<u64> creates{};
    std::atomic<u64> objects{};
    std::atomic<u64> grown{};
    std::atomic<u64> shrunk{};
    std::atomic<u64> nonzero{};
    std::atomic<u64> max_grown{};
    std::atomic<u64> skipped{};
};
std::array<KgslCostSlot, static_cast<size_t>(KgslObjectClass::Count)> kgsl_costs{};

std::array<std::atomic<u64>, static_cast<size_t>(KgslObjectClass::Count)> kgsl_overlapped{};
constexpr std::array<const char*, static_cast<size_t>(KgslObjectClass::Count)> KgslClassNames{
    "graphics pipeline", "pipeline library", "compute pipeline", "descriptor pool",
    "command pool", "command buffer allocation", "query pool", "shader module", "submit",
    "recording", "event", "fence", "semaphore", "sampler", "image view", "buffer view",
    "framebuffer", "render pass", "pipeline layout", "set layout", "pipeline cache",
    "swapchain", "pipeline destroy", "shader module destroy", "descriptor pool destroy",
    "command pool destroy",
};
static_assert(KgslClassNames.back() != nullptr, "a name for every Q13 class");
struct KgslCallContext {
    const char* kind{};
    u64 hash{};
    bool uses_local_memory{};
};
thread_local KgslCallContext kgsl_call_context{};
std::atomic<u32> kgsl_large_rises_logged{};
/// Bumped when a measured call begins or ends (recording windows excepted, so the two command
/// buffers a thread records at once don't void each other).
std::atomic<u64> kgsl_epoch{};

/// Q6: reads the process kgsl total and the app's census allocations around `create`, with the
/// memory holders meter on; otherwise just calls it.
template <typename Create>
void MeasureKgsl(KgslObjectClass object_class, u64 objects, Create&& create) {
    if (!Common::MemoryHoldersMeter::Enabled()) [[likely]] {
        create();
        return;
    }
    const KgslProbe probe = KgslProbeBegin();
    create();
    KgslProbeEnd(object_class, objects, probe);
}

} // Anonymous namespace

KgslProbe KgslProbeBegin(bool bump_epoch) {
    if (!Common::MemoryHoldersMeter::Enabled()) [[likely]] {
        return {};
    }
    KgslProbe probe;
    probe.epoch = bump_epoch ? kgsl_epoch.fetch_add(1, std::memory_order_relaxed) + 1
                             : kgsl_epoch.load(std::memory_order_relaxed);
    probe.app = ReadAllocationCensusBytes();
    probe.kgsl = Common::GetProcessKgslBytes();
    return probe;
}

void SetKgslCallContext(const char* kind, u64 hash, bool uses_local_memory) {
    kgsl_call_context = KgslCallContext{kind, hash, uses_local_memory};
}

void KgslProbeEnd(KgslObjectClass object_class, u64 objects, const KgslProbe& probe,
                  bool bump_epoch) {
    const KgslCallContext context = std::exchange(kgsl_call_context, KgslCallContext{});
    if (!probe.kgsl) {
        return;
    }
    const std::optional<u64> after = Common::GetProcessKgslBytes();
    const u64 app_after = ReadAllocationCensusBytes();
    const u64 epoch_after = bump_epoch ? kgsl_epoch.fetch_add(1, std::memory_order_relaxed)
                                       : kgsl_epoch.load(std::memory_order_relaxed);
    KgslCostSlot& slot = kgsl_costs[static_cast<size_t>(object_class)];
    if (!after) {
        return;
    }
    if (probe.app != app_after) {
        slot.skipped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // Q13 classes only: another measured call began or ended inside this window. Q6 classes
    // keep their earlier rule, so their numbers stay comparable with earlier laps.
    if (object_class >= KgslObjectClass::Submit && epoch_after != probe.epoch) {
        kgsl_overlapped[static_cast<size_t>(object_class)].fetch_add(1,
                                                                     std::memory_order_relaxed);
        return;
    }
    slot.creates.fetch_add(1, std::memory_order_relaxed);
    slot.objects.fetch_add(objects, std::memory_order_relaxed);
    if (*after > *probe.kgsl) {
        const u64 grown = *after - *probe.kgsl;
        if (grown >= (u64{16} << 20) &&
            kgsl_large_rises_logged.fetch_add(1, std::memory_order_relaxed) < 16) {
            LOG_INFO(Render_Vulkan,
                     "Memory holders Q13: one {} call raised kgsl by {} MiB ({} {:016x}, local "
                     "memory {})",
                     KgslClassNames[static_cast<size_t>(object_class)], grown >> 20,
                     context.kind != nullptr ? context.kind : "no context", context.hash,
                     context.uses_local_memory ? "used" : "unused");
        }
        slot.grown.fetch_add(grown, std::memory_order_relaxed);
        slot.nonzero.fetch_add(1, std::memory_order_relaxed);
        u64 max = slot.max_grown.load(std::memory_order_relaxed);
        while (grown > max &&
               !slot.max_grown.compare_exchange_weak(max, grown, std::memory_order_relaxed)) {
        }
    } else if (*after < *probe.kgsl) {
        slot.shrunk.fetch_add(*probe.kgsl - *after, std::memory_order_relaxed);
        slot.nonzero.fetch_add(1, std::memory_order_relaxed);
    }
}

namespace {
/// Command buffers this thread has begun and not ended; the window is first Begin to last End.
thread_local u32 recording_depth{};
thread_local KgslProbe recording_probe{};
} // Anonymous namespace

void KgslRecordingBegin() {
    if (recording_depth++ == 0) {
        recording_probe = KgslProbeBegin(false);
    }
}

void KgslRecordingEnd() {
    if (recording_depth == 0) {
        return;
    }
    if (--recording_depth == 0) {
        KgslProbeEnd(KgslObjectClass::Recording, 1, recording_probe, false);
    }
}

std::array<u64, static_cast<size_t>(KgslObjectClass::Count)> ReadKgslOverlapped() {
    std::array<u64, static_cast<size_t>(KgslObjectClass::Count)> overlapped{};
    for (size_t i = 0; i < overlapped.size(); ++i) {
        overlapped[i] = kgsl_overlapped[i].load(std::memory_order_relaxed);
    }
    return overlapped;
}

std::array<KgslObjectCost, static_cast<size_t>(KgslObjectClass::Count)> ReadKgslObjectCosts() {
    std::array<KgslObjectCost, static_cast<size_t>(KgslObjectClass::Count)> costs{};
    for (size_t i = 0; i < costs.size(); ++i) {
        const KgslCostSlot& slot = kgsl_costs[i];
        costs[i] = KgslObjectCost{
            .creates = slot.creates.load(std::memory_order_relaxed),
            .objects = slot.objects.load(std::memory_order_relaxed),
            .grown = slot.grown.load(std::memory_order_relaxed),
            .shrunk = slot.shrunk.load(std::memory_order_relaxed),
            .nonzero = slot.nonzero.load(std::memory_order_relaxed),
            .max_grown = slot.max_grown.load(std::memory_order_relaxed),
            .skipped = slot.skipped.load(std::memory_order_relaxed),
        };
    }
    return costs;
}

ObjectCensusTotals ReadObjectCensusTotals() {
    ObjectCensus& census = Census();
    ObjectCensusTotals totals{
        .pipelines = census.pipelines.load(std::memory_order_relaxed),
        .shader_modules = census.shader_modules.load(std::memory_order_relaxed),
        .descriptor_sets_freed = census.descriptor_sets_freed.load(std::memory_order_relaxed),
    };
    std::scoped_lock lock{census.mutex};
    const PoolCount command = CensusSum(census.command_pools);
    const PoolCount descriptor = CensusSum(census.descriptor_pools);
    const PoolCount query = CensusSum(census.query_pools);
    totals.command_pools = census.command_pools.size();
    totals.command_buffers = command.allocated;
    totals.descriptor_pools = census.descriptor_pools.size();
    totals.descriptor_sets = descriptor.allocated;
    totals.descriptor_set_capacity = descriptor.capacity;
    totals.query_pools = census.query_pools.size();
    totals.queries = query.capacity;
    return totals;
}

void Destroy(VkDevice device, VkBufferView handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroyBufferView(device, handle, nullptr);
}

void Destroy(VkDevice device, VkCommandPool handle, const DeviceDispatch& dld) noexcept {
    CensusRemove(Census().command_pools, handle);
    MeasureKgsl(KgslObjectClass::CommandPoolDestroy, 1,
                [&] { dld.vkDestroyCommandPool(device, handle, nullptr); });
}

void Destroy(VkDevice device, VkDescriptorPool handle, const DeviceDispatch& dld) noexcept {
    CensusRemove(Census().descriptor_pools, handle);
    MeasureKgsl(KgslObjectClass::DescriptorPoolDestroy, 1,
                [&] { dld.vkDestroyDescriptorPool(device, handle, nullptr); });
}

void Destroy(VkDevice device, VkDescriptorSetLayout handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroyDescriptorSetLayout(device, handle, nullptr);
}

void Destroy(VkDevice device, VkDescriptorUpdateTemplate handle,
             const DeviceDispatch& dld) noexcept {
    dld.vkDestroyDescriptorUpdateTemplate(device, handle, nullptr);
}

void Destroy(VkDevice device, VkDeviceMemory handle, const DeviceDispatch& dld) noexcept {
    dld.vkFreeMemory(device, handle, nullptr);
}

void Destroy(VkDevice device, VkEvent handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroyEvent(device, handle, nullptr);
}

void Destroy(VkDevice device, VkFence handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroyFence(device, handle, nullptr);
}

void Destroy(VkDevice device, VkFramebuffer handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroyFramebuffer(device, handle, nullptr);
}

void Destroy(VkDevice device, VkImage handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroyImage(device, handle, nullptr);
}

void Destroy(VkDevice device, VkImageView handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroyImageView(device, handle, nullptr);
}

void Destroy(VkDevice device, VkPipeline handle, const DeviceDispatch& dld) noexcept {
    Census().pipelines.fetch_sub(1, std::memory_order_relaxed);
    MeasureKgsl(KgslObjectClass::PipelineDestroy, 1,
                [&] { dld.vkDestroyPipeline(device, handle, nullptr); });
}

void Destroy(VkDevice device, VkPipelineCache handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroyPipelineCache(device, handle, nullptr);
}

void Destroy(VkDevice device, VkPipelineLayout handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroyPipelineLayout(device, handle, nullptr);
}

void Destroy(VkDevice device, VkQueryPool handle, const DeviceDispatch& dld) noexcept {
    CensusRemove(Census().query_pools, handle);
    dld.vkDestroyQueryPool(device, handle, nullptr);
}

void Destroy(VkDevice device, VkRenderPass handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroyRenderPass(device, handle, nullptr);
}

void Destroy(VkDevice device, VkSampler handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroySampler(device, handle, nullptr);
}

void Destroy(VkDevice device, VkSwapchainKHR handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroySwapchainKHR(device, handle, nullptr);
}

void Destroy(VkDevice device, VkSemaphore handle, const DeviceDispatch& dld) noexcept {
    dld.vkDestroySemaphore(device, handle, nullptr);
}

void Destroy(VkDevice device, VkShaderModule handle, const DeviceDispatch& dld) noexcept {
    Census().shader_modules.fetch_sub(1, std::memory_order_relaxed);
    MeasureKgsl(KgslObjectClass::ShaderModuleDestroy, 1,
                [&] { dld.vkDestroyShaderModule(device, handle, nullptr); });
}

void Destroy(VkInstance instance, VkDebugUtilsMessengerEXT handle,
             const InstanceDispatch& dld) noexcept {
    dld.vkDestroyDebugUtilsMessengerEXT(instance, handle, nullptr);
}

void Destroy(VkInstance instance, VkDebugReportCallbackEXT handle,
             const InstanceDispatch& dld) noexcept {
    dld.vkDestroyDebugReportCallbackEXT(instance, handle, nullptr);
}

void Destroy(VkInstance instance, VkSurfaceKHR handle, const InstanceDispatch& dld) noexcept {
    dld.vkDestroySurfaceKHR(instance, handle, nullptr);
}

VkResult Free(VkDevice device, VkDescriptorPool handle, Span<VkDescriptorSet> sets,
              const DeviceDispatch& dld) noexcept {
    return dld.vkFreeDescriptorSets(device, handle, sets.size(), sets.data());
}

VkResult Free(VkDevice device, VkCommandPool handle, Span<VkCommandBuffer> buffers,
              const DeviceDispatch& dld) noexcept {
    dld.vkFreeCommandBuffers(device, handle, buffers.size(), buffers.data());
    return VK_SUCCESS;
}

Instance Instance::Create(u32 version, Span<const char*> layers, Span<const char*> extensions,
                          InstanceDispatch& dispatch) {
    constexpr VkFlags ci_flags{};
    // DO NOT TOUCH, breaks RNDA3!!
	// Don't know why, but gloom + yellow line glitch appears
    const VkApplicationInfo application_info{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pNext = nullptr,
        .pApplicationName = "yuzu Emulator",
        .applicationVersion = VK_MAKE_VERSION(1, 3, 0),
        .pEngineName = "yuzu Emulator",
        .engineVersion = VK_MAKE_VERSION(1, 3, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    const VkInstanceCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pNext = nullptr,
        .flags = ci_flags,
        .pApplicationInfo = &application_info,
        .enabledLayerCount = layers.size(),
        .ppEnabledLayerNames = layers.data(),
        .enabledExtensionCount = extensions.size(),
        .ppEnabledExtensionNames = extensions.data(),
    };
    VkInstance instance;
    Check(dispatch.vkCreateInstance(&ci, nullptr, &instance));
    if (!Proc(dispatch.vkDestroyInstance, dispatch, "vkDestroyInstance", instance)) {
        // We successfully created an instance but the destroy function couldn't be loaded.
        // This is a good moment to panic.
        throw vk::Exception(VK_ERROR_INITIALIZATION_FAILED);
    }
    return Instance(instance, dispatch);
}

std::vector<VkPhysicalDevice> Instance::EnumeratePhysicalDevices() const {
    u32 num;
    Check(dld->vkEnumeratePhysicalDevices(handle, &num, nullptr));
    std::vector<VkPhysicalDevice> physical_devices(num);
    Check(dld->vkEnumeratePhysicalDevices(handle, &num, physical_devices.data()));
    SortPhysicalDevices(physical_devices, *dld);
    return physical_devices;
}

DebugUtilsMessenger Instance::CreateDebugUtilsMessenger(
    const VkDebugUtilsMessengerCreateInfoEXT& create_info) const {
    VkDebugUtilsMessengerEXT object;
    Check(dld->vkCreateDebugUtilsMessengerEXT(handle, &create_info, nullptr, &object));
    return DebugUtilsMessenger(object, handle, *dld);
}

DebugReportCallback Instance::CreateDebugReportCallback(
    const VkDebugReportCallbackCreateInfoEXT& create_info) const {
    VkDebugReportCallbackEXT object;
    Check(dld->vkCreateDebugReportCallbackEXT(handle, &create_info, nullptr, &object));
    return DebugReportCallback(object, handle, *dld);
}

void Image::SetObjectNameEXT(const char* name) const {
    SetObjectName(dld, owner, handle, VK_OBJECT_TYPE_IMAGE, name);
}

void Image::Release() const noexcept {
    if (handle && !borrowed) {
        if (recycle_key != 0 && allocation != VK_NULL_HANDLE && g_image_recycle_hook != nullptr &&
            g_image_recycle_hook(allocator, handle, allocation, usage, recycle_key)) {
            return; // PERF-45: kept for an image of the same shape
        }
        AllocatorUse::Scope allocator_use{"an image release"};
        if (allocation != VK_NULL_HANDLE) {
            VmaAllocationInfo info{};
            vmaGetAllocationInfo(allocator, allocation, &info);
            NoteAllocationFreedForCensus(info);
        }
        vmaDestroyImage(allocator, handle, allocation);
    }
}

Image::MemoryBlock Image::GetMemoryBlock() const noexcept {
    if (allocation == nullptr || borrowed) {
        return {};
    }
    VmaAllocationInfo2 info{};
    vmaGetAllocationInfo2(allocator, allocation, &info);
    if (info.dedicatedMemory) {
        return {0, info.blockSize, info.allocationInfo.size};
    }
    return {reinterpret_cast<u64>(info.allocationInfo.deviceMemory), info.blockSize,
            info.allocationInfo.size};
}

void Buffer::Flush() const {
    if (!is_coherent) {
        vmaFlushAllocation(allocator, allocation, 0, VK_WHOLE_SIZE);
    }
}

void Buffer::Invalidate() const {
    if (!is_coherent) {
        vmaInvalidateAllocation(allocator, allocation, 0, VK_WHOLE_SIZE);
    }
}

void Buffer::SetObjectNameEXT(const char* name) const {
    SetObjectName(dld, owner, handle, VK_OBJECT_TYPE_BUFFER, name);
}

void Buffer::Release() const noexcept {
    if (handle) {
        AllocatorUse::Scope allocator_use{"a buffer release"};
        if (allocation != VK_NULL_HANDLE) {
            VmaAllocationInfo info{};
            vmaGetAllocationInfo(allocator, allocation, &info);
            NoteAllocationFreedForCensus(info);
        }
        vmaDestroyBuffer(allocator, handle, allocation);
    }
}

void BufferView::SetObjectNameEXT(const char* name) const {
    SetObjectName(dld, owner, handle, VK_OBJECT_TYPE_BUFFER_VIEW, name);
}

void ImageView::SetObjectNameEXT(const char* name) const {
    SetObjectName(dld, owner, handle, VK_OBJECT_TYPE_IMAGE_VIEW, name);
}

int DeviceMemory::GetMemoryFdKHR() const {
    const VkMemoryGetFdInfoKHR get_fd_info{
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .pNext = nullptr,
        .memory = handle,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT_KHR,
    };
    int fd;
    Check(dld->vkGetMemoryFdKHR(owner, &get_fd_info, &fd));
    return fd;
}

void DeviceMemory::SetObjectNameEXT(const char* name) const {
    SetObjectName(dld, owner, handle, VK_OBJECT_TYPE_DEVICE_MEMORY, name);
}

void Fence::SetObjectNameEXT(const char* name) const {
    SetObjectName(dld, owner, handle, VK_OBJECT_TYPE_FENCE, name);
}

void Framebuffer::SetObjectNameEXT(const char* name) const {
    SetObjectName(dld, owner, handle, VK_OBJECT_TYPE_FRAMEBUFFER, name);
}

DescriptorSets DescriptorPool::Allocate(const VkDescriptorSetAllocateInfo& ai) const {
    const std::size_t num = ai.descriptorSetCount;
    std::unique_ptr sets = std::make_unique<VkDescriptorSet[]>(num);
    switch (const VkResult result = dld->vkAllocateDescriptorSets(owner, &ai, sets.get())) {
    case VK_SUCCESS:
        CensusAdd(Census().descriptor_pools, handle, num, 0);
        return DescriptorSets(std::move(sets), num, owner, handle, *dld);
    case VK_ERROR_OUT_OF_POOL_MEMORY:
    case VK_ERROR_FRAGMENTED_POOL:
        return {};
    default:
        throw Exception(result);
    }
}

void DescriptorPool::Free(std::span<const VkDescriptorSet> sets) const {
    if (sets.empty()) {
        return;
    }
    dld->vkFreeDescriptorSets(owner, handle, static_cast<u32>(sets.size()), sets.data());
    ObjectCensus& census = Census();
    census.descriptor_sets_freed.fetch_add(sets.size(), std::memory_order_relaxed);
    std::scoped_lock lock{census.mutex};
    if (const auto it = census.descriptor_pools.find(handle);
        it != census.descriptor_pools.end()) {
        it->second.allocated -= std::min<u64>(it->second.allocated, sets.size());
    }
}

void DescriptorPool::SetObjectNameEXT(const char* name) const {
    SetObjectName(dld, owner, handle, VK_OBJECT_TYPE_DESCRIPTOR_POOL, name);
}

CommandBuffers CommandPool::Allocate(std::size_t num_buffers, VkCommandBufferLevel level) const {
    const VkCommandBufferAllocateInfo ai{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .pNext = nullptr,
        .commandPool = handle,
        .level = level,
        .commandBufferCount = static_cast<u32>(num_buffers),
    };

    std::unique_ptr buffers = std::make_unique<VkCommandBuffer[]>(num_buffers);
    VkResult allocate_result{};
    MeasureKgsl(KgslObjectClass::CommandBuffers, num_buffers, [&] {
        allocate_result = dld->vkAllocateCommandBuffers(owner, &ai, buffers.get());
    });
    switch (const VkResult result = allocate_result) {
    case VK_SUCCESS:
        CensusAdd(Census().command_pools, handle, num_buffers, 0);
        return CommandBuffers(std::move(buffers), num_buffers, owner, handle, *dld);
    case VK_ERROR_OUT_OF_POOL_MEMORY:
    case VK_ERROR_FRAGMENTED_POOL:
        return {};
    default:
        throw Exception(result);
    }
}

void CommandPool::SetObjectNameEXT(const char* name) const {
    SetObjectName(dld, owner, handle, VK_OBJECT_TYPE_COMMAND_POOL, name);
}

std::vector<VkImage> SwapchainKHR::GetImages() const {
    u32 num;
    Check(dld->vkGetSwapchainImagesKHR(owner, handle, &num, nullptr));
    std::vector<VkImage> images(num);
    Check(dld->vkGetSwapchainImagesKHR(owner, handle, &num, images.data()));
    return images;
}

void Event::SetObjectNameEXT(const char* name) const {
    SetObjectName(dld, owner, handle, VK_OBJECT_TYPE_EVENT, name);
}

void ShaderModule::SetObjectNameEXT(const char* name) const {
    SetObjectName(dld, owner, handle, VK_OBJECT_TYPE_SHADER_MODULE, name);
}

void PipelineCache::SetObjectNameEXT(const char* name) const {
    SetObjectName(dld, owner, handle, VK_OBJECT_TYPE_PIPELINE_CACHE, name);
}

void Semaphore::SetObjectNameEXT(const char* name) const {
    SetObjectName(dld, owner, handle, VK_OBJECT_TYPE_SEMAPHORE, name);
}

Device Device::Create(VkPhysicalDevice physical_device, Span<VkDeviceQueueCreateInfo> queues_ci,
                      Span<const char*> enabled_extensions, const void* next,
                      DeviceDispatch& dispatch) {
    const VkDeviceCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = next,
        .flags = 0,
        .queueCreateInfoCount = queues_ci.size(),
        .pQueueCreateInfos = queues_ci.data(),
        .enabledLayerCount = 0,
        .ppEnabledLayerNames = nullptr,
        .enabledExtensionCount = enabled_extensions.size(),
        .ppEnabledExtensionNames = enabled_extensions.data(),
        .pEnabledFeatures = nullptr,
    };
    VkDevice device;
    Check(dispatch.vkCreateDevice(physical_device, &ci, nullptr, &device));
    Load(device, dispatch);
    g_kgsl_driver_work = Common::MemoryHoldersMeter::Enabled();
    return Device(device, dispatch);
}

Queue Device::GetQueue(u32 family_index) const noexcept {
    VkQueue queue;
    dld->vkGetDeviceQueue(handle, family_index, 0, &queue);
    return Queue(queue, *dld);
}

BufferView Device::CreateBufferView(const VkBufferViewCreateInfo& ci) const {
    VkBufferView object;
    MeasureKgsl(KgslObjectClass::BufferView, 1,
                [&] { Check(dld->vkCreateBufferView(handle, &ci, nullptr, &object)); });
    return BufferView(object, handle, *dld);
}

ImageView Device::CreateImageView(const VkImageViewCreateInfo& ci) const {
    VkImageView object;
    MeasureKgsl(KgslObjectClass::ImageView, 1,
                [&] { Check(dld->vkCreateImageView(handle, &ci, nullptr, &object)); });
    return ImageView(object, handle, *dld);
}

Semaphore Device::CreateSemaphore() const {
    static constexpr VkSemaphoreCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
    };
    return CreateSemaphore(ci);
}

Semaphore Device::CreateSemaphore(const VkSemaphoreCreateInfo& ci) const {
    VkSemaphore object;
    MeasureKgsl(KgslObjectClass::Semaphore, 1,
                [&] { Check(dld->vkCreateSemaphore(handle, &ci, nullptr, &object)); });
    return Semaphore(object, handle, *dld);
}

Fence Device::CreateFence(const VkFenceCreateInfo& ci) const {
    VkFence object;
    MeasureKgsl(KgslObjectClass::Fence, 1,
                [&] { Check(dld->vkCreateFence(handle, &ci, nullptr, &object)); });
    return Fence(object, handle, *dld);
}

DescriptorPool Device::CreateDescriptorPool(const VkDescriptorPoolCreateInfo& ci) const {
    VkDescriptorPool object;
    MeasureKgsl(KgslObjectClass::DescriptorPool, 1,
                [&] { Check(dld->vkCreateDescriptorPool(handle, &ci, nullptr, &object)); });
    CensusAdd(Census().descriptor_pools, object, 0, ci.maxSets);
    return DescriptorPool(object, handle, *dld);
}

RenderPass Device::CreateRenderPass(const VkRenderPassCreateInfo& ci) const {
    VkRenderPass object;
    MeasureKgsl(KgslObjectClass::RenderPass, 1,
                [&] { Check(dld->vkCreateRenderPass(handle, &ci, nullptr, &object)); });
    return RenderPass(object, handle, *dld);
}

RenderPass Device::CreateRenderPass2(const VkRenderPassCreateInfo2& ci) const {
    VkRenderPass object;
    MeasureKgsl(KgslObjectClass::RenderPass, 1,
                [&] { Check(dld->vkCreateRenderPass2(handle, &ci, nullptr, &object)); });
    return RenderPass(object, handle, *dld);
}

DescriptorSetLayout Device::CreateDescriptorSetLayout(
    const VkDescriptorSetLayoutCreateInfo& ci) const {
    VkDescriptorSetLayout object;
    MeasureKgsl(KgslObjectClass::DescriptorSetLayout, 1,
                [&] { Check(dld->vkCreateDescriptorSetLayout(handle, &ci, nullptr, &object)); });
    return DescriptorSetLayout(object, handle, *dld);
}

PipelineCache Device::CreatePipelineCache(const VkPipelineCacheCreateInfo& ci) const {
    VkPipelineCache cache;
    MeasureKgsl(KgslObjectClass::PipelineCache, 1,
                [&] { Check(dld->vkCreatePipelineCache(handle, &ci, nullptr, &cache)); });
    return PipelineCache(cache, handle, *dld);
}

PipelineLayout Device::CreatePipelineLayout(const VkPipelineLayoutCreateInfo& ci) const {
    VkPipelineLayout object;
    MeasureKgsl(KgslObjectClass::PipelineLayout, 1,
                [&] { Check(dld->vkCreatePipelineLayout(handle, &ci, nullptr, &object)); });
    return PipelineLayout(object, handle, *dld);
}

Pipeline Device::CreateGraphicsPipeline(const VkGraphicsPipelineCreateInfo& ci, VkPipelineCache cache) const {
    VkPipeline object = VK_NULL_HANDLE;
    VkResult result{};
    MeasureKgsl((ci.flags & VK_PIPELINE_CREATE_LIBRARY_BIT_KHR) != 0
                    ? KgslObjectClass::PipelineLibrary
                    : KgslObjectClass::GraphicsPipeline,
                1, [&] {
                    result = dld->vkCreateGraphicsPipelines(handle, cache, 1, &ci, nullptr,
                                                            &object);
                });
    // Adreno 5xx drivers do not properly return when a graphics pipeline fails to be created
    // Some (unkown) Mali drivers also do not properly return
    // This result code is out of spec, but should be handled as "kinda working"
    if (result != VK_INCOMPLETE) {
        Check(result);
    }
    if (object != VK_NULL_HANDLE) {
        Census().pipelines.fetch_add(1, std::memory_order_relaxed);
    }
    return Pipeline(object, handle, *dld);
}

Pipeline Device::CreateComputePipeline(const VkComputePipelineCreateInfo& ci,
                                       VkPipelineCache cache) const {
    VkPipeline object;
    MeasureKgsl(KgslObjectClass::ComputePipeline, 1, [&] {
        Check(dld->vkCreateComputePipelines(handle, cache, 1, &ci, nullptr, &object));
    });
    Census().pipelines.fetch_add(1, std::memory_order_relaxed);
    return Pipeline(object, handle, *dld);
}

Sampler Device::CreateSampler(const VkSamplerCreateInfo& ci) const {
    VkSampler object;
    MeasureKgsl(KgslObjectClass::Sampler, 1,
                [&] { Check(dld->vkCreateSampler(handle, &ci, nullptr, &object)); });
    return Sampler(object, handle, *dld);
}

Framebuffer Device::CreateFramebuffer(const VkFramebufferCreateInfo& ci) const {
    VkFramebuffer object;
    MeasureKgsl(KgslObjectClass::Framebuffer, 1,
                [&] { Check(dld->vkCreateFramebuffer(handle, &ci, nullptr, &object)); });
    return Framebuffer(object, handle, *dld);
}

CommandPool Device::CreateCommandPool(const VkCommandPoolCreateInfo& ci) const {
    VkCommandPool object;
    MeasureKgsl(KgslObjectClass::CommandPool, 1,
                [&] { Check(dld->vkCreateCommandPool(handle, &ci, nullptr, &object)); });
    CensusAdd(Census().command_pools, object, 0, 0);
    return CommandPool(object, handle, *dld);
}

DescriptorUpdateTemplate Device::CreateDescriptorUpdateTemplate(
    const VkDescriptorUpdateTemplateCreateInfo& ci) const {
    VkDescriptorUpdateTemplate object;
    Check(dld->vkCreateDescriptorUpdateTemplate(handle, &ci, nullptr, &object));
    return DescriptorUpdateTemplate(object, handle, *dld);
}

QueryPool Device::CreateQueryPool(const VkQueryPoolCreateInfo& ci) const {
    VkQueryPool object;
    MeasureKgsl(KgslObjectClass::QueryPool, 1,
                [&] { Check(dld->vkCreateQueryPool(handle, &ci, nullptr, &object)); });
    CensusAdd(Census().query_pools, object, 0, ci.queryCount);
    return QueryPool(object, handle, *dld);
}

ShaderModule Device::CreateShaderModule(const VkShaderModuleCreateInfo& ci) const {
    VkShaderModule object;
    MeasureKgsl(KgslObjectClass::ShaderModule, 1,
                [&] { Check(dld->vkCreateShaderModule(handle, &ci, nullptr, &object)); });
    Census().shader_modules.fetch_add(1, std::memory_order_relaxed);
    return ShaderModule(object, handle, *dld);
}

Event Device::CreateEvent() const {
    static constexpr VkEventCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
    };

    VkEvent object;
    MeasureKgsl(KgslObjectClass::Event, 1,
                [&] { Check(dld->vkCreateEvent(handle, &ci, nullptr, &object)); });
    return Event(object, handle, *dld);
}

SwapchainKHR Device::CreateSwapchainKHR(const VkSwapchainCreateInfoKHR& ci) const {
    VkSwapchainKHR object;
    MeasureKgsl(KgslObjectClass::Swapchain, 1,
                [&] { Check(dld->vkCreateSwapchainKHR(handle, &ci, nullptr, &object)); });
    return SwapchainKHR(object, handle, *dld);
}

DeviceMemory Device::TryAllocateMemory(const VkMemoryAllocateInfo& ai) const noexcept {
    VkDeviceMemory memory;
    if (dld->vkAllocateMemory(handle, &ai, nullptr, &memory) != VK_SUCCESS) {
        return {};
    }
    return DeviceMemory(memory, handle, *dld);
}

DeviceMemory Device::AllocateMemory(const VkMemoryAllocateInfo& ai) const {
    VkDeviceMemory memory;
    Check(dld->vkAllocateMemory(handle, &ai, nullptr, &memory));
    return DeviceMemory(memory, handle, *dld);
}

VkMemoryRequirements Device::GetBufferMemoryRequirements(VkBuffer buffer,
                                                         void* pnext) const noexcept {
    const VkBufferMemoryRequirementsInfo2 info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
        .pNext = nullptr,
        .buffer = buffer,
    };
    VkMemoryRequirements2 requirements{
        .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
        .pNext = pnext,
        .memoryRequirements{},
    };
    dld->vkGetBufferMemoryRequirements2(handle, &info, &requirements);
    return requirements.memoryRequirements;
}

VkMemoryRequirements Device::GetImageMemoryRequirements(VkImage image) const noexcept {
    VkMemoryRequirements requirements;
    dld->vkGetImageMemoryRequirements(handle, image, &requirements);
    return requirements;
}

std::vector<VkSparseImageMemoryRequirements> Device::GetImageSparseMemoryRequirements(
    VkImage image) const {
    u32 count = 0;
    dld->vkGetImageSparseMemoryRequirements(handle, image, &count, nullptr);
    std::vector<VkSparseImageMemoryRequirements> requirements(count);
    dld->vkGetImageSparseMemoryRequirements(handle, image, &count, requirements.data());
    requirements.resize(count);
    return requirements;
}

std::vector<VkPipelineExecutablePropertiesKHR> Device::GetPipelineExecutablePropertiesKHR(
    VkPipeline pipeline) const {
    const VkPipelineInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR,
        .pNext = nullptr,
        .pipeline = pipeline,
    };
    u32 num{};
    dld->vkGetPipelineExecutablePropertiesKHR(handle, &info, &num, nullptr);
    std::vector<VkPipelineExecutablePropertiesKHR> properties(num);
    for (auto& property : properties) {
        property.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    }
    Check(dld->vkGetPipelineExecutablePropertiesKHR(handle, &info, &num, properties.data()));
    return properties;
}

std::vector<VkPipelineExecutableStatisticKHR> Device::GetPipelineExecutableStatisticsKHR(
    VkPipeline pipeline, u32 executable_index) const {
    const VkPipelineExecutableInfoKHR executable_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
        .pNext = nullptr,
        .pipeline = pipeline,
        .executableIndex = executable_index,
    };
    u32 num{};
    dld->vkGetPipelineExecutableStatisticsKHR(handle, &executable_info, &num, nullptr);
    std::vector<VkPipelineExecutableStatisticKHR> statistics(num);
    for (auto& statistic : statistics) {
        statistic.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
    }
    Check(dld->vkGetPipelineExecutableStatisticsKHR(handle, &executable_info, &num,
                                                    statistics.data()));
    return statistics;
}

std::vector<std::pair<std::string, std::string>>
Device::GetPipelineExecutableInternalRepresentationsKHR(VkPipeline pipeline,
                                                         u32 executable_index) const {
    if (!dld->vkGetPipelineExecutableInternalRepresentationsKHR) {
        return {};
    }
    const VkPipelineExecutableInfoKHR executable_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
        .pNext = nullptr,
        .pipeline = pipeline,
        .executableIndex = executable_index,
    };
    u32 num{};
    dld->vkGetPipelineExecutableInternalRepresentationsKHR(handle, &executable_info, &num,
                                                           nullptr);
    std::vector<VkPipelineExecutableInternalRepresentationKHR> representations(num);
    for (auto& representation : representations) {
        representation.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
    }
    // First call: the sizes; second: the text.
    dld->vkGetPipelineExecutableInternalRepresentationsKHR(handle, &executable_info, &num,
                                                           representations.data());
    std::vector<std::vector<char>> storage(num);
    for (u32 i = 0; i < num; ++i) {
        storage[i].resize(representations[i].dataSize);
        representations[i].pData = storage[i].data();
    }
    dld->vkGetPipelineExecutableInternalRepresentationsKHR(handle, &executable_info, &num,
                                                           representations.data());
    std::vector<std::pair<std::string, std::string>> result;
    for (u32 i = 0; i < num; ++i) {
        std::string text(storage[i].begin(), storage[i].end());
        while (!text.empty() && text.back() == '\0') {
            text.pop_back();
        }
        result.emplace_back(representations[i].name, std::move(text));
    }
    return result;
}

void Device::UpdateDescriptorSets(Span<VkWriteDescriptorSet> writes,
                                  Span<VkCopyDescriptorSet> copies) const noexcept {
    dld->vkUpdateDescriptorSets(handle, writes.size(), writes.data(), copies.size(), copies.data());
}

VkPhysicalDeviceProperties PhysicalDevice::GetProperties() const noexcept {
    VkPhysicalDeviceProperties properties;
    dld->vkGetPhysicalDeviceProperties(physical_device, &properties);
    return properties;
}

void PhysicalDevice::GetProperties2(VkPhysicalDeviceProperties2& properties) const noexcept {
    dld->vkGetPhysicalDeviceProperties2(physical_device, &properties);
}

VkPhysicalDeviceFeatures PhysicalDevice::GetFeatures() const noexcept {
    VkPhysicalDeviceFeatures2 features2;
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = nullptr;
    dld->vkGetPhysicalDeviceFeatures2(physical_device, &features2);
    return features2.features;
}

void PhysicalDevice::GetFeatures2(VkPhysicalDeviceFeatures2& features) const noexcept {
    dld->vkGetPhysicalDeviceFeatures2(physical_device, &features);
}

VkFormatProperties PhysicalDevice::GetFormatProperties(VkFormat format) const noexcept {
    VkFormatProperties properties;
    dld->vkGetPhysicalDeviceFormatProperties(physical_device, format, &properties);
    return properties;
}

std::vector<VkSparseImageFormatProperties> PhysicalDevice::GetSparseImageFormatProperties(
    VkFormat format, VkSampleCountFlagBits samples, VkImageUsageFlags usage) const {
    std::vector<VkSparseImageFormatProperties> properties;
    if (dld->vkGetPhysicalDeviceSparseImageFormatProperties == nullptr) {
        return properties;
    }
    u32 count = 0;
    dld->vkGetPhysicalDeviceSparseImageFormatProperties(physical_device, format,
                                                        VK_IMAGE_TYPE_2D, samples, usage,
                                                        VK_IMAGE_TILING_OPTIMAL, &count, nullptr);
    properties.resize(count);
    dld->vkGetPhysicalDeviceSparseImageFormatProperties(physical_device, format,
                                                        VK_IMAGE_TYPE_2D, samples, usage,
                                                        VK_IMAGE_TILING_OPTIMAL, &count,
                                                        properties.data());
    properties.resize(count);
    return properties;
}

VkFormatProperties3 PhysicalDevice::GetFormatProperties3(VkFormat format) const noexcept {
    VkFormatProperties3 properties3{
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
        .pNext = nullptr,
        .linearTilingFeatures = 0,
        .optimalTilingFeatures = 0,
        .bufferFeatures = 0,
    };
    VkFormatProperties2 properties2{
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
        .pNext = &properties3,
        .formatProperties = {},
    };
    dld->vkGetPhysicalDeviceFormatProperties2(physical_device, format, &properties2);
    return properties3;
}

std::vector<VkExtensionProperties> PhysicalDevice::EnumerateDeviceExtensionProperties() const {
    u32 num;
    dld->vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &num, nullptr);
    std::vector<VkExtensionProperties> properties(num);
    dld->vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &num, properties.data());
    return properties;
}

std::vector<VkQueueFamilyProperties> PhysicalDevice::GetQueueFamilyProperties() const {
    u32 num;
    dld->vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &num, nullptr);
    std::vector<VkQueueFamilyProperties> properties(num);
    dld->vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &num, properties.data());
    return properties;
}

std::vector<VkPhysicalDeviceToolProperties> PhysicalDevice::GetPhysicalDeviceToolProperties()
    const {
    u32 num = 0;
    if (!dld->vkGetPhysicalDeviceToolProperties) {
        return {};
    }
    dld->vkGetPhysicalDeviceToolProperties(physical_device, &num, nullptr);
    std::vector<VkPhysicalDeviceToolProperties> properties(num);
    dld->vkGetPhysicalDeviceToolProperties(physical_device, &num, properties.data());
    return properties;
}

std::vector<VkCooperativeMatrixPropertiesKHR> PhysicalDevice::GetCooperativeMatrixPropertiesKHR()
    const {
    if (!dld->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
        return {};
    }
    u32 num = 0;
    if (dld->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(physical_device, &num, nullptr) !=
        VK_SUCCESS) {
        return {};
    }
    std::vector<VkCooperativeMatrixPropertiesKHR> properties(
        num, VkCooperativeMatrixPropertiesKHR{
                 .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
                 .pNext = nullptr,
             });
    if (dld->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(physical_device, &num,
                                                               properties.data()) != VK_SUCCESS) {
        return {};
    }
    properties.resize(num);
    return properties;
}

bool PhysicalDevice::GetSurfaceSupportKHR(u32 queue_family_index, VkSurfaceKHR surface) const {
    VkBool32 supported;
    Check(dld->vkGetPhysicalDeviceSurfaceSupportKHR(physical_device, queue_family_index, surface,
                                                    &supported));
    return supported == VK_TRUE;
}

VkSurfaceCapabilitiesKHR PhysicalDevice::GetSurfaceCapabilitiesKHR(VkSurfaceKHR surface) const {
    VkSurfaceCapabilitiesKHR capabilities;
    Check(dld->vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device, surface, &capabilities));
    return capabilities;
}

std::vector<VkSurfaceFormatKHR> PhysicalDevice::GetSurfaceFormatsKHR(VkSurfaceKHR surface) const {
    u32 num;
    Check(dld->vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device, surface, &num, nullptr));
    std::vector<VkSurfaceFormatKHR> formats(num);
    Check(
        dld->vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device, surface, &num, formats.data()));
    return formats;
}

std::vector<VkPresentModeKHR> PhysicalDevice::GetSurfacePresentModesKHR(
    VkSurfaceKHR surface) const {
    u32 num;
    Check(dld->vkGetPhysicalDeviceSurfacePresentModesKHR(physical_device, surface, &num, nullptr));
    std::vector<VkPresentModeKHR> modes(num);
    Check(dld->vkGetPhysicalDeviceSurfacePresentModesKHR(physical_device, surface, &num,
                                                         modes.data()));
    return modes;
}

VkPhysicalDeviceMemoryProperties2 PhysicalDevice::GetMemoryProperties(
    void* next_structures) const noexcept {
    VkPhysicalDeviceMemoryProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    properties.pNext = next_structures;
    dld->vkGetPhysicalDeviceMemoryProperties2(physical_device, &properties);
    return properties;
}

u32 AvailableVersion(const InstanceDispatch& dld) noexcept {
    PFN_vkEnumerateInstanceVersion vkEnumerateInstanceVersion;
    if (!Proc(vkEnumerateInstanceVersion, dld, "vkEnumerateInstanceVersion")) {
        // If the procedure is not found, Vulkan 1.0 is assumed
        return VK_API_VERSION_1_0;
    }
    u32 version;
    if (const VkResult result = vkEnumerateInstanceVersion(&version); result != VK_SUCCESS) {
        LOG_ERROR(Render_Vulkan, "vkEnumerateInstanceVersion returned {}, assuming Vulkan 1.1",
                  string_VkResult(result));
        return VK_API_VERSION_1_1;
    }
    return version;
}

std::optional<std::vector<VkExtensionProperties>> EnumerateInstanceExtensionProperties(
    const InstanceDispatch& dld) {
    u32 num;
    if (dld.vkEnumerateInstanceExtensionProperties(nullptr, &num, nullptr) != VK_SUCCESS) {
        return std::nullopt;
    }
    std::vector<VkExtensionProperties> properties(num);
    if (dld.vkEnumerateInstanceExtensionProperties(nullptr, &num, properties.data()) !=
        VK_SUCCESS) {
        return std::nullopt;
    }
    return properties;
}

std::optional<std::vector<VkLayerProperties>> EnumerateInstanceLayerProperties(
    const InstanceDispatch& dld) {
    u32 num;
    if (dld.vkEnumerateInstanceLayerProperties(&num, nullptr) != VK_SUCCESS) {
        return std::nullopt;
    }
    std::vector<VkLayerProperties> properties(num);
    if (dld.vkEnumerateInstanceLayerProperties(&num, properties.data()) != VK_SUCCESS) {
        return std::nullopt;
    }
    return properties;
}

std::string GetDriverName(VkPhysicalDeviceDriverProperties driver) {
    switch (driver.driverID) {
    case VK_DRIVER_ID_AMD_PROPRIETARY:
        return "AMD";
    case VK_DRIVER_ID_AMD_OPEN_SOURCE:
        return "AMDVLK";
    case VK_DRIVER_ID_MESA_RADV:
        return "RADV";
    case VK_DRIVER_ID_NVIDIA_PROPRIETARY:
        return "Nvidia";
    case VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS:
        return "Intel";
    case VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA:
        return "ANV";
    case VK_DRIVER_ID_IMAGINATION_PROPRIETARY:
        return "PowerVR";
    case VK_DRIVER_ID_QUALCOMM_PROPRIETARY:
        return "Qualcomm";
    case VK_DRIVER_ID_ARM_PROPRIETARY:
        return "Mali";
    case VK_DRIVER_ID_SAMSUNG_PROPRIETARY:
        return "Xclipse";
    case VK_DRIVER_ID_GOOGLE_SWIFTSHADER:
        return "SwiftShader";
    case VK_DRIVER_ID_BROADCOM_PROPRIETARY:
        return "Broadcom";
    case VK_DRIVER_ID_MESA_LLVMPIPE:
        return "llvmpipe";
    case VK_DRIVER_ID_MOLTENVK:
        return "MoltenVK";
    case VK_DRIVER_ID_VERISILICON_PROPRIETARY:
        return "Vivante";
    case VK_DRIVER_ID_MESA_TURNIP:
        return "Turnip";
    case VK_DRIVER_ID_MESA_V3DV:
        return "V3DV";
    case VK_DRIVER_ID_MESA_PANVK:
        return "PanVK";
    case VK_DRIVER_ID_MESA_VENUS:
        return "Venus";
    case VK_DRIVER_ID_MESA_DOZEN:
        return "Dozen";
    case VK_DRIVER_ID_MESA_NVK:
        return "NVK";
    case VK_DRIVER_ID_IMAGINATION_OPEN_SOURCE_MESA:
        return "PVR";
    case VK_DRIVER_ID_MESA_HONEYKRISP:
        return "HoneyKrisp";
    case VK_DRIVER_ID_MESA_KOSMICKRISP:
        return "KosmicKrisp";
    case VK_DRIVER_ID_GGP_PROPRIETARY:
    case VK_DRIVER_ID_COREAVI_PROPRIETARY:
    case VK_DRIVER_ID_JUICE_PROPRIETARY:
    case VK_DRIVER_ID_VULKAN_SC_EMULATION_ON_VULKAN:
    case VK_DRIVER_ID_MAX_ENUM:
    default:
        return driver.driverName;
    }
}

} // namespace Vulkan::vk
