// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <source_location>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>
#include <vulkan/vulkan_core.h>
#include <string>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan.h"

VK_DEFINE_HANDLE(VmaAllocator)
VK_DEFINE_HANDLE(VmaAllocation)

namespace Vulkan::vk {

/// Live driver objects outside vkAllocateMemory (DUF-116). Pool allocations are never freed one
/// by one here, so a pool's buffers and sets count until the pool is destroyed.
struct ObjectCensusTotals {
    u64 pipelines{};
    u64 shader_modules{};
    u64 command_pools{};
    u64 command_buffers{};
    u64 descriptor_pools{};
    u64 descriptor_sets{};
    u64 descriptor_set_capacity{};
    u64 descriptor_sets_freed{};
    u64 query_pools{};
    u64 queries{};
};

[[nodiscard]] ObjectCensusTotals ReadObjectCensusTotals();

/// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q6 (log only): the driver's GPU memory (the process kgsl
/// total) read before and after each create of a driver object class, summed per class. A read
/// pair during which the app's own allocations changed (another thread) is skipped; driver
/// allocations made by other threads in that window still land in it.
enum class KgslObjectClass : u32 {
    GraphicsPipeline,
    PipelineLibrary,
    ComputePipeline,
    DescriptorPool,
    CommandPool,
    CommandBuffers,
    QueryPool,
    ShaderModule,
    // Q13: driver work outside the Q6 creates.
    Submit,    ///< Each vkQueueSubmit / vkQueueSubmit2
    Recording, ///< Command buffer recording on one thread, first Begin to last End
    Event,
    Fence,
    Semaphore,
    Sampler,
    ImageView,
    BufferView,
    Framebuffer,
    RenderPass,
    PipelineLayout,
    DescriptorSetLayout,
    PipelineCache,
    Swapchain,
    PipelineDestroy, ///< vkDestroyPipeline (graphics, compute and libraries)
    ShaderModuleDestroy,
    DescriptorPoolDestroy,
    CommandPoolDestroy,
    Count,
};
struct KgslObjectCost {
    u64 creates{};  ///< Calls measured
    u64 objects{};  ///< Objects they made (command buffers: per buffer)
    u64 grown{};    ///< Sum of kgsl rises across the calls
    u64 shrunk{};   ///< Sum of kgsl falls across the calls
    u64 nonzero{};  ///< Calls with any change
    u64 max_grown{};
    u64 skipped{};  ///< Calls during which the app's own allocations changed
};
[[nodiscard]] std::array<KgslObjectCost, static_cast<size_t>(KgslObjectClass::Count)>
ReadKgslObjectCosts();

/// Q13 of DUFOLIUM_TEST_MEMORY_HOLDERS_METER: set at device creation when the meter is on, so
/// submits and command buffer recording read the kgsl total around themselves (one branch when
/// off). A window during which another measured call began or ended is skipped as overlapped.
inline bool g_kgsl_driver_work{};
struct KgslProbe {
    std::optional<u64> kgsl; ///< No value: meter off or kgsl unreadable
    u64 app{};
    u64 epoch{};
};
[[nodiscard]] KgslProbe KgslProbeBegin(bool bump_epoch = true);
void KgslProbeEnd(KgslObjectClass object_class, u64 objects, const KgslProbe& probe,
                  bool bump_epoch = true);
void KgslRecordingBegin();
void KgslRecordingEnd();
/// Q13: names the next measured call on this thread in the line logged when one call raises
/// kgsl by 16 MiB or more (first 16). Cleared by that call's end.
void SetKgslCallContext(const char* kind, u64 hash, bool uses_local_memory);
/// Calls skipped because another measured call overlapped them, per class.
[[nodiscard]] std::array<u64, static_cast<size_t>(KgslObjectClass::Count)> ReadKgslOverlapped();

/**
 * Span for Vulkan arrays.
 * Based on std::span but optimized for array access instead of iterators.
 * Size returns uint32_t instead of size_t to ease interaction with Vulkan functions.
 */
template <typename T>
class Span {
public:
    using value_type = T;
    using size_type = u32;
    using difference_type = std::ptrdiff_t;
    using reference = const T&;
    using const_reference = const T&;
    using pointer = const T*;
    using const_pointer = const T*;
    using iterator = const T*;
    using const_iterator = const T*;

    /// Construct an empty span.
    constexpr Span() noexcept = default;

    /// Construct an empty span
    constexpr Span(std::nullptr_t) noexcept {}

    /// Construct a span from a single element.
    constexpr Span(const T& value) noexcept : ptr{&value}, num{1} {}

    /// Construct a span from a range.
    template <typename Range>
    // requires std::data(const Range&)
    // requires std::size(const Range&)
    constexpr Span(const Range& range) : ptr{std::data(range)}, num{std::size(range)} {}

    /// Construct a span from a pointer and a size.
    /// This is intended for subranges.
    constexpr Span(const T* ptr_, std::size_t num_) noexcept : ptr{ptr_}, num{num_} {}

    /// Returns the data pointer by the span.
    constexpr const T* data() const noexcept {
        return ptr;
    }

    /// Returns the number of elements in the span.
    /// @note Returns a 32 bits integer because most Vulkan functions expect this type.
    constexpr u32 size() const noexcept {
        return static_cast<u32>(num);
    }

    /// Returns true when the span is empty.
    constexpr bool empty() const noexcept {
        return num == 0;
    }

    /// Returns a reference to the element in the passed index.
    /// @pre: index < size()
    constexpr const T& operator[](std::size_t index) const noexcept {
        return ptr[index];
    }

    /// Returns an iterator to the beginning of the span.
    constexpr const T* begin() const noexcept {
        return ptr;
    }

    /// Returns an iterator to the end of the span.
    constexpr const T* end() const noexcept {
        return ptr + num;
    }

    /// Returns an iterator to the beginning of the span.
    constexpr const T* cbegin() const noexcept {
        return ptr;
    }

    /// Returns an iterator to the end of the span.
    constexpr const T* cend() const noexcept {
        return ptr + num;
    }

private:
    const T* ptr = nullptr;
    std::size_t num = 0;
};

/// Vulkan exception generated from a VkResult.
class Exception final : public std::exception {
public:
    /// Construct the exception with a result.
    /// @pre result != VK_SUCCESS
    explicit Exception(VkResult result_) : result{result_} {}
    virtual ~Exception() = default;

    const char* what() const noexcept override;
    VkResult GetResult() const noexcept {
        return result;
    }

private:
    VkResult result;
};

/// Throws a Vulkan exception if result is not success.
inline void Check(VkResult result) {
    if (result != VK_SUCCESS) {
        throw Exception(result);
    }
}

/// Throws a Vulkan exception if result is an error.
/// @return result
inline VkResult Filter(VkResult result) {
    if (result < 0) {
        throw Exception(result);
    }
    return result;
}

inline constexpr VkPipelineStageFlags PIPELINE_STAGE_GRAPHICS_COMPUTE =
    VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

inline constexpr VkPipelineStageFlags PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER =
    PIPELINE_STAGE_GRAPHICS_COMPUTE | VK_PIPELINE_STAGE_TRANSFER_BIT;

inline constexpr VkPipelineStageFlags PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER_HOST =
    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER | VK_PIPELINE_STAGE_HOST_BIT;

inline constexpr VkPipelineStageFlags PIPELINE_STAGE_HOST = VK_PIPELINE_STAGE_HOST_BIT;


/// Table holding Vulkan instance function pointers.
struct InstanceDispatch {
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr{};

    PFN_vkCreateInstance vkCreateInstance{};
    PFN_vkDestroyInstance vkDestroyInstance{};
    PFN_vkEnumerateInstanceExtensionProperties vkEnumerateInstanceExtensionProperties{};
    PFN_vkEnumerateInstanceLayerProperties vkEnumerateInstanceLayerProperties{};

    PFN_vkCreateDebugUtilsMessengerEXT vkCreateDebugUtilsMessengerEXT{};
    PFN_vkCreateDebugReportCallbackEXT vkCreateDebugReportCallbackEXT{};
    PFN_vkCreateDevice vkCreateDevice{};
    PFN_vkDestroyDebugUtilsMessengerEXT vkDestroyDebugUtilsMessengerEXT{};
    PFN_vkDestroyDebugReportCallbackEXT vkDestroyDebugReportCallbackEXT{};
    PFN_vkDestroyDevice vkDestroyDevice{};
    PFN_vkDestroySurfaceKHR vkDestroySurfaceKHR{};
    PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties{};
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices{};
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr{};
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR{};
    PFN_vkGetPhysicalDeviceFeatures2 vkGetPhysicalDeviceFeatures2{};
    PFN_vkGetPhysicalDeviceFormatProperties vkGetPhysicalDeviceFormatProperties{};
    PFN_vkGetPhysicalDeviceFormatProperties2 vkGetPhysicalDeviceFormatProperties2{};
    PFN_vkGetPhysicalDeviceSparseImageFormatProperties
        vkGetPhysicalDeviceSparseImageFormatProperties{};
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties{};
    PFN_vkGetPhysicalDeviceExternalBufferProperties vkGetPhysicalDeviceExternalBufferProperties{};
    PFN_vkGetPhysicalDeviceMemoryProperties2 vkGetPhysicalDeviceMemoryProperties2{};
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties{};
    PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2{};
    PFN_vkGetPhysicalDeviceToolProperties vkGetPhysicalDeviceToolProperties{};
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties{};
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR vkGetPhysicalDeviceSurfaceCapabilitiesKHR{};
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR vkGetPhysicalDeviceSurfaceFormatsKHR{};
    PFN_vkGetPhysicalDeviceSurfacePresentModesKHR vkGetPhysicalDeviceSurfacePresentModesKHR{};
    PFN_vkGetPhysicalDeviceSurfaceSupportKHR vkGetPhysicalDeviceSurfaceSupportKHR{};
    PFN_vkGetSwapchainImagesKHR vkGetSwapchainImagesKHR{};
    PFN_vkQueuePresentKHR vkQueuePresentKHR{};
};

/// Table holding Vulkan device function pointers.
struct DeviceDispatch : InstanceDispatch {
    PFN_vkAcquireNextImageKHR vkAcquireNextImageKHR{};
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers{};
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets{};
    PFN_vkAllocateMemory vkAllocateMemory{};
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer{};
    PFN_vkBindBufferMemory vkBindBufferMemory{};
    PFN_vkBindImageMemory vkBindImageMemory{};
    PFN_vkCmdBeginConditionalRenderingEXT vkCmdBeginConditionalRenderingEXT{};
    PFN_vkCmdBeginDebugUtilsLabelEXT vkCmdBeginDebugUtilsLabelEXT{};
    PFN_vkCmdBeginQuery vkCmdBeginQuery{};
    PFN_vkCmdBeginRenderPass vkCmdBeginRenderPass{};
    PFN_vkCmdBeginTransformFeedbackEXT vkCmdBeginTransformFeedbackEXT{};
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets{};
    PFN_vkCmdBindIndexBuffer vkCmdBindIndexBuffer{};
    PFN_vkCmdBindPipeline vkCmdBindPipeline{};
    PFN_vkCmdBindTransformFeedbackBuffersEXT vkCmdBindTransformFeedbackBuffersEXT{};
    PFN_vkCmdBindVertexBuffers vkCmdBindVertexBuffers{};
    PFN_vkCmdBindVertexBuffers2EXT vkCmdBindVertexBuffers2EXT{};
    PFN_vkCmdBlitImage vkCmdBlitImage{};
    PFN_vkCmdClearAttachments vkCmdClearAttachments{};
    PFN_vkCmdClearColorImage vkCmdClearColorImage{};
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer{};
    PFN_vkCmdCopyBufferToImage vkCmdCopyBufferToImage{};
    PFN_vkCmdCopyImage vkCmdCopyImage{};
    PFN_vkCmdCopyImageToBuffer vkCmdCopyImageToBuffer{};
    PFN_vkCmdCopyQueryPoolResults vkCmdCopyQueryPoolResults{};
    PFN_vkCmdDispatch vkCmdDispatch{};
    PFN_vkCmdDispatchIndirect vkCmdDispatchIndirect{};
    PFN_vkCmdDraw vkCmdDraw{};
    PFN_vkCmdDrawIndexed vkCmdDrawIndexed{};
    PFN_vkCmdDrawIndirect vkCmdDrawIndirect{};
    PFN_vkCmdDrawIndexedIndirect vkCmdDrawIndexedIndirect{};
    PFN_vkCmdDrawIndirectCount vkCmdDrawIndirectCount{};
    PFN_vkCmdDrawIndexedIndirectCount vkCmdDrawIndexedIndirectCount{};
    PFN_vkCmdDrawIndirectByteCountEXT vkCmdDrawIndirectByteCountEXT{};
    PFN_vkCmdDrawMeshTasksEXT vkCmdDrawMeshTasksEXT{};
    PFN_vkCmdEndConditionalRenderingEXT vkCmdEndConditionalRenderingEXT{};
    PFN_vkCmdEndDebugUtilsLabelEXT vkCmdEndDebugUtilsLabelEXT{};
    PFN_vkCmdEndQuery vkCmdEndQuery{};
    PFN_vkCmdEndRenderPass vkCmdEndRenderPass{};
    PFN_vkCmdEndTransformFeedbackEXT vkCmdEndTransformFeedbackEXT{};
    PFN_vkCmdFillBuffer vkCmdFillBuffer{};
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier{};
    PFN_vkCmdPipelineBarrier2 vkCmdPipelineBarrier2{};
    PFN_vkCmdPushConstants vkCmdPushConstants{};
    PFN_vkCmdPushDescriptorSetWithTemplateKHR vkCmdPushDescriptorSetWithTemplateKHR{};
    PFN_vkCmdResetQueryPool vkCmdResetQueryPool{};
    PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp{};
    PFN_vkCmdResolveImage vkCmdResolveImage{};
    PFN_vkCmdSetBlendConstants vkCmdSetBlendConstants{};
    PFN_vkCmdSetCullModeEXT vkCmdSetCullModeEXT{};
    PFN_vkCmdSetDepthBias vkCmdSetDepthBias{};
    PFN_vkCmdSetDepthBias2EXT vkCmdSetDepthBias2EXT{};
    PFN_vkCmdSetDepthBounds vkCmdSetDepthBounds{};
    PFN_vkCmdSetDepthBoundsTestEnableEXT vkCmdSetDepthBoundsTestEnableEXT{};
    PFN_vkCmdSetDepthCompareOpEXT vkCmdSetDepthCompareOpEXT{};
    PFN_vkCmdSetDepthTestEnableEXT vkCmdSetDepthTestEnableEXT{};
    PFN_vkCmdSetDepthWriteEnableEXT vkCmdSetDepthWriteEnableEXT{};
    PFN_vkCmdSetPrimitiveRestartEnableEXT vkCmdSetPrimitiveRestartEnableEXT{};
    PFN_vkCmdSetRasterizerDiscardEnableEXT vkCmdSetRasterizerDiscardEnableEXT{};
    PFN_vkCmdSetAlphaToCoverageEnableEXT vkCmdSetAlphaToCoverageEnableEXT{};
    PFN_vkCmdSetAlphaToOneEnableEXT vkCmdSetAlphaToOneEnableEXT{};
    PFN_vkCmdSetConservativeRasterizationModeEXT vkCmdSetConservativeRasterizationModeEXT{};
    PFN_vkCmdSetLineRasterizationModeEXT vkCmdSetLineRasterizationModeEXT{};
    PFN_vkCmdSetLineStippleEnableEXT vkCmdSetLineStippleEnableEXT{};
    PFN_vkCmdSetLineStippleEXT vkCmdSetLineStippleEXT{};
    PFN_vkCmdSetDepthBiasEnableEXT vkCmdSetDepthBiasEnableEXT{};
    PFN_vkCmdSetLogicOpEnableEXT vkCmdSetLogicOpEnableEXT{};
    PFN_vkCmdSetDepthClampEnableEXT vkCmdSetDepthClampEnableEXT{};
    PFN_vkCmdSetEvent vkCmdSetEvent{};
    PFN_vkCmdSetFrontFaceEXT vkCmdSetFrontFaceEXT{};
    PFN_vkCmdSetPatchControlPointsEXT vkCmdSetPatchControlPointsEXT{};
    PFN_vkCmdSetLogicOpEXT vkCmdSetLogicOpEXT{};
    PFN_vkCmdSetLineWidth vkCmdSetLineWidth{};
    PFN_vkCmdSetPrimitiveTopologyEXT vkCmdSetPrimitiveTopologyEXT{};
    PFN_vkCmdSetScissor vkCmdSetScissor{};
    PFN_vkCmdSetStencilCompareMask vkCmdSetStencilCompareMask{};
    PFN_vkCmdSetStencilOpEXT vkCmdSetStencilOpEXT{};
    PFN_vkCmdSetStencilReference vkCmdSetStencilReference{};
    PFN_vkCmdSetStencilTestEnableEXT vkCmdSetStencilTestEnableEXT{};
    PFN_vkCmdSetStencilWriteMask vkCmdSetStencilWriteMask{};
    PFN_vkCmdSetVertexInputEXT vkCmdSetVertexInputEXT{};
    PFN_vkCmdSetViewport vkCmdSetViewport{};
    PFN_vkCmdSetColorWriteMaskEXT vkCmdSetColorWriteMaskEXT{};
    PFN_vkCmdSetColorWriteEnableEXT vkCmdSetColorWriteEnableEXT{};
    PFN_vkCmdSetColorBlendEnableEXT vkCmdSetColorBlendEnableEXT{};
    PFN_vkCmdSetColorBlendEquationEXT vkCmdSetColorBlendEquationEXT{};
    PFN_vkCmdWaitEvents vkCmdWaitEvents{};
    PFN_vkCreateBuffer vkCreateBuffer{};
    PFN_vkCreateBufferView vkCreateBufferView{};
    PFN_vkCreateCommandPool vkCreateCommandPool{};
    PFN_vkCreateComputePipelines vkCreateComputePipelines{};
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool{};
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout{};
    PFN_vkCreateDescriptorUpdateTemplate vkCreateDescriptorUpdateTemplate{};
    PFN_vkCreateEvent vkCreateEvent{};
    PFN_vkCreateFence vkCreateFence{};
    PFN_vkCreateFramebuffer vkCreateFramebuffer{};
    PFN_vkCreateGraphicsPipelines vkCreateGraphicsPipelines{};
    PFN_vkCreateImage vkCreateImage{};
    PFN_vkCreateImageView vkCreateImageView{};
    PFN_vkCreatePipelineCache vkCreatePipelineCache{};
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout{};
    PFN_vkCreateQueryPool vkCreateQueryPool{};
    PFN_vkCreateRenderPass vkCreateRenderPass{};
    PFN_vkCreateRenderPass2 vkCreateRenderPass2{};
    PFN_vkCreateSampler vkCreateSampler{};
    PFN_vkCreateSemaphore vkCreateSemaphore{};
    PFN_vkCreateShaderModule vkCreateShaderModule{};
    PFN_vkCreateSwapchainKHR vkCreateSwapchainKHR{};
    PFN_vkDestroyBuffer vkDestroyBuffer{};
    PFN_vkDestroyBufferView vkDestroyBufferView{};
    PFN_vkDestroyCommandPool vkDestroyCommandPool{};
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool{};
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout{};
    PFN_vkDestroyDescriptorUpdateTemplate vkDestroyDescriptorUpdateTemplate{};
    PFN_vkDestroyEvent vkDestroyEvent{};
    PFN_vkDestroyFence vkDestroyFence{};
    PFN_vkDestroyFramebuffer vkDestroyFramebuffer{};
    PFN_vkDestroyImage vkDestroyImage{};
    PFN_vkDestroyImageView vkDestroyImageView{};
    PFN_vkDestroyPipeline vkDestroyPipeline{};
    PFN_vkDestroyPipelineCache vkDestroyPipelineCache{};
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout{};
    PFN_vkDestroyQueryPool vkDestroyQueryPool{};
    PFN_vkDestroyRenderPass vkDestroyRenderPass{};
    PFN_vkDestroySampler vkDestroySampler{};
    PFN_vkDestroySemaphore vkDestroySemaphore{};
    PFN_vkDestroyShaderModule vkDestroyShaderModule{};
    PFN_vkDestroySwapchainKHR vkDestroySwapchainKHR{};
    PFN_vkDeviceWaitIdle vkDeviceWaitIdle{};
    PFN_vkEndCommandBuffer vkEndCommandBuffer{};
    PFN_vkFreeCommandBuffers vkFreeCommandBuffers{};
    PFN_vkFreeDescriptorSets vkFreeDescriptorSets{};
    PFN_vkFreeMemory vkFreeMemory{};
    PFN_vkGetBufferMemoryRequirements2 vkGetBufferMemoryRequirements2{};
    PFN_vkGetDeviceQueue vkGetDeviceQueue{};
    PFN_vkGetEventStatus vkGetEventStatus{};
    PFN_vkGetFenceStatus vkGetFenceStatus{};
    PFN_vkGetImageMemoryRequirements vkGetImageMemoryRequirements{};
    PFN_vkGetImageSparseMemoryRequirements vkGetImageSparseMemoryRequirements{};
    PFN_vkGetPipelineCacheData vkGetPipelineCacheData{};
    PFN_vkMergePipelineCaches vkMergePipelineCaches{};
    PFN_vkGetMemoryFdKHR vkGetMemoryFdKHR{};
    PFN_vkGetMemoryFdPropertiesKHR vkGetMemoryFdPropertiesKHR{};
    PFN_vkGetDeviceFaultInfoEXT vkGetDeviceFaultInfoEXT{};
    PFN_vkGetPipelineExecutablePropertiesKHR vkGetPipelineExecutablePropertiesKHR{};
    PFN_vkGetPipelineExecutableStatisticsKHR vkGetPipelineExecutableStatisticsKHR{};
    PFN_vkGetPipelineExecutableInternalRepresentationsKHR
        vkGetPipelineExecutableInternalRepresentationsKHR{};
    PFN_vkGetQueryPoolResults vkGetQueryPoolResults{};
    PFN_vkGetSemaphoreCounterValue vkGetSemaphoreCounterValue{};
    PFN_vkMapMemory vkMapMemory{};
    PFN_vkQueueBindSparse vkQueueBindSparse{};
    PFN_vkQueueSubmit vkQueueSubmit{};
    PFN_vkQueueSubmit2 vkQueueSubmit2{};
    PFN_vkResetFences vkResetFences{};
    PFN_vkResetQueryPool vkResetQueryPool{};
    PFN_vkSetDebugUtilsObjectNameEXT vkSetDebugUtilsObjectNameEXT{};
    PFN_vkSetDebugUtilsObjectTagEXT vkSetDebugUtilsObjectTagEXT{};
    PFN_vkUnmapMemory vkUnmapMemory{};
    PFN_vkUpdateDescriptorSetWithTemplate vkUpdateDescriptorSetWithTemplate{};
    PFN_vkGetBufferDeviceAddress vkGetBufferDeviceAddress{};
    PFN_vkGetDescriptorSetLayoutSizeEXT vkGetDescriptorSetLayoutSizeEXT{};
    PFN_vkGetDescriptorSetLayoutBindingOffsetEXT vkGetDescriptorSetLayoutBindingOffsetEXT{};
    PFN_vkGetDescriptorEXT vkGetDescriptorEXT{};
    PFN_vkCmdBindDescriptorBuffersEXT vkCmdBindDescriptorBuffersEXT{};
    PFN_vkCmdSetDescriptorBufferOffsetsEXT vkCmdSetDescriptorBufferOffsetsEXT{};
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets{};
    PFN_vkWaitForFences vkWaitForFences{};
    PFN_vkWaitSemaphores vkWaitSemaphores{};
};

/// Loads instance agnostic function pointers.
/// @return True on success, false on error.
bool Load(InstanceDispatch&) noexcept;

/// Loads instance function pointers.
/// @return True on success, false on error.
bool Load(VkInstance, InstanceDispatch&) noexcept;

void Destroy(VkInstance, const InstanceDispatch&) noexcept;
void Destroy(VkDevice, const InstanceDispatch&) noexcept;

void Destroy(VkDevice, VkBuffer, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkBufferView, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkCommandPool, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkDescriptorPool, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkDescriptorSetLayout, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkDescriptorUpdateTemplate, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkDeviceMemory, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkEvent, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkFence, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkFramebuffer, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkImage, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkImageView, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkPipeline, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkPipelineCache, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkPipelineLayout, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkQueryPool, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkRenderPass, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkSampler, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkSwapchainKHR, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkSemaphore, const DeviceDispatch&) noexcept;
void Destroy(VkDevice, VkShaderModule, const DeviceDispatch&) noexcept;
void Destroy(VkInstance, VkDebugUtilsMessengerEXT, const InstanceDispatch&) noexcept;
void Destroy(VkInstance, VkDebugReportCallbackEXT, const InstanceDispatch&) noexcept;
void Destroy(VkInstance, VkSurfaceKHR, const InstanceDispatch&) noexcept;

VkResult Free(VkDevice, VkDescriptorPool, Span<VkDescriptorSet>, const DeviceDispatch&) noexcept;
VkResult Free(VkDevice, VkCommandPool, Span<VkCommandBuffer>, const DeviceDispatch&) noexcept;

template <typename Type, typename OwnerType, typename Dispatch>
class Handle;

/// Handle with an owning type.
/// Analogue to std::unique_ptr.
template <typename Type, typename OwnerType, typename Dispatch>
class Handle {
public:
    /// Construct a handle and hold it's ownership.
    explicit Handle(Type handle_, OwnerType owner_, const Dispatch& dld_) noexcept
        : handle{handle_}, owner{owner_}, dld{&dld_} {}

    /// Construct an empty handle.
    Handle() = default;

    /// Construct an empty handle.
    Handle(std::nullptr_t) {}

    /// Copying Vulkan objects is not supported and will never be.
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;

    /// Construct a handle transferring the ownership from another handle.
    Handle(Handle&& rhs) noexcept
        : handle{std::exchange(rhs.handle, Type{})}, owner{rhs.owner}, dld{rhs.dld} {}

    /// Assign the current handle transferring the ownership from another handle.
    /// Destroys any previously held object.
    Handle& operator=(Handle&& rhs) noexcept {
        Release();
        handle = std::exchange(rhs.handle, Type{});
        owner = rhs.owner;
        dld = rhs.dld;
        return *this;
    }

    /// Destroys the current handle if it existed.
    ~Handle() noexcept {
        Release();
    }

    /// Destroys any held object.
    void reset() noexcept {
        Release();
        handle = Type{};
    }

    /// Returns the address of the held object.
    /// Intended for Vulkan structures that expect a pointer to an array.
    const Type* address() const noexcept {
        return std::addressof(handle);
    }

    /// Returns the held Vulkan handle.
    Type operator*() const noexcept {
        return handle;
    }

    /// Returns true when there's a held object.
    explicit operator bool() const noexcept {
        return handle != Type{};
    }

protected:
    Type handle{};
    OwnerType owner = nullptr;
    const Dispatch* dld = nullptr;

private:
    /// Destroys the held object if it exists.
    void Release() noexcept {
        if (handle) {
            Destroy(OwnerType(owner), Type(handle), *dld);
        }
    }
};

/// Dummy type used to specify a handle has no owner.
struct NoOwner {};

/// Handle without an owning type.
/// Analogue to std::unique_ptr
template <typename Type, typename Dispatch>
class Handle<Type, NoOwner, Dispatch> {
public:
    /// Construct a handle and hold it's ownership.
    explicit Handle(Type handle_, const Dispatch& dld_) noexcept : handle{handle_}, dld{&dld_} {}

    /// Construct an empty handle.
    Handle() noexcept = default;

    /// Copying Vulkan objects is not supported and will never be.
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;

    /// Construct a handle transferring ownership from another handle.
    Handle(Handle&& rhs) noexcept : handle{std::exchange(rhs.handle, nullptr)}, dld{rhs.dld} {}

    /// Assign the current handle transferring the ownership from another handle.
    /// Destroys any previously held object.
    Handle& operator=(Handle&& rhs) noexcept {
        Release();
        handle = std::exchange(rhs.handle, nullptr);
        dld = rhs.dld;
        return *this;
    }

    /// Destroys the current handle if it existed.
    ~Handle() noexcept {
        Release();
    }

    /// Destroys any held object.
    void reset() noexcept {
        Release();
        handle = {};
    }

    /// Returns the address of the held object.
    /// Intended for Vulkan structures that expect a pointer to an array.
    const Type* address() const noexcept {
        return std::addressof(handle);
    }

    /// Returns the held Vulkan handle.
    Type operator*() const noexcept {
        return handle;
    }

    /// Returns true when there's a held object.
    explicit operator bool() const noexcept {
        return handle != Type{};
    }

protected:
    Type handle{};
    const Dispatch* dld = nullptr;

private:
    /// Destroys the held object if it exists.
    void Release() noexcept {
        if (handle) {
            Destroy(handle, *dld);
        }
    }
};

/// Array of a pool allocation.
/// Analogue to std::vector
template <typename AllocationType, typename PoolType>
class PoolAllocations {
public:
    /// Construct an empty allocation.
    PoolAllocations() = default;

    /// Construct an allocation. Errors are reported through IsOutOfPoolMemory().
    explicit PoolAllocations(std::unique_ptr<AllocationType[]> allocations_, std::size_t num_,
                             VkDevice device_, PoolType pool_, const DeviceDispatch& dld_) noexcept
        : allocations{std::move(allocations_)}, num{num_}, device{device_}, pool{pool_},
          dld{&dld_} {}

    /// Copying Vulkan allocations is not supported and will never be.
    PoolAllocations(const PoolAllocations&) = delete;
    PoolAllocations& operator=(const PoolAllocations&) = delete;

    /// Construct an allocation transferring ownership from another allocation.
    PoolAllocations(PoolAllocations&& rhs) noexcept
        : allocations{std::move(rhs.allocations)}, num{rhs.num}, device{rhs.device}, pool{rhs.pool},
          dld{rhs.dld} {}

    /// Assign an allocation transferring ownership from another allocation.
    PoolAllocations& operator=(PoolAllocations&& rhs) noexcept {
        allocations = std::move(rhs.allocations);
        num = rhs.num;
        device = rhs.device;
        pool = rhs.pool;
        dld = rhs.dld;
        return *this;
    }

    /// Returns the number of allocations.
    std::size_t size() const noexcept {
        return num;
    }

    /// Returns a pointer to the array of allocations.
    AllocationType const* data() const noexcept {
        return allocations.get();
    }

    /// Returns the allocation in the specified index.
    /// @pre index < size()
    AllocationType operator[](std::size_t index) const noexcept {
        return allocations[index];
    }

    /// True when a pool fails to construct.
    bool IsOutOfPoolMemory() const noexcept {
        return !device;
    }

    /// Returns the pool the allocations came from.
    PoolType Pool() const noexcept {
        return pool;
    }

private:
    std::unique_ptr<AllocationType[]> allocations;
    std::size_t num = 0;
    VkDevice device = nullptr;
    PoolType pool{};
    const DeviceDispatch* dld = nullptr;
};

using DebugUtilsMessenger = Handle<VkDebugUtilsMessengerEXT, VkInstance, InstanceDispatch>;
using DebugReportCallback = Handle<VkDebugReportCallbackEXT, VkInstance, InstanceDispatch>;
using DescriptorSetLayout = Handle<VkDescriptorSetLayout, VkDevice, DeviceDispatch>;
using DescriptorUpdateTemplate = Handle<VkDescriptorUpdateTemplate, VkDevice, DeviceDispatch>;
using Pipeline = Handle<VkPipeline, VkDevice, DeviceDispatch>;
using PipelineLayout = Handle<VkPipelineLayout, VkDevice, DeviceDispatch>;
using QueryPool = Handle<VkQueryPool, VkDevice, DeviceDispatch>;
using RenderPass = Handle<VkRenderPass, VkDevice, DeviceDispatch>;
using Sampler = Handle<VkSampler, VkDevice, DeviceDispatch>;
using SurfaceKHR = Handle<VkSurfaceKHR, VkInstance, InstanceDispatch>;

using DescriptorSets = PoolAllocations<VkDescriptorSet, VkDescriptorPool>;
using CommandBuffers = PoolAllocations<VkCommandBuffer, VkCommandPool>;

/// Vulkan instance owning handle.
class Instance : public Handle<VkInstance, NoOwner, InstanceDispatch> {
    using Handle<VkInstance, NoOwner, InstanceDispatch>::Handle;

public:
    /// Creates a Vulkan instance.
    /// @throw Exception on initialization error.
    [[nodiscard]] static Instance Create(u32 version, Span<const char*> layers, Span<const char*> extensions,
                           InstanceDispatch& dispatch);

    /// Enumerates physical devices.
    /// @return Physical devices and an empty handle on failure.
    /// @throw Exception on Vulkan error.
    std::vector<VkPhysicalDevice> EnumeratePhysicalDevices() const;

    /// Creates a debug callback messenger.
    /// @throw Exception on creation failure.
    [[nodiscard]] DebugUtilsMessenger CreateDebugUtilsMessenger(
        const VkDebugUtilsMessengerCreateInfoEXT& create_info) const;

    /// Creates a debug report callback.
    /// @throw Exception on creation failure.
    [[nodiscard]] DebugReportCallback CreateDebugReportCallback(
        const VkDebugReportCallbackCreateInfoEXT& create_info) const;

    /// Returns dispatch table.
    const InstanceDispatch& Dispatch() const noexcept {
        return *dld;
    }
};

class Image {
public:
    explicit Image(VkImage handle_, VkImageUsageFlags usage_, VkDevice owner_,
                   VmaAllocator allocator_, VmaAllocation allocation_,
                   const DeviceDispatch& dld_) noexcept
        : handle{handle_}, usage{usage_}, owner{owner_}, allocator{allocator_},
          allocation{allocation_}, dld{&dld_} {}
    Image() = default;

    /// True for an image created without memory (an unbacked sparse image).
    bool IsUnbacked() const noexcept {
        return handle != VK_NULL_HANDLE && allocation == VK_NULL_HANDLE;
    }

    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;

    Image(Image&& rhs) noexcept
        : handle{std::exchange(rhs.handle, VkImage{})}, usage{rhs.usage}, owner{rhs.owner},
          allocator{rhs.allocator}, allocation{rhs.allocation}, dld{rhs.dld},
          recycle_key{std::exchange(rhs.recycle_key, u64{0})},
          borrowed{std::exchange(rhs.borrowed, false)} {}

    Image& operator=(Image&& rhs) noexcept {
        Release();
        handle = std::exchange(rhs.handle, VkImage{});
        usage = rhs.usage;
        owner = rhs.owner;
        allocator = rhs.allocator;
        allocation = rhs.allocation;
        dld = rhs.dld;
        recycle_key = std::exchange(rhs.recycle_key, u64{0});
        borrowed = std::exchange(rhs.borrowed, false);
        return *this;
    }

    /// DUFOLIUM_TEST_IMAGE_SHARE_CONTENT: a handle to the same image that never destroys it
    /// (Release does nothing) and owns no memory (GetMemoryBlock is empty). The owner must
    /// outlive every borrowed copy.
    [[nodiscard]] Image Borrow() const noexcept {
        Image copy;
        copy.handle = handle;
        copy.usage = usage;
        copy.owner = owner;
        copy.allocator = allocator;
        copy.allocation = allocation;
        copy.dld = dld;
        copy.borrowed = true;
        return copy;
    }

    [[nodiscard]] bool IsBorrowed() const noexcept {
        return borrowed;
    }

    /// PERF-45: a non-zero key hands the image and its memory to g_image_recycle_hook on release
    /// instead of destroying them.
    void SetRecycleKey(u64 key) noexcept {
        recycle_key = key;
    }

    ~Image() noexcept {
        Release();
    }

    VkImage operator*() const noexcept {
        return handle;
    }

    void reset() noexcept {
        Release();
        handle = VkImage{};
    }

    explicit operator bool() const noexcept {
        return handle != VkImage{};
    }

    void SetObjectNameEXT(const char* name) const;

    [[nodiscard]] VkImageUsageFlags UsageFlags() const noexcept {
        return usage;
    }

    /// Where the image's memory lies: the block (0 when the image has no memory or a block of
    /// its own), the block's size and the image's part of it.
    struct MemoryBlock {
        u64 block;
        u64 block_size;
        u64 size;
    };
    [[nodiscard]] MemoryBlock GetMemoryBlock() const noexcept;

private:
    void Release() const noexcept;

    VkImage handle{};
    VkImageUsageFlags usage{};
    VkDevice owner = nullptr;
    VmaAllocator allocator = nullptr;
    VmaAllocation allocation = nullptr;
    const DeviceDispatch* dld = nullptr;
    u64 recycle_key = 0;
    bool borrowed = false; ///< Borrow(): Release() leaves the image alone
};

/// PERF-45 (DUFOLIUM_PERF_IMAGE_RECYCLE): takes a released image with a recycle key and its
/// memory for reuse; returns false to have it destroyed as usual.
using ImageRecycleHook = bool (*)(VmaAllocator allocator, VkImage image, VmaAllocation allocation,
                                  VkImageUsageFlags usage, u64 key) noexcept;
inline ImageRecycleHook g_image_recycle_hook = nullptr;

struct MemoryLocation {
    VkDeviceMemory memory{};
    VkDeviceSize offset{};
    u32 memory_type{};
};

class Buffer {
public:
    explicit Buffer(VkBuffer handle_, VkDevice owner_, VmaAllocator allocator_,
                    VmaAllocation allocation_, std::span<u8> mapped_, bool is_coherent_,
                    MemoryLocation location_, const DeviceDispatch& dld_) noexcept
        : handle{handle_}, owner{owner_}, allocator{allocator_},
          allocation{allocation_}, mapped{mapped_}, location{location_},
          is_coherent{is_coherent_}, dld{&dld_} {}
    Buffer() = default;

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    Buffer(Buffer&& rhs) noexcept
        : handle{std::exchange(rhs.handle, VkBuffer{})}, owner{rhs.owner}, allocator{rhs.allocator},
          allocation{rhs.allocation}, mapped{rhs.mapped}, location{rhs.location},
          is_coherent{rhs.is_coherent}, dld{rhs.dld} {}

    Buffer& operator=(Buffer&& rhs) noexcept {
        Release();
        handle = std::exchange(rhs.handle, VkBuffer{});
        owner = rhs.owner;
        allocator = rhs.allocator;
        allocation = rhs.allocation;
        mapped = rhs.mapped;
        location = rhs.location;
        is_coherent = rhs.is_coherent;
        dld = rhs.dld;
        return *this;
    }

    ~Buffer() noexcept {
        Release();
    }

    VkBuffer operator*() const noexcept {
        return handle;
    }

    void reset() noexcept {
        Release();
        handle = VkBuffer{};
    }

    explicit operator bool() const noexcept {
        return handle != VkBuffer{};
    }

    /// Returns the host mapped memory, an empty span otherwise.
    std::span<u8> Mapped() noexcept {
        return mapped;
    }

    std::span<const u8> Mapped() const noexcept {
        return mapped;
    }

    /// Returns true if the buffer is mapped to the host.
    bool IsHostVisible() const noexcept {
        return !mapped.empty();
    }

    /// Returns true if host writes are visible to the device.
    bool IsHostCoherent() const noexcept {
        return is_coherent;
    }

    void Flush() const;

    void Invalidate() const;

    void SetObjectNameEXT(const char* name) const;

    MemoryLocation Location() const noexcept {
        return location;
    }

private:
    void Release() const noexcept;

    VkBuffer handle{};
    VkDevice owner = nullptr;
    VmaAllocator allocator = nullptr;
    VmaAllocation allocation = nullptr;
    std::span<u8> mapped = {};
    MemoryLocation location{};
    bool is_coherent = false;
    const DeviceDispatch* dld = nullptr;
};

class Queue {
public:
    /// Construct an empty queue handle.
    constexpr Queue() noexcept = default;

    /// Construct a queue handle.
    constexpr Queue(VkQueue queue_, const DeviceDispatch& dld_) noexcept
        : queue{queue_}, dld{&dld_} {}

    VkResult Submit(Span<VkSubmitInfo> submit_infos,
                    VkFence fence = VK_NULL_HANDLE) const noexcept {
        if (g_kgsl_driver_work) [[unlikely]] {
            const KgslProbe probe = KgslProbeBegin();
            const VkResult result =
                dld->vkQueueSubmit(queue, submit_infos.size(), submit_infos.data(), fence);
            KgslProbeEnd(KgslObjectClass::Submit, 1, probe);
            return result;
        }
        return dld->vkQueueSubmit(queue, submit_infos.size(), submit_infos.data(), fence);
    }

    /// Submits using VK_KHR_synchronization2 / Vulkan 1.3 vkQueueSubmit2.
    VkResult Submit2(Span<VkSubmitInfo2> submit_infos,
                     VkFence fence = VK_NULL_HANDLE) const noexcept {
        if (g_kgsl_driver_work) [[unlikely]] {
            const KgslProbe probe = KgslProbeBegin();
            const VkResult result =
                dld->vkQueueSubmit2(queue, submit_infos.size(), submit_infos.data(), fence);
            KgslProbeEnd(KgslObjectClass::Submit, 1, probe);
            return result;
        }
        return dld->vkQueueSubmit2(queue, submit_infos.size(), submit_infos.data(), fence);
    }

    VkResult BindSparse(Span<VkBindSparseInfo> bind_infos,
                        VkFence fence = VK_NULL_HANDLE) const noexcept {
        return dld->vkQueueBindSparse(queue, bind_infos.size(), bind_infos.data(), fence);
    }

    VkResult Present(const VkPresentInfoKHR& present_info) const noexcept {
        return dld->vkQueuePresentKHR(queue, &present_info);
    }

private:
    VkQueue queue = nullptr;
    const DeviceDispatch* dld = nullptr;
};

class BufferView : public Handle<VkBufferView, VkDevice, DeviceDispatch> {
    using Handle<VkBufferView, VkDevice, DeviceDispatch>::Handle;

public:
    /// Set object name.
    void SetObjectNameEXT(const char* name) const;
};

class ImageView : public Handle<VkImageView, VkDevice, DeviceDispatch> {
    using Handle<VkImageView, VkDevice, DeviceDispatch>::Handle;

public:
    /// Set object name.
    void SetObjectNameEXT(const char* name) const;
};

class DeviceMemory : public Handle<VkDeviceMemory, VkDevice, DeviceDispatch> {
    using Handle<VkDeviceMemory, VkDevice, DeviceDispatch>::Handle;

public:
    int GetMemoryFdKHR() const;

    /// Set object name.
    void SetObjectNameEXT(const char* name) const;

    u8* Map(VkDeviceSize offset, VkDeviceSize size) const {
        void* data;
        Check(dld->vkMapMemory(owner, handle, offset, size, 0, &data));
        return static_cast<u8*>(data);
    }

    void Unmap() const noexcept {
        dld->vkUnmapMemory(owner, handle);
    }
};

class Fence : public Handle<VkFence, VkDevice, DeviceDispatch> {
    using Handle<VkFence, VkDevice, DeviceDispatch>::Handle;

public:
    /// Set object name.
    void SetObjectNameEXT(const char* name) const;

    VkResult Wait(u64 timeout = (std::numeric_limits<u64>::max)()) const noexcept {
        return dld->vkWaitForFences(owner, 1, &handle, true, timeout);
    }

    VkResult GetStatus() const noexcept {
        return dld->vkGetFenceStatus(owner, handle);
    }

    void Reset() const {
        Check(dld->vkResetFences(owner, 1, &handle));
    }
};

class Framebuffer : public Handle<VkFramebuffer, VkDevice, DeviceDispatch> {
    using Handle<VkFramebuffer, VkDevice, DeviceDispatch>::Handle;

public:
    /// Set object name.
    void SetObjectNameEXT(const char* name) const;
};

class DescriptorPool : public Handle<VkDescriptorPool, VkDevice, DeviceDispatch> {
    using Handle<VkDescriptorPool, VkDevice, DeviceDispatch>::Handle;

public:
    DescriptorSets Allocate(const VkDescriptorSetAllocateInfo& ai) const;

    /// Returns sets to the pool; it must be created with FREE_DESCRIPTOR_SET_BIT.
    void Free(std::span<const VkDescriptorSet> sets) const;

    /// Set object name.
    void SetObjectNameEXT(const char* name) const;
};

class CommandPool : public Handle<VkCommandPool, VkDevice, DeviceDispatch> {
    using Handle<VkCommandPool, VkDevice, DeviceDispatch>::Handle;

public:
    CommandBuffers Allocate(std::size_t num_buffers,
                            VkCommandBufferLevel level = VK_COMMAND_BUFFER_LEVEL_PRIMARY) const;

    /// Set object name.
    void SetObjectNameEXT(const char* name) const;
};

class SwapchainKHR : public Handle<VkSwapchainKHR, VkDevice, DeviceDispatch> {
    using Handle<VkSwapchainKHR, VkDevice, DeviceDispatch>::Handle;

public:
    std::vector<VkImage> GetImages() const;
};

class Event : public Handle<VkEvent, VkDevice, DeviceDispatch> {
    using Handle<VkEvent, VkDevice, DeviceDispatch>::Handle;

public:
    /// Set object name.
    void SetObjectNameEXT(const char* name) const;

    VkResult GetStatus() const noexcept {
        return dld->vkGetEventStatus(owner, handle);
    }
};

class ShaderModule : public Handle<VkShaderModule, VkDevice, DeviceDispatch> {
    using Handle<VkShaderModule, VkDevice, DeviceDispatch>::Handle;

public:
    /// Set object name.
    void SetObjectNameEXT(const char* name) const;
};

class PipelineCache : public Handle<VkPipelineCache, VkDevice, DeviceDispatch> {
    using Handle<VkPipelineCache, VkDevice, DeviceDispatch>::Handle;

public:
    /// Set object name.
    void SetObjectNameEXT(const char* name) const;

    VkResult Read(size_t* size, void* data) const noexcept {
        return dld->vkGetPipelineCacheData(owner, handle, size, data);
    }

    /// Merges `source` (a cache of the same device) into this one.
    VkResult Merge(VkPipelineCache source) const noexcept {
        return dld->vkMergePipelineCaches(owner, handle, 1, &source);
    }
};

class Semaphore : public Handle<VkSemaphore, VkDevice, DeviceDispatch> {
    using Handle<VkSemaphore, VkDevice, DeviceDispatch>::Handle;

public:
    /// Set object name.
    void SetObjectNameEXT(const char* name) const;

    [[nodiscard]] u64 GetCounter() const {
        u64 value;
        Check(dld->vkGetSemaphoreCounterValue(owner, handle, &value));
        return value;
    }

    /**
     * Waits for a timeline semaphore on the host.
     *
     * @param value   Value to wait
     * @param timeout Time in nanoseconds to timeout
     * @return        True on successful wait, false on timeout
     */
    bool Wait(u64 value, u64 timeout = (std::numeric_limits<u64>::max)()) const {
        const VkSemaphoreWaitInfo wait_info{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .pNext = nullptr,
            .flags = 0,
            .semaphoreCount = 1,
            .pSemaphores = &handle,
            .pValues = &value,
        };
        const VkResult result = dld->vkWaitSemaphores(owner, &wait_info, timeout);
        switch (result) {
        case VK_SUCCESS:
            return true;
        case VK_TIMEOUT:
            return false;
        default:
            throw Exception(result);
        }
    }
};

class Device : public Handle<VkDevice, NoOwner, DeviceDispatch> {
    using Handle<VkDevice, NoOwner, DeviceDispatch>::Handle;

public:
    [[nodiscard]] static Device Create(VkPhysicalDevice physical_device,
                                       Span<VkDeviceQueueCreateInfo> queues_ci,
                                       Span<const char*> enabled_extensions, const void* next,
                                       DeviceDispatch& dispatch);

    [[nodiscard]] Queue GetQueue(u32 family_index) const noexcept;

    [[nodiscard]] BufferView CreateBufferView(const VkBufferViewCreateInfo& ci) const;

    [[nodiscard]] ImageView CreateImageView(const VkImageViewCreateInfo& ci) const;

    [[nodiscard]] Semaphore CreateSemaphore() const;

    [[nodiscard]] Semaphore CreateSemaphore(const VkSemaphoreCreateInfo& ci) const;

    [[nodiscard]] Fence CreateFence(const VkFenceCreateInfo& ci) const;

    [[nodiscard]] DescriptorPool CreateDescriptorPool(const VkDescriptorPoolCreateInfo& ci) const;

    [[nodiscard]] RenderPass CreateRenderPass(const VkRenderPassCreateInfo& ci) const;

    [[nodiscard]] RenderPass CreateRenderPass2(const VkRenderPassCreateInfo2& ci) const;

    [[nodiscard]] DescriptorSetLayout CreateDescriptorSetLayout(
        const VkDescriptorSetLayoutCreateInfo& ci) const;

    [[nodiscard]] PipelineCache CreatePipelineCache(const VkPipelineCacheCreateInfo& ci) const;

    [[nodiscard]] PipelineLayout CreatePipelineLayout(const VkPipelineLayoutCreateInfo& ci) const;

    [[nodiscard]] Pipeline CreateGraphicsPipeline(const VkGraphicsPipelineCreateInfo& ci,
                                                  VkPipelineCache cache = {}) const;

    [[nodiscard]] Pipeline CreateComputePipeline(const VkComputePipelineCreateInfo& ci,
                                                 VkPipelineCache cache = {}) const;

    [[nodiscard]] Sampler CreateSampler(const VkSamplerCreateInfo& ci) const;

    [[nodiscard]] Framebuffer CreateFramebuffer(const VkFramebufferCreateInfo& ci) const;

    [[nodiscard]] CommandPool CreateCommandPool(const VkCommandPoolCreateInfo& ci) const;

    [[nodiscard]] DescriptorUpdateTemplate CreateDescriptorUpdateTemplate(
        const VkDescriptorUpdateTemplateCreateInfo& ci) const;

    [[nodiscard]] QueryPool CreateQueryPool(const VkQueryPoolCreateInfo& ci) const;

    [[nodiscard]] ShaderModule CreateShaderModule(const VkShaderModuleCreateInfo& ci) const;

    [[nodiscard]] Event CreateEvent() const;

    [[nodiscard]] SwapchainKHR CreateSwapchainKHR(const VkSwapchainCreateInfoKHR& ci) const;

    [[nodiscard]] DeviceMemory TryAllocateMemory(const VkMemoryAllocateInfo& ai) const noexcept;

    [[nodiscard]] DeviceMemory AllocateMemory(const VkMemoryAllocateInfo& ai) const;

    VkMemoryRequirements GetBufferMemoryRequirements(VkBuffer buffer,
                                                     void* pnext = nullptr) const noexcept;

    VkMemoryRequirements GetImageMemoryRequirements(VkImage image) const noexcept;

    std::vector<VkSparseImageMemoryRequirements> GetImageSparseMemoryRequirements(
        VkImage image) const;

    std::vector<VkPipelineExecutablePropertiesKHR> GetPipelineExecutablePropertiesKHR(
        VkPipeline pipeline) const;

    std::vector<VkPipelineExecutableStatisticKHR> GetPipelineExecutableStatisticsKHR(
        VkPipeline pipeline, u32 executable_index) const;

    /// Name and text of each internal representation (e.g. the driver's IR and ISA).
    std::vector<std::pair<std::string, std::string>>
    GetPipelineExecutableInternalRepresentationsKHR(VkPipeline pipeline,
                                                     u32 executable_index) const;

    void UpdateDescriptorSets(Span<VkWriteDescriptorSet> writes,
                              Span<VkCopyDescriptorSet> copies) const noexcept;

    void UpdateDescriptorSet(VkDescriptorSet set, VkDescriptorUpdateTemplate update_template,
                             const void* data) const noexcept {
        dld->vkUpdateDescriptorSetWithTemplate(handle, set, update_template, data);
    }

    [[nodiscard]] VkDeviceAddress GetBufferDeviceAddress(VkBuffer buffer) const noexcept {
        const VkBufferDeviceAddressInfo info{
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .pNext = nullptr,
            .buffer = buffer,
        };
        return dld->vkGetBufferDeviceAddress(handle, &info);
    }

    [[nodiscard]] VkDeviceSize GetDescriptorSetLayoutSizeEXT(
        VkDescriptorSetLayout layout) const noexcept {
        VkDeviceSize size{};
        dld->vkGetDescriptorSetLayoutSizeEXT(handle, layout, &size);
        return size;
    }

    [[nodiscard]] VkDeviceSize GetDescriptorSetLayoutBindingOffsetEXT(
        VkDescriptorSetLayout layout, u32 binding) const noexcept {
        VkDeviceSize offset{};
        dld->vkGetDescriptorSetLayoutBindingOffsetEXT(handle, layout, binding, &offset);
        return offset;
    }

    void GetDescriptorEXT(const VkDescriptorGetInfoEXT& info, size_t size,
                          void* descriptor) const noexcept {
        dld->vkGetDescriptorEXT(handle, &info, size, descriptor);
    }

    VkResult AcquireNextImageKHR(VkSwapchainKHR swapchain, u64 timeout, VkSemaphore semaphore,
                                 VkFence fence, u32* image_index) const noexcept {
        return dld->vkAcquireNextImageKHR(handle, swapchain, timeout, semaphore, fence,
                                          image_index);
    }

    VkResult WaitIdle() const noexcept {
        return dld->vkDeviceWaitIdle(handle);
    }

    void ResetQueryPool(VkQueryPool query_pool, u32 first, u32 count) const noexcept {
        dld->vkResetQueryPool(handle, query_pool, first, count);
    }

    VkResult GetQueryResults(VkQueryPool query_pool, u32 first, u32 count, std::size_t data_size,
                             void* data, VkDeviceSize stride,
                             VkQueryResultFlags flags) const noexcept {
        return dld->vkGetQueryPoolResults(handle, query_pool, first, count, data_size, data, stride,
                                          flags);
    }
};

class PhysicalDevice {
public:
    constexpr PhysicalDevice() noexcept = default;

    constexpr PhysicalDevice(VkPhysicalDevice physical_device_,
                             const InstanceDispatch& dld_) noexcept
        : physical_device{physical_device_}, dld{&dld_} {}

    constexpr operator VkPhysicalDevice() const noexcept {
        return physical_device;
    }

    VkPhysicalDeviceProperties GetProperties() const noexcept;

    void GetProperties2(VkPhysicalDeviceProperties2&) const noexcept;

    VkPhysicalDeviceFeatures GetFeatures() const noexcept;

    void GetFeatures2(VkPhysicalDeviceFeatures2&) const noexcept;

    VkFormatProperties GetFormatProperties(VkFormat) const noexcept;

    /// What sparse residency the driver gives a 2D image of this format and usage (empty when it
    /// gives none or the call is not loaded).
    std::vector<VkSparseImageFormatProperties> GetSparseImageFormatProperties(
        VkFormat format, VkSampleCountFlagBits samples, VkImageUsageFlags usage) const;

    VkFormatProperties3 GetFormatProperties3(VkFormat) const noexcept;

    std::vector<VkExtensionProperties> EnumerateDeviceExtensionProperties() const;

    std::vector<VkQueueFamilyProperties> GetQueueFamilyProperties() const;

    std::vector<VkPhysicalDeviceToolProperties> GetPhysicalDeviceToolProperties() const;

    /// Matrix shapes and types of VK_KHR_cooperative_matrix; empty when the driver lacks it.
    std::vector<VkCooperativeMatrixPropertiesKHR> GetCooperativeMatrixPropertiesKHR() const;

    bool GetSurfaceSupportKHR(u32 queue_family_index, VkSurfaceKHR) const;

    VkSurfaceCapabilitiesKHR GetSurfaceCapabilitiesKHR(VkSurfaceKHR) const;

    std::vector<VkSurfaceFormatKHR> GetSurfaceFormatsKHR(VkSurfaceKHR) const;

    std::vector<VkPresentModeKHR> GetSurfacePresentModesKHR(VkSurfaceKHR) const;

    VkPhysicalDeviceMemoryProperties2 GetMemoryProperties(
        void* next_structures = nullptr) const noexcept;

private:
    VkPhysicalDevice physical_device = nullptr;
    const InstanceDispatch* dld = nullptr;
};

/// PERF-16 (DUFOLIUM_PERF_DRAW_PROFILE=1 or DUFOLIUM_GPU_PROFILE=1, log only): every command the
/// CommandBuffer wrapper records, counted by kind (VideoCommon::Nx2DrawProfile reports them). Off:
/// one bool test per command.
enum class Nx2Cmd : u32 {
    BeginConditionalRenderingEXT,
    BeginDebugUtilsLabelEXT,
    BeginQuery,
    BeginRenderPass,
    BeginTransformFeedbackEXT,
    BindDescriptorBuffersEXT,
    BindDescriptorSets,
    BindIndexBuffer,
    BindPipeline,
    BindTransformFeedbackBuffersEXT,
    BindVertexBuffers,
    BindVertexBuffers2EXT,
    BlitImage,
    ClearAttachments,
    ClearColorImage,
    CopyBuffer,
    CopyBufferToImage,
    CopyImage,
    CopyImageToBuffer,
    CopyQueryPoolResults,
    Dispatch,
    DispatchIndirect,
    Draw,
    DrawIndexed,
    DrawIndexedIndirect,
    DrawIndexedIndirectCount,
    DrawIndirect,
    DrawIndirectByteCountEXT,
    DrawIndirectCount,
    DrawMeshTasksEXT,
    EndConditionalRenderingEXT,
    EndDebugUtilsLabelEXT,
    EndQuery,
    EndRenderPass,
    EndTransformFeedbackEXT,
    FillBuffer,
    PipelineBarrier,
    PipelineBarrier2,
    PushConstants,
    PushDescriptorSetWithTemplateKHR,
    ResetQueryPool,
    ResolveImage,
    SetAlphaToCoverageEnableEXT,
    SetAlphaToOneEnableEXT,
    SetBlendConstants,
    SetColorBlendEnableEXT,
    SetColorBlendEquationEXT,
    SetColorWriteEnableEXT,
    SetColorWriteMaskEXT,
    SetConservativeRasterizationModeEXT,
    SetCullModeEXT,
    SetDepthBias,
    SetDepthBias2EXT,
    SetDepthBiasEnableEXT,
    SetDepthBounds,
    SetDepthBoundsTestEnableEXT,
    SetDepthClampEnableEXT,
    SetDepthCompareOpEXT,
    SetDepthTestEnableEXT,
    SetDepthWriteEnableEXT,
    SetDescriptorBufferOffsetsEXT,
    SetEvent,
    SetFrontFaceEXT,
    SetLineRasterizationModeEXT,
    SetLineStippleEnableEXT,
    SetLineStippleEXT,
    SetLineWidth,
    SetLogicOpEnableEXT,
    SetLogicOpEXT,
    SetPatchControlPointsEXT,
    SetPrimitiveRestartEnableEXT,
    SetPrimitiveTopologyEXT,
    SetRasterizerDiscardEnableEXT,
    SetScissor,
    SetStencilCompareMask,
    SetStencilOpEXT,
    SetStencilReference,
    SetStencilTestEnableEXT,
    SetStencilWriteMask,
    SetVertexInputEXT,
    SetViewport,
    WaitEvents,
    WriteTimestamp,
    Count,
};
inline constexpr std::array<const char*, static_cast<size_t>(Nx2Cmd::Count)> Nx2CmdNames{
    "BeginConditionalRenderingEXT",
    "BeginDebugUtilsLabelEXT",
    "BeginQuery",
    "BeginRenderPass",
    "BeginTransformFeedbackEXT",
    "BindDescriptorBuffersEXT",
    "BindDescriptorSets",
    "BindIndexBuffer",
    "BindPipeline",
    "BindTransformFeedbackBuffersEXT",
    "BindVertexBuffers",
    "BindVertexBuffers2EXT",
    "BlitImage",
    "ClearAttachments",
    "ClearColorImage",
    "CopyBuffer",
    "CopyBufferToImage",
    "CopyImage",
    "CopyImageToBuffer",
    "CopyQueryPoolResults",
    "Dispatch",
    "DispatchIndirect",
    "Draw",
    "DrawIndexed",
    "DrawIndexedIndirect",
    "DrawIndexedIndirectCount",
    "DrawIndirect",
    "DrawIndirectByteCountEXT",
    "DrawIndirectCount",
    "DrawMeshTasksEXT",
    "EndConditionalRenderingEXT",
    "EndDebugUtilsLabelEXT",
    "EndQuery",
    "EndRenderPass",
    "EndTransformFeedbackEXT",
    "FillBuffer",
    "PipelineBarrier",
    "PipelineBarrier2",
    "PushConstants",
    "PushDescriptorSetWithTemplateKHR",
    "ResetQueryPool",
    "ResolveImage",
    "SetAlphaToCoverageEnableEXT",
    "SetAlphaToOneEnableEXT",
    "SetBlendConstants",
    "SetColorBlendEnableEXT",
    "SetColorBlendEquationEXT",
    "SetColorWriteEnableEXT",
    "SetColorWriteMaskEXT",
    "SetConservativeRasterizationModeEXT",
    "SetCullModeEXT",
    "SetDepthBias",
    "SetDepthBias2EXT",
    "SetDepthBiasEnableEXT",
    "SetDepthBounds",
    "SetDepthBoundsTestEnableEXT",
    "SetDepthClampEnableEXT",
    "SetDepthCompareOpEXT",
    "SetDepthTestEnableEXT",
    "SetDepthWriteEnableEXT",
    "SetDescriptorBufferOffsetsEXT",
    "SetEvent",
    "SetFrontFaceEXT",
    "SetLineRasterizationModeEXT",
    "SetLineStippleEnableEXT",
    "SetLineStippleEXT",
    "SetLineWidth",
    "SetLogicOpEnableEXT",
    "SetLogicOpEXT",
    "SetPatchControlPointsEXT",
    "SetPrimitiveRestartEnableEXT",
    "SetPrimitiveTopologyEXT",
    "SetRasterizerDiscardEnableEXT",
    "SetScissor",
    "SetStencilCompareMask",
    "SetStencilOpEXT",
    "SetStencilReference",
    "SetStencilTestEnableEXT",
    "SetStencilWriteMask",
    "SetVertexInputEXT",
    "SetViewport",
    "WaitEvents",
    "WriteTimestamp",
};
inline bool g_nx2_count_cmds{};
inline std::array<std::atomic<u64>, static_cast<size_t>(Nx2Cmd::Count)> g_nx2_cmd_counts{};

/// PERF-18: what each command does to memory, for the barrier profile and DUFOLIUM_PERF_BARRIER_MERGE.
enum class Nx2CmdClass : u8 {
    State,    ///< Binds, dynamic state, push constants, labels: no memory access of their own
    Draw,     ///< Draws
    Transfer, ///< Buffer and image copies and fills: transfer stage only
    Other,    ///< Everything else that runs work (passes, clears, dispatches, queries, events)
    Barrier,
};
[[nodiscard]] constexpr Nx2CmdClass Nx2ClassOf(Nx2Cmd cmd) noexcept {
    switch (cmd) {
    case Nx2Cmd::Draw:
    case Nx2Cmd::DrawIndexed:
    case Nx2Cmd::DrawIndexedIndirect:
    case Nx2Cmd::DrawIndexedIndirectCount:
    case Nx2Cmd::DrawIndirect:
    case Nx2Cmd::DrawIndirectByteCountEXT:
    case Nx2Cmd::DrawIndirectCount:
    case Nx2Cmd::DrawMeshTasksEXT:
        return Nx2CmdClass::Draw;
    case Nx2Cmd::CopyBuffer:
    case Nx2Cmd::CopyBufferToImage:
    case Nx2Cmd::CopyImage:
    case Nx2Cmd::CopyImageToBuffer:
    case Nx2Cmd::FillBuffer:
        return Nx2CmdClass::Transfer;
    case Nx2Cmd::PipelineBarrier:
    case Nx2Cmd::PipelineBarrier2:
        return Nx2CmdClass::Barrier;
    case Nx2Cmd::BeginDebugUtilsLabelEXT:
    case Nx2Cmd::EndDebugUtilsLabelEXT:
    case Nx2Cmd::BindDescriptorBuffersEXT:
    case Nx2Cmd::BindDescriptorSets:
    case Nx2Cmd::BindIndexBuffer:
    case Nx2Cmd::BindPipeline:
    case Nx2Cmd::BindTransformFeedbackBuffersEXT:
    case Nx2Cmd::BindVertexBuffers:
    case Nx2Cmd::BindVertexBuffers2EXT:
    case Nx2Cmd::PushConstants:
    case Nx2Cmd::PushDescriptorSetWithTemplateKHR:
    case Nx2Cmd::SetDescriptorBufferOffsetsEXT:
        return Nx2CmdClass::State;
    default:
        // The Set* dynamic state commands are state as well.
        return static_cast<u32>(cmd) >= static_cast<u32>(Nx2Cmd::SetAlphaToCoverageEnableEXT) &&
                       static_cast<u32>(cmd) <= static_cast<u32>(Nx2Cmd::SetViewport) &&
                       cmd != Nx2Cmd::SetEvent
                   ? Nx2CmdClass::State
                   : Nx2CmdClass::Other;
    }
}

/// DUFOLIUM_PERF_BARRIER_MERGE=1 (PERF-18), set once at device creation.
inline bool g_nx2_barrier_merge{};

/// A command was recorded in `handle` (vulkan_wrapper.cpp; only with the profile or the merge).
void Nx2TrackCmd(Nx2Cmd cmd, VkCommandBuffer handle) noexcept;
/// The command buffer `handle` begins: forget what was recorded in it.
void Nx2TrackBegin(VkCommandBuffer handle) noexcept;

inline void Nx2CountCmd(Nx2Cmd cmd, VkCommandBuffer handle) noexcept {
    if (g_nx2_count_cmds) [[unlikely]] {
        g_nx2_cmd_counts[static_cast<size_t>(cmd)].fetch_add(1, std::memory_order_relaxed);
    }
    if ((g_nx2_count_cmds || g_nx2_barrier_merge) && Nx2ClassOf(cmd) != Nx2CmdClass::Barrier)
        [[unlikely]] {
        Nx2TrackCmd(cmd, handle);
    }
}

/// Log only (with the draw profile's command counts): push-constant calls whose bytes equal
/// what the same command buffer and layout already hold at that offset.
inline std::atomic<u64> g_nx2_push_same{};
inline std::atomic<u64> g_nx2_push_same_bytes{};
inline void Nx2NotePush(VkCommandBuffer handle, VkPipelineLayout layout, u32 offset, u32 size,
                        const void* values) noexcept {
    if (!g_nx2_count_cmds) [[likely]] {
        return;
    }
    struct Shadow {
        VkCommandBuffer handle{};
        VkPipelineLayout layout{};
        std::array<u8, 256> bytes{};
        std::array<bool, 256> known{};
    };
    static thread_local Shadow shadow;
    if (offset + size > shadow.bytes.size()) {
        return;
    }
    if (shadow.handle != handle || shadow.layout != layout) {
        shadow.handle = handle;
        shadow.layout = layout;
        shadow.known.fill(false);
    }
    bool same = true;
    for (u32 i = 0; i < size; ++i) {
        const u8 byte = static_cast<const u8*>(values)[i];
        same = same && shadow.known[offset + i] && shadow.bytes[offset + i] == byte;
        shadow.bytes[offset + i] = byte;
        shadow.known[offset + i] = true;
    }
    if (same) {
        g_nx2_push_same.fetch_add(1, std::memory_order_relaxed);
        g_nx2_push_same_bytes.fetch_add(size, std::memory_order_relaxed);
    }
}

/// One barrier site and shape (PERF-18).
struct Nx2BarrierKey {
    const char* file{};
    u32 line{};
    bool in_pass{};
    u8 since{};   ///< Recorded since the last barrier in the command buffer: bit 0 draws, bit 1
                  ///< transfers, bit 2 other work
    u8 kinds{};   ///< bit 0 memory, bit 1 buffer, bit 2 image barriers
    bool dropped{}; ///< Not recorded (DUFOLIUM_PERF_BARRIER_MERGE)
    u32 src_stage{};
    u32 dst_stage{};
    u32 src_access{};
    u32 dst_access{};
    bool operator==(const Nx2BarrierKey&) const = default;
};
/// A barrier at `file:line` is about to be recorded in `handle`: counts it under the profile and
/// returns false when the merge finds it redundant (vulkan_wrapper.cpp).
bool Nx2FilterBarrier(VkCommandBuffer handle, const char* file, u32 line,
                      VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                      VkAccessFlags src_access, VkAccessFlags dst_access, u8 kinds) noexcept;
/// The counts since the last call.
std::vector<std::pair<Nx2BarrierKey, u64>> Nx2TakeBarriers();

class CommandBuffer {
public:
    CommandBuffer() noexcept = default;

    explicit CommandBuffer(VkCommandBuffer handle_, const DeviceDispatch& dld_) noexcept
        : handle{handle_}, dld{&dld_} {}

    const VkCommandBuffer* address() const noexcept {
        return &handle;
    }

    VkCommandBuffer operator*() const noexcept {
        return handle;
    }
    void Begin(const VkCommandBufferBeginInfo& begin_info) const {
        if (g_nx2_count_cmds || g_nx2_barrier_merge) [[unlikely]] {
            Nx2TrackBegin(handle);
        }
        Check(dld->vkBeginCommandBuffer(handle, &begin_info));
        if (g_kgsl_driver_work) [[unlikely]] {
            KgslRecordingBegin();
        }
    }

    void End() const {
        Check(dld->vkEndCommandBuffer(handle));
        if (g_kgsl_driver_work) [[unlikely]] {
            KgslRecordingEnd();
        }
    }

    void BeginRenderPass(const VkRenderPassBeginInfo& renderpass_bi,
                         VkSubpassContents contents) const noexcept {
        Nx2CountCmd(Nx2Cmd::BeginRenderPass, handle), dld->vkCmdBeginRenderPass(handle, &renderpass_bi, contents);
    }

    void EndRenderPass() const noexcept {
        Nx2CountCmd(Nx2Cmd::EndRenderPass, handle), dld->vkCmdEndRenderPass(handle);
    }

    void BeginQuery(VkQueryPool query_pool, u32 query, VkQueryControlFlags flags) const noexcept {
        Nx2CountCmd(Nx2Cmd::BeginQuery, handle), dld->vkCmdBeginQuery(handle, query_pool, query, flags);
    }

    void EndQuery(VkQueryPool query_pool, u32 query) const noexcept {
        Nx2CountCmd(Nx2Cmd::EndQuery, handle), dld->vkCmdEndQuery(handle, query_pool, query);
    }

    void ResetQueryPool(VkQueryPool query_pool, u32 first, u32 count) const noexcept {
        Nx2CountCmd(Nx2Cmd::ResetQueryPool, handle), dld->vkCmdResetQueryPool(handle, query_pool, first, count);
    }

    void WriteTimestamp(VkPipelineStageFlagBits stage, VkQueryPool query_pool,
                        u32 query) const noexcept {
        Nx2CountCmd(Nx2Cmd::WriteTimestamp, handle), dld->vkCmdWriteTimestamp(handle, stage, query_pool, query);
    }

    void BindDescriptorSets(VkPipelineBindPoint bind_point, VkPipelineLayout layout, u32 first,
                            Span<VkDescriptorSet> sets, Span<u32> dynamic_offsets) const noexcept {
        Nx2CountCmd(Nx2Cmd::BindDescriptorSets, handle), dld->vkCmdBindDescriptorSets(handle, bind_point, layout, first, sets.size(), sets.data(),
                                     dynamic_offsets.size(), dynamic_offsets.data());
    }

    void PushDescriptorSetWithTemplateKHR(VkDescriptorUpdateTemplate update_template,
                                          VkPipelineLayout layout, u32 set,
                                          const void* data) const noexcept {
        Nx2CountCmd(Nx2Cmd::PushDescriptorSetWithTemplateKHR, handle), dld->vkCmdPushDescriptorSetWithTemplateKHR(handle, update_template, layout, set, data);
    }

    void BindPipeline(VkPipelineBindPoint bind_point, VkPipeline pipeline) const noexcept {
        Nx2CountCmd(Nx2Cmd::BindPipeline, handle), dld->vkCmdBindPipeline(handle, bind_point, pipeline);
    }

    void BindIndexBuffer(VkBuffer buffer, VkDeviceSize offset,
                         VkIndexType index_type) const noexcept {
        Nx2CountCmd(Nx2Cmd::BindIndexBuffer, handle), dld->vkCmdBindIndexBuffer(handle, buffer, offset, index_type);
    }

    void BindVertexBuffers(u32 first, u32 count, const VkBuffer* buffers,
                           const VkDeviceSize* offsets) const noexcept {
        Nx2CountCmd(Nx2Cmd::BindVertexBuffers, handle), dld->vkCmdBindVertexBuffers(handle, first, count, buffers, offsets);
    }

    void BindVertexBuffer(u32 binding, VkBuffer buffer, VkDeviceSize offset) const noexcept {
        BindVertexBuffers(binding, 1, &buffer, &offset);
    }

    void Draw(u32 vertex_count, u32 instance_count, u32 first_vertex,
              u32 first_instance) const noexcept {
        Nx2CountCmd(Nx2Cmd::Draw, handle), dld->vkCmdDraw(handle, vertex_count, instance_count, first_vertex, first_instance);
    }

    void DrawIndexed(u32 index_count, u32 instance_count, u32 first_index, u32 vertex_offset,
                     u32 first_instance) const noexcept {
        Nx2CountCmd(Nx2Cmd::DrawIndexed, handle), dld->vkCmdDrawIndexed(handle, index_count, instance_count, first_index, vertex_offset,
                              first_instance);
    }

    void DrawIndirect(VkBuffer src_buffer, VkDeviceSize src_offset, u32 draw_count,
                      u32 stride) const noexcept {
        Nx2CountCmd(Nx2Cmd::DrawIndirect, handle), dld->vkCmdDrawIndirect(handle, src_buffer, src_offset, draw_count, stride);
    }

    void DrawIndexedIndirect(VkBuffer src_buffer, VkDeviceSize src_offset, u32 draw_count,
                             u32 stride) const noexcept {
        Nx2CountCmd(Nx2Cmd::DrawIndexedIndirect, handle), dld->vkCmdDrawIndexedIndirect(handle, src_buffer, src_offset, draw_count, stride);
    }

    void DrawMeshTasksEXT(u32 group_count_x, u32 group_count_y, u32 group_count_z) const noexcept {
        Nx2CountCmd(Nx2Cmd::DrawMeshTasksEXT, handle), dld->vkCmdDrawMeshTasksEXT(handle, group_count_x, group_count_y, group_count_z);
    }

    void DrawIndirectCount(VkBuffer src_buffer, VkDeviceSize src_offset, VkBuffer count_buffer,
                           VkDeviceSize count_offset, u32 draw_count, u32 stride) const noexcept {
        Nx2CountCmd(Nx2Cmd::DrawIndirectCount, handle), dld->vkCmdDrawIndirectCount(handle, src_buffer, src_offset, count_buffer, count_offset,
                                    draw_count, stride);
    }

    void DrawIndexedIndirectCount(VkBuffer src_buffer, VkDeviceSize src_offset,
                                  VkBuffer count_buffer, VkDeviceSize count_offset, u32 draw_count,
                                  u32 stride) const noexcept {
        Nx2CountCmd(Nx2Cmd::DrawIndexedIndirectCount, handle), dld->vkCmdDrawIndexedIndirectCount(handle, src_buffer, src_offset, count_buffer,
                                           count_offset, draw_count, stride);
    }

    void DrawIndirectByteCountEXT(u32 instance_count, u32 first_instance, VkBuffer counter_buffer,
                                  VkDeviceSize counter_buffer_offset, u32 counter_offset,
                                  u32 stride) {
        Nx2CountCmd(Nx2Cmd::DrawIndirectByteCountEXT, handle), dld->vkCmdDrawIndirectByteCountEXT(handle, instance_count, first_instance, counter_buffer,
                                           counter_buffer_offset, counter_offset, stride);
    }

    void ClearAttachments(Span<VkClearAttachment> attachments,
                          Span<VkClearRect> rects) const noexcept {
        Nx2CountCmd(Nx2Cmd::ClearAttachments, handle), dld->vkCmdClearAttachments(handle, attachments.size(), attachments.data(), rects.size(),
                                   rects.data());
    }

    void ClearColorImage(VkImage image, VkImageLayout layout, VkClearColorValue color,
                         Span<VkImageSubresourceRange> ranges) {
        Nx2CountCmd(Nx2Cmd::ClearColorImage, handle), dld->vkCmdClearColorImage(handle, image, layout, &color, ranges.size(), ranges.data());
    }

    void BlitImage(VkImage src_image, VkImageLayout src_layout, VkImage dst_image,
                   VkImageLayout dst_layout, Span<VkImageBlit> regions,
                   VkFilter filter) const noexcept {
        Nx2CountCmd(Nx2Cmd::BlitImage, handle), dld->vkCmdBlitImage(handle, src_image, src_layout, dst_image, dst_layout, regions.size(),
                            regions.data(), filter);
    }

    void ResolveImage(VkImage src_image, VkImageLayout src_layout, VkImage dst_image,
                      VkImageLayout dst_layout, Span<VkImageResolve> regions) {
        Nx2CountCmd(Nx2Cmd::ResolveImage, handle), dld->vkCmdResolveImage(handle, src_image, src_layout, dst_image, dst_layout, regions.size(),
                               regions.data());
    }

    void Dispatch(u32 x, u32 y, u32 z) const noexcept {
        Nx2CountCmd(Nx2Cmd::Dispatch, handle), dld->vkCmdDispatch(handle, x, y, z);
    }

    void DispatchIndirect(VkBuffer indirect_buffer, VkDeviceSize offset) const noexcept {
        Nx2CountCmd(Nx2Cmd::DispatchIndirect, handle), dld->vkCmdDispatchIndirect(handle, indirect_buffer, offset);
    }

    void PipelineBarrier(VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
                         VkDependencyFlags dependency_flags, Span<VkMemoryBarrier> memory_barriers,
                         Span<VkBufferMemoryBarrier> buffer_barriers,
                         Span<VkImageMemoryBarrier> image_barriers,
                         std::source_location location = std::source_location::current()) const noexcept {
        if (g_nx2_count_cmds || g_nx2_barrier_merge) [[unlikely]] {
            VkAccessFlags src_access{};
            VkAccessFlags dst_access{};
            for (const auto& barrier : memory_barriers) {
                src_access |= barrier.srcAccessMask;
                dst_access |= barrier.dstAccessMask;
            }
            for (const auto& barrier : buffer_barriers) {
                src_access |= barrier.srcAccessMask;
                dst_access |= barrier.dstAccessMask;
            }
            for (const auto& barrier : image_barriers) {
                src_access |= barrier.srcAccessMask;
                dst_access |= barrier.dstAccessMask;
            }
            const u8 kinds = static_cast<u8>((memory_barriers.empty() ? 0 : 1) |
                                             (buffer_barriers.empty() ? 0 : 2) |
                                             (image_barriers.empty() ? 0 : 4));
            if (!Nx2FilterBarrier(handle, location.file_name(), location.line(), src_stage_mask,
                                  dst_stage_mask, src_access, dst_access, kinds)) {
                return;
            }
        }
        static constexpr u32 MaxBarriers = 16;
        if (dld->vkCmdPipelineBarrier2 && memory_barriers.size() <= MaxBarriers &&
            buffer_barriers.size() <= MaxBarriers && image_barriers.size() <= MaxBarriers) {
            const auto src_stage_mask2 = static_cast<VkPipelineStageFlags2>(src_stage_mask);
            const auto dst_stage_mask2 = static_cast<VkPipelineStageFlags2>(dst_stage_mask);

            std::array<VkMemoryBarrier2, MaxBarriers> memory_barriers2;
            for (u32 i = 0; i < memory_barriers.size(); ++i) {
                memory_barriers2[i] = VkMemoryBarrier2{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = src_stage_mask2,
                    .srcAccessMask = static_cast<VkAccessFlags2>(memory_barriers[i].srcAccessMask),
                    .dstStageMask = dst_stage_mask2,
                    .dstAccessMask = static_cast<VkAccessFlags2>(memory_barriers[i].dstAccessMask),
                };
            }
            std::array<VkBufferMemoryBarrier2, MaxBarriers> buffer_barriers2;
            for (u32 i = 0; i < buffer_barriers.size(); ++i) {
                const auto& barrier = buffer_barriers[i];
                buffer_barriers2[i] = VkBufferMemoryBarrier2{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = src_stage_mask2,
                    .srcAccessMask = static_cast<VkAccessFlags2>(barrier.srcAccessMask),
                    .dstStageMask = dst_stage_mask2,
                    .dstAccessMask = static_cast<VkAccessFlags2>(barrier.dstAccessMask),
                    .srcQueueFamilyIndex = barrier.srcQueueFamilyIndex,
                    .dstQueueFamilyIndex = barrier.dstQueueFamilyIndex,
                    .buffer = barrier.buffer,
                    .offset = barrier.offset,
                    .size = barrier.size,
                };
            }
            std::array<VkImageMemoryBarrier2, MaxBarriers> image_barriers2;
            for (u32 i = 0; i < image_barriers.size(); ++i) {
                const auto& barrier = image_barriers[i];
                image_barriers2[i] = VkImageMemoryBarrier2{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .pNext = nullptr,
                    .srcStageMask = src_stage_mask2,
                    .srcAccessMask = static_cast<VkAccessFlags2>(barrier.srcAccessMask),
                    .dstStageMask = dst_stage_mask2,
                    .dstAccessMask = static_cast<VkAccessFlags2>(barrier.dstAccessMask),
                    .oldLayout = barrier.oldLayout,
                    .newLayout = barrier.newLayout,
                    .srcQueueFamilyIndex = barrier.srcQueueFamilyIndex,
                    .dstQueueFamilyIndex = barrier.dstQueueFamilyIndex,
                    .image = barrier.image,
                    .subresourceRange = barrier.subresourceRange,
                };
            }
            const VkDependencyInfo dependency_info{
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .pNext = nullptr,
                .dependencyFlags = dependency_flags,
                .memoryBarrierCount = memory_barriers.size(),
                .pMemoryBarriers = memory_barriers2.data(),
                .bufferMemoryBarrierCount = buffer_barriers.size(),
                .pBufferMemoryBarriers = buffer_barriers2.data(),
                .imageMemoryBarrierCount = image_barriers.size(),
                .pImageMemoryBarriers = image_barriers2.data(),
            };
            Nx2CountCmd(Nx2Cmd::PipelineBarrier2, handle), dld->vkCmdPipelineBarrier2(handle, &dependency_info);
            return;
        }
        Nx2CountCmd(Nx2Cmd::PipelineBarrier, handle), dld->vkCmdPipelineBarrier(handle, src_stage_mask, dst_stage_mask, dependency_flags,
                                  memory_barriers.size(), memory_barriers.data(),
                                  buffer_barriers.size(), buffer_barriers.data(),
                                  image_barriers.size(), image_barriers.data());
    }

    void PipelineBarrier(VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
                         VkDependencyFlags dependency_flags = 0,
                         std::source_location location = std::source_location::current()) const noexcept {
        PipelineBarrier(src_stage_mask, dst_stage_mask, dependency_flags, {}, {}, {}, location);
    }

    void PipelineBarrier(VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
                         VkDependencyFlags dependency_flags,
                         const VkMemoryBarrier& memory_barrier,
                         std::source_location location = std::source_location::current()) const noexcept {
        PipelineBarrier(src_stage_mask, dst_stage_mask, dependency_flags, memory_barrier, {}, {}, location);
    }

    void PipelineBarrier(VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
                         VkDependencyFlags dependency_flags,
                         const VkBufferMemoryBarrier& buffer_barrier,
                         std::source_location location = std::source_location::current()) const noexcept {
        PipelineBarrier(src_stage_mask, dst_stage_mask, dependency_flags, {}, buffer_barrier, {}, location);
    }

    void PipelineBarrier(VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
                         VkDependencyFlags dependency_flags,
                         const VkImageMemoryBarrier& image_barrier,
                         std::source_location location = std::source_location::current()) const noexcept {
        PipelineBarrier(src_stage_mask, dst_stage_mask, dependency_flags, {}, {}, image_barrier, location);
    }

    void BindDescriptorBuffersEXT(Span<VkDescriptorBufferBindingInfoEXT> bindings) const noexcept {
        Nx2CountCmd(Nx2Cmd::BindDescriptorBuffersEXT, handle), dld->vkCmdBindDescriptorBuffersEXT(handle, bindings.size(), bindings.data());
    }

    void SetDescriptorBufferOffsetsEXT(VkPipelineBindPoint bind_point, VkPipelineLayout layout,
                                       u32 first_set, Span<u32> buffer_indices,
                                       Span<VkDeviceSize> offsets) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetDescriptorBufferOffsetsEXT, handle), dld->vkCmdSetDescriptorBufferOffsetsEXT(handle, bind_point, layout, first_set,
                                                buffer_indices.size(), buffer_indices.data(),
                                                offsets.data());
    }

    void CopyBufferToImage(VkBuffer src_buffer, VkImage dst_image, VkImageLayout dst_image_layout,
                           Span<VkBufferImageCopy> regions) const noexcept {
        Nx2CountCmd(Nx2Cmd::CopyBufferToImage, handle), dld->vkCmdCopyBufferToImage(handle, src_buffer, dst_image, dst_image_layout, regions.size(),
                                    regions.data());
    }

    void CopyBuffer(VkBuffer src_buffer, VkBuffer dst_buffer,
                    Span<VkBufferCopy> regions) const noexcept {
        Nx2CountCmd(Nx2Cmd::CopyBuffer, handle), dld->vkCmdCopyBuffer(handle, src_buffer, dst_buffer, regions.size(), regions.data());
    }

    void CopyImage(VkImage src_image, VkImageLayout src_layout, VkImage dst_image,
                   VkImageLayout dst_layout, Span<VkImageCopy> regions) const noexcept {
        Nx2CountCmd(Nx2Cmd::CopyImage, handle), dld->vkCmdCopyImage(handle, src_image, src_layout, dst_image, dst_layout, regions.size(),
                            regions.data());
    }

    void CopyImageToBuffer(VkImage src_image, VkImageLayout src_layout, VkBuffer dst_buffer,
                           Span<VkBufferImageCopy> regions) const noexcept {
        Nx2CountCmd(Nx2Cmd::CopyImageToBuffer, handle), dld->vkCmdCopyImageToBuffer(handle, src_image, src_layout, dst_buffer, regions.size(),
                                    regions.data());
    }

    void CopyQueryPoolResults(VkQueryPool query_pool, u32 first_query, u32 query_count,
                              VkBuffer dst_buffer, VkDeviceSize dst_offset, VkDeviceSize stride,
                              VkQueryResultFlags flags) const noexcept {
        Nx2CountCmd(Nx2Cmd::CopyQueryPoolResults, handle), dld->vkCmdCopyQueryPoolResults(handle, query_pool, first_query, query_count, dst_buffer,
                                       dst_offset, stride, flags);
    }

    void FillBuffer(VkBuffer dst_buffer, VkDeviceSize dst_offset, VkDeviceSize size,
                    u32 data) const noexcept {
        Nx2CountCmd(Nx2Cmd::FillBuffer, handle), dld->vkCmdFillBuffer(handle, dst_buffer, dst_offset, size, data);
    }

    void PushConstants(VkPipelineLayout layout, VkShaderStageFlags flags, u32 offset, u32 size,
                       const void* values) const noexcept {
        Nx2NotePush(handle, layout, offset, size, values);
        Nx2CountCmd(Nx2Cmd::PushConstants, handle), dld->vkCmdPushConstants(handle, layout, flags, offset, size, values);
    }

    template <typename T>
        requires std::is_trivially_copyable_v<T>
    void PushConstants(VkPipelineLayout layout, VkShaderStageFlags flags, const T& data) const noexcept {
        Nx2NotePush(handle, layout, 0, u32(sizeof(T)), std::addressof(data));
        Nx2CountCmd(Nx2Cmd::PushConstants, handle), dld->vkCmdPushConstants(handle, layout, flags, 0, u32(sizeof(T)), std::addressof(data));
    }

    void SetViewport(u32 first, Span<VkViewport> viewports) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetViewport, handle), dld->vkCmdSetViewport(handle, first, viewports.size(), viewports.data());
    }

    void SetScissor(u32 first, Span<VkRect2D> scissors) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetScissor, handle), dld->vkCmdSetScissor(handle, first, scissors.size(), scissors.data());
    }

    void SetBlendConstants(const float blend_constants[4]) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetBlendConstants, handle), dld->vkCmdSetBlendConstants(handle, blend_constants);
    }

    void SetStencilCompareMask(VkStencilFaceFlags face_mask, u32 compare_mask) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetStencilCompareMask, handle), dld->vkCmdSetStencilCompareMask(handle, face_mask, compare_mask);
    }

    void SetStencilReference(VkStencilFaceFlags face_mask, u32 reference) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetStencilReference, handle), dld->vkCmdSetStencilReference(handle, face_mask, reference);
    }

    void SetStencilWriteMask(VkStencilFaceFlags face_mask, u32 write_mask) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetStencilWriteMask, handle), dld->vkCmdSetStencilWriteMask(handle, face_mask, write_mask);
    }

    void SetDepthBias(float constant_factor, float clamp, float slope_factor) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetDepthBias, handle), dld->vkCmdSetDepthBias(handle, constant_factor, clamp, slope_factor);
    }

    void SetDepthBias(float constant_factor, float clamp, float slope_factor,
                      VkDepthBiasRepresentationInfoEXT* extra) const noexcept {
        VkDepthBiasInfoEXT info{
            .sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT,
            .pNext = extra,
            .depthBiasConstantFactor = constant_factor,
            .depthBiasClamp = clamp,
            .depthBiasSlopeFactor = slope_factor,
        };
        Nx2CountCmd(Nx2Cmd::SetDepthBias2EXT, handle), dld->vkCmdSetDepthBias2EXT(handle, &info);
    }

    void SetDepthBounds(float min_depth_bounds, float max_depth_bounds) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetDepthBounds, handle), dld->vkCmdSetDepthBounds(handle, min_depth_bounds, max_depth_bounds);
    }

    void SetEvent(VkEvent event, VkPipelineStageFlags stage_flags) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetEvent, handle), dld->vkCmdSetEvent(handle, event, stage_flags);
    }

    void WaitEvents(Span<VkEvent> events, VkPipelineStageFlags src_stage_mask,
                    VkPipelineStageFlags dst_stage_mask, Span<VkMemoryBarrier> memory_barriers,
                    Span<VkBufferMemoryBarrier> buffer_barriers,
                    Span<VkImageMemoryBarrier> image_barriers) const noexcept {
        Nx2CountCmd(Nx2Cmd::WaitEvents, handle), dld->vkCmdWaitEvents(handle, events.size(), events.data(), src_stage_mask, dst_stage_mask,
                             memory_barriers.size(), memory_barriers.data(), buffer_barriers.size(),
                             buffer_barriers.data(), image_barriers.size(), image_barriers.data());
    }

    void BindVertexBuffers2EXT(u32 first_binding, u32 binding_count, const VkBuffer* buffers,
                               const VkDeviceSize* offsets, const VkDeviceSize* sizes,
                               const VkDeviceSize* strides) const noexcept {
        Nx2CountCmd(Nx2Cmd::BindVertexBuffers2EXT, handle), dld->vkCmdBindVertexBuffers2EXT(handle, first_binding, binding_count, buffers, offsets,
                                        sizes, strides);
    }

    void SetCullModeEXT(VkCullModeFlags cull_mode) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetCullModeEXT, handle), dld->vkCmdSetCullModeEXT(handle, cull_mode);
    }

    void SetDepthBoundsTestEnableEXT(bool enable) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetDepthBoundsTestEnableEXT, handle), dld->vkCmdSetDepthBoundsTestEnableEXT(handle, enable ? VK_TRUE : VK_FALSE);
    }

    void SetDepthCompareOpEXT(VkCompareOp compare_op) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetDepthCompareOpEXT, handle), dld->vkCmdSetDepthCompareOpEXT(handle, compare_op);
    }

    void SetDepthTestEnableEXT(bool enable) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetDepthTestEnableEXT, handle), dld->vkCmdSetDepthTestEnableEXT(handle, enable ? VK_TRUE : VK_FALSE);
    }

    void SetDepthWriteEnableEXT(bool enable) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetDepthWriteEnableEXT, handle), dld->vkCmdSetDepthWriteEnableEXT(handle, enable ? VK_TRUE : VK_FALSE);
    }

    void SetPrimitiveRestartEnableEXT(bool enable) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetPrimitiveRestartEnableEXT, handle), dld->vkCmdSetPrimitiveRestartEnableEXT(handle, enable ? VK_TRUE : VK_FALSE);
    }

    void SetRasterizerDiscardEnableEXT(bool enable) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetRasterizerDiscardEnableEXT, handle), dld->vkCmdSetRasterizerDiscardEnableEXT(handle, enable ? VK_TRUE : VK_FALSE);
    }

    void SetConservativeRasterizationModeEXT(VkConservativeRasterizationModeEXT mode) const noexcept
    {
        Nx2CountCmd(Nx2Cmd::SetConservativeRasterizationModeEXT, handle), dld->vkCmdSetConservativeRasterizationModeEXT(handle, mode);
    }

    void SetLineRasterizationModeEXT(VkLineRasterizationModeEXT mode) const noexcept
    {
        Nx2CountCmd(Nx2Cmd::SetLineRasterizationModeEXT, handle), dld->vkCmdSetLineRasterizationModeEXT(handle, mode);
    }

    void SetLineStippleEnableEXT(bool enable) const noexcept
    {
        Nx2CountCmd(Nx2Cmd::SetLineStippleEnableEXT, handle), dld->vkCmdSetLineStippleEnableEXT(handle, enable ? VK_TRUE : VK_FALSE);
    }

    void SetLineStippleEXT(u32 factor, u16 pattern) const noexcept
    {
        Nx2CountCmd(Nx2Cmd::SetLineStippleEXT, handle), dld->vkCmdSetLineStippleEXT(handle, factor, pattern);
    }

    void SetDepthBiasEnableEXT(bool enable) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetDepthBiasEnableEXT, handle), dld->vkCmdSetDepthBiasEnableEXT(handle, enable ? VK_TRUE : VK_FALSE);
    }

    void SetLogicOpEnableEXT(bool enable) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetLogicOpEnableEXT, handle), dld->vkCmdSetLogicOpEnableEXT(handle, enable ? VK_TRUE : VK_FALSE);
    }

    void SetAlphaToCoverageEnableEXT(bool enable) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetAlphaToCoverageEnableEXT, handle), dld->vkCmdSetAlphaToCoverageEnableEXT(handle, enable ? VK_TRUE : VK_FALSE);
    }

    void SetAlphaToOneEnableEXT(bool enable) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetAlphaToOneEnableEXT, handle), dld->vkCmdSetAlphaToOneEnableEXT(handle, enable ? VK_TRUE : VK_FALSE);
    }

    void SetDepthClampEnableEXT(bool enable) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetDepthClampEnableEXT, handle), dld->vkCmdSetDepthClampEnableEXT(handle, enable ? VK_TRUE : VK_FALSE);
    }

    void SetFrontFaceEXT(VkFrontFace front_face) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetFrontFaceEXT, handle), dld->vkCmdSetFrontFaceEXT(handle, front_face);
    }

    void SetLogicOpEXT(VkLogicOp logic_op) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetLogicOpEXT, handle), dld->vkCmdSetLogicOpEXT(handle, logic_op);
    }

    void SetPatchControlPointsEXT(uint32_t patch_control_points) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetPatchControlPointsEXT, handle), dld->vkCmdSetPatchControlPointsEXT(handle, patch_control_points);
    }

    void SetColorWriteMaskEXT(u32 first, Span<VkColorComponentFlags> masks) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetColorWriteMaskEXT, handle), dld->vkCmdSetColorWriteMaskEXT(handle, first, masks.size(), masks.data());
    }

    void SetColorWriteEnableEXT(Span<VkBool32> enables) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetColorWriteEnableEXT, handle), dld->vkCmdSetColorWriteEnableEXT(handle, enables.size(), enables.data());
    }

    void SetColorBlendEnableEXT(u32 first, Span<VkBool32> enables) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetColorBlendEnableEXT, handle), dld->vkCmdSetColorBlendEnableEXT(handle, first, enables.size(), enables.data());
    }

    void SetColorBlendEquationEXT(u32 first,
                                  Span<VkColorBlendEquationEXT> equations) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetColorBlendEquationEXT, handle), dld->vkCmdSetColorBlendEquationEXT(handle, first, equations.size(), equations.data());
    }

    void SetLineWidth(float line_width) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetLineWidth, handle), dld->vkCmdSetLineWidth(handle, line_width);
    }

    void SetPrimitiveTopologyEXT(VkPrimitiveTopology primitive_topology) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetPrimitiveTopologyEXT, handle), dld->vkCmdSetPrimitiveTopologyEXT(handle, primitive_topology);
    }

    void SetStencilOpEXT(VkStencilFaceFlags face_mask, VkStencilOp fail_op, VkStencilOp pass_op,
                         VkStencilOp depth_fail_op, VkCompareOp compare_op) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetStencilOpEXT, handle), dld->vkCmdSetStencilOpEXT(handle, face_mask, fail_op, pass_op, depth_fail_op, compare_op);
    }

    void SetStencilTestEnableEXT(bool enable) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetStencilTestEnableEXT, handle), dld->vkCmdSetStencilTestEnableEXT(handle, enable ? VK_TRUE : VK_FALSE);
    }

    void SetVertexInputEXT(
        vk::Span<VkVertexInputBindingDescription2EXT> bindings,
        vk::Span<VkVertexInputAttributeDescription2EXT> attributes) const noexcept {
        Nx2CountCmd(Nx2Cmd::SetVertexInputEXT, handle), dld->vkCmdSetVertexInputEXT(handle, bindings.size(), bindings.data(), attributes.size(),
                                    attributes.data());
    }

    void BindTransformFeedbackBuffersEXT(u32 first, u32 count, const VkBuffer* buffers,
                                         const VkDeviceSize* offsets,
                                         const VkDeviceSize* sizes) const noexcept {
        Nx2CountCmd(Nx2Cmd::BindTransformFeedbackBuffersEXT, handle), dld->vkCmdBindTransformFeedbackBuffersEXT(handle, first, count, buffers, offsets, sizes);
    }

    void BeginTransformFeedbackEXT(u32 first_counter_buffer, u32 counter_buffers_count,
                                   const VkBuffer* counter_buffers,
                                   const VkDeviceSize* counter_buffer_offsets) const noexcept {
        Nx2CountCmd(Nx2Cmd::BeginTransformFeedbackEXT, handle), dld->vkCmdBeginTransformFeedbackEXT(handle, first_counter_buffer, counter_buffers_count,
                                            counter_buffers, counter_buffer_offsets);
    }

    void EndTransformFeedbackEXT(u32 first_counter_buffer, u32 counter_buffers_count,
                                 const VkBuffer* counter_buffers,
                                 const VkDeviceSize* counter_buffer_offsets) const noexcept {
        Nx2CountCmd(Nx2Cmd::EndTransformFeedbackEXT, handle), dld->vkCmdEndTransformFeedbackEXT(handle, first_counter_buffer, counter_buffers_count,
                                          counter_buffers, counter_buffer_offsets);
    }

    void BeginConditionalRenderingEXT(
        const VkConditionalRenderingBeginInfoEXT& info) const noexcept {
        Nx2CountCmd(Nx2Cmd::BeginConditionalRenderingEXT, handle), dld->vkCmdBeginConditionalRenderingEXT(handle, &info);
    }

    void EndConditionalRenderingEXT() const noexcept {
        Nx2CountCmd(Nx2Cmd::EndConditionalRenderingEXT, handle), dld->vkCmdEndConditionalRenderingEXT(handle);
    }

    void BeginDebugUtilsLabelEXT(const char* label, std::span<float, 4> color) const noexcept {
        const VkDebugUtilsLabelEXT label_info{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
            .pNext = nullptr,
            .pLabelName = label,
            .color{color[0], color[1], color[2], color[3]},
        };
        Nx2CountCmd(Nx2Cmd::BeginDebugUtilsLabelEXT, handle), dld->vkCmdBeginDebugUtilsLabelEXT(handle, &label_info);
    }

    void EndDebugUtilsLabelEXT() const noexcept {
        Nx2CountCmd(Nx2Cmd::EndDebugUtilsLabelEXT, handle), dld->vkCmdEndDebugUtilsLabelEXT(handle);
    }

private:
    VkCommandBuffer handle;
    const DeviceDispatch* dld;
};

u32 AvailableVersion(const InstanceDispatch& dld) noexcept;

std::optional<std::vector<VkExtensionProperties>> EnumerateInstanceExtensionProperties(
    const InstanceDispatch& dld);

std::optional<std::vector<VkLayerProperties>> EnumerateInstanceLayerProperties(
    const InstanceDispatch& dld);

std::string GetDriverName(VkPhysicalDeviceDriverProperties driver);

} // namespace Vulkan::vk
