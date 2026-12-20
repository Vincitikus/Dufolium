// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <source_location>
#include <span>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/vulkan_common/vma.h"

namespace Vulkan {

    class Device;

struct AllocationCensusSite {
    const char* file_name{};
    u32 line{};
    u64 bytes{};
    u64 allocations{};
};

struct AllocationCensusTotals {
    std::vector<AllocationCensusSite> sites{};
    u64 total_bytes{};
    u64 total_allocations{};
    u64 unknown_bytes{};
    u64 unknown_allocations{};
    u32 registered_sites{};
};

void TagAllocationForCensus(VmaAllocationCreateInfo& alloc_ci,
                            const std::source_location& location);
void NoteAllocationCreatedForCensus(const VmaAllocationInfo& alloc_info);
void NoteAllocationFreedForCensus(const VmaAllocationInfo& alloc_info);
AllocationCensusTotals ReadAllocationCensusTotals(size_t max_sites);
/// Device memory of the released images waiting for reuse (PERF-45 recycling), from any
/// allocation site; 0 with recycling off.
u64 ReadRecycledImageBytes();
/// The census's allocated bytes over all sites (no sort, no copy).
u64 ReadAllocationCensusBytes();

/// DUFOLIUM_TEST_VMA_SLACK_PINS=<MiB> (meter Q14b, log only, default off): the VMA unused block
/// space, in bytes, at or above which the census describes what the blocks with slack hold; 0
/// when the switch is off. Read once (boot echo).
u64 VmaSlackPinsThresholdBytes();
/// Meter Q14b: VMA's unused block space in all pools, in bytes (one vmaCalculateStatistics).
u64 VmaUnusedBlockBytes(VmaAllocator allocator);
/// Meter Q14b: what the default-pool blocks with a quarter or more unused hold (live allocations
/// by kind, usage and allocation site; sizes; the blocks with the most unused), from VMA's
/// detailed map. Walks every allocation under VMA's locks: a meter lap only.
std::string DescribeVmaSlackPins(VmaAllocator allocator);

/// Hints and requirements for the backing memory type of a commit
    enum class MemoryUsage {
        DeviceLocal, ///< Requests device local host visible buffer, falling back to device local memory.
        Upload,      ///< Requires a host visible memory type optimized for CPU to GPU uploads
        Download,    ///< Requires a host visible memory type optimized for GPU to CPU readbacks
        Stream,      ///< Requests device local host visible buffer, falling back host memory.
    };

    template<typename F>
    void ForEachDeviceLocalHostVisibleHeap(const Device &device, F &&f) {
        auto memory_props = device.GetPhysical().GetMemoryProperties().memoryProperties;
        for (size_t i = 0; i < memory_props.memoryTypeCount; i++) {
            auto &memory_type = memory_props.memoryTypes[i];
            if ((memory_type.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                (memory_type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                f(memory_type.heapIndex, memory_props.memoryHeaps[memory_type.heapIndex]);
            }
        }
    }

/// Ownership handle of a memory commitment (real VMA allocation).
    class MemoryCommit {
    public:
        MemoryCommit() noexcept = default;

        MemoryCommit(VmaAllocator allocator, VmaAllocation allocation,
                     const VmaAllocationInfo &info) noexcept;

        ~MemoryCommit();

        MemoryCommit(const MemoryCommit &) = delete;

        MemoryCommit &operator=(const MemoryCommit &) = delete;

        MemoryCommit(MemoryCommit &&) noexcept;

        MemoryCommit &operator=(MemoryCommit &&) noexcept;

        [[nodiscard]] std::span<u8> Map();

        [[nodiscard]] std::span<const u8> Map() const;

        void Unmap();

        explicit operator bool() const noexcept { return allocation != nullptr; }

        VkDeviceMemory Memory() const noexcept { return memory; }

        VkDeviceSize Offset() const noexcept { return offset; }

        VkDeviceSize Size() const noexcept { return size; }

        VmaAllocation Allocation() const noexcept { return allocation; }

    private:
        void Release();

        VmaAllocator allocator{};   ///< VMA allocator
        VmaAllocation allocation{};  ///< VMA allocation handle
        VkDeviceMemory memory{};      ///< Underlying VkDeviceMemory chosen by VMA
        VkDeviceSize offset{};      ///< Offset of this allocation inside VkDeviceMemory
        VkDeviceSize size{};        ///< Size of the allocation
        void *mapped_ptr{};  ///< Optional persistent mapped pointer
    };

/// Memory allocator container.
/// Allocates and releases memory allocations on demand.
    class MemoryAllocator {
    public:
        /**
         * Construct memory allocator
         *
         * @param device_  Device to allocate from
         *
         * @throw vk::Exception on failure
         */
        explicit MemoryAllocator(const Device &device_);

        ~MemoryAllocator();

        MemoryAllocator &operator=(const MemoryAllocator &) = delete;

        MemoryAllocator(const MemoryAllocator &) = delete;

        /// The VMA allocator, for a buffer whose memory is not VMA's (vk::Buffer with no
        /// allocation destroys only the buffer).
        [[nodiscard]] VmaAllocator GetVmaAllocator() const noexcept {
            return allocator;
        }

        /// `dedicated`: own device memory, returned to the driver on destruction (short-lived
        /// images would otherwise leave holes in the shared blocks).
    vk::Image CreateImage(const VkImageCreateInfo& ci, bool dedicated = false,
                          std::source_location location = std::source_location::current()) const;

        /// PERF-45: destroys the images waiting for reuse, so their memory goes back to the
        /// driver now (system memory is low). Nothing to do with image recycling off.
    void ReleaseRecycledImages() const;

        /// CreateImage, but a null image instead of an exception when there is no memory for it.
    vk::Image TryCreateImage(const VkImageCreateInfo& ci, bool dedicated = false,
                             std::source_location location =
                                 std::source_location::current()) const;

        /// A sparse resident image with nothing bound (reads return zero, writes are dropped), or
        /// a null image when the device can't make one.
        /// aliased: its sparse blocks may share memory (VK_IMAGE_CREATE_SPARSE_ALIASED_BIT).
    vk::Image CreateUnbackedImage(
        const VkImageCreateInfo& ci, bool aliased = false,
        std::source_location location = std::source_location::current()) const;

        /// Device memory to bind to part of a sparse resource. Null when there is none left.
        /// Device-local buffers in their own VMA pool; false when it doesn't apply or failed.
        bool CreateBufferInSeparatePool(const VkBufferCreateInfo& ci, MemoryUsage usage,
                                        const VmaAllocationCreateInfo& alloc_ci, VkBuffer& handle,
                                        VmaAllocation& allocation,
                                    VmaAllocationInfo& alloc_info,
                                    std::source_location location =
                                        std::source_location::current()) const;

        VmaAllocation AllocateSparseMemory(const VkMemoryRequirements &requirements,
                                       VkDeviceMemory &memory, VkDeviceSize &offset,
                                       std::source_location location =
                                           std::source_location::current()) const;

        void FreeSparseMemory(VmaAllocation allocation) const;

        /// Counts the images that did not fit the device memory budget (made anyway, in host
        /// memory or with nothing bound): the texture cache collects harder when it grows.
        u32 MemoryPressureEvents() const noexcept {
            return pressure_events.load(std::memory_order_relaxed);
        }

        /// Counts the images that could not be made at all (no memory left anywhere): the
        /// texture cache collects aggressively when it grows.
        u32 FailedImages() const noexcept {
            return failed_images.load(std::memory_order_relaxed);
        }

    u64 TakeSpilledBytes() const noexcept {
        return spill_pending.exchange(0, std::memory_order_relaxed);
    }

    vk::Buffer CreateBuffer(const VkBufferCreateInfo& ci, MemoryUsage usage,
                            std::source_location location =
                                std::source_location::current()) const;

    /// CreateBuffer for StagingBufferPool: with DUFOLIUM_TEST_STAGING_POOL, in a pool of its own.
    vk::Buffer CreateStagingBuffer(const VkBufferCreateInfo& ci, MemoryUsage usage,
                                   std::source_location location =
                                       std::source_location::current()) const;

    vk::Buffer CreateBuffer(const VkBufferCreateInfo& ci, MemoryUsage usage,
                            VkDeviceSize min_alignment,
                            std::source_location location =
                                std::source_location::current()) const;

        /**
         * Commits a memory with the specified requirements.
         *
         * @param requirements Requirements returned from a Vulkan call.
         * @param usage        Indicates how the memory will be used.
         *
         * @returns A memory commit.
         */
    MemoryCommit Commit(const VkMemoryRequirements& requirements, MemoryUsage usage,
                        std::source_location location = std::source_location::current());

        /// Commits memory required by the buffer and binds it (for buffers created outside VMA).
    MemoryCommit Commit(const vk::Buffer& buffer, MemoryUsage usage,
                        std::source_location location = std::source_location::current());

    private:
        static bool IsAutoUsage(VmaMemoryUsage u) noexcept {
            switch (u) {
                case VMA_MEMORY_USAGE_AUTO:
                case VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE:
                case VMA_MEMORY_USAGE_AUTO_PREFER_HOST:
                    return true;
                default:
                    return false;
            }
        }

        /// CreateImage's fallbacks; the image is left null when the result is an error.
        /// may_fail: the caller handles VK_ERROR_OUT_OF_DEVICE_MEMORY (see UsesUnbackedFallback).
    VkResult AllocateImage(const VkImageCreateInfo& ci, bool dedicated, bool may_fail,
                           vk::Image& image, std::source_location location) const;
    void NoteHostPlacement(VmaAllocation allocation, VkDeviceSize size, bool is_image) const;
    vk::Buffer CreateBufferIn(const VkBufferCreateInfo& ci, MemoryUsage usage, bool staging,
                              std::source_location location) const;
    /// DUFOLIUM_TEST_STAGING_POOL: staging buffers in their own VMA pool; false when it doesn't
    /// apply or failed.
    bool CreateBufferInStagingPool(const VkBufferCreateInfo& ci, MemoryUsage usage,
                                   const VmaAllocationCreateInfo& alloc_ci, VkBuffer& handle,
                                   VmaAllocation& allocation, VmaAllocationInfo& alloc_info,
                                   std::source_location location) const;

        const Device &device;                              ///< Device handle.
        VmaAllocator allocator;                           ///< VMA allocator.
        const VkPhysicalDeviceMemoryProperties properties; ///< Physical device memory properties.
        VkDeviceSize buffer_image_granularity;            ///< Adjacent buffer/image granularity
        u32 valid_memory_types{~0u};
        mutable std::atomic<u32> pressure_events{0};
        mutable std::atomic<u32> failed_images{0};
        mutable std::atomic<u64> spill_pending{0};
        mutable std::atomic<u64> spilled_bytes{0};
        mutable std::atomic<u32> spill_logged{0};
        mutable std::atomic<s64> last_spill_log{0};
        mutable std::mutex buffer_type_mutex;
        /// Memory type of device-local buffers by usage and flags (CreateBufferInSeparatePool).
        mutable std::unordered_map<u64, u32> buffer_memory_types;
        /// Memory type of staging buffers by memory usage and buffer usage
        /// (CreateBufferInStagingPool).
        mutable std::unordered_map<u64, u32> staging_memory_types;
    };

    /// Logs VMA's blocks and allocations per memory type, and each heap's budget.
    void LogMemoryStatistics(const Device& device);

} // namespace Vulkan
