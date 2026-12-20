// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <memory>
#include <shared_mutex>
#include <span>
#include <vector>

#include "shader_recompiler/shader_info.h"
#include "video_core/renderer_vulkan/vk_resource_pool.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class Scheduler;

struct DescriptorBank;

struct DescriptorBankInfo {
    [[nodiscard]] bool IsSuperset(const DescriptorBankInfo& subset) const noexcept;

    u32 uniform_buffers{}; ///< Number of uniform buffer descriptors
    u32 storage_buffers{}; ///< Number of storage buffer descriptors
    u32 texture_buffers{}; ///< Number of texture buffer descriptors
    u32 image_buffers{};   ///< Number of image buffer descriptors
    u32 textures{};        ///< Number of texture descriptors
    u32 images{};          ///< Number of image descriptors
    u32 sampled_images{};  ///< Number of sampled image descriptors (without a sampler)
    u32 samplers{};        ///< Number of sampler descriptors
    s32 score{};           ///< Number of descriptors in total
};

/// Sets handed out as one chunk, taken from one or more pools of a bank.
struct DescriptorChunk {
    std::vector<vk::DescriptorSets> parts; ///< Empty: no sets (Commit retries)
    size_t begin{}; ///< First resource index the chunk covers
    size_t count{}; ///< Sets the chunk covers

    [[nodiscard]] bool Empty() const noexcept {
        return parts.empty();
    }

    [[nodiscard]] VkDescriptorSet operator[](size_t index) const noexcept {
        for (const vk::DescriptorSets& part : parts) {
            if (index < part.size()) {
                return part[index];
            }
            index -= part.size();
        }
        return VK_NULL_HANDLE;
    }
};

class DescriptorAllocator final : public ResourcePool {
    friend class DescriptorPool;

public:
    explicit DescriptorAllocator() = default;
    ~DescriptorAllocator() override;

    DescriptorAllocator& operator=(DescriptorAllocator&&) noexcept;
    DescriptorAllocator(DescriptorAllocator&&) noexcept = default;

    DescriptorAllocator& operator=(const DescriptorAllocator&) = delete;
    DescriptorAllocator(const DescriptorAllocator&) = delete;

    /// Returns VK_NULL_HANDLE when no set could be allocated (no pool has room and none can be
    /// made); the caller drops the draw or dispatch that would read it.
    VkDescriptorSet Commit();

    /// DUFOLIUM_TEST_DESCRIPTOR_IDLE_TRIM_S, on the thread that calls Commit: hands every set to
    /// the bank like Release, to be freed once the GPU passed the current tick, and keeps the
    /// chunks empty so Commit allocates them again on the next use.
    void Trim() noexcept;

    /// DUFOLIUM_TEST_DESCRIPTOR_IDLE_TRIM_S=<seconds> (a test, read once; 0 or unset: off).
    [[nodiscard]] static u64 IdleTrimSeconds();

    /// DUFOLIUM_TEST_PIPELINE_HEAP_METER: heap bytes of the chunk and tick lists.
    [[nodiscard]] size_t HeapBytes() const noexcept {
        return sets.capacity() * sizeof(DescriptorChunk) + TickHeapBytes();
    }

private:
    explicit DescriptorAllocator(const Device& device_, MasterSemaphore& master_semaphore_,
                                 DescriptorBank& bank_, VkDescriptorSetLayout layout_);

    void Allocate(size_t begin, size_t end) override;

    DescriptorChunk AllocateDescriptors(size_t count);

    /// Hands every set to the bank, to be freed once the GPU passed their last use.
    void Release() noexcept;

    const Device* device{};
    DescriptorBank* bank{};
    VkDescriptorSetLayout layout{};

    std::vector<DescriptorChunk> sets;
    size_t touched{}; ///< Highest set index committed so far, plus one
};

class PipelineLayoutCache;

class DescriptorPool {
public:
    explicit DescriptorPool(const Device& device, Scheduler& scheduler);
    ~DescriptorPool();

    DescriptorPool& operator=(const DescriptorPool&) = delete;
    DescriptorPool(const DescriptorPool&) = delete;

    DescriptorAllocator Allocator(const Device& device, Scheduler& scheduler, VkDescriptorSetLayout layout, std::span<const Shader::Info> infos);
    DescriptorAllocator Allocator(const Device& device, Scheduler& scheduler, VkDescriptorSetLayout layout, const Shader::Info& info);
    DescriptorAllocator Allocator(const Device& device, Scheduler& scheduler, VkDescriptorSetLayout layout, const DescriptorBankInfo& info);

    struct CollectStats {
        u64 pools{};
        u64 pools_with_room{};
        u64 sets_pending{};
        u64 allocations_failed{};
        u64 pools_destroyed{}; ///< Since start (DUFOLIUM_DESTROY_EMPTY_POOLS)
        u64 sets_in_use{};     ///< Sets handed to allocators (pending release included)
        u64 sets_capacity{};   ///< maxSets summed over pools
        u64 allocators{};      ///< Allocators holding sets
        u64 sets_reserved{};   ///< Sets those allocators hold
        u64 sets_touched{};    ///< Of those, sets they committed at least once
        u64 first_chunk{};     ///< DUFOLIUM_DESCRIPTOR_FIRST_CHUNK (0: off)
        u64 trim_allocators{}; ///< Since start: trims that returned sets (IDLE_TRIM_S)
        u64 trim_sets{};       ///< Since start: sets those trims returned
        u64 trim_reallocated{}; ///< Since start: sets Commit allocated again into empty chunks
        u64 banks{};           ///< Banks (pool kinds by descriptor counts)
        u64 small_pools_made{}; ///< Since start (DUFOLIUM_TEST_DESCRIPTOR_POOL_SETS)
    };

    /// DUFOLIUM_TEST_SHARED_PIPELINE_LAYOUTS: graphics pipeline layouts shared by descriptor
    /// layout. Null when the switch is off.
    [[nodiscard]] PipelineLayoutCache* LayoutCache() noexcept {
        return layout_cache.get();
    }

    /// Counts a presented frame (with DUFOLIUM_DESTROY_EMPTY_POOLS=1, a pool empty for 600 of
    /// them is destroyed by Collect).
    void TickFrame() noexcept;

    /// Frees the released sets the GPU is done with (gpu_tick passed their last use).
    CollectStats Collect(u64 gpu_tick);

private:
    std::unique_ptr<PipelineLayoutCache> layout_cache;
    DescriptorBank& Bank(const Device& device, const DescriptorBankInfo& reqs);
    std::shared_mutex banks_mutex;
    std::vector<DescriptorBankInfo> bank_infos;
    std::vector<std::unique_ptr<DescriptorBank>> banks;
};

} // namespace Vulkan
