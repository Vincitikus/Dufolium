// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <vector>

#include "common/common_types.h"

namespace Vulkan {

class MasterSemaphore;

/**
 * Handles a pool of resources protected by fences. Manages resource overflow allocating more
 * resources.
 */
class ResourcePool {
public:
    explicit ResourcePool() = default;
    explicit ResourcePool(MasterSemaphore& master_semaphore, size_t grow_step);
    /// Starts with first_step resources and doubles the capacity up to grow_step per page.
    explicit ResourcePool(MasterSemaphore& master_semaphore, size_t grow_step, size_t first_step);

    virtual ~ResourcePool() = default;

    ResourcePool& operator=(ResourcePool&&) noexcept = default;
    ResourcePool(ResourcePool&&) noexcept = default;

    ResourcePool& operator=(const ResourcePool&) = default;
    ResourcePool(const ResourcePool&) = default;

    /// Resources allocated so far (log only).
    [[nodiscard]] size_t ResourceCount() const noexcept {
        return ticks.size();
    }

protected:
    size_t CommitResource();

    /// The latest tick any resource was committed at (0 if none was).
    [[nodiscard]] u64 LastUseTick() const noexcept;

    /// DUFOLIUM_TEST_PIPELINE_HEAP_METER: heap bytes of the tick list.
    [[nodiscard]] size_t TickHeapBytes() const noexcept {
        return ticks.capacity() * sizeof(u64);
    }

    [[nodiscard]] MasterSemaphore* Semaphore() const noexcept {
        return master_semaphore;
    }

    /// Called when a chunk of resources have to be allocated.
    virtual void Allocate(size_t begin, size_t end) = 0;

    /// DUFOLIUM_TEST_CMDBUF_TRIM_S: take the lowest free resource instead of the next one after
    /// the last taken, so the last pages go unused once the load that grew them is over.
    void SetLowestFirst(bool on) noexcept {
        lowest_first = on;
    }

    /// True when the GPU is done with every resource in [begin, end).
    [[nodiscard]] bool RangeFree(size_t begin, size_t end) const noexcept;

    /// Forgets the last count resources (the caller destroys them first).
    void DropTail(size_t count) noexcept;

private:
    /// Manages pool overflow allocating new resources.
    size_t ManageOverflow();

    /// Allocates a new page of resources.
    void Grow();

    MasterSemaphore* master_semaphore{};
    size_t grow_step = 0;     ///< Number of new resources created after an overflow
    size_t first_step = 0;    ///< Size of the first page when non-zero (then doubling)
    size_t hint_iterator = 0; ///< Hint to where the next free resources is likely to be found
    bool lowest_first = false; ///< DUFOLIUM_TEST_CMDBUF_TRIM_S
    std::vector<u64> ticks;   ///< Ticks for each resource
};

} // namespace Vulkan
