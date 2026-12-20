// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <span>
#include <vector>

#include "common/switch_use.h"
#include "common/common_types.h"
#include "common/logging.h"
#include <ranges>
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/renderer_vulkan/vk_resource_pool.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vk_enum_string_helper.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

// Prefer small grow rates to avoid saturating the descriptor pool with barely used pipelines
constexpr size_t SETS_GROW_RATE = 16;
constexpr s32 SCORE_THRESHOLD = 3;

struct DescriptorBank {
    struct Pool {
        vk::DescriptorPool handle;
        u32 room{};     ///< Sets it can still give (a lower bound once it reported fragmentation)
        u32 capacity{}; ///< maxSets
        u32 in_use{};   ///< Sets handed out and not yet freed (released ones count)
        u64 last_use_frame{}; ///< Frame of the last allocation, or of the free that emptied it
    };
    struct Released {
        VkDescriptorPool pool{};
        std::vector<VkDescriptorSet> sets;
        u64 tick{}; ///< Last use of the sets
    };

    DescriptorBankInfo info;
    std::mutex mutex; ///< Guards pools and released (pool allocation and free are host-synced)
    std::vector<Pool> pools;
    std::vector<Released> released;
};

namespace {
std::atomic<u64> allocations_failed{};
std::atomic<bool> failure_logged{};
std::atomic<u64> current_frame{1};
std::atomic<u64> pools_destroyed{};
std::atomic<u64> live_allocators{};
std::atomic<u64> live_sets_reserved{};
std::atomic<u64> live_sets_touched{};
std::atomic<u64> trim_allocators{};
std::atomic<u64> trim_sets{};
std::atomic<u64> trim_reallocated{};

constexpr u64 EMPTY_POOL_FRAMES = 600;

/// DUFOLIUM_DESTROY_EMPTY_POOLS=1: Collect destroys pools that held no set for 600 frames.
bool DestroyEmptyPools() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_DESTROY_EMPTY_POOLS");
        const bool on = value != nullptr && value[0] == '1';
        if (on) {
            Common::SwitchUse::Arm(Common::SwitchUse::Id::DestroyEmptyPools);
        }
        LOG_INFO(Render_Vulkan, "Destroy empty descriptor pools: {}",
                 on ? "on (DUFOLIUM_DESTROY_EMPTY_POOLS=1)" : "off (default)");
        return on;
    }();
    return enabled;
}

/// DUFOLIUM_DESCRIPTOR_FIRST_CHUNK=<n> (1 to 15): an allocator's first chunk has n sets instead
/// of 16, and each later chunk doubles its capacity up to 16. Default 2 since DUF-163 A1 (T-162:
/// descriptor pools 1,103 at 9,855 pipelines, half of T-161's 0.25 a pipeline); =0 or =16: off.
size_t DescriptorFirstChunk() {
    static const size_t chunk = [] {
        const char* const value = std::getenv("DUFOLIUM_DESCRIPTOR_FIRST_CHUNK");
        const long parsed = value != nullptr ? std::strtol(value, nullptr, 10) : 2;
        const size_t result =
            parsed > 0 && parsed < static_cast<long>(SETS_GROW_RATE) ? static_cast<size_t>(parsed) : 0;
        if (result != 0) {
            LOG_INFO(Render_Vulkan, "Descriptor first chunk: {} sets, doubling to {} ({})", result,
                     SETS_GROW_RATE,
                     value != nullptr ? "DUFOLIUM_DESCRIPTOR_FIRST_CHUNK" : "default");
        } else {
            LOG_INFO(Render_Vulkan,
                     "Descriptor first chunk: off, {} sets (DUFOLIUM_DESCRIPTOR_FIRST_CHUNK)",
                     SETS_GROW_RATE);
        }
        return result;
    }();
    return chunk;
}

/// DUFOLIUM_TEST_DESCRIPTOR_POOL_SETS=<n> (1 up to the device's sets per pool - 1): a bank's
/// first pool, and every pool of a bank whose sets hold 16 or more descriptors, is made with
/// maxSets n instead of the device's sets per pool. Unset or 0: off (device value).
u32 DescriptorPoolSets(u32 device_sets) {
    static const u32 sets = [device_sets] {
        const char* const value = std::getenv("DUFOLIUM_TEST_DESCRIPTOR_POOL_SETS");
        const long parsed = value != nullptr ? std::strtol(value, nullptr, 10) : 0;
        const u32 result = parsed > 0 && parsed < static_cast<long>(device_sets)
                               ? static_cast<u32>(parsed)
                               : 0;
        if (result != 0) {
            LOG_INFO(Render_Vulkan,
                     "Descriptor pool sets: {} for a bank's first pool and banks scoring 16+, "
                     "{} otherwise (DUFOLIUM_TEST_DESCRIPTOR_POOL_SETS)",
                     result, device_sets);
        } else {
            LOG_INFO(Render_Vulkan,
                     "Descriptor pool sets: off, {} per pool (DUFOLIUM_TEST_DESCRIPTOR_POOL_SETS "
                     "unset or 0)",
                     device_sets);
        }
        return result;
    }();
    return sets;
}

constexpr s32 SMALL_POOL_MIN_SCORE = 16;
std::atomic<u64> small_pools_made{};

/// Returns sets to their pool. Called with the bank's mutex held.
void ReturnSets(DescriptorBank::Pool& pool, std::span<const VkDescriptorSet> sets) {
    pool.handle.Free(sets);
    const u32 count = static_cast<u32>(sets.size());
    pool.in_use -= std::min(pool.in_use, count);
    pool.room += count;
    if (pool.in_use == 0) {
        // A pool with nothing allocated has no fragmentation left.
        pool.room = pool.capacity;
        pool.last_use_frame = current_frame.load(std::memory_order_relaxed);
    }
}

/// Frees the released sets whose last use the GPU passed. Called with bank.mutex held.
void FreeReleased(DescriptorBank& bank, u64 gpu_tick) {
    std::erase_if(bank.released, [&](const DescriptorBank::Released& entry) {
        if (entry.tick > gpu_tick) {
            return false;
        }
        const auto it = std::ranges::find_if(bank.pools, [&](const DescriptorBank::Pool& pool) {
            return *pool.handle == entry.pool;
        });
        if (it != bank.pools.end()) {
            ReturnSets(*it, entry.sets);
        }
        return true;
    });
}
} // Anonymous namespace

bool DescriptorBankInfo::IsSuperset(const DescriptorBankInfo& subset) const noexcept {
    return uniform_buffers >= subset.uniform_buffers && storage_buffers >= subset.storage_buffers &&
           texture_buffers >= subset.texture_buffers && image_buffers >= subset.image_buffers &&
           textures >= subset.textures && images >= subset.images &&
           sampled_images >= subset.sampled_images && samplers >= subset.samplers;
}

template <typename Descriptors>
static u32 Accumulate(const Descriptors& descriptors) {
    u32 count = 0;
    for (const auto& descriptor : descriptors) {
        count += descriptor.count;
    }
    return count;
}

static DescriptorBankInfo MakeBankInfo(std::span<const Shader::Info> infos) {
    DescriptorBankInfo bank;
    for (const Shader::Info& info : infos) {
        bank.uniform_buffers += Accumulate(info.constant_buffer_descriptors);
        bank.storage_buffers += Accumulate(info.storage_buffers_descriptors) +
                                (info.route_miss_counter_words != 0 ? 1 : 0); // ROUTE_MISS_LOG
        bank.texture_buffers += Accumulate(info.texture_buffer_descriptors);
        bank.image_buffers += Accumulate(info.image_buffer_descriptors);
        bank.textures += Accumulate(info.texture_descriptors);
        bank.images += Accumulate(info.image_descriptors);
    }
    bank.score = bank.uniform_buffers + bank.storage_buffers + bank.texture_buffers +
                 bank.image_buffers + bank.textures + bank.images;
    return bank;
}

/// Adds a pool to the bank. Returns VK_SUCCESS, or the driver's error (no throw).
static VkResult AllocatePool(const Device& device, DescriptorBank& bank) {
    std::array<VkDescriptorPoolSize, 8> pool_sizes;
    size_t pool_cursor{};
    const u32 device_sets = device.GetSetsPerPool();
    const u32 small_sets = DescriptorPoolSets(device_sets);
    const bool small = small_sets != 0 &&
                       (bank.pools.empty() || bank.info.score >= SMALL_POOL_MIN_SCORE);
    const u32 sets_per_pool = small ? small_sets : device_sets;
    const auto add = [&](VkDescriptorType type, u32 count) {
        if (count > 0) {
            pool_sizes[pool_cursor++] = {
                .type = type,
                .descriptorCount = count * sets_per_pool,
            };
        }
    };
    const auto& info{bank.info};
    add(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, info.uniform_buffers);
    add(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, info.storage_buffers);
    add(VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, info.texture_buffers);
    add(VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, info.image_buffers);
    add(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, info.textures);
    add(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, info.images);
    add(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, info.sampled_images);
    add(VK_DESCRIPTOR_TYPE_SAMPLER, info.samplers);
    try {
        bank.pools.push_back({
            .handle = device.GetLogical().CreateDescriptorPool({
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                .pNext = nullptr,
                .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
                .maxSets = sets_per_pool,
                .poolSizeCount = static_cast<u32>(pool_cursor),
                .pPoolSizes = std::data(pool_sizes),
            }),
            .room = sets_per_pool,
            .capacity = sets_per_pool,
            .last_use_frame = current_frame.load(std::memory_order_relaxed),
        });
    } catch (const vk::Exception& exception) {
        return exception.GetResult();
    }
    if (small) {
        small_pools_made.fetch_add(1, std::memory_order_relaxed);
    }
    return VK_SUCCESS;
}

DescriptorAllocator::DescriptorAllocator(const Device& device_, MasterSemaphore& master_semaphore_,
                                         DescriptorBank& bank_, VkDescriptorSetLayout layout_)
    : ResourcePool(master_semaphore_, SETS_GROW_RATE, DescriptorFirstChunk()), device{&device_},
      bank{&bank_},
      layout{layout_} {}

DescriptorAllocator::~DescriptorAllocator() {
    Release();
}

DescriptorAllocator& DescriptorAllocator::operator=(DescriptorAllocator&& rhs) noexcept {
    if (this != &rhs) {
        Release();
        ResourcePool::operator=(std::move(rhs));
        device = rhs.device;
        bank = rhs.bank;
        layout = rhs.layout;
        sets = std::move(rhs.sets);
        rhs.sets.clear();
        touched = rhs.touched;
        rhs.touched = 0;
    }
    return *this;
}

void DescriptorAllocator::Release() noexcept {
    if (!bank || sets.empty()) {
        return;
    }
    const u64 tick = LastUseTick();
    u64 reserved = 0;
    for (const DescriptorChunk& chunk : sets) {
        reserved += chunk.count;
    }
    live_allocators.fetch_sub(1, std::memory_order_relaxed);
    live_sets_reserved.fetch_sub(reserved, std::memory_order_relaxed);
    live_sets_touched.fetch_sub(touched, std::memory_order_relaxed);
    touched = 0;
    std::scoped_lock lock{bank->mutex};
    for (const DescriptorChunk& chunk : sets) {
        for (const vk::DescriptorSets& part : chunk.parts) {
            bank->released.push_back({
                .pool = part.Pool(),
                .sets = std::vector<VkDescriptorSet>(part.data(), part.data() + part.size()),
                .tick = tick,
            });
        }
    }
    sets.clear();
}

u64 DescriptorAllocator::IdleTrimSeconds() {
    static const u64 seconds = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_DESCRIPTOR_IDLE_TRIM_S");
        const u64 parsed = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        if (parsed != 0) {
            LOG_INFO(Render_Vulkan,
                     "Descriptor idle trim: on, graphics pipelines idle {} s or more give their "
                     "descriptor sets back and stay built (DUFOLIUM_TEST_DESCRIPTOR_IDLE_TRIM_S)",
                     parsed);
        } else {
            LOG_INFO(Render_Vulkan,
                     "Descriptor idle trim: off (DUFOLIUM_TEST_DESCRIPTOR_IDLE_TRIM_S unset or 0)");
        }
        return parsed;
    }();
    return seconds;
}

void DescriptorAllocator::Trim() noexcept {
    if (!bank || sets.empty()) {
        return;
    }
    // Runs on the thread that calls Commit, so every set committed so far was recorded in a
    // submission no later than the current tick (each one stamped at or below it).
    const u64 tick = std::max(LastUseTick(), Semaphore()->CurrentTick());
    u64 returned = 0;
    std::scoped_lock lock{bank->mutex};
    for (DescriptorChunk& chunk : sets) {
        for (const vk::DescriptorSets& part : chunk.parts) {
            bank->released.push_back({
                .pool = part.Pool(),
                .sets = std::vector<VkDescriptorSet>(part.data(), part.data() + part.size()),
                .tick = tick,
            });
            returned += part.size();
        }
        chunk.parts.clear(); // begin and count stay: Commit allocates the chunk again
    }
    if (returned != 0) {
        trim_allocators.fetch_add(1, std::memory_order_relaxed);
        trim_sets.fetch_add(returned, std::memory_order_relaxed);
    }
}

VkDescriptorSet DescriptorAllocator::Commit() {
    const size_t index = CommitResource();
    // Chunks are in index order; with a first chunk the early ones are smaller than 16.
    auto it = std::ranges::upper_bound(sets, index, {}, &DescriptorChunk::begin);
    DescriptorChunk& chunk = *std::prev(it);
    if (chunk.Empty()) {
        const size_t begin = chunk.begin;
        const size_t count = chunk.count;
        chunk = AllocateDescriptors(count);
        chunk.begin = begin;
        chunk.count = count;
        if (chunk.Empty()) {
            return VK_NULL_HANDLE;
        }
        if (IdleTrimSeconds() != 0) {
            trim_reallocated.fetch_add(count, std::memory_order_relaxed);
        }
    }
    if (index >= touched) {
        live_sets_touched.fetch_add(index + 1 - touched, std::memory_order_relaxed);
        touched = index + 1;
    }
    return chunk[index - chunk.begin];
}

void DescriptorAllocator::Allocate(size_t begin, size_t end) {
    if (sets.empty()) {
        live_allocators.fetch_add(1, std::memory_order_relaxed);
    }
    live_sets_reserved.fetch_add(end - begin, std::memory_order_relaxed);
    // An empty chunk keeps the indices; Commit retries it.
    DescriptorChunk chunk = AllocateDescriptors(end - begin);
    chunk.begin = begin;
    chunk.count = end - begin;
    sets.push_back(std::move(chunk));
}

DescriptorChunk DescriptorAllocator::AllocateDescriptors(size_t count) {
    const std::vector<VkDescriptorSetLayout> layouts(count, layout);
    VkDescriptorSetAllocateInfo allocate_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .pNext = nullptr,
        .descriptorPool = VK_NULL_HANDLE,
        .descriptorSetCount = 0,
        .pSetLayouts = layouts.data(),
    };
    DescriptorChunk chunk;
    size_t taken = 0;
    // Takes min(count left, room) from each pool with room, newest first, so pools with a few
    // sets of room fill up before a new one is made.
    const auto from_pools = [&]() -> bool {
        const u64 frame = current_frame.load(std::memory_order_relaxed);
        for (auto it = bank->pools.rbegin(); it != bank->pools.rend() && taken < count; ++it) {
            if (it->room == 0) {
                continue;
            }
            const u32 want = static_cast<u32>(std::min<size_t>(count - taken, it->room));
            allocate_info.descriptorPool = *it->handle;
            allocate_info.descriptorSetCount = want;
            vk::DescriptorSets new_sets = it->handle.Allocate(allocate_info);
            if (new_sets.IsOutOfPoolMemory()) {
                it->room = 0;
                continue;
            }
            it->room -= want;
            it->in_use += want;
            it->last_use_frame = frame;
            taken += want;
            chunk.parts.push_back(std::move(new_sets));
        }
        return taken == count;
    };
    MasterSemaphore& semaphore = *Semaphore();
    std::scoped_lock lock{bank->mutex};
    if (!bank->released.empty()) {
        FreeReleased(*bank, semaphore.KnownGpuTick());
    }
    if (from_pools()) {
        return chunk;
    }
    VkResult result = AllocatePool(*device, *bank);
    if (result == VK_SUCCESS && from_pools()) {
        return chunk;
    }
    // No pool could be made. This runs on the worker that submits, so it can't wait for a tick
    // whose submission is queued behind it: free what the GPU finished by now and retry once.
    semaphore.Refresh();
    FreeReleased(*bank, semaphore.KnownGpuTick());
    if (from_pools()) {
        return chunk;
    }
    result = AllocatePool(*device, *bank);
    if (result == VK_SUCCESS) {
        if (from_pools()) {
            return chunk;
        }
        result = VK_ERROR_OUT_OF_POOL_MEMORY;
    }
    // The GPU never saw the sets of a partial chunk: give them back now.
    for (const vk::DescriptorSets& part : chunk.parts) {
        const auto it = std::ranges::find_if(bank->pools, [&](const DescriptorBank::Pool& pool) {
            return *pool.handle == part.Pool();
        });
        if (it != bank->pools.end()) {
            ReturnSets(*it, std::span<const VkDescriptorSet>(part.data(), part.size()));
        }
    }
    chunk.parts.clear();
    allocations_failed.fetch_add(1, std::memory_order_relaxed);
    if (!failure_logged.exchange(true)) {
        LOG_ERROR(Render_Vulkan,
                  "Descriptor sets: no pool could be made ({}); draws that need a set are "
                  "skipped (counted on the census line)",
                  string_VkResult(result));
    }
    return {};
}

namespace {
bool SharedPipelineLayouts() {
    // Default on (memory leftovers MMB-1, flat = win); DUFOLIUM_TEST_SHARED_PIPELINE_LAYOUTS=0
    // turns it off.
    const char* const value = std::getenv("DUFOLIUM_TEST_SHARED_PIPELINE_LAYOUTS");
    const bool enabled = value == nullptr || value[0] != '0';
    LOG_INFO(Render_Vulkan, "Graphics pipeline layouts: {}",
             enabled ? "shared by descriptor layout (default)"
                     : "one per pipeline (DUFOLIUM_TEST_SHARED_PIPELINE_LAYOUTS=0)");
    return enabled;
}
} // Anonymous namespace

DescriptorPool::DescriptorPool(const Device& device_, Scheduler& scheduler)
    : layout_cache{SharedPipelineLayouts() ? std::make_unique<PipelineLayoutCache>() : nullptr} {}
DescriptorPool::~DescriptorPool() = default;

DescriptorAllocator DescriptorPool::Allocator(const Device& device, Scheduler& scheduler, VkDescriptorSetLayout layout, std::span<const Shader::Info> infos) {
    return Allocator(device, scheduler, layout, MakeBankInfo(infos));
}

DescriptorAllocator DescriptorPool::Allocator(const Device& device, Scheduler& scheduler, VkDescriptorSetLayout layout, const Shader::Info& info) {
    return Allocator(device, scheduler, layout, MakeBankInfo(std::array{info}));
}

DescriptorAllocator DescriptorPool::Allocator(const Device& device, Scheduler& scheduler, VkDescriptorSetLayout layout, const DescriptorBankInfo& info) {
    return DescriptorAllocator(device, scheduler.GetMasterSemaphore(), Bank(device, info), layout);
}

DescriptorBank& DescriptorPool::Bank(const Device& device, const DescriptorBankInfo& reqs) {
    std::shared_lock read_lock{banks_mutex};
    const auto it = std::ranges::find_if(bank_infos, [&reqs](const DescriptorBankInfo& bank) {
        return std::abs(bank.score - reqs.score) < SCORE_THRESHOLD && bank.IsSuperset(reqs);
    });
    if (it != bank_infos.end()) {
        return *banks[std::distance(bank_infos.begin(), it)].get();
    }
    read_lock.unlock();

    std::unique_lock write_lock{banks_mutex};
    bank_infos.push_back(reqs);

    auto& bank = *banks.emplace_back(std::make_unique<DescriptorBank>());
    bank.info = reqs;
    // A failure here leaves the bank without pools; its first allocation retries.
    static_cast<void>(AllocatePool(device, bank));
    return bank;
}

void DescriptorPool::TickFrame() noexcept {
    current_frame.fetch_add(1, std::memory_order_relaxed);
}

DescriptorPool::CollectStats DescriptorPool::Collect(u64 gpu_tick) {
    CollectStats stats{.allocations_failed = allocations_failed.load(std::memory_order_relaxed)};
    const u64 frame = current_frame.load(std::memory_order_relaxed);
    const bool destroy_empty = DestroyEmptyPools();
    std::shared_lock read_lock{banks_mutex};
    for (const auto& bank : banks) {
        std::scoped_lock lock{bank->mutex};
        FreeReleased(*bank, gpu_tick);
        if (destroy_empty) {
            // T-158: pools grew 138 to 2,603 over a run. One pool is kept per bank.
            size_t kept = bank->pools.size();
            std::erase_if(bank->pools, [&](const DescriptorBank::Pool& pool) {
                if (kept <= 1 || pool.in_use != 0 ||
                    frame - pool.last_use_frame < EMPTY_POOL_FRAMES) {
                    return false;
                }
                --kept;
                pools_destroyed.fetch_add(1, std::memory_order_relaxed);
                Common::SwitchUse::Add(Common::SwitchUse::Id::DestroyEmptyPools);
                return true;
            });
        }
        stats.pools += bank->pools.size();
        ++stats.banks;
        for (const DescriptorBank::Pool& pool : bank->pools) {
            stats.pools_with_room += pool.room > 0 ? 1 : 0;
            stats.sets_in_use += pool.in_use;
            stats.sets_capacity += pool.capacity;
        }
        for (const DescriptorBank::Released& entry : bank->released) {
            stats.sets_pending += entry.sets.size();
        }
    }
    stats.pools_destroyed = pools_destroyed.load(std::memory_order_relaxed);
    stats.allocators = live_allocators.load(std::memory_order_relaxed);
    stats.sets_reserved = live_sets_reserved.load(std::memory_order_relaxed);
    stats.sets_touched = live_sets_touched.load(std::memory_order_relaxed);
    stats.first_chunk = DescriptorFirstChunk();
    stats.trim_allocators = trim_allocators.load(std::memory_order_relaxed);
    stats.trim_sets = trim_sets.load(std::memory_order_relaxed);
    stats.trim_reallocated = trim_reallocated.load(std::memory_order_relaxed);
    stats.small_pools_made = small_pools_made.load(std::memory_order_relaxed);
    return stats;
}

} // namespace Vulkan
