// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <atomic>
#include <bit>
#include <bitset>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <unordered_set>
#include <unordered_map>
#include <mutex>
#include <thread>
#include "common/container/unordered_map.h"
#include "common/container/unordered_set.h"
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/assert.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/literals.h"
#include "common/memory_detect.h"
#include <ranges>
#include "common/settings.h"
#include "common/settings_enums.h"
#include "video_core/vulkan_common/nsight_aftermath_tracker.h"
#include "video_core/vulkan_common/vma.h"
#include "video_core/vulkan_common/one_copy_probe.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/gpu_logging/gpu_logging.h"
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <adrenotools/bcenabler.h>
#include <android/api-level.h>

namespace Vulkan {
using namespace Common::Literals;

// DUFOLIUM_TEST_MAP_GUARD=1 (a test, restart): after device memory is freed, its old CPU mapping
// is reserved as PROT_NONE, so the driver cannot place a new buffer (a command buffer) at the same
// address and a stale write through an old mapped pointer crashes at the writer instead of
// corrupting what the driver put there. Only address space is kept, no memory.
namespace MapGuard {
#if defined(__linux__) || defined(__ANDROID__)
#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif
struct Mapping {
    VkDeviceSize size{};
    u8* base{};
};
std::mutex guard_mutex;
std::unordered_map<VkDeviceMemory, Mapping> memories;
PFN_vkAllocateMemory real_allocate{};
PFN_vkFreeMemory real_free{};
PFN_vkMapMemory real_map{};
PFN_vkUnmapMemory real_unmap{};
std::atomic<u64> reserved_count{};
std::atomic<u64> reserved_bytes{};
std::atomic<u64> refused{};

bool Enabled() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_MAP_GUARD");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

VKAPI_ATTR VkResult VKAPI_CALL Allocate(VkDevice device, const VkMemoryAllocateInfo* info,
                                        const VkAllocationCallbacks* callbacks,
                                        VkDeviceMemory* memory) {
    const VkResult result = real_allocate(device, info, callbacks, memory);
    if (result == VK_SUCCESS) {
        std::scoped_lock lk{guard_mutex};
        memories[*memory] = Mapping{.size = info->allocationSize, .base = nullptr};
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL Map(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
                                   VkDeviceSize size, VkMemoryMapFlags flags, void** data) {
    const VkResult result = real_map(device, memory, offset, size, flags, data);
    if (result == VK_SUCCESS && data != nullptr && *data != nullptr) {
        std::scoped_lock lk{guard_mutex};
        if (const auto it = memories.find(memory); it != memories.end()) {
            it->second.base = static_cast<u8*>(*data) - offset;
        }
    }
    return result;
}

// Reserves the pages a freed or unmapped mapping used; false when something already lives there
// (the driver kept the mapping, or reused the address in between).
bool Reserve(const Mapping& mapping, bool log_refusal) {
    static const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t begin = reinterpret_cast<uintptr_t>(mapping.base) & ~(page - 1);
    const uintptr_t end = (reinterpret_cast<uintptr_t>(mapping.base) + mapping.size + page - 1) &
                          ~(page - 1);
    void* const reserved = mmap(reinterpret_cast<void*>(begin), end - begin, PROT_NONE,
                                MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE,
                                -1, 0);
    if (reserved == MAP_FAILED || reserved != reinterpret_cast<void*>(begin)) {
        if (reserved != MAP_FAILED) {
            munmap(reserved, end - begin);
        }
        if (log_refusal && refused.fetch_add(1) < 16) {
            LOG_WARNING(Render_Vulkan, "Map guard: could not reserve {:#x}+{:#x} after a free",
                        begin, end - begin);
        }
        return false;
    }
    const u64 count = reserved_count.fetch_add(1) + 1;
    const u64 bytes = reserved_bytes.fetch_add(end - begin) + (end - begin);
    if (count <= 8 || count % 1000 == 0) {
        LOG_INFO(Render_Vulkan,
                 "Map guard: reserved freed mapping {:#x}+{:#x} ({} so far, {} MiB of address "
                 "space, {} refused)",
                 begin, end - begin, count, bytes >> 20, refused.load());
    }
    return true;
}

VKAPI_ATTR void VKAPI_CALL Unmap(VkDevice device, VkDeviceMemory memory) {
    real_unmap(device, memory);
    std::scoped_lock lk{guard_mutex};
    if (const auto it = memories.find(memory); it != memories.end() && it->second.base) {
        // Reserved only when the driver really unmapped it; else the free reserves it.
        if (Reserve(it->second, false)) {
            it->second.base = nullptr;
        }
    }
}

VKAPI_ATTR void VKAPI_CALL Free(VkDevice device, VkDeviceMemory memory,
                                const VkAllocationCallbacks* callbacks) {
    Mapping mapping{};
    {
        std::scoped_lock lk{guard_mutex};
        if (const auto it = memories.find(memory); it != memories.end()) {
            mapping = it->second;
            memories.erase(it);
        }
    }
    real_free(device, memory, callbacks);
    if (mapping.base != nullptr && mapping.size != 0) {
        Reserve(mapping, true);
    }
}

void Install(vk::DeviceDispatch& dld, VmaVulkanFunctions& functions) {
    if (!Enabled()) {
        return;
    }
    real_allocate = dld.vkAllocateMemory;
    real_free = dld.vkFreeMemory;
    real_map = dld.vkMapMemory;
    real_unmap = dld.vkUnmapMemory;
    dld.vkAllocateMemory = &Allocate;
    dld.vkUnmapMemory = &Unmap;
    dld.vkFreeMemory = &Free;
    dld.vkMapMemory = &Map;
    functions.vkAllocateMemory = &Allocate;
    functions.vkFreeMemory = &Free;
    functions.vkMapMemory = &Map;
    functions.vkUnmapMemory = &Unmap;
    LOG_INFO(Render_Vulkan, "Map guard (DUFOLIUM_TEST_MAP_GUARD=1): freed mappings are reserved");
}
#else
void Install(vk::DeviceDispatch&, VmaVulkanFunctions&) {}
#endif
} // namespace MapGuard
namespace {
namespace Alternatives {
constexpr std::array STENCIL8_UINT{
    VK_FORMAT_D16_UNORM_S8_UINT,
    VK_FORMAT_D24_UNORM_S8_UINT,
    VK_FORMAT_D32_SFLOAT_S8_UINT,
    VK_FORMAT_UNDEFINED,
};

constexpr std::array DEPTH24_UNORM_STENCIL8_UINT{
    VK_FORMAT_D32_SFLOAT_S8_UINT,
    VK_FORMAT_D16_UNORM_S8_UINT,
    VK_FORMAT_UNDEFINED,
};

constexpr std::array DEPTH24_UNORM_DONTCARE8{
    VK_FORMAT_D32_SFLOAT,
    VK_FORMAT_D16_UNORM,
    VK_FORMAT_UNDEFINED,
};

constexpr std::array DEPTH16_UNORM_STENCIL8_UINT{
    VK_FORMAT_D24_UNORM_S8_UINT,
    VK_FORMAT_D32_SFLOAT_S8_UINT,
    VK_FORMAT_UNDEFINED,
};

constexpr std::array B5G6R5_UNORM_PACK16{
    VK_FORMAT_R5G6B5_UNORM_PACK16,
    VK_FORMAT_UNDEFINED,
};

constexpr std::array R4G4_UNORM_PACK8{
    VK_FORMAT_R8_UNORM,
    VK_FORMAT_UNDEFINED,
};

constexpr std::array R16G16B16_SFLOAT{
    VK_FORMAT_R16G16B16A16_SFLOAT,
    VK_FORMAT_UNDEFINED,
};

constexpr std::array R16G16B16_SSCALED{
    VK_FORMAT_R16G16B16A16_SSCALED,
    VK_FORMAT_UNDEFINED,
};

constexpr std::array R8G8B8_SSCALED{
    VK_FORMAT_R8G8B8A8_SSCALED,
    VK_FORMAT_UNDEFINED,
};

constexpr std::array VK_FORMAT_R32G32B32_SFLOAT{
    VK_FORMAT_R32G32B32A32_SFLOAT,
    VK_FORMAT_UNDEFINED,
};

constexpr std::array VK_FORMAT_A4B4G4R4_UNORM_PACK16{
    VK_FORMAT_R4G4B4A4_UNORM_PACK16,
    VK_FORMAT_UNDEFINED,
};

constexpr std::array B10G11R11_UFLOAT_PACK32{
    VK_FORMAT_R16G16B16A16_SFLOAT,
    VK_FORMAT_A8B8G8R8_SRGB_PACK32,
    VK_FORMAT_UNDEFINED,
};

} // namespace Alternatives

/// DUFOLIUM_TEST_GPU_ALLOC_PACE=R[,F] (default off): while free memory (MemFree, no file pages)
/// is under F MiB (512 when not given), new device memory is paced to R MiB/s: the thread that
/// took it sleeps, after the allocator call returns (no allocator lock held), until its slot at
/// that rate comes, at most 250 ms per memory. Nothing is dropped or changed, only delayed, so
/// the kernel's reclaim (about 100 MiB/s) can keep up with a load's burst.
struct GpuAllocPace {
    u64 rate_bytes_per_s = 0; ///< 0: off
    u64 floor_bytes = 0;
};
const GpuAllocPace& GetGpuAllocPace() {
    static const GpuAllocPace pace = [] {
        GpuAllocPace p{};
        const char* const value = std::getenv("DUFOLIUM_TEST_GPU_ALLOC_PACE");
        if (value != nullptr && value[0] != '\0') {
            char* end = nullptr;
            const u64 rate_mib = std::strtoull(value, &end, 10);
            u64 floor_mib = 512;
            if (end != nullptr && *end == ',') {
                floor_mib = std::strtoull(end + 1, nullptr, 10);
            }
            if (rate_mib != 0 && floor_mib != 0) {
                p.rate_bytes_per_s = rate_mib << 20;
                p.floor_bytes = floor_mib << 20;
            }
        }
        if (p.rate_bytes_per_s == 0) {
            LOG_INFO(Render_Vulkan,
                     "GPU allocation pace: off (DUFOLIUM_TEST_GPU_ALLOC_PACE unset or 0)");
        } else {
            LOG_INFO(Render_Vulkan,
                     "GPU allocation pace: on, new device memory at most {} MiB/s while free "
                     "memory is under {} MiB, at most 250 ms per memory "
                     "(DUFOLIUM_TEST_GPU_ALLOC_PACE)",
                     p.rate_bytes_per_s >> 20, p.floor_bytes >> 20);
        }
        return p;
    }();
    return pace;
}
/// The pace's time line and counters (under g_gpu_alloc_pace_mutex).
std::mutex g_gpu_alloc_pace_mutex;
s64 g_gpu_alloc_pace_next_ns = 0;
u64 g_gpu_alloc_paced = 0;
u64 g_gpu_alloc_paced_bytes = 0;
u64 g_gpu_alloc_pace_sleep_ns = 0;
u64 g_gpu_alloc_pace_max_ns = 0;
s64 g_gpu_alloc_pace_next_log_ns = 0;
/// Sleep owed by this thread's last device memory, paid when its allocator call has returned.
thread_local s64 t_gpu_alloc_pace_owed_ns = 0;

/// Called on each new device memory (VMA callback, allocator lock may be held: no sleep here).
void NoteGpuAllocPace(VkDeviceSize size, s64 now) {
    const GpuAllocPace& pace = GetGpuAllocPace();
    if (pace.rate_bytes_per_s == 0) {
        return;
    }
    const Common::HostRoomRead room = Common::ReadHostRoom();
    std::scoped_lock lock{g_gpu_alloc_pace_mutex};
    if (!room.has_free || room.free >= pace.floor_bytes) {
        g_gpu_alloc_pace_next_ns = 0; // room again: no debt carried
        return;
    }
    // The slot is at most 250 ms out (the most one memory sleeps), so a long burst keeps rate R
    // instead of a debt that grows past what is ever slept.
    const s64 start = (std::min)((std::max)(now, g_gpu_alloc_pace_next_ns), now + s64{250'000'000});
    const s64 span_ns = static_cast<s64>(static_cast<double>(size) * 1e9 /
                                         static_cast<double>(pace.rate_bytes_per_s));
    g_gpu_alloc_pace_next_ns = start + span_ns;
    const s64 owed = (std::min)(start - now, s64{250'000'000});
    t_gpu_alloc_pace_owed_ns = (std::max)(t_gpu_alloc_pace_owed_ns, owed);
    ++g_gpu_alloc_paced;
    g_gpu_alloc_paced_bytes += size;
}

/// Pays this thread's owed sleep (outside the allocator) and logs the counter every 10 s.
void PayGpuAllocPace() {
    const s64 owed = std::exchange(t_gpu_alloc_pace_owed_ns, 0);
    if (owed > 0) {
        std::this_thread::sleep_for(std::chrono::nanoseconds{owed});
    }
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    std::scoped_lock lock{g_gpu_alloc_pace_mutex};
    if (owed > 0) {
        g_gpu_alloc_pace_sleep_ns += static_cast<u64>(owed);
        g_gpu_alloc_pace_max_ns = (std::max)(g_gpu_alloc_pace_max_ns, static_cast<u64>(owed));
    }
    if (g_gpu_alloc_paced != 0 && now >= g_gpu_alloc_pace_next_log_ns) {
        g_gpu_alloc_pace_next_log_ns = now + 10'000'000'000LL;
        LOG_INFO(Render_Vulkan,
                 "GPU allocation pace: {} memories ({} MiB) taken under the free floor so far, "
                 "{:.1f} ms slept in all, longest {:.1f} ms (DUFOLIUM_TEST_GPU_ALLOC_PACE)",
                 g_gpu_alloc_paced, g_gpu_alloc_paced_bytes >> 20,
                 static_cast<double>(g_gpu_alloc_pace_sleep_ns) / 1e6,
                 static_cast<double>(g_gpu_alloc_pace_max_ns) / 1e6);
    }
}

/// DUFOLIUM_GPU_PROFILE (log only): VMA device memory made and freed, every 10 s. Every
/// vkAllocateMemory VMA makes counts as a block, unless the create that caused it turns out to
/// be dedicated memory (NoteVmaAllocationCreated: the allocation is the whole of a memory made
/// during that create on the same thread). A make within 1 s of a free of the same memory type
/// and size is a remake. VMA keeps one empty block, but drops it on any later free that leaves
/// another block non-empty; its first blocks per type are 2, 4 and 8 MiB.
struct VmaMemoryChurn {
    struct Counts {
        u64 made{};
        u64 freed{};
        u64 remade{};
        u64 made_bytes{};
    };
    std::mutex mutex;
    Counts blocks;
    Counts dedicated;
    std::unordered_map<u64, s64> last_free_ns; ///< (type << 48 | size) -> time of the last free
    std::unordered_set<VkDeviceMemory> dedicated_memory;
    s64 window_ns{};

    static s64 Now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    static u64 Key(uint32_t type, VkDeviceSize size) {
        return (u64{type} << 48) | (size & ((u64{1} << 48) - 1));
    }
    bool churn_log{}; ///< DUFOLIUM_GPU_PROFILE: the per-second line
    bool alloc_log{}; ///< DUFOLIUM_MEM_ALLOC_LOG: each allocation of 16 MiB or more
    u64 live_bytes{};
    u64 live_count{};
    u64 alloc_lines{};
    u64 alloc_window_lines{};
    s64 alloc_window_ns{};
    s64 alloc_step_ns{}; ///< time of the last "total grew" line
    u64 alloc_line_total_bytes{}; ///< the total at the last line
    /// Live bytes by the kind of the call that took each memory, and each memory's kind. A 16 MiB
    /// block is counted under the call that made the allocator take it, whatever fills it later.
    std::array<u64, static_cast<size_t>(VmaAllocTag::Kind::Count)> live_by_kind{};
    std::unordered_map<VkDeviceMemory, u8> memory_kind;
    void ReportLocked(s64 now) {
        if (!churn_log) {
            return;
        }
        if (window_ns == 0) {
            window_ns = now;
            return;
        }
        if (now - window_ns < 10'000'000'000LL) {
            return;
        }
        const double seconds = static_cast<double>(now - window_ns) / 1e9;
        window_ns = now;
        const auto per_s = [&](u64 value) { return static_cast<double>(value) / seconds; };
        LOG_INFO(Render_Vulkan,
                 "VMA memory per second: blocks {:.1f} made ({:.1f} MiB/s), {:.1f} freed, {:.1f} "
                 "made within 1 s of a same-type same-size free; dedicated {:.1f} made ({:.1f} "
                 "MiB/s), {:.1f} freed, {:.1f} remade",
                 per_s(blocks.made), per_s(blocks.made_bytes) / 1048576.0, per_s(blocks.freed),
                 per_s(blocks.remade), per_s(dedicated.made),
                 per_s(dedicated.made_bytes) / 1048576.0, per_s(dedicated.freed),
                 per_s(dedicated.remade));
        blocks = {};
        dedicated = {};
    }
    static void VKAPI_PTR OnAllocate(VmaAllocator, uint32_t type, VkDeviceMemory memory,
                                     VkDeviceSize size, void* user);
    static void VKAPI_PTR OnFree(VmaAllocator, uint32_t type, VkDeviceMemory memory,
                                 VkDeviceSize size, void* user);
};
VmaMemoryChurn g_vma_memory_churn;

/// The memory this thread's VMA calls made last (to tell dedicated memory from a block).
struct LastVmaMemory {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    bool remade = false;
};
thread_local LastVmaMemory t_last_vma_memory;

/// What this thread's allocator call is making (VmaAllocTag).
struct VmaAllocTagState {
    VmaAllocTag::Kind kind = VmaAllocTag::Kind::Unnamed;
    u64 a = 0;
    u64 b = 0;
    u64 c = 0;
    const char* file = "";
    u32 line = 0;
};
constexpr std::array<const char*, static_cast<size_t>(VmaAllocTag::Kind::Count)> VmaAllocKindNames{
    "unnamed", "images", "buffers", "commits", "sparse"};
thread_local VmaAllocTagState t_vma_alloc_tag;

void VKAPI_PTR VmaMemoryChurn::OnAllocate(VmaAllocator, uint32_t type, VkDeviceMemory memory,
                                          VkDeviceSize size, void*) {
    VmaMemoryChurn& c = g_vma_memory_churn;
    const s64 now = Now();
    NoteGpuAllocPace(size, now); // DUFOLIUM_TEST_GPU_ALLOC_PACE
    std::scoped_lock lock{c.mutex};
    const auto it = c.last_free_ns.find(Key(type, size));
    const bool remade = it != c.last_free_ns.end() && now - it->second <= 1'000'000'000LL;
    ++c.blocks.made;
    c.blocks.made_bytes += size;
    c.blocks.remade += remade ? 1 : 0;
    t_last_vma_memory = {memory, size, remade};
    c.live_bytes += size;
    ++c.live_count;
    if (c.alloc_log) [[unlikely]] {
        // Each allocation of 16 MiB or more (a block is 16 MiB), and the total whenever it has
        // grown 256 MiB since the last line. The first 4,000 lines, then (so the seconds before
        // a late kill stay itemised) up to 200 lines per 10 s window.
        constexpr VkDeviceSize LargeBytes = 16ULL << 20;
        constexpr u64 TotalStepBytes = 256ULL << 20;
        const VmaAllocTagState& tag = t_vma_alloc_tag;
        const size_t kind = static_cast<size_t>(tag.kind);
        c.live_by_kind[kind] += size;
        c.memory_kind.insert_or_assign(memory, static_cast<u8>(kind));
        const bool total_step = c.live_bytes >= c.alloc_line_total_bytes + TotalStepBytes;
        if (now - c.alloc_window_ns >= 10'000'000'000LL) {
            c.alloc_window_ns = now;
            c.alloc_window_lines = 0;
        }
        if ((size >= LargeBytes || total_step) &&
            (c.alloc_lines < 4000 || c.alloc_window_lines < 200)) {
            ++c.alloc_lines;
            ++c.alloc_window_lines;
            std::string what;
            if (tag.kind == VmaAllocTag::Kind::Unnamed) {
                what = "no allocator call named";
            } else if (tag.kind == VmaAllocTag::Kind::Image) {
                what = fmt::format("an image {}x{} format {}", tag.a, tag.b, tag.c);
            } else {
                what = fmt::format("{} of {} KiB, usage flags {:#x}", VmaAllocKindNames[kind],
                                   tag.a >> 10, tag.b);
            }
            // The file name without its folders keeps the line short.
            const char* file = tag.file;
            if (const char* const slash = std::strrchr(file, '/'); slash != nullptr) {
                file = slash + 1;
            }
            LOG_INFO(Render_Vulkan,
                     "Device memory taken: {:.1f} MiB, memory type {}, while making {}, asked at "
                     "{}:{}; the allocator now holds {} MiB in {} memories ({} of 4000 lines)",
                     static_cast<double>(size) / 1048576.0, type, what, file, tag.line,
                     c.live_bytes >> 20, c.live_count, c.alloc_lines);
            if (total_step) {
                const s64 step_ms = c.alloc_step_ns != 0 ? (now - c.alloc_step_ns) / 1'000'000 : -1;
                c.alloc_step_ns = now;
                LOG_INFO(Render_Vulkan,
                         "Device memory total grew 256 MiB or more since the last such line "
                         "({} ms ago; -1: first): {} MiB held: taken for images {}, buffers {}, "
                         "commits {}, sparse {}, unnamed {} MiB (a 16 MiB block counts under the "
                         "call that took it; driver memory for pipelines, descriptor pools and "
                         "command buffers is not in any of it)",
                         step_ms, c.live_bytes >> 20, c.live_by_kind[1] >> 20,
                         c.live_by_kind[2] >> 20, c.live_by_kind[3] >> 20,
                         c.live_by_kind[4] >> 20, c.live_by_kind[0] >> 20);
                c.alloc_line_total_bytes = c.live_bytes;
            }
        }
    }
    // No report here: NoteVmaAllocationCreated may still move this make to dedicated, and a
    // window rolled in between would leave it subtracting from zeroed counts.
}

void VKAPI_PTR VmaMemoryChurn::OnFree(VmaAllocator, uint32_t type, VkDeviceMemory memory,
                                      VkDeviceSize size, void*) {
    VmaMemoryChurn& c = g_vma_memory_churn;
    const s64 now = Now();
    std::scoped_lock lock{c.mutex};
    ++(c.dedicated_memory.erase(memory) != 0 ? c.dedicated.freed : c.blocks.freed);
    c.live_bytes -= (std::min<u64>)(c.live_bytes, size);
    c.live_count -= c.live_count != 0 ? 1 : 0;
    if (c.live_bytes < c.alloc_line_total_bytes) {
        // A later rise is measured from the lowest total since the last line.
        c.alloc_line_total_bytes = c.live_bytes;
    }
    if (c.alloc_log) [[unlikely]] {
        if (const auto kind = c.memory_kind.find(memory); kind != c.memory_kind.end()) {
            u64& live = c.live_by_kind[kind->second];
            live -= (std::min<u64>)(live, size);
            c.memory_kind.erase(kind);
        }
    }
    if (const auto it = c.last_free_ns.find(Key(type, size)); it != c.last_free_ns.end()) {
        it->second = now;
    } else if (c.last_free_ns.size() < 4096) {
        c.last_free_ns.emplace(Key(type, size), now);
    }
    c.ReportLocked(now);
}
} // Anonymous namespace

bool VmaAllocLogEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_MEM_ALLOC_LOG");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan, "Device memory allocation log: {}",
                 on ? "on (DUFOLIUM_MEM_ALLOC_LOG=1): each allocation of 16 MiB or more, and "
                      "each 256 MiB the total grows"
                    : "off (default)");
        return on;
    }();
    return enabled;
}

VmaAllocTag::VmaAllocTag(Kind kind, u64 a, u64 b, u64 c,
                         const std::source_location& location) noexcept {
    if (!g_vma_memory_churn.alloc_log || t_vma_alloc_tag.kind != Kind::Unnamed) {
        return; // off, or an outer call on this thread already named it
    }
    t_vma_alloc_tag = {kind, a, b, c, location.file_name(), location.line()};
    set = true;
}

VmaAllocTag::~VmaAllocTag() {
    if (set) {
        t_vma_alloc_tag = {};
    }
    if (t_gpu_alloc_pace_owed_ns != 0) [[unlikely]] {
        PayGpuAllocPace(); // DUFOLIUM_TEST_GPU_ALLOC_PACE: after the allocator call returned
    }
}

void NoteVmaAllocationCreated(VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size) {
    // Each create looks only at the memory made during it.
    const LastVmaMemory last = std::exchange(t_last_vma_memory, LastVmaMemory{});
    if (last.memory == VK_NULL_HANDLE || memory != last.memory) {
        return;
    }
    const bool whole = offset == 0 && size == last.size;
    const bool remade = last.remade;
    VmaMemoryChurn& c = g_vma_memory_churn;
    std::scoped_lock lock{c.mutex};
    if (!whole) {
        c.ReportLocked(VmaMemoryChurn::Now());
        return;
    }
    --c.blocks.made;
    c.blocks.made_bytes -= size;
    c.blocks.remade -= remade ? 1 : 0;
    ++c.dedicated.made;
    c.dedicated.made_bytes += size;
    c.dedicated.remade += remade ? 1 : 0;
    c.dedicated_memory.insert(memory);
    c.ReportLocked(VmaMemoryChurn::Now());
}

namespace {

template <typename T>
void SetNext(void**& next, T& data) {
    *next = &data;
    next = &data.pNext;
}

constexpr const VkFormat* GetFormatAlternatives(VkFormat format) {
    switch (format) {
    case VK_FORMAT_S8_UINT:
        return Alternatives::STENCIL8_UINT.data();
    case VK_FORMAT_D24_UNORM_S8_UINT:
        return Alternatives::DEPTH24_UNORM_STENCIL8_UINT.data();
    case VK_FORMAT_X8_D24_UNORM_PACK32:
        return Alternatives::DEPTH24_UNORM_DONTCARE8.data();
    case VK_FORMAT_D16_UNORM_S8_UINT:
        return Alternatives::DEPTH16_UNORM_STENCIL8_UINT.data();
    case VK_FORMAT_B5G6R5_UNORM_PACK16:
        return Alternatives::B5G6R5_UNORM_PACK16.data();
    case VK_FORMAT_R4G4_UNORM_PACK8:
        return Alternatives::R4G4_UNORM_PACK8.data();
    case VK_FORMAT_R16G16B16_SFLOAT:
        return Alternatives::R16G16B16_SFLOAT.data();
    case VK_FORMAT_R16G16B16_SSCALED:
        return Alternatives::R16G16B16_SSCALED.data();
    case VK_FORMAT_R8G8B8_SSCALED:
        return Alternatives::R8G8B8_SSCALED.data();
    case VK_FORMAT_R32G32B32_SFLOAT:
        return Alternatives::VK_FORMAT_R32G32B32_SFLOAT.data();
    case VK_FORMAT_A4B4G4R4_UNORM_PACK16_EXT:
        return Alternatives::VK_FORMAT_A4B4G4R4_UNORM_PACK16.data();
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        return Alternatives::B10G11R11_UFLOAT_PACK32.data();
    default:
        return nullptr;
    }
}

VkFormatFeatureFlags GetFormatFeatures(VkFormatProperties properties, FormatType format_type) {
    switch (format_type) {
    case FormatType::Linear:
        return properties.linearTilingFeatures;
    case FormatType::Optimal:
        return properties.optimalTilingFeatures;
    case FormatType::Buffer:
        return properties.bufferFeatures;
    default:
        return {};
    }
}

::Common::unordered_map<VkFormat, VkFormatProperties> GetFormatProperties(vk::PhysicalDevice physical) {
    static constexpr std::array formats{
        VK_FORMAT_A1R5G5B5_UNORM_PACK16,
        VK_FORMAT_A2B10G10R10_SINT_PACK32,
        VK_FORMAT_A2B10G10R10_SNORM_PACK32,
        VK_FORMAT_A2B10G10R10_SSCALED_PACK32,
        VK_FORMAT_A2B10G10R10_UINT_PACK32,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        VK_FORMAT_A2B10G10R10_USCALED_PACK32,
        VK_FORMAT_A2R10G10B10_UNORM_PACK32,
        VK_FORMAT_A8B8G8R8_SINT_PACK32,
        VK_FORMAT_A8B8G8R8_SNORM_PACK32,
        VK_FORMAT_A8B8G8R8_SRGB_PACK32,
        VK_FORMAT_A8B8G8R8_UINT_PACK32,
        VK_FORMAT_A8B8G8R8_UNORM_PACK32,
        VK_FORMAT_ASTC_10x10_SRGB_BLOCK,
        VK_FORMAT_ASTC_10x10_UNORM_BLOCK,
        VK_FORMAT_ASTC_10x5_SRGB_BLOCK,
        VK_FORMAT_ASTC_10x5_UNORM_BLOCK,
        VK_FORMAT_ASTC_10x6_SRGB_BLOCK,
        VK_FORMAT_ASTC_10x6_UNORM_BLOCK,
        VK_FORMAT_ASTC_10x8_SRGB_BLOCK,
        VK_FORMAT_ASTC_10x8_UNORM_BLOCK,
        VK_FORMAT_ASTC_12x10_SRGB_BLOCK,
        VK_FORMAT_ASTC_12x10_UNORM_BLOCK,
        VK_FORMAT_ASTC_12x12_SRGB_BLOCK,
        VK_FORMAT_ASTC_12x12_UNORM_BLOCK,
        VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
        VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
        VK_FORMAT_ASTC_5x4_SRGB_BLOCK,
        VK_FORMAT_ASTC_5x4_UNORM_BLOCK,
        VK_FORMAT_ASTC_5x5_SRGB_BLOCK,
        VK_FORMAT_ASTC_5x5_UNORM_BLOCK,
        VK_FORMAT_ASTC_6x5_SRGB_BLOCK,
        VK_FORMAT_ASTC_6x5_UNORM_BLOCK,
        VK_FORMAT_ASTC_6x6_SRGB_BLOCK,
        VK_FORMAT_ASTC_6x6_UNORM_BLOCK,
        VK_FORMAT_ASTC_8x5_SRGB_BLOCK,
        VK_FORMAT_ASTC_8x5_UNORM_BLOCK,
        VK_FORMAT_ASTC_8x6_SRGB_BLOCK,
        VK_FORMAT_ASTC_8x6_UNORM_BLOCK,
        VK_FORMAT_ASTC_8x8_SRGB_BLOCK,
        VK_FORMAT_ASTC_8x8_UNORM_BLOCK,
        VK_FORMAT_B10G11R11_UFLOAT_PACK32,
        VK_FORMAT_B4G4R4A4_UNORM_PACK16,
        VK_FORMAT_B5G5R5A1_UNORM_PACK16,
        VK_FORMAT_B5G6R5_UNORM_PACK16,
        VK_FORMAT_B8G8R8A8_SRGB,
        VK_FORMAT_B8G8R8A8_UNORM,
        VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
        VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
        VK_FORMAT_BC2_SRGB_BLOCK,
        VK_FORMAT_BC2_UNORM_BLOCK,
        VK_FORMAT_BC3_SRGB_BLOCK,
        VK_FORMAT_BC3_UNORM_BLOCK,
        VK_FORMAT_BC4_SNORM_BLOCK,
        VK_FORMAT_BC4_UNORM_BLOCK,
        VK_FORMAT_BC5_SNORM_BLOCK,
        VK_FORMAT_BC5_UNORM_BLOCK,
        VK_FORMAT_BC6H_SFLOAT_BLOCK,
        VK_FORMAT_BC6H_UFLOAT_BLOCK,
        VK_FORMAT_BC7_SRGB_BLOCK,
        VK_FORMAT_BC7_UNORM_BLOCK,
        VK_FORMAT_D16_UNORM,
        VK_FORMAT_D16_UNORM_S8_UINT,
        VK_FORMAT_X8_D24_UNORM_PACK32,
        VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D32_SFLOAT_S8_UINT,
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R16G16B16A16_SINT,
        VK_FORMAT_R16G16B16A16_SNORM,
        VK_FORMAT_R16G16B16A16_SSCALED,
        VK_FORMAT_R16G16B16A16_UINT,
        VK_FORMAT_R16G16B16A16_UNORM,
        VK_FORMAT_R16G16B16A16_USCALED,
        VK_FORMAT_R16G16B16_SFLOAT,
        VK_FORMAT_R16G16B16_SINT,
        VK_FORMAT_R16G16B16_SNORM,
        VK_FORMAT_R16G16B16_SSCALED,
        VK_FORMAT_R16G16B16_UINT,
        VK_FORMAT_R16G16B16_UNORM,
        VK_FORMAT_R16G16B16_USCALED,
        VK_FORMAT_R16G16_SFLOAT,
        VK_FORMAT_R16G16_SINT,
        VK_FORMAT_R16G16_SNORM,
        VK_FORMAT_R16G16_SSCALED,
        VK_FORMAT_R16G16_UINT,
        VK_FORMAT_R16G16_UNORM,
        VK_FORMAT_R16G16_USCALED,
        VK_FORMAT_R16_SFLOAT,
        VK_FORMAT_R16_SINT,
        VK_FORMAT_R16_SNORM,
        VK_FORMAT_R16_SSCALED,
        VK_FORMAT_R16_UINT,
        VK_FORMAT_R16_UNORM,
        VK_FORMAT_R16_USCALED,
        VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_FORMAT_R32G32B32A32_SINT,
        VK_FORMAT_R32G32B32A32_UINT,
        VK_FORMAT_R32G32B32_SFLOAT,
        VK_FORMAT_R32G32B32_SINT,
        VK_FORMAT_R32G32B32_UINT,
        VK_FORMAT_R32G32_SFLOAT,
        VK_FORMAT_R32G32_SINT,
        VK_FORMAT_R32G32_UINT,
        VK_FORMAT_R32_SFLOAT,
        VK_FORMAT_R32_SINT,
        VK_FORMAT_R32_UINT,
        VK_FORMAT_R4G4B4A4_UNORM_PACK16,
        VK_FORMAT_A4B4G4R4_UNORM_PACK16_EXT,
        VK_FORMAT_R4G4_UNORM_PACK8,
        VK_FORMAT_R5G5B5A1_UNORM_PACK16,
        VK_FORMAT_R5G6B5_UNORM_PACK16,
        VK_FORMAT_R8G8B8A8_SINT,
        VK_FORMAT_R8G8B8A8_SNORM,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_R8G8B8A8_SSCALED,
        VK_FORMAT_R8G8B8A8_UINT,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_USCALED,
        VK_FORMAT_R8G8B8_SINT,
        VK_FORMAT_R8G8B8_SNORM,
        VK_FORMAT_R8G8B8_SSCALED,
        VK_FORMAT_R8G8B8_UINT,
        VK_FORMAT_R8G8B8_UNORM,
        VK_FORMAT_R8G8B8_USCALED,
        VK_FORMAT_R8G8_SINT,
        VK_FORMAT_R8G8_SNORM,
        VK_FORMAT_R8G8_SSCALED,
        VK_FORMAT_R8G8_UINT,
        VK_FORMAT_R8G8_UNORM,
        VK_FORMAT_R8G8_USCALED,
        VK_FORMAT_R8_SINT,
        VK_FORMAT_R8_SNORM,
        VK_FORMAT_R8_SSCALED,
        VK_FORMAT_R8_UINT,
        VK_FORMAT_R8_UNORM,
        VK_FORMAT_R8_USCALED,
        VK_FORMAT_S8_UINT,
        VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
        VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
        VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK,
        VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK,
        VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK,
        VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK,
        VK_FORMAT_EAC_R11_UNORM_BLOCK,
        VK_FORMAT_EAC_R11_SNORM_BLOCK,
        VK_FORMAT_EAC_R11G11_UNORM_BLOCK,
        VK_FORMAT_EAC_R11G11_SNORM_BLOCK,
    };
    ::Common::unordered_map<VkFormat, VkFormatProperties> format_properties;
    for (const auto format : formats) {
        format_properties.emplace(format, physical.GetFormatProperties(format));
    }
    return format_properties;
}

void OverrideBcnFormats(::Common::unordered_map<VkFormat, VkFormatProperties>& format_properties) {
    // These properties are extracted from Adreno driver 512.687.0
    constexpr VkFormatFeatureFlags tiling_features{VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                                   VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                                                   VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                                                   VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                                                   VK_FORMAT_FEATURE_TRANSFER_DST_BIT};

    constexpr VkFormatFeatureFlags buffer_features{VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT};

    static constexpr std::array bcn_formats{
        VK_FORMAT_BC1_RGBA_SRGB_BLOCK, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC2_SRGB_BLOCK,
        VK_FORMAT_BC2_UNORM_BLOCK,     VK_FORMAT_BC3_SRGB_BLOCK,       VK_FORMAT_BC3_UNORM_BLOCK,
        VK_FORMAT_BC4_SNORM_BLOCK,     VK_FORMAT_BC4_UNORM_BLOCK,      VK_FORMAT_BC5_SNORM_BLOCK,
        VK_FORMAT_BC5_UNORM_BLOCK,     VK_FORMAT_BC6H_SFLOAT_BLOCK,    VK_FORMAT_BC6H_UFLOAT_BLOCK,
        VK_FORMAT_BC7_SRGB_BLOCK,      VK_FORMAT_BC7_UNORM_BLOCK,
    };

    for (const auto format : bcn_formats) {
        format_properties[format].linearTilingFeatures = tiling_features;
        format_properties[format].optimalTilingFeatures = tiling_features;
        format_properties[format].bufferFeatures = buffer_features;
    }
}

NvidiaArchitecture GetNvidiaArchitecture(vk::PhysicalDevice physical,
                                        const std::set<std::string, std::less<>>& exts) {
    VkPhysicalDeviceProperties2 physical_properties{};
    physical_properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    physical_properties.pNext = nullptr;

    if (exts.contains(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME)) {
        VkPhysicalDeviceFragmentShadingRatePropertiesKHR shading_rate_props{};
        shading_rate_props.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR;
        physical_properties.pNext = &shading_rate_props;
        physical.GetProperties2(physical_properties);
        if (shading_rate_props.primitiveFragmentShadingRateWithMultipleViewports) {
            return NvidiaArchitecture::Arch_AmpereOrNewer;
        }
        return NvidiaArchitecture::Arch_Turing;
    }

    if (exts.contains(VK_EXT_BLEND_OPERATION_ADVANCED_EXTENSION_NAME)) {
        VkPhysicalDeviceBlendOperationAdvancedPropertiesEXT advanced_blending_props{};
        advanced_blending_props.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_PROPERTIES_EXT;
        physical_properties.pNext = &advanced_blending_props;
        physical.GetProperties2(physical_properties);
        if (advanced_blending_props.advancedBlendMaxColorAttachments == 1) {
            return NvidiaArchitecture::Arch_Maxwell;
        }

        if (exts.contains(VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME)) {
            VkPhysicalDeviceConservativeRasterizationPropertiesEXT conservative_raster_props{};
            conservative_raster_props.sType =
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT;
            physical_properties.pNext = &conservative_raster_props;
            physical.GetProperties2(physical_properties);
            if (conservative_raster_props.degenerateLinesRasterized) {
                return NvidiaArchitecture::Arch_Volta;
            }
            return NvidiaArchitecture::Arch_Pascal;
        }
    }

    return NvidiaArchitecture::Arch_KeplerOrOlder;
}

std::vector<const char*> ExtensionListForVulkan(
    const std::set<std::string, std::less<>>& extensions) {
    std::vector<const char*> output;
    output.reserve(extensions.size());
    for (const auto& extension : extensions) {
        output.push_back(extension.c_str());
    }
    return output;
}

constexpr u32 NvidiaDriverVersion(u32 major, u32 minor, u32 secondary) {
    return (major << 22) | (minor << 14) | (secondary << 6);
}

constexpr std::array<char, 8> STATIC_CACHE_MAGIC_NUMBER{'e', 'd', 'e', 'n', 's', 't', 'p', 'c'};
constexpr u32 STATIC_CACHE_VERSION = 1;

std::filesystem::path StaticPipelineCacheFilename() {
    const auto shader_dir = Common::FS::GetDufoliumPath(Common::FS::DufoliumPath::ShaderDir);
    if (!Common::FS::CreateDir(shader_dir)) {
        return {};
    }
    return shader_dir / "vulkan_static_pipelines.bin";
}

// What a heap's allocations use. The driver also counts the space in VMA's blocks no allocation
// uses, but freeing an image gives its share back only once its whole block is empty: the caches,
// collecting until the usage dropped, evicted thousands of textures in a row without lowering it
// (title 1).
u64 AllocatedUsage(VkDeviceSize driver_usage, const VmaBudget& vma_budget) {
    const VmaStatistics& statistics = vma_budget.statistics;
    const u64 unused = statistics.blockBytes - statistics.allocationBytes;
    return driver_usage - (std::min)(driver_usage, unused);
}

// A /proc/meminfo field ("MemTotal", "MemAvailable") in bytes, 0 when it can't be read.
u64 SystemMemoryInfo(std::string_view field) {
    std::ifstream meminfo{"/proc/meminfo"};
    std::string name;
    u64 kib{};
    std::string rest;
    while (meminfo >> name >> kib) {
        std::getline(meminfo, rest);
        if (name.size() == field.size() + 1 && name.starts_with(field) && name.back() == ':') {
            return kib << 10;
        }
    }
    return 0;
}

} // Anonymous namespace

void Device::RemoveExtension(bool& extension, const std::string& extension_name) {
    extension = false;
    loaded_extensions.erase(extension_name);
}

void Device::RemoveExtensionIfUnsuitable(bool is_suitable, const std::string& extension_name) {
    if (loaded_extensions.contains(extension_name) && !is_suitable) {
        LOG_WARNING(Render_Vulkan, "Removing unsuitable extension {}", extension_name);
        this->RemoveExtension(is_suitable, extension_name);
    }
}

template <typename Feature>
void Device::RemoveExtensionFeature(bool& extension, Feature& feature,
                                    const std::string& extension_name) {
    // Unload extension.
    this->RemoveExtension(extension, extension_name);

    // Save sType and pNext for chain.
    VkStructureType sType = feature.sType;
    void* pNext = feature.pNext;

    // Clear feature struct and restore chain.
    feature = {};
    feature.sType = sType;
    feature.pNext = pNext;
}

template <typename Feature>
void Device::RemoveExtensionFeatureIfUnsuitable(bool is_suitable, Feature& feature,
                                                const std::string& extension_name) {
    if (loaded_extensions.contains(extension_name) && !is_suitable) {
        LOG_WARNING(Render_Vulkan, "Removing features for unsuitable extension {}", extension_name);
        this->RemoveExtensionFeature(is_suitable, feature, extension_name);
    }
}

Device::Device(VkInstance instance_, vk::PhysicalDevice physical_, VkSurfaceKHR surface,
               const vk::InstanceDispatch& dld_)
    : instance{instance_}, dld{dld_}, physical{physical_},
    format_properties(GetFormatProperties(physical)) {
    // Get suitability and device properties.
    const bool is_suitable = GetSuitability(surface != VkSurfaceKHR{});

    // DUFOLIUM_FORCE_TURNIP=1 (DUF-171 E): PurpleVK (a Turnip build) reports Qualcomm's
    // proprietary driver ID, so every Qualcomm-driver workaround applies and every Turnip-only path
    // is skipped. With the switch on and a driver name or info naming PurpleVK, Mesa or Turnip, the
    // stored driver ID becomes Turnip's before anything reads it, flipping all those checks at once
    // (vulkan_device.cpp is_qualcomm workarounds; vk_pipeline_cache profile flags; vk_query_cache;
    // vk_buffer_cache; vk_graphics_pipeline; vk_rasterizer). Off when unset.
    if (properties.driver.driverID == VK_DRIVER_ID_QUALCOMM_PROPRIETARY) {
        const char* const force = std::getenv("DUFOLIUM_FORCE_TURNIP");
        const std::string name = properties.driver.driverName;
        const std::string info = properties.driver.driverInfo;
        const auto names = [&](std::string_view word) {
            return name.find(word) != std::string::npos || info.find(word) != std::string::npos;
        };
        const bool mesa_build = names("PurpleVK") || names("Mesa") || names("Turnip") ||
                                names("turnip") || names("git-");
        if (force != nullptr && force[0] == '1' && mesa_build) {
            properties.driver.driverID = VK_DRIVER_ID_MESA_TURNIP;
            LOG_WARNING(Render_Vulkan,
                        "Driver {} ({}) reports Qualcomm's driver ID: treated as Turnip "
                        "(DUFOLIUM_FORCE_TURNIP=1); the Qualcomm workarounds are off",
                        name, info);
        } else {
            LOG_INFO(Render_Vulkan, "Driver {} ({}) reports Qualcomm's driver ID{}", name, info,
                     mesa_build ? " but looks like a Mesa build (DUFOLIUM_FORCE_TURNIP=1 to treat "
                                  "it as Turnip)"
                                : "");
        }
    }

    const VkDriverId driver_id = properties.driver.driverID;

    const bool is_radv = driver_id == VK_DRIVER_ID_MESA_RADV;
    const bool is_amd_driver =
        driver_id == VK_DRIVER_ID_AMD_PROPRIETARY || driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE;
    const bool is_amd = is_amd_driver || is_radv;

    const bool is_intel_windows = driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS;

    const bool is_nvidia = driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY;
    const bool is_mvk = driver_id == VK_DRIVER_ID_MOLTENVK;
    const bool is_qualcomm = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY;
    const bool is_turnip = driver_id == VK_DRIVER_ID_MESA_TURNIP;

    const bool has_pipeline_binary =
        supported_extensions.contains(VK_KHR_PIPELINE_BINARY_EXTENSION_NAME);
    const bool has_graphics_pipeline_library =
        supported_extensions.contains(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
    VkPhysicalDevicePipelineBinaryPropertiesKHR pipeline_binary_properties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR,
    };
    VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT graphics_pipeline_library_properties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_PROPERTIES_EXT,
    };
    VkPhysicalDeviceProperties2 extension_properties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    };
    void** extension_next = &extension_properties.pNext;
    if (has_pipeline_binary) {
        SetNext(extension_next, pipeline_binary_properties);
    }
    if (has_graphics_pipeline_library) {
        SetNext(extension_next, graphics_pipeline_library_properties);
    }
    if (extension_properties.pNext != nullptr) {
        physical.GetProperties2(extension_properties);
    }
    // Pipeline libraries (DUF-095) need fast linking. DUFOLIUM_GPL=0 leaves both extensions off.
    if (const char* const gpl = std::getenv("DUFOLIUM_GPL"); gpl != nullptr && gpl[0] == '0') {
        graphics_pipeline_library_off_reason = "DUFOLIUM_GPL=0";
    } else if (!has_graphics_pipeline_library) {
        graphics_pipeline_library_off_reason = "no VK_EXT_graphics_pipeline_library";
    } else if (!extensions.graphics_pipeline_library) {
        graphics_pipeline_library_off_reason = "no graphicsPipelineLibrary feature";
    } else if (!graphics_pipeline_library_properties.graphicsPipelineLibraryFastLinking) {
        graphics_pipeline_library_off_reason = "no fast linking";
    } else if (!extensions.pipeline_library) {
        graphics_pipeline_library_off_reason = "no VK_KHR_pipeline_library";
    }
    if (graphics_pipeline_library_off_reason != nullptr) {
        RemoveExtensionFeature(extensions.graphics_pipeline_library,
                               features.graphics_pipeline_library,
                               VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
        RemoveExtension(extensions.pipeline_library, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
    }
    LOG_INFO(
        Render_Vulkan,
        "Driver pipeline features: VK_KHR_pipeline_binary={} internalCache={} internalCacheControl={} "
        "prefersInternalCache={} precompiledInternalCache={} compressedData={} "
        "VK_EXT_graphics_pipeline_library={} fastLinking={} independentInterpolationDecoration={}",
        has_pipeline_binary, has_pipeline_binary ? pipeline_binary_properties.pipelineBinaryInternalCache : false,
        has_pipeline_binary ? pipeline_binary_properties.pipelineBinaryInternalCacheControl : false,
        has_pipeline_binary ? pipeline_binary_properties.pipelineBinaryPrefersInternalCache : false,
        has_pipeline_binary ? pipeline_binary_properties.pipelineBinaryPrecompiledInternalCache : false,
        has_pipeline_binary ? pipeline_binary_properties.pipelineBinaryCompressedData : false,
        has_graphics_pipeline_library,
        has_graphics_pipeline_library
            ? graphics_pipeline_library_properties.graphicsPipelineLibraryFastLinking
            : false,
        has_graphics_pipeline_library
            ? graphics_pipeline_library_properties
                  .graphicsPipelineLibraryIndependentInterpolationDecoration
            : false);

    if (!is_suitable)
        LOG_WARNING(Render_Vulkan, "Unsuitable driver - continuing anyways");

    if (is_nvidia) {
        nvidia_arch = GetNvidiaArchitecture(physical, supported_extensions);
    }

    SetupFamilies(surface);
    const auto queue_cis = GetDeviceQueueCreateInfos();

    // GetSuitability has already configured the linked list of features for us.
    // Reuse it here.
    const void* first_next = &features2;

    VkDeviceDiagnosticsConfigCreateInfoNV diagnostics_nv{};
    const bool use_diagnostics_nv = Settings::values.enable_nsight_aftermath && extensions.device_diagnostics_config;
    if (use_diagnostics_nv) {
        nsight_aftermath_tracker = std::make_unique<NsightAftermathTracker>();

        diagnostics_nv = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_DIAGNOSTICS_CONFIG_CREATE_INFO_NV,
            .pNext = &features2,
            .flags = VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_DEBUG_INFO_BIT_NV |
                     VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_RESOURCE_TRACKING_BIT_NV |
                     VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_AUTOMATIC_CHECKPOINTS_BIT_NV,
        };
        first_next = &diagnostics_nv;
    }

    is_blit_depth24_stencil8_supported = TestDepthStencilBlits(VK_FORMAT_D24_UNORM_S8_UINT);
    is_blit_depth32_stencil8_supported = TestDepthStencilBlits(VK_FORMAT_D32_SFLOAT_S8_UINT);
    is_optimal_astc_supported = ComputeIsOptimalAstcSupported();
    is_warp_potentially_bigger = !extensions.subgroup_size_control ||
                                 properties.subgroup_size_control.maxSubgroupSize > GuestWarpSize;

    is_integrated = properties.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    is_virtual = properties.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU;
    is_non_gpu = properties.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_OTHER ||
                 properties.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;

    supports_d24_depth =
        IsFormatSupported(VK_FORMAT_D24_UNORM_S8_UINT,
                          VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT, FormatType::Optimal);

    supports_conditional_barriers = !is_intel_windows;

    CollectPhysicalMemoryInfo();
    CollectToolingInfo();

    if (is_qualcomm) {
        must_emulate_scaled_formats = true;
        LOG_WARNING(Render_Vulkan, "Qualcomm drivers require scaled vertex format emulation.");
        has_broken_descriptor_aliasing = true;
        LOG_WARNING(Render_Vulkan, "Qualcomm drivers have broken descriptor aliasing.");
        LOG_WARNING(Render_Vulkan, "Qualcomm drivers have broken color write enable.");
        RemoveExtensionFeature(extensions.color_write_enable, features.color_write_enable,
                               VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME);
        LOG_WARNING(Render_Vulkan, "Qualcomm drivers have broken shader atomic int64.");
        RemoveExtensionFeature(extensions.shader_atomic_int64, features.shader_atomic_int64,
                               VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME);
        features.shader_atomic_int64.shaderBufferInt64Atomics = false;
        features.shader_atomic_int64.shaderSharedInt64Atomics = false;
        // Dropping shaderInt64 along with the atomics made the shader compiler emit zeros for
        // every 64-bit-addressed global memory load (EmitLoadGlobal*: "Int64 not supported,
        // ignoring memory operation", 420 times in a game session on an Adreno 830),
        // so those shaders drew from zeroed data. The driver supports plain 64-bit integers;
        // only its 64-bit atomics are broken. qualcomm_shader_int64=false restores the old
        // behaviour for comparison.
        if (!Settings::values.qualcomm_shader_int64.GetValue()) {
            features.features.shaderInt64 = false;
            LOG_WARNING(Render_Vulkan, "Shader int64 disabled on Qualcomm by setting.");
        }
        LOG_WARNING(Render_Vulkan, "Qualcomm drivers have broken workgroup memory explicit layout.");
        RemoveExtensionFeature(extensions.workgroup_memory_explicit_layout,
                               features.workgroup_memory_explicit_layout,
                               VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);

        // BCn patching only safe on Android 9+ (API 28+). Older versions crash on driver load.
        const auto major = (properties.properties.driverVersion >> 24) << 2;
        const auto minor = (properties.properties.driverVersion >> 12) & 0xFFFU;
        const auto vendor = properties.properties.vendorID;
        const auto patch_status = adrenotools_get_bcn_type(major, minor, vendor);
        const int api_level = android_get_device_api_level();

        bool should_patch_bcn = api_level >= 28;
        const bool bcn_debug_override = Settings::values.patch_old_qcom_drivers.GetValue();
        if (bcn_debug_override != should_patch_bcn) {
            LOG_WARNING(Render_Vulkan,
                "BCn patch debug override active: {} (auto-detected: {})",
                bcn_debug_override, should_patch_bcn);
            should_patch_bcn = bcn_debug_override;
        }

        if (patch_status == ADRENOTOOLS_BCN_PATCH) {
            if (should_patch_bcn) {
                LOG_INFO(Render_Vulkan,
                    "Patching Adreno driver to support BCn texture formats "
                    "(Android API {}, Driver {}.{})", api_level, major, minor);
                if (adrenotools_patch_bcn(
                        reinterpret_cast<void*>(dld.vkGetPhysicalDeviceFormatProperties))) {
                    OverrideBcnFormats(format_properties);
                } else {
                    LOG_ERROR(Render_Vulkan, "BCn patch failed! Driver code may now crash");
                }
            } else {
                LOG_WARNING(Render_Vulkan,
                    "BCn texture patching skipped for stability (Android API {} < 28). "
                    "Driver version {}.{} would support patching, but may crash on older Android.",
                    api_level, major, minor);
            }
        } else if (patch_status == ADRENOTOOLS_BCN_BLOB) {
            LOG_INFO(Render_Vulkan, "Adreno driver supports BCn textures natively (no patch needed)");
        } else {
            LOG_INFO(Render_Vulkan,
                "Adreno driver does not support BCn texture patching (Android API {}, Driver {}.{})",
                api_level, major, minor);
        }
    }

    if (is_nvidia) {
        const auto arch = GetNvidiaArch();
        if (arch >= NvidiaArchitecture::Arch_AmpereOrNewer) {
            LOG_WARNING(Render_Vulkan, "Ampere and newer have broken float16 math");
            features.shader_float16_int8.shaderFloat16 = false;
        }

        // Use hardware depth/stencil blits instead when available
        if (!extensions.shader_stencil_export) {
            LOG_INFO(Render_Vulkan,
                     "NVIDIA: VK_EXT_shader_stencil_export not supported, using hardware blits "
                     "for depth/stencil operations");
            LOG_INFO(Render_Vulkan, "  D24S8 hardware blit support: {}",
                     is_blit_depth24_stencil8_supported);
            LOG_INFO(Render_Vulkan, "  D32S8 hardware blit support: {}",
                     is_blit_depth32_stencil8_supported);

            if (!is_blit_depth24_stencil8_supported && !is_blit_depth32_stencil8_supported) {
                LOG_WARNING(Render_Vulkan,
                            "NVIDIA: Neither shader export nor hardware blits available for "
                            "depth/stencil. Performance may be degraded.");
            }
        }
    }

    sets_per_pool = 64;
    // AMD GCN4 and older are told apart by their lack of float16, read before float16 is turned
    // off for newer AMD drivers below: checked after that, every AMD GPU looked like GCN4 and lost
    // VK_EXT_sampler_filter_minmax (an RDNA3 Radeon 780M logged it).
    const bool amd_gcn4_or_older = is_amd && !features.shader_float16_int8.shaderFloat16;
    if (is_amd_driver) {
        // AMD drivers need a higher amount of Sets per Pool in certain circumstances like in XC2.
        sets_per_pool = 96;

        // Disable VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT on AMD GCN4 and lower as it is broken.
        if (amd_gcn4_or_older) {
            LOG_WARNING(Render_Vulkan,
                        "AMD GCN4 and earlier have broken VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT");
            has_broken_cube_compatibility = true;
        }

        // AMD drivers (2026+) have broken float16 math on DKCR
        if (features.shader_float16_int8.shaderFloat16) {
            LOG_WARNING(Render_Vulkan,
                        "AMD drivers (2026+) have broken float16 math");
            features.shader_float16_int8.shaderFloat16 = false;
        }
    }

    if (extensions.sampler_filter_minmax && is_amd) {
        // Disable ext_sampler_filter_minmax on AMD GCN4 and lower as it is broken.
        if (amd_gcn4_or_older) {
            LOG_WARNING(Render_Vulkan,
                        "AMD GCN4 and earlier have broken VK_EXT_sampler_filter_minmax");
            RemoveExtension(extensions.sampler_filter_minmax,
                            VK_EXT_SAMPLER_FILTER_MINMAX_EXTENSION_NAME);
        }
    }

    if (features.shader_float16_int8.shaderFloat16 && is_intel_windows) {
        // Intel's compiler crashes when using fp16 on another game, disable it for the time being.
        LOG_WARNING(Render_Vulkan, "Intel has broken float16 math");
        features.shader_float16_int8.shaderFloat16 = false;
    }

    has_broken_compute =
        CheckBrokenCompute(properties.driver.driverID, properties.properties.driverVersion) &&
        !Settings::values.enable_compute_pipelines.GetValue();

    if (is_mvk) {
        LOG_WARNING(Render_Vulkan,
                    "MVK driver breaks when using more than 16 vertex attributes/bindings");
        properties.properties.limits.maxVertexInputAttributes =
            (std::min)(properties.properties.limits.maxVertexInputAttributes, 16U);
        properties.properties.limits.maxVertexInputBindings =
            (std::min)(properties.properties.limits.maxVertexInputBindings, 16U);
    }

    if (is_turnip || is_qualcomm) {
        LOG_WARNING(Render_Vulkan, "Driver requires higher-than-reported binding limits");
        properties.properties.limits.maxVertexInputBindings = 32;
    }

    const auto dyna_state = Settings::values.dyna_state.GetValue();
    switch (dyna_state) {
    case Settings::ExtendedDynamicState::Disabled:
        // Level 0: Disable all extended dynamic state extensions
        RemoveExtensionFeature(extensions.extended_dynamic_state, features.extended_dynamic_state,
                              VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
        RemoveExtensionFeature(extensions.extended_dynamic_state2, features.extended_dynamic_state2,
                              VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME);
        RemoveExtensionFeature(extensions.extended_dynamic_state3, features.extended_dynamic_state3,
                              VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
        dynamic_state3_blending = false;
        dynamic_state3_enables = false;
        break;
    case Settings::ExtendedDynamicState::EDS1:
        // Level 1: Enable EDS1, disable EDS2 and EDS3
        RemoveExtensionFeature(extensions.extended_dynamic_state2, features.extended_dynamic_state2,
                              VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME);
        RemoveExtensionFeature(extensions.extended_dynamic_state3, features.extended_dynamic_state3,
                              VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
        dynamic_state3_blending = false;
        dynamic_state3_enables = false;
        break;
    case Settings::ExtendedDynamicState::EDS2:
        // Level 2: Enable EDS1 + EDS2, disable EDS3
        RemoveExtensionFeature(extensions.extended_dynamic_state3, features.extended_dynamic_state3,
                              VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
        dynamic_state3_blending = false;
        dynamic_state3_enables = false;
        break;
    case Settings::ExtendedDynamicState::EDS3:
    default:
        // Level 3: Enable all (EDS1 + EDS2 + EDS3)
        break;
    }

    // VK_EXT_vertex_input_dynamic_state
    if (!Settings::values.vertex_input_dynamic_state.GetValue()) {
        RemoveExtensionFeature(extensions.vertex_input_dynamic_state, features.vertex_input_dynamic_state, VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME);
    }

    // Descriptors feature list
    {
        auto& descriptor_indexing = features.descriptor_indexing;
        descriptor_indexing.shaderInputAttachmentArrayDynamicIndexing = false;
        descriptor_indexing.shaderUniformTexelBufferArrayDynamicIndexing = false;
        descriptor_indexing.shaderStorageTexelBufferArrayDynamicIndexing = false;
        descriptor_indexing.shaderUniformBufferArrayNonUniformIndexing = false;
        descriptor_indexing.shaderStorageBufferArrayNonUniformIndexing = false;
        descriptor_indexing.shaderInputAttachmentArrayNonUniformIndexing = false;
        descriptor_indexing.descriptorBindingUniformBufferUpdateAfterBind = false;
        descriptor_indexing.descriptorBindingSampledImageUpdateAfterBind = false;
        descriptor_indexing.descriptorBindingStorageImageUpdateAfterBind = false;
        descriptor_indexing.descriptorBindingStorageBufferUpdateAfterBind = false;
        descriptor_indexing.descriptorBindingUniformTexelBufferUpdateAfterBind = false;
        descriptor_indexing.descriptorBindingStorageTexelBufferUpdateAfterBind = false;
        descriptor_indexing.descriptorBindingUpdateUnusedWhilePending = false;
        descriptor_indexing.descriptorBindingVariableDescriptorCount = false;
        descriptor_indexing.runtimeDescriptorArray = false;
    }

    // VK_EXT_descriptor_buffer requires VK_KHR_buffer_device_address
    if (extensions.descriptor_buffer && !features.buffer_device_address.bufferDeviceAddress) {
        LOG_WARNING(Render_Vulkan, "Descriptor buffer needs buffer device address, disabling.");
        RemoveExtensionFeature(extensions.descriptor_buffer, features.descriptor_buffer,
                               VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);
    }
    // PERF-17, DUFOLIUM_PERF_KEEP_BDA=1: keep bufferDeviceAddress when the driver reports it, with
    // or without descriptor buffer. On Vulkan 1.2+ the feature is core and the extension is never
    // loaded, so extensions.buffer_device_address (what IsBufferDeviceAddressSupported reads)
    // follows the feature. Capture/replay and multi-device stay off.
    const bool bda_reported = features.buffer_device_address.bufferDeviceAddress != VK_FALSE;
    const bool keep_bda = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_KEEP_BDA");
        return value != nullptr && value[0] == '1';
    }();
    if (keep_bda && bda_reported &&
        (instance_version >= VK_API_VERSION_1_2 ||
         loaded_extensions.contains(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME))) {
        extensions.buffer_device_address = true;
        features.buffer_device_address.bufferDeviceAddressCaptureReplay = VK_FALSE;
        features.buffer_device_address.bufferDeviceAddressMultiDevice = VK_FALSE;
    } else if (!extensions.descriptor_buffer) {
        RemoveExtensionFeature(extensions.buffer_device_address, features.buffer_device_address,
                               VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
    }
    LOG_INFO(Render_Vulkan,
             "Device driver: {} (id {}), info \"{}\", driver version 0x{:08x}, conformance "
             "{}.{}.{}.{}, Vulkan {}.{}.{}; "
             "bufferDeviceAddress reported {} enabled {} used {}; descriptor buffer extension {}, "
             "descriptorBuffer enabled {}; DUFOLIUM_PERF_KEEP_BDA {}",
             properties.driver.driverName, static_cast<u32>(properties.driver.driverID),
             properties.driver.driverInfo, properties.properties.driverVersion,
             properties.driver.conformanceVersion.major, properties.driver.conformanceVersion.minor,
             properties.driver.conformanceVersion.subminor,
             properties.driver.conformanceVersion.patch, VK_API_VERSION_MAJOR(properties.properties.apiVersion),
             VK_API_VERSION_MINOR(properties.properties.apiVersion),
             VK_API_VERSION_PATCH(properties.properties.apiVersion), bda_reported ? 1 : 0,
             features.buffer_device_address.bufferDeviceAddress ? 1 : 0,
             extensions.buffer_device_address ? 1 : 0,
             supported_extensions.contains(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME) ? "reported"
                                                                                    : "absent",
             extensions.descriptor_buffer ? 1 : 0, keep_bda ? "on" : "off");
    // PERF-18, DUFOLIUM_PERF_BARRIER_MERGE=1: the command buffer wrapper drops memory barriers
    // that an earlier barrier of the same command buffer already does (vulkan_wrapper.cpp).
    if (const char* const merge = std::getenv("DUFOLIUM_PERF_BARRIER_MERGE");
        merge != nullptr && merge[0] == '1') {
        vk::g_nx2_barrier_merge = true;
        LOG_INFO(Render_Vulkan, "Barrier merge (PERF-18): on");
    }

    // The float16 workarounds above keep shaders from doing float16 arithmetic. Cooperative
    // matrices only pass 16-bit floats to the tensor cores and back, so they keep the device
    // feature, which no other shader then uses.
    float16_math = features.shader_float16_int8.shaderFloat16;
    if (extensions.cooperative_matrix) {
        features.shader_float16_int8.shaderFloat16 = VK_TRUE;
        LOG_INFO(Render_Vulkan, "VK_KHR_cooperative_matrix enabled for guest tensor operations");
    }

    logical = vk::Device::Create(physical, queue_cis, ExtensionListForVulkan(loaded_extensions), first_next, dld);
    created_extensions.assign(loaded_extensions.begin(), loaded_extensions.end());
    created_next = first_next;
    // The diagnostics struct lives on this stack frame only.
    side_logical_allowed = !use_diagnostics_nv;

    graphics_queue = logical.GetQueue(graphics_family);
    present_queue = logical.GetQueue(present_family);

    // DUFOLIUM_TEST_DEVICE_MEMORY_LOG=1 (log only): every memory type with all its property
    // flags (lazily allocated, protected included) and heap, and the sparse features, once per
    // device, to size uses of lazily allocated or sparse memory.
    {
        static const bool memory_log = [] {
            const char* const value = std::getenv("DUFOLIUM_TEST_DEVICE_MEMORY_LOG");
            const bool on = value != nullptr && value[0] == '1';
            LOG_INFO(Render_Vulkan, "Device memory log: {}",
                     on ? "on (DUFOLIUM_TEST_DEVICE_MEMORY_LOG=1)" : "off (default)");
            return on;
        }();
        if (memory_log) [[unlikely]] {
            const auto props = physical.GetMemoryProperties().memoryProperties;
            for (u32 i = 0; i < props.memoryHeapCount; ++i) {
                LOG_INFO(Render_Vulkan, "Device memory heap {}: {} MiB, flags {:#x}", i,
                         props.memoryHeaps[i].size >> 20, props.memoryHeaps[i].flags);
            }
            for (u32 i = 0; i < props.memoryTypeCount; ++i) {
                const VkMemoryPropertyFlags f = props.memoryTypes[i].propertyFlags;
                LOG_INFO(Render_Vulkan,
                         "Device memory type {}: heap {}, flags {:#x} (device-local {}, "
                         "host-visible {}, coherent {}, cached {}, lazily allocated {}, "
                         "protected {})",
                         i, props.memoryTypes[i].heapIndex, f,
                         (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
                         (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0,
                         (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0,
                         (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0,
                         (f & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) != 0,
                         (f & VK_MEMORY_PROPERTY_PROTECTED_BIT) != 0);
            }
            const VkPhysicalDeviceFeatures sparse = physical.GetFeatures();
            LOG_INFO(Render_Vulkan,
                     "Device sparse features: binding {}, residency buffer {}, image 2D {}, "
                     "image 3D {}, aliased {}",
                     sparse.sparseBinding != VK_FALSE, sparse.sparseResidencyBuffer != VK_FALSE,
                     sparse.sparseResidencyImage2D != VK_FALSE,
                     sparse.sparseResidencyImage3D != VK_FALSE,
                     sparse.sparseResidencyAliased != VK_FALSE);
        }
    }

    // DUFOLIUM_TEST_ONE_COPY_PROBE: log only, once per device.
    OneCopyProbe::Run(*this, loaded_extensions.contains("VK_KHR_external_memory_fd") &&
                                 loaded_extensions.contains("VK_EXT_external_memory_dma_buf"));

    VmaVulkanFunctions functions{};
    functions.vkGetInstanceProcAddr = dld.vkGetInstanceProcAddr;
    functions.vkGetDeviceProcAddr = dld.vkGetDeviceProcAddr;
    MapGuard::Install(dld, functions);

    // DUFOLIUM_TEST_ALLOCATOR_LOCKS=1 (off by default): the allocator keeps its own locks, for
    // calls that reach it from two threads at once (DUFOLIUM_ALLOCATOR_USE_METER names them).
    const char* const allocator_locks_value = std::getenv("DUFOLIUM_TEST_ALLOCATOR_LOCKS");
    const bool allocator_locks = allocator_locks_value != nullptr && allocator_locks_value[0] == '1';
    if (allocator_locks_value != nullptr) {
        LOG_INFO(Render_Vulkan,
                 "Allocator locks: {} (DUFOLIUM_TEST_ALLOCATOR_LOCKS={}), a test; off = the "
                 "callers are trusted to never overlap",
                 allocator_locks ? "on" : "off", allocator_locks_value);
    }
    VmaAllocatorCreateFlags flags =
        allocator_locks ? 0 : VMA_ALLOCATOR_CREATE_EXTERNALLY_SYNCHRONIZED_BIT;
    if (extensions.memory_budget) {
        flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
    }
    if (extensions.buffer_device_address) {
        flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    }
    // DUFOLIUM_VRAM_LIMIT_MIB: VMA fails allocations past the limit, like a smaller card.
    std::array<VkDeviceSize, VK_MAX_MEMORY_HEAPS> heap_size_limits;
    heap_size_limits.fill(VK_WHOLE_SIZE);
    if (heap_size_limit != 0) {
        const auto memory_properties = physical.GetMemoryProperties().memoryProperties;
        for (u32 heap = 0; heap < memory_properties.memoryHeapCount; ++heap) {
            if (memory_properties.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                heap_size_limits[heap] = heap_size_limit;
            }
        }
    }
    static const VmaDeviceMemoryCallbacks memory_churn_callbacks{
        .pfnAllocate = &VmaMemoryChurn::OnAllocate,
        .pfnFree = &VmaMemoryChurn::OnFree,
        .pUserData = nullptr,
    };
    const bool memory_churn_log = [] {
        const char* const value = std::getenv("DUFOLIUM_GPU_PROFILE");
        return value != nullptr && value[0] != '0';
    }();
    const bool memory_alloc_log = VmaAllocLogEnabled();
    g_vma_memory_churn.churn_log = memory_churn_log;
    g_vma_memory_churn.alloc_log = memory_alloc_log;
    // DUFOLIUM_TEST_VMA_BLOCK_MIB=<n> (restart, read once; off by default): VMA's preferred block
    // size for the default pools in MiB instead of 16. Allocations over half a block get their own
    // memory. Question: do smaller blocks cut the ~600 MiB the default pools keep empty in town
    // without more hitches?
    const VkDeviceSize vma_block_bytes = [] {
        // DUFOLIUM_TEST_VMA_BLOCK_KIB=<n> (restart, read once; off by default, wins over
        // DUFOLIUM_TEST_VMA_BLOCK_MIB): the block size in KiB, for sizes just over 16 MiB. 960x540
        // half-float targets take 4100 KiB each, so a 16 MiB block holds 3 of them and keeps
        // 4084 KiB it cannot use; 16400 KiB holds 4. Question: does the default pools' empty space
        // drop without more hitches?
        if (const char* const kib_value = std::getenv("DUFOLIUM_TEST_VMA_BLOCK_KIB")) {
            const u64 kib = std::strtoull(kib_value, nullptr, 10);
            if (kib >= 1024 && kib <= (u64{256} << 10)) {
                LOG_INFO(Render_Vulkan,
                         "VMA default pool blocks: {} KiB, allocations over {} KiB get their own "
                         "memory (DUFOLIUM_TEST_VMA_BLOCK_KIB={})",
                         kib, kib / 2, kib_value);
                return static_cast<VkDeviceSize>(kib << 10);
            }
            LOG_INFO(Render_Vulkan, "VMA default pool blocks: DUFOLIUM_TEST_VMA_BLOCK_KIB={} "
                                    "ignored (1024 to 262144)",
                     kib_value);
        }
        const char* const value = std::getenv("DUFOLIUM_TEST_VMA_BLOCK_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        if (mib == 0 || mib > 256) {
            LOG_INFO(Render_Vulkan, "VMA default pool blocks: 16 MiB (default)");
            return VkDeviceSize{16} << 20;
        }
        LOG_INFO(Render_Vulkan,
                 "VMA default pool blocks: {} MiB, allocations over {} KiB get their own memory "
                 "(DUFOLIUM_TEST_VMA_BLOCK_MIB)",
                 mib, mib * 512);
        return static_cast<VkDeviceSize>(mib << 20);
    }();
    const VmaAllocatorCreateInfo allocator_info{
            .flags = flags,
            .physicalDevice = physical,
            .device = *logical,
            // 16 MiB blocks on discrete GPUs too: with 256 MiB ones, Switch 2 titles' mix of
            // texture sizes left ~38% of the image blocks empty (2 GB of an 8 GB card in title
            // 1), which the texture cache counted as used and kept evicting textures for. With
            // 64 MiB ones textures created and deleted by the thousand still left ~1.7 GB of holes
            // after ten minutes, with 32 MiB ones ~0.5 GB: a block drains only once all of its
            // images are gone, and fewer per block drain sooner. VMA gives allocations over half a
            // block (8 MiB) their own memory, which goes back to the driver when they are freed.
            .preferredLargeHeapBlockSize = vma_block_bytes,
            .pAllocationCallbacks = nullptr,
            .pDeviceMemoryCallbacks =
                memory_churn_log || memory_alloc_log || GetGpuAllocPace().rate_bytes_per_s != 0
                    ? &memory_churn_callbacks
                    : nullptr,
            .pHeapSizeLimit = heap_size_limit != 0 ? heap_size_limits.data() : nullptr,
            .pVulkanFunctions = &functions,
            .instance = instance,
            .vulkanApiVersion = ApiVersion(),
            .pTypeExternalMemoryHandleTypes = nullptr,
    };

    vk::Check(vmaCreateAllocator(&allocator_info, &allocator));

    owns_static_pipeline_cache = surface != VkSurfaceKHR{};
    LoadStaticPipelineCache();

    // Initialize GPU logging if enabled
    InitializeGPULogging();
}

Device::~Device() {
    SaveStaticPipelineCache();
    ShutdownGPULogging();
    for (auto& pools : separate_pools) {
        for (VmaPool pool : pools) {
            if (pool != VK_NULL_HANDLE) {
                vmaDestroyPool(allocator, pool);
            }
        }
    }
    vmaDestroyAllocator(allocator);
}

VkDeviceSize Device::SeparatePoolBlockBytes(SeparatePool kind) {
    static const VkDeviceSize buffer_block = [] {
        // 4 MiB by default: 16 MiB blocks held ~470 MiB free in town while buffers kept 75 MiB
        // live in them. DUFOLIUM_TEST_BUFFER_POOL_BLOCK_MIB=<n> overrides it (16: the old size).
        const char* const value = std::getenv("DUFOLIUM_TEST_BUFFER_POOL_BLOCK_MIB");
        const u64 env_mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        const u64 mib = env_mib != 0 ? env_mib : DeviceBufferPoolBlockMiB;
        LOG_INFO(Render_Vulkan,
                 "Buffer cache pool blocks: {} MiB, buffers up to {} KiB suballocated{}", mib,
                 mib * 512, env_mib != 0 ? " (DUFOLIUM_TEST_BUFFER_POOL_BLOCK_MIB)" : "");
        return static_cast<VkDeviceSize>(mib << 20);
    }();
    return kind == SeparatePool::DeviceBuffers ? buffer_block : SeparatePoolBlockSize;
}

VmaPool Device::GetSeparatePool(SeparatePool kind, u32 memory_type) const {
    std::scoped_lock lk{separate_pools_mutex};
    VmaPool& pool = separate_pools[static_cast<u32>(kind)][memory_type];
    if (pool == VK_NULL_HANDLE) {
        const VmaPoolCreateInfo ci{
            .memoryTypeIndex = memory_type,
            .flags = 0,
            .blockSize = SeparatePoolBlockBytes(kind),
            .minBlockCount = 0,
            .maxBlockCount = 0,
            .priority = 0.f,
            .minAllocationAlignment = 0,
            .pMemoryAllocateNext = nullptr,
        };
        if (vmaCreatePool(allocator, &ci, &pool) != VK_SUCCESS) {
            pool = VK_NULL_HANDLE;
        }
    }
    return pool;
}

void Device::LoadStaticPipelineCache() {
    const auto create = [this](size_t size, const void* data) {
        static_pipeline_cache = logical.CreatePipelineCache({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .initialDataSize = size,
            .pInitialData = data,
        });
    };
    if (!owns_static_pipeline_cache) {
        create(0, nullptr);
        return;
    }
    const auto filename = StaticPipelineCacheFilename();
    if (filename.empty()) {
        create(0, nullptr);
        return;
    }
    std::vector<char> data;
    try {
        std::ifstream file(filename, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            create(0, nullptr);
            return;
        }
        file.exceptions(std::ifstream::failbit | std::ifstream::badbit);
        const size_t total = static_cast<size_t>(file.tellg());
        file.seekg(0, std::ios::beg);
        std::array<char, 8> magic{};
        u32 version{};
        if (total < magic.size() + sizeof(version)) {
            create(0, nullptr);
            return;
        }
        file.read(magic.data(), magic.size())
            .read(reinterpret_cast<char*>(&version), sizeof(version));
        if (magic != STATIC_CACHE_MAGIC_NUMBER || version != STATIC_CACHE_VERSION) {
            create(0, nullptr);
            return;
        }
        data.resize(total - magic.size() - sizeof(version));
        file.read(data.data(), static_cast<std::streamsize>(data.size()));
    } catch (const std::ios_base::failure& e) {
        create(0, nullptr);
        return;
    }
    create(data.size(), data.empty() ? nullptr : data.data());
}

void Device::SaveStaticPipelineCache() const {
    if (!owns_static_pipeline_cache || !static_pipeline_cache) {
        return;
    }
    const auto filename = StaticPipelineCacheFilename();
    if (filename.empty()) {
        return;
    }
    size_t size = 0;
    std::vector<char> data;
    static_pipeline_cache.Read(&size, nullptr);
    if (size == 0) {
        return;
    }
    data.resize(size);
    static_pipeline_cache.Read(&size, data.data());
    try {
        std::ofstream file(filename, std::ios::binary | std::ios::trunc);
        file.exceptions(std::ofstream::failbit);
        if (!file.is_open()) {
            return;
        }
        file.write(STATIC_CACHE_MAGIC_NUMBER.data(), STATIC_CACHE_MAGIC_NUMBER.size())
            .write(reinterpret_cast<const char*>(&STATIC_CACHE_VERSION),
                   sizeof(STATIC_CACHE_VERSION))
            .write(data.data(), static_cast<std::streamsize>(size));
    } catch (const std::ios_base::failure& e) {
        Common::FS::RemoveFile(filename);
    }
}

VkFormat Device::GetSupportedFormat(VkFormat wanted_format, VkFormatFeatureFlags wanted_usage,
                                    FormatType format_type) const {
    if (IsFormatSupported(wanted_format, wanted_usage, format_type)) {
        return wanted_format;
    }
    // The wanted format is not supported by hardware, search for alternatives
    const VkFormat* alternatives = GetFormatAlternatives(wanted_format);
    if (alternatives == nullptr) {
        LOG_ERROR(Render_Vulkan,
                  "Format={} with usage={} and type={} has no defined alternatives and host "
                  "hardware does not support it",
                  wanted_format, wanted_usage, format_type);
        return wanted_format;
    }

    std::size_t i = 0;
    for (VkFormat alternative = *alternatives; alternative; alternative = alternatives[++i]) {
        if (!IsFormatSupported(alternative, wanted_usage, format_type)) {
            continue;
        }
        LOG_DEBUG(Render_Vulkan,
                  "Emulating format={} with alternative format={} with usage={} and type={}",
                  wanted_format, alternative, wanted_usage, format_type);
        return alternative;
    }

    // No alternatives found, panic
    LOG_ERROR(Render_Vulkan,
              "Format={} with usage={} and type={} is not supported by the host hardware and "
              "doesn't support any of the alternatives",
              wanted_format, wanted_usage, format_type);
    return wanted_format;
}

void Device::ReportLoss() const {
    LOG_CRITICAL(Render_Vulkan, "Device loss occurred!");
    ReportDeviceFault();
    if (!loss_reported.test_and_set()) {
        std::function<void()> reporter;
        {
            std::scoped_lock lock{loss_reporter_mutex};
            reporter = loss_reporter;
        }
        if (reporter) {
            reporter();
        }
    }

    // Wait for the log to flush and for Nsight Aftermath to dump the results
    std::this_thread::sleep_for(std::chrono::seconds{15});
}

void Device::ReportDeviceFault() const {
    if (!device_fault_features.deviceFault || !dld.vkGetDeviceFaultInfoEXT) {
        LOG_CRITICAL(Render_Vulkan, "Device fault info: not supported by the driver");
        return;
    }
    VkDeviceFaultCountsEXT counts{.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
    VkResult result = dld.vkGetDeviceFaultInfoEXT(*logical, &counts, nullptr);
    if (result != VK_SUCCESS) {
        LOG_CRITICAL(Render_Vulkan, "Device fault info: query failed ({})",
                     static_cast<int>(result));
        return;
    }
    std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
    std::vector<VkDeviceFaultVendorInfoEXT> vendor_infos(counts.vendorInfoCount);
    counts.vendorBinarySize = 0;
    VkDeviceFaultInfoEXT info{
        .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT,
        .pAddressInfos = addresses.data(),
        .pVendorInfos = vendor_infos.data(),
    };
    result = dld.vkGetDeviceFaultInfoEXT(*logical, &counts, &info);
    if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
        LOG_CRITICAL(Render_Vulkan, "Device fault info: query failed ({})",
                     static_cast<int>(result));
        return;
    }
    LOG_CRITICAL(Render_Vulkan, "Device fault: {} ({} addresses, {} vendor records)",
                 info.description, counts.addressInfoCount, counts.vendorInfoCount);
    for (u32 i = 0; i < counts.addressInfoCount; ++i) {
        const VkDeviceFaultAddressInfoEXT& address = addresses[i];
        const char* type = "unknown";
        switch (address.addressType) {
        case VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT:
            type = "none";
            break;
        case VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT:
            type = "invalid read";
            break;
        case VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT:
            type = "invalid write";
            break;
        case VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT:
            type = "invalid execute";
            break;
        case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT:
            type = "instruction pointer (unknown)";
            break;
        case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT:
            type = "instruction pointer (invalid)";
            break;
        case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT:
            type = "instruction pointer (fault)";
            break;
        default:
            break;
        }
        const VkDeviceSize precision = (std::max)(address.addressPrecision, VkDeviceSize{1});
        const VkDeviceSize lower = address.reportedAddress & ~(precision - 1);
        LOG_CRITICAL(Render_Vulkan, "Device fault address {}: {} at {:#x} (range [{:#x}, {:#x}))",
                     i, type, address.reportedAddress, lower, lower + precision);
    }
    for (u32 i = 0; i < counts.vendorInfoCount; ++i) {
        const VkDeviceFaultVendorInfoEXT& vendor = vendor_infos[i];
        LOG_CRITICAL(Render_Vulkan, "Device fault vendor record {}: {} (code {:#x}, data {:#x})", i,
                     vendor.description, vendor.vendorFaultCode, vendor.vendorFaultData);
    }
}

void Device::SaveShader(std::span<const u32> spirv) const {
    if (nsight_aftermath_tracker) {
        nsight_aftermath_tracker->SaveShader(spirv);
    }
}

bool Device::ComputeIsOptimalAstcSupported() {
    static constexpr std::array<VkFormat, 28> astc_formats = {
        VK_FORMAT_ASTC_4x4_UNORM_BLOCK,   VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
        VK_FORMAT_ASTC_5x4_UNORM_BLOCK,   VK_FORMAT_ASTC_5x4_SRGB_BLOCK,
        VK_FORMAT_ASTC_5x5_UNORM_BLOCK,   VK_FORMAT_ASTC_5x5_SRGB_BLOCK,
        VK_FORMAT_ASTC_6x5_UNORM_BLOCK,   VK_FORMAT_ASTC_6x5_SRGB_BLOCK,
        VK_FORMAT_ASTC_6x6_UNORM_BLOCK,   VK_FORMAT_ASTC_6x6_SRGB_BLOCK,
        VK_FORMAT_ASTC_8x5_UNORM_BLOCK,   VK_FORMAT_ASTC_8x5_SRGB_BLOCK,
        VK_FORMAT_ASTC_8x6_UNORM_BLOCK,   VK_FORMAT_ASTC_8x6_SRGB_BLOCK,
        VK_FORMAT_ASTC_8x8_UNORM_BLOCK,   VK_FORMAT_ASTC_8x8_SRGB_BLOCK,
        VK_FORMAT_ASTC_10x5_UNORM_BLOCK,  VK_FORMAT_ASTC_10x5_SRGB_BLOCK,
        VK_FORMAT_ASTC_10x6_UNORM_BLOCK,  VK_FORMAT_ASTC_10x6_SRGB_BLOCK,
        VK_FORMAT_ASTC_10x8_UNORM_BLOCK,  VK_FORMAT_ASTC_10x8_SRGB_BLOCK,
        VK_FORMAT_ASTC_10x10_UNORM_BLOCK, VK_FORMAT_ASTC_10x10_SRGB_BLOCK,
        VK_FORMAT_ASTC_12x10_UNORM_BLOCK, VK_FORMAT_ASTC_12x10_SRGB_BLOCK,
        VK_FORMAT_ASTC_12x12_UNORM_BLOCK, VK_FORMAT_ASTC_12x12_SRGB_BLOCK,
    };
    first_missing_astc_format = VK_FORMAT_UNDEFINED;
    missing_astc_features = 0;
    if (!features.features.textureCompressionASTC_LDR) {
        first_missing_astc_format = astc_formats.front();
    }
    const VkFormatFeatureFlags format_feature_usage{
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT};
    for (const auto format : astc_formats) {
        const auto physical_format_properties{physical.GetFormatProperties(format)};
        const VkFormatFeatureFlags missing =
            format_feature_usage & ~physical_format_properties.optimalTilingFeatures;
        if (missing != 0) {
            first_missing_astc_format = format;
            missing_astc_features = missing;
            return false;
        }
    }
    if (!features.features.textureCompressionASTC_LDR) {
        missing_astc_features = format_feature_usage;
        return false;
    }
    return true;
}

void Device::LogAstcStartupLine(Settings::AstcDecodeMode decode_mode,
                                Settings::AstcRecompression recompression) const {
    const auto decode_name = [](Settings::AstcDecodeMode mode) -> const char* {
        switch (mode) {
        case Settings::AstcDecodeMode::Cpu:
            return "Cpu";
        case Settings::AstcDecodeMode::Gpu:
            return "Gpu";
        case Settings::AstcDecodeMode::CpuAsynchronous:
            return "CpuAsynchronous";
        default:
            return "Unknown";
        }
    };
    const auto recompression_name = [](Settings::AstcRecompression mode) -> const char* {
        switch (mode) {
        case Settings::AstcRecompression::Uncompressed:
            return "Uncompressed";
        case Settings::AstcRecompression::Bc1:
            return "Bc1";
        case Settings::AstcRecompression::Bc3:
            return "Bc3";
        default:
            return "Unknown";
        }
    };
    auto feature_names = [](VkFormatFeatureFlags missing) {
        std::string names;
        const auto append = [&names](const char* name) {
            if (!names.empty()) {
                names += "|";
            }
            names += name;
        };
        if ((missing & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0) {
            append("SAMPLED_IMAGE");
        }
        if ((missing & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0) {
            append("SAMPLED_IMAGE_FILTER_LINEAR");
        }
        if ((missing & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) != 0) {
            append("TRANSFER_SRC");
        }
        if ((missing & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) != 0) {
            append("TRANSFER_DST");
        }
        if (names.empty()) {
            names = "none";
        }
        return names;
    };
    if (is_optimal_astc_supported) {
        LOG_INFO(Render_Vulkan,
                 "ASTC startup: native=true accelerate_astc={} astc_recompression={}",
                 decode_name(decode_mode), recompression_name(recompression));
        return;
    }
    LOG_INFO(Render_Vulkan,
             "ASTC startup: native=false first_missing_format={} missing_features={} "
             "accelerate_astc={} astc_recompression={}",
             static_cast<u32>(first_missing_astc_format), feature_names(missing_astc_features),
             decode_name(decode_mode), recompression_name(recompression));
}

bool Device::TestDepthStencilBlits(VkFormat format) const {
    static constexpr VkFormatFeatureFlags required_features =
        VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    const auto test_features = [](VkFormatProperties props) {
        return (props.optimalTilingFeatures & required_features) == required_features;
    };
    return test_features(format_properties.at(format));
}

bool Device::IsFormatSupported(VkFormat wanted_format, VkFormatFeatureFlags wanted_usage,
                               FormatType format_type) const {
    const auto it = format_properties.find(wanted_format);
    if (it == format_properties.end()) {
        UNIMPLEMENTED_MSG("Unimplemented format query={}", wanted_format);
        return true;
    }
    const auto supported_usage = GetFormatFeatures(it->second, format_type);
    return (supported_usage & wanted_usage) == wanted_usage;
}

std::string Device::GetDriverName() const {
    return vk::GetDriverName(properties.driver);
}

bool Device::ShouldBoostClocks() const {
    const auto driver_id = properties.driver.driverID;
    const auto vendor_id = properties.properties.vendorID;
    const auto device_id = properties.properties.deviceID;

    const bool validated_driver =
        driver_id == VK_DRIVER_ID_AMD_PROPRIETARY || driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
        driver_id == VK_DRIVER_ID_MESA_RADV || driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY ||
        driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS ||
        driver_id == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA ||
        driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY || driver_id == VK_DRIVER_ID_MESA_TURNIP ||
        driver_id == VK_DRIVER_ID_SAMSUNG_PROPRIETARY;

    const bool is_steam_deck = (vendor_id == 0x1002 && device_id == 0x163F) ||
                               (vendor_id == 0x1002 && device_id == 0x1435);

    const bool is_debugging = this->HasDebuggingToolAttached();

    return validated_driver && !is_steam_deck && !is_debugging;
}

bool Device::HasTimelineSemaphore() const {
    if (GetDriverID() == VK_DRIVER_ID_MESA_TURNIP) {
        // DUFOLIUM_TEST_TURNIP_TIMELINE=1 (a test, restart): use the driver's timeline semaphores
        // on Turnip too, in place of a fence and a wait thread per submission.
        static const bool on = [this] {
            const char* const value = std::getenv("DUFOLIUM_TEST_TURNIP_TIMELINE");
            const bool enabled = value != nullptr && value[0] == '1' &&
                                 features.timeline_semaphore.timelineSemaphore;
            LOG_INFO(Render_Vulkan, "Turnip submission sync: {}",
                     enabled ? "timeline semaphore (DUFOLIUM_TEST_TURNIP_TIMELINE=1)"
                             : "fence per submission (default)");
            return enabled;
        }();
        return on;
    }
    return features.timeline_semaphore.timelineSemaphore;
}

bool Device::MustEmulateBGR565() const {
    return Settings::values.emulate_bgr565.GetValue();
}

bool Device::GetSuitability(bool requires_swapchain) {
    // Assume we will be suitable.
    bool suitable = true;

    // Configure properties.
    VkPhysicalDeviceVulkan12Features features_1_2{};
    VkPhysicalDeviceVulkan13Features features_1_3{};

    // Configure properties.
    properties.properties = physical.GetProperties();

    // Set instance version.
    instance_version = properties.properties.apiVersion;

    // Minimum of API version 1.1 is required. (This is well-supported.)
    ASSERT(instance_version >= VK_API_VERSION_1_1);

    // Get available extensions.
    auto extension_properties = physical.EnumerateDeviceExtensionProperties();

    // Get the set of supported extensions.
    supported_extensions.clear();
    for (const VkExtensionProperties& property : extension_properties) {
        supported_extensions.insert(property.extensionName);
    }
    // Log only (one line): the import/export paths a shared guest-and-GPU memory design would need
    // (one copy of guest buffers instead of a guest copy plus a device-local twin).
    LOG_INFO(Render_Vulkan,
             "External memory reported: android_hardware_buffer {}, dma_buf {}, memory_fd {}, "
             "memory_host {}",
             supported_extensions.contains("VK_ANDROID_external_memory_android_hardware_buffer"),
             supported_extensions.contains("VK_EXT_external_memory_dma_buf"),
             supported_extensions.contains("VK_KHR_external_memory_fd"),
             supported_extensions.contains("VK_EXT_external_memory_host"));

    // Generate list of extensions to load.
    loaded_extensions.clear();

#define EXTENSION(prefix, macro_name, var_name)                                                    \
    if (supported_extensions.contains(VK_##prefix##_##macro_name##_EXTENSION_NAME)) {              \
            loaded_extensions.insert(VK_##prefix##_##macro_name##_EXTENSION_NAME);                     \
            extensions.var_name = true;                                                                \
    }
#define FEATURE_EXTENSION(prefix, struct_name, macro_name, var_name)                               \
    if (supported_extensions.contains(VK_##prefix##_##macro_name##_EXTENSION_NAME)) {              \
            loaded_extensions.insert(VK_##prefix##_##macro_name##_EXTENSION_NAME);                     \
            extensions.var_name = true;                                                                \
    }

    if (instance_version < VK_API_VERSION_1_2) {
        FOR_EACH_VK_FEATURE_1_2(FEATURE_EXTENSION);
    }
    if (instance_version < VK_API_VERSION_1_3) {
        FOR_EACH_VK_FEATURE_1_3(FEATURE_EXTENSION);
    }

    FOR_EACH_VK_FEATURE_EXT(FEATURE_EXTENSION);
    FOR_EACH_VK_EXTENSION(EXTENSION);

    extensions.depth_stencil_resolve =
        extensions.depth_stencil_resolve &&
        (instance_version >= VK_API_VERSION_1_2 || extensions.create_renderpass2);
    RemoveExtensionIfUnsuitable(extensions.depth_stencil_resolve,
                                VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME);

    // DUFOLIUM_TEST_ONE_COPY_PROBE: the import extensions, only with the probe on.
    OneCopyProbe::AddExtensions(supported_extensions, loaded_extensions);

    if (supported_extensions.contains(VK_KHR_ROBUSTNESS_2_EXTENSION_NAME)) {
        loaded_extensions.erase(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
        loaded_extensions.insert(VK_KHR_ROBUSTNESS_2_EXTENSION_NAME);
        extensions.robustness_2 = true;
    } else if (supported_extensions.contains(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME)) {
        loaded_extensions.insert(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
        extensions.robustness_2 = true;
    } else {
        extensions.robustness_2 = false;
    }

#undef FEATURE_EXTENSION
#undef EXTENSION

// Some extensions are mandatory. Check those.
#define CHECK_EXTENSION(extension_name)                                                            \
    if (!loaded_extensions.contains(extension_name)) {                                             \
            LOG_ERROR(Render_Vulkan, "Missing required extension {}", extension_name);                 \
            suitable = false;                                                                          \
    }

#define LOG_EXTENSION(extension_name)                                                              \
    if (!loaded_extensions.contains(extension_name)) {                                             \
            LOG_INFO(Render_Vulkan, "Device doesn't support extension {}", extension_name);            \
    }

    FOR_EACH_VK_RECOMMENDED_EXTENSION(LOG_EXTENSION);
    FOR_EACH_VK_MANDATORY_EXTENSION(CHECK_EXTENSION);

    if (requires_swapchain) {
        CHECK_EXTENSION(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }

    if (instance_version < VK_API_VERSION_1_2) {
        CHECK_EXTENSION(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
    }

#undef LOG_EXTENSION
#undef CHECK_EXTENSION

    // Generate the linked list of features to test.
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

    // Set next pointer.
    void** next = &features2.pNext;

    // Vulkan 1.2 and 1.3 features
    if (instance_version >= VK_API_VERSION_1_2) {
        features_1_2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        features_1_3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

        features_1_2.pNext = &features_1_3;

        *next = &features_1_2;
    }

// Test all features we know about. If the feature is not available in core at our
// current API version, and was not enabled by an extension, skip testing the feature.
// We set the structure sType explicitly here as it is zeroed by the constructor.
#define FEATURE(prefix, struct_name, macro_name, var_name)                                         \
    features.var_name.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_##macro_name##_FEATURES;           \
        SetNext(next, features.var_name);

#define EXT_FEATURE(prefix, struct_name, macro_name, var_name)                                     \
    if (extensions.var_name) {                                                                     \
            features.var_name.sType =                                                                  \
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_##macro_name##_FEATURES_##prefix;                    \
            SetNext(next, features.var_name);                                                          \
    }

    FOR_EACH_VK_FEATURE_1_1(FEATURE);
    FOR_EACH_VK_FEATURE_EXT(EXT_FEATURE);
    if (instance_version >= VK_API_VERSION_1_2) {
        FOR_EACH_VK_FEATURE_1_2(FEATURE);
    } else {
        FOR_EACH_VK_FEATURE_1_2(EXT_FEATURE);
    }
    if (instance_version >= VK_API_VERSION_1_3) {
        FOR_EACH_VK_FEATURE_1_3(FEATURE);
    } else {
        FOR_EACH_VK_FEATURE_1_3(EXT_FEATURE);
    }

#undef EXT_FEATURE
#undef FEATURE

    // VK_EXT_device_fault: what the driver knows about a device loss (ReportLoss).
    const bool has_device_fault_extension =
        supported_extensions.contains(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
    if (has_device_fault_extension) {
        device_fault_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
        SetNext(next, device_fault_features);
    }

    // Perform the feature test.
    physical.GetFeatures2(features2);

    if (has_device_fault_extension) {
        loaded_extensions.insert(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
        device_fault_features.deviceFaultVendorBinary = VK_FALSE;
    }

    // Base Vulkan 1.0 features are always valid regardless of instance version.
    features.features = features2.features;

// Some features are mandatory. Check those.
#define CHECK_FEATURE(feature, name)                                                               \
    if (!features.feature.name) {                                                                  \
        if (IsMoltenVK() && (strcmp(#name, "geometryShader") == 0 ||                               \
                            strcmp(#name, "logicOp") == 0 ||                                       \
                            strcmp(#name, "shaderCullDistance") == 0 ||                            \
                            strcmp(#name, "wideLines") == 0)) {                                    \
            LOG_INFO(Render_Vulkan, "MoltenVK missing feature {} - using fallback", #name);       \
        } else {                                                                                    \
            LOG_ERROR(Render_Vulkan, "Missing required feature {}", #name);                        \
            suitable = false;                                                                       \
        }                                                                                           \
    }

#define LOG_FEATURE(feature, name)                                                                 \
    if (!features.feature.name) {                                                                  \
            LOG_INFO(Render_Vulkan, "Device doesn't support feature {}", #name);                       \
    }

// Optional features are enabled silently without any logging
#define OPTIONAL_FEATURE(feature, name) (void)features.feature.name;

    FOR_EACH_VK_OPTIONAL_FEATURE(OPTIONAL_FEATURE);
    FOR_EACH_VK_RECOMMENDED_FEATURE(LOG_FEATURE);
    FOR_EACH_VK_MANDATORY_FEATURE(CHECK_FEATURE);

#undef OPTIONAL_FEATURE
#undef LOG_FEATURE
#undef CHECK_FEATURE

    // Generate linked list of properties.
    properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;

    // Set next pointer.
    next = &properties2.pNext;

    // Get driver info.
    properties.driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    SetNext(next, properties.driver);

    // Retrieve subgroup properties.
    properties.subgroup_properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    SetNext(next, properties.subgroup_properties);

    // Retrieve relevant extension properties.
    if (extensions.shader_float_controls) {
        properties.float_controls.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
        SetNext(next, properties.float_controls);
    }
    if (extensions.push_descriptor) {
        properties.push_descriptor.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR;
        SetNext(next, properties.push_descriptor);
    }
    if (extensions.depth_stencil_resolve || instance_version >= VK_API_VERSION_1_2) {
        properties.depth_stencil_resolve.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES;
        SetNext(next, properties.depth_stencil_resolve);
    }
    if (extensions.descriptor_buffer) {
        properties.descriptor_buffer.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT;
        SetNext(next, properties.descriptor_buffer);
    }
    if (extensions.subgroup_size_control || features.subgroup_size_control.subgroupSizeControl) {
        properties.subgroup_size_control.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        SetNext(next, properties.subgroup_size_control);
    }
    if (extensions.transform_feedback) {
        properties.transform_feedback.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT;
        SetNext(next, properties.transform_feedback);
    }
    if (extensions.maintenance5) {
        properties.maintenance5.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR;
        SetNext(next, properties.maintenance5);
    }
    if (extensions.custom_border_color) {
        properties.custom_border_color.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT;
        SetNext(next, properties.custom_border_color);
    }
    if (extensions.cooperative_matrix) {
        properties.cooperative_matrix.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        SetNext(next, properties.cooperative_matrix);
    }
    if (supported_extensions.contains(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)) {
        properties.integer_dot_product.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
        SetNext(next, properties.integer_dot_product);
    }

    // Perform the property fetch.
    physical.GetProperties2(properties2);

    // Store base properties
    properties.properties = properties2.properties;

    // Unload extensions if feature support is insufficient.
    RemoveUnsuitableExtensions();

    // Check limits.
    struct Limit {
        u32 minimum;
        u32 value;
        const char* name;
    };

    const VkPhysicalDeviceLimits& limits{properties.properties.limits};
    const std::array limits_report{
                                   Limit{65536, limits.maxUniformBufferRange, "maxUniformBufferRange"},
                                   Limit{16, limits.maxViewports, "maxViewports"},
                                   Limit{8, limits.maxColorAttachments, "maxColorAttachments"},
                                   Limit{8, limits.maxClipDistances, "maxClipDistances"},
                                   };

    for (const auto& [min, value, name] : limits_report) {
        if (value < min) {
            LOG_ERROR(Render_Vulkan, "{} has to be {} or greater but it is {}", name, min, value);
            suitable = false;
        }
    }

    // VK_DYNAMIC_STATE

    // Driver detection variables for workarounds in GetSuitability
    const VkDriverId driver_id = properties.driver.driverID;

    // VK_EXT_extended_dynamic_state2 below this will appear drivers that need workarounds.

    // VK_EXT_extended_dynamic_state3 below this will appear drivers that need workarounds.

    // Samsung: Broken extendedDynamicState3ColorBlendEquation
    // Disable blend equation dynamic state, force static pipeline state
    if (extensions.extended_dynamic_state3 &&
        (driver_id == VK_DRIVER_ID_SAMSUNG_PROPRIETARY)) {
        LOG_WARNING(Render_Vulkan,
                    "Samsung: Disabling broken extendedDynamicState3ColorBlendEquation");
        features.extended_dynamic_state3.extendedDynamicState3ColorBlendEnable = false;
        features.extended_dynamic_state3.extendedDynamicState3ColorBlendEquation = false;
    }

    // Intel Windows < 27.20.100.0: Broken VertexInputDynamicState
    // Same for NVIDIA Proprietary < 580.119.02, unknown when VIDS was first NOT broken
    // Disable VertexInputDynamicState on old Intel Windows drivers
    if (extensions.vertex_input_dynamic_state) {
        const u32 version = (properties.properties.driverVersion << 3) >> 3;
        if ((driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS && version < VK_MAKE_API_VERSION(27, 20, 100, 0))
        || (driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY && properties.properties.driverVersion < NvidiaDriverVersion(580, 119, 2))) {
            LOG_WARNING(Render_Vulkan, "Disabling broken VK_EXT_vertex_input_dynamic_state");
            RemoveExtensionFeature(extensions.vertex_input_dynamic_state, features.vertex_input_dynamic_state, VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME);
        }
    }
    // Qualcomm's own driver: VIDS was only tested on Turnip, so it stays off there.
    if (extensions.vertex_input_dynamic_state && driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY) {
        LOG_INFO(Render_Vulkan, "VK_EXT_vertex_input_dynamic_state off on Qualcomm's driver");
        RemoveExtensionFeature(extensions.vertex_input_dynamic_state, features.vertex_input_dynamic_state, VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME);
    }

    if (u32(Settings::values.dyna_state.GetValue()) == 0) {
        LOG_INFO(Render_Vulkan, "Extended Dynamic State disabled by user setting, clearing all EDS features");
        features.extended_dynamic_state.extendedDynamicState = false;
        features.extended_dynamic_state2.extendedDynamicState2 = false;
        features.extended_dynamic_state3.extendedDynamicState3ColorBlendEnable = false;
        features.extended_dynamic_state3.extendedDynamicState3ColorBlendEquation = false;
        features.extended_dynamic_state3.extendedDynamicState3ColorWriteMask = false;
        features.extended_dynamic_state3.extendedDynamicState3DepthClampEnable = false;
        features.extended_dynamic_state3.extendedDynamicState3LogicOpEnable = false;
    }

    // Return whether we were suitable.
    return suitable;
}

void Device::RemoveUnsuitableExtensions() {
    // VK_EXT_color_write_enable
    extensions.color_write_enable = features.color_write_enable.colorWriteEnable;
    RemoveExtensionFeatureIfUnsuitable(extensions.color_write_enable, features.color_write_enable,
                                       VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME);

    // VK_EXT_custom_border_color
    if (extensions.custom_border_color) {
        extensions.custom_border_color =
            features.custom_border_color.customBorderColors &&
            features.custom_border_color.customBorderColorWithoutFormat;
    }
    RemoveExtensionFeatureIfUnsuitable(extensions.custom_border_color, features.custom_border_color,
                                       VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);

    // VK_EXT_border_color_swizzle
    if (extensions.border_color_swizzle) {
        extensions.border_color_swizzle =
            extensions.custom_border_color && features.border_color_swizzle.borderColorSwizzle;
    }
    RemoveExtensionFeatureIfUnsuitable(extensions.border_color_swizzle,
                                       features.border_color_swizzle,
                                       VK_EXT_BORDER_COLOR_SWIZZLE_EXTENSION_NAME);

    // VK_EXT_depth_bias_control
    extensions.depth_bias_control =
        features.depth_bias_control.depthBiasControl &&
        features.depth_bias_control.leastRepresentableValueForceUnormRepresentation;
    RemoveExtensionFeatureIfUnsuitable(extensions.depth_bias_control, features.depth_bias_control,
                                       VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME);

    // VK_EXT_depth_clip_control
    extensions.depth_clip_control = features.depth_clip_control.depthClipControl;
    RemoveExtensionFeatureIfUnsuitable(extensions.depth_clip_control, features.depth_clip_control,
                                       VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME);

    // VK_EXT_descriptor_buffer
    extensions.descriptor_buffer = features.descriptor_buffer.descriptorBuffer;
    RemoveExtensionFeatureIfUnsuitable(extensions.descriptor_buffer, features.descriptor_buffer,
                                       VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);

    // VK_EXT_extended_dynamic_state
    extensions.extended_dynamic_state = features.extended_dynamic_state.extendedDynamicState;
    RemoveExtensionFeatureIfUnsuitable(extensions.extended_dynamic_state,
                                       features.extended_dynamic_state,
                                       VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);

    // VK_EXT_extended_dynamic_state2
    extensions.extended_dynamic_state2 = features.extended_dynamic_state2.extendedDynamicState2;
    RemoveExtensionFeatureIfUnsuitable(extensions.extended_dynamic_state2,
                                       features.extended_dynamic_state2,
                                       VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME);

    // VK_EXT_extended_dynamic_state3
    const bool supports_color_blend_enable =
        features.extended_dynamic_state3.extendedDynamicState3ColorBlendEnable;
    const bool supports_color_blend_equation =
        features.extended_dynamic_state3.extendedDynamicState3ColorBlendEquation;
    const bool supports_color_write_mask =
        features.extended_dynamic_state3.extendedDynamicState3ColorWriteMask;
    dynamic_state3_blending = supports_color_blend_enable && supports_color_blend_equation &&
                              supports_color_write_mask;

    const bool supports_depth_clamp_enable =
        features.extended_dynamic_state3.extendedDynamicState3DepthClampEnable;
    const bool supports_logic_op_enable =
        features.extended_dynamic_state3.extendedDynamicState3LogicOpEnable;
    const bool supports_line_raster_mode =
        features.extended_dynamic_state3.extendedDynamicState3LineRasterizationMode &&
        extensions.line_rasterization && features.line_rasterization.rectangularLines;
    const bool supports_conservative_raster_mode =
        features.extended_dynamic_state3.extendedDynamicState3ConservativeRasterizationMode &&
        extensions.conservative_rasterization;
    const bool supports_line_stipple_enable =
        features.extended_dynamic_state3.extendedDynamicState3LineStippleEnable &&
        extensions.line_rasterization && features.line_rasterization.stippledRectangularLines;
    const bool supports_alpha_to_coverage =
        features.extended_dynamic_state3.extendedDynamicState3AlphaToCoverageEnable;
    const bool supports_alpha_to_one =
        features.extended_dynamic_state3.extendedDynamicState3AlphaToOneEnable &&
        features.features.alphaToOne;

    dynamic_state3_depth_clamp_enable = supports_depth_clamp_enable;
    dynamic_state3_logic_op_enable = supports_logic_op_enable;
    dynamic_state3_line_raster_mode = supports_line_raster_mode;
    dynamic_state3_conservative_raster_mode = supports_conservative_raster_mode;
    dynamic_state3_line_stipple_enable = supports_line_stipple_enable;
    dynamic_state3_alpha_to_coverage = supports_alpha_to_coverage;
    dynamic_state3_alpha_to_one = supports_alpha_to_one;

    dynamic_state3_enables = dynamic_state3_depth_clamp_enable || dynamic_state3_logic_op_enable ||
                             dynamic_state3_line_raster_mode ||
                             dynamic_state3_conservative_raster_mode ||
                             dynamic_state3_line_stipple_enable ||
                             dynamic_state3_alpha_to_coverage || dynamic_state3_alpha_to_one;

    extensions.extended_dynamic_state3 = dynamic_state3_blending || dynamic_state3_enables;
    if (!extensions.extended_dynamic_state3) {
        dynamic_state3_blending = false;
        dynamic_state3_enables = false;
        dynamic_state3_depth_clamp_enable = false;
        dynamic_state3_logic_op_enable = false;
        dynamic_state3_line_raster_mode = false;
        dynamic_state3_conservative_raster_mode = false;
        dynamic_state3_line_stipple_enable = false;
        dynamic_state3_alpha_to_coverage = false;
        dynamic_state3_alpha_to_one = false;
    }
    RemoveExtensionFeatureIfUnsuitable(extensions.extended_dynamic_state3,
                                       features.extended_dynamic_state3,
                                       VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);

    // VK_EXT_robustness2
    features.robustness2.robustBufferAccess2 = VK_FALSE;
    features.robustness2.robustImageAccess2 = VK_FALSE;
    extensions.robustness_2 = features.robustness2.nullDescriptor;

    const char* robustness2_extension_name =
        loaded_extensions.contains(VK_KHR_ROBUSTNESS_2_EXTENSION_NAME)
            ? VK_KHR_ROBUSTNESS_2_EXTENSION_NAME
            : VK_EXT_ROBUSTNESS_2_EXTENSION_NAME;

    RemoveExtensionFeatureIfUnsuitable(extensions.robustness_2, features.robustness2,
                                       robustness2_extension_name);

    // Image robustness
    extensions.robust_image_access = features.robust_image_access.robustImageAccess;
    RemoveExtensionFeatureIfUnsuitable(extensions.robust_image_access,
                                       features.robust_image_access,
                                       VK_EXT_IMAGE_ROBUSTNESS_EXTENSION_NAME);

    // VK_KHR_shader_atomic_int64
    extensions.shader_atomic_int64 = features.shader_atomic_int64.shaderBufferInt64Atomics &&
                                     features.shader_atomic_int64.shaderSharedInt64Atomics;
    RemoveExtensionFeatureIfUnsuitable(extensions.shader_atomic_int64, features.shader_atomic_int64,
                                       VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME);

    // VK_EXT_shader_demote_to_helper_invocation
    extensions.shader_demote_to_helper_invocation =
        features.shader_demote_to_helper_invocation.shaderDemoteToHelperInvocation;
    RemoveExtensionFeatureIfUnsuitable(extensions.shader_demote_to_helper_invocation,
                                       features.shader_demote_to_helper_invocation,
                                       VK_EXT_SHADER_DEMOTE_TO_HELPER_INVOCATION_EXTENSION_NAME);

    // VK_EXT_subgroup_size_control
    // DUFOLIUM_PIN_SUBGROUP=<size> (default off): where the guest's 32-wide warp can't be forced
    // (Adreno's subgroups are 64 or 128 wide), build shaders that use warp operations at one
    // fixed size instead of the driver's choice per shader. The warp emulation handles any width;
    // pinning keeps a depth prepass and its colour pass on the same width and off a width a driver
    // gets wrong (Banners-Turnip notes wrong subgroup results on an Adreno 830 with double
    // threadsize). Split warps can place vegetation differently in the two
    // passes ("white flashing leaves").
    const bool guest_size_ok = properties.subgroup_size_control.minSubgroupSize <= GuestWarpSize &&
                               properties.subgroup_size_control.maxSubgroupSize >= GuestWarpSize;
    // Unset: automatic. A device whose subgroups are 64 or 128 wide (min 64, max 128: the A8xx
    // double-threadsize signature) gets 64, which cleared the every-other-frame foliage dropout
    // on such a driver (its routed compute programs' subgroup operations at 128). 0 turns it off.
    const char* const pin_env = std::getenv("DUFOLIUM_PIN_SUBGROUP");
    const bool double_threadsize = !guest_size_ok &&
                                   properties.subgroup_size_control.minSubgroupSize >= 64 &&
                                   properties.subgroup_size_control.maxSubgroupSize == 128;
    const u32 pin_request = pin_env != nullptr
                                ? static_cast<u32>(std::strtoul(pin_env, nullptr, 10))
                                : (double_threadsize ? 64u : 0u);
    auto_pinned_subgroups = pin_env == nullptr && pin_request != 0;
    const bool pin_ok = pin_request > GuestWarpSize && std::has_single_bit(pin_request) &&
                        properties.subgroup_size_control.minSubgroupSize <= pin_request &&
                        properties.subgroup_size_control.maxSubgroupSize >= pin_request;
    LOG_INFO(Render_Vulkan,
             "Subgroups: size {}, control {}, min {}, max {}, required stages {:#x}; pin {}{}",
             properties.subgroup_properties.subgroupSize,
             features.subgroup_size_control.subgroupSizeControl ? "yes" : "no",
             properties.subgroup_size_control.minSubgroupSize,
             properties.subgroup_size_control.maxSubgroupSize,
             static_cast<u32>(properties.subgroup_size_control.requiredSubgroupSizeStages),
             !guest_size_ok && pin_ok ? pin_request : 0u,
             auto_pinned_subgroups && pin_ok ? " (auto: double threadsize)" : "");
    extensions.subgroup_size_control =
        features.subgroup_size_control.subgroupSizeControl && (guest_size_ok || pin_ok);
    pinned_subgroup_size = extensions.subgroup_size_control && !guest_size_ok ? pin_request : 0;
    RemoveExtensionFeatureIfUnsuitable(extensions.subgroup_size_control,
                                       features.subgroup_size_control,
                                       VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);

    // VK_EXT_transform_feedback
    extensions.transform_feedback =
        features.transform_feedback.transformFeedback &&
        properties.transform_feedback.maxTransformFeedbackBuffers > 0;
    RemoveExtensionFeatureIfUnsuitable(extensions.transform_feedback, features.transform_feedback,
                                       VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);

    // VK_EXT_vertex_input_dynamic_state
    extensions.vertex_input_dynamic_state =
        features.vertex_input_dynamic_state.vertexInputDynamicState;
    RemoveExtensionFeatureIfUnsuitable(extensions.vertex_input_dynamic_state,
                                       features.vertex_input_dynamic_state,
                                       VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME);

    // VK_EXT_graphics_pipeline_library
    extensions.graphics_pipeline_library =
        features.graphics_pipeline_library.graphicsPipelineLibrary;
    RemoveExtensionFeatureIfUnsuitable(extensions.graphics_pipeline_library,
                                       features.graphics_pipeline_library,
                                       VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);

    // VK_KHR_pipeline_executable_properties
    if (Settings::values.renderer_shader_feedback.GetValue() ||
        std::getenv("DUFOLIUM_PIPELINE_STATS") != nullptr ||
        std::getenv("DUFOLIUM_PIPELINE_IR") != nullptr) {
        extensions.pipeline_executable_properties =
            features.pipeline_executable_properties.pipelineExecutableInfo;
        RemoveExtensionFeatureIfUnsuitable(extensions.pipeline_executable_properties,
                                           features.pipeline_executable_properties,
                                           VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    } else {
        RemoveExtensionFeature(extensions.pipeline_executable_properties,
                               features.pipeline_executable_properties,
                               VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    }

    // VK_EXT_mesh_shader: Switch 2 titles draw some geometry with task and mesh programs. Only
    // the two stages are used; the multiview, shading rate and query features need more.
    features.mesh_shader.multiviewMeshShader = VK_FALSE;
    features.mesh_shader.primitiveFragmentShadingRateMeshShader = VK_FALSE;
    features.mesh_shader.meshShaderQueries = VK_FALSE;
    extensions.mesh_shader = features.mesh_shader.taskShader && features.mesh_shader.meshShader;
    // DUFOLIUM_FORCE_MESH_FALLBACK=1: leave VK_EXT_mesh_shader disabled, so task/mesh draws take
    // the compute fallback a device without it uses.
    if (extensions.mesh_shader && std::getenv("DUFOLIUM_FORCE_MESH_FALLBACK") != nullptr) {
        LOG_WARNING(Render_Vulkan, "DUFOLIUM_FORCE_MESH_FALLBACK: VK_EXT_mesh_shader disabled");
        extensions.mesh_shader = false;
    }
    RemoveExtensionFeatureIfUnsuitable(extensions.mesh_shader, features.mesh_shader,
                                       VK_EXT_MESH_SHADER_EXTENSION_NAME);

    // VK_KHR_shader_quad_control
    // Quad control depends on maximal reconvergence; advertise neither unless
    // the dependency is enabled on the logical device too.
    extensions.shader_maximal_reconvergence =
        features.shader_maximal_reconvergence.shaderMaximalReconvergence;
    RemoveExtensionFeatureIfUnsuitable(extensions.shader_maximal_reconvergence,
                                       features.shader_maximal_reconvergence,
                                       VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
    extensions.shader_quad_control = features.shader_quad_control.shaderQuadControl &&
                                     extensions.shader_maximal_reconvergence;
    RemoveExtensionFeatureIfUnsuitable(extensions.shader_quad_control, features.shader_quad_control,
                                       VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME);

    // VK_KHR_cooperative_matrix
    // Used only for the guest's HMMA.16816.F16, as a subgroup operation of compute shaders whose
    // subgroups are the guest's 32-lane warp. The matrices hold 16-bit floats, so the device needs
    // shaderFloat16. Shaders with them use the Vulkan memory model and run with full subgroups.
    // The guest's own M=16 N=8 K=16 shape is preferred; without it, a 16x16x16 shape runs HMMA
    // through shared memory with the compute subgroups forced to 32 lanes.
    {
        // The instance may expose this entry point even when the selected physical device
        // does not support VK_KHR_cooperative_matrix. Query only eligible devices.
        std::vector<VkCooperativeMatrixPropertiesKHR> shapes;
        if (extensions.cooperative_matrix) {
            shapes = physical.GetCooperativeMatrixPropertiesKHR();
        }
        const auto has_shape = [&](u32 columns) {
            return std::ranges::any_of(shapes, [=](const VkCooperativeMatrixPropertiesKHR& shape) {
                return shape.MSize == 16 && shape.NSize == columns && shape.KSize == 16 &&
                       shape.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                       shape.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                       shape.CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                       shape.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                       shape.saturatingAccumulation == VK_FALSE &&
                       shape.scope == VK_SCOPE_SUBGROUP_KHR;
            });
        };
        // AMD's driver also advertises the extension on GPUs without matrix cores (GCN, RDNA1,
        // RDNA2) and crashes in amdvlk64.dll building these pipelines on RDNA2. RDNA3 brought
        // matrix cores together with accelerated mixed-signedness dot4, which the driver reports.
        const VkDriverId driver_id = properties.driver.driverID;
        const bool emulated_amd_matrices =
            (driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
             driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE) &&
            !properties.integer_dot_product.integerDotProduct4x8BitPackedMixedSignednessAccelerated;
        if (extensions.cooperative_matrix && emulated_amd_matrices) {
            LOG_INFO(Render_Vulkan,
                     "VK_KHR_cooperative_matrix is emulated on this AMD GPU: guest tensor "
                     "operations stay in shader emulation");
        }
        const bool usable = extensions.cooperative_matrix && !emulated_amd_matrices &&
                            features.cooperative_matrix.cooperativeMatrix &&
                            (properties.cooperative_matrix.cooperativeMatrixSupportedStages &
                             VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                            features.shader_float16_int8.shaderFloat16 &&
                            features.vulkan_memory_model.vulkanMemoryModel &&
                            features.vulkan_memory_model.vulkanMemoryModelDeviceScope &&
                            extensions.subgroup_size_control &&
                            features.subgroup_size_control.computeFullSubgroups;
        cooperative_hmma_16x8x16 =
            usable && has_shape(8) &&
            (properties.subgroup_properties.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
            properties.subgroup_properties.subgroupSize == GuestWarpSize &&
            // Compute subgroups may vary between these sizes (always with SPIR-V 1.6), and the
            // per-lane matrix layout needs exactly the guest's 32 lanes.
            properties.subgroup_size_control.minSubgroupSize == GuestWarpSize &&
            properties.subgroup_size_control.maxSubgroupSize == GuestWarpSize;
        cooperative_hmma_16x16x16 =
            usable && has_shape(16) && IsGuestWarpSizeSupported(VK_SHADER_STAGE_COMPUTE_BIT);
        extensions.cooperative_matrix = cooperative_hmma_16x8x16 || cooperative_hmma_16x16x16;
        features.cooperative_matrix.cooperativeMatrixRobustBufferAccess = VK_FALSE;
        RemoveExtensionFeatureIfUnsuitable(extensions.cooperative_matrix,
                                           features.cooperative_matrix,
                                           VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }

    // VK_KHR_workgroup_memory_explicit_layout
    extensions.workgroup_memory_explicit_layout =
        features.workgroup_memory_explicit_layout.workgroupMemoryExplicitLayout &&
        features.workgroup_memory_explicit_layout.workgroupMemoryExplicitLayoutScalarBlockLayout;
    RemoveExtensionFeatureIfUnsuitable(extensions.workgroup_memory_explicit_layout,
                                       features.workgroup_memory_explicit_layout,
                                       VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);

    // VK_KHR_maintenance1
    extensions.maintenance1 = loaded_extensions.contains(VK_KHR_MAINTENANCE_1_EXTENSION_NAME);
    RemoveExtensionIfUnsuitable(extensions.maintenance1, VK_KHR_MAINTENANCE_1_EXTENSION_NAME);

    // VK_KHR_maintenance2
    extensions.maintenance2 = loaded_extensions.contains(VK_KHR_MAINTENANCE_2_EXTENSION_NAME);
    RemoveExtensionIfUnsuitable(extensions.maintenance2, VK_KHR_MAINTENANCE_2_EXTENSION_NAME);

    // VK_KHR_maintenance3
    extensions.maintenance3 = loaded_extensions.contains(VK_KHR_MAINTENANCE_3_EXTENSION_NAME);
    RemoveExtensionIfUnsuitable(extensions.maintenance3, VK_KHR_MAINTENANCE_3_EXTENSION_NAME);

    // VK_KHR_maintenance4
    extensions.maintenance4 = features.maintenance4.maintenance4;
    RemoveExtensionFeatureIfUnsuitable(extensions.maintenance4, features.maintenance4,
                                       VK_KHR_MAINTENANCE_4_EXTENSION_NAME);

    // VK_KHR_maintenance5
    extensions.maintenance5 = features.maintenance5.maintenance5;
    RemoveExtensionFeatureIfUnsuitable(extensions.maintenance5, features.maintenance5,
                                       VK_KHR_MAINTENANCE_5_EXTENSION_NAME);

    // VK_KHR_maintenance6
    extensions.maintenance6 = features.maintenance6.maintenance6;
    RemoveExtensionFeatureIfUnsuitable(extensions.maintenance6, features.maintenance6,
                                       VK_KHR_MAINTENANCE_6_EXTENSION_NAME);

    // VK_KHR_maintenance7
    extensions.maintenance7 = loaded_extensions.contains(VK_KHR_MAINTENANCE_7_EXTENSION_NAME);
    RemoveExtensionIfUnsuitable(extensions.maintenance7, VK_KHR_MAINTENANCE_7_EXTENSION_NAME);

    // VK_KHR_maintenance8
    extensions.maintenance8 = loaded_extensions.contains(VK_KHR_MAINTENANCE_8_EXTENSION_NAME);
    RemoveExtensionIfUnsuitable(extensions.maintenance8, VK_KHR_MAINTENANCE_8_EXTENSION_NAME);

    // VK_KHR_synchronization2
    extensions.synchronization2 = features.synchronization2.synchronization2;
    RemoveExtensionFeatureIfUnsuitable(extensions.synchronization2, features.synchronization2,
                                       VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
}

void Device::SetupFamilies(VkSurfaceKHR surface) {
    const std::vector queue_family_properties = physical.GetQueueFamilyProperties();
    std::optional<u32> graphics;
    std::optional<u32> present;
    for (u32 index = 0; index < static_cast<u32>(queue_family_properties.size()); ++index) {
        if (graphics && (present || !surface)) {
            break;
        }
        const VkQueueFamilyProperties& queue_family = queue_family_properties[index];
        if (queue_family.queueCount == 0) {
            continue;
        }
        if (queue_family.queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            graphics = index;
        }
        if (surface && physical.GetSurfaceSupportKHR(index, surface)) {
            present = index;
        }
    }
    if (!graphics) {
        LOG_ERROR(Render_Vulkan, "Device lacks a graphics queue");
        throw vk::Exception(VK_ERROR_FEATURE_NOT_PRESENT);
    }
    if (surface && !present) {
        LOG_ERROR(Render_Vulkan, "Device lacks a present queue");
        throw vk::Exception(VK_ERROR_FEATURE_NOT_PRESENT);
    }
    if (graphics) {
        graphics_family = *graphics;
        graphics_family_sparse_binding =
            (queue_family_properties[*graphics].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) != 0;
    }
    if (present) {
        present_family = *present;
    }
}

bool Device::TryReserveCustomBorderColorSamplers(size_t count) const {
    const size_t limit = properties.custom_border_color.maxCustomBorderColorSamplers;
    if (limit == 0) {
        return true;
    }
    size_t used = custom_border_color_samplers_used.load(std::memory_order_relaxed);
    while (used + count <= limit) {
        if (custom_border_color_samplers_used.compare_exchange_weak(
                used, used + count, std::memory_order_relaxed, std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

void Device::ReleaseCustomBorderColorSamplers(size_t count) const {
    if (count == 0) {
        return;
    }
    custom_border_color_samplers_used.fetch_sub(count, std::memory_order_relaxed);
}

VkPhysicalDeviceMemoryBudgetPropertiesEXT Device::QueryMemoryBudget() const {
    // The buffer and texture caches ask every frame, and drivers may answer by parsing
    // /proc/meminfo (Turnip does, on the GPU thread). The driver's numbers move slowly; refresh
    // them at most every 500 ms. VMA's own counters are still read on every call.
    const auto now = std::chrono::steady_clock::now();
    std::scoped_lock lock{memory_budget_mutex};
    if (now - memory_budget_queried >= std::chrono::milliseconds{500}) {
        memory_budget_queried = now;
        memory_budget = {};
        memory_budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        physical.GetMemoryProperties(&memory_budget);
        memory_budget.pNext = nullptr;
    }
    return memory_budget;
}

u64 Device::GetDeviceMemoryUsage() const {
    const VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = QueryMemoryBudget();
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> heap_budgets{};
    if (allocator != nullptr) {
        vmaGetHeapBudgets(allocator, heap_budgets.data());
    }
    u64 result{};
    for (const size_t heap : valid_heap_memory) {
        result += AllocatedUsage(budget.heapUsage[heap], heap_budgets[heap]);
    }
    return result;
}

std::string Device::DescribeVmaUnusedSpace() const {
    if (allocator == nullptr) {
        return "no allocator";
    }
    const auto describe = [](const VmaDetailedStatistics& d) {
        const VmaStatistics& s = d.statistics;
        const u64 unused = s.blockBytes > s.allocationBytes ? s.blockBytes - s.allocationBytes : 0;
        return fmt::format("{} blocks {} MiB, {} allocations {} MiB, unused {} MiB in {} holes "
                           "(largest {} KiB)",
                           s.blockCount, s.blockBytes >> 20, s.allocationCount,
                           s.allocationBytes >> 20, unused >> 20, d.unusedRangeCount,
                           d.unusedRangeCount != 0 ? d.unusedRangeSizeMax >> 10 : 0);
    };
    VmaTotalStatistics total{};
    vmaCalculateStatistics(allocator, &total);
    std::string text;
    for (u32 type = 0; type < VK_MAX_MEMORY_TYPES; ++type) {
        if (total.memoryType[type].statistics.blockCount == 0) {
            continue;
        }
        text += fmt::format("; type {} (all pools): {}", type, describe(total.memoryType[type]));
    }
    std::scoped_lock lk{separate_pools_mutex};
    static constexpr std::array<const char*, 3> names{"sparse pages", "device buffers",
                                                       "staging"};
    static_assert(names.size() == std::tuple_size_v<decltype(separate_pools)>,
                  "one name per pool kind");
    for (size_t kind = 0; kind < separate_pools.size(); ++kind) {
        for (u32 type = 0; type < VK_MAX_MEMORY_TYPES; ++type) {
            const VmaPool pool = separate_pools[kind][type];
            if (pool == VK_NULL_HANDLE) {
                continue;
            }
            VmaDetailedStatistics pool_stats{};
            vmaCalculatePoolStatistics(allocator, pool, &pool_stats);
            text += fmt::format("; {} pool type {}: {}", names[kind], type, describe(pool_stats));
        }
    }
    return text.empty() ? std::string{"none"} : text.substr(2);
}

Device::DeviceMemoryCensusTotals Device::GetDeviceMemoryCensusTotals() const {
    DeviceMemoryCensusTotals totals{};
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> heap_budgets{};
    const bool has_vma = allocator != nullptr;
    if (has_vma) {
        vmaGetHeapBudgets(allocator, heap_budgets.data());
    }
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    const bool has_budget = extensions.memory_budget;
    if (has_budget) {
        budget = QueryMemoryBudget();
    }
    for (const size_t heap : valid_heap_memory) {
        if (has_budget) {
            totals.heap_usage += budget.heapUsage[heap];
        }
        if (has_vma) {
            const VmaStatistics& statistics = heap_budgets[heap].statistics;
            totals.block_bytes += statistics.blockBytes;
            totals.allocation_bytes += statistics.allocationBytes;
            totals.block_count += statistics.blockCount;
            totals.allocation_count += statistics.allocationCount;
        }
    }
    return totals;
}

u64 Device::GetDeviceMemorySlack() const {
    if (allocator == nullptr) {
        return 0;
    }
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> heap_budgets{};
    vmaGetHeapBudgets(allocator, heap_budgets.data());
    const VmaStatistics& statistics = heap_budgets[main_heap].statistics;
    return statistics.blockBytes - (std::min)(statistics.blockBytes, statistics.allocationBytes);
}

u64 Device::GetDeviceMemoryBudget() const {
    if (!extensions.memory_budget) {
        return 0;
    }
    const VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = QueryMemoryBudget();
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> heap_budgets{};
    if (allocator != nullptr) {
        vmaGetHeapBudgets(allocator, heap_budgets.data());
    }
    // Only the main heap's budget: summing every heap's counted VRAM twice on AMD (an 8 GB card
    // reported 8.5 GB) and kept the collector's thresholds above the heap the images fill. What
    // the other heaps use is added the way GetDeviceMemoryUsage() counts it, so the usage reaches
    // this when the main heap's does its budget.
    u64 result = budget.heapBudget[main_heap];
    if (heap_size_limit != 0) {
        result = (std::min)(result, heap_size_limit);
    }
    for (const size_t heap : valid_heap_memory) {
        if (heap != main_heap) {
            result += AllocatedUsage(budget.heapUsage[heap], heap_budgets[heap]);
        }
    }
    if (is_integrated && !IsMoltenVK()) {
        // An integrated GPU's device-local heap is system memory (a Radeon 780M reported a 21 GB
        // budget): following it let the texture cache fill that much RAM before collecting, and
        // kept ASTC uncompressed. Its budget is at most the share CollectPhysicalMemoryInfo
        // gives it (4 GiB, 6 GiB with aggressive VRAM use).
        result = (std::min)(result, device_access_memory);
    }
    // The GPU shares the phone's RAM, and a driver's budget need not follow what is left of it:
    // at most what the GPU uses now plus what Android can still hand out, less a reserve.
    if (const u64 available = SystemMemoryInfo("MemAvailable"); available != 0) {
        constexpr u64 Reserve = 768_MiB;
        result = (std::min)(result, GetDeviceMemoryUsage() + available -
                                        (std::min)(available, Reserve));
    }
    // DUFOLIUM_TEST_SWAP_BUDGET=1 (a test, default off, restart, Android only): once less than
    // half of the host's swap is free, the budget gives back the difference. With the switch on
    // the budget is also never under 2.25 GiB, whatever the terms above say: the texture cache
    // takes a budget of 2 GiB or less for a wrong one and would keep its old, higher thresholds.
#ifdef __ANDROID__
    constexpr bool swap_budget_host = true;
#else
    constexpr bool swap_budget_host = false;
#endif
    static const bool swap_budget = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_SWAP_BUDGET");
        const bool on = swap_budget_host && value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan,
                 "Device memory budget follows free swap: {} (DUFOLIUM_TEST_SWAP_BUDGET, a test, "
                 "Android only)",
                 on ? "on" : "off");
        return on;
    }();
    if (swap_budget) {
        constexpr u64 Floor = u64{2_GiB} + 256_MiB;
        u64 cut = 0;
        u64 swap_free = 0;
        const u64 swap_total = SystemMemoryInfo("SwapTotal");
        if (swap_total != 0) {
            swap_free = SystemMemoryInfo("SwapFree");
            if (swap_free < swap_total / 2) {
                cut = (std::min)(result, swap_total / 2 - swap_free);
                result -= cut;
            }
        }
        const bool raised = result < Floor;
        result = (std::max)(result, Floor);
        // Use counter: the first budget the switch changed and every 64th after it (the texture
        // cache reads the budget every 30 frames, so about every 30 s at 60 frames a second).
        if (cut != 0 || raised) {
            static std::atomic<u64> changes{};
            const u64 count = changes.fetch_add(1, std::memory_order_relaxed);
            if (count % 64 == 0) {
                LOG_INFO(Render_Vulkan,
                         "Swap budget: budget cut by {} MiB, now {} MiB{} (swap free {} of {} "
                         "MiB); {} changed budgets so far",
                         cut >> 20, result >> 20, raised ? " after the 2304 MiB floor" : "",
                         swap_free >> 20, swap_total >> 20, count + 1);
            }
        }
    }
    return result;
}

void Device::CollectPhysicalMemoryInfo() {
    // Calculate limits using memory budget
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    const auto mem_info =
        physical.GetMemoryProperties(extensions.memory_budget ? &budget : nullptr);
    const auto& mem_properties = mem_info.memoryProperties;
    const size_t num_properties = mem_properties.memoryHeapCount;
    device_access_memory = 0;
    u64 device_initial_usage = 0;
    u64 local_memory = 0;
    // DUFOLIUM_VRAM_LIMIT_MIB=<n>: treat every device-local heap as n MiB (small card tests).
    if (const char* value = std::getenv("DUFOLIUM_VRAM_LIMIT_MIB")) {
        heap_size_limit = std::strtoull(value, nullptr, 10) << 20;
        if (heap_size_limit != 0) {
            LOG_INFO(Render_Vulkan, "DUFOLIUM_VRAM_LIMIT_MIB: device-local heaps limited to {} MiB",
                     heap_size_limit >> 20);
        } else {
            LOG_WARNING(Render_Vulkan, "DUFOLIUM_VRAM_LIMIT_MIB={} is not a size in MiB, ignored",
                        value);
        }
    }
    const auto limit = [this](u64 size) {
        return heap_size_limit != 0 ? (std::min)(size, heap_size_limit) : size;
    };
    for (size_t element = 0; element < num_properties; ++element) {
        const bool is_heap_local =
            (mem_properties.memoryHeaps[element].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
        if (!is_integrated && !is_heap_local) {
            continue;
        }
        valid_heap_memory.push_back(element);
        const VkMemoryHeap& main = mem_properties.memoryHeaps[main_heap];
        u64 heap_size = mem_properties.memoryHeaps[element].size;
        if (is_heap_local) {
            if ((main.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0 || heap_size > main.size) {
                main_heap = element;
            }
            heap_size = limit(heap_size);
            local_memory += heap_size;
        }
        LOG_INFO(Render_Vulkan, "Memory heap {}: {} MiB{}, budget {} MiB, in use {} MiB", element,
                 mem_properties.memoryHeaps[element].size >> 20,
                 is_heap_local ? " device-local" : "",
                 extensions.memory_budget ? budget.heapBudget[element] >> 20 : 0,
                 extensions.memory_budget ? budget.heapUsage[element] >> 20 : 0);
        if (extensions.memory_budget) {
            device_initial_usage += budget.heapUsage[element];
            device_access_memory += is_heap_local ? limit(budget.heapBudget[element])
                                                  : budget.heapBudget[element];
            continue;
        }
        device_access_memory += heap_size;
    }
    if (is_integrated) {
        const s64 available_memory = static_cast<s64>(device_access_memory - device_initial_usage);
        const u64 memory_size = Settings::values.vram_usage_mode.GetValue() == Settings::VramUsageMode::Aggressive ? 6_GiB : 4_GiB;
        device_access_memory = static_cast<u64>(std::max<s64>(std::min<s64>(available_memory - 8_GiB, memory_size), std::min<s64>(local_memory, memory_size)));
    } else {
        const u64 reserve_memory = std::min<u64>(device_access_memory / 8, 1_GiB);
        device_access_memory -= reserve_memory;
        if (Settings::values.vram_usage_mode.GetValue() != Settings::VramUsageMode::Aggressive) {
            // Account for resolution scaling in memory limits
            const size_t normal_memory = 6_GiB;
            const size_t scaler_memory = 1_GiB * Settings::values.resolution_info.ScaleUp(1);
            device_access_memory = std::min<u64>(device_access_memory, normal_memory + scaler_memory);
        }
    }
    // Whatever heap sizes the driver reports, the game, Android and the GPU share the phone's
    // RAM: give the GPU at most a third of it.
    if (const u64 total = SystemMemoryInfo("MemTotal"); total != 0) {
        LOG_INFO(Render_Vulkan, "RAM: {} MiB, {} MiB available; GPU type {}", total >> 20,
                 SystemMemoryInfo("MemAvailable") >> 20,
                 static_cast<u32>(properties.properties.deviceType));
        device_access_memory = (std::min)(device_access_memory, total / 3);
    }
}

void Device::CollectToolingInfo() {
    if (!extensions.tooling_info) {
        return;
    }
    auto tools{physical.GetPhysicalDeviceToolProperties()};
    for (const VkPhysicalDeviceToolProperties& tool : tools) {
        const std::string_view name = tool.name;
        LOG_INFO(Render_Vulkan, "Attached debugging tool: {}", name);
        has_renderdoc = has_renderdoc || name == "RenderDoc";
        has_nsight_graphics = has_nsight_graphics || name == "NVIDIA Nsight Graphics";
        has_radeon_gpu_profiler = has_radeon_gpu_profiler || name == "Radeon GPU Profiler";
    }
}

namespace {
thread_local const vk::Device* thread_side_logical{};
} // Anonymous namespace

const vk::Device& Device::LogicalOnThisThread() const {
    return thread_side_logical != nullptr ? *thread_side_logical : logical;
}

void Device::SetThreadSideLogical(const vk::Device* side) noexcept {
    const bool had = thread_side_logical != nullptr;
    thread_side_logical = side;
    if (side != nullptr && !had) {
        side_logical_threads.fetch_add(1, std::memory_order_relaxed);
    } else if (side == nullptr && had) {
        side_logical_threads.fetch_sub(1, std::memory_order_relaxed);
    }
}

bool Device::OnSideLogical() noexcept {
    return thread_side_logical != nullptr;
}

std::unique_ptr<Device::SideLogical> Device::CreateSideLogical() const {
    if (!side_logical_allowed || created_next == nullptr) {
        return nullptr;
    }
    auto side = std::make_unique<SideLogical>();
    // Instance-level pointers carry over; vk::Device::Create loads the device-level ones.
    side->dld = dld;
    const auto queue_cis = GetDeviceQueueCreateInfos();
    std::vector<const char*> names;
    names.reserve(created_extensions.size());
    for (const std::string& name : created_extensions) {
        names.push_back(name.c_str());
    }
    try {
        side->logical = vk::Device::Create(physical, queue_cis, names, created_next, side->dld);
    } catch (const vk::Exception& exception) {
        LOG_WARNING(Render_Vulkan, "Side device: not made ({})", exception.what());
        return nullptr;
    }
    return side;
}

std::vector<VkDeviceQueueCreateInfo> Device::GetDeviceQueueCreateInfos() const {
    static constexpr float QUEUE_PRIORITY = 1.0f;

    ::Common::unordered_set<u32> unique_queue_families{graphics_family, present_family};
    std::vector<VkDeviceQueueCreateInfo> queue_cis;
    queue_cis.reserve(unique_queue_families.size());

    for (const u32 queue_family : unique_queue_families) {
        auto& ci = queue_cis.emplace_back(VkDeviceQueueCreateInfo{
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .queueFamilyIndex = queue_family,
            .queueCount = 1,
            .pQueuePriorities = nullptr,
        });
        ci.pQueuePriorities = &QUEUE_PRIORITY;
    }

    return queue_cis;
}

void Device::InitializeGPULogging() {
    // Get log level from settings - Off is the disable.
    const auto log_level = static_cast<GPU::Logging::LogLevel>(
        static_cast<u32>(Settings::values.gpu_log_level.GetValue()));
    if (log_level == GPU::Logging::LogLevel::Off) {
        return;
    }

    // Detect driver type
    const auto driver_id = GetDriverID();
    GPU::Logging::DriverType detected_driver = GPU::Logging::DriverType::Unknown;

    if (driver_id == VK_DRIVER_ID_MESA_TURNIP) {
        detected_driver = GPU::Logging::DriverType::Turnip;
    } else if (driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY) {
        detected_driver = GPU::Logging::DriverType::Qualcomm;
    }

    // Initialize GPU logger
    GPU::Logging::GPULogger::GetInstance().Initialize(log_level, detected_driver);

    // Configure feature flags
    GPU::Logging::GPULogger::GetInstance().EnableVulkanCallTracking(
        Settings::values.gpu_log_vulkan_calls.GetValue());
    GPU::Logging::GPULogger::GetInstance().EnableMemoryTracking(
        Settings::values.gpu_log_memory_tracking.GetValue());
    GPU::Logging::GPULogger::GetInstance().EnableDriverDebugInfo(
        Settings::values.gpu_log_driver_debug.GetValue());
    GPU::Logging::GPULogger::GetInstance().SetRingBufferSize(
        Settings::values.gpu_log_ring_buffer_size.GetValue());

    // Log comprehensive driver and extension information
    if (Settings::values.gpu_log_driver_debug.GetValue()) {
        std::string driver_info;

        // Device information
        const auto& props = properties.properties;
        driver_info += fmt::format("Device: {}\n", props.deviceName);
        driver_info += fmt::format("Driver Name: {}\n", properties.driver.driverName);
        driver_info += fmt::format("Driver Info: {}\n", properties.driver.driverInfo);

        // Version information
        const u32 driver_version = props.driverVersion;
        const u32 api_version = props.apiVersion;
        driver_info += fmt::format("Driver Version: {}.{}.{}\n",
            VK_API_VERSION_MAJOR(driver_version),
            VK_API_VERSION_MINOR(driver_version),
            VK_API_VERSION_PATCH(driver_version));
        driver_info += fmt::format("Vulkan API Version: {}.{}.{}\n",
            VK_API_VERSION_MAJOR(api_version),
            VK_API_VERSION_MINOR(api_version),
            VK_API_VERSION_PATCH(api_version));
        driver_info += fmt::format("Driver ID: {}\n", static_cast<u32>(driver_id));

        // Vendor and device IDs
        driver_info += fmt::format("Vendor ID: {:#04x}\n", props.vendorID);
        driver_info += fmt::format("Device ID: {:#04x}\n", props.deviceID);

        // Extensions - separate QCOM extensions from others
        driver_info += "\n=== Loaded Vulkan Extensions ===\n";
        std::vector<std::string> qcom_exts;
        std::vector<std::string> other_exts;

        for (const auto& ext : loaded_extensions) {
            if (ext.find("QCOM") != std::string::npos || ext.find("qcom") != std::string::npos) {
                qcom_exts.push_back(ext);
            } else {
                other_exts.push_back(ext);
            }
        }

        // Log QCOM extensions first
        if (!qcom_exts.empty()) {
            driver_info += "\nQualcomm Proprietary Extensions:\n";
            for (const auto& ext : qcom_exts) {
                driver_info += fmt::format("  - {}\n", ext);
            }
        }

        // Log other extensions
        if (!other_exts.empty()) {
            driver_info += "\nStandard Extensions:\n";
            for (const auto& ext : other_exts) {
                driver_info += fmt::format("  - {}\n", ext);
            }
        }

        driver_info += fmt::format("\nTotal Extensions Loaded: {}\n", loaded_extensions.size());

        GPU::Logging::GPULogger::GetInstance().LogDriverDebugInfo(driver_info);
    }
}

void Device::ShutdownGPULogging() {
    if (GPU::Logging::GPULogger::GetInstance().IsInitialized()) {
        GPU::Logging::GPULogger::GetInstance().Shutdown();
    }
}

} // namespace Vulkan
