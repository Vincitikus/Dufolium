// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// DIAG-1 (DUFOLIUM_DIAG_INDIRECT=1, default off): reads back, every frame, the instance counts
// that indirect draws consumed on the GPU, and once a second logs them per shader pair.
// Missing far foliage shows up as low counts, flicker as counts that change or vanish from one
// frame to the next while the view is still. The copies run right after each render pass ends,
// so no pass is split, and the results are read a few frames late without waiting.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

namespace IndirectDiag {
/// Graphics draws the pipeline cache dropped because their pipeline was still building.
inline std::atomic<u64> g_draws_discarded{};
/// Compute dispatches skipped because their pipeline was still building, and the last hash.
inline std::atomic<u64> g_dispatches_skipped{};
inline std::atomic<u64> g_last_skipped_dispatch{};

[[nodiscard]] inline bool Enabled() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_DIAG_INDIRECT");
        const bool enabled = value != nullptr && value[0] == '1';
        if (enabled) {
            LOG_INFO(Render_Vulkan, "Indirect draw readback on (DUFOLIUM_DIAG_INDIRECT, DIAG-1)");
        }
        return enabled;
    }();
    return on;
}
} // namespace IndirectDiag

class IndirectReadback {
public:
    static constexpr u32 SampledRecords = 32;
    static constexpr u32 SlotBytes = 16 + SampledRecords * 8; // count word, padding, records
    static constexpr u32 SlotCount = 4096;

    /// Recording thread, inside DrawIndirect once the draw is recorded.
    void NoteIndirect(Scheduler& scheduler, MemoryAllocator& allocator, u64 vs, u64 fs,
                      VkBuffer args, u64 args_offset, u64 args_bytes, u32 max_draws, u32 stride,
                      VkBuffer count, u64 count_offset) {
        // Draws record inside a pass; the copies wait for its end so they never split it.
        if (slots_in_use >= SlotCount || !scheduler.IsRenderPassActive()) {
            ++window_dropped;
            return;
        }
        if (!ring) {
            ring = allocator.CreateBuffer(
                VkBufferCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .size = static_cast<VkDeviceSize>(SlotBytes) * SlotCount,
                    .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    .queueFamilyIndexCount = 0,
                    .pQueueFamilyIndices = nullptr,
                },
                MemoryUsage::Download);
        }
        const u32 slot = next_slot;
        next_slot = (next_slot + 1) % SlotCount;
        const u64 base = static_cast<u64>(slot) * SlotBytes;
        Entry entry{
            .tick = scheduler.CurrentTick(),
            .frame = frame,
            .vs = vs,
            .fs = fs,
            .slot = slot,
            .max_draws = max_draws,
            .records = 0,
            .has_count = count != VK_NULL_HANDLE,
            .ready = false,
        };
        // Each record's first two words are the vertex (or index) count and the instance count,
        // indexed or not.
        const u32 wanted = std::min(max_draws, SampledRecords);
        for (u32 i = 0; i < wanted; ++i) {
            const u64 offset = static_cast<u64>(i) * stride;
            if (offset + 8 > args_bytes) {
                break;
            }
            Copy copy{args, VkBufferCopy{args_offset + offset, base + 16 + i * 8ULL, 8}};
            Batch(scheduler).push_back(copy);
            ++entry.records;
        }
        if (entry.has_count) {
            Batch(scheduler).push_back(Copy{count, VkBufferCopy{count_offset, base, 4}});
        }
        if (entry.records == 0 && !entry.has_count) {
            return;
        }
        ++slots_in_use;
        pending.push_back(entry);
    }

    /// Recording thread, for direct draws: their instance count is known on the CPU.
    void NoteDirect(u64 vs, u64 fs, u32 instances) {
        if (pending.size() >= SlotCount * 16) {
            ++window_dropped;
            return;
        }
        pending.push_back(Entry{
            .tick = 0,
            .frame = frame,
            .vs = vs,
            .fs = fs,
            .slot = 0,
            .max_draws = instances,
            .records = 0,
            .has_count = false,
            .ready = true,
        });
    }

    /// Recording thread, once per guest frame: reads what the GPU finished, logs once a second.
    void TickFrame(Scheduler& scheduler) {
        ++frame;
        bool invalidated = false;
        while (!pending.empty()) {
            const Entry& entry = pending.front();
            if (!entry.ready && !scheduler.IsFree(entry.tick)) {
                break;
            }
            if (entry.frame != acc_frame) {
                FinishFrame();
                acc_frame = entry.frame;
            }
            Key key{entry.vs, entry.fs, !entry.ready};
            FrameStat& stat = current[key];
            if (entry.ready) {
                ++stat.draws;
                stat.instances += entry.max_draws;
                stat.zero += entry.max_draws == 0;
            } else {
                if (!invalidated) {
                    ring.Invalidate();
                    invalidated = true;
                }
                std::array<u32, SlotBytes / 4> words{};
                std::memcpy(words.data(),
                            ring.Mapped().data() + static_cast<u64>(entry.slot) * SlotBytes,
                            SlotBytes);
                const u32 draws = entry.has_count ? std::min(words[0], entry.max_draws)
                                                  : entry.max_draws;
                const u32 read = std::min(draws, entry.records);
                window_truncated += draws > read;
                stat.draws += draws;
                for (u32 i = 0; i < read; ++i) {
                    const u32 elements = words[4 + i * 2];
                    const u32 instances = words[4 + i * 2 + 1];
                    stat.instances += instances;
                    stat.zero += elements == 0 || instances == 0;
                }
                stat.zero += entry.has_count && draws == 0; // the whole multi-draw was empty
                --slots_in_use;
            }
            pending.pop_front();
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - window_start >= std::chrono::seconds{1}) {
            Log();
            window_start = now;
        }
    }

private:
    struct Entry {
        u64 tick;
        u64 frame;
        u64 vs;
        u64 fs;
        u32 slot;
        u32 max_draws; ///< for direct draws, the instance count
        u32 records;
        bool has_count;
        bool ready; ///< a direct draw, nothing to read back
    };
    struct Key {
        u64 vs;
        u64 fs;
        bool indirect;
        bool operator==(const Key&) const = default;
    };
    struct KeyHash {
        size_t operator()(const Key& key) const noexcept {
            return static_cast<size_t>(key.vs * 0x9E3779B97F4A7C15ULL ^ key.fs ^ key.indirect);
        }
    };
    struct FrameStat {
        u64 draws{};
        u64 instances{};
        u64 zero{};
    };
    struct WindowStat {
        u64 frames{};
        u64 draws{};
        u64 instances{};
        u64 zero{};
        u64 min_instances{~0ULL};
        u64 max_instances{};
        u64 changes{};  ///< frames whose instance sum moved by a quarter or more
        u64 vanished{}; ///< frames where the pair drew in the frame before but not in this one
    };
    struct Copy {
        VkBuffer source;
        VkBufferCopy region;
    };

    std::vector<Copy>& Batch(Scheduler& scheduler) {
        const u64 serial = scheduler.RenderPassSerial();
        if (!batch || batch_serial != serial || !batch_open) {
            batch = std::make_shared<std::vector<Copy>>();
            batch_serial = serial;
            batch_open = scheduler.IsRenderPassActive();
            const VkBuffer destination = *ring;
            scheduler.RecordAfterRenderPass([copies = batch, destination](vk::CommandBuffer cmdbuf) {
                if (copies->empty()) {
                    return;
                }
                const VkMemoryBarrier before{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, before);
                for (const Copy& copy : *copies) {
                    cmdbuf.CopyBuffer(copy.source, destination, copy.region);
                }
                const VkMemoryBarrier after{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
                };
                cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT |
                                           VK_PIPELINE_STAGE_HOST_BIT,
                                       0, after);
            });
        }
        return *batch;
    }

    void FinishFrame() {
        if (acc_frame == ~0ULL) {
            current.clear();
            return;
        }
        ++window_frames;
        for (const auto& [key, stat] : current) {
            WindowStat& window = stats[key];
            ++window.frames;
            window.draws += stat.draws;
            window.instances += stat.instances;
            window.zero += stat.zero;
            window.min_instances = std::min(window.min_instances, stat.instances);
            window.max_instances = std::max(window.max_instances, stat.instances);
            const auto it = previous.find(key);
            if (it != previous.end() && previous_frame + 1 == acc_frame) {
                const u64 a = it->second.instances;
                const u64 b = stat.instances;
                const u64 high = std::max(a, b);
                if (high >= 8 && (a > b ? a - b : b - a) * 4 >= high) {
                    ++window.changes;
                }
            }
        }
        if (previous_frame + 1 == acc_frame) {
            for (const auto& [key, stat] : previous) {
                if (!current.contains(key)) {
                    ++stats[key].vanished;
                }
            }
        }
        previous = std::move(current);
        current.clear();
        previous_frame = acc_frame;
    }

    void Log() {
        const u64 skipped_draws = IndirectDiag::g_draws_discarded.exchange(0);
        const u64 skipped_dispatches = IndirectDiag::g_dispatches_skipped.exchange(0);
        std::vector<std::pair<Key, WindowStat>> indirect;
        std::vector<std::pair<Key, WindowStat>> direct;
        for (const auto& [key, stat] : stats) {
            (key.indirect ? indirect : direct).emplace_back(key, stat);
        }
        const auto by_instances = [](const auto& a, const auto& b) {
            return a.second.instances > b.second.instances;
        };
        std::ranges::sort(indirect, by_instances);
        std::ranges::sort(direct, by_instances);
        const auto describe = [this](const std::vector<std::pair<Key, WindowStat>>& list,
                                     size_t limit) {
            std::string text;
            for (size_t i = 0; i < std::min(limit, list.size()); ++i) {
                const auto& [key, stat] = list[i];
                const double frames = static_cast<double>(std::max<u64>(window_frames, 1));
                text += fmt::format(
                    " [{:016x}/{:016x} f={} draws/f={:.1f} inst/f={:.0f} min={} max={} zero={} "
                    "chg={} gone={}]",
                    key.vs, key.fs, stat.frames, static_cast<double>(stat.draws) / frames,
                    static_cast<double>(stat.instances) / frames,
                    stat.min_instances == ~0ULL ? 0 : stat.min_instances, stat.max_instances,
                    stat.zero, stat.changes, stat.vanished);
            }
            return text;
        };
        LOG_INFO(Render_Vulkan,
                 "DIAG-1 indirect readback: frames={} pairs={} dropped={} truncated={} "
                 "draws_skipped_unbuilt={} dispatches_skipped_unbuilt={} (last {:016x}) "
                 "indirect:{}",
                 window_frames, indirect.size(), window_dropped, window_truncated, skipped_draws,
                 skipped_dispatches, IndirectDiag::g_last_skipped_dispatch.load(),
                 describe(indirect, 16));
        LOG_INFO(Render_Vulkan, "DIAG-1 direct (top 8 by instances):{}", describe(direct, 8));
        stats.clear();
        window_frames = 0;
        window_dropped = 0;
        window_truncated = 0;
    }

    vk::Buffer ring;
    u32 next_slot{};
    u32 slots_in_use{};
    std::deque<Entry> pending;
    std::shared_ptr<std::vector<Copy>> batch;
    u64 batch_serial{~0ULL};
    bool batch_open{};
    u64 frame{};
    u64 acc_frame{~0ULL};
    u64 previous_frame{~0ULL};
    std::unordered_map<Key, FrameStat, KeyHash> current;
    std::unordered_map<Key, FrameStat, KeyHash> previous;
    std::unordered_map<Key, WindowStat, KeyHash> stats;
    u64 window_frames{};
    u64 window_dropped{};
    u64 window_truncated{};
    std::chrono::steady_clock::time_point window_start{std::chrono::steady_clock::now()};
};

} // namespace Vulkan
