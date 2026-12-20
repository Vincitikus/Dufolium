// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <string>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/nx2_profile.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

/// PERF-11/11b (DUFOLIUM_GPU_PROFILE, log only): GPU time of the work a submission records, from
/// timestamp pairs around each render pass, each compute dispatch and each mesh emulation
/// compute (the task, distribution and mesh dispatches a mesh draw runs before its pass). The time
/// between two timed items of one submission is the work nothing times there: copies, blits,
/// clears, uploads and barriers outside passes. One pool of Items pairs is reused as a ring;
/// results are read without waiting once the submission is done, and an item whose slot is
/// still in flight when the ring wraps goes untimed. Every 10 s: GPU ms per second by kind, the
/// sum against the wall time, and the 15 costliest items. All on the scheduler's thread; the
/// command buffer lambdas only take the pool and a slot.
class PassTimer {
public:
    static constexpr u32 Items = 8192;
    static constexpr u32 NoSlot = ~0U;

    enum class Kind : u8 { Pass, Compute, MeshCompute };

    /// Scheduler thread, before the first item. Off without the profile or timestamps.
    void Init(const Device& device) {
        if (initialized) {
            return;
        }
        initialized = true;
        if (!VideoCommon::Nx2Profile::Enabled()) {
            return;
        }
        const auto families = device.GetPhysical().GetQueueFamilyProperties();
        const u32 family = device.GetGraphicsFamily();
        const auto properties = device.GetPhysical().GetProperties();
        if (family >= families.size() || families[family].timestampValidBits == 0 ||
            properties.limits.timestampPeriod <= 0.0f) {
            LOG_INFO(Render_Vulkan, "GPU work timer: off (no timestamps on the graphics queue)");
            return;
        }
        valid_mask = families[family].timestampValidBits >= 64
                         ? ~u64{0}
                         : (u64{1} << families[family].timestampValidBits) - 1;
        period_ns = static_cast<double>(properties.limits.timestampPeriod);
        logical = &device.GetLogical();
        pool = device.GetLogical().CreateQueryPool(VkQueryPoolCreateInfo{
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = Items * 2,
            .pipelineStatistics = 0,
        });
        enabled = true;
        window_start = std::chrono::steady_clock::now();
        LOG_INFO(Render_Vulkan, "GPU work timer: on ({} items in flight, {:.2f} ns a tick)", Items,
                 period_ns);
    }

    [[nodiscard]] bool Enabled() const noexcept {
        return enabled;
    }
    [[nodiscard]] VkQueryPool Pool() const noexcept {
        return *pool;
    }

    /// A render pass begins in the submission of `tick`: its slot, or NoSlot when untimed.
    /// framebuffer: the VkFramebuffer (the same one as the pass before means the same targets);
    /// cleared: begun with a clear load op; discards: an attachment's store is DONT_CARE;
    /// end_file/end_line: what ended the pass before (Scheduler call site).
    u32 BeginPass(u64 tick, VkExtent2D area, u32 color_format, u32 depth_format, u64 framebuffer,
                  bool cleared, bool discards, const char* end_file, u32 end_line) {
        current_pass = NoSlot;
        const bool same = framebuffer != 0 && framebuffer == last_framebuffer;
        const bool same_submit = same && tick == last_framebuffer_tick;
        last_framebuffer = framebuffer;
        last_framebuffer_tick = tick;
        const u32 slot = Take(tick, Kind::Pass,
                              (u64{area.width & 0xffff} << 48) | (u64{area.height & 0xffff} << 32) |
                                  (u64{color_format & 0xffff} << 16) | (depth_format & 0xffff));
        if (slot != NoSlot) {
            Item& item = ring[slot];
            item.same_targets = same;
            item.same_submit = same_submit;
            item.cleared = cleared;
            item.discards = discards;
            item.end_file = end_file;
            item.end_line = end_line;
        }
        current_pass = slot;
        return slot;
    }

    /// A draw was recorded in the current pass; `mesh` for a mesh emulated draw.
    void NoteDraw(bool mesh = false) noexcept {
        if (current_pass != NoSlot) {
            ++ring[current_pass].draws;
            ring[current_pass].mesh |= mesh;
        }
    }

    /// The pass ends: its slot for the end timestamp, NoSlot when untimed.
    u32 EndPass(u64 tick) noexcept {
        const u32 slot = current_pass;
        current_pass = NoSlot;
        if (slot != NoSlot) {
            ring[slot].ended = true;
            ring[slot].tick = (std::max)(ring[slot].tick, tick);
        }
        return slot;
    }

    /// A dispatch (or a mesh draw's compute) recorded whole between two timestamps: its slot,
    /// or NoSlot. `key` names it (the pipeline's hash).
    u32 BeginWork(u64 tick, Kind kind, u64 key) {
        const u32 slot = Take(tick, kind, key);
        if (slot != NoSlot) {
            ring[slot].ended = true;
            ring[slot].draws = 1;
        }
        return slot;
    }

    /// Reads the results of items the GPU finished, in order, without waiting; logs every 10 s.
    template <typename IsFree>
    void Collect(const IsFree& is_free) {
        if (!enabled) {
            return;
        }
        while (read != written) {
            Item& item = ring[read % Items];
            if (!item.ended || !is_free(item.tick)) {
                break;
            }
            std::array<u64, 2> stamps{};
            const VkResult result = logical->GetQueryResults(
                *pool, static_cast<u32>(read % Items) * 2, 2, sizeof(stamps), stamps.data(),
                sizeof(u64), VK_QUERY_RESULT_64_BIT);
            if (result == VK_SUCCESS) {
                const u64 begin = stamps[0] & valid_mask;
                const u64 end = stamps[1] & valid_mask;
                const u64 ns = ToNs((end - begin) & valid_mask);
                // The break before this item when the item before it in the same submission was
                // a pass: GPU time from that pass's end stamp to this one's begin stamp.
                bool after_pass = false;
                u64 break_ns = 0;
                if (have_last && last_was_pass && last_tick == item.tick && begin >= last_end &&
                    ToNs(begin - last_end) < 100'000'000) {
                    after_pass = true;
                    break_ns = ToNs(begin - last_end);
                }
                // The untimed work between the last item of this submission and this one.
                if (have_last && last_tick == item.tick && begin > last_end) {
                    const u64 gap = ToNs(begin - last_end);
                    if (gap < 100'000'000) { // A wrapped or reordered pair is no gap
                        kind_ns[GapIndex] += gap;
                        ++kind_count[GapIndex];
                    }
                }
                have_last = true;
                last_tick = item.tick;
                last_end = end;
                last_was_pass = item.kind == Kind::Pass;
                const size_t index = KindIndex(item);
                kind_ns[index] += ns;
                ++kind_count[index];
                auto& entry = items[std::make_pair(index, item.key)];
                entry.ns += ns;
                ++entry.count;
                entry.draws += item.draws;
                if (item.kind == Kind::Pass) {
                    const auto add = [&](Total& total) {
                        total.ns += ns;
                        ++total.count;
                        total.draws += item.draws;
                        if (after_pass) {
                            total.break_ns += break_ns;
                            ++total.breaks;
                        }
                    };
                    if (item.same_targets) {
                        add(same_targets);
                        if (item.same_submit) {
                            add(same_submit);
                            if (!item.cleared && !item.discards) {
                                add(same_load_store);
                            }
                            if (item.draws <= 1) {
                                add(same_one_draw);
                            }
                        }
                        add(same_by_end[std::make_pair(item.end_file, item.end_line)]);
                    }
                    if (item.cleared) {
                        add(cleared_passes);
                    }
                    if (item.discards) {
                        add(discarding_passes);
                    }
                }
            } else {
                ++unread;
            }
            ++read;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - window_start < std::chrono::seconds{10}) {
            return;
        }
        Report(std::chrono::duration<double>(now - window_start).count());
        window_start = now;
    }

private:
    static constexpr size_t KindCount = 5; // pass, mesh pass, compute, mesh compute, gaps
    static constexpr size_t GapIndex = 4;

    struct Item {
        u64 tick{};
        u64 key{};
        u32 draws{};
        Kind kind{};
        bool mesh{};
        bool ended{};
        bool same_targets{}; ///< the same framebuffer as the pass before (a merge candidate)
        bool same_submit{};  ///< ... and in the same submission
        bool cleared{};
        bool discards{};
        const char* end_file{}; ///< what ended the pass before
        u32 end_line{};
    };
    struct Total {
        u64 ns{};
        u64 count{};
        u64 draws{};
        u64 break_ns{}; ///< pass end stamp before -> this begin stamp, when a pass came right before
        u64 breaks{};
    };
    struct PairHash {
        size_t operator()(const std::pair<size_t, u64>& value) const noexcept {
            return std::hash<u64>{}(value.second * 31 + value.first);
        }
    };

    static size_t KindIndex(const Item& item) noexcept {
        switch (item.kind) {
        case Kind::Pass:
            return item.mesh ? 1 : 0;
        case Kind::Compute:
            return 2;
        case Kind::MeshCompute:
            return 3;
        }
        return 0;
    }

    u32 Take(u64 tick, Kind kind, u64 key) {
        if (!enabled || written - read >= Items) {
            return NoSlot;
        }
        const u32 slot = static_cast<u32>(written % Items);
        ring[slot] = Item{.tick = tick, .key = key, .kind = kind};
        ++written;
        return slot;
    }

    [[nodiscard]] u64 ToNs(u64 ticks) const noexcept {
        return static_cast<u64>(static_cast<double>(ticks) * period_ns);
    }

    static std::string FormatName(u64 format) {
        return format == 0xffff ? std::string{"none"} : fmt::format("{}", format);
    }

    void Report(double seconds) {
        static constexpr std::array<const char*, KindCount> names{
            "passes", "mesh-emulated passes", "compute", "mesh emulation compute",
            "untimed between items (copies, clears, blits, barriers)"};
        u64 sum{};
        std::string kinds;
        for (size_t index = 0; index < KindCount; ++index) {
            sum += kind_ns[index];
            kinds += fmt::format("{}{} {:.1f} ms/s ({}/s)", index == 0 ? "" : ", ", names[index],
                                 static_cast<double>(kind_ns[index]) / 1e6 / seconds,
                                 static_cast<u64>(static_cast<double>(kind_count[index]) / seconds));
        }
        std::vector<std::pair<std::pair<size_t, u64>, Total>> top(items.begin(), items.end());
        std::ranges::sort(top, [](const auto& lhs, const auto& rhs) {
            return lhs.second.ns > rhs.second.ns;
        });
        std::string list;
        for (size_t index = 0; index < top.size() && index < 15; ++index) {
            const auto& [id, entry] = top[index];
            const auto [kind, key] = id;
            std::string name;
            if (kind <= 1) {
                name = fmt::format("{}pass {}x{} color {} depth {}", kind == 1 ? "mesh " : "",
                                   key >> 48, (key >> 32) & 0xffff,
                                   FormatName((key >> 16) & 0xffff), FormatName(key & 0xffff));
            } else {
                name = fmt::format("{} {:016x}", kind == 2 ? "compute" : "mesh compute", key);
            }
            // Rates per second, as the ms (PERF-14: these were 10 s totals before).
            list += fmt::format(" | {}: {:.1f} ms/s, {:.0f}/s{}", name,
                                static_cast<double>(entry.ns) / 1e6 / seconds,
                                static_cast<double>(entry.count) / seconds,
                                kind <= 1 ? fmt::format(", {:.0f} draws/s",
                                                        static_cast<double>(entry.draws) / seconds)
                                          : std::string{});
        }
        LOG_INFO(Render_Vulkan,
                 "GPU work time (PERF-11b): {}; sum {:.1f} ms/s of the wall's 1000 ({:.0f}%), {} "
                 "results not ready; top items{}",
                 kinds, static_cast<double>(sum) / 1e6 / seconds,
                 static_cast<double>(sum) / 1e7 / seconds, unread,
                 list.empty() ? std::string{" none"} : list);
        // Merge candidates: a pass on the framebuffer of the pass before. A merge removes the
        // break, not draws: the break column is the GPU time between the pass before's end stamp
        // and this pass's begin stamp (only when a pass came right before it). The store of the
        // pass before and the load and binning of this one sit inside the pass stamps; the
        // one-draw candidates' mean pass time bounds that fixed part.
        const auto rate = [&](const Total& total) {
            return fmt::format(
                "{:.0f}/s {:.1f} ms/s ({:.0f} draws/s; breaks {:.0f}/s {:.2f} ms/s, mean {:.1f} "
                "us)",
                static_cast<double>(total.count) / seconds,
                static_cast<double>(total.ns) / 1e6 / seconds,
                static_cast<double>(total.draws) / seconds,
                static_cast<double>(total.breaks) / seconds,
                static_cast<double>(total.break_ns) / 1e6 / seconds,
                total.breaks == 0 ? 0.0
                                  : static_cast<double>(total.break_ns) / 1e3 /
                                        static_cast<double>(total.breaks));
        };
        const auto mean_us = [](const Total& total) {
            return total.count == 0
                       ? 0.0
                       : static_cast<double>(total.ns) / 1e3 / static_cast<double>(total.count);
        };
        std::vector<std::pair<std::pair<const char*, u32>, Total>> ends(same_by_end.begin(),
                                                                       same_by_end.end());
        std::ranges::sort(ends, [](const auto& lhs, const auto& rhs) {
            return lhs.second.count > rhs.second.count;
        });
        std::string end_list;
        for (size_t index = 0; index < ends.size() && index < 6; ++index) {
            std::string_view file{ends[index].first.first != nullptr ? ends[index].first.first
                                                                    : "?"};
            if (const size_t slash = file.find_last_of("/\\"); slash != std::string_view::npos) {
                file.remove_prefix(slash + 1);
            }
            end_list += fmt::format("{}{}:{} {}", end_list.empty() ? "" : ", ", file,
                                    ends[index].first.second, rate(ends[index].second));
        }
        LOG_INFO(Render_Vulkan,
                 "GPU passes (PERF-11b): on the same targets as the pass before {} (in the same "
                 "submission {}; of those with both a load and a store {}; with at most one "
                 "draw {}, mean pass {:.1f} us); the pass before ended at: {}; begun with a "
                 "clear {}; with a discarded attachment {}",
                 rate(same_targets), rate(same_submit), rate(same_load_store),
                 rate(same_one_draw), mean_us(same_one_draw),
                 end_list.empty() ? "none" : end_list, rate(cleared_passes),
                 rate(discarding_passes));
        same_targets = same_submit = same_load_store = same_one_draw = cleared_passes =
            discarding_passes = {};
        same_by_end.clear();
        kind_ns = {};
        kind_count = {};
        unread = 0;
        items.clear();
    }

    bool initialized{};
    bool enabled{};
    const vk::Device* logical{};
    vk::QueryPool pool;
    u64 valid_mask{};
    double period_ns{};
    std::array<Item, Items> ring{};
    u64 written{};
    u64 read{};
    u32 current_pass{NoSlot};
    bool have_last{};
    bool last_was_pass{};
    u64 last_tick{};
    u64 last_end{};
    std::array<u64, KindCount> kind_ns{};
    std::array<u64, KindCount> kind_count{};
    u64 unread{};
    std::unordered_map<std::pair<size_t, u64>, Total, PairHash> items;
    // Same-target passes (merge candidates), by what ended the pass before; clears; discards.
    Total same_targets;
    Total same_submit;
    Total same_load_store; ///< ... neither begun with a clear nor discarding (load and store both)
    Total same_one_draw;   ///< ... with at most one draw: mostly the pass's fixed cost
    Total cleared_passes;
    Total discarding_passes;
    struct EndHash {
        size_t operator()(const std::pair<const char*, u32>& value) const noexcept {
            return std::hash<const void*>{}(value.first) * 31 + value.second;
        }
    };
    std::unordered_map<std::pair<const char*, u32>, Total, EndHash> same_by_end;
    u64 last_framebuffer{};
    u64 last_framebuffer_tick{};
    std::chrono::steady_clock::time_point window_start{};
};

} // namespace Vulkan
