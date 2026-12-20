// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/nx2_draw_profile.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

/// PERF-16 (DUFOLIUM_PERF_DRAW_PROFILE=1 or DUFOLIUM_GPU_PROFILE=1, log only), on the thread that
/// runs the rasterizer. Every draw counts for its pipeline (draws, vertices, instances); in one
/// frame in SampleEvery a timestamp pair inside the pass brackets each draw, read back without
/// waiting once the submission is done and reset from the host. Every 10 s it logs:
/// - "Draw profile: guest ...": draws as the guest issued them, and what the rasterizer did with
///   them by origin;
/// - "Draw profile: commands ...": the commands the CommandBuffer wrapper recorded per second, and
///   per host draw;
/// - "Draw profile: pipelines ...": the 15 pipelines with the most sampled GPU time, with their
///   key, stage hashes and native program keys.
class DrawProfile {
public:
    static constexpr u32 Slots = 4096;
    static constexpr u32 NoSlot = ~0U;
    static constexpr u64 SampleEvery = 30;

    enum class Origin : size_t { Plain, Indexed, MeshEmulated, NativeMesh, Indirect, Empty, Count };

    void Init(const Device& device) {
        enabled = VideoCommon::Nx2DrawProfile::Enabled();
        if (!enabled) {
            return;
        }
        vk::g_nx2_count_cmds = true;
        window_start = std::chrono::steady_clock::now();
        const auto families = device.GetPhysical().GetQueueFamilyProperties();
        const u32 family = device.GetGraphicsFamily();
        const auto properties = device.GetPhysical().GetProperties();
        if (!device.IsHostQueryResetSupported() || family >= families.size() ||
            families[family].timestampValidBits == 0 || properties.limits.timestampPeriod <= 0.0f) {
            LOG_INFO(Render_Vulkan, "Draw profile: on, without GPU times (needs timestamps and "
                                    "host query reset)");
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
            .queryCount = Slots * 2,
            .pipelineStatistics = 0,
        });
        logical->ResetQueryPool(*pool, 0, Slots * 2);
        timed = true;
        LOG_INFO(Render_Vulkan, "Draw profile: on, GPU times in 1 frame of {}", SampleEvery);
    }

    [[nodiscard]] bool Enabled() const noexcept {
        return enabled;
    }

    void TickFrame() noexcept {
        ++frame;
        sampling = timed && frame % SampleEvery == 0;
    }

    void CountOrigin(Origin origin) noexcept {
        if (enabled) {
            ++origins[static_cast<size_t>(origin)];
        }
    }

    /// A draw of `key_hash` is recorded next; returns a slot when this frame is sampled.
    u32 NoteDraw(u64 key_hash, const std::array<u64, 6>& hashes, u64 vertex_native,
                 u64 fragment_native, u64 vertices, u64 instances, u64 tick,
                 bool mesh_emulated = false) {
        auto& entry = pipelines[key_hash];
        if (entry.draws == 0 && entry.timed_draws == 0) {
            entry.hashes = hashes;
            entry.vertex_native = vertex_native;
            entry.fragment_native = fragment_native;
        }
        entry.mesh_emulated |= mesh_emulated;
        ++entry.draws;
        entry.vertices += vertices;
        entry.instances += instances;
        if (!sampling || written - read >= Slots) {
            return NoSlot;
        }
        const u32 slot = static_cast<u32>(written % Slots);
        ring[slot] = Pending{.key = key_hash, .tick = tick};
        ++written;
        return slot;
    }

    [[nodiscard]] VkQueryPool Pool() const noexcept {
        return *pool;
    }

    template <typename IsFree>
    void Collect(const IsFree& is_free) {
        if (!enabled) {
            return;
        }
        while (timed && read != written) {
            const Pending& pending = ring[read % Slots];
            if (!is_free(pending.tick)) {
                break;
            }
            const u32 slot = static_cast<u32>(read % Slots);
            std::array<u64, 2> stamps{};
            if (logical->GetQueryResults(*pool, slot * 2, 2, sizeof(stamps), stamps.data(),
                                         sizeof(u64), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                const u64 ticks = ((stamps[1] & valid_mask) - (stamps[0] & valid_mask)) & valid_mask;
                auto& entry = pipelines[pending.key];
                entry.gpu_ns += static_cast<u64>(static_cast<double>(ticks) * period_ns);
                ++entry.timed_draws;
            } else {
                ++unread;
            }
            logical->ResetQueryPool(*pool, slot * 2, 2);
            ++read;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - window_start >= std::chrono::seconds{10}) {
            Report(std::chrono::duration<double>(now - window_start).count());
            window_start = now;
        }
    }

private:
    struct Entry {
        std::array<u64, 6> hashes{};
        u64 vertex_native{};
        u64 fragment_native{};
        u64 draws{};
        u64 vertices{};
        u64 instances{};
        u64 gpu_ns{};
        u64 timed_draws{};
        bool mesh_emulated{}; ///< drawn through the mesh emulation (the in-pass draw only)
    };
    struct Pending {
        u64 key{};
        u64 tick{};
    };

    /// PERF-18: barriers by call site (file:line, in or outside a pass), with what was recorded
    /// since the previous barrier on that thread and the site's most common shape.
    template <typename Rate>
    static void ReportBarriers(const Rate& rate, u64 host_draws) {
        struct Site {
            u64 total{};
            u64 dropped{};
            std::array<u64, 8> since{}; // bit 0 draws, bit 1 transfers, bit 2 other work
            vk::Nx2BarrierKey top{};
            u64 top_count{};
        };
        const auto key_of = [](const vk::Nx2BarrierKey& key) {
            return std::make_tuple(key.file, key.line, key.in_pass);
        };
        std::map<std::tuple<const char*, u32, bool>, Site> sites;
        u64 total{};
        u64 in_pass{};
        u64 dropped{};
        for (const auto& [key, count] : vk::Nx2TakeBarriers()) {
            Site& site = sites[key_of(key)];
            site.total += count;
            site.since[key.since & 7] += count;
            if (key.dropped) {
                site.dropped += count;
                dropped += count;
            }
            if (count > site.top_count) {
                site.top_count = count;
                site.top = key;
            }
            total += count;
            in_pass += key.in_pass ? count : 0;
        }
        std::vector<std::pair<u64, const Site*>> order;
        for (const auto& [id, site] : sites) {
            order.emplace_back(site.total, &site);
        }
        std::ranges::sort(order, [](const auto& lhs, const auto& rhs) { return lhs.first > rhs.first; });
        std::string list;
        for (size_t index = 0; index < order.size() && index < 12; ++index) {
            const Site& site = *order[index].second;
            const vk::Nx2BarrierKey& top = site.top;
            std::string_view file{top.file != nullptr ? top.file : "?"};
            if (const size_t src = file.rfind("src/"); src != std::string_view::npos) {
                file.remove_prefix(src + 4);
            } else if (const size_t slash = file.find_last_of("/\\");
                       slash != std::string_view::npos) {
                file.remove_prefix(slash + 1);
            }
            const u64 other_work = site.since[4] + site.since[5] + site.since[6] + site.since[7];
            list += fmt::format(
                " | {}:{} {} {:.0f}/s ({:.2f}/draw, {:.0f}/s merged away; since the last barrier: "
                "nothing {:.0f}, draws only {:.0f}, transfers only {:.0f}, draws and transfers "
                "{:.0f}, other work {:.0f}); top {:.0f}%: stages 0x{:x}->0x{:x} access "
                "0x{:x}->0x{:x} {}{}{}",
                file, top.line, top.in_pass ? "in pass" : "outside", rate(site.total),
                host_draws != 0 ? static_cast<double>(site.total) / static_cast<double>(host_draws)
                                : 0.0,
                rate(site.dropped), rate(site.since[0]), rate(site.since[1]), rate(site.since[2]),
                rate(site.since[3]), rate(other_work),
                100.0 * static_cast<double>(site.top_count) / static_cast<double>(site.total),
                top.src_stage, top.dst_stage, top.src_access, top.dst_access,
                (top.kinds & 1) ? "m" : "", (top.kinds & 2) ? "b" : "", (top.kinds & 4) ? "i" : "");
        }
        LOG_INFO(Render_Vulkan,
                 "Draw profile: barriers per second {:.0f} ({:.0f} in pass, {:.0f} merged away){}",
                 rate(total), rate(in_pass), rate(dropped),
                 list.empty() ? std::string{" | none"} : list);
    }

    void Report(double seconds) {
        namespace Guest = VideoCommon::Nx2DrawProfile;
        const auto take = [](std::atomic<u64>& counter) {
            return counter.exchange(0, std::memory_order_relaxed);
        };
        const auto rate = [seconds](u64 count) { return static_cast<double>(count) / seconds; };
        auto& guest = Guest::g_guest;
        const u64 guest_draws = take(guest.draws);
        const u64 guest_instances = take(guest.instances);
        const u64 guest_indexed = take(guest.indexed);
        const u64 guest_inline = take(guest.inline_index);
        const u64 guest_suppressed = take(guest.suppressed);
        const u64 guest_indirect = take(guest.indirect);
        const u64 guest_texture = take(guest.draw_texture);
        LOG_INFO(Render_Vulkan,
                 "Draw profile: guest per second {:.0f} draws ({:.0f} instances, {:.0f} indexed, "
                 "{:.0f} inline-index), {:.0f} suppressed, {:.0f} indirect, {:.0f} draw-texture; "
                 "rasterizer per second {:.0f} plain, {:.0f} indexed, {:.0f} mesh-emulated, {:.0f} "
                 "native mesh, {:.0f} indirect, {:.0f} empty (skipped)",
                 rate(guest_draws), rate(guest_instances), rate(guest_indexed), rate(guest_inline),
                 rate(guest_suppressed), rate(guest_indirect), rate(guest_texture),
                 rate(origins[0]), rate(origins[1]), rate(origins[2]), rate(origins[3]),
                 rate(origins[4]), rate(origins[5]));
        origins = {};
        // PERF-18: the samples query, guest side against host begins and ends by cause.
        auto& samples = Guest::g_samples;
        const u64 ends = take(samples.ends);
        const u64 end_report = take(samples.end_report);
        const u64 end_reset = take(samples.end_reset);
        const u64 end_presync = take(samples.end_presync);
        const u64 end_close = take(samples.end_close);
        const u64 end_unsynced = take(samples.end_unsynced);
        const u64 end_known = end_report + end_reset + end_presync + end_close + end_unsynced;
        LOG_INFO(Render_Vulkan,
                 "Draw profile: samples query per second: guest {:.0f} counting draws, {:.0f} "
                 "resets, {:.0f} reports; host {:.0f} begins, {:.0f} ends (report {:.0f}, reset "
                 "{:.0f}, wait-for-idle presync {:.0f}, submission {:.0f}, unsynced flush {:.0f}, "
                 "pass end or counting off {:.0f})",
                 rate(take(samples.draws_counting)), rate(take(samples.guest_resets)),
                 rate(take(samples.guest_reports)), rate(take(samples.begins)), rate(ends),
                 rate(end_report), rate(end_reset), rate(end_presync), rate(end_close),
                 rate(end_unsynced), rate(ends > end_known ? ends - end_known : 0));
        LOG_INFO(Render_Vulkan,
                 "Draw profile: push constants with the bytes already set (same command buffer "
                 "and layout): {:.0f}/s, {:.0f} bytes/s",
                 rate(take(vk::g_nx2_push_same)), rate(take(vk::g_nx2_push_same_bytes)));
        // Commands: the top 24 by count, and the host draws they come with.
        std::vector<std::pair<u64, size_t>> commands;
        u64 host_draws{};
        for (size_t index = 0; index < vk::g_nx2_cmd_counts.size(); ++index) {
            const u64 count = take(vk::g_nx2_cmd_counts[index]);
            if (count == 0) {
                continue;
            }
            const std::string_view name{vk::Nx2CmdNames[index]};
            if (name.starts_with("Draw")) {
                host_draws += count;
            }
            commands.emplace_back(count, index);
        }
        std::ranges::sort(commands, std::greater{});
        std::string list;
        for (size_t index = 0; index < commands.size() && index < 24; ++index) {
            const auto [count, command] = commands[index];
            list += fmt::format("{}{} {:.0f} ({:.2f}/draw)", index == 0 ? "" : ", ",
                                vk::Nx2CmdNames[command], rate(count),
                                host_draws != 0 ? static_cast<double>(count) /
                                                      static_cast<double>(host_draws)
                                                : 0.0);
        }
        LOG_INFO(Render_Vulkan, "Draw profile: commands per second ({:.0f} host draws): {}",
                 rate(host_draws), list.empty() ? std::string{"none"} : list);
        ReportBarriers(rate, host_draws);
        // Pipelines by sampled GPU time per draw times their draws, then by draws.
        std::vector<std::pair<u64, Entry>> top(pipelines.begin(), pipelines.end());
        const auto estimate = [](const Entry& entry) {
            return entry.timed_draws != 0 ? static_cast<double>(entry.gpu_ns) /
                                                static_cast<double>(entry.timed_draws) *
                                                static_cast<double>(entry.draws)
                                          : 0.0;
        };
        std::ranges::sort(top, [&](const auto& lhs, const auto& rhs) {
            const double l = estimate(lhs.second);
            const double r = estimate(rhs.second);
            return l != r ? l > r : lhs.second.draws > rhs.second.draws;
        });
        std::string pipes;
        for (size_t index = 0; index < top.size() && index < 15; ++index) {
            const auto& [key, entry] = top[index];
            std::string stages;
            for (size_t stage = 0; stage < entry.hashes.size(); ++stage) {
                if (entry.hashes[stage] != 0) {
                    stages += fmt::format(" s{}:{:016x}", stage, entry.hashes[stage]);
                }
            }
            pipes += fmt::format(
                " | {:016x}{}{} native vs {:016x} fs {:016x}: {:.0f} draws/s, {:.0f} vertices/s, "
                "{:.0f} instances/s, {:.1f} us/draw sampled ({} draws), ~{:.1f} ms/s",
                key, entry.mesh_emulated ? " [mesh-emulated]" : "", stages, entry.vertex_native, entry.fragment_native, rate(entry.draws),
                rate(entry.vertices), rate(entry.instances),
                entry.timed_draws != 0
                    ? static_cast<double>(entry.gpu_ns) / 1e3 / static_cast<double>(entry.timed_draws)
                    : 0.0,
                entry.timed_draws, estimate(entry) / 1e6 / seconds);
        }
        LOG_INFO(Render_Vulkan, "Draw profile: pipelines ({} drawn, {} results not ready){}",
                 pipelines.size(), unread, pipes.empty() ? std::string{" | none"} : pipes);
        // All pipelines, estimated the same way: what draws cost against the GPU's busy time.
        double total_ns = 0.0;
        double top_ns = 0.0;
        double mesh_ns = 0.0;
        u64 mesh_draws = 0;
        u64 total_draws = 0;
        u64 untimed_draws = 0;
        for (size_t index = 0; index < top.size(); ++index) {
            const Entry& entry = top[index].second;
            const double ns = estimate(entry);
            total_ns += ns;
            if (entry.mesh_emulated) {
                mesh_ns += ns;
                mesh_draws += entry.draws;
            }
            if (index < 15) {
                top_ns += ns;
            }
            total_draws += entry.draws;
            if (entry.timed_draws == 0) {
                untimed_draws += entry.draws;
            }
        }
        LOG_INFO(Render_Vulkan,
                 "Draw profile: all pipelines ~{:.1f} ms/s sampled draw GPU time (top 15 "
                 "{:.1f}), {:.0f} draws/s, of which {:.0f}/s in pipelines with no sample",
                 total_ns / 1e6 / seconds, top_ns / 1e6 / seconds, rate(total_draws),
                 rate(untimed_draws));
        LOG_INFO(Render_Vulkan,
                 "Draw profile: mesh-emulated draws ~{:.1f} ms/s sampled draw GPU time (the "
                 "in-pass draw; the emulation's compute is PassTimer's mesh compute), {:.0f} "
                 "draws/s",
                 mesh_ns / 1e6 / seconds, rate(mesh_draws));
        pipelines.clear();
        unread = 0;
    }

    bool enabled{};
    bool timed{};
    bool sampling{};
    u64 frame{};
    const vk::Device* logical{};
    vk::QueryPool pool;
    u64 valid_mask{};
    double period_ns{};
    std::array<Pending, Slots> ring{};
    u64 written{};
    u64 read{};
    u64 unread{};
    std::array<u64, static_cast<size_t>(Origin::Count)> origins{};
    std::unordered_map<u64, Entry> pipelines;
    std::chrono::steady_clock::time_point window_start{};
};

} // namespace Vulkan
