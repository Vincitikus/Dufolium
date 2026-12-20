// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdlib>

#include "common/common_types.h"

/// PERF-16 (DUFOLIUM_PERF_DRAW_PROFILE=1, or DUFOLIUM_GPU_PROFILE=1; log only): draws as the guest
/// issues them against what the host records. The Vulkan side reports every 10 s
/// (Vulkan::DrawProfile in renderer_vulkan/vk_draw_profile.h). Off: one bool test per draw.
namespace VideoCommon::Nx2DrawProfile {

[[nodiscard]] inline bool Enabled() {
    static const bool on = [] {
        const char* const draw = std::getenv("DUFOLIUM_PERF_DRAW_PROFILE");
        const char* const profile = std::getenv("DUFOLIUM_GPU_PROFILE");
        return (draw != nullptr && draw[0] == '1') || (profile != nullptr && profile[0] != '0');
    }();
    return on;
}

/// What the guest's 3D engine asked for (Maxwell3D::DrawManager).
struct GuestCounters {
    std::atomic<u64> draws{};            ///< Direct draws sent to the rasterizer
    std::atomic<u64> instances{};        ///< Their instance counts, summed
    std::atomic<u64> indexed{};          ///< Of the draws: indexed
    std::atomic<u64> inline_index{};     ///< ...with inline indices (DrawMode::InlineIndex)
    std::atomic<u64> suppressed{};       ///< Draws conditional rendering skipped
    std::atomic<u64> indirect{};         ///< Indirect draws sent to the rasterizer
    std::atomic<u64> draw_texture{};     ///< DrawTexture calls
};
inline GuestCounters g_guest;

/// PERF-18: the samples (occlusion) query, as the guest drives it and as the host records it.
struct SamplesCounters {
    std::atomic<u64> draws_counting{}; ///< Draws with zpass_pixel_count_enable set
    std::atomic<u64> guest_resets{};   ///< Guest counter resets (ClearReport ZPassPixelCount)
    std::atomic<u64> guest_reports{};  ///< Guest reports of the count (WriteCounter)
    std::atomic<u64> begins{};         ///< Host vkCmdBeginQuery of the samples query
    std::atomic<u64> ends{};           ///< Host vkCmdEndQuery, by why it ended:
    std::atomic<u64> end_report{};     ///< ...a guest report
    std::atomic<u64> end_reset{};      ///< ...a guest reset
    std::atomic<u64> end_presync{};    ///< ...a wait-for-idle's presync (NotifyWFI)
    std::atomic<u64> end_close{};      ///< ...the submission (CloseCounter)
    std::atomic<u64> end_unsynced{};   ///< ...a flush of unsynced queries
    // The rest: render pass ends and draws with counting off (CounterEnable false).
};
inline SamplesCounters g_samples;

inline void Count(std::atomic<u64>& counter, u64 amount = 1) {
    if (Enabled()) {
        counter.fetch_add(amount, std::memory_order_relaxed);
    }
}

} // namespace VideoCommon::Nx2DrawProfile
