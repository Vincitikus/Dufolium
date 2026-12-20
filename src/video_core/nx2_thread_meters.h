// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>
#include <cstdlib>

#include "common/common_types.h"

namespace VideoCommon::Nx2ThreadMeters {

/// Test switches (restart, default 0 = off): a fixed busy wait added to one thread, to find by
/// sensitivity which thread bounds the frame. DUFOLIUM_TEST_BURN_FRONT_NS: on the GPU thread
/// split's front at each publish; DUFOLIUM_TEST_BURN_DRAW_NS: at the start of each draw on the
/// thread that records it. A line every 10 s reports the time each added per second.
enum class BurnSite : u8 { Front, Draw, Count };
inline const std::array<u64, 2> g_burn_ns = [] {
    const auto read = [](const char* name) -> u64 {
        const char* const value = std::getenv(name);
        return value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
    };
    return std::array<u64, 2>{read("DUFOLIUM_TEST_BURN_FRONT_NS"),
                              read("DUFOLIUM_TEST_BURN_DRAW_NS")};
}();
void BurnSlow(BurnSite site, u64 ns);
inline void Burn(BurnSite site) {
    if (const u64 ns = g_burn_ns[static_cast<size_t>(site)]; ns != 0) [[unlikely]] {
        BurnSlow(site, ns);
    }
}

/// DUFOLIUM_PERF_CORE_METER=1 (restart, log only): every 10 s, which CPU each GPU thread ran on
/// (sampled every 64th event) and each cpufreq policy's clock sampled at 10 Hz.
enum class CoreRole : u8 { Front, Back, Count };
inline const bool g_core_meter = [] {
    const char* const value = std::getenv("DUFOLIUM_PERF_CORE_METER");
    return value != nullptr && value[0] == '1';
}();
void NoteCpuSlow(CoreRole role);
inline void NoteCpu(CoreRole role) {
    if (g_core_meter) [[unlikely]] {
        NoteCpuSlow(role);
    }
}

} // namespace VideoCommon::Nx2ThreadMeters
