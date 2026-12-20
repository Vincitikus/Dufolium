// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>
#include <cstdlib>
#include <cstring>

#include "common/common_types.h"

namespace Common::FrameTraceSwitch {

/// DUFOLIUM_FRAME_TRACE=1 times every draw of one frame a second. 2 is the timeline mode: it
/// times whole submissions of three frames in a row, and the copies to the screen, but no
/// draws, so the sampled frames run like the others.
inline int Mode() {
    static const int mode = [] {
        const char* value = std::getenv("DUFOLIUM_FRAME_TRACE");
        if (value && std::strcmp(value, "1") == 0) {
            return 1;
        }
        if (value && std::strcmp(value, "2") == 0) {
            return 2;
        }
        return 0;
    }();
    return mode;
}

inline bool Enabled() {
    return Mode() != 0;
}

inline bool Timeline() {
    return Mode() == 2;
}

struct RateLimit {
    std::chrono::steady_clock::time_point next{};

    bool Ready(std::chrono::steady_clock::time_point now) {
        if (now < next) {
            return false;
        }
        next = now + std::chrono::seconds{1};
        return true;
    }
};

constexpr u64 TimestampDelta(u64 begin, u64 end, u32 valid_bits) {
    if (valid_bits == 0 || valid_bits > 64) {
        return 0;
    }
    const u64 mask = valid_bits == 64 ? ~u64{0} : (u64{1} << valid_bits) - 1;
    return (end - begin) & mask;
}

/// A GPU timestamp in nanoseconds of the GPU's clock.
inline u64 TimestampNs(u64 ticks, u32 valid_bits, float period_ns) {
    if (valid_bits == 0 || valid_bits > 64) {
        return 0;
    }
    const u64 mask = valid_bits == 64 ? ~u64{0} : (u64{1} << valid_bits) - 1;
    return static_cast<u64>(static_cast<double>(ticks & mask) * period_ns);
}

/// The host's steady clock in nanoseconds: the clock of the timeline's CPU times.
inline u64 SteadyNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

} // namespace Common::FrameTraceSwitch
