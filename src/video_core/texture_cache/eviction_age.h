// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <chrono>

#include "common/common_types.h"

namespace VideoCommon {

constexpr u64 MinEvictionAge = 150;

// T-135: with Android's free memory under the reserve all of play, the collector deleted images
// unused for 10 frames (~6,000 per 600 frames) and uploaded 2 GB again, while the images held
// 1.3 GB of the 2.9 GB counted (buffers and the allocator's partly used blocks are the rest), so
// deleting never brought the count down; Android killed the process anyway. Only a failed
// allocation goes below this.
constexpr u64 PressureEvictionAge = MinEvictionAge;
// Images the GPU wrote are copied back to guest memory before deletion, each behind a full GPU
// wait (T-135: ~2 a frame). Only those unused this long go, unless an allocation failed.
constexpr u64 DownloadEvictionAge = 600;
/// Over the critical threshold, images no draw used in this many frames go first, however new:
/// at a scene load the previous scene's images are the ones to drop.
constexpr u64 LastUseEvictionAge = 2;
/// Over the critical threshold with room to spare, only images unused this long go: at 2 frames
/// the collect took images the scene drew again (T-140: 18,189 created per 600 frames, ~6,000
/// before). Below the room floor, LastUseEvictionAge applies.
constexpr u64 CriticalCollectAge = 60;
/// Under the room floor, images go oldest first in passes of these ages, the block fill ordering
/// images only within a pass: ordering by fill alone took images drawn 3 frames ago before ones
/// unused for 5,000 (T-141: 65,493 images, 51,623 MiB for room; 39,677 created per 600 frames).
/// No pass goes under 60 frames: a 10-frame pass took 50,089 of 50,928 images, under 1 s old at
/// 12.9 FPS, which came straight back, GPU-written ones with stale guest memory (T-144: white
/// pop-ins, 7,985 created per 600 frames); a 2-frame pass did the same (T-143).
constexpr u64 RoomCollectAges[] = {CriticalCollectAge};
/// Spill collects also keep images used this recently, so the floor holds
/// at high frame rates too. At 2 s (about 34 frames at 17 FPS, under the 60-frame age) it kept
/// nothing, and the soft-room pass took 3,742 images about 3.5 s old that came straight back
/// (T-147: 5,740 remade within 10 s).
constexpr std::chrono::steady_clock::duration RecentUseTime = std::chrono::seconds{10};

[[nodiscard]] constexpr u64 EvictionAge(u64 mode_age, u64 min_age, u64 usage, u64 limit,
                                        bool out_of_memory) {
    const u64 age = (std::max)(mode_age, min_age);
    if (out_of_memory) {
        return age;
    }
    if (limit == 0 || usage >= limit) {
        return (std::max)(age, PressureEvictionAge);
    }
    return (std::max)(age, MinEvictionAge);
}

} // namespace VideoCommon
