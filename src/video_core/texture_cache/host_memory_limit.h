// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <optional>
#include <type_traits>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/title_defaults.h"

namespace VideoCommon {

// T-133: 19 minutes of play with under 1.3 GB available and the swap full, then an allocation in
// a GPU submit failed at 12 GB (pss). The cache holds 2.6 GB there; a frame needs far less.
constexpr u64 HostCommitReserve = u64{3} << 29;
constexpr u64 MinHostCriticalMemory = u64{3} << 29;
// T-136: a scene load took the images from 0.3 to 3.5 GB in 37 s, all younger than the pressure
// floor, and Android killed the process with 87 MB available. Under this room the collector
// deletes as if an allocation had failed. T-139: a load took kgsl up 2.4 GB in 6 s, so 512 MiB
// was about one second of it.
constexpr u64 HostEmergencyRoom = u64{3} << 29;
/// The room line in use: HostEmergencyRoom, or DUFOLIUM_TEST_HOST_ROOM_MIB=<n> (a test; resolved
/// at each game start, env else the title's default, and echoed there). The load detector and the
/// room-drop sweep are unchanged by it.
[[nodiscard]] inline u64 HostRoomLine() {
    const std::optional<u64>& mib = Common::TitleDefaults::Get().host_room_mib;
    return mib ? *mib << 20 : HostEmergencyRoom;
}
static_assert(HostEmergencyRoom >> 20 == 1536, "title_defaults.cpp echoes 1536 as the default");

/// DUFOLIUM_FREE_ROOM_PERIODIC=1 (default off): the periodic low-room rules also read free memory
/// under HostFreeFloor() as low room (HostRoom). Off, they read MemAvailable as before; the check
/// before a large allocation (HostFreeLowFor) is on with the floor either way. In today's 1 s
/// samples of normal play the periodic floor read low in 18.3% of them where MemAvailable did
/// not, and each such read puts the texture cache's collector in its host-emergency mode.
[[nodiscard]] inline bool FreeRoomPeriodic() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_FREE_ROOM_PERIODIC");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

/// The free-memory floor, in bytes (0: the rule is off). MemAvailable counts file pages the kernel
/// may not give back in time: a process was killed at the kernel's min watermark with 14 MiB free
/// while MemAvailable read 1,135 MiB and the inactive file pages (986 MiB) did not shrink. So free
/// memory (MemFree, no file pages counted) under this floor is low room as well. The floor is the
/// zones' high watermarks (/proc/zoneinfo, set at boot; under them the kernel is already
/// reclaiming) plus a headroom, 256 MiB unless DUFOLIUM_FREE_ROOM_HEADROOM_MIB=<n>. Where the
/// watermarks can't be read the floor is the headroom alone. DUFOLIUM_FREE_ROOM_FLOOR=0: off.
/// Read once.
/// The floor acts only while MemAvailable is under twice the room line (FreeFloorApplies): a host
/// whose RAM is full of file cache it can drop sits near its watermarks all the time with plenty
/// available, and must not read as low.
[[nodiscard]] inline u64 HostFreeFloor() {
    static const u64 floor = [] {
        const char* const off_value = std::getenv("DUFOLIUM_FREE_ROOM_FLOOR");
        const bool on = off_value == nullptr || off_value[0] != '0';
        const char* const headroom_value = std::getenv("DUFOLIUM_FREE_ROOM_HEADROOM_MIB");
        const bool headroom_set = headroom_value != nullptr && headroom_value[0] != '\0';
        const u64 headroom_mib = headroom_set ? std::strtoull(headroom_value, nullptr, 10) : 256;
        const Common::ZoneWatermarks& marks = Common::GetZoneWatermarks();
        const u64 value = on ? marks.high + (headroom_mib << 20) : 0;
        const Common::SwapLowPercent& swap_low = Common::GetSwapLowPercent();
        const Common::HostRoomRead now = Common::ReadHostRoom();
        LOG_INFO(HW_GPU,
                 "Free-memory floor swap widening: {}; while SwapFree is under {}% of SwapTotal "
                 "({}) = {} MiB of {} MiB, the floor before a large allocation is 256 MiB higher "
                 "and applies whatever MemAvailable reads (swap alone never reads low; the "
                 "periodic rule keeps the plain floor); SwapFree now {} MiB",
                 on ? "on" : "off (DUFOLIUM_FREE_ROOM_FLOOR=0)", swap_low.percent,
                 swap_low.from_property ? "ro.lmk.swap_free_low_percentage" : "default 10",
                 (now.swap_total / 100 * swap_low.percent) >> 20, now.swap_total >> 20,
                 now.swap_free >> 20);
        LOG_INFO(HW_GPU,
                 "Free-memory floor: {} ({} MiB = zone high watermarks {} MiB + headroom {} MiB{}; "
                 "zone watermarks {}: min {} MiB, low {} MiB, high {} MiB; acts while MemAvailable "
                 "is under twice the room line; before allocations of 16 MiB or more; the periodic "
                 "rules {})",
                 on ? (off_value == nullptr ? "on (default; DUFOLIUM_FREE_ROOM_FLOOR=0 turns it "
                                              "off)"
                                            : "on (DUFOLIUM_FREE_ROOM_FLOOR)")
                    : "off (DUFOLIUM_FREE_ROOM_FLOOR=0)",
                 value >> 20, marks.high >> 20, headroom_mib,
                 headroom_set ? ", DUFOLIUM_FREE_ROOM_HEADROOM_MIB" : "",
                 marks.readable ? "read from /proc/zoneinfo" : "could not be read",
                 marks.min >> 20, marks.low >> 20, marks.high >> 20,
                 FreeRoomPeriodic() ? "too (DUFOLIUM_FREE_ROOM_PERIODIC=1)"
                                    : "read MemAvailable only (default; "
                                      "DUFOLIUM_FREE_ROOM_PERIODIC=1 adds the floor)");
        return value;
    }();
    return floor;
}

/// Whether the floor applies to this read: on, MemFree read, MemAvailable under twice the line.
[[nodiscard]] inline bool FreeFloorApplies(const Common::HostRoomRead& read) {
    return HostFreeFloor() != 0 && read.has_free && read.has_available &&
           read.available / 2 < HostRoomLine();
}

/// The host's swap-low line (the low-memory killer kills the foreground app under it once the min
/// watermark is breached): SwapTotal times ro.lmk.swap_free_low_percentage (10 where unset).
/// 0 without swap.
[[nodiscard]] inline u64 SwapLowLine(const Common::HostRoomRead& read) {
    if (!read.has_swap || read.swap_total == 0) {
        return 0;
    }
    return read.swap_total / 100 * Common::GetSwapLowPercent().percent;
}

/// Whether SwapFree is under the swap-low line. A process was killed at 18:52 with 414 MiB free
/// and swap 325 MiB under that line ("min watermark is breached and swap is low"). Swap free does
/// not rise when memory is freed, so swap alone never reads low: under the line the floor is
/// 256 MiB higher and applies whatever MemAvailable reads (EffectiveFloor).
[[nodiscard]] inline bool SwapUnderLine(const Common::HostRoomRead& read) {
    const u64 line = SwapLowLine(read);
    return line != 0 && read.swap_free < line;
}

/// The floor a large allocation is checked against (0: the rule does not apply to this read):
/// HostFreeFloor() while MemAvailable is under twice the room line, HostFreeFloor() + 256 MiB
/// whenever swap is under its line. The periodic rule (HostRoom) uses the plain floor.
[[nodiscard]] inline u64 EffectiveFloor(const Common::HostRoomRead& read) {
    const u64 floor = HostFreeFloor();
    if (floor == 0 || !read.has_free) {
        return 0;
    }
    if (SwapUnderLine(read)) {
        return floor + (u64{256} << 20);
    }
    return FreeFloorApplies(read) ? floor : 0;
}

/// Counts a read that found free memory under the floor or swap near the swap-low line, and
/// says so at most once a second. what: the rule that read it.
inline void NoteFreeUnderFloor(const char* what, const Common::HostRoomRead& read, u64 wanted,
                               u64 floor_used) {
    const u64 free = read.free;
    const u64 available = read.available;
    using Clock = std::chrono::steady_clock;
    static std::atomic<u64> reads{};
    static std::atomic<Clock::rep> logged_at{};
    const u64 count = reads.fetch_add(1, std::memory_order_relaxed) + 1;
    const Clock::rep now = Clock::now().time_since_epoch().count();
    Clock::rep last = logged_at.load(std::memory_order_relaxed);
    if (last != 0 && now - last < Clock::duration{std::chrono::seconds{1}}.count()) {
        return;
    }
    if (!logged_at.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
        return;
    }
    LOG_INFO(HW_GPU,
             "Free memory under the floor ({}): {} MiB free, floor {} MiB{}, {} MiB asked for, {} "
             "MiB available (room line {} MiB), swap free {} MiB (swap-low line {} MiB); read {} "
             "of this run",
             what, free >> 20, floor_used >> 20,
             floor_used > HostFreeFloor() ? " (raised 256 MiB: swap under its line)" : "",
             wanted >> 20,
             available >> 20, HostRoomLine() >> 20, read.swap_free >> 20,
             SwapLowLine(read) >> 20, count);
}

/// One read for the periodic rules: room, as HostRoom() returns it, and MemAvailable itself
/// (no value where MemAvailable can't be read).
struct HostRoomReads {
    std::optional<u64> room;
    std::optional<u64> available;
};

/// The room the low-room rules compare with HostRoomLine(): MemAvailable, and with
/// DUFOLIUM_FREE_ROOM_PERIODIC=1 just under the room line while free memory is under
/// HostFreeFloor() (low, not deeper than MemAvailable says). Rules that compare one read with
/// the last (a fall in room) use available, which the floor never clamps.
[[nodiscard]] inline HostRoomReads ReadHostRoomForRules() {
    const Common::HostRoomRead read = Common::ReadHostRoom();
    if (!read.has_available) {
        return {};
    }
    // The plain floor with its MemAvailable gate; the swap lift is for large allocations only.
    if (!FreeRoomPeriodic() || !FreeFloorApplies(read) || read.free >= HostFreeFloor()) {
        return {read.available, read.available};
    }
    NoteFreeUnderFloor("periodic rule", read, 0, HostFreeFloor());
    // FreeFloorApplies: the line is not 0 here.
    return {(std::min)(read.available, HostRoomLine() - 1), read.available};
}

/// ReadHostRoomForRules().room. Inside TextureCache call it as VideoCommon::HostRoom(): the
/// cache has a member HostRoom() of its own.
[[nodiscard]] inline std::optional<u64> HostRoom() {
    return ReadHostRoomForRules().room;
}

/// Device allocations of this size or more read free memory before they are made.
constexpr u64 LargeAllocationBytes = u64{16} << 20;

/// What a read before a large allocation found (HostFreeLowFor).
struct LargeAllocationRead {
    u64 free{};
    /// Free memory is under the zones' min watermarks summed, or would fall under them with this
    /// allocation (min 0 where the watermarks can't be read). The rate limit does not apply.
    bool urgent{};
};

/// Whether a device allocation of bytes would take free memory under HostFreeFloor() (while
/// MemAvailable is under twice the room line; with swap under its line, under the floor plus
/// 256 MiB whatever MemAvailable reads). Reads /proc/meminfo now (no 250 ms limit) for
/// allocations of LargeAllocationBytes or more; false without a read for smaller ones and with
/// the floor off.
[[nodiscard]] inline bool HostFreeLowFor(u64 bytes, LargeAllocationRead* out = nullptr) {
    if (bytes < LargeAllocationBytes) {
        return false;
    }
    const u64 floor = HostFreeFloor();
    if (floor == 0) {
        return false;
    }
    const Common::HostRoomRead read = Common::ReadHostRoom();
    const u64 effective = EffectiveFloor(read);
    if (effective == 0 || (read.free >= effective && read.free - effective >= bytes)) {
        return false;
    }
    if (out != nullptr) {
        const u64 min = Common::GetZoneWatermarks().min;
        out->free = read.free;
        out->urgent = read.free < min || read.free - min < bytes;
    }
    NoteFreeUnderFloor("before a large allocation", read, bytes, effective);
    return true;
}
static_assert(std::is_same_v<decltype(HostRoom()), std::optional<u64>>);

[[nodiscard]] constexpr u64 HostCriticalMemory(u64 device_usage, u64 commit_room) {
    const u64 limit = commit_room > (std::numeric_limits<u64>::max)() - device_usage
                          ? (std::numeric_limits<u64>::max)()
                          : device_usage + commit_room;
    return (std::max)(limit - (std::min)(limit, HostCommitReserve), MinHostCriticalMemory);
}

} // namespace VideoCommon
