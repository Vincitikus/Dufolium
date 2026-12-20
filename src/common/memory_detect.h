// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace Common {

/// This process's resident shared memory (RssShmem: the guest RAM's backing), 0 when unknown.
[[nodiscard]] u64 GetSharedResidentMemory();

struct MemoryInfo {
    u64 TotalPhysicalMemory{};
    u64 TotalSwapMemory{};
};

/**
 * Gets the memory info of the host system
 * @return Reference to a MemoryInfo struct with the physical and swap memory sizes in bytes
 */
[[nodiscard]] const MemoryInfo& GetMemInfo();

/// Commit the system can still hand out, in bytes: commit limit minus committed bytes.
/// No value where the host reports no such limit.
[[nodiscard]] std::optional<u64> GetSystemCommitRoom();

/// One read of /proc/meminfo: MemAvailable, MemFree, SwapTotal and SwapFree, in bytes.
struct HostRoomRead {
    u64 available{};
    u64 free{};
    u64 swap_total{};
    u64 swap_free{};
    bool has_available{};
    bool has_free{};
    bool has_swap{};
};
[[nodiscard]] HostRoomRead ReadHostRoom();

/// The percentage of swap under which the host's low-memory killer counts swap as low
/// (ro.lmk.swap_free_low_percentage on Android, 10 where unset or elsewhere). Read once.
struct SwapLowPercent {
    u64 percent{};
    bool from_property{};
};
[[nodiscard]] const SwapLowPercent& GetSwapLowPercent();

/// The zones' watermarks from /proc/zoneinfo, summed over all zones, in bytes. Read once per
/// process (the kernel sets them at boot). readable is false where the file can't be read or
/// names no watermark.
struct ZoneWatermarks {
    u64 min{};
    u64 low{};
    u64 high{};
    bool readable{};
};
[[nodiscard]] const ZoneWatermarks& GetZoneWatermarks();

/// Physical memory the host can hand out now without paging anything out (0 when unknown).
[[nodiscard]] u64 GetAvailablePhysicalMemory();

/// Whether the host is short of RAM: less than a quarter of it, and less than 4 GiB, free.
[[nodiscard]] constexpr bool IsLowOnMemory(u64 available, u64 total) {
    return available != 0 && available < (std::min<u64>)(total / 4, u64{4} << 30);
}

/// IsLowOnMemory for this host, read again at most once a second.
[[nodiscard]] bool IsHostLowOnMemory();

/// Free swap in bytes (SwapFree), and whether the host has swap at all. Linux only.
struct SwapState {
    u64 free{};
    u64 total{};
    bool present{};
};
[[nodiscard]] SwapState GetSwapState();

/// This process's GPU memory from the kgsl driver (/sys/class/kgsl/kgsl/proc/<pid>/kernel), in
/// bytes. No value where it can't be read.
[[nodiscard]] std::optional<u64> GetProcessKgslBytes();

/// Every file of this process's kgsl folder (/sys/class/kgsl/kgsl/proc/<pid>/) that holds a
/// number, as (name, value), in directory order. Empty where the folder can't be read.
[[nodiscard]] std::vector<std::pair<std::string, u64>> ReadProcessKgslCounters();

/// This process's mappings of the kgsl device (/dev/kgsl*), from /proc/self/maps: the total and
/// the sizes holding the most bytes, as (size, count), largest total first, at most `top`.
struct KgslMappingSizes {
    u64 count{};
    u64 bytes{};
    std::vector<std::pair<u64, u64>> sizes;
};
[[nodiscard]] KgslMappingSizes ReadKgslMappingSizes(size_t top);

} // namespace Common
