// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <sys/types.h>
#include <sys/sysinfo.h>

#include <dirent.h>
#include <unistd.h>
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif
#include <algorithm>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>

#include <atomic>
#include <chrono>
#include <cstdio>

#include "common/literals.h"
#include "common/memory_detect.h"

namespace Common {

// Detects the RAM and Swapfile sizes
static MemoryInfo Detect() {
    MemoryInfo mem_info{};

    struct sysinfo meminfo;
    sysinfo(&meminfo);
    mem_info.TotalPhysicalMemory = meminfo.totalram;
    mem_info.TotalSwapMemory = meminfo.totalswap;

    return mem_info;
}

const MemoryInfo& GetMemInfo() {
    static MemoryInfo mem_info = Detect();
    return mem_info;
}

std::optional<u64> GetSystemCommitRoom() {
    // Android overcommits and lmkd kills on available memory and pressure, not on free swap: the
    // room is MemAvailable alone. Counting half the free swap read 3,227 MiB of room with 873 MB
    // available, so no collect ran before the LOW_MEMORY kill (T-142).
    std::FILE* const file = std::fopen("/proc/meminfo", "r");
    if (file == nullptr) {
        return std::nullopt;
    }
    unsigned long long available_kib = 0;
    bool found = false;
    char line[128];
    while (!found && std::fgets(line, sizeof(line), file) != nullptr) {
        found = std::sscanf(line, "MemAvailable: %llu kB", &available_kib) == 1;
    }
    std::fclose(file);
    if (found) {
        return u64{available_kib} * 1024;
    }
    return std::nullopt;
}

HostRoomRead ReadHostRoom() {
    HostRoomRead read{};
    std::FILE* const file = std::fopen("/proc/meminfo", "r");
    if (file == nullptr) {
        return read;
    }
    char line[128];
    bool has_swap_total = false;
    while (!(read.has_available && read.has_free && read.has_swap) &&
           std::fgets(line, sizeof(line), file) != nullptr) {
        unsigned long long kib = 0;
        if (std::sscanf(line, "MemFree: %llu kB", &kib) == 1) {
            read.free = u64{kib} * 1024;
            read.has_free = true;
        } else if (std::sscanf(line, "MemAvailable: %llu kB", &kib) == 1) {
            read.available = u64{kib} * 1024;
            read.has_available = true;
        } else if (std::sscanf(line, "SwapTotal: %llu kB", &kib) == 1) {
            read.swap_total = u64{kib} * 1024;
            has_swap_total = true;
        } else if (std::sscanf(line, "SwapFree: %llu kB", &kib) == 1) {
            read.swap_free = u64{kib} * 1024;
            read.has_swap = has_swap_total;
        }
    }
    std::fclose(file);
    return read;
}

const SwapLowPercent& GetSwapLowPercent() {
    static const SwapLowPercent value = [] {
        SwapLowPercent result{10, false};
#ifdef __ANDROID__
        char text[PROP_VALUE_MAX] = {};
        if (__system_property_get("ro.lmk.swap_free_low_percentage", text) > 0) {
            char* end = nullptr;
            const unsigned long long percent = std::strtoull(text, &end, 10);
            if (end != text && percent <= 100) {
                result = {static_cast<u64>(percent), true};
            }
        }
#endif
        return result;
    }();
    return value;
}

const ZoneWatermarks& GetZoneWatermarks() {
    static const ZoneWatermarks marks = [] {
        ZoneWatermarks result{};
        std::FILE* const file = std::fopen("/proc/zoneinfo", "r");
        if (file == nullptr) {
            return result;
        }
        // Each zone has lines "min N", "low N" and "high N" in pages. The per-CPU lists further
        // down read "high: N" (with a colon), which these patterns do not match.
        unsigned long long min_pages = 0;
        unsigned long long low_pages = 0;
        unsigned long long high_pages = 0;
        bool found = false;
        char line[256];
        while (std::fgets(line, sizeof(line), file) != nullptr) {
            unsigned long long pages = 0;
            if (std::sscanf(line, " min %llu", &pages) == 1) {
                min_pages += pages;
                found = true;
            } else if (std::sscanf(line, " low %llu", &pages) == 1) {
                low_pages += pages;
                found = true;
            } else if (std::sscanf(line, " high %llu", &pages) == 1) {
                high_pages += pages;
                found = true;
            }
        }
        std::fclose(file);
        const long page_size = sysconf(_SC_PAGESIZE);
        const u64 page = page_size > 0 ? static_cast<u64>(page_size) : 4096;
        result.min = u64{min_pages} * page;
        result.low = u64{low_pages} * page;
        result.high = u64{high_pages} * page;
        result.readable = found;
        return result;
    }();
    return marks;
}

u64 GetAvailablePhysicalMemory() {
    // MemAvailable counts the page cache the kernel can drop, which sysinfo's freeram doesn't.
    std::FILE* const file = std::fopen("/proc/meminfo", "r");
    if (file == nullptr) {
        return 0;
    }
    u64 available_kib = 0;
    char line[128];
    while (std::fgets(line, sizeof(line), file) != nullptr) {
        unsigned long long value = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &value) == 1) {
            available_kib = value;
            break;
        }
    }
    std::fclose(file);
    return available_kib * 1024;
}

u64 GetSharedResidentMemory() {
    std::FILE* const file = std::fopen("/proc/self/status", "r");
    if (file == nullptr) {
        return 0;
    }
    unsigned long long shared_kib = 0;
    char line[128];
    while (std::fgets(line, sizeof(line), file) != nullptr) {
        if (std::sscanf(line, "RssShmem: %llu kB", &shared_kib) == 1) {
            break;
        }
    }
    std::fclose(file);
    return u64{shared_kib} * 1024;
}

bool IsHostLowOnMemory() {
    using Clock = std::chrono::steady_clock;
    static std::atomic<Clock::rep> checked_at{};
    static std::atomic<bool> low{};
    const Clock::rep now = Clock::now().time_since_epoch().count();
    const Clock::rep last = checked_at.load(std::memory_order_relaxed);
    if (last == 0 || now - last >= Clock::duration{std::chrono::seconds{1}}.count()) {
        checked_at.store(now, std::memory_order_relaxed);
        low.store(IsLowOnMemory(GetAvailablePhysicalMemory(), GetMemInfo().TotalPhysicalMemory),
                  std::memory_order_relaxed);
    }
    return low.load(std::memory_order_relaxed);
}

SwapState GetSwapState() {
    SwapState state{};
    std::FILE* const file = std::fopen("/proc/meminfo", "r");
    if (file == nullptr) {
        return state;
    }
    unsigned long long total_kib = 0;
    unsigned long long free_kib = 0;
    char line[128];
    while (std::fgets(line, sizeof(line), file) != nullptr) {
        if (std::sscanf(line, "SwapTotal: %llu kB", &total_kib) == 1) {
            continue;
        }
        if (std::sscanf(line, "SwapFree: %llu kB", &free_kib) == 1) {
            break;
        }
    }
    std::fclose(file);
    state.present = total_kib != 0;
    state.free = u64{free_kib} * 1024;
    state.total = u64{total_kib} * 1024;
    return state;
}

std::optional<u64> GetProcessKgslBytes() {
    char path[64];
    std::snprintf(path, sizeof(path), "/sys/class/kgsl/kgsl/proc/%d/kernel",
                  static_cast<int>(getpid()));
    std::FILE* const file = std::fopen(path, "r");
    if (file == nullptr) {
        return std::nullopt;
    }
    unsigned long long bytes = 0;
    const bool read = std::fscanf(file, "%llu", &bytes) == 1;
    std::fclose(file);
    if (read) {
        return u64{bytes};
    }
    return std::nullopt;
}

std::vector<std::pair<std::string, u64>> ReadProcessKgslCounters() {
    std::vector<std::pair<std::string, u64>> counters;
    char folder[64];
    std::snprintf(folder, sizeof(folder), "/sys/class/kgsl/kgsl/proc/%d",
                  static_cast<int>(getpid()));
    DIR* const dir = opendir(folder);
    if (dir == nullptr) {
        return counters;
    }
    while (const dirent* const entry = readdir(dir)) {
        if (entry->d_name[0] == '.' || counters.size() >= 32) {
            continue;
        }
        const std::string path = std::string{folder} + "/" + entry->d_name;
        std::FILE* const file = std::fopen(path.c_str(), "re");
        if (file == nullptr) {
            continue;
        }
        unsigned long long value = 0;
        if (std::fscanf(file, "%llu", &value) == 1) {
            counters.emplace_back(entry->d_name, u64{value});
        }
        std::fclose(file);
    }
    closedir(dir);
    return counters;
}

KgslMappingSizes ReadKgslMappingSizes(size_t top) {
    KgslMappingSizes result;
    std::FILE* const file = std::fopen("/proc/self/maps", "re");
    if (file == nullptr) {
        return result;
    }
    std::map<u64, u64> by_size;
    char line[512];
    while (std::fgets(line, sizeof(line), file) != nullptr) {
        if (std::strstr(line, "/dev/kgsl") == nullptr) {
            continue;
        }
        unsigned long long begin = 0;
        unsigned long long end = 0;
        if (std::sscanf(line, "%llx-%llx", &begin, &end) != 2 || end <= begin) {
            continue;
        }
        ++result.count;
        result.bytes += end - begin;
        ++by_size[end - begin];
    }
    std::fclose(file);
    result.sizes.assign(by_size.begin(), by_size.end());
    const auto heavier = [](const std::pair<u64, u64>& a, const std::pair<u64, u64>& b) {
        return a.first * a.second > b.first * b.second;
    };
    const size_t shown = (std::min)(top, result.sizes.size());
    std::partial_sort(result.sizes.begin(), result.sizes.begin() + shown, result.sizes.end(),
                      heavier);
    result.sizes.resize(shown);
    return result;
}

} // namespace Common
