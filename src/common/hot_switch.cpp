// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/hot_switch.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

#include <sys/stat.h>

#include <fmt/format.h>

#include "common/logging.h"

namespace Common::HotSwitch {
namespace {

std::array<u8, static_cast<size_t>(Id::Count)> g_env{};

std::string_view Trim(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
        text.remove_prefix(1);
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\n' ||
                             text.back() == '\r')) {
        text.remove_suffix(1);
    }
    return text;
}

/// Uses since the last call with this snapshot (the counters only grow).
u64 TakeUses(std::array<u64, static_cast<size_t>(Id::Count)>& seen, size_t index) {
    const u64 total = g_uses[index].value.load(std::memory_order_relaxed);
    const u64 uses = total - seen[index];
    seen[index] = total;
    return uses;
}

void Apply(const std::array<int, static_cast<size_t>(Id::Count)>& from_file) {
    for (size_t index = 0; index < g_values.size(); ++index) {
        const u8 value = from_file[index] >= 0 ? static_cast<u8>(from_file[index]) : g_env[index];
        static std::array<u64, static_cast<size_t>(Id::Count)> flip_seen{};
        const u8 old = g_values[index].exchange(value, std::memory_order_relaxed);
        if (old != value) {
            LOG_INFO(Common, "Hot switch {}: {} -> {}{} (uses since last flip: {})", Names[index],
                     old, value, from_file[index] >= 0 ? "" : " (back to the environment)",
                     TakeUses(flip_seen, index));
        }
    }
}

void ReadFile(const std::string& path) {
    std::array<int, static_cast<size_t>(Id::Count)> from_file;
    from_file.fill(-1);
    if (FILE* file = std::fopen(path.c_str(), "r")) {
        char buffer[256];
        while (std::fgets(buffer, sizeof(buffer), file) != nullptr) {
            const std::string_view line = Trim(buffer);
            const size_t eq = line.find('=');
            if (line.empty() || line.front() == '#' || eq == std::string_view::npos) {
                continue;
            }
            const std::string_view key = Trim(line.substr(0, eq));
            const std::string_view value = Trim(line.substr(eq + 1));
            bool known = false;
            for (size_t index = 0; index < Names.size(); ++index) {
                if (key == Names[index]) {
                    from_file[index] = !value.empty() && value.front() == '1' ? 1 : 0;
                    known = true;
                }
            }
            if (!known) {
                LOG_WARNING(Common, "Hot switch {} refused: needs restart (not a hot switch)",
                            key);
            }
        }
        std::fclose(file);
    }
    Apply(from_file);
}

/// Every second while the file exists: each switch's value and its uses in that second.
void LogActive() {
    static std::array<u64, static_cast<size_t>(Id::Count)> seen{};
    std::string text;
    for (size_t index = 0; index < Names.size(); ++index) {
        text += fmt::format("{}{}={} ({} uses)", index == 0 ? "" : ",", Names[index],
                            g_values[index].load(std::memory_order_relaxed),
                            TakeUses(seen, index));
    }
    LOG_INFO(Common, "Hot switches active: {}", text);
}

void LogUses() {
    static std::array<u64, static_cast<size_t>(Id::Count)> seen{};
    std::string text;
    for (size_t index = 0; index < Names.size(); ++index) {
        text += fmt::format("{}{}={}", index == 0 ? "" : ", ", Names[index], TakeUses(seen, index));
    }
    LOG_INFO(Common, "Hot switch uses in 10 s: {}", text);
}

/// Re-reads the file on a change (with a path), logs the active values every second while the
/// file exists and the use counts every 10 s.
void Poll(std::string path, std::chrono::milliseconds interval) {
    using Clock = std::chrono::steady_clock;
    timespec last{};
    bool had_file = false;
    const auto start = Clock::now();
    auto next_active = start;
    auto next_uses = start + std::chrono::seconds{10};
    for (;;) {
        bool has_file = false;
        if (!path.empty()) {
            struct stat info {};
            has_file = ::stat(path.c_str(), &info) == 0;
            const bool changed = has_file != had_file ||
                                 (has_file && (info.st_mtim.tv_sec != last.tv_sec ||
                                               info.st_mtim.tv_nsec != last.tv_nsec));
            if (changed) {
                had_file = has_file;
                last = has_file ? info.st_mtim : timespec{};
                ReadFile(path);
            }
        }
        const auto now = Clock::now();
        if (has_file && now >= next_active) {
            LogActive();
            next_active = now + std::chrono::seconds{1};
        }
        if (now >= next_uses) {
            LogUses();
            next_uses = now + std::chrono::seconds{10};
        }
        const auto wake = has_file ? std::min(now + interval, next_active) : now + interval;
        std::this_thread::sleep_for(std::min(wake, next_uses) - now);
    }
}

} // Anonymous namespace

void NoteFrame() {
    static const bool on = [] {
        const char* const path = std::getenv("DUFOLIUM_HOT_FILE");
        return path != nullptr && path[0] != '\0';
    }();
    if (!on) {
        return;
    }
    using Clock = std::chrono::steady_clock;
    static Clock::time_point last{};
    static Clock::time_point window{};
    static double total_ms{};
    static double max_ms{};
    static u32 frames{};
    const auto now = Clock::now();
    if (last == Clock::time_point{}) {
        last = now;
        window = now;
        return;
    }
    const double ms = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
    total_ms += ms;
    max_ms = std::max(max_ms, ms);
    ++frames;
    if (now - window < std::chrono::milliseconds{250}) {
        return;
    }
    u32 mask = 0;
    for (size_t index = 0; index < g_values.size(); ++index) {
        mask |= g_values[index].load(std::memory_order_relaxed) != 0 ? 1U << index : 0U;
    }
    LOG_INFO(Common, "Frame times in 250 ms: {} frames, average {:.2f} ms, max {:.2f} ms, "
                     "hot switches 0x{:x}",
             frames, total_ms / frames, max_ms, mask);
    total_ms = 0;
    max_ms = 0;
    frames = 0;
    window = now;
}

void Init() {
    static std::once_flag once;
    std::call_once(once, [] {
        bool any_on = false;
        for (size_t index = 0; index < Names.size(); ++index) {
            const char* const value = std::getenv(Names[index]);
            // On by default (KEY=0 turns it off): LazyWorkerWake, ThreadIdNoTls and
            // FastDrawParamTable. A default does not start the poll thread.
            const bool default_on = index == static_cast<size_t>(Id::LazyWorkerWake) ||
                                    index == static_cast<size_t>(Id::ThreadIdNoTls) ||
                                    index == static_cast<size_t>(Id::FastDrawParamTable);
            g_env[index] = value != nullptr ? (value[0] == '1' ? 1 : 0) : (default_on ? 1 : 0);
            g_values[index].store(g_env[index], std::memory_order_relaxed);
            any_on |= value != nullptr && value[0] == '1';
        }
        g_ready.store(true, std::memory_order_release);
        const char* const path = std::getenv("DUFOLIUM_HOT_FILE");
        const bool hot_file = path != nullptr && path[0] != '\0';
        if (!hot_file && !any_on) {
            return; // users: no thread, no file
        }
        long interval_ms = 1000;
        if (const char* const poll = std::getenv("DUFOLIUM_HOT_POLL_MS"); poll != nullptr) {
            interval_ms = std::clamp(std::strtol(poll, nullptr, 10), 100L, 60000L);
        }
        if (hot_file) {
            LOG_INFO(Common, "Hot switches: {} re-read every {} ms", path, interval_ms);
        }
        std::thread(Poll, std::string{hot_file ? path : ""},
                    std::chrono::milliseconds{interval_ms})
            .detach();
    });
}

} // namespace Common::HotSwitch
