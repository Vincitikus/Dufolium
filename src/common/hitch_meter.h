// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// DUFOLIUM_HITCH_METER=1 (log only, default off): what the threads did during a present that took
// over 100 ms.
// - "Hitch frame N ms": per thread name (the GPU threads, the Vulkan worker, the guest cores, the
//   pipeline workers; threads sharing a name are summed) the time on a CPU, the time runnable but
//   waiting for a CPU, the rest (blocked or asleep) and the major page faults, from
//   /proc/self/task/<tid>/schedstat and /stat; and what the pipeline path waited inside that
//   frame: the recorded-stage waits of first draws (also those that ran out), the fast links made
//   on the GPU thread, and the waits at the driver build gate that ended in it, by urgency.
// - "Recorded stage waits in 10 s": started, succeeded, ran out, and their time.
// Cost when on: at every present two small reads per followed thread on the presenting thread,
// and a walk of /proc/self/task every 300 presents. Off: one cached flag at each site.

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"

#if defined(__linux__)
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace Common::HitchMeter {

/// DUFOLIUM_TEST_HITCH_FAULT_METER=1 (log only, default off): turns the hitch meter on, and
/// adds to each hitch frame the time spent in named spans of our code, closed in that frame.
/// Lines stop after 400 hitch frames.
[[nodiscard]] inline bool SpansEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_HITCH_FAULT_METER");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(Common, "Hitch fault meter: {} (DUFOLIUM_TEST_HITCH_FAULT_METER)",
                 on ? "on, log only" : "off");
        return on;
    }();
    return enabled;
}
constexpr u64 SpansMaxHitches = 400;

[[nodiscard]] inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_HITCH_METER");
        const bool on = (value != nullptr && value[0] == '1') || SpansEnabled();
        LOG_INFO(Common, "Hitch frame meter: {}",
                 on ? "on (DUFOLIUM_HITCH_METER=1, log only)" : "off (default)");
        return on;
    }();
    return enabled;
}

struct Phase {
    std::atomic<u64> count{};
    std::atomic<u64> ns{};
    std::atomic<u64> longest_ns{};

    void Add(u64 time_ns) {
        count.fetch_add(1, std::memory_order_relaxed);
        ns.fetch_add(time_ns, std::memory_order_relaxed);
        u64 longest = longest_ns.load(std::memory_order_relaxed);
        while (time_ns > longest &&
               !longest_ns.compare_exchange_weak(longest, time_ns, std::memory_order_relaxed)) {
        }
    }

    void Reset() {
        count.store(0, std::memory_order_relaxed);
        ns.store(0, std::memory_order_relaxed);
        longest_ns.store(0, std::memory_order_relaxed);
    }
};

struct Phases {
    Phase stage_ok;      ///< recorded-stage waits that ended with a usable pipeline
    Phase stage_ran_out; ///< recorded-stage waits that ran out
    Phase inline_link;   ///< fast links made by the draw's own thread
    Phase pace_urgent;
    Phase pace_promoted;
    Phase pace_background;
};

/// DUFOLIUM_TEST_HITCH_FAULT_METER: where the time went. Spans may nest (a texture upload
/// requests staging) and run on any thread; each is added when it closes.
enum class Span : u8 {
    PipelineWait,  ///< BuiltPipeline: depth-only, scene-draw and budgeted waits for a build
    NewPipeline,   ///< A graphics pipeline made on the GPU thread (environments, translation)
    FenceWait,     ///< MasterSemaphore::Wait for a GPU tick
    Staging,       ///< StagingBufferPool::Request
    ImageCreate,   ///< A texture cache image created
    TextureUpload, ///< TextureCache::RefreshContents (staging, decode, copy)
    BufferUpload,  ///< BufferCache::UploadMemory
    Present,       ///< PresentManager::CopyToSwapchain
    Count,
};
inline constexpr const char* SpanNames[] = {
    "pipeline waits", "new pipelines", "fence waits",     "staging requests",
    "images created", "texture uploads", "buffer uploads", "presents",
};
static_assert(std::size(SpanNames) == static_cast<size_t>(Span::Count));

struct Followed {
    std::string name;
    int sched_fd{-1};
    int stat_fd{-1};
    bool seen{};
    bool sampled{};
    u64 run_ns{};
    u64 queue_ns{};
    u64 major_faults{};
    u64 kernel_ticks{};
    u64 block_io_ticks{};
};

struct State {
    Phases frame;  ///< since the last present
    Phases window; ///< since the last 10 s line
    Phase spans[static_cast<size_t>(Span::Count)]; ///< since the last present
    std::mutex mutex;
    std::unordered_map<int, Followed> threads;
    u64 presents{};
    bool unreadable_logged{};
    u64 hitches{};
    std::chrono::steady_clock::time_point window_begin{};
};

inline State& Get() {
    static State state;
    return state;
}

/// Times a span of our code when DUFOLIUM_TEST_HITCH_FAULT_METER is on.
class ScopedSpan {
public:
    explicit ScopedSpan(Span span_) noexcept : span{span_}, active{SpansEnabled()} {
        if (active) [[unlikely]] {
            begin = std::chrono::steady_clock::now();
        }
    }
    ~ScopedSpan() {
        if (active) [[unlikely]] {
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - begin)
                                .count();
            Get().spans[static_cast<size_t>(span)].Add(static_cast<u64>(ns));
        }
    }
    ScopedSpan(const ScopedSpan&) = delete;
    ScopedSpan& operator=(const ScopedSpan&) = delete;

private:
    Span span;
    bool active;
    std::chrono::steady_clock::time_point begin{};
};

/// A recorded pipeline's first draw waited `time_ns` for its stage library; `usable`: it linked.
inline void NoteStageWait(u64 time_ns, bool usable) {
    State& state = Get();
    (usable ? state.frame.stage_ok : state.frame.stage_ran_out).Add(time_ns);
    (usable ? state.window.stage_ok : state.window.stage_ran_out).Add(time_ns);
}

/// A draw linked its pipeline from libraries on its own thread.
inline void NoteInlineLink(u64 time_ns) {
    Get().frame.inline_link.Add(time_ns);
}

/// A build left the driver build gate after waiting `time_ns` for a slot.
inline void NotePacingWait(u64 time_ns, bool urgent, bool promoted) {
    Phases& frame = Get().frame;
    (promoted ? frame.pace_promoted : urgent ? frame.pace_urgent : frame.pace_background)
        .Add(time_ns);
}

#if defined(__linux__)

[[nodiscard]] inline bool IsFollowedName(const std::string& name) {
    // The kernel keeps 15 characters of a thread's name.
    return name.starts_with("GPU") || name.starts_with("VulkanWorker") ||
           name.starts_with("CPUCore_") || name.starts_with("VkPipeline");
}

/// Finds the followed threads; opens the files of new ones and closes those of ended ones.
inline void ScanThreads(State& state) {
    for (auto& [tid, thread] : state.threads) {
        thread.seen = false;
    }
    DIR* const dir = opendir("/proc/self/task");
    if (dir == nullptr) {
        return;
    }
    while (const dirent* const entry = readdir(dir)) {
        if (entry->d_name[0] < '0' || entry->d_name[0] > '9') {
            continue;
        }
        const int tid = std::atoi(entry->d_name);
        const auto known = state.threads.find(tid);
        char path[64];
        std::snprintf(path, sizeof(path), "/proc/self/task/%d/comm", tid);
        char name[32]{};
        const int comm_fd = open(path, O_RDONLY | O_CLOEXEC);
        if (comm_fd < 0) {
            continue;
        }
        const ssize_t length = read(comm_fd, name, sizeof(name) - 1);
        close(comm_fd);
        if (length <= 0) {
            continue;
        }
        std::string text{name, static_cast<size_t>(length)};
        while (!text.empty() && (text.back() == '\n' || text.back() == '\0')) {
            text.pop_back();
        }
        if (known != state.threads.end()) {
            // A thread starts with its maker's name and renames itself: the name is read again
            // at every scan, and a thread that left the followed names is dropped below.
            known->second.seen = IsFollowedName(text);
            known->second.name = std::move(text);
            continue;
        }
        if (!IsFollowedName(text)) {
            continue;
        }
        Followed thread{.name = std::move(text), .seen = true};
        std::snprintf(path, sizeof(path), "/proc/self/task/%d/schedstat", tid);
        thread.sched_fd = open(path, O_RDONLY | O_CLOEXEC);
        std::snprintf(path, sizeof(path), "/proc/self/task/%d/stat", tid);
        thread.stat_fd = open(path, O_RDONLY | O_CLOEXEC);
        state.threads.emplace(tid, std::move(thread));
    }
    closedir(dir);
    std::erase_if(state.threads, [](auto& entry) {
        Followed& thread = entry.second;
        if (thread.seen) {
            return false;
        }
        if (thread.sched_fd >= 0) {
            close(thread.sched_fd);
        }
        if (thread.stat_fd >= 0) {
            close(thread.stat_fd);
        }
        return true;
    });
}

struct Reading {
    bool valid{};
    u64 run_ns{};
    u64 queue_ns{};
    u64 major_faults{};
    u64 kernel_ticks{};   ///< stat field 15 (stime), clock ticks
    u64 block_io_ticks{}; ///< stat field 42 (delayacct_blkio_ticks), clock ticks
};

[[nodiscard]] inline Reading ReadThread(const Followed& thread) {
    Reading reading;
    char text[1024];
    if (thread.sched_fd < 0) {
        return reading;
    }
    ssize_t length = pread(thread.sched_fd, text, sizeof(text) - 1, 0);
    if (length <= 0) {
        return reading;
    }
    text[length] = '\0';
    unsigned long long run{}, queue{};
    if (std::sscanf(text, "%llu %llu", &run, &queue) != 2) {
        return reading;
    }
    reading.valid = true;
    reading.run_ns = run;
    reading.queue_ns = queue;
    if (thread.stat_fd < 0) {
        return reading;
    }
    length = pread(thread.stat_fd, text, sizeof(text) - 1, 0);
    if (length <= 0) {
        return reading;
    }
    text[length] = '\0';
    // The name may hold spaces and brackets: the fields are counted after the last ')'.
    // state ppid pgrp session tty_nr tpgid flags minflt cminflt majflt
    const char* const close_bracket = std::strrchr(text, ')');
    if (close_bracket == nullptr) {
        return reading;
    }
    // Fields after the name, from field 3 (state): majflt is field 12, stime 15 and
    // delayacct_blkio_ticks 42 (time waiting for block I/O, swap-in included, where the kernel
    // has delay accounting on; 0 otherwise).
    unsigned field = 3;
    for (const char* cursor = close_bracket + 1; *cursor != '\0'; ++field) {
        while (*cursor == ' ') {
            ++cursor;
        }
        if (*cursor == '\0') {
            break;
        }
        if (field == 12) {
            reading.major_faults = std::strtoull(cursor, nullptr, 10);
        } else if (field == 15) {
            reading.kernel_ticks = std::strtoull(cursor, nullptr, 10);
        } else if (field == 42) {
            reading.block_io_ticks = std::strtoull(cursor, nullptr, 10);
            break;
        }
        while (*cursor != ' ' && *cursor != '\0') {
            ++cursor;
        }
    }
    return reading;
}

#endif // __linux__

[[nodiscard]] inline std::string PhaseText(Phase& phase) {
    const u64 count = phase.count.exchange(0, std::memory_order_relaxed);
    const u64 ns = phase.ns.exchange(0, std::memory_order_relaxed);
    const u64 longest = phase.longest_ns.exchange(0, std::memory_order_relaxed);
    return fmt::format("{} ({:.1f} ms, longest {:.1f})", count, static_cast<double>(ns) / 1e6,
                       static_cast<double>(longest) / 1e6);
}

/// Called at each present with the time since the one before, on the presenting thread.
inline void OnPresent(u64 frame_us) {
    State& state = Get();
    std::unique_lock lock{state.mutex, std::try_to_lock};
    if (!lock.owns_lock()) {
        return;
    }
    bool hitch = frame_us > 100'000;
    struct Sum {
        u32 threads{};
        u64 run_ns{};
        u64 queue_ns{};
        u64 major_faults{};
        u64 kernel_ticks{};
        u64 block_io_ticks{};
    };
    std::map<std::string, Sum> sums;
    bool readable = false;
#if defined(__linux__)
    if (state.presents++ % 300 == 0) {
        ScanThreads(state);
    }
    for (auto& [tid, thread] : state.threads) {
        const Reading reading = ReadThread(thread);
        if (!reading.valid) {
            continue;
        }
        readable = true;
        if (hitch && thread.sampled) {
            Sum& sum = sums[thread.name];
            ++sum.threads;
            sum.run_ns += reading.run_ns - (std::min)(reading.run_ns, thread.run_ns);
            sum.queue_ns += reading.queue_ns - (std::min)(reading.queue_ns, thread.queue_ns);
            sum.major_faults +=
                reading.major_faults - (std::min)(reading.major_faults, thread.major_faults);
            sum.kernel_ticks +=
                reading.kernel_ticks - (std::min)(reading.kernel_ticks, thread.kernel_ticks);
            sum.block_io_ticks +=
                reading.block_io_ticks - (std::min)(reading.block_io_ticks, thread.block_io_ticks);
        }
        thread.sampled = true;
        thread.run_ns = reading.run_ns;
        thread.queue_ns = reading.queue_ns;
        thread.major_faults = reading.major_faults;
        thread.kernel_ticks = reading.kernel_ticks;
        thread.block_io_ticks = reading.block_io_ticks;
    }
#endif
    if (!readable && !state.unreadable_logged) {
        state.unreadable_logged = true;
        LOG_INFO(Common, "Hitch frame meter: no thread's schedstat could be read; hitch lines "
                         "carry the pipeline waits only");
    }
    // DUFOLIUM_TEST_HITCH_FAULT_METER: lines stop after 400 hitch frames.
    const bool spans = SpansEnabled();
    if (hitch && spans && state.hitches >= SpansMaxHitches) {
        hitch = false;
    }
    if (hitch) {
        const double frame_ms = static_cast<double>(frame_us) / 1e3;
#if defined(__linux__)
        const long ticks_per_second = sysconf(_SC_CLK_TCK);
        const double tick_ms = ticks_per_second > 0 ? 1000.0 / ticks_per_second : 10.0;
#else
        const double tick_ms = 10.0;
#endif
        // 1 on, 0 off, -1 not readable: the kernel fills stat field 42 only with delay
        // accounting on.
        static const int delay_accounting = [] {
            int value = -1;
#if defined(__linux__)
            const int fd = open("/proc/sys/kernel/task_delayacct", O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                char digit{};
                if (read(fd, &digit, 1) == 1 && (digit == '0' || digit == '1')) {
                    value = digit - '0';
                }
                close(fd);
            }
#endif
            LOG_INFO(Common, "Hitch frame meter: block I/O {}",
                     value == 0   ? "off: kernel delay accounting is off"
                     : value == 1 ? "times printed: kernel delay accounting is on"
                                  : "times printed as read: the kernel's delay accounting "
                                    "setting could not be read");
            return value;
        }();
        // logcat cuts a line near 1,024 bytes: one line for the waits, then the threads in lines
        // of under 900 characters, all carrying the hitch's number.
        const u64 number = ++state.hitches;
        std::vector<std::string> lines;
        std::string threads;
        for (const auto& [name, sum] : sums) {
            const double wall = frame_ms * sum.threads;
            const double run = static_cast<double>(sum.run_ns) / 1e6;
            const double queue = static_cast<double>(sum.queue_ns) / 1e6;
            std::string entry =
                fmt::format("{} x{}: on a CPU {:.1f} (kernel {:.0f}), waiting for a CPU {:.1f}, "
                            "blocked {:.1f}",
                            name, sum.threads, run,
                            static_cast<double>(sum.kernel_ticks) * tick_ms, queue,
                            (std::max)(wall - run - queue, 0.0));
            if (delay_accounting != 0) {
                entry += fmt::format(" (block I/O {:.0f})",
                                     static_cast<double>(sum.block_io_ticks) * tick_ms);
            }
            entry += fmt::format(" ms, {} major faults", sum.major_faults);
            if (!threads.empty() && threads.size() + entry.size() + 3 > 800) {
                lines.push_back(std::move(threads));
                threads.clear();
            }
            threads += threads.empty() ? "" : " | ";
            threads += entry;
        }
        if (!threads.empty()) {
            lines.push_back(std::move(threads));
        }
        Phases& frame = state.frame;
        const std::string stage_ok = PhaseText(frame.stage_ok);
        const std::string stage_ran_out = PhaseText(frame.stage_ran_out);
        const std::string inline_link = PhaseText(frame.inline_link);
        const std::string pace_urgent = PhaseText(frame.pace_urgent);
        const std::string pace_promoted = PhaseText(frame.pace_promoted);
        const std::string pace_background = PhaseText(frame.pace_background);
        LOG_INFO(Common,
                 "Hitch frame #{} {:.1f} ms; in it: recorded stage waits that linked {}, that ran "
                 "out {}; fast links on the draw's thread {}; build gate waits ended: urgent {}, "
                 "promoted {}, background {}; thread lines follow: {} (kernel time in steps of "
                 "{:.0f} ms)",
                 number, frame_ms, stage_ok, stage_ran_out, inline_link, pace_urgent,
                 pace_promoted, pace_background, lines.size(), tick_ms);
        for (size_t index = 0; index < lines.size(); ++index) {
            LOG_INFO(Common, "Hitch frame #{} threads {}/{}: {}", number, index + 1, lines.size(),
                     lines[index]);
        }
        if (spans) {
            std::string text;
            for (size_t index = 0; index < static_cast<size_t>(Span::Count); ++index) {
                text += fmt::format("{}{} {}", index != 0 ? "; " : "", SpanNames[index],
                                    PhaseText(state.spans[index]));
            }
            LOG_INFO(Common, "Hitch frame #{} spans closed in it (any thread){}: {}", number,
                     number == SpansMaxHitches ? ", last hitch logged" : "", text);
        }
    } else {
        for (Phase* const phase :
             {&state.frame.stage_ok, &state.frame.stage_ran_out, &state.frame.inline_link,
              &state.frame.pace_urgent, &state.frame.pace_promoted,
              &state.frame.pace_background}) {
            phase->Reset();
        }
        if (spans) {
            for (Phase& phase : state.spans) {
                phase.Reset();
            }
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (state.window_begin == std::chrono::steady_clock::time_point{}) {
        state.window_begin = now;
    } else if (now - state.window_begin >= std::chrono::seconds{10}) {
        const double seconds = std::chrono::duration<double>(now - state.window_begin).count();
        state.window_begin = now;
        const u64 ok = state.window.stage_ok.count.load(std::memory_order_relaxed);
        const u64 ran_out = state.window.stage_ran_out.count.load(std::memory_order_relaxed);
        if (ok + ran_out != 0) {
            const std::string ok_text = PhaseText(state.window.stage_ok);
            const std::string ran_out_text = PhaseText(state.window.stage_ran_out);
            LOG_INFO(Common,
                     "Recorded stage waits in {:.1f} s: {} started, linked {}, ran out {}",
                     seconds, ok + ran_out, ok_text, ran_out_text);
        }
    }
}

} // namespace Common::HitchMeter
