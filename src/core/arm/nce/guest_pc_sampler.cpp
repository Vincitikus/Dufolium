// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <signal.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>

#include <fmt/format.h>

#include "common/hang_report.h"
#include "common/logging.h"
#include "common/signal_chain.h"
#include "core/arm/nce/guest_pc_sampler.h"
#include "core/core.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_readable_event.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/service/kernel_helpers.h"
#include "core/memory.h"
#include "video_core/engines/puller.h"
#include "video_core/gpu_split.h"
#include "video_core/host1x/host1x.h"

namespace Core::GuestPcSampler {
namespace {

constexpr size_t RingSize = 4096; // samples per core between two drains
constexpr u64 BinShift = 8;       // 256-byte ranges
constexpr u64 MainSpan = 0x10000000; // main's text is well inside 256 MiB

struct Ring {
    std::atomic<u64> head{};
    std::array<std::atomic<u64>, RingSize * 2> data{}; ///< PC, LR pairs
};

std::array<Ring, MaxCores> g_rings;

/// A hang report's register snapshot of one core: pc, lr, sp, x0-x30.
struct Snapshot {
    std::atomic<bool> wanted{};
    std::atomic<bool> taken{};
    std::array<std::atomic<u64>, 34> regs{};
};
std::array<Snapshot, MaxCores> g_snapshots;
std::array<std::atomic<pid_t>, MaxCores> g_threads{};
int g_signal = -1;

/// The sampler's and the hang report's threads run from a game's first core to Stop(), which the
/// system's shutdown calls before it takes anything apart: both read the system's parts.
std::mutex g_watch_mutex;
std::condition_variable g_watch_cv;
bool g_watch_running{}; ///< guarded by g_watch_mutex, as the three below
bool g_watch_stop{};
std::thread g_sampler_thread;
std::thread g_watcher_thread;
std::thread g_storm_thread;

/// Sleeps for `time`; true when Stop() asked the threads to end.
template <typename Duration>
bool WaitStop(Duration time) {
    std::unique_lock lock{g_watch_mutex};
    return g_watch_cv.wait_for(lock, time, [] { return g_watch_stop; });
}

u32 PeriodMs() {
    static const u32 period = [] {
        const char* const text = std::getenv("DUFOLIUM_GUEST_PC_SAMPLE");
        if (text == nullptr) {
            return 0U;
        }
        const unsigned long value = std::strtoul(text, nullptr, 10);
        return static_cast<u32>(std::clamp(value, 0UL, 1000UL));
    }();
    return period;
}

// Runs on the core's signal stack, often with the guest's TPIDR_EL0: no TLS, no locks, no calls
// into libc, only atomics on globals.
__attribute__((no_stack_protector)) void SampleHandler(int, siginfo_t* info, void* raw_context) {
    const int core = info->si_value.sival_int;
    if (core < 0 || static_cast<size_t>(core) >= MaxCores) {
        return;
    }
    const auto* context = static_cast<const ucontext_t*>(raw_context);
    Snapshot& snapshot = g_snapshots[static_cast<size_t>(core)];
    if (snapshot.wanted.load(std::memory_order_acquire)) {
#if defined(__aarch64__)
        snapshot.regs[0].store(context->uc_mcontext.pc, std::memory_order_relaxed);
        snapshot.regs[1].store(context->uc_mcontext.regs[30], std::memory_order_relaxed);
        snapshot.regs[2].store(context->uc_mcontext.sp, std::memory_order_relaxed);
        for (size_t reg = 0; reg < 31; ++reg) {
            snapshot.regs[3 + reg].store(context->uc_mcontext.regs[reg], std::memory_order_relaxed);
        }
#endif
        snapshot.wanted.store(false, std::memory_order_relaxed);
        snapshot.taken.store(true, std::memory_order_release);
        return;
    }
    Ring& ring = g_rings[static_cast<size_t>(core)];
    const u64 slot = ring.head.fetch_add(1, std::memory_order_relaxed) % RingSize;
#if defined(__aarch64__)
    ring.data[slot * 2].store(context->uc_mcontext.pc, std::memory_order_relaxed);
    ring.data[slot * 2 + 1].store(context->uc_mcontext.regs[30], std::memory_order_relaxed);
#else
    (void)context; // NCE is arm64 only
#endif
}

std::string Top(const std::unordered_map<u64, u32>& bins, size_t count, u64 total,
                bool ranges) {
    std::vector<std::pair<u64, u32>> sorted(bins.begin(), bins.end());
    std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.second > b.second; });
    std::string text;
    for (size_t i = 0; i < std::min(count, sorted.size()); ++i) {
        const u64 offset = ranges ? sorted[i].first << BinShift : sorted[i].first;
        text += fmt::format("{}main+{:#x} {:.0f}%", text.empty() ? "" : ", ", offset,
                            100.0 * sorted[i].second / static_cast<double>(std::max<u64>(total, 1)));
    }
    return text.empty() ? "none" : text;
}

void Run(Core::System& system, u32 period_ms) {
    const pid_t pid = getpid();
    u64 main_base = 0;
    std::array<u64, MaxCores> read{};
    std::array<u64, MaxCores> ticks{};
    std::array<u64, MaxCores> guest_ticks{};
    auto window_start = std::chrono::steady_clock::now();
    for (;;) {
        if (WaitStop(std::chrono::milliseconds{period_ms})) {
            return;
        }
        for (size_t core = 0; core < MaxCores; ++core) {
            const pid_t thread = g_threads[core].load(std::memory_order_relaxed);
            if (thread <= 0) {
                continue;
            }
            ++ticks[core];
            if (!g_in_guest[core].load(std::memory_order_relaxed)) {
                continue;
            }
            ++guest_ticks[core];
            siginfo_t info{};
            info.si_signo = g_signal;
            info.si_code = SI_QUEUE;
            info.si_pid = pid;
            info.si_uid = getuid();
            info.si_value.sival_int = static_cast<int>(core);
            syscall(SYS_rt_tgsigqueueinfo, pid, thread, g_signal, &info);
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - window_start < std::chrono::seconds{1}) {
            continue;
        }
        window_start = now;
        if (main_base == 0) {
            if (const auto* process = system.ApplicationProcess(); process != nullptr) {
                main_base = GetInteger(process->GetEntryPoint()) + 0x20000;
            }
        }
        for (size_t core = 0; core < MaxCores; ++core) {
            Ring& ring = g_rings[core];
            const u64 head = ring.head.load(std::memory_order_acquire);
            const u64 first = std::max(read[core], head > RingSize ? head - RingSize : 0);
            read[core] = head;
            const u64 total_ticks = std::exchange(ticks[core], 0);
            const u64 in_guest = std::exchange(guest_ticks[core], 0);
            if (total_ticks == 0 || in_guest * 5 < total_ticks || main_base == 0) {
                continue; // under 20% in guest code: not a busy core
            }
            std::unordered_map<u64, u32> pcs;
            std::unordered_map<u64, u32> callers;
            u64 samples = 0;
            u64 outside = 0;
            for (u64 index = first; index < head; ++index) {
                const u64 slot = index % RingSize;
                const u64 pc = ring.data[slot * 2].load(std::memory_order_relaxed);
                const u64 lr = ring.data[slot * 2 + 1].load(std::memory_order_relaxed);
                ++samples;
                if (pc - main_base >= MainSpan) {
                    ++outside; // the patch area, other modules or host code
                    continue;
                }
                ++pcs[(pc - main_base) >> BinShift];
                if (lr - main_base < MainSpan) {
                    ++callers[lr - main_base];
                }
            }
            LOG_INFO(Core_ARM,
                     "Guest PC core {} (DUFOLIUM_GUEST_PC_SAMPLE={}): {}% of {} ticks in guest "
                     "code, {} samples, {} outside main; hottest: {}; callers: {}",
                     core, period_ms, in_guest * 100 / total_ticks, total_ticks, samples, outside,
                     Top(pcs, 10, samples, true), Top(callers, 5, samples, false));
        }
    }
}

u32 HangSeconds() {
    static const u32 seconds = [] {
        const char* const text = std::getenv("DUFOLIUM_HANG_REPORT");
        if (text == nullptr) {
            return 0U;
        }
        return static_cast<u32>(std::clamp(std::strtoul(text, nullptr, 10), 0UL, 3600UL));
    }();
    return seconds;
}

void SendSignal(size_t core) {
    const pid_t thread = g_threads[core].load(std::memory_order_relaxed);
    siginfo_t info{};
    info.si_signo = g_signal;
    info.si_code = SI_QUEUE;
    info.si_pid = getpid();
    info.si_uid = getuid();
    info.si_value.sival_int = static_cast<int>(core);
    syscall(SYS_rt_tgsigqueueinfo, getpid(), thread, g_signal, &info);
}

/// An address as <text base>+<offset> when it is in executable memory (the base of that code
/// block: a module's text, which the loader's module lines name), else as is.
std::string Where(Core::System& system, u64 address) {
    auto* const process = system.ApplicationProcess();
    if (process != nullptr) {
        Kernel::KMemoryInfo info{};
        Kernel::Svc::PageInfo page_info{};
        if (R_SUCCEEDED(process->GetPageTable().QueryInfo(&info, &page_info, address)) &&
            (info.m_permission & Kernel::KMemoryPermission::UserExecute) !=
                Kernel::KMemoryPermission::None) {
            return fmt::format("text@{:#x}+{:#x}", info.m_address, address - info.m_address);
        }
    }
    return fmt::format("{:#x}", address);
}

void LogSnapshot(Core::System& system, size_t core, u32 round) {
    Snapshot& snapshot = g_snapshots[core];
    snapshot.taken.store(false, std::memory_order_relaxed);
    snapshot.wanted.store(true, std::memory_order_release);
    SendSignal(core);
    for (int wait = 0; wait < 50 && !snapshot.taken.load(std::memory_order_acquire); ++wait) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    if (!snapshot.taken.load(std::memory_order_acquire)) {
        snapshot.wanted.store(false, std::memory_order_relaxed);
        LOG_WARNING(Core_ARM, "Hang report core {} snapshot {}: no answer (left guest code)", core,
                    round);
        return;
    }
    std::array<u64, 34> regs{};
    for (size_t index = 0; index < regs.size(); ++index) {
        regs[index] = snapshot.regs[index].load(std::memory_order_relaxed);
    }
    const auto where = [&system](u64 address) { return Where(system, address); };
    auto& memory = system.ApplicationMemory();
    // Data words only: a register pointing into executable memory (a module's text, lr) is never
    // read, so no code bytes are logged. Unknown counts as executable.
    const auto executable = [&system](u64 address) {
        const auto* process = system.ApplicationProcess();
        if (process == nullptr) {
            return true;
        }
        Kernel::KMemoryInfo info{};
        Kernel::Svc::PageInfo page_info{};
        if (R_FAILED(process->GetPageTable().QueryInfo(&info, &page_info, address))) {
            return true;
        }
        return (info.m_permission & Kernel::KMemoryPermission::UserExecute) !=
               Kernel::KMemoryPermission::None;
    };
    std::string registers;
    for (size_t reg = 0; reg < 31; ++reg) {
        const u64 value = regs[3 + reg];
        registers += fmt::format("{}x{}={:#x}", reg == 0 ? "" : " ", reg, value);
        if (value != 0 && memory.IsValidVirtualAddressRange(value, 8) && !executable(value)) {
            registers += fmt::format("[{:#x}]", memory.Read64(value));
        }
    }
    const u64 pc = regs[0];
    LOG_WARNING(Core_ARM,
                "Hang report core {} snapshot {}: pc {} lr {} sp {:#x}; {}", core, round,
                where(pc), where(regs[1]), regs[2], registers);
}

/// The application's guest threads: state, wait reason, priority, core, the address a condition
/// variable or arbitration wait is on, and the saved pc/lr (current only for threads not running).
/// Read without the kernel's lock: a report runs while nothing makes progress.
void LogThreads(Core::System& system) {
    auto* const process = system.ApplicationProcess();
    if (process == nullptr) {
        return;
    }
    const auto where = [&system](u64 address) { return Where(system, address); };
    constexpr std::array<const char*, 7> reasons{"none",       "sleep",    "ipc",
                                                 "sync",       "condvar",  "arbitration",
                                                 "suspended"};
    std::string text;
    size_t count = 0;
    // Android's log cuts a line at about 4 KiB: the list goes out in parts under 3000 bytes.
    constexpr size_t MaxLineBytes = 3000;
    u32 part = 0;
    for (const Kernel::KThread& thread : process->GetThreadList()) {
        if (++count > 64) {
            text += "; ...";
            break;
        }
        if (text.size() >= MaxLineBytes) {
            LOG_WARNING(Core_ARM, "Hang report threads (part {}): {}", ++part, text);
            text.clear();
        }
        const auto state = static_cast<u32>(thread.GetState()) &
                           static_cast<u32>(Kernel::ThreadState::Mask);
        const auto reason = static_cast<u32>(thread.GetWaitReasonForDebugging());
        const auto& context = thread.GetContext();
        text += fmt::format("{}t{} {}{} {} prio {} core {}", text.empty() ? "" : "; ",
                            thread.GetThreadId(),
                            state == 1 ? "waiting" : state == 2 ? "runnable" : "other",
                            thread.IsSuspended() ? " suspended" : "",
                            reason < reasons.size() ? reasons[reason] : "?", thread.GetPriority(),
                            thread.GetActiveCore());
        if (reason == 4 || reason == 5) {
            text += fmt::format(" on {:#x}", GetInteger(thread.GetAddressKey()));
        }
        text += fmt::format(" pc {} lr {}", where(context.pc), where(context.lr));
    }
    if (part != 0) {
        LOG_WARNING(Core_ARM, "Hang report threads (part {}, the last): {}", ++part, text);
    } else {
        LOG_WARNING(Core_ARM, "Hang report threads: {}", text.empty() ? "none" : text);
    }
}

/// A host thread's name by its kernel id ("gone" once the thread has ended).
std::string HostThreadName(u32 thread_id) {
    if (thread_id == 0) {
        return "unknown";
    }
    std::ifstream file{fmt::format("/proc/self/task/{}/comm", thread_id)};
    std::string name;
    if (!file || !std::getline(file, name) || name.empty()) {
        return fmt::format("{} (gone)", thread_id);
    }
    return fmt::format("{} '{}'", thread_id, name);
}

/// The waits open for 2 s or longer (Common::HangReport's records, written at each wait's start):
/// one line per guest thread with its handles, each object's kind, the name a service gave an
/// event, when and by which host thread that event was last signalled, and for a service call
/// the service, the command and how far the service got. Reads plain atomics only; no kernel
/// object is touched (the addresses are keys).
void LogWaits() {
    namespace Hang = Common::HangReport;
    const u64 now = Hang::WaitClockNs();
    const auto seconds = [now](u64 then) {
        return static_cast<double>(now - (std::min)(now, then)) / 1e9;
    };
    constexpr std::array<const char*, 4> stages{
        "sent, the service has not taken it", "taken, waiting for the service's lock",
        "inside the service's handler", "the handler returned, no reply reached the thread"};
    u32 lines = 0;
    u32 shorter = 0;
    for (const Hang::WaitSlot& slot : Hang::g_wait_slots) {
        const u32 kind = slot.kind.load(std::memory_order_relaxed);
        if (kind == Hang::WaitNone) {
            continue;
        }
        const double age = seconds(slot.start_ns.load(std::memory_order_relaxed));
        if (age < 2.0) {
            ++shorter;
            continue;
        }
        if (++lines > 24) {
            continue;
        }
        const u64 thread_id = slot.thread_id.load(std::memory_order_relaxed);
        if (kind == Hang::WaitService) {
            std::array<u64, 4> words{};
            for (size_t index = 0; index < words.size(); ++index) {
                words[index] = slot.service[index].load(std::memory_order_relaxed);
            }
            char name[33]{};
            std::memcpy(name, words.data(), 32);
            const u32 stage = slot.stage.load(std::memory_order_relaxed);
            LOG_WARNING(Core_ARM,
                        "Hang report wait: t{} in a service call for {:.1f} s on session handle "
                        "{:#x}: service {}, command {}: {}",
                        thread_id, age, slot.handles[0].load(std::memory_order_relaxed),
                        name[0] != 0 ? name : "not known yet",
                        slot.command.load(std::memory_order_relaxed),
                        stage < stages.size() ? stages[stage] : "?");
            continue;
        }
        const u32 count = slot.count.load(std::memory_order_relaxed);
        const s64 timeout_ns = slot.timeout_ns.load(std::memory_order_relaxed);
        std::string text;
        for (u32 index = 0; index < count && index < Hang::MaxWaitHandles; ++index) {
            const char* const kind_name = slot.kinds[index].load(std::memory_order_relaxed);
            const void* const object = slot.objects[index].load(std::memory_order_relaxed);
            text += fmt::format("{}{:#x} {}", index == 0 ? "" : "; ",
                                slot.handles[index].load(std::memory_order_relaxed),
                                kind_name != nullptr ? kind_name : "?");
            if (kind_name == nullptr || std::strcmp(kind_name, "KReadableEvent") != 0) {
                continue;
            }
            const std::string name = Service::KernelHelpers::DebugEventName(
                static_cast<const Kernel::KReadableEvent*>(object));
            text += name == "?" ? " (no service named it)" : fmt::format(" '{}'", name);
            const Hang::SignalSlot& signal = Hang::SignalSlotOf(object);
            if (signal.object.load(std::memory_order_relaxed) != object) {
                text += ", no signal on record";
            } else {
                text += fmt::format(
                    ", last signalled {:.1f} s ago by host thread {}{}",
                    seconds(signal.time_ns.load(std::memory_order_relaxed)),
                    HostThreadName(signal.host_thread.load(std::memory_order_relaxed)),
                    signal.already.load(std::memory_order_relaxed) != 0
                        ? " (it was still signalled then)"
                        : "");
            }
        }
        LOG_WARNING(Core_ARM,
                    "Hang report wait: t{} in a synchronization wait for {:.1f} s ({}), {} "
                    "handles{}: {}",
                    thread_id, age,
                    timeout_ns < 0 ? "no timeout"
                                   : fmt::format("timeout {} ms", timeout_ns / 1'000'000),
                    count, count > Hang::MaxWaitHandles ? ", first 8" : "",
                    text.empty() ? "none" : text);
    }
    LOG_WARNING(Core_ARM,
                "Hang report waits: {} open for 2 s or longer{}, {} open for less",
                lines, lines > 24 ? " (24 shown)" : "", shorter);
}

/// The data aborts NCE skipped so far (a guest reading or writing unmapped memory, often a null
/// pointer): where they came from and the first one's registers.
void LogSkippedFaults(Core::System& system) {
    const u64 count = g_skipped_count.load(std::memory_order_relaxed);
    std::string text;
    for (size_t index = 0; index < (std::min<u64>)(count, g_skipped_faults.size()); ++index) {
        const SkippedFault& fault = g_skipped_faults[index];
        text += fmt::format("{}#{} pc {} lr {} address {:#x}", text.empty() ? "" : "; ", index,
                            Where(system, fault.pc.load(std::memory_order_relaxed)),
                            Where(system, fault.lr.load(std::memory_order_relaxed)),
                            fault.address.load(std::memory_order_relaxed));
    }
    std::string registers;
    if (count != 0) {
        for (size_t reg = 0; reg < g_first_skipped_regs.size(); ++reg) {
            registers += fmt::format("{}x{}={:#x}", reg == 0 ? "" : " ", reg,
                                     g_first_skipped_regs[reg].load(std::memory_order_relaxed));
        }
    }
    LOG_WARNING(Core_ARM, "Hang report skipped data aborts: {} in all; {}; first one's {}", count,
                text.empty() ? "none" : text, registers.empty() ? "registers: none" : registers);
}

/// One line per core with any guest fault or guest run counted: totals, and rates since this
/// was last called. `label`: which part of the report the line belongs to.
void LogCoreSignals(Core::System& system, const char* label) {
    struct Seen {
        u64 access{}, alignment{}, runs{}, by_signal{}, svc{}, breaks{}, other{};
    };
    static std::array<Seen, MaxCores> seen{};
    static std::chrono::steady_clock::time_point seen_at{std::chrono::steady_clock::now()};
    const auto now = std::chrono::steady_clock::now();
    const double span = (std::max)(std::chrono::duration<double>(now - seen_at).count(), 0.001);
    seen_at = now;
    constexpr std::array<const char*, 4> decided{"none", "store carried out", "retried",
                                                 "handed on"};
    u32 lines = 0;
    for (size_t core = 0; core < MaxCores; ++core) {
        const CoreSignals& signals = g_core_signals[core];
        const auto get = [](const std::atomic<u64>& value) {
            return value.load(std::memory_order_relaxed);
        };
        const Seen current{get(signals.access),    get(signals.alignment), get(signals.runs),
                           get(signals.runs_by_signal), get(signals.ended_svc),
                           get(signals.ended_break),    get(signals.ended_other)};
        const Seen before{std::exchange(seen[core], current)};
        if (current.access == 0 && current.alignment == 0 && current.runs == 0) {
            continue;
        }
        const auto rate = [span](u64 after, u64 earlier) {
            return static_cast<double>(after - earlier) / span;
        };
        ++lines;
        LOG_WARNING(
            Core_ARM,
            "Hang report core signals ({}), core {}, rates over the last {:.1f} s: access faults "
            "{} in all, {:.0f}/s ({} store carried out, {} retried, {} handed on), last pc {} "
            "page {:#x} {}, {} in a row there (longest run {}); alignment faults {} in all, "
            "{:.0f}/s ({} handed on), last pc {}; guest runs {:.0f}/s ({:.0f}/s entered by "
            "signal), ended by svc {:.0f}/s, by interrupt {:.0f}/s, other {:.0f}/s",
            label, core, span, current.access, rate(current.access, before.access),
            get(signals.access_store_done), get(signals.access_retried),
            get(signals.access_handed_on), Where(system, get(signals.access_pc)),
            get(signals.access_page),
            decided[(std::min)(signals.access_last.load(std::memory_order_relaxed), 3U)],
            get(signals.access_run), get(signals.access_longest_run), current.alignment,
            rate(current.alignment, before.alignment), get(signals.alignment_handed_on),
            Where(system, get(signals.alignment_pc)), rate(current.runs, before.runs),
            rate(current.by_signal, before.by_signal), rate(current.svc, before.svc),
            rate(current.breaks, before.breaks), rate(current.other, before.other));
    }
    if (lines == 0) {
        LOG_WARNING(Core_ARM, "Hang report core signals ({}): none counted", label);
    }
}

void Report(Core::System& system, u32 seconds, u64 presents) {
    if (WaitStop(std::chrono::milliseconds{0}) || system.IsShuttingDown()) {
        return;
    }
    LOG_WARNING(Core_ARM, "Hang report (DUFOLIUM_HANG_REPORT={}): no present for {} s, {} so far",
                seconds, seconds, presents);
    LOG_WARNING(Core_ARM, "Hang report split: {}", VideoCommon::GpuSplit::Get().DebugState());
    LOG_WARNING(Core_ARM, "Hang report syncpoints: {}",
                system.Host1x().GetSyncpointManager().DebugPending());
    LOG_WARNING(Core_ARM, "Hang report queued releases: {}",
                Tegra::Engines::DescribeQueuedReleases());
    LogThreads(system);
    LogWaits();
    LogSkippedFaults(system);
    LogCoreSignals(system, "since the last report or boot");
    for (u32 round = 1; round <= 3; ++round) {
        std::string busy;
        for (size_t core = 0; core < MaxCores; ++core) {
            if (g_threads[core].load(std::memory_order_relaxed) <= 0) {
                continue;
            }
            const bool in_guest = g_in_guest[core].load(std::memory_order_relaxed);
            busy += fmt::format("{}{}:{}", busy.empty() ? "" : " ", core, in_guest ? "guest" : "host");
            if (in_guest) {
                LogSnapshot(system, core, round);
            }
        }
        LOG_WARNING(Core_ARM, "Hang report round {}: cores {}", round, busy);
        if (WaitStop(std::chrono::milliseconds{300})) {
            return;
        }
    }
}

void WatchPresents(Core::System& system, u32 seconds) {
    using Clock = std::chrono::steady_clock;
    u64 seen = Common::HangReport::g_presents.load(std::memory_order_relaxed);
    auto last_change = Clock::now();
    bool reported = false;
    u32 reports = 0;
    // After a report, while still nothing is presented: the core signal rates once a second, for
    // at most 120 s a report (it goes on after the third report too).
    u32 follow_lines = 0;
    while (reports < 3 || (reported && follow_lines < 120)) {
        if (WaitStop(std::chrono::seconds{1}) || system.IsShuttingDown()) {
            return;
        }
        const u64 presents = Common::HangReport::g_presents.load(std::memory_order_relaxed);
        const auto now = Clock::now();
        if (presents != seen) {
            seen = presents;
            last_change = now;
            reported = false;
            continue;
        }
        if (!reported && now - last_change >= std::chrono::seconds{seconds}) {
            Report(system, seconds, presents);
            reported = true;
            ++reports;
            follow_lines = 0;
        } else if (reported && follow_lines < 120) {
            ++follow_lines;
            LogCoreSignals(system, "still no present");
        }
    }
}

/// DUFOLIUM_TEST_FAULT_STORM / DUFOLIUM_NCE_FAULT_MAP: once a second, cores whose guest thread
/// faulted over 100,000 times at one pc and page; every 10 s, the fault map's counts when they
/// moved. 100 storm lines at most.
void WatchFaultStorms(Core::System& system) {
    constexpr u64 StormFaults = 100'000;
    constexpr u32 MaxStormLines = 100;
    struct Seen {
        u64 page{};
        u64 run{};
        u64 logged_page{~u64{0}};
        std::chrono::steady_clock::time_point logged_at{};
    };
    std::array<Seen, MaxCores> seen{};
    u32 storm_lines = 0;
    u32 ticks = 0;
    Core::Memory::Memory::NceFaultMapCounts map_before{};
    auto at = std::chrono::steady_clock::now();
    constexpr std::array<const char*, 4> decided{"none", "store carried out", "retried",
                                                 "handed on"};
    while (!WaitStop(std::chrono::seconds{1})) {
        const auto now = std::chrono::steady_clock::now();
        const double span = std::chrono::duration<double>(now - at).count();
        at = now;
        auto& memory = system.ApplicationMemory();
        for (size_t core = 0; FaultStormEnabled() && core < MaxCores; ++core) {
            const CoreSignals& signals = g_core_signals[core];
            const u64 page = signals.access_page.load(std::memory_order_relaxed);
            const u64 run = signals.access_run.load(std::memory_order_relaxed);
            Seen& before = seen[core];
            // The run counts faults in a row at one pc and page: grown since the last look at
            // the same page, or all of it when the page changed.
            const u64 faults =
                page == before.page && run >= before.run ? run - before.run : run;
            before.page = page;
            before.run = run;
            if (faults < StormFaults || storm_lines >= MaxStormLines ||
                (page == before.logged_page && now - before.logged_at < std::chrono::minutes{1})) {
                continue;
            }
            before.logged_page = page;
            before.logged_at = now;
            ++storm_lines;
            const auto map = memory.NceFaultMapUse();
            LOG_WARNING(Core_ARM,
                        "Fault storm {}/{}: core {} guest thread {} faulted {} times in {:.1f} s "
                        "at page {:#x} (pc {}), a {}, last decided: {}; page's heap mapping "
                        "evicted now: {}; NCE fault map {}: {} tries, {} pages mapped back, this "
                        "page among the last 64: {}",
                        storm_lines, MaxStormLines, core,
                        signals.access_thread.load(std::memory_order_relaxed), faults, span, page,
                        Where(system, signals.access_pc.load(std::memory_order_relaxed)),
                        signals.access_read.load(std::memory_order_relaxed) ? "load" : "store",
                        decided[(std::min)(signals.access_last.load(std::memory_order_relaxed),
                                           3U)],
                        memory.IsEvictedSeparateHeap(page) ? "yes" : "no",
                        Core::Memory::Memory::NceFaultMapEnabled() ? "on" : "off", map.calls,
                        map.mapped, memory.NceFaultMapRecentlyMapped(page) ? "yes" : "no");
        }
        if (Core::Memory::Memory::NceFaultMapEnabled() && ++ticks % 10 == 0) {
            const auto map = memory.NceFaultMapUse();
            if (map.calls != map_before.calls) {
                LOG_INFO(Core_ARM,
                         "NCE fault map in the last 10 s: {} tries, {} evicted pages mapped back "
                         "({} and {} so far) (DUFOLIUM_NCE_FAULT_MAP=1)",
                         map.calls - map_before.calls, map.mapped - map_before.mapped, map.calls,
                         map.mapped);
                map_before = map;
            }
        }
    }
}

} // Anonymous namespace

bool FaultStormEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_FAULT_STORM");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(Core_ARM, "Fault storm log: {} (DUFOLIUM_TEST_FAULT_STORM)",
                 on ? "on, log only" : "off");
        return on;
    }();
    return enabled;
}

int Signal() {
    return PeriodMs() != 0 || HangSeconds() != 0 ? SIGRTMIN + 7 : -1;
}

void RegisterCore(Core::System& system, size_t core, pid_t thread_id) {
    const u32 period = PeriodMs();
    const u32 hang_seconds = HangSeconds();
    const bool storms = FaultStormEnabled() || Core::Memory::Memory::NceFaultMapEnabled();
    if ((period == 0 && hang_seconds == 0 && !storms) || core >= MaxCores) {
        return;
    }
    static std::once_flag flag;
    std::call_once(flag, [period, hang_seconds] {
        if (period == 0 && hang_seconds == 0) {
            return; // The storm watcher sends no signal
        }
        g_signal = Signal();
        struct sigaction action {};
        action.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART;
        action.sa_sigaction = &SampleHandler;
        // NCE's own signals wait until this handler returns. Without this, a guest interrupt
        // (SIGURG) or entry (SIGUSR2) landing in it takes this handler's frame for the guest's
        // context: the guest later resumes on the signal stack and ends at a BRK.
        sigemptyset(&action.sa_mask);
        sigaddset(&action.sa_mask, SIGUSR2);
        sigaddset(&action.sa_mask, SIGURG);
        sigaddset(&action.sa_mask, SIGSEGV);
        sigaddset(&action.sa_mask, SIGBUS);
        Common::SigAction(g_signal, &action, nullptr);
    });
    // Once per game start: Stop() ended the threads of the game before. A core that registers
    // after the shutdown began (Stop() already ran, the flag is set before it and cleared at the
    // next game start) must not start them again: they would read Host1x after it is freed.
    {
        std::scoped_lock lock{g_watch_mutex};
        if (!g_watch_running && system.IsShuttingDown()) {
            static std::atomic<bool> told{};
            if (!told.exchange(true, std::memory_order_relaxed)) {
                LOG_INFO(Core_ARM, "Hang report: restart refused during shutdown (core {})", core);
            }
            return;
        }
        if (!g_watch_running) {
            g_watch_running = true;
            g_watch_stop = false;
            if (period != 0) {
                g_sampler_thread = std::thread{[&system, period] { Run(system, period); }};
                LOG_INFO(Core_ARM,
                         "DUFOLIUM_GUEST_PC_SAMPLE={}: sampling busy cores' guest PCs (signal {})",
                         period, g_signal);
            }
            if (hang_seconds != 0) {
                g_watcher_thread =
                    std::thread{[&system, hang_seconds] { WatchPresents(system, hang_seconds); }};
                LOG_INFO(Core_ARM,
                         "DUFOLIUM_HANG_REPORT={}: a report after {} s without a present, until "
                         "the game's shutdown starts",
                         hang_seconds, hang_seconds);
            }
            if (storms) {
                g_storm_thread = std::thread{[&system] { WatchFaultStorms(system); }};
            }
        }
    }
    g_threads[core].store(thread_id, std::memory_order_relaxed);
}

void Stop() {
    std::thread sampler;
    std::thread watcher;
    std::thread storm;
    {
        std::scoped_lock lock{g_watch_mutex};
        if (!g_watch_running) {
            return;
        }
        g_watch_running = false;
        g_watch_stop = true;
        sampler = std::move(g_sampler_thread);
        watcher = std::move(g_watcher_thread);
        storm = std::move(g_storm_thread);
    }
    g_watch_cv.notify_all();
    const auto begin = std::chrono::steady_clock::now();
    if (sampler.joinable()) {
        sampler.join();
    }
    if (watcher.joinable()) {
        watcher.join();
    }
    if (storm.joinable()) {
        storm.join();
    }
    for (std::atomic<pid_t>& thread : g_threads) {
        thread.store(0, std::memory_order_relaxed);
    }
    LOG_INFO(Core_ARM,
             "Guest PC sampler and hang report stopped for the shutdown (waited {} ms for their "
             "threads)",
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - begin)
                 .count());
}

} // namespace Core::GuestPcSampler
