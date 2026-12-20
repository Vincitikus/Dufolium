// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <bit>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <optional>
#include <thread>

#include <cstring>
#include <string>
#include <string_view>

#ifdef _WIN32
#include <stdlib.h>
#define environ _environ
#else
#include <unistd.h>
#endif

#include "common/title_defaults.h"
#include "common/nx2_atrace.h"
#include "common/cpu_frame_trace.h"
#include "common/hot_switch.h"
#include "common/logging.h"
#include "common/switch_use.h"
#include "common/settings.h"
#include "common/thread.h"
#include "core/core.h"
#include "video_core/engines/engine_interface.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/kepler_memory.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/gpu_split.h"
#include "video_core/nx2_thread_meters.h"
#include "video_core/nx2_crumbs.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/nx2_profile.h"

namespace VideoCommon {

namespace {

void Pause() {
    asm volatile("yield");
}

[[maybe_unused]] std::atomic<u32> g_back_thread_id{};

} // Anonymous namespace

void GpuSplit::CheckOwner(const char* where) {
    (void)where;
}

GpuSplit GpuSplit::instance;

void GpuSplit::MaybeStart(Core::System& system_) {
    static const char mode = [] {
        const char* value = std::getenv("DUFOLIUM_SPLIT");
        return value != nullptr ? value[0] : '2';
    }();
    const bool wanted = mode == '1' || mode == '2';
    if (!wanted || !Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
        return;
    }
    // The front reads command lists straight from guest memory; a read that flushes the caches
    // first (safe DMA, accurate GPU) would touch back-owned state. The settings can change
    // mid-game: hand the engines back to the front (and start again when they allow it).
    const bool safe_reads = Settings::IsDMALevelDefault() ? Settings::IsGPULevelHighAt(Settings::HighGate::SplitOff)
                                                          : Settings::IsDMALevelSafe();
    const bool allowed = !safe_reads && !Settings::IsGPULevelHighAt(Settings::HighGate::SplitOff) &&
                         Settings::values.renderer_backend.GetValue() == Settings::RendererBackend::Vulkan;
    if (active && !allowed) {
        Drain();
        Stop();
        LOG_INFO(HW_GPU, "GPU thread split: stopped, the accuracy settings need the caches on the front");
        return;
    }
    if (active || !allowed) {
        return;
    }
    system = &system_;
    check_owner = std::getenv("DUFOLIUM_SPLIT_CHECK") != nullptr;
    const char* const verify = std::getenv("DUFOLIUM_ACQUIRE_VERIFY");
    g_acquire_verify = verify != nullptr && verify[0] == '1';
    g_acquire_counting = g_acquire_verify || Nx2Profile::Enabled();
    const char* const engine_releases = std::getenv("DUFOLIUM_PERF_ENGINE_RELEASES");
    // Default on (speed group SPD-3, flat = win); =0 turns it off.
    g_perf_engine_releases = engine_releases == nullptr || engine_releases[0] != '0';
    if (g_perf_engine_releases) {
        // Releases queued, counted always: the Acquires line's own count only runs with
        // DUFOLIUM_GPU_PROFILE or DUFOLIUM_ACQUIRE_VERIFY (g_acquire_counting), else it reads 0.
        Common::SwitchUse::Arm(Common::SwitchUse::Id::EngineReleases);
    }
    {
        const char* const value = std::getenv("DUFOLIUM_FRONT_WAKE_STATS");
        g_front_wake_stats.on = value != nullptr && value[0] == '1';
        // MaybeStart runs on the front (the GPU thread's loop).
        g_front_wake_stats.front_id.store(std::this_thread::get_id(), std::memory_order_relaxed);
    }
    const char* const poll_drain = std::getenv("DUFOLIUM_PERF_POLL_DRAIN");
    g_perf_poll_drain = poll_drain != nullptr && (poll_drain[0] == '1' || poll_drain[0] == '2')
                            ? static_cast<u32>(poll_drain[0] - '0')
                            : 0U;
    const char* const handler_no_drain = std::getenv("DUFOLIUM_PERF_HANDLER_NO_DRAIN");
    g_perf_handler_no_drain = handler_no_drain != nullptr && handler_no_drain[0] == '1';
    const char* const acquire_settled = std::getenv("DUFOLIUM_PERF_ACQUIRE_SETTLED");
    g_perf_acquire_settled = acquire_settled != nullptr && acquire_settled[0] == '1';
    // PERF-8: before the back thread starts, so it reads the switch set.
    const char* const back_cuts = std::getenv("DUFOLIUM_PERF_BACK_CUTS");
    // Default on (speed group SPD-3, flat = win); =0 turns it off.
    Nx2FastDraw::g_perf_back_cuts = back_cuts == nullptr || back_cuts[0] != '0';
    if (Nx2FastDraw::g_perf_back_cuts) {
        Common::SwitchUse::Arm(Common::SwitchUse::Id::BackCuts); // serial adds the reader skipped
    }
    const char* const serial_no_tls = std::getenv("DUFOLIUM_PERF_SERIAL_NO_TLS");
    Nx2FastDraw::g_perf_serial_no_tls = serial_no_tls != nullptr && serial_no_tls[0] == '1';
    if (static bool logged{}; !logged) {
        LOG_INFO(HW_GPU, "Perf handler without a drain: {} (DUFOLIUM_PERF_HANDLER_NO_DRAIN)",
                 g_perf_handler_no_drain ? "on" : "off");
        LOG_INFO(HW_GPU, "Perf settled equal/mask acquires: {} (DUFOLIUM_PERF_ACQUIRE_SETTLED)",
                 g_perf_acquire_settled ? "on" : "off");
        LOG_INFO(HW_GPU, "Perf back cuts: {} (DUFOLIUM_PERF_BACK_CUTS), {}",
                 Nx2FastDraw::g_perf_back_cuts ? "on (default)" : "off (=0)",
                 Nx2FastDraw::g_perf_serial_no_tls ? "reader kept without thread_locals "
                                                     "(SERIAL_NO_TLS)"
                                                   : "reader in thread_locals");
        LOG_INFO(HW_GPU, "Perf thread checks by thread pointer: {} (DUFOLIUM_PERF_THREAD_ID_NO_TLS)",
                 Common::HotSwitch::On(Common::HotSwitch::Id::ThreadIdNoTls) ? "on" : "off");
        logged = true;
        LOG_INFO(HW_GPU, "Perf engine releases: {} (DUFOLIUM_PERF_ENGINE_RELEASES)",
                 g_perf_engine_releases ? "on (default)" : "off (=0)");
        LOG_INFO(HW_GPU, "Perf poll drain: {} (DUFOLIUM_PERF_POLL_DRAIN)",
                 g_perf_poll_drain == 0 ? "off"
                 : g_perf_poll_drain == 1 ? "on (1: work sent and queued)"
                                          : "on (2: known queued release only)");
        // Boot echo for checking test arms: every switch set in the environment (env.txt and its
        // old-name aliases), then the fast-draw switches as their own readers see them.
        std::string set;
        for (char** entry = environ; entry != nullptr && *entry != nullptr; ++entry) {
            const std::string_view text{*entry};
            if (text.starts_with("DUFOLIUM_") || text.starts_with("TU_DEBUG=") ||
                text.starts_with("MESA_") || text.starts_with("FD_")) {
                set += set.empty() ? "" : " ";
                set += text;
            }
        }
        LOG_INFO(HW_GPU, "Switches in the environment: {}", set.empty() ? "none" : set);
        LOG_INFO(HW_GPU, "GPU accuracy High forced at: {} (DUFOLIUM_HIGH_*)",
                 Settings::HighGateOverrides());
        const auto on = [](bool value) { return value ? "on" : "off"; };
        LOG_INFO(HW_GPU,
                 "Fast draw switches as read: OFF {} VERIFY {} VERTEX_BASE {} REGCOUNT {} MORE {} "
                 "QUERIES {} ATTRIBS {} CPU_HEADERS {}",
                 on(!Nx2FastDraw::Enabled()), on(Nx2FastDraw::VerifyEnabled()),
                 on(Nx2FastDraw::PerfVertexBase()), on(Nx2FastDraw::PerfRegCount()),
                 on(Nx2FastDraw::PerfMore()), on(Nx2FastDraw::PerfQueries()),
                 on(Nx2FastDraw::PerfAttribs()), on(Nx2FastDraw::PerfCpuHeaders()));
    }
    ring = std::make_unique<u64[]>(RingWords);
    // PERF-2b: the back reads the fast draw serial from now on.
    Nx2FastDraw::g_reader_epoch.fetch_add(1, std::memory_order_relaxed);
    Nx2FastDraw::g_reader_tp.store(0, std::memory_order_relaxed); // SERIAL_NO_TLS: the same
    Common::Nx2ATrace::Init(); // DUFOLIUM_ATRACE_WAITS (log only), before the threads wait
    back_thread = std::jthread([this](std::stop_token stop_token) { BackLoop(stop_token); });
    active = true;
    ++starts;
    const char* jit = std::getenv("DUFOLIUM_MME_JIT");
    front_macros = mode == '2' && (jit == nullptr || jit[0] != '0');
    LOG_INFO(HW_GPU, "GPU thread split: engine methods run on a second thread{}",
             front_macros ? ", macros on the first" : "");
}

void GpuSplit::Stop() {
    if (!back_thread.joinable()) {
        return;
    }
    back_thread.request_stop();
    wake.fetch_add(1, std::memory_order_seq_cst);
    wake.notify_one();
    back_thread.join();
    back_tp.store(0, std::memory_order_relaxed); // THREAD_ID_NO_TLS: no thread is the back now
    Nx2FastDraw::g_reader_epoch.fetch_add(1, std::memory_order_relaxed); // PERF-2b: the front reads it again
    Nx2FastDraw::g_reader_tp.store(0, std::memory_order_relaxed); // SERIAL_NO_TLS: the same
    active = false;
    // The split is static and outlives the emulation session. The next session's back thread
    // starts reading at 0: with the old positions kept it skipped through the new, empty ring a
    // wrap at a time and never reached the old write position (the next game's first GPU work
    // never ran, it waited on its syncpoint forever), and the engines it held were freed.
    ring.reset();
    write_position = 0;
    last_writer_position = 0;
    last_sync_position = 0;
    semaphore_writes.clear();
    semaphore_writes_limit = 1024;
    published_local = 0;
    consumed_cache = 0;
    publish_every = PublishEvery;
    front_engine = nullptr;
    back_engine = nullptr;
    front_macros = false;
    pending_flush = nullptr; // PERF-32: the engine that held it goes with the session
    pending_bypass = false;
    published.store(0, std::memory_order_relaxed);
    consumed.store(0, std::memory_order_relaxed);
    back_idle_at.store(~u64{0}, std::memory_order_relaxed);
    back_waiting.store(false, std::memory_order_relaxed);
    front_waiting.store(false, std::memory_order_relaxed);
}

u64* GpuSplit::ReserveSlow(size_t words) {
    size_t index = write_position & RingMask;
    if (index + words > RingWords) {
        // Entries never wrap: skip to the start of the ring.
        const size_t rest = RingWords - index;
        WaitForSpace(rest);
        ring[index] = static_cast<u64>(Kind::Wrap);
        write_position += rest;
        index = 0;
    }
    WaitForSpace(words);
    return &ring[index];
}

namespace {
/// DUFOLIUM_FRONT_WAKE_STATS: the front's 10 s line (front thread only).
void FrontWakeMaybeLog(u64 now) {
    auto& stats = g_front_wake_stats;
    // Only the front logs and resets.
    if (stats.front_id.load(std::memory_order_relaxed) != std::this_thread::get_id()) {
        return;
    }
    if (stats.next_log_ns == 0) {
        stats.next_log_ns = now + 10'000'000'000ULL;
        return;
    }
    if (now < stats.next_log_ns) {
        return;
    }
    u64 seen_count = 0;
    size_t p90 = 0;
    for (size_t i = 0; i < stats.latency_us_log2.size(); ++i) {
        seen_count += stats.latency_us_log2[i];
        if (seen_count * 10 >= stats.woken * 9) {
            p90 = i;
            break;
        }
    }
    std::string sites;
    u64 total_ns = 0;
    u64 total = 0;
    for (size_t i = 0; i < stats.drains.size(); ++i) {
        total += stats.drains[i];
        total_ns += stats.drain_ns[i];
        if (stats.drains[i] != 0) {
            sites += fmt::format("{}{} {} ({:.1f} ms, {:.1f} of them for the idle hook)",
                                 sites.empty() ? "" : ", ", drain_site_names[i], stats.drains[i],
                                 static_cast<double>(stats.drain_ns[i]) / 1e6,
                                 static_cast<double>(stats.hook_ns[i]) / 1e6);
        }
    }
    LOG_INFO(HW_GPU,
             "Front waits for the back in 10 s (DUFOLIUM_FRONT_WAKE_STATS): {} taking {:.1f} ms "
             "({}); sleeps {} taking {} ms, {} woken by the back ({} with the target consumed), "
             "wake latency mean {:.1f} us, p90 under {} us",
             total, static_cast<double>(total_ns) / 1e6, sites, stats.sleeps,
             stats.sleep_ns / 1'000'000, stats.woken, stats.reached,
             stats.woken == 0 ? 0.0
                              : static_cast<double>(stats.latency_ns) / 1000.0 /
                                    static_cast<double>(stats.woken),
             u64{1} << p90);
    stats.sleeps = stats.woken = stats.reached = 0;
    stats.sleep_ns = stats.latency_ns = 0;
    stats.latency_us_log2 = {};
    stats.drains = {};
    stats.drain_ns = {};
    stats.hook_ns = {};
    stats.next_log_ns = now + 10'000'000'000ULL;
}

void FrontWakeNoteDrain(DrainSite site, u64 start, u64 hook_start = 0) {
    if (start == 0) {
        return;
    }
    auto& stats = g_front_wake_stats;
    const u64 now = FrontWakeNowNs();
    ++stats.drains[static_cast<size_t>(site)];
    stats.drain_ns[static_cast<size_t>(site)] += now - start;
    if (hook_start != 0) {
        stats.hook_ns[static_cast<size_t>(site)] += now - hook_start;
    }
    FrontWakeMaybeLog(now);
}
} // Anonymous namespace

namespace {
/// DUFOLIUM_ATRACE_WAITS: section names of the front's waits, by DrainSite.
constexpr std::array<const char*, static_cast<size_t>(DrainSite::Count)> FrontWaitTraceNames{
    "FrontWait Other",          "FrontWait FetchDrain",     "FrontWait Acquire",
    "FrontWait SemaphoreFlush", "FrontWait FenceRelease",   "FrontWait ListWriters",
    "FrontWait ListSync",       "FrontWait ListFlush",      "FrontWait MacroDmaRead",
    "FrontWait MacroDmaWrites", "FrontWait MacroDmaFlush",  "FrontWait GpSyncFence",
    "FrontWait Map",            "FrontWait FrontStart",     "FrontWait FrontVerify",
    "FrontWait RingFull",       "FrontWait BackRegister",   "FrontWait BackCode",
};
[[nodiscard]] const char* FrontWaitTraceName(DrainSite site) {
    const size_t index = static_cast<size_t>(site);
    return index < FrontWaitTraceNames.size() ? FrontWaitTraceNames[index] : "FrontWait ?";
}

/// A yield in a front wait, as its own section (DUFOLIUM_ATRACE_WAITS).
void TracedYield() {
    Common::Nx2ATrace::Scope trace{"FrontYield"};
    std::this_thread::yield();
}
} // Anonymous namespace

void GpuSplit::WaitForSpace(size_t words) {
    if (write_position + words - consumed_cache <= RingWords) {
        return;
    }
    Common::Nx2ATrace::Scope trace{FrontWaitTraceName(DrainSite::RingFull)};
    Publish();
    const u64 wake_stats_start = g_front_wake_stats.on ? FrontWakeNowNs() : 0;
    Nx2Profile::Scope scope{Nx2Profile::Zone::SplitDrain};
    Nx2WaitReasons::Scope waited{Nx2WaitReasons::Reason::FrontWaitsSpace}; // PERF-34
    for (u32 spins = 0;; ++spins) {
        consumed_cache = consumed.load(std::memory_order_acquire);
        if (write_position + words - consumed_cache <= RingWords) {
            FrontWakeNoteDrain(DrainSite::RingFull, wake_stats_start);
            return;
        }
        if (spins < 4096) {
            Pause();
        } else {
            TracedYield();
        }
    }
}

void GpuSplit::Publish() {
    if (published_local == write_position) {
        return;
    }
    published_local = write_position;
    Nx2ThreadMeters::Burn(Nx2ThreadMeters::BurnSite::Front);
    Nx2ThreadMeters::NoteCpu(Nx2ThreadMeters::CoreRole::Front);
    publish_every = std::min<size_t>(publish_every * 2, PublishEvery);
    published.store(write_position, std::memory_order_seq_cst);
    if (back_waiting.load(std::memory_order_seq_cst)) {
        wake.fetch_add(1, std::memory_order_seq_cst);
        wake.notify_one();
    }
}

void GpuSplit::Drain(DrainSite site) {
    FlushPending(); // PERF-32: what the front holds runs before the wait
    consumed_cache = consumed.load(std::memory_order_acquire);
    if (consumed_cache == write_position && BackQuiet()) {
        return;
    }
    Common::Nx2ATrace::Scope trace{FrontWaitTraceName(site)};
    Publish();
    const u64 wake_stats_start = g_front_wake_stats.on ? FrontWakeNowNs() : 0;
    u64 wake_hook_start = 0; ///< when everything was first consumed (the idle hook's share)
    Nx2Profile::Scope scope{Nx2Profile::Zone::SplitDrain};
    Nx2WaitReasons::FrontWaitScope both_waiting{Nx2WaitReasons::FrontWait::Drain};
    Nx2Crumbs::Scope crumb{Nx2Crumbs::Phase::FrontDrain, static_cast<u32>(site)};
    const u64 start = Nx2Profile::Enabled() ? Nx2Profile::Ticks() : 0;
    // Everything consumed is not enough: the back submits deferred work (Scheduler::DeferFlush)
    // from its idle hook afterwards, and the caller may use the scheduler once this returns.
    bool hook_asked = false;
    // Acquire drains counting (log only): how long they waited for the idle hook after the back
    // ran everything.
    const bool time_hook = site == DrainSite::Acquire && g_acquire_counting;
    std::chrono::steady_clock::time_point hook_since{};
    for (u32 spins = 0;; ++spins) {
        consumed_cache = consumed.load(std::memory_order_acquire);
        if (consumed_cache == write_position) {
            if (wake_stats_start != 0 && wake_hook_start == 0) [[unlikely]] {
                wake_hook_start = FrontWakeNowNs();
            }
            if (BackQuiet()) {
                publish_every = 8;
                Nx2Profile::AddDrain(site, start);
                FrontWakeNoteDrain(site, wake_stats_start, wake_hook_start);
                if (time_hook && hook_asked) {
                    Count(g_acquire_stats.hook_wait_ns,
                          static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now() - hook_since)
                                               .count()));
                }
                return;
            }
            if (!hook_asked) {
                RequestIdleHook();
                hook_asked = true;
                if (time_hook) {
                    hook_since = std::chrono::steady_clock::now();
                }
            }
            // Backoff sleeps only while entries are unconsumed: spin until the hook is done.
            if (spins < 16384) {
                Pause();
            } else {
                TracedYield();
            }
            continue;
        }
        Backoff(spins, write_position);
    }
}

bool GpuSplit::WaitForWriters() {
    return WaitFor(std::min(last_writer_position, write_position), DrainSite::ListWriters);
}

bool GpuSplit::WaitForSync() {
    return WaitFor(std::min(last_sync_position, write_position), DrainSite::ListSync);
}

void GpuSplit::NoteWrite(const Tegra::MemoryManager&, GPUVAddr, u64) {
    // Conservatively treat range writes as "anywhere" until per-range tracking is wired.
    NoteAnyWrite();
}

bool GpuSplit::WaitForWrites(const Tegra::MemoryManager&, GPUVAddr, u64) {
    return WaitFor(std::min(last_any_write, write_position), DrainSite::MacroDmaWrites);
}

bool GpuSplit::WaitForSyncedWriters() {
    return WaitFor(std::min(synced_writer_position, write_position), DrainSite::ListWriters);
}

void GpuSplit::NoteSemaphoreWrite(u64 device_address, u32 payload, bool known) {
    if (semaphore_writes.size() >= semaphore_writes_limit) {
        // The words of releases the back ran hold their values in memory.
        const u64 done = consumed.load(std::memory_order_acquire);
        std::erase_if(semaphore_writes,
                      [done](const auto& entry) { return entry.second.position <= done; });
        semaphore_writes_limit = std::max<size_t>(1024, semaphore_writes.size() * 2);
    }
    semaphore_writes.insert_or_assign(device_address & ~u64{3},
                                      SemaphoreWrite{write_position, payload, known});
}

std::optional<GpuSplit::QueuedSemaphoreWrite> GpuSplit::QueuedSemaphoreWriteAt(
    u64 device_address) const {
    const auto it = semaphore_writes.find(device_address & ~u64{3});
    if (it == semaphore_writes.end() ||
        it->second.position <= consumed.load(std::memory_order_acquire)) {
        return std::nullopt;
    }
    return QueuedSemaphoreWrite{it->second.payload, it->second.known};
}

bool GpuSplit::WaitFor(u64 target, DrainSite site) {
    FlushPending(); // PERF-32: what the front holds is older than anything waited for after it
    consumed_cache = consumed.load(std::memory_order_acquire);
    if (consumed_cache >= target) {
        return false;
    }
    Nx2Profile::Scope scope{Nx2Profile::Zone::WriterWait};
    Nx2WaitReasons::Scope waited{Nx2WaitReasons::Reason::FrontWaitsBack}; // PERF-34
    Nx2WaitReasons::FrontWaitScope both_waiting{Nx2WaitReasons::FrontWait::WaitFor};
    Common::Nx2ATrace::Scope trace{FrontWaitTraceName(site)};
    wait_target.store(target, std::memory_order_seq_cst);
    Publish();
    const u64 start = Nx2Profile::Enabled() ? Nx2Profile::Ticks() : 0;
    const u64 wake_stats_start = g_front_wake_stats.on ? FrontWakeNowNs() : 0;
    for (u32 spins = 0;; ++spins) {
        consumed_cache = consumed.load(std::memory_order_acquire);
        if (consumed_cache >= target) {
            wait_target.store(~u64{0}, std::memory_order_relaxed);
            Nx2Profile::AddDrain(site, start);
            FrontWakeNoteDrain(site, wake_stats_start);
            return true;
        }
        Backoff(spins, target);
    }
}

void GpuSplit::Backoff(u32 spins, u64 target) {
    if (spins < 16384) {
        Pause();
        return;
    }
    if (!back_running.load(std::memory_order_acquire)) {
        TracedYield();
        return;
    }
    // A long wait sleeps until the back stores a new position (front_wake): the
    // back checks front_waiting after each store, the front checks the position after setting it.
    front_waiting.store(true, std::memory_order_seq_cst);
    const u32 seen = front_wake.load(std::memory_order_seq_cst);
    if (consumed.load(std::memory_order_seq_cst) < target) {
        Nx2Crumbs::Scope crumb{Nx2Crumbs::Phase::FrontBackoffSleep, static_cast<u32>(target)};
        auto& stats = g_front_wake_stats;
        const u64 sleep_start = stats.on ? FrontWakeNowNs() : 0;
        {
            Common::Nx2ATrace::Scope trace{"FrontSleep"};
            front_wake.wait(seen, std::memory_order_seq_cst);
        }
        if (stats.on) [[unlikely]] {
            const u64 now = FrontWakeNowNs();
            const u64 notified = stats.notify_ns.load(std::memory_order_relaxed);
            ++stats.sleeps;
            stats.sleep_ns += now - sleep_start;
            if (notified >= sleep_start && notified <= now) {
                const u64 latency = now - notified;
                ++stats.woken;
                stats.reached += consumed.load(std::memory_order_acquire) >= target ? 1 : 0;
                stats.latency_ns += latency;
                const u64 us = latency / 1000;
                ++stats.latency_us_log2[(std::min<size_t>)(
                    us == 0 ? 0 : static_cast<size_t>(std::bit_width(us)), 15)];
            }
            FrontWakeMaybeLog(now);
        }
    }
    front_waiting.store(false, std::memory_order_relaxed);
}

void GpuSplit::SwitchEngine(Tegra::Engines::EngineInterface* engine) {
    front_engine = engine;
    u64* const entry = Reserve(2);
    entry[0] = static_cast<u64>(Kind::Engine);
    entry[1] = reinterpret_cast<u64>(engine);
    Commit(2);
}

void GpuSplit::MultiMethod(Tegra::Engines::EngineInterface* engine, u32 method, const u32* words,
                           u32 amount, u32 methods_pending, const GPUVAddr* segment,
                           Writes writes) {
    SelectEngine(engine);
    // Long runs (constant buffer and inline uploads) go in pieces, as when a method's data
    // continues in the next GPFIFO entry.
    while (amount > 0) {
        const u32 piece = std::min(amount, MaxMultiWords);
        const size_t head = segment != nullptr ? 3 : 2;
        const size_t size = head + (piece + 1) / 2;
        u64* const entry = Reserve(size);
        entry[0] = static_cast<u64>(Kind::Multi) | (segment != nullptr ? HasSegment : 0) |
                   (u64{method & 0xffff} << 8) | (u64{piece} << 32);
        entry[1] = methods_pending;
        if (segment != nullptr) {
            entry[2] = *segment;
        }
        entry[size - 1] = 0;
        std::memcpy(entry + head, words, size_t{piece} * sizeof(u32));
        Commit(size);
        words += piece;
        amount -= piece;
        methods_pending -= piece;
    }
    if (writes == Writes::Anywhere) {
        NoteAnyWrite();
    }
}

void GpuSplit::DeferFunction(std::function<void()>&& func) {
    auto* const heap = new std::function<void()>(std::move(func));
    Defer([heap] {
        (*heap)();
        delete heap;
    });
}

size_t GpuSplit::Execute(const u64* entry, size_t words) {
    const u64 head = entry[0];
    switch (static_cast<Kind>(head & 0xf)) {
    case Kind::Wrap:
        return 0;
    case Kind::Engine:
        back_engine = reinterpret_cast<Tegra::Engines::EngineInterface*>(entry[1]);
        if (Nx2Profile::Enabled()) [[unlikely]] {
            // PERF-25: the class, for the method time by engine.
            using Tegra::Engines::EngineTypes;
            switch (static_cast<EngineTypes>(back_engine->nx2_engine_type)) {
            case EngineTypes::Maxwell3D:
                back_engine_index = 0;
                break;
            case EngineTypes::KeplerCompute:
                back_engine_index = 1;
                break;
            case EngineTypes::MaxwellDMA:
                back_engine_index = 2;
                break;
            case EngineTypes::Fermi2D:
                back_engine_index = 3;
                break;
            case EngineTypes::KeplerMemory:
                back_engine_index = 4;
                break;
            default:
                back_engine_index = 6;
                break;
            }
        }
        return 2;
    case Kind::Method: {
        const u32 method = static_cast<u32>((head >> 8) & 0xffff);
        const u32 argument = static_cast<u32>(head >> 32);
        auto* const engine = back_engine;
        if (engine->fast_maxwell3d) {
            // Nx2Perf: as below without the profile zones (off with fast_maxwell3d) and the
            // virtual call.
            using Tegra::Engines::Maxwell3D;
            auto* const maxwell3d = static_cast<Maxwell3D*>(engine);
            constexpr u32 cb_data = MAXWELL3D_REG_INDEX(const_buffer.buffer);
            if (method - cb_data < 16 && (head & HasSegment) == 0) {
                // Single constant buffer words in a row (macros write them one by one) go up in
                // one write. They are executable: each entry would only consume the sink first.
                std::array<u32, 64> methods;
                std::array<u32, 64> arguments;
                methods[0] = method;
                arguments[0] = argument;
                u32 count = 1;
                while (count < methods.size() && count < words) {
                    const u64 next = entry[count];
                    const u32 next_method = static_cast<u32>((next >> 8) & 0xffff);
                    if (static_cast<Kind>(next & 0xf) != Kind::Method || (next & HasSegment) != 0 ||
                        next_method - cb_data >= 16) {
                        break;
                    }
                    methods[count] = next_method;
                    arguments[count] = static_cast<u32>(next >> 32);
                    ++count;
                }
                maxwell3d->ConsumeSink(*system);
                if (count == 1) {
                    maxwell3d->CallMethod(*system, method, argument, true);
                } else {
                    maxwell3d->CallConstBufferWords(*system, methods.data(), arguments.data(),
                                                    count);
                }
                return count;
            }
            if ((head & Direct) != 0) {
                maxwell3d->ConsumeSink(*system);
                maxwell3d->CallMethod(*system, method, argument, true);
            } else if (!maxwell3d->execution_mask[method]) {
                maxwell3d->method_sink.emplace_back(method, argument);
            } else {
                maxwell3d->ConsumeSink(*system);
                if ((head & HasSegment) != 0) {
                    maxwell3d->current_dma_segment = entry[1];
                }
                maxwell3d->CallMethod(*system, method, argument, (head & IsLast) != 0);
            }
            if ((head & HasSegment) != 0) {
                return 2;
            }
            // DUFOLIUM_PERF_RING_RUN_LOOP (hot): the plain 3D method entries after this one
            // (direct, sunk or executed, no segment, no constant buffer words) run here, up to
            // RunLoopMax, instead of one BackLoop turn each. The back's between-entry duties
            // (waiter hook, CPU read tick, ring hand-back) wait at most that many entries.
            if (!run_loop_on) [[likely]] {
                return 1;
            }
            size_t count = 1;
            while (count < RunLoopMax && count < words) {
                const u64 next = entry[count];
                const u32 next_method = static_cast<u32>((next >> 8) & 0xffff);
                if (static_cast<Kind>(next & 0xf) != Kind::Method || (next & HasSegment) != 0 ||
                    next_method - cb_data < 16) {
                    break;
                }
                const u32 next_argument = static_cast<u32>(next >> 32);
                if ((next & Direct) != 0) {
                    maxwell3d->ConsumeSink(*system);
                    maxwell3d->CallMethod(*system, next_method, next_argument, true);
                } else if (!maxwell3d->execution_mask[next_method]) {
                    maxwell3d->method_sink.emplace_back(next_method, next_argument);
                } else {
                    maxwell3d->ConsumeSink(*system);
                    maxwell3d->CallMethod(*system, next_method, next_argument,
                                          (next & IsLast) != 0);
                }
                ++count;
            }
            if (count > 1) {
                run_loop_entries += count - 1;
                Common::HotSwitch::Used(Common::HotSwitch::Id::RingRunLoop); // one per run
            }
            return count;
        }
        if (!engine->reports_fast_draw_breaks) {
            Nx2FastDraw::Break(Nx2FastDraw::Reason::OtherEngine);
        }
        // PERF-25: the time of each method the back runs (with the sink it consumes first).
        // DUFOLIUM_PROFILE_SAME_WRITES=1: the methods that trigger work, by the zones inside.
        const int tracked = Nx2Profile::Enabled() && Nx2Profile::g_time_same_writes &&
                                    back_engine_index == 0
                                ? Nx2Profile::TrackedMethodIndex(method)
                                : -1;
        if (tracked >= 0) [[unlikely]] {
            Nx2Profile::SplitMethodBegin();
        }
        const u64 method_start = Nx2Profile::Enabled() ? Nx2Profile::Ticks() : 0;
        if ((head & Direct) != 0) {
            Nx2Profile::Scope method_scope{Nx2Profile::Zone::Method};
            engine->ConsumeSink(*system);
            engine->CallMethod(*system, method, argument, true);
        } else if (!engine->execution_mask[method]) {
            engine->method_sink.emplace_back(method, argument);
        } else {
            Nx2Profile::Scope method_scope{Nx2Profile::Zone::Method};
            engine->ConsumeSink(*system);
            if ((head & HasSegment) != 0) {
                engine->current_dma_segment = entry[1];
            }
            engine->CallMethod(*system, method, argument, (head & IsLast) != 0);
        }
        if (tracked >= 0) [[unlikely]] {
            Nx2Profile::SplitMethodEnd(tracked, Nx2Profile::Ticks() - method_start);
        }
        if (method_start != 0) [[unlikely]] {
            AddMethodTime(method, method_start);
        }
        return (head & HasSegment) != 0 ? 2 : 1;
    }
    case Kind::Multi: {
        const u32 method = static_cast<u32>((head >> 8) & 0xffff);
        const u32 amount = static_cast<u32>(head >> 32);
        const size_t data = (head & HasSegment) != 0 ? 3 : 2;
        auto* const engine = back_engine;
        if (!engine->reports_fast_draw_breaks) {
            Nx2FastDraw::Break(Nx2FastDraw::Reason::OtherEngine);
        }
        const u64 method_start = Nx2Profile::Enabled() ? Nx2Profile::Ticks() : 0;
        {
            Nx2Profile::Scope method_scope{Nx2Profile::Zone::Method};
            engine->ConsumeSink(*system);
            if ((head & HasSegment) != 0) {
                engine->current_dma_segment = entry[2];
            }
            engine->CallMultiMethod(*system, method, reinterpret_cast<const u32*>(entry + data),
                                    amount, static_cast<u32>(entry[1]));
        }
        if (method_start != 0) [[unlikely]] {
            AddMethodTime(method, method_start);
        }
        return data + (amount + 1) / 2;
    }
    case Kind::Call: {
        if ((head & FastDrawNeutral) == 0) {
            Nx2FastDraw::Break(Nx2FastDraw::Reason::Call);
        }
        const size_t payload = static_cast<size_t>((head >> 8) & 0xffffff);
        reinterpret_cast<void (*)(const u64*)>(entry[1])(entry + 2);
        return 2 + payload;
    }
    }
    return 1;
}

void GpuSplit::AddMethodTime(u32 method, u64 method_start) {
    // PERF-25's per-method record; under PERF-32b in its own zone, for what profiling costs.
    if (Nx2Profile::BackEntries()) {
        Nx2Profile::Scope scope{Nx2Profile::Zone::ProfileBookkeeping};
        Nx2Profile::AddMethodTimeSlow(back_engine_index, method, Nx2Profile::Ticks() - method_start);
        return;
    }
    Nx2Profile::AddMethodTimeSlow(back_engine_index, method, Nx2Profile::Ticks() - method_start);
}

size_t GpuSplit::ExecuteZoned(const u64* entry, size_t words) {
    // PERF-32b: Execute in the zone of the entry's kind.
    const u64 head = entry[0];
    Nx2Profile::Zone zone = Nx2Profile::Zone::BackEntryOther;
    switch (static_cast<Kind>(head & 0xf)) {
    case Kind::Method: {
        const u32 method = static_cast<u32>((head >> 8) & 0xffff);
        zone = (head & Direct) == 0 && !back_engine->execution_mask[method]
                   ? Nx2Profile::Zone::BackEntrySink
                   : Nx2Profile::Zone::BackEntryMethod;
        break;
    }
    case Kind::Multi:
        zone = Nx2Profile::Zone::BackEntryMulti;
        break;
    case Kind::Call:
        zone = Nx2Profile::Zone::BackEntryCall;
        break;
    default:
        break;
    }
    Nx2Profile::Scope scope{zone};
    return Execute(entry, words);
}

void GpuSplit::BackLoop(std::stop_token stop_token) {
    const Common::CpuFrameTrace::Registration cpu_trace{Common::CpuFrameTrace::Role::GpuBack};
    Common::SetCurrentThreadName("GPUBack");
    const Common::TitleDefaults::GameThreadMark game_thread_mark;
    Nx2Crumbs::RegisterThread("GPUBack");
    on_back_thread = true;
    back_tp.store(ThreadPointer(), std::memory_order_relaxed);
    Nx2WaitReasons::role = Nx2WaitReasons::Role::Back; // PERF-34
    back_running.store(true, std::memory_order_release);
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Critical);
    Common::ApplyTestNice("back"); // DUFOLIUM_TEST_NICE (a test)
    Common::SetCurrentThreadToPrimeCore(0);
    if (Settings::values.pin_gpu_threads.GetValue()) {
        Common::PinCurrentThread(Common::PinnedRole::GpuBack);
    }
    system->RegisterHostThread();
    u64 read_position = 0;
    while (!stop_token.stop_requested()) {
        Nx2Profile::Report("GPU back thread");
        Nx2ThreadMeters::NoteCpu(Nx2ThreadMeters::CoreRole::Back);
        MaybeCpuReadTick(); // DUFOLIUM_PERF_CPU_READ_EARLY: woken for it, or between batches
        u64 available = published.load(std::memory_order_acquire);
        if (available == read_position) {
            Nx2Profile::Scope scope{Nx2Profile::Zone::SplitWait};
            std::optional<Nx2WaitReasons::Scope> idle_wait{std::in_place,
                                                           Nx2WaitReasons::Reason::BackIdle};
            // The front publishes what it holds after a few more words from now on.
            back_idle_at.store(read_position, std::memory_order_relaxed);
            const auto spin_start = g_acquire_counting ? std::chrono::steady_clock::now()
                                                       : std::chrono::steady_clock::time_point{};
            // The front usually sends more within microseconds: spin briefly before sleeping.
            {
                Common::Nx2ATrace::Scope trace{"BackIdleSpin"};
                for (u32 spins = 0; spins < 8192 && available == read_position &&
                                    !hook_requested.load(std::memory_order_relaxed) &&
                                    !cpu_read_requested.load(std::memory_order_relaxed);
                     ++spins) {
                    Pause();
                    available = published.load(std::memory_order_acquire);
                }
            }
            if (g_acquire_counting) {
                Count(g_acquire_stats.back_waits);
                Count(g_acquire_stats.back_spin_ns,
                      static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - spin_start)
                                           .count()));
            }
            if (available == read_position) {
                hook_requested.store(false, std::memory_order_seq_cst);
                // The front may already see everything consumed: Drain() waits for back_quiet
                // too, so the deferred submit can't overlap whatever the front does next.
                if (!back_quiet.load(std::memory_order_relaxed)) {
                    if (idle_hook != nullptr) {
                        Nx2Crumbs::Scope crumb{Nx2Crumbs::Phase::BackIdleHook};
                        idle_wait.reset(); // PERF-34: the hook is work, timed apart
                        {
                            Nx2WaitReasons::Scope hook_time{Nx2WaitReasons::Reason::BackIdleHook};
                            Common::Nx2ATrace::Scope trace{"BackIdleHook"};
                            idle_hook(idle_argument);
                        }
                        idle_wait.emplace(Nx2WaitReasons::Reason::BackIdle);
                    }
                    back_quiet.store(true, std::memory_order_release);
                }
                available = published.load(std::memory_order_acquire);
            }
            if (available == read_position) {
                // Publish bumps `wake` when it sees back_waiting: read it before the last look
                // at `published`, so a publish in between ends the wait at once.
                back_waiting.store(true, std::memory_order_seq_cst);
                const u32 seen = wake.load(std::memory_order_seq_cst);
                available = published.load(std::memory_order_seq_cst);
                // A request made after the hook ran (RequestIdleHook) runs it before sleeping.
                if (available == read_position && !stop_token.stop_requested() &&
                    !hook_requested.load(std::memory_order_seq_cst) &&
                    !cpu_read_requested.load(std::memory_order_seq_cst)) {
                    Count(g_acquire_stats.back_sleeps);
                    Nx2Crumbs::Scope crumb{Nx2Crumbs::Phase::BackWait};
                    Common::Nx2ATrace::Scope trace{"BackSleep"};
                    wake.wait(seen, std::memory_order_seq_cst);
                }
                back_waiting.store(false, std::memory_order_relaxed);
                continue;
            }
        }
        u64 last_store = read_position;
        Nx2Crumbs::Enter(Nx2Crumbs::Phase::BackExecute);
        // Before any entry runs, so a front that sees these entries consumed also sees this.
        back_quiet.store(false, std::memory_order_seq_cst);
        // PERF-32b: the loop's own time, apart from the entries (each in its kind's zone).
        const bool entry_zones = Nx2Profile::BackEntries();
        // DUFOLIUM_PERF_RING_RUN_LOOP (hot): read once per batch. Off while entries are profiled.
        run_loop_on = Common::HotSwitch::On(Common::HotSwitch::Id::RingRunLoop) && !entry_zones;

        std::optional<Nx2Profile::Scope> loop_scope;
        if (entry_zones) [[unlikely]] {
            loop_scope.emplace(Nx2Profile::Zone::BackLoop);
        }
        while (read_position != available) {
            const size_t index = read_position & RingMask;
            const size_t words = std::min<u64>(available - read_position, RingWords - index);
            const size_t size = entry_zones ? ExecuteZoned(&ring[index], words)
                                            : Execute(&ring[index], words);
            read_position += size != 0 ? size : RingWords - index;
            if (hook_requested.load(std::memory_order_relaxed) &&
                idle_hook != nullptr) [[unlikely]] {
                hook_requested.store(false, std::memory_order_seq_cst);
                idle_hook(idle_argument);
            }
            MaybeCpuReadTick(); // DUFOLIUM_PERF_CPU_READ_EARLY: at this entry boundary
            // Hand ring space back now and then while working through a long batch, and at once
            // when the front waits for this position (WaitForWriters).
            if ((read_position - last_store >= 4096 ||
                 read_position >= wait_target.load(std::memory_order_relaxed)) &&
                read_position != available) {
                consumed.store(read_position, std::memory_order_seq_cst);
                last_store = read_position;
                NotifyFront();
            }
        }
        consumed.store(read_position, std::memory_order_seq_cst);
        NotifyFront();
        loop_scope.reset();
    }
    back_running.store(false, std::memory_order_seq_cst);
    front_wake.fetch_add(1, std::memory_order_seq_cst);
    front_wake.notify_all();
}

void GpuSplit::ReportAcquire() {
    static u32 calls{};
    static auto next = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    if (++calls % 256 != 0) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now < next) {
        return;
    }
    next = now + std::chrono::seconds{10};
    auto& stats = g_acquire_stats;
    const auto take = [](std::atomic<u64>& counter) {
        return counter.exchange(0, std::memory_order_relaxed);
    };
    const u64 passed = take(stats.passed);
    const u64 by_queued = take(stats.by_queued);
    const u64 latched = take(stats.latched);
    const u64 drained = take(stats.drained);
    const u64 drain_operation = take(stats.drain_operation);
    const u64 drain_settings = take(stats.drain_settings);
    const u64 drain_word = take(stats.drain_word);
    const u64 drain_queued = take(stats.drain_queued);
    const u64 valve_drains = take(stats.valve_drains);
    const u64 polls = take(stats.polls);
    const u64 acquire_polls = take(stats.acquire_polls);
    const u64 list_polls = take(stats.list_polls);
    const u64 early_publishes = take(stats.early_publishes);
    const u64 settles = take(stats.settles);
    const u64 back_waits = take(stats.back_waits);
    const u64 back_sleeps = take(stats.back_sleeps);
    const double spin_ms = static_cast<double>(take(stats.back_spin_ns)) / 1e6;
    const std::string engine_releases =
        g_perf_engine_releases
            ? fmt::format("; engine releases queued {}", take(stats.engine_releases))
            : std::string{};
    LOG_INFO(HW_GPU,
             "Acquires: {} passed without a drain ({} by a queued release), {} resumed by a "
             "latch, {} drained ({} by the 1 ms valve; {} equal or mask, {} by the settings, {} "
             "unmapped or GPU-written word, {} queued release unknown or short), {} polls waited "
             "without a drain in 10 s; polls: {} of acquires, {} of GPU-written list copies; "
             "back: {} waits for work, {} slept, {:.1f} ms spinning; {} early publishes, {} idle "
             "hooks asked by polls{}",
             passed, by_queued, latched, drained, valve_drains, drain_operation, drain_settings,
             drain_word, drain_queued, polls, acquire_polls, list_polls, back_waits, back_sleeps,
             spin_ms, early_publishes, settles, engine_releases);
    const auto ms = [&take](std::atomic<u64>& ns) {
        return static_cast<double>(take(ns)) / 1e6;
    };
    const u64 handler_drains = take(stats.handler_drains);
    const double handler_ms = ms(stats.handler_drain_ns);
    const u64 handler_met = take(stats.handler_met);
    const u64 handler_unmet = take(stats.handler_unmet);
    const u64 poll_drains = take(stats.poll_drains);
    const double poll_ms = ms(stats.poll_drain_ns);
    const u64 poll_met = take(stats.poll_met);
    const u64 poll_unmet = take(stats.poll_unmet);
    const double hook_ms = ms(stats.hook_wait_ns);
    const u64 poll_read_resumes = take(stats.poll_read_resumes);
    const u64 poll_skips = take(stats.poll_skips);
    const u64 poll_skip_resumes = take(stats.poll_skip_resumes);
    const u64 poll_forced = take(stats.poll_forced);
    LOG_INFO(HW_GPU,
             "Acquire drains in 10 s: handler {} ({:.1f} ms; {} met right after, {} not), polls "
             "{} ({:.1f} ms; {} met right after, {} not); {:.1f} ms of acquire drains waited for "
             "the idle hook; polls resumed: {} by a latch, {} by a read after a drain, {} by a "
             "read without a drain; poll drains skipped {}, forced by the 1 ms limit {}",
             handler_drains, handler_ms, handler_met, handler_unmet, poll_drains, poll_ms,
             poll_met, poll_unmet, hook_ms, latched, poll_read_resumes, poll_skip_resumes,
             poll_skips, poll_forced);
    if (Tegra::g_nx2_event_wake) {
        const u64 front_polls = take(stats.front_polls);
        const u64 front_sleeps = take(stats.front_sleeps);
        const u64 front_woken = take(stats.front_woken);
        const u64 front_stored = take(stats.front_stored);
        const u64 front_found_polling = take(stats.front_found_polling);
        const u64 front_found_late = take(stats.front_found_late);
        LOG_INFO(HW_GPU,
                 "GPU thread waits for suspended channels in 10 s: {} spinning, {} in the OS, {} "
                 "ended by a wake, {} by a store to a semaphore word; channels that moved without "
                 "either: {} found while spinning, {} found late in the OS wait",
                 front_polls, front_sleeps, front_woken, front_stored, front_found_polling,
                 front_found_late);
    }
    if (g_perf_acquire_settled) {
        const u64 settled_passed = take(stats.settled_passed);
        const u64 settled_by_queued = take(stats.settled_by_queued);
        const u64 settled_unmet = take(stats.settled_unmet);
        const u64 settled_unknown = take(stats.settled_unknown);
        LOG_INFO(HW_GPU,
                 "Equal and mask acquires in 10 s (PERF_ACQUIRE_SETTLED): {} passed without a "
                 "drain ({} by a queued release), {} settled but unmet, {} unknown and drained",
                 settled_passed, settled_by_queued, settled_unmet, settled_unknown);
    }
    if (g_acquire_counting) {
        const u64 queued_lower = take(stats.handler_met_queued_lower);
        const u64 fence_ran = take(stats.handler_met_fence_ran);
        const u64 flush = take(stats.handler_met_flush);
        const u64 other = take(stats.handler_met_other);
        const u64 deferred = take(stats.handler_deferred);
        const u64 deferred_met = take(stats.handler_deferred_met);
        LOG_INFO(HW_GPU,
                 "Handler acquires met by their drain in 10 s (PERF-9): {} in memory but a queued "
                 "release didn't meet them, {} by a fence release the back ran meanwhile, {} only "
                 "through the caches' flush, {} in memory with no fence release (the CPU meanwhile "
                 "or an untracked release); {} suspended without a drain ({} a drain would have "
                 "met, verify)",
                 queued_lower, fence_ran, flush, other, deferred, deferred_met);
    }
    const u64 mismatches = take(stats.mismatches);
    const u64 unlanded = take(stats.unlanded);
    const u64 late = take(stats.late);
    const u64 verified = take(stats.verified);
    if (g_acquire_verify || mismatches != 0 || unlanded != 0 || late != 0) {
        LOG_WARNING(HW_GPU,
                    "Acquire verify: {} passed but not met after a drain, {} met by a "
                    "queued release not in memory after it, {} polls waited though a drain meets "
                    "them, of {} checked in 10 s",
                    mismatches, unlanded, late, verified);
    }
}

std::string GpuSplit::DebugState() const {
    const u64 consumed_now = consumed.load(std::memory_order_acquire);
    return fmt::format(
        "active {}, back running {}, written {}, published {}, consumed {} ({} words behind), "
        "back waiting {}, back idle at {}, front waiting {}, held flush {}, pending bypass {}, "
        "idle hook requested {}, CPU read requested {}, noted writes {}, semaphore writes {}",
        active, BackRunning(), write_position, published_local, consumed_now,
        write_position - consumed_now, back_waiting.load(std::memory_order_relaxed),
        back_idle_at.load(std::memory_order_relaxed), front_waiting.load(std::memory_order_relaxed),
        pending_flush != nullptr, pending_bypass, hook_requested.load(std::memory_order_relaxed),
        cpu_read_requested.load(std::memory_order_relaxed), pending_write_count,
        semaphore_writes.size());
}

} // namespace VideoCommon
