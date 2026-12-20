// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cstdlib>
#include <map>
#include <source_location>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>
#include <unordered_set>

#include "core/device_memory_manager.h"
#include "common/common_types.h"
#include "common/hot_switch.h"
#include "video_core/gpu_split.h"
#include "common/logging.h"
#include "common/cpu_features.h"
#include "common/thread_cpu_clock.h"
#include "common/hang_report.h"

// DUFOLIUM_GPU_PROFILE: time where the GPU thread spends its time. Each zone counts its own
// (exclusive) time, nested zones excluded; every 10 s the thread logs each zone's share.
namespace VideoCommon::Nx2Profile {

enum class Zone : u32 {
    Other, ///< GPU thread time outside every zone below (register writes, command parsing)
    Idle,
    PendingSleep,
    ResumePending,
    Push,
    Tick,
    Run,
    FlushInvalidate,
    Macro,
    Draw,
    Clear,
    Compute,
    FlushWork,
    PipelineLookup,
    Configure,
    SyncDescriptors,
    ReadHandles,
    FillImageViews,
    TextureBuffers,
    UpdateBuffers,
    DescriptorAcquire,
    BindStageBuffers,
    PushDescriptors,
    RenderTargets,
    ConfigureDraw,
    DynamicState,
    DrawRecord,
    TextureUpload,
    Fence,        ///< Fences made (SignalFence)
    FenceSkipped, ///< Empty fences not made
    Method,       ///< Engine method calls (what a split GPU thread's back half would run)
    SplitDrain,   ///< Split GPU thread: the front waits for the back (gpu_split.h)
    SplitWait,    ///< Split GPU thread: the back waits for work
    WriterWait,
    ListSubmitWait,
    ListGpuWait,
    // PERF-32b (DUFOLIUM_PROFILE_BACK_ENTRIES, BackEntries()): the split back's entries by kind,
    // their time outside the zones above (dispatch, method sink, profile bookkeeping).
    BackEntryMethod,    ///< An executed method (Execute's Kind::Method, not sunk)
    BackEntrySink,      ///< A state write kept in the method sink
    BackEntryMulti,     ///< A run of words (Kind::Multi)
    BackEntryCall,      ///< A deferred call (Kind::Call)
    BackEntryOther,     ///< An engine switch or the ring's wrap
    BackLoop,           ///< The back loop between entries (positions, wakes, the idle hook)
    ProfileBookkeeping, ///< The per-method time records (AddMethodTimeSlow and its clock read)
    FlushCaching, ///< A draw's MemoryManager::FlushCaching: constant buffer writes reach the caches
    Count,
};

inline constexpr std::array<const char*, static_cast<size_t>(Zone::Count)> zone_names{
    "other",         "idle",          "pending sleep",  "resume pending", "push",
    "tick",          "run",           "flush/inval",    "macro",          "draw",
    "clear",         "compute",       "flush work",     "pipeline lookup", "configure",
    "sync descriptors", "read handles", "fill image views", "texture buffers", "update buffers",
    "descriptor acquire", "bind stage buffers", "push descriptors", "render targets",
    "configure draw", "dynamic state", "draw record", "texture upload", "fence",
    "fence skipped", "method", "split drain", "split wait",
    "writer wait", "list submit wait", "list GPU wait",
    "back entry: method", "back entry: sink", "back entry: multi", "back entry: call",
    "back entry: other", "back loop", "profile bookkeeping", "flush caching",
};

/// DUFOLIUM_GPU_PROFILE=0 forces the profiler off, even with the nx2_gpu_profile setting on
/// (clean FPS laps on a config that has it on). Any other value turns it on.
inline bool ForcedOff() {
    const char* const value = std::getenv("DUFOLIUM_GPU_PROFILE");
    return value != nullptr && value[0] == '0';
}

inline bool EnvOn() {
    const char* const value = std::getenv("DUFOLIUM_GPU_PROFILE");
    return value != nullptr && value[0] != '0';
}

// A plain flag: Enabled() runs several times per method write (no guard to check).
inline bool g_enabled = EnvOn();

inline void NoteForcedOff() {
    static bool logged{};
    if (!logged) {
        logged = true;
        LOG_INFO(HW_GPU, "GPU profile forced off by env (DUFOLIUM_GPU_PROFILE=0)");
    }
}

/// Called by VideoCore::CreateGPU: static initialization runs before the frontend loads
/// nx2_switches.txt, so a switch set only there takes effect from that point on. Android's
/// frontend enables this from nx2_gpu_profile via SetEnabled before CreateGPU, so ReadSwitch only
/// turns profiling on (or, with DUFOLIUM_GPU_PROFILE=0, off).
inline void ReadSwitch() {
    if (ForcedOff()) {
        g_enabled = false;
        NoteForcedOff();
    } else if (EnvOn()) {
        g_enabled = true;
    }
}

inline bool Enabled() {
    return g_enabled;
}

/// PERF-32b: DUFOLIUM_PROFILE_BACK_ENTRIES=1 (with DUFOLIUM_GPU_PROFILE) times each of the split
/// back's entries by kind, and the loop between them, to break down its "other" time. Adds a
/// zone (two clock reads) per entry, which the zones it splits out then include.
inline bool BackEntries() {
    static const bool enabled = std::getenv("DUFOLIUM_PROFILE_BACK_ENTRIES") != nullptr;
    return enabled && Enabled();
}

inline void SetEnabled(bool enabled) {
    if (enabled && ForcedOff()) {
        enabled = false; // Logged by ReadSwitch, once logging is up
    }
    g_enabled = enabled;
}

// Nanoseconds; from the host's own counter where the wall clock reads it directly (the zones
// run ~150,000 times a second, and QueryPerformanceCounter cost ~5% of the GPU thread).
inline u64 Now() {
    return static_cast<u64>(Common::g_wall_clock.GetTimeNS().count());
}

// What the zones and drain waits measure in: the time stamp counter without the fences the wall
// clock reads it with (those fences cost ~10% of the GPU back thread with ~45,000 draws a
// second). Report converts it with the wall clock.
inline u64 Ticks() {
    return Now();
}

struct ThreadData {
    std::array<u64, static_cast<size_t>(Zone::Count)> exclusive_ns{};
    std::array<u64, static_cast<size_t>(Zone::Count)> count{};
    std::array<u64, 10> counters{}; ///< See Counter
    std::array<u64, static_cast<size_t>(DrainSite::Count)> drain_ns{};
    std::array<u64, static_cast<size_t>(DrainSite::Count)> drain_count{};
    u64 child_ns{};    ///< Time of the zones nested in the current one
    u64 window_start{};
    u64 window_start_ticks{};
    std::optional<u64> cpu_start_ns;
};

inline thread_local ThreadData t_data;

// The thread_local data is reached through a TLS descriptor call on Android (the library is
// dlopen'd): only the out-of-line paths below touch it, so a disabled profiler costs one load
// per zone (inlined, the descriptor call was hoisted above the Enabled() check: 6% of the GPU
// front thread in FrontWrite).
[[gnu::noinline]] inline u64 ScopeEnter() {
    const u64 parent = t_data.child_ns;
    t_data.child_ns = 0;
    return parent;
}

[[gnu::noinline]] inline void ScopeLeave(size_t index, u64 elapsed, u64 parent_child_ns) {
    auto& data = t_data;
    data.exclusive_ns[index] += elapsed - data.child_ns;
    ++data.count[index];
    data.child_ns = parent_child_ns + elapsed;
}

class Scope {
public:
    explicit Scope(Zone zone_) : zone{zone_}, enabled{Enabled()} {
        if (!enabled) [[likely]] {
            return;
        }
        parent_child_ns = ScopeEnter();
        start = Ticks();
    }

    ~Scope() {
        if (!enabled) [[likely]] {
            return;
        }
        ScopeLeave(static_cast<size_t>(zone), Ticks() - start, parent_child_ns);
    }

    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    Zone zone;
    bool enabled;
    u64 start{};
    u64 parent_child_ns{};
};

/// Amounts counted on the GPU thread, logged per second with the zones.
enum class Counter : u32 {
    DownloadBytes,  ///< Buffer data copied back from the host GPU at fences
    DownloadCopies, ///< Buffer ranges copied back
    DmaReadBytes,   ///< Guest memory the native MME read with DMA
    DownloadBytesOnDmaPages, ///< Of DownloadBytes: on pages the MME has DMA-read
    MethodWrites,   ///< 3D register writes (Maxwell3D::CallMethod below the macro range)
    SameValueWrites, ///< Of MethodWrites: the register already held the value
    AcquireChecks,  ///< Semaphore acquires evaluated
    AcquireWaits,   ///< Of AcquireChecks: not met yet (the channel waits)
    DescriptorFlushes, ///< GPU-written handle cbufs / descriptor pools downloaded before a draw
    DescriptorFlushBytes, ///< Bytes of those downloads
};

/// Method calls on this thread by method (3D registers on the back, macros on the front), and
/// same-value writes among them; MME DMA reads by the macro that made them. The most frequent
/// are logged with the zones.
inline thread_local std::array<u32, 0x2000> t_method_count{};
inline thread_local std::array<u32, 0x2000> t_method_same{};
inline thread_local std::array<u32, 0x2000> t_dma_reads{};
/// PERF-25: the split back's method time by method (3D) and by engine class, and counted sites
/// (a name and a line) with their bytes. Logged with the zones.
inline thread_local std::array<u64, 0x2000> t_method_ns{};
inline thread_local std::array<u32, 0x2000> t_method_calls{};
inline constexpr std::array<const char*, 7> engine_names{"3D", "compute", "DMA", "2D", "inline-to-memory", "timer", "other"};
inline thread_local std::array<u64, 7> t_engine_ns{};
inline thread_local std::array<u64, 7> t_engine_calls{};
struct SiteTotal {
    u64 count{};
    u64 bytes{};
    u64 ns{}; ///< SiteTimer's time
};
/// Key: (tag, file, line); either may be empty or 0.
inline thread_local std::map<std::tuple<std::string_view, std::string_view, u32>, SiteTotal> t_sites;

/// The 3D write being timed held the value already (CountMethodSlow sets it, AddMethodTimeSlow
/// takes it): same-value writes' time apart, [0] changed and [1] same.
/// Only with DUFOLIUM_PROFILE_SAME_WRITES=1 (with the profiler on): the bookkeeping is three
/// thread-local accesses a write, ~31 ms/s of back time at 3M writes/s (B131 against B129).
inline const bool g_time_same_writes = [] {
    const char* const value = std::getenv("DUFOLIUM_PROFILE_SAME_WRITES");
    return value != nullptr && value[0] == '1';
}();
inline thread_local bool t_method_was_same{};
inline thread_local std::array<u64, 2> t_same_ns{};
inline thread_local std::array<u64, 2> t_same_calls{};
/// With DUFOLIUM_PROFILE_SAME_WRITES=1: same-value writes' time by method, and the time of the
/// methods that trigger work (TrackedMethods) split by the zones that ran inside them.
inline thread_local std::array<u64, 0x2000> t_method_same_ns{};
inline constexpr std::array<u32, 4> TrackedMethods{0x585, 0x586, 0x674, 0x3dd};
struct MethodSplit {
    std::array<u64, static_cast<size_t>(Zone::Count)> zone_ns{};
    u64 total_ns{};
    u64 calls{};
};
inline thread_local std::array<MethodSplit, TrackedMethods.size()> t_method_split{};
inline thread_local std::array<u64, static_cast<size_t>(Zone::Count)> t_split_snapshot{};

[[nodiscard]] inline int TrackedMethodIndex(u32 method) {
    for (size_t i = 0; i < TrackedMethods.size(); ++i) {
        if (TrackedMethods[i] == method) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

/// Before a tracked method runs (profiler and DUFOLIUM_PROFILE_SAME_WRITES on).
[[gnu::noinline]] inline void SplitMethodBegin() {
    t_split_snapshot = t_data.exclusive_ns;
}

/// After it ran, its zone closed: what each zone gained inside it.
[[gnu::noinline]] inline void SplitMethodEnd(int index, u64 ns) {
    MethodSplit& split = t_method_split[static_cast<size_t>(index)];
    const auto& now = t_data.exclusive_ns;
    for (size_t zone = 0; zone < now.size(); ++zone) {
        split.zone_ns[zone] += now[zone] - t_split_snapshot[zone];
    }
    split.total_ns += ns;
    ++split.calls;
}

[[gnu::noinline]] inline void AddMethodTimeSlow(size_t engine, u32 method, u64 ns) {
    t_engine_ns[engine] += ns;
    ++t_engine_calls[engine];
    if (engine == 0 && method < t_method_ns.size()) {
        t_method_ns[method] += ns;
        ++t_method_calls[method];
        if (g_time_same_writes) [[unlikely]] {
            const size_t same = t_method_was_same ? 1 : 0;
            t_same_ns[same] += ns;
            ++t_same_calls[same];
            if (same != 0) {
                t_method_same_ns[method] += ns;
            }
            t_method_was_same = false;
        }
    }
}

/// PERF-25: a counted event at a named site (file and line, or a tag and 0), with its bytes.
[[gnu::noinline]] inline void CountSiteSlow(std::string_view tag, std::string_view file, u32 line,
                                            u64 bytes) {
    auto& total = t_sites[{tag, file, line}];
    ++total.count;
    total.bytes += bytes;
}

inline void CountSite(std::string_view name, u32 line, u64 bytes = 0) {
    if (Enabled()) [[unlikely]] {
        CountSiteSlow(name, {}, line, bytes);
    }
}

[[gnu::noinline]] inline void AddSiteTimeSlow(std::string_view tag, u64 ns) {
    auto& total = t_sites[{tag, {}, 0}];
    ++total.count;
    total.ns += ns;
}

/// PERF-27: times a scope as a counted site (count and ms/s), under the profile.
class SiteTimer {
public:
    explicit SiteTimer(std::string_view tag_) : tag{tag_}, start{Enabled() ? Ticks() : 0} {}
    ~SiteTimer() {
        if (start != 0) [[unlikely]] {
            AddSiteTimeSlow(tag, Ticks() - start);
        }
    }
    SiteTimer(const SiteTimer&) = delete;
    SiteTimer& operator=(const SiteTimer&) = delete;

private:
    std::string_view tag;
    u64 start;
};

/// PERF-25: counts the caller's file and line.
inline void CountSiteHere(u64 bytes = 0,
                          std::source_location location = std::source_location::current(),
                          std::string_view tag = {}) {
    if (Enabled()) [[unlikely]] {
        std::string_view file{location.file_name()};
        if (const size_t slash = file.find_last_of("/\\"); slash != std::string_view::npos) {
            file.remove_prefix(slash + 1);
        }
        CountSiteSlow(tag, file, location.line(), bytes);
    }
}

[[gnu::noinline]] inline void CountMethodSlow(u32 method, bool same) {
    if (method < t_method_count.size()) {
        ++t_method_count[method];
        t_method_same[method] += same ? 1 : 0;
    }
    if (g_time_same_writes) [[unlikely]] {
        t_method_was_same = same;
    }
}

inline void CountMethod(u32 method, bool same) {
    if (Enabled()) [[unlikely]] {
        CountMethodSlow(method, same);
    }
}

[[gnu::noinline]] inline void CountDmaReadSlow(u32 macro) {
    if (macro < t_dma_reads.size()) {
        ++t_dma_reads[macro];
    }
}

inline void CountDmaRead(u32 macro) {
    if (Enabled()) [[unlikely]] {
        CountDmaReadSlow(macro);
    }
}

inline std::string TopMethods(const std::array<u32, 0x2000>& counts,
                              const std::array<u32, 0x2000>* same, u64 window) {
    std::array<u32, 0x2000> order;
    for (u32 i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    constexpr size_t top = 24;
    std::partial_sort(order.begin(), order.begin() + top, order.end(),
                      [&counts](u32 a, u32 b) { return counts[a] > counts[b]; });
    std::string text;
    for (size_t i = 0; i < top && counts[order[i]] != 0; ++i) {
        const u32 method = order[i];
        text += fmt::format(" {:#x} {:.0f}/s", method,
                            static_cast<double>(counts[method]) * 1e9 / window);
        if (same != nullptr && (*same)[method] != 0) {
            text += fmt::format(" ({:.0f} same)", static_cast<double>((*same)[method]) * 1e9 / window);
        }
        text += ',';
    }
    if (!text.empty()) {
        text.pop_back();
    }
    return text;
}

/// Device pages (4 KiB) the native MME has DMA-read since start (GPU thread only; filled only
/// while profiling): which buffer downloads anything on the GPU thread reads back.
inline std::unordered_set<u64>& DmaReadPages() {
    static std::unordered_set<u64> pages;
    return pages;
}

[[gnu::noinline]] inline void AddSlow(Counter counter, u64 amount) {
    t_data.counters[static_cast<size_t>(counter)] += amount;
}

inline void Add(Counter counter, u64 amount) {
    if (Enabled()) [[unlikely]] {
        AddSlow(counter, amount);
    }
}

[[gnu::noinline]] inline void AddDrainSlow(DrainSite site, u64 elapsed) {
    const auto index = static_cast<size_t>(site);
    t_data.drain_ns[index] += elapsed;
    ++t_data.drain_count[index];
}

/// The front waited for the back since `start` (Ticks) for `site`.
inline void AddDrain(DrainSite site, u64 start) {
    if (Enabled()) [[unlikely]] {
        AddDrainSlow(site, Ticks() - start);
    }
}

/// DUFOLIUM_NULL_RENDER=1 (test, a hot switch; the picture is wrong while on): a 3D draw that
/// is not a mesh draw does only its buffer side (Configure's buffer cache work, the descriptor
/// slots and the texture handle words) and returns; image views, render targets, dynamic state,
/// queries and the recording are skipped. Back-thread time with it on, against off, is the
/// recording's share: what a render thread could take off the back. Read per draw (each draw
/// takes one path whole), so a flip applies from the next draw.
[[nodiscard]] inline bool NullRender() {
    return Common::HotSwitch::On(Common::HotSwitch::Id::NullRender);
}

/// DUFOLIUM_BACK_SPLIT_METER=1 (log only, restart; with DUFOLIUM_GPU_PROFILE): every 10 s the
/// back thread's zones grouped for a two-stage split (stage A: method decode and pipeline lookup,
/// touching no buffer, texture or query cache; macros run on the front already; stage B: the caches and recording), per frame, and
/// how often stage A would need memory stage B may still be writing.
[[nodiscard]] inline bool BackSplitMeter() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_BACK_SPLIT_METER");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}
/// Stage A's reads of guest memory stage B may still write (back thread, meter on): pipeline
/// lookups that missed the current pipeline's transitions (a new shader may be read and
/// translated from guest memory), and macro DMA reads of guest memory.
inline u64 g_split_slow_lookups{};
inline std::atomic<u64> g_split_mme_reads{}; ///< Counted on the front (macros run there)

inline std::string BackSplitMeterLine(const std::array<u64, static_cast<size_t>(Zone::Count)>& ns,
                                      const std::array<u64, static_cast<size_t>(Zone::Count)>& calls,
                                      u64 frames) {
    const auto sum = [&](std::initializer_list<Zone> zones) {
        u64 total = 0;
        for (const Zone zone : zones) {
            total += ns[static_cast<size_t>(zone)];
        }
        return total;
    };
    const u64 waits = sum({Zone::Idle, Zone::PendingSleep, Zone::SplitDrain, Zone::SplitWait,
                           Zone::WriterWait, Zone::ListSubmitWait, Zone::ListGpuWait});
    const u64 decode = sum({Zone::Other, Zone::Method, Zone::Macro, Zone::Push, Zone::Tick,
                            Zone::Run, Zone::BackEntryMethod, Zone::BackEntrySink,
                            Zone::BackEntryMulti, Zone::BackEntryCall, Zone::BackEntryOther,
                            Zone::BackLoop});
    const u64 lookup = sum({Zone::PipelineLookup});
    const u64 buffers = sum({Zone::UpdateBuffers, Zone::BindStageBuffers, Zone::FlushCaching});
    const u64 textures = sum({Zone::SyncDescriptors, Zone::ReadHandles, Zone::FillImageViews,
                              Zone::TextureBuffers, Zone::RenderTargets, Zone::TextureUpload});
    const u64 recording = sum({Zone::ConfigureDraw, Zone::DynamicState, Zone::DrawRecord,
                               Zone::PushDescriptors, Zone::DescriptorAcquire, Zone::FlushWork,
                               Zone::Fence, Zone::FenceSkipped});
    // Draw, clear and dispatch handling outside the zones above (query cache work is in here).
    const u64 draw_other = sum({Zone::Draw, Zone::Clear, Zone::Compute, Zone::Configure,
                                Zone::FlushInvalidate, Zone::ResumePending});
    const u64 profiler = sum({Zone::ProfileBookkeeping});
    const u64 stage_a = decode + lookup;
    const u64 stage_b = buffers + textures + recording + draw_other;
    const u64 busy = stage_a + stage_b;
    const double per_frame = frames != 0 ? 1.0 / static_cast<double>(frames) : 0.0;
    // Window ms (ticks are ns in the profile) per frame.
    const auto ms = [&](u64 value) { return static_cast<double>(value) / 1e6 * per_frame; };
    const u64 draws = calls[static_cast<size_t>(Zone::Draw)];
    const double per_draw = draws != 0 ? 1.0 / static_cast<double>(draws) : 0.0;
    std::string line = fmt::format(
        "Back split meter: {} frames | a frame: busy {:.2f} ms, waits {:.2f} ms, profiler {:.2f} "
        "ms | stage A {:.2f} ms (decode {:.2f}, pipeline lookup {:.2f}) | stage B {:.2f} ms "
        "(buffer cache {:.2f}, texture cache {:.2f}, recording and hand-off {:.2f}, draw, clear "
        "and dispatch handling incl. query cache {:.2f}) | cache-free share {:.0f}% | two-stage "
        "ceiling: {:.2f} ms a frame saved (busy minus the larger stage) | stage A reads stage B "
        "may write: {:.3f} slow pipeline lookups and {:.3f} macro DMA reads a draw ({:.0f} draws "
        "a frame)",
        frames, ms(busy), ms(waits), ms(profiler), ms(stage_a), ms(decode), ms(lookup),
        ms(stage_b), ms(buffers), ms(textures), ms(recording), ms(draw_other),
        busy != 0 ? 100.0 * static_cast<double>(stage_a) / static_cast<double>(busy) : 0.0,
        ms(busy - (std::max)(stage_a, stage_b)),
        static_cast<double>(g_split_slow_lookups) * per_draw,
        static_cast<double>(g_split_mme_reads.exchange(0, std::memory_order_relaxed)) * per_draw,
        static_cast<double>(draws) * per_frame);
    g_split_slow_lookups = 0;
    return line;
}

/// Called by the GPU thread (and the split's back thread) between commands: logs and resets
/// the totals every 10 s.
inline void Report(const char* thread_name = "GPU thread") {
    if (!Enabled()) {
        return;
    }
    auto& data = t_data;
    const u64 now = Now();
    if (data.window_start == 0) {
        data.window_start = now;
        data.window_start_ticks = Ticks();
        data.cpu_start_ns = Common::CurrentThreadCpuTimeNs();
        data.child_ns = 0;
        return;
    }
    const u64 window = now - data.window_start;
    if (window < 10'000'000'000ULL) {
        return;
    }
    const auto cpu_now = Common::CurrentThreadCpuTimeNs();
    const u64 now_ticks = Ticks();
    const u64 window_ticks = (std::max<u64>)(now_ticks - data.window_start_ticks, 1);
    // Time in no zone at all is the wall time minus the zones' totals.
    u64 zoned{};
    for (size_t i = 1; i < data.exclusive_ns.size(); ++i) {
        zoned += data.exclusive_ns[i];
    }
    data.exclusive_ns[0] = window_ticks > zoned ? window_ticks - zoned : 0;
    if (BackSplitMeter() && VideoCommon::GpuSplit::OnBackThread()) {
        static thread_local u64 presents_start = 0;
        const u64 presents = Common::HangReport::g_presents.load(std::memory_order_relaxed);
        const u64 frames = presents - std::exchange(presents_start, presents);
        LOG_INFO(HW_GPU, "{} ({})", BackSplitMeterLine(data.exclusive_ns, data.count, frames),
                 thread_name);
    }
    std::string line;
    for (size_t i = 0; i < data.exclusive_ns.size(); ++i) {
        if (data.exclusive_ns[i] == 0 && data.count[i] == 0) {
            continue;
        }
        // Per second of wall time: milliseconds spent and calls made.
        const double ms = static_cast<double>(data.exclusive_ns[i]) * 1000.0 / window_ticks;
        const double calls = static_cast<double>(data.count[i]) * 1e9 / window;
        line += fmt::format(" | {} {:.1f} ms ({:.0f}/s)", zone_names[i], ms, calls);
    }
    line += fmt::format(" | buffer downloads {:.0f} KiB in {:.0f} copies ({:.0f} KiB on pages "
                        "MME DMA reads) | MME DMA reads {:.0f} KiB",
                        static_cast<double>(data.counters[0]) * 1e9 / 1024.0 / window,
                        static_cast<double>(data.counters[1]) * 1e9 / window,
                        static_cast<double>(data.counters[3]) * 1e9 / 1024.0 / window,
                        static_cast<double>(data.counters[2]) * 1e9 / 1024.0 / window);
    line += fmt::format(" | 3D register writes {:.0f} ({:.0f} same value)",
                        static_cast<double>(data.counters[4]) * 1e9 / window,
                        static_cast<double>(data.counters[5]) * 1e9 / window);
    line += fmt::format(" | acquires {:.0f} ({:.0f} waited)",
                        static_cast<double>(data.counters[6]) * 1e9 / window,
                        static_cast<double>(data.counters[7]) * 1e9 / window);
    std::string drains;
    for (size_t i = 0; i < data.drain_count.size(); ++i) {
        if (data.drain_count[i] != 0) {
            drains += fmt::format(" {} {:.1f} ms ({:.0f}/s),", drain_site_names[i],
                                  static_cast<double>(data.drain_ns[i]) * 1000.0 / window_ticks,
                                  static_cast<double>(data.drain_count[i]) * 1e9 / window);
        }
    }
    if (!drains.empty()) {
        drains.pop_back();
        line += " | waits for the back by site:" + drains;
    }
    if (cpu_now && data.cpu_start_ns && *cpu_now >= *data.cpu_start_ns) {
        line += fmt::format(" | host_cpu_busy_ms_per_s={:.3f} window_wall_ms={:.3f}",
                            static_cast<double>(*cpu_now - *data.cpu_start_ns) * 1000.0 / window,
                            static_cast<double>(window) / 1e6);
    } else {
        line += fmt::format(" | host_cpu_busy_ms_per_s=unavailable window_wall_ms={:.3f}",
                            static_cast<double>(window) / 1e6);
    }
    if (data.counters[8] != 0) {
        LOG_INFO(HW_GPU, "{} GPU-written descriptor pools/handle cbufs downloaded before draws "
                         "({} KiB) in the last window",
                 data.counters[8], data.counters[9] >> 10);
    }
    const u64 unmapped_reads = Core::g_unmapped_device_reads.exchange(0, std::memory_order_relaxed);
    const u64 unmapped_bytes = Core::g_unmapped_device_read_bytes.exchange(0, std::memory_order_relaxed);
    if (unmapped_reads != 0) {
        LOG_INFO(HW_GPU, "{} unmapped device reads returned {} KiB of zeros in the last window",
                 unmapped_reads, unmapped_bytes >> 10);
    }
    LOG_INFO(HW_GPU, "{} per second:{}", thread_name, line);
    if (const std::string methods = TopMethods(t_method_count, &t_method_same, window); !methods.empty()) {
        LOG_INFO(HW_GPU, "{} methods per second:{}", thread_name, methods);
    }
    if (const std::string reads = TopMethods(t_dma_reads, nullptr, window); !reads.empty()) {
        LOG_INFO(HW_GPU, "{} MME DMA reads per second by macro:{}", thread_name, reads);
    }
    // PERF-25: the back's method time by engine class and the 3D methods that took the most.
    if (std::ranges::any_of(t_engine_calls, [](u64 calls) { return calls != 0; })) {
        std::string engines;
        for (size_t i = 0; i < t_engine_ns.size(); ++i) {
            if (t_engine_calls[i] != 0) {
                engines += fmt::format(" {} {:.1f} ms ({:.0f}/s),", engine_names[i],
                                       static_cast<double>(t_engine_ns[i]) * 1000.0 / window_ticks,
                                       static_cast<double>(t_engine_calls[i]) * 1e9 / window);
            }
        }
        std::array<u32, 0x2000> order;
        for (u32 i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        constexpr size_t top = 20;
        std::partial_sort(order.begin(), order.begin() + top, order.end(),
                          [](u32 a, u32 b) { return t_method_ns[a] > t_method_ns[b]; });
        std::string methods;
        for (size_t i = 0; i < top && t_method_ns[order[i]] != 0; ++i) {
            const u32 method = order[i];
            methods += fmt::format(" {:#x} {:.1f} ms ({:.0f}/s, {:.0f} ns each),", method,
                                   static_cast<double>(t_method_ns[method]) * 1000.0 / window_ticks,
                                   static_cast<double>(t_method_calls[method]) * 1e9 / window,
                                   static_cast<double>(t_method_ns[method]) /
                                       (std::max)(static_cast<double>(t_method_calls[method]), 1.0));
        }
        if (!engines.empty()) {
            engines.pop_back();
        }
        if (!methods.empty()) {
            methods.pop_back();
        }
        const auto each = [](u64 ns, u64 calls) {
            return static_cast<double>(ns) / (std::max)(static_cast<double>(calls), 1.0);
        };
        LOG_INFO(HW_GPU,
                 "{} method time per second by engine (PERF-25):{} | 3D methods by time:{} | 3D "
                 "writes of the value the register held: {:.1f} ms ({:.0f}/s, {:.0f} ns each), "
                 "other 3D writes: {:.1f} ms ({:.0f}/s, {:.0f} ns each); both include the "
                 "timer's own clock reads (0 without DUFOLIUM_PROFILE_SAME_WRITES=1)",
                 thread_name, engines, methods,
                 static_cast<double>(t_same_ns[1]) * 1000.0 / window_ticks,
                 static_cast<double>(t_same_calls[1]) * 1e9 / window,
                 each(t_same_ns[1], t_same_calls[1]),
                 static_cast<double>(t_same_ns[0]) * 1000.0 / window_ticks,
                 static_cast<double>(t_same_calls[0]) * 1e9 / window,
                 each(t_same_ns[0], t_same_calls[0]));
        if (g_time_same_writes) {
            // The clock's own cost, to net the lines above: a zone is two reads plus its
            // bookkeeping, a timed method one more read.
            constexpr u64 reads = 4096;
            const u64 read_start = Ticks();
            u64 sink = 0;
            for (u64 i = 0; i < reads; ++i) {
                sink += Ticks();
            }
            const u64 read_ns = Ticks() - read_start;
            const ThreadData kept = t_data;
            const u64 scope_start = Ticks();
            for (u64 i = 0; i < reads; ++i) {
                Scope scope{Zone::ProfileBookkeeping};
            }
            const u64 scope_ns = Ticks() - scope_start;
            t_data = kept;
            // Same-value writes by method, and their total without the tracked triggers.
            std::array<u32, 0x2000> same_order;
            for (u32 i = 0; i < same_order.size(); ++i) {
                same_order[i] = i;
            }
            constexpr size_t same_top = 10;
            std::partial_sort(
                same_order.begin(), same_order.begin() + same_top, same_order.end(),
                [](u32 a, u32 b) { return t_method_same_ns[a] > t_method_same_ns[b]; });
            std::string same_methods;
            for (size_t i = 0; i < same_top && t_method_same_ns[same_order[i]] != 0; ++i) {
                const u32 method = same_order[i];
                same_methods += fmt::format(
                    " {:#x} {:.1f} ms ({:.0f}/s same of {:.0f}/s timed),", method,
                    static_cast<double>(t_method_same_ns[method]) * 1000.0 / window_ticks,
                    static_cast<double>(t_method_same[method]) * 1e9 / window,
                    static_cast<double>(t_method_calls[method]) * 1e9 / window);
            }
            u64 rest_ns = t_same_ns[1];
            for (const u32 method : TrackedMethods) {
                rest_ns -= (std::min)(rest_ns, t_method_same_ns[method]);
            }
            std::string splits;
            for (size_t i = 0; i < TrackedMethods.size(); ++i) {
                const MethodSplit& split = t_method_split[i];
                if (split.calls == 0) {
                    continue;
                }
                const double calls = static_cast<double>(split.calls);
                splits += fmt::format(" | {:#x}: {:.0f}/s, {:.0f} ns each =", TrackedMethods[i],
                                      calls * 1e9 / window,
                                      static_cast<double>(split.total_ns) / calls);
                u64 in_zones = 0;
                std::array<size_t, static_cast<size_t>(Zone::Count)> zone_order;
                for (size_t zone = 0; zone < zone_order.size(); ++zone) {
                    zone_order[zone] = zone;
                    in_zones += split.zone_ns[zone];
                }
                std::ranges::sort(zone_order, [&split](size_t a, size_t b) {
                    return split.zone_ns[a] > split.zone_ns[b];
                });
                for (const size_t zone : zone_order) {
                    if (split.zone_ns[zone] * 200 < split.total_ns) {
                        break; // under 0.5% of the method
                    }
                    splits += fmt::format(" {} {:.0f},", zone_names[zone],
                                          static_cast<double>(split.zone_ns[zone]) / calls);
                }
                splits += fmt::format(
                    " outside every zone {:.0f}",
                    (static_cast<double>(split.total_ns) - static_cast<double>(in_zones)) /
                        calls);
            }
            LOG_INFO(HW_GPU,
                     "{} method detail (DUFOLIUM_PROFILE_SAME_WRITES=1): one clock read costs "
                     "{:.1f} ns and one empty zone {:.1f} ns here (check {}) | 3D same-value "
                     "writes by time:{} same-value writes without the tracked triggers: {:.1f} "
                     "ms | tracked methods by the zones inside them, ns a call (zones under "
                     "0.5% left out){}",
                     thread_name, static_cast<double>(read_ns) / static_cast<double>(reads),
                     static_cast<double>(scope_ns) / static_cast<double>(reads), sink & 1,
                     same_methods, static_cast<double>(rest_ns) * 1000.0 / window_ticks,
                     splits);
        }
    }
    if (!t_sites.empty()) {
        std::vector<std::pair<std::tuple<std::string_view, std::string_view, u32>, SiteTotal>> sites(
            t_sites.begin(), t_sites.end());
        std::ranges::sort(sites, [](const auto& a, const auto& b) {
            return a.second.count > b.second.count;
        });
        std::string text;
        for (size_t i = 0; i < sites.size() && i < 24; ++i) {
            const auto& [site, total] = sites[i];
            const auto& [tag, file, line] = site;
            text += fmt::format(" {}{}{}{}{} {:.0f}/s", tag, !tag.empty() && !file.empty() ? " " : "",
                                file, line != 0 ? ":" : "",
                                line != 0 ? fmt::format("{}", line) : std::string{},
                                static_cast<double>(total.count) * 1e9 / window);
            if (total.bytes != 0) {
                text += fmt::format(" ({:.0f} KiB/s)",
                                    static_cast<double>(total.bytes) * 1e9 / 1024.0 / window);
            }
            if (total.ns != 0) {
                text += fmt::format(" {:.1f} ms", static_cast<double>(total.ns) * 1000.0 /
                                                       static_cast<double>(window_ticks));
            }
            text += ',';
        }
        text.pop_back();
        LOG_INFO(HW_GPU, "{} counted sites per second (PERF-25):{}", thread_name, text);
    }
    t_method_ns = {};
    t_method_calls = {};
    t_same_ns = {};
    t_same_calls = {};
    t_method_same_ns = {};
    t_method_split = {};
    t_engine_ns = {};
    t_engine_calls = {};
    t_sites.clear();
    t_method_count = {};
    t_method_same = {};
    t_dma_reads = {};
    data = {};
    data.window_start = now;
    data.window_start_ticks = now_ticks;
    data.cpu_start_ns = cpu_now;
}

} // namespace VideoCommon::Nx2Profile
