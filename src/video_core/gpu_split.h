// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <ctime>
#include <string>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <type_traits>
#include <unordered_map>

#include "video_core/nx2_wait_reasons.h"
#include "common/hot_switch.h"
#include "common/common_types.h"
#include "video_core/nx2_fast_draw.h"

namespace Core {
class System;
}

namespace Tegra {
class MemoryManager;
}

namespace Tegra::Engines {
class EngineInterface;
}

namespace VideoCommon {

/// Why the split's front waited for its back (DUFOLIUM_GPU_PROFILE counts each).
enum class DrainSite : u32 {
    Other,
    FetchDrain,     ///< DUFOLIUM_FETCH_DRAIN: before every entry
    Acquire,        ///< A semaphore acquire reads the value the back may release
    SemaphoreFlush, ///< The acquired semaphore is in the buffer cache
    FenceRelease,   ///< The puller's acquires release the pending fences
    ListWriters,    ///< GPU-written command lists: the dispatches and copies sent before them
    ListSync,       ///< Command lists on draw-written pages: the work before the last host sync
    ListFlush,      ///< Command lists on GPU-written pages: drain and flush the pages
    MacroDmaRead,   ///< The front's macros read memory (MME DMA) the caches may still write
    MacroDmaWrites, ///< Those reads: the queued work that can write the words (WaitForWrites)
    MacroDmaFlush,  ///< Those words are in the buffer cache
    GpSyncFence,    ///< A GP entry's sync bit (sync_memory_operations)
    Map,            ///< GPU memory maps before later command reads
    FrontStart,     ///< The front takes an engine's macros over
    FrontVerify,    ///< DUFOLIUM_FRONT_VERIFY
    RingFull,       ///< The ring is full: the front waits for the back to make room
    BackRegister,   ///< A register a macro the back ran may have written (Maxwell3D)
    BackCode,       ///< The macro code changes under the macros the back has yet to run
    Count,
};

/// How semaphore acquires and the polls of suspended ones were decided, counted with
/// DUFOLIUM_GPU_PROFILE or DUFOLIUM_ACQUIRE_VERIFY and logged every 10 s (GpuSplit::ReportAcquire).
struct AcquireStats {
    std::atomic<u64> passed{};    ///< Acquires and polls met without a drain
    std::atomic<u64> by_queued{}; ///< Of passed: met by a release the back had not run yet
    std::atomic<u64> latched{};   ///< Polls resumed by a release the back ran (no drain)
    std::atomic<u64> drained{};   ///< Acquires and polls that drained the split
    std::atomic<u64> drain_operation{}; ///< Of drained: an equal or mask acquire
    std::atomic<u64> drain_settings{};  ///< ...the split or the accuracy settings ask for it
    std::atomic<u64> drain_word{};      ///< ...the word is unmapped or on a GPU-written page
    std::atomic<u64> drain_queued{};    ///< ...a queued release to it is unknown or doesn't meet it
    std::atomic<u64> valve_drains{}; ///< Of drained: polls of an unmet acquire, once per 1 ms
    std::atomic<u64> polls{};     ///< Polls that keep waiting without a drain
    std::atomic<u64> acquire_polls{}; ///< Polls of suspended channels waiting on an acquire
    std::atomic<u64> list_polls{};    ///< ...and on a command list copy the GPU writes
    std::atomic<u64> early_publishes{}; ///< Publishes to a back that waits for work (Commit)
    std::atomic<u64> settles{};   ///< Idle hooks asked of a back that ran everything (SettleIdleBack)
    std::atomic<u64> back_waits{};      ///< The back ran out of work
    std::atomic<u64> back_sleeps{};     ///< Of those: it went to sleep
    std::atomic<u64> back_spin_ns{};    ///< How long it spun for more work before that
    std::atomic<u64> mismatches{}; ///< VERIFY: passed, yet the word after a drain doesn't meet it
    std::atomic<u64> unlanded{};   ///< VERIFY: met by a queued release not in memory after a drain
    std::atomic<u64> late{};       ///< VERIFY: a poll kept waiting, yet a drain meets it
    std::atomic<u64> engine_releases{}; ///< PERF_ENGINE_RELEASES: engine fence releases queued
    // Acquire-site drains (DrainSite::Acquire) by where they come from: the acquire's own
    // handler or a poll of a suspended acquire (CanResumeAcquire), with whether the word met the
    // acquire right after the drain.
    std::atomic<u64> handler_drains{};
    std::atomic<u64> handler_drain_ns{};
    std::atomic<u64> handler_met{};
    std::atomic<u64> handler_unmet{};
    std::atomic<u64> poll_drains{};
    std::atomic<u64> poll_drain_ns{};
    std::atomic<u64> poll_met{};
    std::atomic<u64> poll_unmet{};
    std::atomic<u64> hook_wait_ns{}; ///< Of acquire drains: waiting for the back's idle hook
    std::atomic<u64> poll_read_resumes{}; ///< Polls resumed by a read after a drain
    std::atomic<u64> poll_skips{};        ///< PERF_POLL_DRAIN: polls that read without a drain
    std::atomic<u64> poll_skip_resumes{}; ///< ...and resumed on that read
    std::atomic<u64> poll_forced{};       ///< PERF_POLL_DRAIN: drains forced by the 1 ms limit
    std::atomic<u64> verified{}; ///< VERIFY: passes and skipped polls checked with a drain
    // PERF-5 (DUFOLIUM_PERF_EVENT_WAKE): how the GPU thread waited for suspended channels.
    std::atomic<u64> front_polls{};  ///< Spin waits (gpu_thread.cpp)
    std::atomic<u64> front_sleeps{}; ///< ...and OS waits
    std::atomic<u64> front_woken{};  ///< Of those: ended by a wake (Nx2PendingWake)
    std::atomic<u64> front_stored{}; ///< ...by a store to a word a channel waits on (WordStored)
    std::atomic<u64> front_found_polling{}; ///< Channels found moving by a timed-out spin wait
    std::atomic<u64> front_found_late{};    ///< ...and by a timed-out OS wait
    // PERF-9: greater-or-equal handler acquires MetWithoutDrain didn't pass, met by the drain.
    std::atomic<u64> handler_met_queued_lower{}; ///< In memory, a queued release didn't meet it
    std::atomic<u64> handler_met_fence_ran{};    ///< A fence release ran on the back meanwhile
    std::atomic<u64> handler_met_flush{};        ///< Only the read through the flush showed it
    std::atomic<u64> handler_met_other{};        ///< In memory after the drain, no fence release
    std::atomic<u64> handler_deferred{};     ///< HANDLER_NO_DRAIN: suspended without a drain
    std::atomic<u64> handler_deferred_met{}; ///< VERIFY: ...though a drain would have met them
    // DUFOLIUM_PERF_ACQUIRE_SETTLED: equal and mask acquires and polls decided on what their
    // word holds once the back ran everything sent (puller.cpp SettledWord).
    std::atomic<u64> settled_passed{};   ///< Met without a drain
    std::atomic<u64> settled_by_queued{}; ///< ...of them by a release still queued on the back
    std::atomic<u64> settled_unmet{};    ///< Settled, didn't meet it: drained or polled as before
    std::atomic<u64> settled_unknown{};  ///< The front can't tell the settled value: drained
};
/// DUFOLIUM_PERF_HANDLER_NO_DRAIN=1 (PERF-9), read at the split's start: a greater-or-equal
/// acquire no known release can meet suspends at once instead of draining the back first.
/// DUFOLIUM_FRONT_WAKE_STATS=1 (log only): the front's sleeps in Backoff (waiting for the back
/// to consume), the back's wakes and how long the front took to run again after one.
struct FrontWakeStats {
    bool on{};
    std::atomic<u64> notify_ns{}; ///< when the back last woke a sleeping front
    u64 sleeps{};
    u64 woken{};      ///< sleeps ended by a wake the back stamped
    u64 reached{};    ///< ... and the wait's target was consumed
    u64 sleep_ns{};
    u64 latency_ns{};
    std::array<u64, 16> latency_us_log2{}; ///< [i]: latency in [2^(i-1), 2^i) us
    /// Whole front waits for the back (WaitFor and Drain, spins included), by site.
    std::array<u64, static_cast<size_t>(DrainSite::Count)> drains{};
    std::array<u64, static_cast<size_t>(DrainSite::Count)> drain_ns{};
    /// Of drain_ns: after everything was consumed, waiting for the back's idle hook.
    std::array<u64, static_cast<size_t>(DrainSite::Count)> hook_ns{};
    u64 next_log_ns{};
    std::atomic<std::thread::id> front_id{}; ///< set in MaybeStart (front thread)
};
inline FrontWakeStats g_front_wake_stats;
[[nodiscard]] inline u64 FrontWakeNowNs() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<u64>(ts.tv_sec) * 1'000'000'000ULL + static_cast<u64>(ts.tv_nsec);
}

inline bool g_perf_handler_no_drain{};
/// DUFOLIUM_PERF_ACQUIRE_SETTLED=1, read at the split's start: an equal or mask acquire whose
/// word's value once the back ran everything sent the front can tell (the last release queued to
/// it with nothing else sent after, or memory once every write that may reach it ran) passes on
/// that value without draining the split.
inline bool g_perf_acquire_settled{};
inline AcquireStats g_acquire_stats;
/// Whether g_acquire_stats counts (DUFOLIUM_GPU_PROFILE or DUFOLIUM_ACQUIRE_VERIFY), as of the
/// split's last start.
inline bool g_acquire_counting{};
/// DUFOLIUM_ACQUIRE_VERIFY=1: acquires decided without a drain drain anyway and compare.
inline bool g_acquire_verify{};
/// DUFOLIUM_PERF_ENGINE_RELEASES=1, read at the split's start: the front queues the 3D and compute
/// engines' fence releases (short payload reports) it sends, as it does the puller's, so an
/// acquire they meet passes without a drain (QueueEngineRelease in puller.h). Off: nothing runs.
inline bool g_perf_engine_releases{};
/// DUFOLIUM_PERF_POLL_DRAIN, read at the split's start: whether a poll of a suspended acquire may
/// read the word as memory holds it instead of draining the back (Puller::CanResumeAcquire). It
/// drains at least once a millisecond either way. 0 (default): every poll drains. 1: drains when
/// work was sent since its last drain and a release to the word is known queued or the back has
/// work left. 2: drains only for a release to the word the front knows is queued.
inline u32 g_perf_poll_drain{};

inline void Count(std::atomic<u64>& counter, u64 amount = 1) {
    if (g_acquire_counting) {
        counter.fetch_add(amount, std::memory_order_relaxed);
    }
}

inline constexpr std::array<const char*, static_cast<size_t>(DrainSite::Count)> drain_site_names{
    "other",           "fetch drain",   "acquire",    "semaphore flush", "fence release",
    "list writers",    "list sync",     "list flush", "macro dma read",  "macro dma writes",
    "macro dma flush", "gp sync fence", "map",        "front start",     "front verify",
    "ring full",
};

// Splits the GPU thread in two (NX2_GPU_THREAD_SPLIT.md). The GPU thread (the front) takes the
// CPU's commands, parses command lists and runs the puller; engine method calls and everything
// behind them (register state, macros, draws, the rasterizer and its caches) run in order on a
// second thread (the back), fed through a single-producer single-consumer ring. Work the front
// would do on back-owned state is deferred into the same ring; the front waits for the back to
// catch up (Drain) only where it needs a result from that state, e.g. a semaphore it acquires.
// On for Switch 2 titles with the 3D and compute engines' macros on the front, against copies of
// the registers they read (Maxwell3D and KeplerCompute Front*), which sends the writes they make.
// DUFOLIUM_SPLIT=1 keeps the macros on the back; DUFOLIUM_SPLIT=0 runs everything on one thread.
class GpuSplit {
public:
    static GpuSplit& Get() {
        return instance;
    }

    /// Whether the front sends work to the back (front thread only).
    [[nodiscard]] bool Active() const {
        return active;
    }
    /// How often the split started: state the front copied during an earlier start is stale.
    [[nodiscard]] u32 Starts() const {
        return starts;
    }
    /// Whether the front runs the engines' macros (DUFOLIUM_SPLIT=2).
    [[nodiscard]] bool FrontMacros() const {
        return front_macros;
    }

    /// The calling thread's thread pointer (a register read, no TLS descriptor call).
    [[nodiscard]] static uintptr_t ThreadPointer() noexcept {
        return reinterpret_cast<uintptr_t>(__builtin_thread_pointer());
    }
    /// Whether the calling thread is the back.
    [[nodiscard]] static bool OnBackThread() {
        if (Common::HotSwitch::On(Common::HotSwitch::Id::ThreadIdNoTls)) {
            Common::HotSwitch::Used(Common::HotSwitch::Id::ThreadIdNoTls);
            return ThreadPointer() == back_tp.load(std::memory_order_relaxed);
        }
        return on_back_thread;
    }
    /// Marks the calling thread as the GPU thread (the front, or the only one without the split).
    static void MarkGpuThread() {
        on_gpu_thread = true;
        gpu_tp.store(ThreadPointer(), std::memory_order_relaxed);
        Nx2WaitReasons::role = Nx2WaitReasons::Role::Front; // PERF-34
    }
    /// Whether the calling thread owns the Vulkan scheduler: the back while it runs, else the
    /// GPU thread. Other threads (CPU cores, services) must not record or submit work.
    [[nodiscard]] static bool OwnsScheduler() {
        if (Common::HotSwitch::On(Common::HotSwitch::Id::ThreadIdNoTls)) {
            Common::HotSwitch::Used(Common::HotSwitch::Id::ThreadIdNoTls);
            return ThreadPointer() == (Get().BackRunning() ? back_tp : gpu_tp)
                                          .load(std::memory_order_relaxed);
        }
        return Get().BackRunning() ? on_back_thread : on_gpu_thread;
    }
    /// DUFOLIUM_PERF_THREAD_ID_NO_TLS=1 (a hot switch, Common::HotSwitch): OnBackThread and
    /// OwnsScheduler compare thread pointers with the back's and the GPU thread's instead of
    /// reading thread_locals, which this dlopen'd library reaches through a TLS descriptor call
    /// (Maxwell3D::CallMethod asks on every method).
    static inline std::atomic<uintptr_t> back_tp{};
    static inline std::atomic<uintptr_t> gpu_tp{};
    /// Draw state belongs to the split back thread, or the sole GPU scheduler owner.
    [[nodiscard]] static bool CanReuseDrawState() {
        return OnBackThread() || OwnsScheduler();
    }
    /// Called on the back before it sleeps waiting for work (the rasterizer submits deferred work).
    void SetIdleHook(void (*hook)(void*), void* argument) {
        idle_hook = hook;
        idle_argument = argument;
    }
    /// Any thread: whether the back thread runs (false before it starts and once it stopped).
    [[nodiscard]] bool BackRunning() const {
        return back_running.load(std::memory_order_acquire);
    }
    /// DUFOLIUM_PERF_CPU_READ_EARLY: the GPU's hook that runs the guest
    /// CPU reads' flushes at the head of its sync requests (GPU::Impl::TickCpuReads). Set while
    /// the renderer is bound.
    void SetCpuReadHook(void (*hook)(void*), void* argument) {
        cpu_read_hook.store(nullptr, std::memory_order_seq_cst);
        cpu_read_argument = argument;
        cpu_read_hook.store(hook, std::memory_order_seq_cst);
    }
    /// Any thread: a guest CPU read's flush was just requested. The back runs it at its next entry
    /// boundary instead of after the front's backlog, or wakes to run it if it waits for work.
    void RequestCpuReadTick() {
        cpu_read_requested.store(true, std::memory_order_seq_cst);
        if (back_waiting.load(std::memory_order_seq_cst)) {
            wake.fetch_add(1, std::memory_order_seq_cst);
            wake.notify_one();
        }
    }
    /// DUFOLIUM_PERF_SUBMIT_ON_SUSPEND (hot switch, default off), front: every channel waits on
    /// a semaphore, so nothing new reaches the back until one resumes. Has the back's idle hook
    /// submit what it recorded (the renderer takes submit_on_suspend there), so a release that
    /// waits for the host GPU's work does not wait for a later submit as well: B134 at =0 had
    /// both threads idle 19/36/86 ms a second in waits begun with unsubmitted work on the back.
    /// With entries still queued the back reaches its hook after them by itself.
    void RequestSubmitOnSuspend() {
        if (!active) {
            return;
        }
        submit_on_suspend.store(true, std::memory_order_release);
        if (consumed.load(std::memory_order_acquire) == write_position) {
            // The hook ran when the back went idle: have it run again.
            back_quiet.store(false, std::memory_order_release);
            RequestIdleHook();
        }
    }
    /// Renderer, in the idle hook: whether a submit on suspend was asked for since the last call.
    [[nodiscard]] bool TakeSubmitOnSuspend() {
        return submit_on_suspend.load(std::memory_order_relaxed) &&
               submit_on_suspend.exchange(false, std::memory_order_acq_rel);
    }
    /// Any thread: has the back call the idle hook soon, between entries or at once if it sleeps.
    void RequestIdleHook() {
        hook_requested.store(true, std::memory_order_seq_cst);
        wake.fetch_add(1, std::memory_order_seq_cst);
        wake.notify_one();
    }

    /// Starts the back thread once the split is wanted (DUFOLIUM_SPLIT=1, a Switch 2 title,
    /// commands read without cache flushes). Called by the front between commands.
    void MaybeStart(Core::System& system);
    void Stop();

    /// Any thread, for a hang report (log only): the ring positions and flags, read without
    /// locks, so a busy split may show a mix of moments.
    [[nodiscard]] std::string DebugState() const;

    /// What the sender of an entry tells about the guest memory the back writes running it, for
    /// the front's reads of guest memory (WaitForWrites).
    enum class Writes : u8 {
        Anywhere, ///< Unknown: a read anywhere waits for the entry
        Noted,    ///< Nothing, or what the sender notes right after sending it (NoteWrite)
    };

    /// An engine method write, executed as DmaPusher would (method sink, ConsumeSink, call).
    /// `segment`: the engine's current_dma_segment for the call, when the engine reads it.
    void Method(Tegra::Engines::EngineInterface* engine, u32 method, u32 argument, bool is_last,
                const GPUVAddr* segment, Writes writes = Writes::Anywhere) {
        SelectEngine(engine);
        const size_t words = segment != nullptr ? 2 : 1;
        u64* const entry = Reserve(words);
        entry[0] = static_cast<u64>(Kind::Method) | (is_last ? IsLast : 0) |
                   (segment != nullptr ? HasSegment : 0) | (u64{method & 0xffff} << 8) |
                   (u64{argument} << 32);
        if (segment != nullptr) {
            entry[1] = *segment;
        }
        Commit(words);
        if (writes == Writes::Anywhere) {
            NoteAnyWrite();
        }
    }
    void MultiMethod(Tegra::Engines::EngineInterface* engine, u32 method, const u32* words,
                     u32 amount, u32 methods_pending, const GPUVAddr* segment,
                     Writes writes = Writes::Anywhere);
    /// A write made by a macro: CallMethod without the method sink, as the engines' macros do.
    void MacroWrite(Tegra::Engines::EngineInterface* engine, u32 method, u32 argument,
                    Writes writes = Writes::Anywhere) {
        SelectEngine(engine);
        u64* const entry = Reserve(1);
        entry[0] = static_cast<u64>(Kind::Method) | IsLast | Direct | (u64{method & 0xffff} << 8) |
                   (u64{argument} << 32);
        Commit(1);
        if (writes == Writes::Anywhere) {
            NoteAnyWrite();
        }
    }

    /// Defer flag: the call doesn't end fast draw reuse (nx2_fast_draw.h).
    static constexpr u64 FastDrawNeutral = 1 << 7;

    /// PERF-32: work the front holds back (a draw macro's tail, nx2_mme_hle.h). `flush` runs once,
    /// on the front, before the next entry is sent (unless sent under a PendingBypass) and before
    /// the front waits for the back; it sends what is held as it would have run.
    void SetPendingFlush(void (*flush)(void*), void* argument) {
        pending_flush = flush;
        pending_argument = argument;
    }
    void ClearPendingFlush() {
        pending_flush = nullptr;
    }
    void FlushPending() {
        if (pending_flush != nullptr) [[unlikely]] {
            RunPendingFlush();
        }
    }
    /// Entries sent while one lives don't flush what is held: the sender knows they can't see it.
    class PendingBypass {
    public:
        explicit PendingBypass(GpuSplit& split_) : split{split_}, previous{split_.pending_bypass} {
            split.pending_bypass = true;
        }
        ~PendingBypass() {
            split.pending_bypass = previous;
        }
        PendingBypass(const PendingBypass&) = delete;
        PendingBypass& operator=(const PendingBypass&) = delete;

    private:
        GpuSplit& split;
        bool previous;
    };

    /// Runs `func` on the back after everything sent before it. Must be trivially copyable.
    /// `flags`: FastDrawNeutral when `func` can't change what a draw resolves to.
    template <typename Func>
    void Defer(const Func& func, u64 flags = 0, Writes writes = Writes::Anywhere) {
        static_assert(std::is_trivially_copyable_v<Func> && alignof(Func) <= alignof(u64));
        constexpr size_t payload = (sizeof(Func) + sizeof(u64) - 1) / sizeof(u64);
        u64* const entry = Reserve(2 + payload);
        entry[0] = static_cast<u64>(Kind::Call) | flags | (u64{payload} << 8);
        entry[1] = reinterpret_cast<u64>(&CallThunk<Func>);
        std::memcpy(entry + 2, &func, sizeof(Func));
        Commit(2 + payload);
        if (writes == Writes::Anywhere) {
            NoteAnyWrite();
        }
    }
    /// Defer, calling `func` with a copy of `words` (a std::span<const u32>).
    template <typename Func>
    void DeferWords(const Func& func, std::span<const u32> words,
                    Writes writes = Writes::Anywhere, u64 flags = 0) {
        static_assert(std::is_trivially_copyable_v<Func> && alignof(Func) <= alignof(u64));
        constexpr size_t function_words = (sizeof(Func) + sizeof(u64) - 1) / sizeof(u64);
        const size_t payload = function_words + 1 + (words.size() + 1) / 2;
        u64* const entry = Reserve(2 + payload);
        entry[0] = static_cast<u64>(Kind::Call) | flags | (u64{payload} << 8);
        entry[1] = reinterpret_cast<u64>(&CallWordsThunk<Func>);
        std::memcpy(entry + 2, &func, sizeof(Func));
        entry[2 + function_words] = words.size();
        if (!words.empty()) {
            entry[1 + payload] = 0; // Padding after an odd count
            std::memcpy(entry + 3 + function_words, words.data(), words.size_bytes());
        }
        Commit(2 + payload);
        if (writes == Writes::Anywhere) {
            NoteAnyWrite();
        }
    }
    void DeferFunction(std::function<void()>&& func);
    /// Runs `func` on the back and waits for it: for work on back-owned state, such as a buffer
    /// cache download that records into the Vulkan scheduler. A drained back still submits from
    /// its idle hook, so the front never touches that state itself.
    template <typename Func>
    void Run(const Func& func, DrainSite site = DrainSite::Other) {
        if (on_back_thread || !active) {
            if (!on_back_thread) {
                Nx2FastDraw::BreakUnsplit(Nx2FastDraw::Reason::Call);
            }
            func();
            return;
        }
        Defer(func);
        Drain(site);
    }

    /// DUFOLIUM_SPLIT_CHECK=1 (debug): reports, with its stack, a thread other than the back
    /// using back-owned state (the Vulkan scheduler) while the back runs entries.
    static inline bool check_owner{};
    static void CheckOwner(const char* where);

    /// Makes what was sent visible to the back.
    void Publish();
    /// The front has nothing to send while it polls suspended channels. A back that ran everything
    /// runs its idle hook (the deferred submit) and sleeps now instead of spinning for more, as it
    /// did when every poll drained (Drain asks for the hook), but without the wait.
    void SettleIdleBack() {
        if (hook_requested.load(std::memory_order_relaxed) || BackQuiet() ||
            consumed.load(std::memory_order_acquire) != write_position) {
            return;
        }
        Count(g_acquire_stats.settles);
        RequestIdleHook();
    }
    /// Logs g_acquire_stats every 10 s (front, while they count).
    void ReportAcquire();
    /// Waits until the back executed everything sent so far and has run its idle hook, so the
    /// caller may use the Vulkan scheduler.
    void Drain(DrainSite site = DrainSite::Other);
    /// The ring position after the entries sent so far, for WaitUntil.
    [[nodiscard]] u64 Position() const {
        return write_position;
    }
    /// Waits until the back executed the entries sent before `position`. Returns whether any of
    /// them was still queued.
    bool WaitUntil(u64 position, DrainSite site) {
        return WaitFor((std::min)(position, write_position), site);
    }

    /// Compute or copy work was just sent: what can write GPU-written command lists.
    void NoteWriter() {
        last_writer_position = write_position;
    }
    /// Work that writes the device range [begin, begin + size) of guest memory on the back was
    /// just sent (a 3D report, an inline upload). For macro DMA read snapshots.
    void NoteMemoryWrite(u64 begin, u64 size) {
        last_memory_writer_position = write_position;
        pending_writes[pending_write_count++ % pending_writes.size()] = {
            .begin = begin, .end = begin + size, .position = write_position};
    }
    /// Memory-writing work whose range the front does not know was just sent (KeplerMemory and
    /// Fermi2D methods, puller semaphore releases): it ends every snapshot.
    /// Recorded one past the current position: a write run on the back right away (Run) sends
    /// nothing, and must still end a snapshot taken at this position.
    void NoteUnrangedWriter() {
        last_memory_writer_position = write_position + 1;
        last_unranged_position = write_position + 1;
    }
    /// Whether the back has run every entry sent so far that writes guest memory (noted ranges,
    /// unranged writers, compute and copies, Writes::Anywhere). PERF-71's gate.
    [[nodiscard]] bool MemoryWritesRan() const {
        const u64 last = (std::max)({last_memory_writer_position, last_writer_position,
                                     last_unranged_position, last_any_write});
        return consumed.load(std::memory_order_acquire) >= (std::min)(last, write_position);
    }
    /// The ring position of everything sent so far.
    [[nodiscard]] u64 SentPosition() const {
        return write_position;
    }
    /// Whether the back has entries sent so far left to run (front).
    /// The position by which the back has run every entry sent that may write guest memory
    /// anywhere (Writes::Anywhere).
    [[nodiscard]] u64 AnyWritesPosition() const {
        return (std::min)(last_any_write, write_position);
    }
    /// The position the back has run up to.
    [[nodiscard]] u64 RanPosition() const {
        return consumed.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool BackBehind() const {
        return consumed.load(std::memory_order_acquire) != write_position;
    }
    /// Whether work sent after position `since` may write device bytes [begin, begin + size):
    /// compute or copies (any range), unranged writers, or a noted write overlapping the range.
    /// Also true when more writes were noted since than are remembered.
    [[nodiscard]] bool MayBeWrittenSince(u64 since, u64 begin, u64 size) const {
        if (last_writer_position > since || last_unranged_position > since) {
            return true;
        }
        if (last_memory_writer_position <= since) {
            return false;
        }
        const u64 end = begin + size;
        const u64 remembered = (std::min<u64>)(pending_write_count, pending_writes.size());
        for (u64 scanned = 0; scanned < remembered; ++scanned) {
            const PendingWrite& write =
                pending_writes[(pending_write_count - 1 - scanned) % pending_writes.size()];
            if (write.position <= since) {
                return false;
            }
            if (write.begin < end && begin < write.end) {
                return true;
            }
        }
        return remembered == pending_writes.size();
    }
    /// Waits until the back executed the compute and copy work sent so far (not what came after).
    /// Returns whether any of it was still queued.
    bool WaitForWriters();
    /// A host-level wait was just sent (a syncpoint acquire, a host WFI, a GP entry with its sync
    /// bit; semaphore acquires drain, or note it when a release still queued meets them): the
    /// guest's GPU work before it is complete before the commands after it are fetched.
    void NoteSync() {
        last_sync_position = write_position;
        synced_writer_position = last_writer_position;
    }
    /// Waits until the back executed the work sent before the last NoteSync. Returns whether any
    /// of it was still queued.
    bool WaitForSync();
    /// A semaphore release was just sent: once the back ran it, the word at `device_address` holds
    /// `payload`, or a value the front can't tell (`known` false: a reduction, a counter report).
    void NoteSemaphoreWrite(u64 device_address, u32 payload, bool known);
    struct QueuedSemaphoreWrite {
        u32 payload;
        bool known;
    };
    /// The last write sent to the semaphore word at `device_address`, if the back may not have run
    /// it yet.
    [[nodiscard]] std::optional<QueuedSemaphoreWrite> QueuedSemaphoreWriteAt(
        u64 device_address) const;
    /// The entry just sent (Writes::Noted) writes [address, address + size) of `memory`.
    void NoteWrite(const Tegra::MemoryManager& memory, GPUVAddr address, u64 size);
    /// The entry just sent may write guest memory anywhere.
    void NoteAnyWrite() {
        last_any_write = write_position;
    }
    /// Waits until the back executed every entry sent so far that can write guest memory in
    /// [address, address + size) of `memory`, not the others. Returns whether one was queued.
    /// Writes are placed by the device memory the GPU addresses map to when noted and read: GPU
    /// maps drain the split first (GPU::MapInOrder), the unmaps it is sent count as anywhere.
    bool WaitForWrites(const Tegra::MemoryManager& memory, GPUVAddr address, u64 size);
    /// Waits until the back executed the compute and copy work sent before the last NoteSync:
    /// the writers a command list fetched now is ordered after. Returns whether any of it was
    /// still queued.
    bool WaitForSyncedWriters();

private:
    friend struct GpuSplitTestAccess;

    enum class Kind : u64 {
        Wrap,   ///< The rest of the ring is unused: continue at its start
        Engine, ///< The engine the next methods go to: word 1
        Method, ///< Bits 8-23 method, 32-63 argument; flags IsLast, HasSegment (word 1)
        Multi,  ///< Bits 8-23 method, 32-63 amount; word 1 methods pending, [segment], words
        Call,   ///< Bits 8-31 payload size in words; word 1 thunk, then the payload
    };
    static constexpr u64 IsLast = 1 << 4;
    static constexpr u64 HasSegment = 1 << 5;
    static constexpr u64 Direct = 1 << 6; ///< Method: call it even if not executable (macros)

    static constexpr size_t RingWords = size_t{1} << 20; // 8 MiB
    static constexpr size_t RingMask = RingWords - 1;
    static constexpr u32 MaxMultiWords = 8192;
    static constexpr size_t PublishEvery = 256;
    /// Words a back waiting for work gets without a publish_every (Commit).
    static constexpr size_t PublishAfterWait = 8;

    /// NoteWrite places writes by 256-byte granule of device memory, up to MaxNotedBytes long
    /// (longer ones count as anywhere), in write_positions slots hashed by granule: granules that
    /// share a slot share its position, so a read may wait for a write elsewhere, never miss one.
    static constexpr u32 WriteGranuleBits = 8;
    static constexpr u64 MaxNotedBytes = 0x4000;
    static constexpr u32 WriteSlotBits = 10;

    static size_t WriteSlot(u64 granule) {
        return static_cast<size_t>((granule * 0x9E3779B97F4A7C15ULL) >> (64 - WriteSlotBits));
    }
    void NoteDeviceWrite(DAddr address, u64 size);
    /// The position WaitForWrites waits for.
    [[nodiscard]] u64 WritesTarget(const Tegra::MemoryManager& memory, GPUVAddr address,
                                   u64 size) const;
    [[nodiscard]] u64 DeviceWritesTarget(DAddr address, u64 size) const;

    template <typename Func>
    static void CallThunk(const u64* payload) {
        (*reinterpret_cast<const Func*>(payload))();
    }
    template <typename Func>
    static void CallWordsThunk(const u64* payload) {
        constexpr size_t function_words = (sizeof(Func) + sizeof(u64) - 1) / sizeof(u64);
        (*reinterpret_cast<const Func*>(payload))(
            std::span<const u32>{reinterpret_cast<const u32*>(payload + function_words + 1),
                                 static_cast<size_t>(payload[function_words])});
    }

    /// Room for an entry of `words` at the write position (never across the ring's end).
    u64* Reserve(size_t words) {
        if (pending_flush != nullptr && !pending_bypass) [[unlikely]] {
            RunPendingFlush();
        }
        const size_t index = write_position & RingMask;
        if (index + words <= RingWords && write_position + words - consumed_cache <= RingWords)
            [[likely]] {
            return &ring[index];
        }
        return ReserveSlow(words);
    }
    u64* ReserveSlow(size_t words);
    void RunPendingFlush() {
        void (*const flush)(void*) = pending_flush;
        pending_flush = nullptr;
        flush(pending_argument);
    }
    void Commit(size_t words) {
        write_position += words;
        const u64 unpublished = write_position - published_local;
        if (unpublished >= publish_every) {
            Publish();
            return;
        }
        // The back waits for work at the last position published (back_idle_at): it gets these
        // words after a few, not after publish_every. A drain used to restart it like that.
        if (unpublished >= PublishAfterWait &&
            back_idle_at.load(std::memory_order_relaxed) == published_local) {
            Count(g_acquire_stats.early_publishes);
            Publish();
        }
    }
    void WaitForSpace(size_t words);
    void SelectEngine(Tegra::Engines::EngineInterface* engine) {
        if (engine != front_engine) [[unlikely]] {
            SwitchEngine(engine);
        }
    }
    void SwitchEngine(Tegra::Engines::EngineInterface* engine);
    bool WaitFor(u64 target, DrainSite site);

    /// One step of a front wait for the back to consume `target`.
    void Backoff(u32 spins, u64 target);
    /// After the back stored `consumed`: wakes a front sleeping in Backoff.
    void NotifyFront() {
        if (front_waiting.load(std::memory_order_seq_cst)) {
            if (g_front_wake_stats.on) [[unlikely]] {
                g_front_wake_stats.notify_ns.store(FrontWakeNowNs(), std::memory_order_relaxed);
            }
            front_wake.fetch_add(1, std::memory_order_seq_cst);
            front_wake.notify_one();
        }
    }

    void BackLoop(std::stop_token stop_token);
    /// Runs the entry at `entry` (of the `words` published before the ring's end), returns its size.
    size_t Execute(const u64* entry, size_t words);
    /// DUFOLIUM_PERF_RING_RUN_LOOP: on for the batch the back is running (back thread).
    bool run_loop_on{};
    static constexpr size_t RunLoopMax = 32;
    u64 run_loop_entries{}; ///< entries run inside a run (after its first), back thread
    /// PERF-32b: Execute in a profile zone by the entry's kind (Nx2Profile::BackEntries).
    size_t ExecuteZoned(const u64* entry, size_t words);
    /// PERF-25: a method's time since `method_start` (Ticks), on the back.
    void AddMethodTime(u32 method, u64 method_start);

    Core::System* system{};
    bool active{};
    u32 starts{};
    bool front_macros{};
    std::unique_ptr<u64[]> ring;

    // Front side.
    u64 write_position{};
    u64 last_writer_position{};
    u64 last_memory_writer_position{};
    u64 last_unranged_position{};
    u64 last_sync_position{};
    u64 synced_writer_position{};
    struct PendingWrite {
        u64 begin;
        u64 end;
        u64 position;
    };
    std::array<PendingWrite, 4096> pending_writes{};
    u64 pending_write_count{};
    u64 last_any_write{};
    struct SemaphoreWrite {
        u64 position; ///< write_position once it was sent
        u32 payload;
        bool known;
    };
    /// The front's NoteSemaphoreWrite, by word address.
    std::unordered_map<u64, SemaphoreWrite> semaphore_writes;
    size_t semaphore_writes_limit = 1024; ///< Forget what the back ran past this many
    u64 published_local{};
    u64 consumed_cache{};
    /// Words between publishes: small right after a drain, while the back has nothing to do.
    size_t publish_every{PublishEvery};
    Tegra::Engines::EngineInterface* front_engine{};
    void (*pending_flush)(void*){}; ///< PERF-32: SetPendingFlush
    void* pending_argument{};
    bool pending_bypass{};

    // Back side.
    Tegra::Engines::EngineInterface* back_engine{};
    /// PERF-25: back_engine's class for the profile's method time (Nx2Profile::engine_names).
    size_t back_engine_index{6};

    /// Whether the back is done with the Vulkan scheduler until it gets more work: set after its
    /// idle hook ran, cleared before it executes entries.
    [[nodiscard]] bool BackQuiet() const {
        return back_quiet.load(std::memory_order_acquire) ||
               !back_running.load(std::memory_order_acquire);
    }

    static GpuSplit instance;
    static inline thread_local bool on_back_thread{};
    static inline thread_local bool on_gpu_thread{};
    void (*idle_hook)(void*){};
    void* idle_argument{};
    alignas(64) std::atomic<bool> hook_requested{};
    std::atomic<bool> submit_on_suspend{};
    std::atomic<bool> cpu_read_requested{};
    std::atomic<void (*)(void*)> cpu_read_hook{};
    void* cpu_read_argument{};
    /// Back: runs the CPU reads' flushes a request asked for (RequestCpuReadTick).
    void MaybeCpuReadTick() {
        if (!cpu_read_requested.load(std::memory_order_relaxed)) [[likely]] {
            return;
        }
        cpu_read_requested.store(false, std::memory_order_seq_cst);
        if (auto* const hook = cpu_read_hook.load(std::memory_order_seq_cst)) {
            back_quiet.store(false, std::memory_order_seq_cst);
            hook(cpu_read_argument);
        }
    }
    std::atomic<bool> back_running{};
    std::atomic<bool> back_quiet{true};

    // 128 bytes: x86 spatial prefetchers pull 64-byte lines in pairs. back_waiting and wake are
    // always touched together by both threads, so they share a block.
    alignas(128) std::atomic<u64> published{};
    alignas(128) std::atomic<u64> consumed{};
    /// A position the front waits for (WaitFor): the back stores `consumed` once past it.
    alignas(128) std::atomic<u64> wait_target{~u64{0}};
    alignas(128) std::atomic<bool> back_waiting{};
    std::atomic<u32> wake{};
    /// The front sleeps in Backoff (#161: instead of yielding).
    alignas(128) std::atomic<bool> front_waiting{};
    std::atomic<u32> front_wake{};
    /// The back's position when it last ran out of work, stored before it waits: while
    /// it equals published_local, the back waits for the words the front holds (Commit).
    alignas(128) std::atomic<u64> back_idle_at{~u64{0}};
    std::jthread back_thread;
};

} // namespace VideoCommon
