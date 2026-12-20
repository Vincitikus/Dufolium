// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <utility>

#include <fmt/format.h>

#include "common/nx2_atrace.h"
#include "common/common_types.h"

/// PERF-34 (DUFOLIUM_PERF_WAIT_REASONS=1, log only, works without DUFOLIUM_GPU_PROFILE): where the
/// GPU threads block, as ms per second by reason and thread, every 10 s (with the PERF-33 line):
/// the back waiting for the front's work, its idle hook, fence (timeline semaphore) waits,
/// Scheduler::Finish (by call site), worker drains, and the front waiting for the back. Off, each
/// site costs one relaxed load of a static bool.
namespace VideoCommon::Nx2WaitReasons {

enum class Reason : u32 {
    BackIdle,      ///< The back has no work: spins and sleeps for the front's next publish
    BackIdleHook,  ///< The back runs its idle hook (deferred submit) while it has no work
    FenceWait,     ///< MasterSemaphore::Wait past the fast checks (the GPU has not reached it)
    Finish,        ///< Scheduler::Finish: a submit and a wait for it to execute
    WorkerDrain,   ///< Scheduler::WaitWorker: the Vulkan worker's queue to drain
    FrontWaitsBack, ///< GpuSplit::WaitFor: the front waits for the back to reach a position
    FrontWaitsSpace, ///< GpuSplit::WaitForSpace: the ring is full
    GuestGpuFence, ///< An nvhost event the guest registered: from IocCtrlEventWait to the signal
    Count,
};

enum class Role : u32 { Other, Front, Back, Count };

inline constexpr std::array<const char*, static_cast<size_t>(Reason::Count)> ReasonNames{
    "back idle", "back idle hook", "fence wait", "finish", "worker drain", "front waits back",
    "front waits ring space", "guest GPU fence pending"};
inline constexpr std::array<const char*, static_cast<size_t>(Role::Count)> RoleNames{
    "other", "front", "back"};

inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_WAIT_REASONS");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

inline thread_local Role role{Role::Other};

struct Slot {
    std::atomic<u64> ns{};
    std::atomic<u64> count{};
};
inline std::array<std::array<Slot, static_cast<size_t>(Role::Count)>,
                  static_cast<size_t>(Reason::Count)>
    g_slots{};

inline std::mutex g_site_mutex;
/// Finish by call site: count and ns.
inline std::map<std::string, std::pair<u64, u64>> g_finish_sites;

inline u64 NowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

inline void Add(Reason reason, u64 ns) {
    Slot& slot = g_slots[static_cast<size_t>(reason)][static_cast<size_t>(role)];
    slot.ns.fetch_add(ns, std::memory_order_relaxed);
    slot.count.fetch_add(1, std::memory_order_relaxed);
}

/// Front waits for the back (FrontWaitsBack scopes on the front) open now, and since when the
/// front has been waiting (set when the count goes from 0 to 1).
inline std::atomic<u32> g_front_waits_open{};
inline std::atomic<u64> g_front_waiting_since{};
/// Of the back's and the workers' host waits (fence wait, finish, worker drain), the ns that fell
/// while the front waited for the back: the part of the front's wait that is the back idle on a
/// host fence. The rest of the front's wait is the back busy (recording and running commands).
inline std::array<std::atomic<u64>, static_cast<size_t>(Reason::Count)> g_back_during_front{};

[[nodiscard]] inline bool IsBackHostWait(Reason reason) {
    return reason == Reason::FenceWait || reason == Reason::Finish ||
           reason == Reason::WorkerDrain;
}

/// Both sides waiting: the time a wait of the front overlapped the back being idle (BackIdle),
/// by what the front waited in. Neither thread works then, so only this time could be removed
/// by handing work over sooner.
enum class FrontWait : u32 { Drain, WaitFor, Pending, Idle, Count };
inline constexpr std::array<const char*, static_cast<size_t>(FrontWait::Count)> FrontWaitNames{
    "a drain", "a wait for a position", "a pending channel", "its empty queue"};
inline std::atomic<u64> g_front_wait_since{};
inline std::atomic<u32> g_front_wait_kind{};
inline std::atomic<u64> g_back_idle_since{};
inline std::array<std::atomic<u64>, static_cast<size_t>(FrontWait::Count)> g_both_waiting_ns{};
/// The back's idle time, never reset.
inline std::atomic<u64> g_back_idle_total_ns{};
/// The pending channel part of it, never reset: the front reads it around each of its waits.
inline std::atomic<u64> g_both_pending_total_ns{};
inline void AddBothWaiting(size_t kind, u64 ns) {
    g_both_waiting_ns[kind].fetch_add(ns, std::memory_order_relaxed);
    if (kind == static_cast<size_t>(FrontWait::Pending)) {
        g_both_pending_total_ns.fetch_add(ns, std::memory_order_relaxed);
    }
}

/// The front, around one of its waits.
class FrontWaitScope {
public:
    explicit FrontWaitScope(FrontWait kind_) : kind{kind_}, start{Enabled() ? NowNs() : 0} {
        if (start != 0) {
            previous = g_front_wait_since.load(std::memory_order_relaxed);
            previous_kind = g_front_wait_kind.load(std::memory_order_relaxed);
            g_front_wait_kind.store(static_cast<u32>(kind), std::memory_order_relaxed);
            g_front_wait_since.store(start, std::memory_order_release);
        }
    }
    ~FrontWaitScope() {
        if (start == 0) {
            return;
        }
        const u64 end = NowNs();
        // The back is still idle: its part of this wait so far. A back idle that ended inside
        // this wait added its own part then.
        if (const u64 back = g_back_idle_since.load(std::memory_order_acquire); back != 0) {
            const u64 since = (std::max)(start, back);
            if (end > since) {
                AddBothWaiting(static_cast<size_t>(kind), end - since);
            }
        }
        g_front_wait_kind.store(previous_kind, std::memory_order_relaxed);
        g_front_wait_since.store(previous, std::memory_order_release);
    }
    FrontWaitScope(const FrontWaitScope&) = delete;
    FrontWaitScope& operator=(const FrontWaitScope&) = delete;

private:
    FrontWait kind;
    u64 start;
    u64 previous{};
    u32 previous_kind{};
};

/// Whether the back holds recorded work it has not submitted, for the idle it is in: asked of
/// the renderer (SetIdleProbe) each time the back goes idle, on the back thread.
inline std::atomic<bool> g_back_unsubmitted{};
inline bool (*g_idle_probe)(void*){};
inline void* g_idle_probe_argument{};
/// Renderer, while the back is not running (where it sets the back's idle hook).
inline void SetIdleProbe(bool (*probe)(void*), void* argument) {
    g_idle_probe_argument = argument;
    g_idle_probe = probe;
}

inline void BackIdleBegan(u64 start) {
    const auto probe = g_idle_probe;
    g_back_unsubmitted.store(probe != nullptr && probe(g_idle_probe_argument),
                             std::memory_order_relaxed);
    g_back_idle_since.store(start, std::memory_order_release);
}

inline void BackIdleEnded(u64 start, u64 end) {
    g_back_idle_since.store(0, std::memory_order_release);
    g_back_idle_total_ns.fetch_add(end - start, std::memory_order_relaxed);
    if (const u64 front = g_front_wait_since.load(std::memory_order_acquire); front != 0) {
        const u64 since = (std::max)(start, front);
        const u32 kind = g_front_wait_kind.load(std::memory_order_relaxed);
        if (end > since && kind < g_both_waiting_ns.size()) {
            AddBothWaiting(kind, end - since);
        }
    }
}

/// Pending channel waits by what resumed them. An episode is the front's waits for its pending
/// channels (Tegra::Control::Scheduler::ResumePending found none to resume) up to the pass that
/// resumes one; it sums the time in those waits and the part of it the back was idle too.
enum class Resume : u32 { Latch, Memory, Settled, AfterDrain, AfterFences, Other, Count };
inline constexpr std::array<const char*, static_cast<size_t>(Resume::Count)> ResumeNames{
    "a latch", "the word in memory", "a settled word", "the word after a drain",
    "the word after releasing the fences", "other"};
/// What ended the front's last wait before the resume.
enum class WaitEnd : u32 { None, Woken, Stored, PollTimedOut, SleepTimedOut, Count };
inline constexpr std::array<const char*, static_cast<size_t>(WaitEnd::Count)> WaitEndNames{
    "none", "a wake", "a store to the word", "its poll period", "its sleep period"};
struct ResumeSlot {
    std::atomic<u64> count{};
    std::atomic<u64> wait_ns{};
    std::atomic<u64> both_ns{};
};
inline std::array<ResumeSlot, static_cast<size_t>(Resume::Count)> g_resumed_by{};
inline std::array<ResumeSlot, static_cast<size_t>(WaitEnd::Count)> g_resumed_after{};
/// Episodes by the back's state at their first wait: entries still queued for it (ring words),
/// or idle holding recorded work it has not submitted.
inline ResumeSlot g_pending_back_queued{};
inline std::atomic<u64> g_pending_queue_words{};
inline ResumeSlot g_pending_back_unsubmitted{};
/// Waits (not episodes) entered with the back idle and holding unsubmitted work, and the time
/// both waited in them: what a submit when the last channel suspends could remove.
inline ResumeSlot g_pending_wait_unsubmitted{};
/// Episodes a latch ended, by the latch's source: wait_ns is the time from the latch to the
/// front's resume, both_ns the back's idle time inside the episode before the latch.

/// The last latch: when, from what, and the back's idle time up to it (with the part so far of
/// an idle open then).
enum class Latch : u32 { Delayed, GpuWrite, Count };
inline constexpr std::array<const char*, static_cast<size_t>(Latch::Count)> LatchNames{
    "the back reaching the release", "a GPU write of the word (after the host fence)"};
inline std::atomic<u64> g_last_latch_ns{};
inline std::atomic<u32> g_last_latch_source{};
inline std::atomic<u64> g_last_latch_idle_total_ns{};

/// DUFOLIUM_PERF_SUBMIT_ON_SUSPEND: submits the back's idle hook made because every channel
/// waited (counted with the line off too: a few tens a second).
inline std::atomic<u64> g_suspend_submits{};

/// Front thread only.
struct PendingEpisode {
    bool open{};
    bool back_queued{};
    bool back_unsubmitted{};
    u64 start{};
    u64 wait_ns{};
    u64 both_ns{};
    u64 back_idle_total_at_start{};
};
inline thread_local PendingEpisode t_pending_episode{};
inline thread_local Resume t_resume{Resume::Other};

/// Puller::CanResumeAcquire, where it returns that a pending acquire is met.
inline void NoteResume(Resume resume) {
    if (Common::Nx2ATrace::g_on) [[unlikely]] {
        // 1 latch, 2 word in memory, 3 settled, 4 after a drain, 5 after the fences, 6 other.
        Common::Nx2ATrace::SetCounter("AcquireResume", static_cast<s64>(resume) + 1);
    }
    if (Enabled()) [[unlikely]] {
        t_resume = resume;
    }
}

inline std::array<ResumeSlot, static_cast<size_t>(Latch::Count)> g_latch_resumes{};

/// The stages of a release that latched from a GPU write: recorded by the back, handed to the
/// submit worker, its host fence seen signalled by the fencing thread, the latch.
inline std::array<std::atomic<u64>, 16> g_submit_ns{};
inline std::atomic<u32> g_submit_index{};
inline std::atomic<u64> g_last_fence_signal_ns{};
/// The thread running a fence's operations: when it saw the fence signalled, and when the
/// release whose write runs now was recorded (0: unknown).
inline thread_local u64 t_fence_signal_ns{};
inline thread_local u64 t_release_record_ns{};
/// t_release_record_ns for a release written when the back reached it (no fence).
inline constexpr u64 WrittenAtOnce = ~u64{0};
inline std::atomic<u64> g_latches_at_once{};
/// When the submit worker's queue submits returned, and that stage's share of the hand-over to
/// the fence signal.
inline std::array<std::atomic<u64>, 16> g_queue_submit_ns{};
inline std::atomic<u32> g_queue_submit_index{};
inline std::atomic<u64> g_handover_to_queue_ns{};
inline std::atomic<u64> g_queue_to_signal_ns{};
inline std::atomic<u64> g_queue_stage_count{};
inline std::atomic<u64> g_stage_count{};
inline std::atomic<u64> g_record_to_submit_ns{};
inline std::atomic<u64> g_submit_to_signal_ns{};
inline std::atomic<u64> g_signal_to_latch_ns{};
/// Latches from a GPU write whose stages were not all known or in order.
inline std::atomic<u64> g_stage_unknown{};
/// Resumes by the word in memory: with a host fence signal inside the wait (wait_ns: from the
/// last such signal to the resume), and without one.
inline ResumeSlot g_memory_after_signal{};
inline std::atomic<u64> g_memory_no_signal{};
/// Resumes by the word in memory, by what wrote a waited word inside the wait without latching
/// its waiter (wait_ns: from that write to the resume). Log only.
enum class WordWriter : u8 { BufferDownload, ComputeReduction, OtherGpuSide, Count };
inline constexpr std::array<const char*, static_cast<size_t>(WordWriter::Count)> WordWriterNames{
    "a buffer download", "a compute report with a reduction",
    "another write through the GPU's memory manager"};
/// (time in ns << 8) | writer, so a reader never pairs one write's time with another's writer.
inline std::atomic<u64> g_word_write{};
inline std::array<ResumeSlot, static_cast<size_t>(WordWriter::Count)> g_memory_by_writer{};
inline std::atomic<u64> g_memory_writer_unknown{};

/// A write covered a word a channel waits on (Nx2SemaphoreWaiters::NoteRangeWrite).
inline void NoteWaitedWordWrite(WordWriter writer) {
    g_word_write.store((NowNs() << 8) | static_cast<u64>(writer), std::memory_order_relaxed);
}

/// The renderer handed recorded work to its submit worker.
inline void NoteSubmit() {
    if (Enabled()) [[unlikely]] {
        const u32 index = g_submit_index.fetch_add(1, std::memory_order_relaxed);
        g_submit_ns[index % g_submit_ns.size()].store(NowNs(), std::memory_order_relaxed);
    }
}

/// The submit worker: a queue submit returned.
inline void NoteQueueSubmit() {
    if (Enabled()) [[unlikely]] {
        const u32 index = g_queue_submit_index.fetch_add(1, std::memory_order_relaxed);
        g_queue_submit_ns[index % g_queue_submit_ns.size()].store(NowNs(),
                                                                  std::memory_order_relaxed);
    }
}

/// The fencing thread saw a host fence signalled; the operations it runs next follow it.
inline void NoteFenceSignal() {
    if (Enabled()) [[unlikely]] {
        t_fence_signal_ns = NowNs();
        g_last_fence_signal_ns.store(t_fence_signal_ns, std::memory_order_relaxed);
    }
}

/// When the release being recorded now was recorded, for the operation that writes it.
[[nodiscard]] inline u64 RecordStamp() {
    return Enabled() ? NowNs() : 0;
}

/// A release latched a waiter (any thread).
inline void NoteLatch(Latch source) {
    if (Enabled()) [[unlikely]] {
        const u64 now = NowNs();
        const u64 idle_since = g_back_idle_since.load(std::memory_order_acquire);
        g_last_latch_idle_total_ns.store(
            g_back_idle_total_ns.load(std::memory_order_relaxed) +
                (idle_since != 0 && idle_since < now ? now - idle_since : 0),
            std::memory_order_relaxed);
        g_last_latch_source.store(static_cast<u32>(source), std::memory_order_relaxed);
        g_last_latch_ns.store(now, std::memory_order_release);
        if (source == Latch::GpuWrite) {
            // The first hand-over to the submit worker after the record carried the release.
            const u64 record = t_release_record_ns;
            const u64 signal = t_fence_signal_ns;
            u64 submit = 0;
            for (const auto& slot : g_submit_ns) {
                const u64 at = slot.load(std::memory_order_relaxed);
                if (at >= record && (submit == 0 || at < submit)) {
                    submit = at;
                }
            }
            if (record == WrittenAtOnce) {
                g_latches_at_once.fetch_add(1, std::memory_order_relaxed);
            } else if (record != 0 && submit != 0 && signal >= submit && now >= signal) {
                g_stage_count.fetch_add(1, std::memory_order_relaxed);
                g_record_to_submit_ns.fetch_add(submit - record, std::memory_order_relaxed);
                g_submit_to_signal_ns.fetch_add(signal - submit, std::memory_order_relaxed);
                g_signal_to_latch_ns.fetch_add(now - signal, std::memory_order_relaxed);
                // The first queue submit to return after the hand-over carried it.
                u64 queued = 0;
                for (const auto& slot : g_queue_submit_ns) {
                    const u64 at = slot.load(std::memory_order_relaxed);
                    if (at >= submit && (queued == 0 || at < queued)) {
                        queued = at;
                    }
                }
                if (queued != 0 && queued <= signal) {
                    g_queue_stage_count.fetch_add(1, std::memory_order_relaxed);
                    g_handover_to_queue_ns.fetch_add(queued - submit, std::memory_order_relaxed);
                    g_queue_to_signal_ns.fetch_add(signal - queued, std::memory_order_relaxed);
                }
            } else {
                g_stage_unknown.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
}

/// The front, around one wait for its pending channels. Declare it before the wait's
/// FrontWaitScope, so that it ends after it.
class PendingWaitScope {
public:
    /// `queued` returns what the back has left to run, in ring words (asked only with the
    /// line on).
    template <typename Queued>
    explicit PendingWaitScope(Queued&& queued) : start{Enabled() ? NowNs() : 0} {
        if (start == 0) [[likely]] {
            return;
        }
        const u64 queued_words = queued();
        both_before = g_both_pending_total_ns.load(std::memory_order_relaxed);
        unsubmitted = g_back_idle_since.load(std::memory_order_acquire) != 0 &&
                      g_back_unsubmitted.load(std::memory_order_relaxed);
        auto& episode = t_pending_episode;
        if (!episode.open) {
            // An idle of the back open now adds all of itself when it ends: leave out its part
            // before this episode.
            const u64 idle_since = g_back_idle_since.load(std::memory_order_acquire);
            episode = {.open = true,
                       .back_queued = queued_words != 0,
                       .back_unsubmitted = unsubmitted,
                       .start = start,
                       .back_idle_total_at_start =
                           g_back_idle_total_ns.load(std::memory_order_relaxed) +
                           (idle_since != 0 && idle_since < start ? start - idle_since : 0)};
            g_pending_queue_words.fetch_add(queued_words, std::memory_order_relaxed);
        }
    }
    ~PendingWaitScope() {
        if (start == 0) {
            return;
        }
        const u64 waited = NowNs() - start;
        const u64 both = g_both_pending_total_ns.load(std::memory_order_relaxed) - both_before;
        t_pending_episode.wait_ns += waited;
        t_pending_episode.both_ns += both;
        if (unsubmitted) {
            g_pending_wait_unsubmitted.count.fetch_add(1, std::memory_order_relaxed);
            g_pending_wait_unsubmitted.wait_ns.fetch_add(waited, std::memory_order_relaxed);
            g_pending_wait_unsubmitted.both_ns.fetch_add(both, std::memory_order_relaxed);
        }
    }
    PendingWaitScope(const PendingWaitScope&) = delete;
    PendingWaitScope& operator=(const PendingWaitScope&) = delete;

private:
    u64 start;
    u64 both_before{};
    bool unsubmitted{};
};

/// The front: ResumePending resumed a channel. Ends the open episode, if any.
inline void PendingResumed(WaitEnd last_wait) {
    if (!Enabled()) [[likely]] {
        return;
    }
    auto& episode = t_pending_episode;
    if (!episode.open) {
        // Resumed without a wait: its reason is not the next episode's.
        t_resume = Resume::Other;
        return;
    }
    const auto add = [&episode](ResumeSlot& slot) {
        slot.count.fetch_add(1, std::memory_order_relaxed);
        slot.wait_ns.fetch_add(episode.wait_ns, std::memory_order_relaxed);
        slot.both_ns.fetch_add(episode.both_ns, std::memory_order_relaxed);
    };
    add(g_resumed_by[static_cast<size_t>(t_resume)]);
    add(g_resumed_after[static_cast<size_t>(last_wait)]);
    if (episode.back_queued) {
        add(g_pending_back_queued);
    }
    if (episode.back_unsubmitted) {
        add(g_pending_back_unsubmitted);
    }
    if (t_resume == Resume::Latch) {
        const u64 latch = g_last_latch_ns.load(std::memory_order_acquire);
        const u32 source = g_last_latch_source.load(std::memory_order_relaxed);
        if (const u64 now = NowNs();
            latch >= episode.start && now >= latch && source < g_latch_resumes.size()) {
            // Approximate where two latches fall close together: the three values of the last
            // latch are read apart.
            const u64 idle = g_last_latch_idle_total_ns.load(std::memory_order_relaxed);
            ResumeSlot& slot = g_latch_resumes[source];
            slot.count.fetch_add(1, std::memory_order_relaxed);
            slot.wait_ns.fetch_add(now - latch, std::memory_order_relaxed);
            slot.both_ns.fetch_add(
                idle > episode.back_idle_total_at_start ? idle - episode.back_idle_total_at_start
                                                        : 0,
                std::memory_order_relaxed);
        }
    }
    if (t_resume == Resume::Memory) {
        const u64 signal = g_last_fence_signal_ns.load(std::memory_order_relaxed);
        if (const u64 now = NowNs(); signal >= episode.start && now >= signal) {
            g_memory_after_signal.count.fetch_add(1, std::memory_order_relaxed);
            g_memory_after_signal.wait_ns.fetch_add(now - signal, std::memory_order_relaxed);
            g_memory_after_signal.both_ns.fetch_add(episode.both_ns, std::memory_order_relaxed);
        } else {
            g_memory_no_signal.fetch_add(1, std::memory_order_relaxed);
        }
        const u64 stamp = g_word_write.load(std::memory_order_relaxed);
        // The stamp keeps the low 56 bits of the time: compared in that width.
        const u64 wrote = stamp >> 8;
        const u64 mask = (u64{1} << 56) - 1;
        if (const u64 now = NowNs() & mask;
            stamp != 0 && wrote >= (episode.start & mask) && now >= wrote) {
            ResumeSlot& slot = g_memory_by_writer[(stamp & 0xff) % g_memory_by_writer.size()];
            slot.count.fetch_add(1, std::memory_order_relaxed);
            slot.wait_ns.fetch_add(now - wrote, std::memory_order_relaxed);
            slot.both_ns.fetch_add(episode.both_ns, std::memory_order_relaxed);
        } else {
            g_memory_writer_unknown.fetch_add(1, std::memory_order_relaxed);
        }
    }
    episode.open = false;
    t_resume = Resume::Other;
}

/// Times its lifetime as `reason` when the line is on.
class Scope {
public:
    explicit Scope(Reason reason_) : reason{reason_}, start{Enabled() ? NowNs() : 0} {
        if (start != 0 && reason == Reason::FrontWaitsBack && role == Role::Front &&
            g_front_waits_open.fetch_add(1, std::memory_order_acq_rel) == 0) {
            g_front_waiting_since.store(start, std::memory_order_release);
        }
        if (start != 0 && reason == Reason::BackIdle && role == Role::Back) {
            BackIdleBegan(start);
        }
    }
    ~Scope() {
        if (start == 0) {
            return;
        }
        const u64 end = NowNs();
        Add(reason, end - start);
        if (reason == Reason::BackIdle && role == Role::Back) {
            BackIdleEnded(start, end);
        }
        if (reason == Reason::FrontWaitsBack && role == Role::Front) {
            g_front_waits_open.fetch_sub(1, std::memory_order_acq_rel);
        } else if (role != Role::Front && IsBackHostWait(reason) &&
                   g_front_waits_open.load(std::memory_order_acquire) != 0) {
            const u64 since =
                (std::max)(start, g_front_waiting_since.load(std::memory_order_acquire));
            if (end > since) {
                g_back_during_front[static_cast<size_t>(reason)].fetch_add(
                    end - since, std::memory_order_relaxed);
            }
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    Reason reason;
    u64 start;
};

inline void AddFinishSite(const char* file, u32 line, u64 ns) {
    std::string name{file};
    if (const auto slash = name.find_last_of("/\\"); slash != std::string::npos) {
        name.erase(0, slash + 1);
    }
    name += fmt::format(":{}", line);
    std::scoped_lock lock{g_site_mutex};
    auto& site = g_finish_sites[std::move(name)];
    ++site.first;
    site.second += ns;
}

/// The line for the last `seconds`, and resets the counters.
inline std::string TakeReport(double seconds) {
    std::string text;
    for (size_t reason = 0; reason < g_slots.size(); ++reason) {
        for (size_t who = 0; who < g_slots[reason].size(); ++who) {
            const u64 ns = g_slots[reason][who].ns.exchange(0, std::memory_order_relaxed);
            const u64 count = g_slots[reason][who].count.exchange(0, std::memory_order_relaxed);
            if (count == 0) {
                continue;
            }
            text += fmt::format(" {} {}: {:.1f} ms/s ({:.0f}/s),", RoleNames[who],
                                ReasonNames[reason], static_cast<double>(ns) / 1e6 / seconds,
                                static_cast<double>(count) / seconds);
        }
    }
    {
        // The front's wait for the back split: the back idle on a host fence meanwhile, and the
        // rest (the back busy, or a wait that started before the front's).
        const u64 fence = g_back_during_front[static_cast<size_t>(Reason::FenceWait)].exchange(0);
        const u64 finish = g_back_during_front[static_cast<size_t>(Reason::Finish)].exchange(0);
        const u64 worker =
            g_back_during_front[static_cast<size_t>(Reason::WorkerDrain)].exchange(0);
        text += fmt::format(" | while the front waited for the back, the back waited on: fence "
                            "{:.1f} ms/s, finish {:.1f} ms/s, worker {:.1f} ms/s,",
                            static_cast<double>(fence) / 1e6 / seconds,
                            static_cast<double>(finish) / 1e6 / seconds,
                            static_cast<double>(worker) / 1e6 / seconds);
    }
    {
        std::string both;
        u64 total = 0;
        for (size_t kind = 0; kind < g_both_waiting_ns.size(); ++kind) {
            const u64 ns = g_both_waiting_ns[kind].exchange(0, std::memory_order_relaxed);
            total += ns;
            both += fmt::format("{}{} {:.1f}", kind == 0 ? "" : ", ", FrontWaitNames[kind],
                                static_cast<double>(ns) / 1e6 / seconds);
        }
        text += fmt::format(" | both waiting (the back idle while the front waited): {:.1f} ms/s "
                            "(the front in: {}),",
                            static_cast<double>(total) / 1e6 / seconds, both);
    }
    {
        const auto take = [seconds](ResumeSlot& slot) {
            const u64 count = slot.count.exchange(0, std::memory_order_relaxed);
            const u64 wait = slot.wait_ns.exchange(0, std::memory_order_relaxed);
            const u64 both = slot.both_ns.exchange(0, std::memory_order_relaxed);
            return fmt::format("{:.0f}/s, waited {:.1f} ms/s, both waiting {:.1f} ms/s",
                               static_cast<double>(count) / seconds,
                               static_cast<double>(wait) / 1e6 / seconds,
                               static_cast<double>(both) / 1e6 / seconds);
        };
        std::string by;
        for (size_t i = 0; i < g_resumed_by.size(); ++i) {
            by += fmt::format("{}{} ({})", i == 0 ? "" : ", ", ResumeNames[i],
                              take(g_resumed_by[i]));
        }
        std::string after;
        for (size_t i = 0; i < g_resumed_after.size(); ++i) {
            after += fmt::format("{}{} ({})", i == 0 ? "" : ", ", WaitEndNames[i],
                                 take(g_resumed_after[i]));
        }
        std::string latches;
        for (size_t i = 0; i < g_latch_resumes.size(); ++i) {
            ResumeSlot& slot = g_latch_resumes[i];
            const u64 count = slot.count.exchange(0, std::memory_order_relaxed);
            const u64 to_resume = slot.wait_ns.exchange(0, std::memory_order_relaxed);
            const u64 idle = slot.both_ns.exchange(0, std::memory_order_relaxed);
            const double each = count != 0 ? 1.0 / static_cast<double>(count) / 1e3 : 0.0;
            latches += fmt::format("{}{} ({:.0f}/s, {:.1f} us from the latch to the resume, the "
                                   "back idle {:.1f} us of the wait before the latch)",
                                   i == 0 ? "" : ", ", LatchNames[i],
                                   static_cast<double>(count) / seconds,
                                   static_cast<double>(to_resume) * each,
                                   static_cast<double>(idle) * each);
        }
        const u64 words = g_pending_queue_words.exchange(0, std::memory_order_relaxed);
        std::string stages;
        {
            const u64 count = g_stage_count.exchange(0, std::memory_order_relaxed);
            const u64 to_submit = g_record_to_submit_ns.exchange(0, std::memory_order_relaxed);
            const u64 to_signal = g_submit_to_signal_ns.exchange(0, std::memory_order_relaxed);
            const u64 to_latch = g_signal_to_latch_ns.exchange(0, std::memory_order_relaxed);
            const u64 unknown = g_stage_unknown.exchange(0, std::memory_order_relaxed);
            const u64 at_once = g_latches_at_once.exchange(0, std::memory_order_relaxed);
            const u64 queue_count = g_queue_stage_count.exchange(0, std::memory_order_relaxed);
            const u64 to_queue = g_handover_to_queue_ns.exchange(0, std::memory_order_relaxed);
            const u64 queue_to_signal =
                g_queue_to_signal_ns.exchange(0, std::memory_order_relaxed);
            const u64 with_signal =
                g_memory_after_signal.count.exchange(0, std::memory_order_relaxed);
            const u64 since_signal =
                g_memory_after_signal.wait_ns.exchange(0, std::memory_order_relaxed);
            const u64 signal_both =
                g_memory_after_signal.both_ns.exchange(0, std::memory_order_relaxed);
            const u64 no_signal = g_memory_no_signal.exchange(0, std::memory_order_relaxed);
            const auto each = [](u64 ns, u64 n) {
                return n != 0 ? static_cast<double>(ns) / static_cast<double>(n) / 1e3 : 0.0;
            };
            stages = fmt::format(
                "latches from a GPU write by stage: {:.0f}/s, {:.1f} us from the record to the "
                "hand-over to the submit worker, {:.1f} us from there to the fencing thread "
                "seeing the host fence ({:.1f} us to the queue submit's return and {:.1f} us "
                "after it, over {:.0f}/s), {:.1f} us from there to the latch ({:.0f}/s with a "
                "stage unknown, {:.0f}/s more written at once without a fence) | resumes by the word in memory: {:.0f}/s with a host fence seen "
                "inside the wait, {:.1f} us from the last one to the resume, both waiting {:.1f} "
                "ms/s; {:.0f}/s with none",
                static_cast<double>(count) / seconds, each(to_submit, count),
                each(to_signal, count), each(to_queue, queue_count),
                each(queue_to_signal, queue_count), static_cast<double>(queue_count) / seconds,
                each(to_latch, count), static_cast<double>(unknown) / seconds,
                static_cast<double>(at_once) / seconds,
                static_cast<double>(with_signal) / seconds, each(since_signal, with_signal),
                static_cast<double>(signal_both) / 1e6 / seconds,
                static_cast<double>(no_signal) / seconds);
            stages += " | of those resumes, a waited word was written inside the wait by:";
            for (size_t writer = 0; writer < g_memory_by_writer.size(); ++writer) {
                ResumeSlot& slot = g_memory_by_writer[writer];
                const u64 n = slot.count.exchange(0, std::memory_order_relaxed);
                const u64 ns = slot.wait_ns.exchange(0, std::memory_order_relaxed);
                const u64 both = slot.both_ns.exchange(0, std::memory_order_relaxed);
                stages += fmt::format(" {} {:.0f}/s, {:.1f} us from the write to the resume, "
                                      "both waiting {:.1f} ms/s;",
                                      WordWriterNames[writer], static_cast<double>(n) / seconds,
                                      each(ns, n), static_cast<double>(both) / 1e6 / seconds);
            }
            stages += fmt::format(
                " no such write {:.0f}/s",
                static_cast<double>(
                    g_memory_writer_unknown.exchange(0, std::memory_order_relaxed)) /
                    seconds);
        }
        text += fmt::format(
            " | pending channel waits resumed by: {} | the front's last wait before the resume "
            "ended by: {} | waits a latch ended, by the latch's source: {} | waits begun with "
            "entries queued for the back: {} ({:.0f} ring words/s) | waits begun with the back "
            "idle and holding unsubmitted work: {} | single waits entered so: {} | submits on "
            "suspend (DUFOLIUM_PERF_SUBMIT_ON_SUSPEND): {:.0f}/s | {},",
            by, after, latches, take(g_pending_back_queued),
            static_cast<double>(words) / seconds, take(g_pending_back_unsubmitted),
            take(g_pending_wait_unsubmitted),
            static_cast<double>(g_suspend_submits.exchange(0, std::memory_order_relaxed)) /
                seconds,
            stages);
    }
    std::map<std::string, std::pair<u64, u64>> sites;
    {
        std::scoped_lock lock{g_site_mutex};
        sites.swap(g_finish_sites);
    }
    std::multimap<u64, std::string, std::greater<>> sorted;
    for (const auto& [name, site] : sites) {
        sorted.emplace(site.second,
                       fmt::format("{} {:.1f} ms/s ({:.0f}/s)", name,
                                   static_cast<double>(site.second) / 1e6 / seconds,
                                   static_cast<double>(site.first) / seconds));
    }
    if (!sorted.empty()) {
        text += " | finish sites:";
        size_t shown = 0;
        for (const auto& [ns, line] : sorted) {
            if (shown++ == 6) {
                break;
            }
            text += " " + line + ",";
        }
    }
    if (!text.empty()) {
        text.pop_back();
    }
    return text;
}

} // namespace VideoCommon::Nx2WaitReasons
