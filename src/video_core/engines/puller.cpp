// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/nx2_atrace.h"
#include "common/assert.h"
#include "common/logging.h"
#include "common/settings.h"
#include "common/switch_use.h"
#include "core/core.h"
#include "video_core/nx2_qmd_watch.h"
#include "video_core/nx2_profile.h"
#include "video_core/control/channel_state.h"
#include "video_core/dma_pusher.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/kepler_memory.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/engines/puller.h"
#include "video_core/nx2_crumbs.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/rasterizer_interface.h"

namespace Tegra::Engines {

namespace {
struct SemaphoreEvent {
    std::chrono::steady_clock::time_point time;
    GPUVAddr address;
    u32 channel;
    u32 op;
    u32 value;
    u32 now;
    char source;
};
constexpr size_t SemaphoreRingSize = 1024;
std::mutex semaphore_ring_mutex;
std::array<SemaphoreEvent, SemaphoreRingSize> semaphore_ring{};
size_t semaphore_ring_next = 0;
size_t semaphore_ring_count = 0;

void DumpSemaphoreRing(GPUVAddr address, u32 channel) {
    std::scoped_lock lk{semaphore_ring_mutex};
    const auto now = std::chrono::steady_clock::now();
    u32 listed = 0;
    for (size_t k = 0; k < semaphore_ring_count && listed < 48; ++k) {
        const SemaphoreEvent& e =
            semaphore_ring[(semaphore_ring_next + SemaphoreRingSize - 1 - k) % SemaphoreRingSize];
        if (e.address + 0x100 < address || e.address > address + 0x100) {
            continue;
        }
        ++listed;
        LOG_WARNING(HW_GPU, "Semaphore ring (channel {} waits on {:#x}): {} ms ago {} ch {} op {} "
                    "{:#x} value {:#x} (word was {:#x})",
                    channel, address,
                    std::chrono::duration_cast<std::chrono::milliseconds>(now - e.time).count(),
                    e.source, e.channel, e.op, e.address, e.value, e.now);
    }
    LOG_WARNING(HW_GPU, "Semaphore ring (channel {} waits on {:#x}): {} events near it of the last "
                "{}; queued releases: {}",
                channel, address, listed, semaphore_ring_count, DescribeQueuedReleases());
    // QMDs the compute scheduler holds back: a release another channel waits on may sit in one.
    std::string unfinished;
    u32 shown = 0;
    u32 total = 0;
    NativeQmdScheduler::VisitUnfinished([&](u64 qmd, s32 dependencies, s32 deferred, bool loaded,
                                            bool scheduled, bool completed,
                                            const NativeQmdScheduler::Descriptor& d) {
        ++total;
        if (shown >= 32) {
            return;
        }
        ++shown;
        unfinished += fmt::format("{}{:#x} deps {} deferred {} {}{}{}", unfinished.empty() ? "" : "; ",
                                  qmd, dependencies, deferred, loaded ? "loaded" : "not loaded",
                                  scheduled ? " scheduled" : "", completed ? " completed" : "");
        for (u32 base : {24U, 28U, 52U}) {
            const u32 flags = d[base + 1];
            if (flags & (1U << 23)) {
                unfinished += fmt::format(" rel {:#x}={:#x}/{:08x}",
                                          (u64{flags & 0xff} << 32) | d[base], d[base + 2], flags);
            }
        }
        if (d[16] & 1) {
            unfinished += fmt::format(" then {:#x} action {}", u64{d[15]} << 8, (d[16] >> 1) & 7);
        }
    });
    LOG_WARNING(HW_GPU, "Semaphore ring (channel {} waits on {:#x}): {} QMDs not done of {} "
                "tracked: {}",
                channel, address, total, NativeQmdScheduler::Tracked(),
                unfinished.empty() ? "none" : unfinished);
}
} // namespace

bool SemaphoreRingEnabled() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_SEM_RING");
        const bool enabled = value != nullptr && value[0] == '1';
        if (enabled) {
            LOG_INFO(HW_GPU, "Semaphore ring (DUFOLIUM_SEM_RING=1): on");
        }
        return enabled;
    }();
    return on;
}

void NoteSemaphoreEvent(char source, u32 channel, u32 op, GPUVAddr address, u32 value, u32 now) {
    if (!SemaphoreRingEnabled()) {
        return;
    }
    std::scoped_lock lk{semaphore_ring_mutex};
    semaphore_ring[semaphore_ring_next] = SemaphoreEvent{
        .time = std::chrono::steady_clock::now(),
        .address = address,
        .channel = channel,
        .op = op,
        .value = value,
        .now = now,
        .source = source,
    };
    semaphore_ring_next = (semaphore_ring_next + 1) % SemaphoreRingSize;
    semaphore_ring_count = std::min(semaphore_ring_count + 1, SemaphoreRingSize);
}

namespace {

constexpr u32 Gf100BindClassMask = 0xffff;
constexpr u32 Gf100BindValidMask =  0x1f0000 | Gf100BindClassMask;

// Whether the caches hold GPU data for the bytes newer than guest memory. A drain waits for the
// back's idle hook, so the state read here is the back's settled state.
bool MustFlushSemaphore(DmaPusher& dma_pusher, DAddr device, size_t size,
                        VideoCommon::CacheType type) {
    return dma_pusher.rasterizer->MustFlushRegion(device, size, type);
}

// Reads a semaphore word as a GPU acquire sees it, flushing a GPU-written copy out of the buffer
// cache first. A mirrored release the guest memory does not hold counts (Nx2MirrorShadow).
u32 ReadSemaphoreWord(DmaPusher& dma_pusher, GPUVAddr address) {
    const auto device = dma_pusher.memory_manager.GpuToCpuAddress(address);
    if (device && MustFlushSemaphore(dma_pusher, *device, sizeof(u32),
                                     VideoCommon::CacheType::BufferCache)) {
        VideoCommon::GpuSplit::Get().Run(
            [rasterizer = dma_pusher.rasterizer, device = *device] {
                rasterizer->FlushRegion(device, sizeof(u32), VideoCommon::CacheType::BufferCache);
            },
            VideoCommon::DrainSite::SemaphoreFlush);
    }
    const u32 guest = dma_pusher.memory_manager.Read<u32>(address);
    if (!device) {
        return guest;
    }
    return Nx2MirrorShadow::Get().Read(*device, guest).value_or(guest);
}

// With the GPU thread split (gpu_split.h) the rasterizer belongs to the back thread: work that
// only feeds it runs there in order; reads of what it wrote first wait for it (DrainBack).
template <typename Func>
void OnBack(const Func& func) {
    if (auto& split = VideoCommon::GpuSplit::Get(); split.Active()) {
        split.Defer(func);
        // Semaphore and fence writes: they end the front's macro DMA read snapshots.
        split.NoteUnrangedWriter();
    } else {
        VideoCommon::Nx2FastDraw::BreakUnsplit(VideoCommon::Nx2FastDraw::Reason::Call);
        func();
    }
}

// Drains the back before a semaphore read. Flushes the read needs still run on the back
// (ReadSemaphoreWord).
void DrainBack() {
    VideoCommon::GpuSplit::Get().Drain(VideoCommon::DrainSite::Acquire);
}

bool Meets(u32 word, u32 value, bool wrapping) {
    return wrapping ? static_cast<s32>(word - value) >= 0 : word >= value;
}

// The last payload the front released to each word, until the word in memory shows it. A
// release is a fence write: it reaches memory when the GPU signals the fence, well after the
// back ran it, so the front almost never saw its own releases met (T-133: 3,788 acquires passed,
// 210,484 drained, the front still 534 ms a second in the drain).
class QueuedReleases {
public:
    static QueuedReleases& Get() {
        static QueuedReleases instance;
        return instance;
    }

    void Add(GPUVAddr address, u32 payload) {
        std::scoped_lock lock{mutex};
        const auto [it, added] = words.try_emplace(address & ~GPUVAddr{3});
        ++it->second.pending;
        it->second.payload = payload;
        it->second.position = 0; // Sent sets it once the entry is in the split
        if (added) {
            total.fetch_add(1, std::memory_order_release);
        }
    }

    // A fence-flagged release the back ran (an engine's report semaphore or the puller's), which
    // reaches memory when the GPU signals the fence. A later release the front queued to the
    // word keeps its payload. Words never acquired are swept once the table grows.
    void Ran(GPUVAddr address, u32 payload) {
        std::scoped_lock lock{mutex};
        if (words.size() >= max_words) {
            std::erase_if(words, [](const auto& entry) { return entry.second.pending == 0; });
            total.store(words.size(), std::memory_order_release);
        }
        const auto [it, added] = words.try_emplace(address & ~GPUVAddr{3});
        if (it->second.pending == 0) {
            it->second.payload = payload;
            it->second.position = 0;
        }
        if (added) {
            total.fetch_add(1, std::memory_order_release);
        }
    }

    /// The release just Added to the word is in the split, run by the back by `position`.
    void Sent(GPUVAddr address, u64 position) {
        std::scoped_lock lock{mutex};
        if (const auto it = words.find(address & ~GPUVAddr{3}); it != words.end()) {
            it->second.position = position;
        }
    }

    struct Queued {
        u32 payload;
        u64 position; ///< 0: unknown
    };
    /// The last release queued to the word while the back has yet to run it. None when no
    /// release to it is queued; position 0 when the front can't place the last one.
    [[nodiscard]] std::optional<Queued> LastQueued(GPUVAddr address) {
        if (total.load(std::memory_order_acquire) == 0) {
            return std::nullopt;
        }
        std::scoped_lock lock{mutex};
        const auto it = words.find(address & ~GPUVAddr{3});
        if (it == words.end() || it->second.pending == 0) {
            return std::nullopt;
        }
        return Queued{it->second.payload, it->second.position};
    }

    void Done(GPUVAddr address) {
        std::scoped_lock lock{mutex};
        if (const auto it = words.find(address & ~GPUVAddr{3}); it != words.end()) {
            --it->second.pending;
        }
    }

    // The payload of a release to the word that memory does not show yet.
    [[nodiscard]] std::optional<u32> Unlanded(GPUVAddr address, u32 word, bool wrapping) {
        if (total.load(std::memory_order_acquire) == 0) {
            return std::nullopt;
        }
        std::scoped_lock lock{mutex};
        const auto it = words.find(address & ~GPUVAddr{3});
        if (it == words.end()) {
            return std::nullopt;
        }
        if (it->second.pending == 0 && Meets(word, it->second.payload, wrapping)) {
            words.erase(it);
            total.fetch_sub(1, std::memory_order_release);
            return std::nullopt;
        }
        return it->second.payload;
    }

    [[nodiscard]] std::string Describe() {
        std::scoped_lock lock{mutex};
        std::string text = fmt::format("{} words", words.size());
        size_t listed = 0;
        for (const auto& [address, release] : words) {
            if (listed++ == 16) {
                text += ", ...";
                break;
            }
            text += fmt::format("{}{:#x}: {} pending, payload {:#x}, by position {}",
                                listed == 1 ? ": " : "; ", address, release.pending,
                                release.payload, release.position);
        }
        return text;
    }

    /// Whether a release to the word was queued or ran and memory may not show it yet.
    [[nodiscard]] bool Has(GPUVAddr address) {
        if (total.load(std::memory_order_acquire) == 0) {
            return false;
        }
        std::scoped_lock lock{mutex};
        return words.contains(address & ~GPUVAddr{3});
    }

private:
    struct Release {
        u32 pending{};
        u32 payload{};
        u64 position{}; ///< Split position the last queued release runs by (0: unknown)
    };
    static constexpr std::size_t max_words = 4096;
    std::mutex mutex;
    std::unordered_map<GPUVAddr, Release> words;
    std::atomic<u64> total{};
};

// A greater-or-equal acquire passes without a drain when the word in memory meets it, or when
// the last release the front sent to the word does: the back runs that release before anything
// sent after the acquire, and the GPU completes it first in the same queue. A pending release
// that doesn't meet the value comes before the acquire in the stream, so it still drains.
// Draining at every acquire made the front wait for every queued draw (T-132: 532 ms a second,
// while the back waited 300 ms a second for the front).
bool MetWithoutDrain(DmaPusher& dma_pusher, GPUVAddr address, u32 value, bool wrapping) {
    if (!VideoCommon::GpuSplit::Get().Active()) {
        return false;
    }
    u32 word = dma_pusher.memory_manager.Read<u32>(address);
    if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(address)) {
        word = Nx2MirrorShadow::Get().Read(*device, word).value_or(word);
    }
    auto& stats = VideoCommon::g_acquire_stats;
    bool met = false;
    bool by_queued = false;
    if (const auto payload = QueuedReleases::Get().Unlanded(address, word, wrapping)) {
        met = Meets(*payload, value, wrapping);
        by_queued = met;
        VideoCommon::Count(met ? stats.by_queued : stats.drain_queued);
    } else {
        met = Meets(word, value, wrapping);
    }
    VideoCommon::Count(met ? stats.passed : stats.drained);
    if (met && VideoCommon::g_acquire_verify) [[unlikely]] {
        // DUFOLIUM_ACQUIRE_VERIFY: drain anyway and read the word as a drained acquire would.
        DrainBack();
        VideoCommon::Count(stats.verified);
        if (!Meets(ReadSemaphoreWord(dma_pusher, address), value, wrapping)) {
            VideoCommon::Count(by_queued ? stats.unlanded : stats.mismatches);
        }
    }
    VideoCommon::GpuSplit::Get().ReportAcquire();
    return met;
}

// Where an acquire-site drain comes from, for ReportAcquire (log only).
enum class DrainFrom { Handler, Poll };

void DrainBackFrom(DrainFrom from) {
    if (!VideoCommon::g_acquire_counting) {
        DrainBack();
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    DrainBack();
    const auto ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - start)
                                         .count());
    auto& stats = VideoCommon::g_acquire_stats;
    const bool handler = from == DrainFrom::Handler;
    VideoCommon::Count(handler ? stats.handler_drains : stats.poll_drains);
    VideoCommon::Count(handler ? stats.handler_drain_ns : stats.poll_drain_ns, ns);
}

// DUFOLIUM_GPU_PROFILE (or ACQUIRE_VERIFY): handler drains by semaphore word, logged every 10 s
// with the ones that cost the most first. Says what the front waits on: a word a release queued
// in the split (the back writes it, or the GPU at the release's fence) or one nothing queued (the
// GPU's own writes, a query, or the CPU), and whether the drain was enough.
class AcquireSites {
public:
    void Note(GPUVAddr address, u32 operation, u64 ns, bool met, bool queued, bool diverted) {
        Site& site = sites[address];
        site.diverted += diverted ? 1 : 0;
        site.operation = operation;
        ++site.count;
        site.ns += ns;
        site.unmet += met ? 0 : 1;
        site.queued += queued ? 1 : 0;
        const auto now = std::chrono::steady_clock::now();
        if (last_log == std::chrono::steady_clock::time_point{}) {
            last_log = now;
        }
        if (now - last_log < std::chrono::seconds{10}) {
            return;
        }
        last_log = now;
        std::vector<std::pair<GPUVAddr, Site>> top(sites.begin(), sites.end());
        std::ranges::sort(top, [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
        std::string text;
        for (size_t i = 0; i < (std::min)(top.size(), size_t{8}); ++i) {
            const auto& [where, s] = top[i];
            text += fmt::format(" | {:#x} op {}: {} drains, {:.1f} ms, {} unmet, {} queued, {} "
                                "mirror-diverted",
                                where, s.operation, s.count, static_cast<double>(s.ns) / 1e6,
                                s.unmet, s.queued, s.diverted);
        }
        LOG_INFO(HW_GPU, "Handler drains by word in 10 s ({} words){}", sites.size(), text);
        sites.clear();
    }

private:
    struct Site {
        u32 operation{};
        u64 count{};
        u64 ns{};
        u64 unmet{};
        u64 queued{};
        u64 diverted{};
    };
    std::unordered_map<GPUVAddr, Site> sites;
    std::chrono::steady_clock::time_point last_log{};
};

AcquireSites& GetAcquireSites() {
    static AcquireSites sites; // the front's thread only (SEM_EXECUTE runs there)
    return sites;
}

// PERF-71 (DUFOLIUM_PERF_ACQUIRE_UNMET_SKIP, a test): a SEM_EXECUTE acquire that its drain
// leaves unmet goes on anyway (the front never blocks on one), so for such a word the drain only
// cost the front its wait for the back. A (word, op) whose last UnmetStreak drains all left it
// unmet skips the drain, as a met-without-drain acquire does (pending fences released on the
// back), except every RecheckEvery-th acquire, which drains and relearns. A met drain resets the
// streak; a relearn drain that finds the word met counts a mispredict, and a word whose
// mispredicts pass 10% of its relearns (after MinRechecks) never skips again.
// Two sites: SEM_EXECUTE acquires (pure acquire ops 0/2/3/4/5 only), where =1 skips only while
// the back has no queued guest-memory writes (reports, copies, compute, releases) that the drain
// would land first and =2 skips regardless (a measurement, never a default); and the Switch 2
// semaphore-trigger acquires (the hot site: ~6k handler drains per 10 s in town), where an unmet
// drain suspends the channel. There a skip suspends at once and leaves the drain to the polls,
// through the existing HANDLER_NO_DRAIN path and its guards (no release queued to the word, no
// queued write to it, not GPU-written), so only the learning is new there.
class UnmetWords {
public:
    static constexpr u32 UnmetStreak = 4;
    static constexpr u32 RecheckEvery = 16;
    static constexpr u32 MinRechecks = 10;

    static int Mode() {
        static const int mode = [] {
            const char* const value = std::getenv("DUFOLIUM_PERF_ACQUIRE_UNMET_SKIP");
            const int parsed =
                value != nullptr && value[0] >= '1' && value[0] <= '3' ? value[0] - '0' : 0;
            if (parsed != 0) {
                LOG_INFO(HW_GPU, "Acquires: drains skipped for words that drains leave unmet "
                                 "(PERF-71, {})",
                         parsed == 1   ? "execute: only with no queued memory writes"
                         : parsed == 2 ? "execute: ungated (a measurement)"
                                       : "as 1, and a learned trigger suspension submits the "
                                         "back's queued work at once");
            }
            return parsed;
        }();
        return mode;
    }
    static bool Enabled() {
        return Mode() != 0;
    }
    /// =3: a learned trigger suspension also has the back release fences (commit and submit
    /// what is queued), so the GPU starts on the work that produces the value without a drain.
    static bool SubmitAtSuspend() {
        return Mode() == 3;
    }

    /// A suspended trigger acquire was met: how long since it started, by kind.
    void Resumed(bool learned, std::chrono::steady_clock::duration waited) {
        auto& samples = learned ? learned_waits : normal_waits;
        if (samples.size() < 65536) {
            samples.push_back(static_cast<u32>(
                std::chrono::duration_cast<std::chrono::microseconds>(waited).count()));
        }
    }

    /// Whether this acquire skips its drain (counts the acquire). `recheck` is set when it drains
    /// to relearn a word that was skipping.
    bool Skip(GPUVAddr address, u32 operation, bool trigger, bool& recheck) {
        recheck = false;
        Word& word = words[Key(address, operation, trigger)];
        if (word.banned || word.unmet < UnmetStreak) {
            return false;
        }
        if (++word.skipped % RecheckEvery == 0) {
            recheck = true;
            return false;
        }
        if (!trigger && Mode() == 1 && !VideoCommon::GpuSplit::Get().MemoryWritesRan()) {
            ++gated;
            return false;
        }
        ++(trigger ? trigger_skips : skips[operation]);
        return true;
    }

    void Drained(GPUVAddr address, u32 operation, bool trigger, bool met, bool recheck) {
        Word& word = words[Key(address, operation, trigger)];
        if (recheck) {
            ++word.rechecks;
            ++rechecks;
            if (met) {
                ++word.mispredicts;
                ++mispredicts;
                if (word.rechecks >= MinRechecks && word.mispredicts * 10 > word.rechecks) {
                    word.banned = true;
                    ++bans;
                }
            }
        }
        word.unmet = met ? 0 : word.unmet + 1;
        if (words.size() > 4096) {
            std::erase_if(words, [](const auto& entry) {
                return entry.second.unmet == 0 && !entry.second.banned;
            });
        }
    }

    void MaybeReport() {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_log < std::chrono::seconds{10}) {
            return;
        }
        last_log = now;
        LOG_INFO(HW_GPU,
                 "Acquires (PERF-71) in 10 s: skipped {} trigger (suspended at once, {} of them "
                 "kept by the guards), execute op0 {} op2 {} op3 {} op4 {} op5 {}, {} kept by "
                 "queued writes, {} relearns ({} found met), {} words banned; {} words skipping",
                 trigger_skips, trigger_guarded, skips[0], skips[2], skips[3], skips[4], skips[5],
                 gated, rechecks, mispredicts,
                 bans, std::ranges::count_if(words, [](const auto& entry) {
                     return !entry.second.banned && entry.second.unmet >= UnmetStreak;
                 }));
        const auto percentiles = [](std::vector<u32>& samples) {
            if (samples.empty()) {
                return std::string{"none"};
            }
            std::ranges::sort(samples);
            u64 total = 0;
            for (const u32 sample : samples) {
                total += sample;
            }
            return fmt::format("{} waits, median {} us, p90 {} us, {:.1f} ms total", samples.size(),
                               samples[samples.size() / 2], samples[samples.size() * 9 / 10],
                               static_cast<double>(total) / 1000.0);
        };
        LOG_INFO(HW_GPU, "Acquires (PERF-71) suspend to met in 10 s: learned skips {}; others {}",
                 percentiles(learned_waits), percentiles(normal_waits));
        learned_waits.clear();
        normal_waits.clear();
        skips = {};
        trigger_skips = trigger_guarded = gated = rechecks = mispredicts = bans = 0;
    }

private:
    // Keyed on (word, op), not the payload: a word's payload usually rises every frame, so a
    // payload key would never build a streak. The relearn and mispredict counts cover a new
    // payload being met.
    static u64 Key(GPUVAddr address, u32 operation, bool trigger) {
        return (address << 5) | (trigger ? 0x10U : 0U) | (operation & 0xfU);
    }

public:
    /// A trigger skip the HANDLER_NO_DRAIN guards turned back into a drain.
    void TriggerGuarded() {
        --trigger_skips;
        ++trigger_guarded;
    }

private:
    struct Word {
        u32 unmet{};
        u32 skipped{};
        u32 rechecks{};
        u32 mispredicts{};
        bool banned{};
    };
    std::unordered_map<u64, Word> words;
    std::array<u64, 6> skips{};
    u64 trigger_skips{};
    u64 trigger_guarded{};
    std::vector<u32> learned_waits;
    std::vector<u32> normal_waits;
    u64 gated{};
    u64 rechecks{};
    u64 mispredicts{};
    u64 bans{};
    std::chrono::steady_clock::time_point last_log{};
};

UnmetWords& GetUnmetWords() {
    static UnmetWords words; // the front's thread only (SEM_EXECUTE runs there)
    return words;
}

// Whether the word met the acquire right after its drain.
void CountDrainResult(DrainFrom from, bool met) {
    auto& stats = VideoCommon::g_acquire_stats;
    if (from == DrainFrom::Handler) {
        VideoCommon::Count(met ? stats.handler_met : stats.handler_unmet);
    } else {
        VideoCommon::Count(met ? stats.poll_met : stats.poll_unmet);
    }
}

// Defers a semaphore release to the back, known to MetWithoutDrain until memory shows it.
template <typename Func>
void ReleaseOnBack(GPUVAddr address, u32 payload, const Func& func) {
    QueuedReleases::Get().Add(address, payload);
    OnBack([address, func] {
        func();
        QueuedReleases::Get().Done(address);
    });
    if (auto& split = VideoCommon::GpuSplit::Get(); split.Active()) {
        QueuedReleases::Get().Sent(address, split.SentPosition());
    }
}

// DUFOLIUM_PERF_ACQUIRE_SETTLED (on Dufolium's release tracking). An equal or mask acquire's word may go down as well as up, so
// "meets it now" says nothing about what it holds once the back ran the queued work. Only that
// settled value decides, where the front can tell it:
//  - the last release queued to the word, still unrun, with nothing that may write anywhere
//    sent after it: the back writes that payload last, before anything sent after the acquire;
//  - or, with no release to the word queued or unlanded, memory, once the back ran every entry
//    that may write anywhere and the word's page holds no GPU data the caches would flush.
// Anything else (unaligned, a diverted mirror word, an engine report the front can't value, a
// release it can't place) is unknown: the acquire drains as before.
enum class Settled { Met, MetByQueued, Unmet, Unknown };

// With GPU_PROFILE: why settled acquires were unknown, logged every 10 s.
enum class UnknownWhy : u32 {
    Unaligned, NoDevice, Mirror, NotedUnknown, QueuedUnplaced, AnywhereAfterRelease,
    NotedOther, RanUnlanded, NotedReport, BackBehindAnywhere, GpuWritten, Count
};
void CountUnknown(UnknownWhy why) {
    if (!VideoCommon::g_acquire_counting) {
        return;
    }
    static std::array<u64, static_cast<size_t>(UnknownWhy::Count)> counts{};
    static auto last_log = std::chrono::steady_clock::now();
    ++counts[static_cast<size_t>(why)];
    if (const auto now = std::chrono::steady_clock::now();
        now - last_log >= std::chrono::seconds{10}) {
        last_log = now;
        LOG_INFO(HW_GPU,
                 "Settled acquires unknown in 10 s: unaligned {} no device {} mirror {} "
                 "noted unknown {} queued unplaced {} anywhere-writes after release {} noted "
                 "other payload {} ran unlanded {} noted report {} back behind anywhere-writes {} "
                 "GPU-written page {}",
                 counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], counts[6],
                 counts[7], counts[8], counts[9], counts[10]);
        counts = {};
    }
}

Settled SettledWithoutDrain(DmaPusher& dma_pusher, const Puller::PendingAcquire& acquire) {
    auto& split = VideoCommon::GpuSplit::Get();
    if (!VideoCommon::g_perf_acquire_settled || !split.Active()) {
        return Settled::Unknown;
    }
    if ((acquire.address & 3) != 0) {
        CountUnknown(UnknownWhy::Unaligned);
        return Settled::Unknown;
    }
    const auto device = dma_pusher.memory_manager.GpuToCpuAddress(acquire.address);
    if (!device) {
        CountUnknown(UnknownWhy::NoDevice);
        return Settled::Unknown;
    }
    if (Nx2MirrorShadow::Get().Diverts(*device)) {
        CountUnknown(UnknownWhy::Mirror);
        return Settled::Unknown;
    }
    const auto noted = split.QueuedSemaphoreWriteAt(*device);
    if (noted && !noted->known) {
        CountUnknown(UnknownWhy::NotedUnknown);
        return Settled::Unknown;
    }
    const u64 anywhere = split.AnyWritesPosition();
    if (const auto queued = QueuedReleases::Get().LastQueued(acquire.address)) {
        if (queued->position == 0) {
            CountUnknown(UnknownWhy::QueuedUnplaced);
            return Settled::Unknown;
        }
        if (queued->position < anywhere) {
            CountUnknown(UnknownWhy::AnywhereAfterRelease);
            return Settled::Unknown;
        }
        if (noted && noted->payload != queued->payload) {
            CountUnknown(UnknownWhy::NotedOther);
            return Settled::Unknown;
        }
        return acquire.Matches(queued->payload) ? Settled::MetByQueued : Settled::Unmet;
    }
    // A release the back ran whose fence has yet to land, or the 3D engine's noted report.
    if (noted || QueuedReleases::Get().Has(acquire.address)) {
        CountUnknown(noted ? UnknownWhy::NotedReport : UnknownWhy::RanUnlanded);
        return Settled::Unknown;
    }
    // Read after the back's position: it marks the pages its stores wrote before it moves on.
    if (split.RanPosition() < anywhere) {
        CountUnknown(UnknownWhy::BackBehindAnywhere);
        return Settled::Unknown;
    }
    if (Nx2MayBeGpuWritten(*device, sizeof(u32))) {
        CountUnknown(UnknownWhy::GpuWritten);
        return Settled::Unknown;
    }
    const u32 guest = dma_pusher.memory_manager.Read<u32>(acquire.address);
    const u32 word = Nx2MirrorShadow::Get().Read(*device, guest).value_or(guest);
    return acquire.Matches(word) ? Settled::Met : Settled::Unmet;
}

// Counts a settled decision; returns whether the acquire passes without a drain. VERIFY drains
// anyway and checks a pass against the word as a drained acquire reads it.
bool PassSettled(DmaPusher& dma_pusher, const Puller::PendingAcquire& acquire, Settled settled) {
    auto& stats = VideoCommon::g_acquire_stats;
    switch (settled) {
    case Settled::Unknown:
        VideoCommon::Count(stats.settled_unknown);
        return false;
    case Settled::Unmet:
        VideoCommon::Count(stats.settled_unmet);
        return false;
    case Settled::MetByQueued:
        VideoCommon::Count(stats.settled_by_queued);
        [[fallthrough]];
    case Settled::Met:
        break;
    }
    VideoCommon::Count(stats.settled_passed);
    // What the front reads after the acquire (a command list it guards) waits for the work sent
    // before it.
    VideoCommon::GpuSplit::Get().NoteSync();
    if (VideoCommon::g_acquire_verify) [[unlikely]] {
        DrainBack();
        VideoCommon::Count(stats.verified);
        if (!acquire.Matches(ReadSemaphoreWord(dma_pusher, acquire.address))) {
            VideoCommon::Count(settled == Settled::MetByQueued ? stats.unlanded
                                                               : stats.mismatches);
        }
    }
    VideoCommon::GpuSplit::Get().ReportAcquire();
    return true;
}

// The fence manager records into the scheduler and downloads the CPU's writes over GPU data:
// the back's state, which a drained back still uses from its idle hook (it submits).
void ReleaseFences(DmaPusher& dma_pusher) {
    auto& split = VideoCommon::GpuSplit::Get();
    if (split.Active()) {
        split.NoteUnrangedWriter();
    }
    split.Run(
        [rasterizer = dma_pusher.rasterizer] { rasterizer->ReleaseFences(); },
        VideoCommon::DrainSite::FenceRelease);
}

} // Anonymous namespace

void NoteReleaseRan(GPUVAddr address, u32 payload) {
    if (!VideoCommon::GpuSplit::Get().Active()) {
        return;
    }
    QueuedReleases::Get().Ran(address, payload);
}

// The back runs the engine's method, whose report is the release, then this entry: Done pairs
// with this Add whatever else reaches the word. Nothing is written here (Writes::Noted), and no
// draw resolves differently (FastDrawNeutral).
void QueueEngineRelease(GPUVAddr address, u32 payload) {
    auto& split = VideoCommon::GpuSplit::Get();
    QueuedReleases::Get().Add(address, payload);
    VideoCommon::Count(VideoCommon::g_acquire_stats.engine_releases);
    Common::SwitchUse::Add(Common::SwitchUse::Id::EngineReleases);
    split.Defer([address] { QueuedReleases::Get().Done(address); },
                VideoCommon::GpuSplit::FastDrawNeutral, VideoCommon::GpuSplit::Writes::Noted);
    // The engine's report was sent just before this entry, and nothing between.
    QueuedReleases::Get().Sent(address, split.SentPosition());
}

std::string DescribeQueuedReleases() {
    return QueuedReleases::Get().Describe();
}

bool Puller::PendingAcquire::Matches(u32 current) const {
    switch (static_cast<GpuSemaphoreOperation>(operation)) {
    case GpuSemaphoreOperation::AcquireEqual:
        return current == value;
    case GpuSemaphoreOperation::AcquireGequal:
        return current >= value;
    case GpuSemaphoreOperation::AcquireMask:
        return (current & value) != 0;
    default:
        return true;
    }
}

// DUFOLIUM_PERF_POLL_DRAIN: whether this poll of the suspended acquire drains the back. Always
// once its last drain is 1 ms old, so a release the front can't see (a long report, a QMD or DMA
// release, a reduction) is never more than about a millisecond late.
bool Puller::PollDrains(DmaPusher& dma_pusher) {
    auto& acquire = *pending_acquire;
    auto& split = VideoCommon::GpuSplit::Get();
    if (std::chrono::steady_clock::now() - acquire.last_drain >= std::chrono::milliseconds{1}) {
        VideoCommon::Count(VideoCommon::g_acquire_stats.poll_forced);
        return true;
    }
    const auto known_queued = [&] {
        if (QueuedReleases::Get().Has(acquire.address)) {
            return true;
        }
        const auto device = dma_pusher.memory_manager.GpuToCpuAddress(acquire.address);
        return device && split.QueuedSemaphoreWriteAt(*device).has_value();
    };
    if (VideoCommon::g_perf_poll_drain == 2) {
        return known_queued();
    }
    if (split.SentPosition() == acquire.drained_at) {
        return false; // Nothing sent since the last drain could release it.
    }
    return known_queued() || split.BackBehind();
}

bool Puller::CanResumeAcquire(DmaPusher& dma_pusher) {
    if (!pending_acquire) {
        return true;
    }
    auto& stats = VideoCommon::g_acquire_stats;
    VideoCommon::Count(stats.acquire_polls);
    if (Nx2SemaphoreWaiters::Get().Latched(this)) {
        VideoCommon::Count(stats.latched);
        VideoCommon::Nx2WaitReasons::NoteResume(VideoCommon::Nx2WaitReasons::Resume::Latch);
        return true;
    }
    if (static_cast<GpuSemaphoreOperation>(pending_acquire->operation) ==
            GpuSemaphoreOperation::AcquireGequal &&
        MetWithoutDrain(dma_pusher, pending_acquire->address, pending_acquire->value, false)) {
        VideoCommon::Nx2WaitReasons::NoteResume(VideoCommon::Nx2WaitReasons::Resume::Memory);
        return true;
    }
    if (static_cast<GpuSemaphoreOperation>(pending_acquire->operation) !=
            GpuSemaphoreOperation::AcquireGequal &&
        VideoCommon::g_perf_acquire_settled) {
        const Settled settled = SettledWithoutDrain(dma_pusher, *pending_acquire);
        if (PassSettled(dma_pusher, *pending_acquire, settled)) {
            VideoCommon::Nx2WaitReasons::NoteResume(VideoCommon::Nx2WaitReasons::Resume::Settled);
            return true;
        }
        if (settled == Settled::Unmet && VideoCommon::GpuSplit::Get().Active() &&
            std::chrono::steady_clock::now() - pending_acquire->last_drain <
                std::chrono::milliseconds{1}) {
            // Nothing queued changes the word to meet it: wait without a drain, at most 1 ms
            // between drains (a release none of the above sees still lands).
            VideoCommon::Count(stats.polls);
            return false;
        }
    }
    auto& split = VideoCommon::GpuSplit::Get();
    // PERF-2b: only a greater-or-equal acquire may skip the drain. An equal or mask acquire
    // could resume on a word a release still queued on the back is about to overwrite, so it
    // drains as before.
    const bool may_skip = static_cast<GpuSemaphoreOperation>(pending_acquire->operation) ==
                          GpuSemaphoreOperation::AcquireGequal;
    if (VideoCommon::g_perf_poll_drain != 0 && may_skip && split.Active() &&
        !PollDrains(dma_pusher)) {
        // DUFOLIUM_PERF_POLL_DRAIN: no release to the word can be waiting on the back, so
        // draining it only waits for unrelated work: read the word as memory holds it (CPU
        // releases land there at once), as MetWithoutDrain does.
        VideoCommon::Count(stats.poll_skips);
        u32 word = dma_pusher.memory_manager.Read<u32>(pending_acquire->address);
        if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(pending_acquire->address)) {
            word = Nx2MirrorShadow::Get().Read(*device, word).value_or(word);
        }
        const bool met = pending_acquire->Matches(word);
        if (!met && VideoCommon::g_acquire_verify) [[unlikely]] {
            DrainBack();
            VideoCommon::Count(stats.verified);
            if (Nx2SemaphoreWaiters::Get().Latched(this) ||
                pending_acquire->Matches(ReadSemaphoreWord(dma_pusher, pending_acquire->address))) {
                VideoCommon::Count(stats.late);
            }
        }
        if (met) {
            VideoCommon::Count(stats.poll_skip_resumes);
            VideoCommon::Nx2WaitReasons::NoteResume(VideoCommon::Nx2WaitReasons::Resume::Memory);
            return true;
        }
        VideoCommon::Count(stats.polls);
        return false;
    }
    // The release may still be queued for the split GPU thread's back half (and the caches
    // ReadSemaphoreWord asks are its state).
    DrainBackFrom(DrainFrom::Poll);
    if (VideoCommon::g_perf_poll_drain != 0 || VideoCommon::g_perf_acquire_settled) {
        pending_acquire->last_drain = std::chrono::steady_clock::now();
        pending_acquire->drained_at = split.SentPosition();
    }
    const u32 current = ReadSemaphoreWord(dma_pusher, pending_acquire->address);
    if (Nx2SemaphoreWaiters::Get().Latched(this)) {
        if (static std::atomic<u32> rescued{};
            !pending_acquire->Matches(current) && rescued.fetch_add(1) < 64) {
            LOG_INFO(HW_GPU, "Channel {} met semaphore {:#x} value {:#x} at its release (now {:#x})",
                     dma_pusher.channel_state.bind_id, pending_acquire->address,
                     pending_acquire->value, current);
        }
        CountDrainResult(DrainFrom::Poll, true);
        VideoCommon::Count(stats.latched);
        VideoCommon::Nx2WaitReasons::NoteResume(VideoCommon::Nx2WaitReasons::Resume::Latch);
        return true;
    }
    const bool met_after_drain = pending_acquire->Matches(current);
    CountDrainResult(DrainFrom::Poll, met_after_drain);
    if (met_after_drain) {
        VideoCommon::Count(stats.poll_read_resumes);
        VideoCommon::Nx2WaitReasons::NoteResume(VideoCommon::Nx2WaitReasons::Resume::AfterDrain);
        return true;
    }
    // With delayed fence operations (Balanced or Accurate fences, accurate GPU), a release
    // queued after the acquire released the fences waits in the caches for the next fence. With
    // every channel waiting none comes: release them again now and then while waiting.
    const bool delayed = Settings::IsGPUFenceBehaviorDefault()
                             ? Settings::IsGPULevelHighAt(Settings::HighGate::AcquireRefence)
                             : Settings::IsGPUFenceBehaviorBalanced() ||
                                   Settings::IsGPUFenceBehaviorAccurate();
    if (const auto now = std::chrono::steady_clock::now();
        delayed && now - pending_acquire->last_fences >= std::chrono::milliseconds{1}) {
        pending_acquire->last_fences = now;
        ReleaseFences(dma_pusher);
        if (Nx2SemaphoreWaiters::Get().Latched(this)) {
            VideoCommon::Count(stats.latched);
            VideoCommon::Nx2WaitReasons::NoteResume(VideoCommon::Nx2WaitReasons::Resume::AfterFences);
            return true;
        }
        if (pending_acquire->Matches(ReadSemaphoreWord(dma_pusher, pending_acquire->address))) {
            VideoCommon::Count(stats.poll_read_resumes);
            VideoCommon::Nx2WaitReasons::NoteResume(VideoCommon::Nx2WaitReasons::Resume::AfterFences);
            return true;
        }
    }
    if (!pending_acquire->reported &&
        std::chrono::steady_clock::now() - pending_acquire->since > std::chrono::seconds{2}) {
        pending_acquire->reported = true;
        const auto device = dma_pusher.memory_manager.GpuToCpuAddress(pending_acquire->address);
        if (SemaphoreRingEnabled()) {
            DumpSemaphoreRing(pending_acquire->address, dma_pusher.channel_state.bind_id);
        }
        LOG_WARNING(HW_GPU, "Channel {} waits on semaphore {:#x} (op {}, {:#x}, now {:#x}) for 2 s; "
                    "device {:#x}, buffer cache holds GPU data: {}, words {:08x} {:08x} {:08x} {:08x}",
                    dma_pusher.channel_state.bind_id, pending_acquire->address,
                    pending_acquire->operation, pending_acquire->value, current, device.value_or(0),
                    device && MustFlushSemaphore(dma_pusher, *device, 16, VideoCommon::CacheType::All),
                    dma_pusher.memory_manager.Read<u32>(pending_acquire->address & ~GPUVAddr{0xf}),
                    dma_pusher.memory_manager.Read<u32>((pending_acquire->address & ~GPUVAddr{0xf}) + 4),
                    dma_pusher.memory_manager.Read<u32>((pending_acquire->address & ~GPUVAddr{0xf}) + 8),
                    dma_pusher.memory_manager.Read<u32>((pending_acquire->address & ~GPUVAddr{0xf}) + 12));
    }
    return false;
}

bool Puller::ResumeAcquire(DmaPusher& dma_pusher) {
    if (!CanResumeAcquire(dma_pusher)) {
        return false;
    }
    // Only a resume from a suspension counts: DmaPusher::Step calls this before every entry, and
    // counting those made the count odd ("suspended") at random, so submit-time snapshots were
    // thrown away for about half of all entries (CommandList::snapshot_suspensions).
    if (pending_acquire) {
        if (UnmetWords::Enabled()) {
            GetUnmetWords().Resumed(pending_acquire->learned_skip,
                                    std::chrono::steady_clock::now() - pending_acquire->since);
        }
        OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->InvalidateGPUCache(); });
        pending_acquire.reset();
        Common::Nx2ATrace::SetCounter("AcquireSuspended", 0);
        dma_pusher.suspensions.fetch_add(1, std::memory_order_release);
        Nx2SemaphoreWaiters::Get().Remove(this);
    }
    return true;
}

void Puller::ProcessBindMethod(DmaPusher& dma_pusher, const MethodCall& method_call) {
    LOG_DEBUG(HW_GPU, "Binding subchannel {} to engine {:#x}", method_call.subchannel, method_call.argument);
    u32 engine = method_call.argument;
    if ((engine & ~Gf100BindClassMask) != 0 && (engine & ~Gf100BindValidMask) == 0) {
        engine &= Gf100BindClassMask;
    }
    // Switch 2 binds Ampere classes; run them on the Maxwell engines (same method layout for
    // most state). Class 0 unbinds the subchannel.
    switch (engine & 0xFFFF) {
    case 0xC797: // AMPERE_B
        engine = static_cast<u32>(EngineID::MAXWELL_B);
        break;
    case 0xC7C0: // AMPERE_COMPUTE_B
        engine = static_cast<u32>(EngineID::KEPLER_COMPUTE_B);
        break;
    case 0xC7B5: // AMPERE_DMA_COPY_B
        engine = static_cast<u32>(EngineID::MAXWELL_DMA_COPY_A);
        break;
    case 0x0:
        if (g_nx2_ampere) {
            LOG_DEBUG(HW_GPU, "Switch 2 unbinds subchannel {}", method_call.subchannel);
            return;
        }
        break;
    default:
        break;
    }

    const auto engine_id = static_cast<EngineID>(engine);
    bound_engines[method_call.subchannel] = engine_id;
    switch (engine_id) {
    case EngineID::FERMI_TWOD_A:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->fermi_2d, method_call.subchannel, EngineTypes::Fermi2D);
        break;
    case EngineID::MAXWELL_B:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->maxwell_3d, method_call.subchannel, EngineTypes::Maxwell3D);
        break;
    case EngineID::KEPLER_COMPUTE_B:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->kepler_compute, method_call.subchannel, EngineTypes::KeplerCompute);
        break;
    case EngineID::MAXWELL_DMA_COPY_A:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->maxwell_dma, method_call.subchannel, EngineTypes::MaxwellDMA);
        break;
    case EngineID::KEPLER_INLINE_TO_MEMORY_B:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->kepler_memory, method_call.subchannel, EngineTypes::KeplerMemory);
        break;
    case EngineID::NV01_TIMER:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->nv01_timer, method_call.subchannel, EngineTypes::Nv01Timer);
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented engine {:04X}", engine_id);
        break;
    }
}

void Puller::ProcessFenceActionMethod(DmaPusher& dma_pusher) {
    switch (regs.fence_action.op) {
    case Puller::FenceOperation::Acquire:
        // UNIMPLEMENTED_MSG("Channel Scheduling pending.");
        // WaitFence(regs.fence_action.syncpoint_id, regs.fence_value);
        OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->ReleaseFences(); });
        VideoCommon::GpuSplit::Get().NoteSync();
        break;
    case Puller::FenceOperation::Increment:
        OnBack([rasterizer = dma_pusher.rasterizer, id = static_cast<u32>(regs.fence_action.syncpoint_id.Value())] {
            rasterizer->SignalSyncPoint(id);
        });
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented operation {}", regs.fence_action.op.Value());
        break;
    }
}

void Puller::ProcessSemaphoreTriggerMethod(DmaPusher& dma_pusher) {
    const auto semaphoreOperationMask = 0xF;
    const auto op = GpuSemaphoreOperation(regs.semaphore_trigger & semaphoreOperationMask);
    if (op != GpuSemaphoreOperation::WriteLong && VideoCommon::Nx2Profile::Enabled()) [[unlikely]] {
        // PERF-30: an acquire on a word a QMD release may write.
        if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(
                regs.semaphore_address.SemaphoreAddress())) {
            VideoCommon::Nx2QmdWatch::NoteWait(*device, "QMD wait by: puller acquire");
        }
    }
    // DUFOLIUM_SEM_WATCH=<gpu address>: log every release/acquire on the 16 bytes there.
    static const GPUVAddr watch = [] {
        const char* value = std::getenv("DUFOLIUM_SEM_WATCH");
        return value ? GPUVAddr{std::strtoull(value, nullptr, 16)} : GPUVAddr{};
    }();
    if (watch != 0 && (regs.semaphore_address.SemaphoreAddress() & ~GPUVAddr{0xf}) == watch) {
        LOG_INFO(HW_GPU, "Semaphore watch: channel {} as {} device {:#x} op {} {:#x} value {:#x} (now {:#x})",
                 dma_pusher.channel_state.bind_id, dma_pusher.memory_manager.GetID(),
                 dma_pusher.memory_manager.GpuToCpuAddress(regs.semaphore_address.SemaphoreAddress()).value_or(0),
                 static_cast<u32>(op),
                 regs.semaphore_address.SemaphoreAddress(), regs.semaphore_sequence,
                 dma_pusher.memory_manager.Read<u32>(regs.semaphore_address.SemaphoreAddress()));
    }
    if (SemaphoreRingEnabled()) [[unlikely]] {
        NoteSemaphoreEvent(op == GpuSemaphoreOperation::WriteLong ? 'R' : 'A',
                           dma_pusher.channel_state.bind_id, static_cast<u32>(op),
                           regs.semaphore_address.SemaphoreAddress(), regs.semaphore_sequence,
                           dma_pusher.memory_manager.Read<u32>(
                               regs.semaphore_address.SemaphoreAddress()));
    }
    if (op == GpuSemaphoreOperation::WriteLong) {
        const GPUVAddr sequence_address{regs.semaphore_address.SemaphoreAddress()};
        const u32 payload = regs.semaphore_sequence;
        // RELEASE_SIZE (bit 24) set means a 4-byte release without the timestamp; writing 16
        // bytes there clobbers the words next to it (Switch 2 packs semaphores tightly).
        const auto properties = g_nx2_ampere && (regs.semaphore_trigger & (1U << 24)) != 0
                                    ? VideoCommon::QueryPropertiesFlags::IsAFence
                                    : VideoCommon::QueryPropertiesFlags::HasTimeout;
        const GPUVAddr mirror = g_nx2_ampere ? Nx2SemaphoreMirror(sequence_address) : 0;
        if (mirror != 0) {
            LOG_DEBUG(HW_GPU, "Switch 2 semaphore {:#x}={:#x} mirrored to {:#x}", sequence_address,
                      payload, mirror);
        }
        if (mirror != 0) {
            QueuedReleases::Get().Add(mirror, payload);
        }
        ReleaseOnBack(sequence_address, payload,
                      [rasterizer = dma_pusher.rasterizer, sequence_address, mirror, properties,
                       payload] {
            rasterizer->Query(sequence_address, VideoCommon::QueryType::Payload, properties, payload, 0);
            if (mirror != 0) {
                rasterizer->Query(mirror, VideoCommon::QueryType::Payload,
                                  properties | VideoCommon::QueryPropertiesFlags::Nx2Mirror, payload, 0);
                QueuedReleases::Get().Done(mirror);
            }
        });
    } else if (g_nx2_ampere) {
        // Switch 2 waits on semaphores the CPU (or another channel) releases, e.g. once it has
        // written the commands this channel runs next: suspend the channel until the value is
        // met instead of reading ahead (approach from changes.patch).
        PendingAcquire acquire{
            .address = regs.semaphore_address.SemaphoreAddress(),
            .value = regs.semaphore_sequence,
            .operation = static_cast<u32>(op),
            .since = std::chrono::steady_clock::now(),
            .last_fences = std::chrono::steady_clock::now(),
            .reported = false,
        };
        if (op != GpuSemaphoreOperation::AcquireEqual && op != GpuSemaphoreOperation::AcquireGequal &&
            op != GpuSemaphoreOperation::AcquireMask) {
            LOG_ERROR(HW_GPU, "Invalid semaphore operation {}", static_cast<u32>(op));
            return;
        }
        VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::AcquireChecks, 1);
        if (op != GpuSemaphoreOperation::AcquireGequal && VideoCommon::g_perf_acquire_settled &&
            PassSettled(dma_pusher, acquire, SettledWithoutDrain(dma_pusher, acquire))) {
            OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->InvalidateGPUCache(); });
            return;
        }
        if (op == GpuSemaphoreOperation::AcquireGequal &&
            MetWithoutDrain(dma_pusher, acquire.address, acquire.value, false)) {
            OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->InvalidateGPUCache(); });
            return;
        }
        // PERF-9: why a greater-or-equal acquire MetWithoutDrain didn't pass gets met by the
        // drain (log only, counted with GPU_PROFILE), and DUFOLIUM_PERF_HANDLER_NO_DRAIN.
        auto& handler_stats = VideoCommon::g_acquire_stats;
        const bool gequal = op == GpuSemaphoreOperation::AcquireGequal;
        const bool classify = gequal && VideoCommon::g_acquire_counting;
        bool unmet_recheck = false;
        bool unmet_skip = false;
        if (UnmetWords::Enabled()) {
            UnmetWords& unmet = GetUnmetWords();
            unmet.MaybeReport();
            unmet_skip = unmet.Skip(acquire.address, acquire.operation, true, unmet_recheck);
        }
        const bool defer =
            unmet_skip ||
            (gequal && VideoCommon::g_perf_handler_no_drain);
        const auto device_address = classify || defer
                                        ? dma_pusher.memory_manager.GpuToCpuAddress(acquire.address)
                                        : std::optional<DAddr>{};
        const auto plain_word = [&] {
            u32 value = dma_pusher.memory_manager.Read<u32>(acquire.address);
            if (device_address) {
                value = Nx2MirrorShadow::Get().Read(*device_address, value).value_or(value);
            }
            return value;
        };
        const bool known_before = (classify || defer) && QueuedReleases::Get().Has(acquire.address);
        if (defer && VideoCommon::GpuSplit::Get().Active() &&
            !known_before && device_address &&
            !VideoCommon::GpuSplit::Get().QueuedSemaphoreWriteAt(*device_address) &&
            !Nx2MayBeGpuWritten(*device_address, sizeof(u32))) {
            // PERF-71 (a learned skip) takes this path for any acquire op, under the same guards.
            // Nothing the front knows of releases the word, and memory holds it as written:
            // suspend now and leave the drain to the polls (latch, read, or a drain under the
            // poll rules), instead of waiting here for every entry the back has queued.
            VideoCommon::Count(handler_stats.handler_deferred);
            if (VideoCommon::g_acquire_verify) [[unlikely]] {
                DrainBack();
                VideoCommon::Count(handler_stats.verified);
                if (acquire.Matches(ReadSemaphoreWord(dma_pusher, acquire.address))) {
                    VideoCommon::Count(handler_stats.handler_deferred_met);
                }
            }
            auto& waiters = Nx2SemaphoreWaiters::Get();
            u32* word = nullptr;
            if (g_nx2_event_wake) {
                word = reinterpret_cast<u32*>(dma_pusher.memory_manager.GetPointer(acquire.address));
                if (reinterpret_cast<uintptr_t>(word) % alignof(u32) != 0) {
                    word = nullptr;
                }
            }
            waiters.Add(this, *device_address, acquire.value, acquire.operation, word);
            if (unmet_skip && UnmetWords::SubmitAtSuspend()) {
                // PERF-71 =3: the back commits the uncommitted fence operations and submits what
                // is queued.
                OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->ReleaseFences(); });
            }
            acquire.learned_skip = unmet_skip;
            // No drain yet: the polls decide under their rules. With POLL_DRAIN the first one may
            // skip its drain as after one (a release none of the above tracks lands at the 1 ms
            // forced drain at the latest).
            if (VideoCommon::g_perf_poll_drain != 0) {
                acquire.last_drain = std::chrono::steady_clock::now();
                acquire.drained_at = VideoCommon::GpuSplit::Get().SentPosition();
            }
            pending_acquire = acquire;
            Common::Nx2ATrace::SetCounter("AcquireSuspended", 1);
            dma_pusher.suspensions.fetch_add(1, std::memory_order_release);
            VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::AcquireWaits, 1);
            return;
        }
        if (unmet_skip) {
            GetUnmetWords().TriggerGuarded();
        }
        const bool met_before = classify && acquire.Matches(plain_word());
        const bool by_word = VideoCommon::g_acquire_counting;
        const bool queued_before = by_word && QueuedReleases::Get().Has(acquire.address);
        const auto drain_start =
            by_word ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        DrainBackFrom(DrainFrom::Handler);
        const bool met_after_drain = acquire.Matches(ReadSemaphoreWord(dma_pusher, acquire.address));
        CountDrainResult(DrainFrom::Handler, met_after_drain);
        if (UnmetWords::Enabled()) {
            GetUnmetWords().Drained(acquire.address, acquire.operation, true, met_after_drain,
                                    unmet_recheck || unmet_skip);
        }
        if (by_word) {
            // Trigger ops are logged as 0x10 | op (0x11 equal, 0x14 >=, 0x18 mask).
            GetAcquireSites().Note(
                acquire.address, 0x10U | acquire.operation,
                static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - drain_start)
                                     .count()),
                met_after_drain, queued_before, [&] {
                    const auto device = dma_pusher.memory_manager.GpuToCpuAddress(acquire.address);
                    return device && Nx2MirrorShadow::Get().Diverts(*device);
                }());
        }
        if (classify && met_after_drain) {
            if (met_before) {
                // In memory already, but a release queued before the acquire didn't meet it.
                VideoCommon::Count(handler_stats.handler_met_queued_lower);
            } else if (!known_before && QueuedReleases::Get().Has(acquire.address)) {
                // A fence release the back ran during the drain (NoteReleaseRan).
                VideoCommon::Count(handler_stats.handler_met_fence_ran);
            } else if (!acquire.Matches(plain_word())) {
                // Only the read through the caches' flush shows it.
                VideoCommon::Count(handler_stats.handler_met_flush);
            } else {
                // In memory after the drain with no fence release: the CPU during the drain, or
                // a release the front doesn't track (long report, QMD, DMA, reduction).
                VideoCommon::Count(handler_stats.handler_met_other);
            }
        }
        if (met_after_drain) {
            // The CPU may have written what follows before releasing the semaphore.
            OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->InvalidateGPUCache(); });
            return;
        }
        // Registered before the fences run, so a release among them that meets the value counts
        // even if a later one overwrites it.
        auto& waiters = Nx2SemaphoreWaiters::Get();
        // PERF-5: the word in memory is watched for the guest CPU's stores (WordStored).
        u32* word = nullptr;
        if (g_nx2_event_wake) {
            word = reinterpret_cast<u32*>(dma_pusher.memory_manager.GetPointer(acquire.address));
            if (reinterpret_cast<uintptr_t>(word) % alignof(u32) != 0) {
                word = nullptr;
            }
        }
        if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(acquire.address)) {
            waiters.Add(this, *device, acquire.value, acquire.operation, word);
        }
        ReleaseFences(dma_pusher);
        if (!waiters.Latched(this) && !acquire.Matches(ReadSemaphoreWord(dma_pusher, acquire.address))) {
            if (VideoCommon::g_perf_poll_drain != 0 || VideoCommon::g_perf_acquire_settled) {
                // Drained just above: the first polls need not drain again (PollDrains).
                acquire.last_drain = std::chrono::steady_clock::now();
                acquire.drained_at = VideoCommon::GpuSplit::Get().SentPosition();
            }
            pending_acquire = acquire;
            Common::Nx2ATrace::SetCounter("AcquireSuspended", 1);
            dma_pusher.suspensions.fetch_add(1, std::memory_order_release);
            VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::AcquireWaits, 1);
        } else {
            waiters.Remove(this);
            OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->InvalidateGPUCache(); });
        }
    } else {
        DrainBack();
        do {
            const u32 word = dma_pusher.memory_manager.Read<u32>(regs.semaphore_address.SemaphoreAddress());
            regs.acquire_source = true;
            regs.acquire_value = regs.semaphore_sequence;
            if (op == GpuSemaphoreOperation::AcquireEqual) {
                regs.acquire_active = true;
                regs.acquire_mode = false;
                if (word != regs.acquire_value) {
                    ReleaseFences(dma_pusher);
                    continue;
                }
            } else if (op == GpuSemaphoreOperation::AcquireGequal) {
                regs.acquire_active = true;
                regs.acquire_mode = true;
                if (word < regs.acquire_value) {
                    ReleaseFences(dma_pusher);
                    continue;
                }
            } else if (op == GpuSemaphoreOperation::AcquireMask) {
                if (word && regs.semaphore_sequence == 0) {
                    ReleaseFences(dma_pusher);
                    continue;
                }
            } else {
                LOG_ERROR(HW_GPU, "Invalid semaphore operation");
            }
        } while (false);
    }
}

void Puller::ProcessSemaphoreRelease(DmaPusher& dma_pusher) {
    const GPUVAddr sequence_address{regs.semaphore_address.SemaphoreAddress()};
    const u32 payload = regs.semaphore_release;
    ReleaseOnBack(sequence_address, payload,
                  [rasterizer = dma_pusher.rasterizer, sequence_address, payload] {
        rasterizer->Query(sequence_address, VideoCommon::QueryType::Payload,
                          VideoCommon::QueryPropertiesFlags::IsAFence, payload, 0);
    });
}

void Puller::ProcessSemaphoreAcquire(DmaPusher& dma_pusher) {
    VideoCommon::Nx2Crumbs::Scope crumb{VideoCommon::Nx2Crumbs::Phase::AcquireWait,
                                        static_cast<u32>(regs.semaphore_acquire)};
    DrainBack();
    // The CPU may rewrite what the next draws read once it sees the release this waits for.
    VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::Fence);
    u32 word = dma_pusher.memory_manager.Read<u32>(regs.semaphore_address.SemaphoreAddress());
    const auto value = regs.semaphore_acquire;
    while (word != value) {
        regs.acquire_active = true;
        regs.acquire_value = value;
        ReleaseFences(dma_pusher);
        word = dma_pusher.memory_manager.Read<u32>(regs.semaphore_address.SemaphoreAddress());
        // TODO(kemathe73) figure out how to do the acquire_timeout
        regs.acquire_mode = false;
        regs.acquire_source = false;
    }
}

// Ampere SEM_EXECUTE (method 0x1B): operation in bits 2:0 on the semaphore at
// SEM_ADDR_HI:SEM_ADDR_LO (methods 0x18/0x17) with payload SEM_PAYLOAD_LO (0x19).
void Puller::ProcessSemaphoreExecute(DmaPusher& dma_pusher, u32 argument) {
    const GPUVAddr address = (GPUVAddr{regs.reg_array[0x18] & 0x1FFFFFF} << 32) |
                             (regs.reg_array[0x17] & ~3U);
    const u32 payload = regs.reg_array[0x19];
    const u32 operation = argument & 7;
    if (operation == 1) { // RELEASE
        ReleaseOnBack(address, payload, [rasterizer = dma_pusher.rasterizer, address, payload] {
            rasterizer->Query(address, VideoCommon::QueryType::Payload,
                              VideoCommon::QueryPropertiesFlags::IsAFence, payload, 0);
        });
        return;
    }
    // Acquires: check once after flushing pending fences; never block the GPU thread on them.
    if ((operation == 2 || operation == 3) &&
        MetWithoutDrain(dma_pusher, address, payload, operation == 3)) {
        VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::Fence);
        OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->ReleaseFences(); });
        return;
    }
    bool unmet_recheck = false;
    const bool unmet_eligible = UnmetWords::Enabled() && operation != 1 && operation <= 5;
    if (unmet_eligible) {
        UnmetWords& unmet = GetUnmetWords();
        unmet.MaybeReport();
        if (unmet.Skip(address, operation, false, unmet_recheck)) {
            VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::Fence);
            OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->ReleaseFences(); });
            return;
        }
    }
    const bool by_word = VideoCommon::g_acquire_counting;
    const bool queued = by_word && QueuedReleases::Get().Has(address);
    const auto drain_start = by_word ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};
    DrainBackFrom(DrainFrom::Handler);
    VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::Fence);
    ReleaseFences(dma_pusher);
    u32 word = dma_pusher.memory_manager.Read<u32>(address);
    if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(address)) {
        word = Nx2MirrorShadow::Get().Read(*device, word).value_or(word);
    }
    const bool ready = operation == 0   ? word == payload
                       : operation == 2 ? word >= payload
                       : operation == 3 ? static_cast<s32>(word - payload) >= 0
                       : operation == 4 ? (word & payload) != 0
                       : operation == 5 ? (word & payload) == 0
                                        : true;
    CountDrainResult(DrainFrom::Handler, ready);
    if (unmet_eligible) {
        GetUnmetWords().Drained(address, operation, false, ready, unmet_recheck);
    }
    if (by_word) {
        GetAcquireSites().Note(
            address, operation,
            static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now() - drain_start)
                                 .count()),
            ready, queued, [&] {
                const auto device = dma_pusher.memory_manager.GpuToCpuAddress(address);
                return device && Nx2MirrorShadow::Get().Diverts(*device);
            }());
    }
    if (!ready) {
        static std::atomic<u32> reported{};
        if (reported.fetch_add(1) < 8) {
            LOG_WARNING(HW_GPU, "SEM_EXECUTE op {} at {:#x}: {:#x} vs {:#x} not met, continuing",
                        operation, address, word, payload);
        }
    }
}

/// Calls a GPU puller method.
void Puller::CallPullerMethod(DmaPusher& dma_pusher, const MethodCall& method_call) {
    static const bool nx2_trace = std::getenv("DUFOLIUM_PULLER_TRACE") != nullptr;
    if (nx2_trace) {
        LOG_INFO(HW_GPU, "nx2 puller sub={} method={:#x} arg={:#x}", method_call.subchannel,
                 method_call.method, method_call.argument);
    }
    regs.reg_array[method_call.method] = method_call.argument;
    const auto method = static_cast<BufferMethods>(method_call.method);

    switch (method) {
    case BufferMethods::BindObject: {
        ProcessBindMethod(dma_pusher, method_call);
        break;
    }
    case BufferMethods::Nop:
    case BufferMethods::SemaphoreAddressHigh:
    case BufferMethods::SemaphoreAddressLow:
    case BufferMethods::SemaphoreSequencePayload:
    case BufferMethods::SyncpointPayload:
    case BufferMethods::WrcacheFlush:
        break;
    case BufferMethods::RefCnt:
        OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->SignalReference(); });
        break;
    case BufferMethods::SyncpointOperation:
        ProcessFenceActionMethod(dma_pusher);
        break;
    case BufferMethods::WaitForIdle:
        OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->WaitForIdle(); });
        VideoCommon::GpuSplit::Get().NoteSync();
        break;
    case BufferMethods::SemaphoreOperation: {
        ProcessSemaphoreTriggerMethod(dma_pusher);
        break;
    }
    case BufferMethods::NonStallInterrupt: {
        LOG_ERROR(HW_GPU, "Special puller engine method NonStallInterrupt not implemented");
        break;
    }
    case BufferMethods::MemOpA: {
        LOG_TRACE(HW_GPU, "Memory Operation A");
        break;
    }
    case BufferMethods::MemOpB: {
        // Implement this better.
        OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->InvalidateGPUCache(); });
        break;
    }
    case BufferMethods::MemOpC:
    case BufferMethods::MemOpD: {
        LOG_TRACE(HW_GPU, "Memory Operation C,D");
        break;
    }
    case BufferMethods::SemaphoreAcquire: {
        // On Ampere host classes 0x17..0x1A are SEM_ADDR_LO/HI and SEM_PAYLOAD_LO/HI.
        if (!g_nx2_ampere) {
            ProcessSemaphoreAcquire(dma_pusher);
        }
        break;
    }
    case BufferMethods::SemaphoreRelease: {
        if (g_nx2_ampere) {
            ProcessSemaphoreExecute(dma_pusher, method_call.argument);
        } else {
            ProcessSemaphoreRelease(dma_pusher);
        }
        break;
    }
    case BufferMethods::Yield: {
        // TODO(Kmather73): Research and implement this method.
        LOG_ERROR(HW_GPU, "Special puller engine method Yield not implemented");
        break;
    }
    default:
        LOG_ERROR(HW_GPU, "Special puller engine method {:X} not implemented", method);
        if (static bool dumped = false; g_nx2_ampere && !dumped) {
            dumped = true;
            dma_pusher.DumpCurrentEntry("unknown host method");
        }
        break;
    }
}

/// Calls a GPU engine method.
static bool Nx2MethodTrace() {
    static const bool trace = std::getenv("DUFOLIUM_METHOD_TRACE") != nullptr;
    return trace;
}

void Puller::CallEngineMethod(DmaPusher& dma_pusher, const MethodCall& method_call) {
    const EngineID engine = bound_engines[method_call.subchannel];
    if (Nx2MethodTrace()) {
        LOG_INFO(HW_GPU, "nx2 method sub={} engine={:04X} method={:#x} arg={:#x}",
                 method_call.subchannel, static_cast<u32>(engine), method_call.method,
                 method_call.argument);
    }
    switch (engine) {
    case EngineID::FERMI_TWOD_A:
        dma_pusher.channel_state.payload->fermi_2d.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::MAXWELL_B:
        dma_pusher.channel_state.payload->maxwell_3d.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::KEPLER_COMPUTE_B:
        dma_pusher.channel_state.payload->kepler_compute.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::MAXWELL_DMA_COPY_A:
        dma_pusher.channel_state.payload->maxwell_dma.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::KEPLER_INLINE_TO_MEMORY_B:
        dma_pusher.channel_state.payload->kepler_memory.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::NV01_TIMER:
        dma_pusher.channel_state.payload->nv01_timer.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented engine");
        break;
    }
}

/// Calls a GPU engine multivalue method.
void Puller::CallEngineMultiMethod(DmaPusher& dma_pusher, u32 method, u32 subchannel, const u32* base_start, u32 amount, u32 methods_pending) {
    const EngineID engine = bound_engines[subchannel];
    if (Nx2MethodTrace()) {
        LOG_INFO(HW_GPU, "nx2 multimethod sub={} engine={:04X} method={:#x} amount={} first={:#x}",
                 subchannel, static_cast<u32>(engine), method, amount, base_start[0]);
    }
    switch (engine) {
    case EngineID::FERMI_TWOD_A:
        dma_pusher.channel_state.payload->fermi_2d.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::MAXWELL_B:
        dma_pusher.channel_state.payload->maxwell_3d.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::KEPLER_COMPUTE_B:
        dma_pusher.channel_state.payload->kepler_compute.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::MAXWELL_DMA_COPY_A:
        dma_pusher.channel_state.payload->maxwell_dma.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::KEPLER_INLINE_TO_MEMORY_B:
        dma_pusher.channel_state.payload->kepler_memory.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::NV01_TIMER:
        dma_pusher.channel_state.payload->nv01_timer.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented engine");
        break;
    }
}

/// Calls a GPU method.
void Puller::CallMethod(DmaPusher& dma_pusher, const MethodCall& method_call) {
    LOG_TRACE(HW_GPU, "Processing method {:08X} on subchannel {}", method_call.method, method_call.subchannel);
    ASSERT(method_call.subchannel < bound_engines.size());

    if (ExecuteMethodOnEngine(dma_pusher, method_call.method)) {
        CallEngineMethod(dma_pusher, method_call);
    } else {
        CallPullerMethod(dma_pusher, method_call);
    }
}

/// Calls a GPU multivalue method.
void Puller::CallMultiMethod(DmaPusher& dma_pusher, u32 method, u32 subchannel, const u32* base_start, u32 amount, u32 methods_pending) {
    LOG_TRACE(HW_GPU, "Processing method {:08X} on subchannel {}", method, subchannel);
    ASSERT(subchannel < bound_engines.size());
    if (ExecuteMethodOnEngine(dma_pusher, method)) {
        CallEngineMultiMethod(dma_pusher, method, subchannel, base_start, amount, methods_pending);
    } else {
        for (u32 i = 0; i < amount; i++) {
            CallPullerMethod(dma_pusher, MethodCall{
                method,
                base_start[i],
                subchannel,
                methods_pending - i,
            });
        }
    }
}

/// Determines where the method should be executed.
[[nodiscard]] bool Puller::ExecuteMethodOnEngine(DmaPusher& dma_pusher, u32 method) {
    const auto buffer_method = BufferMethods(method);
    return buffer_method >= BufferMethods::NonPullerMethods;
}

} // namespace Tegra::Engines
