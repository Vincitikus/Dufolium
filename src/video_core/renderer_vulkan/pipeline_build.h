// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/switch_use.h"
#include "common/hitch_meter.h"
#include "common/logging.h"
#include "common/thread_worker.h"
#include "video_core/renderer_vulkan/async_draw_policy.h"

namespace Vulkan {

/// DUFOLIUM_PERF_DRAW_WAIT_URGENT=1 (a test, restart; default off): a build that a draw waits
/// for with a time limit is marked wanted, as an untimed wait and a skipped draw already mark
/// theirs. At the driver build gate a wanted build is urgent: it goes ahead of background builds
/// and may take the slots past the limit that urgent builds are allowed. Without it such a build
/// stays a background build while the draw's wait runs out behind the gate.
inline bool DrawWaitUrgent() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_DRAW_WAIT_URGENT");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan, "Builds a draw waits for with a time limit are urgent: {}",
                 on ? "on (DUFOLIUM_PERF_DRAW_WAIT_URGENT=1)" : "off (default)");
        if (on) {
            Common::SwitchUse::Arm(Common::SwitchUse::Id::DrawWaitUrgent); // builds marked
        }
        return on;
    }();
    return enabled;
}

/// Builds marked wanted by a timed draw wait since the last line (DrawWaitUrgent).
inline std::atomic<u64>& DrawWaitMarked() {
    static std::atomic<u64> marked{};
    return marked;
}

inline bool& PipelineBuildUrgentThreadFlag() {
    static thread_local bool urgent{};
    return urgent;
}

/// Set by a thread that blocks on the build this thread is running.
inline const std::atomic_bool*& PipelineBuildWantedThreadFlag() {
    static thread_local const std::atomic_bool* wanted{};
    return wanted;
}

class EmissionBudget {
public:
    class Reservation {
    public:
        Reservation(const Reservation&) = delete;
        Reservation& operator=(const Reservation&) = delete;

        ~Reservation() {
            if (pending) {
                pending->fetch_sub(1, std::memory_order_relaxed);
            }
        }

    private:
        friend class EmissionBudget;
        Reservation() = default;
        std::shared_ptr<std::atomic<size_t>> pending;
    };

    explicit EmissionBudget(size_t capacity_) : capacity{capacity_} {}

    std::unique_ptr<Reservation> TryAcquire(bool native) {
        size_t count = pending->load(std::memory_order_relaxed);
        if (!DefersShaderEmission(native, count, capacity)) {
            return nullptr;
        }
        auto reservation = std::unique_ptr<Reservation>{new Reservation};
        while (DefersShaderEmission(native, count, capacity)) {
            if (pending->compare_exchange_weak(count, count + 1, std::memory_order_relaxed)) {
                reservation->pending = pending;
                return reservation;
            }
        }
        return nullptr;
    }

    size_t Pending() const {
        return pending->load(std::memory_order_relaxed);
    }

private:
    const size_t capacity;
    std::shared_ptr<std::atomic<size_t>> pending = std::make_shared<std::atomic<size_t>>(0);
};

class DriverBuildGate {
public:
    static constexpr u64 PACE_BELOW_BYTES = 4ULL << 30;
    static constexpr u64 PACE_START_MIB = 1024;
    static constexpr u64 PACE_BELOW_MIB = 4096;
    static constexpr u64 PACE_STEP_MIB_DEFAULT = 512;
    /// At or above this, an urgent build may take one slot past the limit. Below it, two heavy
    /// compiles at once risk a low-memory kill (T-053).
    static constexpr u64 URGENT_EXTRA_FLOOR_MIB = 768;
    /// At or above this, an urgent build may take three slots past the limit. T-115's town sat
    /// around 1.2 GiB free, where two extra slots allow only three compiles.
    static constexpr u64 URGENT_SECOND_EXTRA_MIB = 1024;
    static constexpr size_t UNLIMITED_BUILDS = std::numeric_limits<size_t>::max();
    static constexpr size_t UrgentLimit(size_t limit, u64 available_mib) {
        if (limit == UNLIMITED_BUILDS || available_mib < URGENT_EXTRA_FLOOR_MIB) {
            return limit;
        }
        if (available_mib < URGENT_SECOND_EXTRA_MIB) {
            return limit + 1;
        }
        return limit + 3;
    }
    static constexpr size_t PacingLimitForMiB(u64 available_mib, u64 step_mib) {
        if (available_mib >= PACE_BELOW_MIB) {
            return UNLIMITED_BUILDS;
        }
        const u64 effective_step = step_mib == 0 ? 1 : step_mib;
        if (available_mib <= PACE_START_MIB) {
            return 1;
        }
        return static_cast<size_t>(1 + ((available_mib - PACE_START_MIB) / effective_step));
    }
    static std::optional<u64> ReadRecentMemAvailableBytes() {
        struct RecentMemAvailable {
            std::mutex mutex;
            std::chrono::steady_clock::time_point last_read{};
            std::optional<u64> last_value;
            bool initialized{};
        };
        static RecentMemAvailable recent;
        const auto now = std::chrono::steady_clock::now();
        std::scoped_lock lock{recent.mutex};
        if (!recent.initialized || now - recent.last_read >= std::chrono::seconds{1}) {
            recent.last_value = ReadMemAvailableBytes();
            recent.last_read = now;
            recent.initialized = true;
        }
        return recent.last_value;
    }

    class Ticket {
    public:
        Ticket() = default;
        Ticket(const Ticket&) = delete;
        Ticket& operator=(const Ticket&) = delete;
        Ticket(Ticket&& other) noexcept : gate{std::exchange(other.gate, nullptr)} {}
        Ticket& operator=(Ticket&& other) noexcept {
            if (this != &other) {
                Reset(false);
                gate = std::exchange(other.gate, nullptr);
                seen = std::exchange(other.seen, false);
                shader_keys = std::move(other.shader_keys);
            }
            return *this;
        }
        ~Ticket() {
            Reset(false);
        }

        void Reset(bool built) {
            if (!gate) {
                return;
            }
            {
                std::scoped_lock lock{gate->mutex};
                if (built) {
                    gate->seen_shaders.insert(shader_keys.begin(), shader_keys.end());
                }
                if (gate->builds_in_driver != 0) {
                    --gate->builds_in_driver;
                }
            }
            gate->condition.notify_all();
            gate = nullptr;
            seen = false;
            shader_keys.clear();
        }

        [[nodiscard]] bool Seen() const {
            return seen;
        }

    private:
        friend class DriverBuildGate;
        explicit Ticket(DriverBuildGate* gate_) : gate{gate_} {}
        DriverBuildGate* gate{};
        std::vector<u64> shader_keys;
        bool seen{};
    };

    Ticket Enter(const char* kind, u64 pipeline_hash, std::span<const u64> stage_hashes,
                 bool urgent = false) {
        const bool enabled = IsEnabled();
        const u64 step_mib = ReadStepMiB();
        if (!logged_mode.exchange(true, std::memory_order_relaxed)) {
            if (enabled) {
                LOG_INFO(Render_Vulkan,
                         "Driver build pacing: on, below 4096 MiB available up to 1 + "
                         "(available - 1024) / {} builds in the driver, urgent builds first, "
                         "one past the limit at {} MiB, three past it at {} MiB or more",
                         step_mib, URGENT_EXTRA_FLOOR_MIB, URGENT_SECOND_EXTRA_MIB);
            } else {
                LOG_INFO(Render_Vulkan,
                         "Driver build pacing: off (DUFOLIUM_BUILD_PACING=0)");
            }
        }

        const auto available = ReadMemAvailableBytes();
        const std::atomic_bool* const wanted = PipelineBuildWantedThreadFlag();
        const auto is_wanted = [wanted] {
            return wanted != nullptr && wanted->load(std::memory_order_acquire);
        };
        urgent = urgent || PipelineBuildUrgentThreadFlag() || is_wanted();
        bool promoted = false;
        bool passed_limit = false;
        const bool should_pace = enabled && available.has_value() && *available < PACE_BELOW_BYTES;
        const u64 available_mib = available ? (*available >> 20) : 0;
        const size_t raw_limit = PacingLimitForMiB(available_mib, step_mib);
        size_t waited_on = 0;
        size_t waited_limit = raw_limit;
        u64 entered_mib = available_mib;
        size_t entered_limit = raw_limit;
        std::chrono::steady_clock::duration waited{};
        std::vector<u64> shader_keys;
        shader_keys.reserve(stage_hashes.size());
        const u64 kind_hash = static_cast<u64>(std::hash<std::string_view>{}(kind));
        for (size_t index = 0; index < stage_hashes.size(); ++index) {
            const u64 hash = stage_hashes[index];
            if (hash == 0) {
                continue;
            }
            u64 key = hash;
            key ^= kind_hash + 0x9e3779b97f4a7c15ULL + (key << 6) + (key >> 2);
            key ^= static_cast<u64>(index) * 0x517cc1b727220a95ULL;
            shader_keys.push_back(key);
        }

        bool seen{};
        size_t rollup_builds = 0;
        size_t rollup_urgent_builds = 0;
        size_t rollup_promoted = 0;
        size_t rollup_passed_limit = 0;
        std::chrono::steady_clock::duration rollup_total{};
        std::chrono::steady_clock::duration rollup_urgent_total{};
        std::chrono::steady_clock::duration rollup_longest{};
        size_t rollup_limit_min = UNLIMITED_BUILDS;
        size_t rollup_limit_max = 0;
        u64 rollup_lowest_mib = 0;
        bool log_rollup = false;
        {
            std::unique_lock lock{mutex};
            const auto capped = [&](size_t value) {
                return value == UNLIMITED_BUILDS ? value : std::min(value, max_builds_cap);
            };
            size_t limit = capped(raw_limit);
            waited_limit = limit;
            seen = !shader_keys.empty() &&
                   std::all_of(shader_keys.begin(), shader_keys.end(),
                               [&](u64 key) { return seen_shaders.contains(key); });
            size_t urgent_limit = UrgentLimit(limit, available_mib);
            const auto has_slot = [&] {
                return builds_in_driver < (urgent ? urgent_limit : limit);
            };
            const bool must_wait =
                should_pace && !seen && (!has_slot() || (!urgent && waiting_urgent != 0));
            if (must_wait) {
                waited_on = builds_in_driver;
                const auto wait_begin = std::chrono::steady_clock::now();
                struct WaitingCount {
                    size_t* count;
                    explicit WaitingCount(size_t& count_) : count{&count_} {
                        ++*count;
                    }
                    void MoveTo(size_t& other) {
                        --*count;
                        count = &other;
                        ++*count;
                    }
                    ~WaitingCount() {
                        --*count;
                    }
                } waiting{urgent ? waiting_urgent : waiting_background};
                const auto may_enter = [&] {
                    if (!urgent && is_wanted()) {
                        urgent = true;
                        promoted = true;
                        waiting.MoveTo(waiting_urgent);
                    }
                    return has_slot() && (urgent || waiting_urgent == 0);
                };
                // The limits follow free memory while a build waits; a build that arrived in a
                // dip would otherwise keep the dip's limit after memory comes back.
                while (!may_enter()) {
                    condition.wait_for(lock, std::chrono::milliseconds{250});
                    if (const auto fresh = ReadRecentMemAvailableBytes()) {
                        entered_mib = *fresh >> 20;
                        limit = capped(PacingLimitForMiB(entered_mib, step_mib));
                        urgent_limit = UrgentLimit(limit, entered_mib);
                    }
                }
                waited = std::chrono::steady_clock::now() - wait_begin;
                entered_limit = limit;
            }
            passed_limit = should_pace && !seen && limit != UNLIMITED_BUILDS &&
                           builds_in_driver >= limit;
            if (passed_limit) {
                passed_limit_builds += 1;
            }
            if (promoted) {
                promoted_builds += 1;
            }
            ++builds_in_driver;
            if (DrawWaitUrgent()) [[unlikely]] {
                // The arm's counters, every 10 s (log only).
                if (is_wanted()) {
                    ++arm_wanted_entries;
                    arm_wanted_past_limit += passed_limit ? 1 : 0;
                }
                arm_max_in_driver = std::max(arm_max_in_driver, builds_in_driver);
                if (available.has_value()) {
                    arm_lowest_mib = std::min(arm_lowest_mib, entered_mib);
                }
                const auto arm_now = std::chrono::steady_clock::now();
                if (arm_now - arm_window > std::chrono::seconds{10}) {
                    arm_window = arm_now;
                    const u64 marked = DrawWaitMarked().exchange(0, std::memory_order_relaxed);
                    if (marked != 0 || arm_wanted_entries != 0) {
                        LOG_INFO(Render_Vulkan,
                                 "Draw wait urgent in 10 s: {} builds marked by a timed draw "
                                 "wait; at the gate {} wanted builds entered, {} of them past "
                                 "the limit; most builds in the driver at once {}; lowest {} "
                                 "MiB available",
                                 marked, arm_wanted_entries, arm_wanted_past_limit,
                                 arm_max_in_driver,
                                 arm_lowest_mib == std::numeric_limits<u64>::max()
                                     ? 0
                                     : arm_lowest_mib);
                    }
                    arm_wanted_entries = 0;
                    arm_wanted_past_limit = 0;
                    arm_max_in_driver = 0;
                    arm_lowest_mib = std::numeric_limits<u64>::max();
                }
            }
            // A waiter that went back to sleep while an urgent build was still queued will not
            // see that queue drop to zero unless this admission wakes it. The slot just taken
            // may leave another one free.
            if (must_wait) {
                condition.notify_all();
            }
            if (waited >= std::chrono::milliseconds{1}) {
                waited_builds += 1;
                waited_total += waited;
                waited_longest = std::max(waited_longest, waited);
                if (urgent) {
                    waited_urgent_builds += 1;
                    waited_urgent_total += waited;
                }
                if (waited_limit != UNLIMITED_BUILDS) {
                    waited_limit_min = std::min(waited_limit_min, waited_limit);
                    waited_limit_max = std::max(waited_limit_max, waited_limit);
                }
                if (available.has_value()) {
                    lowest_available_mib = std::min(lowest_available_mib, available_mib);
                }
            }
            const auto now = std::chrono::steady_clock::now();
            if (now - waited_window > std::chrono::seconds{10}) {
                if (waited_builds != 0 || passed_limit_builds != 0) {
                    rollup_builds = waited_builds;
                    rollup_urgent_builds = waited_urgent_builds;
                    rollup_promoted = promoted_builds;
                    rollup_passed_limit = passed_limit_builds;
                    rollup_total = waited_total;
                    rollup_urgent_total = waited_urgent_total;
                    rollup_longest = waited_longest;
                    rollup_limit_min = waited_limit_min;
                    rollup_limit_max = waited_limit_max;
                    rollup_lowest_mib = lowest_available_mib == std::numeric_limits<u64>::max()
                                            ? 0
                                            : lowest_available_mib;
                    log_rollup = true;
                    waited_builds = 0;
                    waited_urgent_builds = 0;
                    promoted_builds = 0;
                    passed_limit_builds = 0;
                    waited_total = {};
                    waited_urgent_total = {};
                    waited_longest = {};
                    waited_limit_min = UNLIMITED_BUILDS;
                    waited_limit_max = 0;
                    lowest_available_mib = std::numeric_limits<u64>::max();
                }
                waited_window = now;
            }
        }

        if (waited > std::chrono::steady_clock::duration::zero() &&
            Common::HitchMeter::Enabled()) [[unlikely]] {
            Common::HitchMeter::NotePacingWait(
                static_cast<u64>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(waited).count()),
                urgent, promoted);
        }
        if (waited >= std::chrono::milliseconds{1}) {
            LOG_INFO(Render_Vulkan,
                     "Driver build pacing: {} pipeline {:016x} waited {:.1f} ms for {} build(s) "
                     "in the driver, {} MiB available, limit {}, {}; entered at {} MiB, limit {}",
                     kind, pipeline_hash, std::chrono::duration<double, std::milli>(waited).count(),
                     waited_on, available_mib,
                     waited_limit == UNLIMITED_BUILDS ? 0 : waited_limit,
                     promoted ? "promoted" : (urgent ? "urgent" : "background"), entered_mib,
                     entered_limit == UNLIMITED_BUILDS ? 0 : entered_limit);
        }
        if (log_rollup) {
            const auto ms = [](auto d) {
                return std::chrono::duration<double, std::milli>(d).count();
            };
            LOG_INFO(Render_Vulkan,
                     "Driver build pacing: {} builds waited ({:.1f} ms, longest {:.1f} ms; "
                     "urgent {} waited {:.1f} ms, {} promoted; {} urgent past the limit), "
                     "limit min {} max {}, lowest {} MiB available",
                     rollup_builds, ms(rollup_total), ms(rollup_longest), rollup_urgent_builds,
                     ms(rollup_urgent_total), rollup_promoted, rollup_passed_limit,
                     rollup_limit_min == UNLIMITED_BUILDS ? 0 : rollup_limit_min,
                     rollup_limit_max, rollup_lowest_mib);
        }
        Ticket ticket{this};
        ticket.seen = seen;
        ticket.shader_keys = std::move(shader_keys);
        return ticket;
    }

    /// Wakes waiters so one whose wanted flag was just set sees it.
    void Wake() {
        { std::scoped_lock lock{mutex}; }
        condition.notify_all();
    }

    void SetMaxBuildsCap(size_t cap) {
        std::scoped_lock lock{mutex};
        max_builds_cap = std::max<size_t>(1, cap);
    }

private:
    static u64 ReadStepMiB() {
        static const u64 step_mib = [] {
            const char* const value = std::getenv("DUFOLIUM_BUILD_PACING_MIB");
            if (!value || value[0] == '\0') {
                return PACE_STEP_MIB_DEFAULT;
            }
            const u64 parsed = std::strtoull(value, nullptr, 10);
            return parsed == 0 ? PACE_STEP_MIB_DEFAULT : parsed;
        }();
        return step_mib;
    }

    static bool IsEnabled() {
        static const bool enabled = [] {
            const char* const value = std::getenv("DUFOLIUM_BUILD_PACING");
            return value == nullptr || std::string_view{value} != "0";
        }();
        return enabled;
    }

    static std::optional<u64> ReadMemAvailableBytes() {
        std::ifstream meminfo{"/proc/meminfo"};
        if (!meminfo.is_open()) {
            return std::nullopt;
        }
        std::string key;
        u64 value{};
        std::string unit;
        while (meminfo >> key >> value >> unit) {
            if (key == "MemAvailable:" && unit == "kB") {
                return value * 1024;
            }
        }
        return std::nullopt;
    }

    std::mutex mutex;
    std::condition_variable condition;
    size_t builds_in_driver{};
    size_t arm_wanted_entries{}; ///< DrawWaitUrgent's 10 s counters, guarded by mutex
    size_t arm_wanted_past_limit{};
    size_t arm_max_in_driver{};
    u64 arm_lowest_mib{std::numeric_limits<u64>::max()};
    std::chrono::steady_clock::time_point arm_window{std::chrono::steady_clock::now()};
    size_t waiting_urgent{};
    size_t waiting_background{};
    size_t max_builds_cap{UNLIMITED_BUILDS};
    size_t waited_builds{};
    size_t waited_urgent_builds{};
    size_t promoted_builds{};
    size_t passed_limit_builds{};
    std::chrono::steady_clock::duration waited_total{};
    std::chrono::steady_clock::duration waited_urgent_total{};
    std::chrono::steady_clock::duration waited_longest{};
    size_t waited_limit_min{UNLIMITED_BUILDS};
    size_t waited_limit_max{};
    u64 lowest_available_mib{std::numeric_limits<u64>::max()};
    std::chrono::steady_clock::time_point waited_window{std::chrono::steady_clock::now()};
    std::unordered_set<u64> seen_shaders;
    std::atomic_bool logged_mode{};
};

static_assert(DriverBuildGate::PacingLimitForMiB(1900, 512) == 2);
static_assert(DriverBuildGate::PacingLimitForMiB(1000, 512) == 1);
static_assert(DriverBuildGate::PacingLimitForMiB(3000, 512) == 4);
static_assert(DriverBuildGate::PacingLimitForMiB(4096, 512) == DriverBuildGate::UNLIMITED_BUILDS);
static_assert(DriverBuildGate::UrgentLimit(1, 1200) == 4);
static_assert(DriverBuildGate::UrgentLimit(1, 1024) == 4);
static_assert(DriverBuildGate::UrgentLimit(1, 900) == 2);
static_assert(DriverBuildGate::UrgentLimit(1, 700) == 1);

inline DriverBuildGate& GetDriverBuildGate() {
    static DriverBuildGate gate;
    return gate;
}

/// DUFOLIUM_TEST_PIPELINE_CACHE_REBASE=1|2 (off by default). The driver keeps every program a
/// pipeline cache object holds in GPU memory for as long as the cache object lives, also after
/// the pipeline that built it is destroyed. With the switch on, the main pipeline cache object
/// is replaced by a new one made from its own data (as at boot): programs no live pipeline holds
/// go back to the driver, the rest stay as data and are loaded again on their next use.
/// 1 = once after the shader precache; 2 = also after every timed cache flush.
inline u32 PipelineCacheRebaseMode() {
    static const u32 mode = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PIPELINE_CACHE_REBASE");
        u32 result = 0;
        if (value != nullptr && value[0] != '\0' && value[0] != '0') {
            result = value[0] == '2' ? 2 : 1;
            Common::SwitchUse::Arm(Common::SwitchUse::Id::PipelineCacheRebase);
        }
        LOG_INFO(Render_Vulkan, "Pipeline cache rebase: {} (DUFOLIUM_TEST_PIPELINE_CACHE_REBASE={})",
                 result == 0   ? "off"
                 : result == 1 ? "on, once after the shader precache"
                               : "on, after the shader precache and every timed cache flush",
                 value != nullptr ? value : "unset");
        return result;
    }();
    return mode;
}

/// Held shared by every user of the main pipeline cache handle while the switch above is on, and
/// exclusively by the rebase while it swaps the handle.
inline std::shared_mutex& MainPipelineCacheMutex() {
    static std::shared_mutex mutex;
    return mutex;
}

/// A shared hold on the main pipeline cache handle, taken only while the rebase switch is on.
[[nodiscard]] inline std::shared_lock<std::shared_mutex> HoldMainPipelineCache() {
    if (PipelineCacheRebaseMode() == 0) {
        return {};
    }
    return std::shared_lock{MainPipelineCacheMutex()};
}

class PipelineBuild {
    struct State {
        explicit State(std::function<void()> task_) : task{std::move(task_)} {}

        void Run(bool urgent) noexcept {
            if (claimed.exchange(true)) {
                return;
            }
            struct UrgentScope {
                bool previous{};
                const std::atomic_bool* previous_wanted{};
                UrgentScope(bool value, const std::atomic_bool* wanted_)
                    : previous{PipelineBuildUrgentThreadFlag()},
                      previous_wanted{PipelineBuildWantedThreadFlag()} {
                    PipelineBuildUrgentThreadFlag() = value;
                    PipelineBuildWantedThreadFlag() = wanted_;
                }
                ~UrgentScope() {
                    PipelineBuildUrgentThreadFlag() = previous;
                    PipelineBuildWantedThreadFlag() = previous_wanted;
                }
            } urgent_scope{urgent, &wanted};
            try {
                task();
            } catch (const std::exception& exception) {
                failed = true;
                LOG_ERROR(Render_Vulkan, "Graphics pipeline worker failed: {}", exception.what());
            } catch (...) {
                failed = true;
                LOG_ERROR(Render_Vulkan,
                          "Graphics pipeline worker failed with an unknown exception");
            }
            task = {};
            std::scoped_lock lock{mutex};
            complete.store(true, std::memory_order_release);
            condition.notify_all();
        }

        std::function<void()> task;
        bool failed{};
        std::atomic_bool claimed{};
        std::atomic_bool complete{};
        std::atomic_bool wanted{};
        std::atomic<s64> front_queued_ms{};
        std::mutex mutex;
        std::condition_variable condition;
    };

public:
    /// `deferred`: not queued until Start (or a Wait); Prioritize leaves it alone.
    PipelineBuild(Common::ThreadWorker* workers_, std::function<void()> task, bool prioritize = false,
                  bool deferred = false)
        : state{std::make_shared<State>(std::move(task))}, workers{workers_} {
        if (workers) {
            if (deferred) {
                return;
            }
            started.store(true, std::memory_order_relaxed);
            if (prioritize) {
                workers->QueueWorkFront([state = state] { state->Run(false); });
            } else {
                workers->QueueWork([state = state] { state->Run(false); });
            }
        } else {
            state->Run(true);
        }
    }

    /// Queues a deferred build at the back of the queue; nothing once queued.
    void Start() const {
        if (workers == nullptr || started.exchange(true, std::memory_order_acq_rel)) {
            return;
        }
        workers->QueueWork([state = state] { state->Run(false); });
    }

    [[nodiscard]] bool Started() const noexcept {
        return workers == nullptr || started.load(std::memory_order_acquire);
    }

    ~PipelineBuild() {
        if (!started.load(std::memory_order_acquire)) {
            return;
        }
        Wait(true);
    }

    bool IsBuilt() const {
        return state->complete.load(std::memory_order_acquire);
    }

    bool Failed() const {
        return IsBuilt() && state->failed;
    }

    /// A skipped draw is on screen (T-113: the queue front alone left these builds background,
    /// so the gate still ran one at a time). Mark it wanted and wake the gate: a build already
    /// waiting for the slot is promoted, and an urgent build may take one slot past the limit at
    /// 768 MiB available or more. Also queue an unclaimed build at the front again, at most every
    /// 250 ms, and run that entry as urgent. The entry left behind does nothing once it is claimed.
    void Prioritize() const {
        if (workers == nullptr || !started.load(std::memory_order_acquire)) {
            return;
        }
        if (!state->wanted.exchange(true, std::memory_order_acq_rel)) {
            GetDriverBuildGate().Wake();
        }
        if (state->claimed.load(std::memory_order_relaxed)) {
            return;
        }
        const s64 now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
        s64 last_ms = state->front_queued_ms.load(std::memory_order_relaxed);
        if ((last_ms != 0 && now_ms - last_ms < 250) ||
            !state->front_queued_ms.compare_exchange_strong(last_ms, now_ms,
                                                            std::memory_order_relaxed)) {
            return;
        }
        workers->QueueWorkFront([state = state] { state->Run(true); });
    }

    void Wait(bool may_build = false) const {
        const auto shared = state;
        started.store(true, std::memory_order_release);
        if (may_build) {
            shared->Run(true);
        } else if (workers != nullptr && !shared->claimed.load(std::memory_order_acquire) &&
                   !shared->complete.load(std::memory_order_acquire)) {
            // T-115 held a 1920x1080 draw for 36.7 s behind white-texture builds. Those
            // builds keep taking the front of the queue; this one is what the frame is
            // blocked on, so it has to be next.
            workers->QueueWorkFront([shared] { shared->Run(true); });
        }
        if (!shared->complete.load(std::memory_order_acquire) &&
            !shared->wanted.exchange(true, std::memory_order_acq_rel)) {
            GetDriverBuildGate().Wake();
        }
        std::unique_lock lock{shared->mutex};
        shared->condition.wait(lock,
                               [&] { return shared->complete.load(std::memory_order_acquire); });
    }

    /// Waits up to `timeout` for the build, without running it on this thread. The worker sets
    /// `complete` under the mutex before notifying, so the wakeup cannot be lost.
    /// @return True when the pipeline is built.
    bool WaitFor(std::chrono::microseconds timeout) const {
        const auto shared = state;
        if (DrawWaitUrgent() && !shared->complete.load(std::memory_order_acquire) &&
            !shared->wanted.exchange(true, std::memory_order_acq_rel)) {
            DrawWaitMarked().fetch_add(1, std::memory_order_relaxed);
            Common::SwitchUse::Add(Common::SwitchUse::Id::DrawWaitUrgent);
            GetDriverBuildGate().Wake();
        }
        std::unique_lock lock{shared->mutex};
        return shared->condition.wait_for(lock, timeout, [&] {
            return shared->complete.load(std::memory_order_acquire);
        });
    }

    PipelineBuild(const PipelineBuild&) = delete;
    PipelineBuild& operator=(const PipelineBuild&) = delete;

private:
    std::shared_ptr<State> state;
    Common::ThreadWorker* workers{};
    mutable std::atomic_bool started{};
};

} // namespace Vulkan
