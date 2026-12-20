// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2013 Dolphin Emulator Project
// SPDX-FileCopyrightText: 2014 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <thread>
#include <vector>

#include "common/adpf.h"
#include "common/core_pinning.h"
#include "common/error.h"
#include "common/event_wait.h"
#include "common/logging.h"
#include "common/assert.h"
#include "common/thread.h"
#include <pthread.h>
#include <sched.h>

#include <unistd.h>

#include <sys/resource.h>
#include <dirent.h>
#include <array>
#include <fmt/format.h>
#include <algorithm>

namespace {
constexpr int NICE_AUDIO = -16;
constexpr int NICE_URGENT_DISPLAY = -8;
constexpr int NICE_DISPLAY = -4;
constexpr int NICE_DEFAULT = 0;
constexpr int NICE_BACKGROUND = 10;

int LowestAllowedNice() {
    static const int lowest = [] {
        rlimit limit{};
        if (getrlimit(RLIMIT_NICE, &limit) != 0) {
            return 0;
        }
        if (limit.rlim_cur >= 40) {
            return -20;
        }
        return 20 - static_cast<int>(limit.rlim_cur);
    }();
    return lowest;
}

int NiceValueForPriority(Common::ThreadPriority priority) {
    const int wanted = [priority] {
        switch (priority) {
        case Common::ThreadPriority::Low: return NICE_BACKGROUND;
        case Common::ThreadPriority::Normal: return NICE_DEFAULT;
        case Common::ThreadPriority::High: return NICE_DISPLAY;
        case Common::ThreadPriority::VeryHigh: return NICE_URGENT_DISPLAY;
        case Common::ThreadPriority::Critical: return NICE_AUDIO;
        default: return NICE_DEFAULT;
        }
    }();
    return (std::max)(wanted, (std::min)(NICE_DEFAULT, LowestAllowedNice()));
}
} // Anonymous namespace

#include <sys/utsname.h>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <vector>

namespace {
constexpr size_t ANDROID_MINIMUM_PERFORMANCE_CORES = 4;

// A core counts as a performance core while it is within this much of the fastest one.
constexpr s64 ANDROID_PERFORMANCE_CAPACITY_PERCENT = 50;

constexpr std::chrono::nanoseconds ANDROID_POLICY_POLL_INTERVAL = std::chrono::milliseconds{500};

enum class CoreGroup {
    Unrestricted,
    Performance,
    Efficiency,
    Prime0, ///< The GPU back thread's own fastest core (see ReservePrimeCoresLocked)
    Prime1, ///< The GPU front thread's own fastest core
};

struct ThreadPolicy {
    pid_t tid;
    CoreGroup group;
    s32 nice_value;
    bool has_nice;
    s32 pinned_cpu{-1}; ///< PinCurrentThreadToCpu: this one CPU instead of the group
};

struct CoreInfo {
    s64 weight;
    u64 midr;
    s32 cpu;
};

struct CpuTopologyState {
    std::mutex topology_mutex;
    cpu_set_t allowed{};
    cpu_set_t performance{};
    cpu_set_t efficiency{};
    cpu_set_t prime[2]{};   ///< Single-core masks for Prime0/Prime1 (empty when not reserved)
    cpu_set_t shared{};     ///< allowed minus the reserved prime cores
    bool separated = false;
    bool initialized = false;

    pid_t canary_tid = 0;
    cpu_set_t canary_mask{};
    bool canary_valid = false;

    std::atomic<s64> next_poll_ns{0};

    std::mutex policy_mutex;
    std::vector<ThreadPolicy> policies;
};

CpuTopologyState& State() {
    static CpuTopologyState* const state = new CpuTopologyState();
    return *state;
}

struct PolicyRegistration {
    ~PolicyRegistration() {
        const pid_t tid = gettid();
        ::Common::ADPF::RemoveCurrentThread();
        CpuTopologyState& state = State();
        std::scoped_lock lock{state.policy_mutex};
        std::erase_if(state.policies,
                      [tid](const ThreadPolicy& policy) { return policy.tid == tid; });
    }
};

thread_local PolicyRegistration t_policy_registration;

s32 PossibleCpuCount() {
    std::ifstream file("/sys/devices/system/cpu/possible");
    std::string list;
    if (file && std::getline(file, list) && !list.empty()) {
        s64 highest = -1;
        const char* cursor = list.c_str();
        while (*cursor != '\0') {
            char* end = nullptr;
            const s64 value = std::strtol(cursor, &end, 10);
            if (end == cursor) {
                break;
            }
            highest = (std::max)(highest, value);
            cursor = end;
            while (*cursor == '-' || *cursor == ',') {
                ++cursor;
            }
        }
        if (highest >= 0) {
            return static_cast<s32>((std::min<s64>)(highest + 1, CPU_SETSIZE));
        }
    }
    const s64 configured = sysconf(_SC_NPROCESSORS_CONF);
    if (configured > 0) {
        return static_cast<s32>((std::min<s64>)(configured, CPU_SETSIZE));
    }
    return static_cast<s32>((std::min<s64>)(std::thread::hardware_concurrency(), CPU_SETSIZE));
}

s64 ReadCpuScalar(s32 cpu, const char* node) {
    s64 value = 0;
    std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/" + node);
    if (!file || !(file >> value) || value <= 0) {
        return 0;
    }
    return value;
}

u64 ReadCpuMidr(s32 cpu) {
    u64 midr = 0;
    std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                       "/regs/identification/midr_el1");
    if (!file || !(file >> std::hex >> midr)) {
        return 0;
    }
    return midr;
}

std::vector<CoreInfo> CollectCores(const cpu_set_t& allowed, s32 total, const char* node,
                                   bool require_all) {
    std::vector<CoreInfo> cores;
    for (s32 cpu = 0; cpu < total; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) {
            continue;
        }
        const s64 weight = ReadCpuScalar(cpu, node);
        if (weight <= 0) {
            if (require_all) {
                return {};
            }
            LOG_WARNING(Common, "Could not read {} for CPU {}, treating it as an efficiency core",
                        node, cpu);
            continue;
        }
        cores.push_back(CoreInfo{weight, ReadCpuMidr(cpu), cpu});
    }
    return cores;
}

bool WeightsAreUniform(const std::vector<CoreInfo>& cores) {
    return std::all_of(cores.begin(), cores.end(),
                       [&](const CoreInfo& core) { return core.weight == cores.front().weight; });
}

bool MidrsAreDistinct(const std::vector<CoreInfo>& cores) {
    return std::none_of(cores.begin(), cores.end(),
                        [](const CoreInfo& core) { return core.midr == 0; }) &&
           std::any_of(cores.begin(), cores.end(),
                       [&](const CoreInfo& core) { return core.midr != cores.front().midr; });
}

void ComputeTopologyLocked(CpuTopologyState& state) {
    state.initialized = true;
    state.separated = false;
    CPU_ZERO(&state.allowed);
    CPU_ZERO(&state.performance);
    CPU_ZERO(&state.efficiency);
    CPU_ZERO(&state.prime[0]);
    CPU_ZERO(&state.prime[1]);
    CPU_ZERO(&state.shared);

    if (sched_getaffinity(getpid(), sizeof(state.allowed), &state.allowed) != 0) {
        LOG_WARNING(Common, "Could not query process CPU affinity: {}",
                    ::Common::GetLastErrorMsg());
        return;
    }
    state.shared = state.allowed;

    const s32 total = PossibleCpuCount();
    auto cores = CollectCores(state.allowed, total, "cpu_capacity", true);
    if (cores.empty() || (WeightsAreUniform(cores) && MidrsAreDistinct(cores))) {
        auto by_frequency = CollectCores(state.allowed, total, "cpufreq/cpuinfo_max_freq", false);
        if (!by_frequency.empty()) {
            cores = std::move(by_frequency);
        }
    }
    if (cores.empty()) {
        LOG_WARNING(Common, "Could not determine CPU topology, thread placement is disabled");
        return;
    }

    if (WeightsAreUniform(cores)) {
        if (MidrsAreDistinct(cores)) {
            LOG_WARNING(Common, "CPU clusters differ but rank identically, thread placement is "
                                "disabled");
        } else {
            LOG_INFO(Common, "CPU cores are symmetric, thread placement is disabled");
        }
        return;
    }

    std::sort(cores.begin(), cores.end(), [](const CoreInfo& lhs, const CoreInfo& rhs) {
        if (lhs.weight != rhs.weight) {
            return lhs.weight > rhs.weight;
        }
        return lhs.cpu < rhs.cpu;
    });

    const s64 fastest = cores.front().weight;
    // The GPU back and front threads run every frame in turn with the game, so the frame rate
    // follows their speed. When one or two cores are faster than the rest (the Snapdragon 8
    // Elite's two 4.32 GHz cores next to six 3.53 GHz ones), give each its own and keep our
    // other threads off them: the scheduler otherwise left the back thread on the slower cores
    // (a game on an Odin 3: 27.4 -> 28.4 fps pinned this way).
    const auto prime_count = static_cast<size_t>(std::count_if(
        cores.begin(), cores.end(), [&](const CoreInfo& core) { return core.weight == fastest; }));
    const bool reserve_prime = prime_count <= 2 && cores.size() >= prime_count + 4;
    if (reserve_prime) {
        // cores is sorted by weight, then CPU number: the last fastest core goes to the back.
        CPU_SET(cores[prime_count - 1].cpu, &state.prime[0]);
        CPU_CLR(cores[prime_count - 1].cpu, &state.shared);
        if (prime_count == 2) {
            CPU_SET(cores[0].cpu, &state.prime[1]);
            CPU_CLR(cores[0].cpu, &state.shared);
        }
        LOG_INFO(Common, "CPU topology: GPU back thread on CPU {}, front thread on {}",
                 cores[prime_count - 1].cpu,
                 prime_count == 2 ? std::to_string(cores[0].cpu) : std::string{"the rest"});
    }
    size_t taken = 0;
    for (const auto& core : cores) {
        if (reserve_prime && core.weight == fastest) {
            continue;
        }
        const bool fast_enough =
            core.weight * 100 >= fastest * ANDROID_PERFORMANCE_CAPACITY_PERCENT;
        if (!fast_enough && taken >= ANDROID_MINIMUM_PERFORMANCE_CORES) {
            break;
        }
        CPU_SET(core.cpu, &state.performance);
        ++taken;
    }
    if (reserve_prime) {
        state.separated = true;
        for (s32 cpu = 0; cpu < total; ++cpu) {
            if (CPU_ISSET(cpu, &state.shared) && !CPU_ISSET(cpu, &state.performance)) {
                CPU_SET(cpu, &state.efficiency);
            }
        }
        if (CPU_COUNT(&state.efficiency) == 0) {
            state.efficiency = state.performance;
        }
        return;
    }
    if (taken == 0) {
        return;
    }

    for (s32 cpu = 0; cpu < total; ++cpu) {
        if (CPU_ISSET(cpu, &state.allowed) && !CPU_ISSET(cpu, &state.performance)) {
            CPU_SET(cpu, &state.efficiency);
        }
    }

    state.separated = CPU_COUNT(&state.efficiency) > 0;
    LOG_INFO(Common, "CPU topology: {} performance cores, {} efficiency cores, separation {}",
             CPU_COUNT(&state.performance), CPU_COUNT(&state.efficiency),
             state.separated ? "enabled" : "unavailable");
}

void EnsureTopologyLocked(CpuTopologyState& state) {
    if (!state.initialized) {
        ComputeTopologyLocked(state);
    }
}

void RefreshTopologyLocked(CpuTopologyState& state) {
    if (!state.initialized) {
        ComputeTopologyLocked(state);
        return;
    }
    cpu_set_t current;
    CPU_ZERO(&current);
    if (sched_getaffinity(getpid(), sizeof(current), &current) != 0) {
        return;
    }
    if (std::memcmp(&current, &state.allowed, sizeof(current)) != 0) {
        ComputeTopologyLocked(state);
    }
}

bool ApplyCoreGroupLocked(CpuTopologyState& state, pid_t tid, CoreGroup group,
                          bool* gone = nullptr) {
    const bool restrict_group = group != CoreGroup::Unrestricted && state.separated;
    const cpu_set_t* mask = &state.shared;
    if (restrict_group) {
        switch (group) {
        case CoreGroup::Performance:
            mask = &state.performance;
            break;
        case CoreGroup::Prime0:
        case CoreGroup::Prime1: {
            const cpu_set_t& prime = state.prime[group == CoreGroup::Prime0 ? 0 : 1];
            mask = CPU_COUNT(&prime) != 0 ? &prime : &state.performance;
            break;
        }
        default:
            mask = &state.efficiency;
            break;
        }
    }
    if (CPU_COUNT(mask) == 0) {
        return false;
    }
    if (sched_setaffinity(tid, sizeof(*mask), mask) != 0) {
        if (gone != nullptr && errno == ESRCH) {
            *gone = true;
            return false;
        }
        LOG_WARNING(Common, "Could not restrict thread {} to its core group: {}", tid,
                    ::Common::GetLastErrorMsg());
        return false;
    }
    return true;
}

bool KernelPreservesRequestedAffinity() {
    utsname info{};
    if (uname(&info) != 0) {
        return false;
    }
    s32 major = 0;
    s32 minor = 0;
    if (std::sscanf(info.release, "%d.%d", &major, &minor) != 2) {
        return false;
    }
    return major > 6 || (major == 6 && minor >= 2);
}

void SnapshotCanaryLocked(CpuTopologyState& state) {
    state.canary_valid = false;
    if (!state.separated) {
        return;
    }
    for (const auto& policy : state.policies) {
        if (policy.group == CoreGroup::Unrestricted) {
            continue;
        }
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if (sched_getaffinity(policy.tid, sizeof(mask), &mask) != 0) {
            continue;
        }
        state.canary_tid = policy.tid;
        state.canary_mask = mask;
        state.canary_valid = true;
        return;
    }
}

bool DueForPoll(CpuTopologyState& state) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    const s64 now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    s64 next = state.next_poll_ns.load(std::memory_order_relaxed);
    if (now_ns < next) {
        return false;
    }
    return state.next_poll_ns.compare_exchange_strong(
        next, now_ns + ANDROID_POLICY_POLL_INTERVAL.count(), std::memory_order_relaxed);
}

ThreadPolicy& AcquirePolicyLocked(CpuTopologyState& state, pid_t tid) {
    for (auto& policy : state.policies) {
        if (policy.tid == tid) {
            return policy;
        }
    }
    return state.policies.emplace_back(ThreadPolicy{tid, CoreGroup::Unrestricted, 0, false});
}

void SetCurrentThreadCoreGroup(CoreGroup group) {
    const pid_t tid = gettid();
    (void)&t_policy_registration;

    CoreGroup effective = group;
    if (tid == getpid() && group != CoreGroup::Unrestricted) {
        LOG_WARNING(Common, "Refusing to place the main thread: the CPU topology is read from it");
        effective = CoreGroup::Unrestricted;
    }

    CpuTopologyState& state = State();
    std::scoped_lock topology_lock{state.topology_mutex};
    EnsureTopologyLocked(state);
    ApplyCoreGroupLocked(state, tid, effective);

    std::scoped_lock policy_lock{state.policy_mutex};
    AcquirePolicyLocked(state, tid).group = effective;
    if (!state.canary_valid) {
        SnapshotCanaryLocked(state);
    }
}

void RememberCurrentThreadNice(pid_t tid, s32 nice_value) {
    (void)&t_policy_registration;
    CpuTopologyState& state = State();
    std::scoped_lock lock{state.policy_mutex};
    ThreadPolicy& policy = AcquirePolicyLocked(state, tid);
    policy.nice_value = nice_value;
    policy.has_nice = true;
}
} // Anonymous namespace

#include "common/cpu_features.h"

namespace Common {

void SetCurrentThreadPriority(ThreadPriority new_priority) {
    const int nice_value = NiceValueForPriority(new_priority);
    const pid_t tid = gettid();
    if (setpriority(PRIO_PROCESS, static_cast<id_t>(tid), nice_value) != 0) {
        LOG_WARNING(Common, "Could not set thread nice value to {}: {}", nice_value,
                    GetLastErrorMsg());
        return;
    }
    RememberCurrentThreadNice(tid, nice_value);
}

namespace {
const std::vector<std::pair<std::string, int>>& TestNiceEntries() {
    static const std::vector<std::pair<std::string, int>> entries = [] {
        std::vector<std::pair<std::string, int>> parsed;
        const char* const value = std::getenv("DUFOLIUM_TEST_NICE");
        if (value == nullptr) {
            return parsed;
        }
        std::string_view rest{value};
        while (!rest.empty()) {
            const size_t comma = rest.find(',');
            const std::string_view item = rest.substr(0, comma);
            rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
            const size_t colon = item.find(':');
            if (colon == std::string_view::npos) {
                continue;
            }
            const std::string number{item.substr(colon + 1)};
            parsed.emplace_back(std::string{item.substr(0, colon)},
                                static_cast<int>(std::strtol(number.c_str(), nullptr, 10)));
        }
        LOG_INFO(Common, "DUFOLIUM_TEST_NICE={} ({} roles; a test)", value, parsed.size());
        return parsed;
    }();
    return entries;
}
} // Anonymous namespace

namespace {
bool ThreadMapOn() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_THREAD_MAP");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}
} // Anonymous namespace

bool TestNiceListed(const char* role) {
    for (const auto& entry : TestNiceEntries()) {
        if (entry.first == role) {
            return true;
        }
    }
    return false;
}

void StartTestNiceScan() {
    static std::once_flag once;
    std::call_once(once, [] {
        int nice_value = 0;
        bool listed = false;
        for (const auto& [name, value] : TestNiceEntries()) {
            if (name == "native") {
                nice_value = value;
                listed = true;
            }
        }
        if (!listed && !ThreadMapOn()) {
            return;
        }
        // Threads named "NativeEmulation" are the frontend's emulation thread and every thread
        // created from it that never names itself (a new thread inherits its creator's name),
        // including driver threads. They are found by name in /proc and set from here.
        std::thread{[nice_value, listed] {
            SetCurrentThreadName("TestNiceScan");
            std::vector<long> done;
            static constexpr std::array<int, 5> AtSeconds{2, 5, 15, 30, 60};
            int slept = 0;
            for (const int at : AtSeconds) {
                std::this_thread::sleep_for(std::chrono::seconds{at - slept});
                slept = at;
                std::string all;
                DIR* const dir = opendir("/proc/self/task");
                if (dir == nullptr) {
                    LOG_WARNING(Common, "DUFOLIUM_TEST_NICE: native: no /proc/self/task");
                    return;
                }
                while (const dirent* const entry = readdir(dir)) {
                    if (entry->d_name[0] < '0' || entry->d_name[0] > '9') {
                        continue;
                    }
                    const long tid = std::strtol(entry->d_name, nullptr, 10);
                    std::ifstream file{fmt::format("/proc/self/task/{}/comm", tid)};
                    std::string comm;
                    std::getline(file, comm);
                    all += fmt::format("{}{}:{}", all.empty() ? "" : " ", tid, comm);
                    if (!listed || comm != "NativeEmulation" ||
                        std::ranges::find(done, tid) != done.end()) {
                        continue;
                    }
                    done.push_back(tid);
                    if (setpriority(PRIO_PROCESS, static_cast<id_t>(tid), nice_value) != 0) {
                        LOG_WARNING(Common, "DUFOLIUM_TEST_NICE: native thread {}: nice {}: {}",
                                    tid, nice_value, GetLastErrorMsg());
                    } else {
                        LOG_INFO(Common,
                                 "DUFOLIUM_TEST_NICE: native (NativeEmulation thread {}) now at "
                                 "nice {} ({} s)",
                                 tid, nice_value, at);
                    }
                }
                closedir(dir);
                if (at == AtSeconds.front() || at == AtSeconds.back()) {
                    LOG_INFO(Common, "DUFOLIUM_TEST_NICE: threads at {} s (tid:name): {}", at,
                             all);
                }
            }
        }}.detach();
    });
}

void LogTestNiceThread(const char* what) {
    if (ThreadMapOn() || TestNiceListed("native")) {
        LOG_INFO(Common, "DUFOLIUM_TEST_NICE: {} runs on thread {} (unnamed: its creator's name)",
                 what, gettid());
    }
}

void ApplyTestNice(const char* role) {
    for (const auto& [name, nice_value] : TestNiceEntries()) {
        if (name != role) {
            continue;
        }
        const pid_t tid = gettid();
        if (setpriority(PRIO_PROCESS, static_cast<id_t>(tid), nice_value) != 0) {
            LOG_WARNING(Common, "DUFOLIUM_TEST_NICE: could not set {} to nice {}: {}", role,
                        nice_value, GetLastErrorMsg());
            return;
        }
        RememberCurrentThreadNice(tid, nice_value);
        LOG_INFO(Common, "DUFOLIUM_TEST_NICE: {} (thread {}) now at nice {}", role, tid,
                 nice_value);
        return;
    }
}

void SetCurrentThreadName(const char* name) {
    int ret = pthread_setname_np(pthread_self(), name);
    if (ret == ERANGE) {
        // Linux limits thread names to 15 characters and will outright reject any
        // attempt to set a longer name with ERANGE.
        char buf[16];
        size_t const len = std::min<size_t>(std::strlen(name), sizeof(buf) - 1);
        std::memcpy(buf, name, len);
        buf[len] = '\0';
        pthread_setname_np(pthread_self(), buf);
    }
}

void SetCurrentThreadToPerformanceCores() {
    if (ADPF::AddCurrentThread(ADPF::Session::Render)) {
        SetCurrentThreadCoreGroup(CoreGroup::Unrestricted);
        return;
    }
    SetCurrentThreadCoreGroup(CoreGroup::Performance);
}

void PinCurrentThread(PinnedRole role) {
    (void)role;
    [[maybe_unused]] static const bool logged = [] {
        LOG_INFO(Common, "GPU thread pinning is only supported on Windows and Linux");
        return true;
    }();
}

std::string CurrentThreadAffinityText() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
        return "unknown";
    }
    std::string text;
    for (int cpu = 0; cpu < CPU_SETSIZE && cpu < 64; ++cpu) {
        if (CPU_ISSET(cpu, &mask)) {
            text += text.empty() ? "" : " ";
            text += "cpu" + std::to_string(cpu);
        }
    }
    return text.empty() ? std::string{"none"} : text;
}

void SetCurrentThreadToPrimeCore(u32 rank) {
    ADPF::AddCurrentThread(ADPF::Session::Render);
    SetCurrentThreadCoreGroup(rank == 0 ? CoreGroup::Prime0 : CoreGroup::Prime1);
}

void SetCurrentThreadToEfficiencyCores() {
    if (ADPF::AddCurrentThread(ADPF::Session::Background)) {
        SetCurrentThreadCoreGroup(CoreGroup::Unrestricted);
        return;
    }
    SetCurrentThreadCoreGroup(CoreGroup::Efficiency);
}

void SetCurrentThreadToBackgroundWork() {
    ADPF::AddCurrentThread(ADPF::Session::Background);
    SetCurrentThreadCoreGroup(CoreGroup::Unrestricted);
}

void SetCurrentThreadToAllCores() {
    ADPF::RemoveCurrentThread();
    SetCurrentThreadCoreGroup(CoreGroup::Unrestricted);
}

bool PinCurrentThreadToCpu(u32 cpu) {
    const pid_t tid = gettid();
    (void)&t_policy_registration;
    const s32 index = static_cast<s32>(cpu & 63);
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(index, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        return false;
    }
    CpuTopologyState& state = State();
    std::scoped_lock policy_lock{state.policy_mutex};
    AcquirePolicyLocked(state, tid).pinned_cpu = index;
    return true;
}

void RefreshThreadPolicies() {
    CpuTopologyState& state = State();
    std::scoped_lock topology_lock{state.topology_mutex};
    RefreshTopologyLocked(state);

    std::scoped_lock policy_lock{state.policy_mutex};
    std::erase_if(state.policies, [&state](const ThreadPolicy& policy) {
        bool gone = false;
        if (policy.has_nice &&
            setpriority(PRIO_PROCESS, static_cast<id_t>(policy.tid), policy.nice_value) != 0 &&
            errno == ESRCH) {
            gone = true;
        }
        if (!gone && policy.pinned_cpu >= 0) {
            // A test pin outlives the refresh (PinCurrentThreadToCpu).
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(policy.pinned_cpu, &set);
            gone = sched_setaffinity(policy.tid, sizeof(set), &set) != 0 && errno == ESRCH;
        } else if (!gone) {
            ApplyCoreGroupLocked(state, policy.tid, policy.group, &gone);
        }
        return gone;
    });
    SnapshotCanaryLocked(state);
}

void PollThreadPolicies() {
    static const bool needed = !KernelPreservesRequestedAffinity();
    if (!needed) {
        return;
    }

    CpuTopologyState& state = State();
    if (!DueForPoll(state)) {
        return;
    }

    pid_t tid;
    cpu_set_t expected;
    {
        std::scoped_lock lock{state.topology_mutex};
        if (!state.canary_valid) {
            return;
        }
        tid = state.canary_tid;
        expected = state.canary_mask;
    }

    cpu_set_t current;
    CPU_ZERO(&current);
    if (sched_getaffinity(tid, sizeof(current), &current) == 0 &&
        std::memcmp(&current, &expected, sizeof(current)) == 0) {
        return;
    }
    RefreshThreadPolicies();
}

bool Event::WaitFor(const std::chrono::nanoseconds time) {
    std::unique_lock lk{mutex};
    const auto now = std::chrono::steady_clock::now();
    const auto deadline = std::chrono::steady_clock::time_point{EventWaitDeadline(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()), time)};
    if (!condvar.wait_until(lk, deadline, [this] { return is_set.load(); }))
        return false;
    is_set = false;
    return true;
}

} // namespace Common
