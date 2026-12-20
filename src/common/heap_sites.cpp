// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/heap_sites.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include "common/logging.h"

#if defined(__ANDROID__)
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#include <unwind.h>
#define HEAP_SITES_HOOK_NEW_DELETE 1
#endif

namespace Common {
namespace {

// 0 = not read yet, 1 = off, 2 = on. Read on the first allocation (getenv does not allocate).
std::atomic<int> g_state{0};
std::atomic<std::size_t> g_interval{0};

[[maybe_unused]] std::size_t ReadInterval() {
    const char* const value = std::getenv("DUFOLIUM_TEST_HEAP_SITES");
    if (value == nullptr || value[0] == '\0' || value[0] == '0') {
        return 0;
    }
    const unsigned long kib = std::strtoul(value, nullptr, 10);
    return kib == 0 ? 0 : static_cast<std::size_t>(kib) * 1024;
}

#ifdef HEAP_SITES_HOOK_NEW_DELETE

constexpr std::size_t FRAMES = 8;
constexpr std::size_t SKIP_FRAMES = 2; // the unwinder callback chain and the sampler
constexpr std::size_t MAX_SITES = 4096;
constexpr std::size_t ADDR_BITS = 17;
constexpr std::size_t ADDR_SLOTS = std::size_t{1} << ADDR_BITS;
constexpr std::size_t LARGE_BYTES = 64 * 1024;

struct Site {
    std::uint64_t hash;
    std::array<std::uintptr_t, FRAMES> frames;
    std::uint64_t live_bytes;  // sampled weight of live allocations
    std::uint64_t large_bytes; // of which allocations >= LARGE_BYTES (exact sizes)
    std::uint64_t samples;     // sampled allocations since start
};

struct AddrSlot {
    std::uintptr_t addr; // 0 = empty, 1 = deleted
    std::uint32_t site;
    std::uint32_t pad;
    std::uint64_t weight;
    std::uint64_t size;
};

// All tables are static storage: the sampler never allocates.
std::mutex g_mutex;
std::array<Site, MAX_SITES> g_sites{};
std::size_t g_site_count = 0;
std::array<AddrSlot, ADDR_SLOTS> g_addrs{};
std::size_t g_addr_count = 0;
std::uint64_t g_dropped = 0; // samples not stored (tables full)
// One counter per address slot: how many sampled live pointers hash there. Delete reads it
// without the lock and takes the lock only when it is non-zero.
std::array<std::atomic<std::uint8_t>, ADDR_SLOTS> g_filter{};
std::atomic<std::uint64_t> g_sampled_live{0};
std::atomic<std::uint64_t> g_frees_matched{0};

thread_local std::int64_t t_until_sample = 0;
thread_local bool t_in_sampler = false;

std::size_t AddrHash(std::uintptr_t addr) {
    std::uint64_t x = static_cast<std::uint64_t>(addr) >> 4;
    x *= 0x9E3779B97F4A7C15ULL;
    return static_cast<std::size_t>(x >> (64 - ADDR_BITS));
}

struct UnwindState {
    std::array<std::uintptr_t, FRAMES + SKIP_FRAMES> pcs;
    std::size_t count;
};

_Unwind_Reason_Code UnwindOne(_Unwind_Context* context, void* arg) {
    auto* const state = static_cast<UnwindState*>(arg);
    const std::uintptr_t pc = _Unwind_GetIP(context);
    if (pc == 0) {
        return _URC_END_OF_STACK;
    }
    state->pcs[state->count++] = pc;
    return state->count >= state->pcs.size() ? _URC_END_OF_STACK : _URC_NO_REASON;
}

void RecordSample(void* ptr, std::size_t size, std::size_t interval) {
    UnwindState state{};
    _Unwind_Backtrace(UnwindOne, &state);
    std::array<std::uintptr_t, FRAMES> frames{};
    std::uint64_t hash = 0xCBF29CE484222325ULL;
    for (std::size_t i = SKIP_FRAMES; i < state.count; ++i) {
        frames[i - SKIP_FRAMES] = state.pcs[i];
        hash = (hash ^ state.pcs[i]) * 0x100000001B3ULL;
    }
    const std::uint64_t weight = size >= interval ? size : interval;
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    std::scoped_lock lock{g_mutex};
    if (g_addr_count >= ADDR_SLOTS / 2) {
        ++g_dropped;
        return;
    }
    std::size_t site = MAX_SITES;
    for (std::size_t i = 0; i < g_site_count; ++i) {
        if (g_sites[i].hash == hash) {
            site = i;
            break;
        }
    }
    if (site == MAX_SITES) {
        if (g_site_count >= MAX_SITES) {
            ++g_dropped;
            return;
        }
        site = g_site_count++;
        g_sites[site].hash = hash;
        g_sites[site].frames = frames;
    }
    g_sites[site].live_bytes += weight;
    g_sites[site].large_bytes += size >= LARGE_BYTES ? size : 0;
    ++g_sites[site].samples;
    const std::size_t home = AddrHash(addr);
    for (std::size_t probe = 0; probe < ADDR_SLOTS; ++probe) {
        AddrSlot& slot = g_addrs[(home + probe) & (ADDR_SLOTS - 1)];
        if (slot.addr <= 1) {
            slot = AddrSlot{addr, static_cast<std::uint32_t>(site), 0, weight, size};
            break;
        }
    }
    ++g_addr_count;
    g_filter[home].fetch_add(1, std::memory_order_relaxed);
    g_sampled_live.fetch_add(weight, std::memory_order_relaxed);
}

void ForgetSample(void* ptr) {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::size_t home = AddrHash(addr);
    if (g_filter[home].load(std::memory_order_relaxed) == 0) {
        return;
    }
    std::scoped_lock lock{g_mutex};
    for (std::size_t probe = 0; probe < ADDR_SLOTS; ++probe) {
        AddrSlot& slot = g_addrs[(home + probe) & (ADDR_SLOTS - 1)];
        if (slot.addr == 0) {
            return;
        }
        if (slot.addr == addr) {
            Site& site = g_sites[slot.site];
            site.live_bytes -= slot.weight;
            site.large_bytes -= slot.size >= LARGE_BYTES ? slot.size : 0;
            g_sampled_live.fetch_sub(slot.weight, std::memory_order_relaxed);
            g_frees_matched.fetch_add(1, std::memory_order_relaxed);
            slot.addr = 1;
            --g_addr_count;
            g_filter[home].fetch_sub(1, std::memory_order_relaxed);
            return;
        }
    }
}

int State() {
    int state = g_state.load(std::memory_order_relaxed);
    if (state == 0) [[unlikely]] {
        const std::size_t interval = ReadInterval();
        g_interval.store(interval, std::memory_order_relaxed);
        state = interval != 0 ? 2 : 1;
        g_state.store(state, std::memory_order_relaxed);
    }
    return state;
}

void* AfterAlloc(void* ptr, std::size_t size) {
    if (ptr == nullptr || State() != 2 || t_in_sampler) {
        return ptr;
    }
    const std::size_t interval = g_interval.load(std::memory_order_relaxed);
    if (size < interval) {
        // Small blocks: one sample per interval bytes, weight interval; the remainder carries
        // over so the estimate stays unbiased. Blocks >= interval are always sampled at size.
        t_until_sample -= static_cast<std::int64_t>(size);
        if (t_until_sample > 0) {
            return ptr;
        }
        t_until_sample += static_cast<std::int64_t>(interval);
    }
    t_in_sampler = true;
    RecordSample(ptr, size, interval);
    t_in_sampler = false;
    return ptr;
}

void BeforeFree(void* ptr) {
    if (ptr != nullptr && g_state.load(std::memory_order_relaxed) == 2) [[unlikely]] {
        ForgetSample(ptr);
    }
}

void* AllocOrThrow(std::size_t size) {
    if (size == 0) {
        size = 1;
    }
    void* ptr;
    while ((ptr = std::malloc(size)) == nullptr) {
        const std::new_handler handler = std::get_new_handler();
        if (handler == nullptr) {
            throw std::bad_alloc();
        }
        handler();
    }
    return AfterAlloc(ptr, size);
}

void* AlignedAllocOrThrow(std::size_t size, std::align_val_t align) {
    if (size == 0) {
        size = 1;
    }
    std::size_t alignment = static_cast<std::size_t>(align);
    if (alignment < sizeof(void*)) {
        alignment = sizeof(void*);
    }
    void* ptr = nullptr;
    while (posix_memalign(&ptr, alignment, size) != 0) {
        const std::new_handler handler = std::get_new_handler();
        if (handler == nullptr) {
            throw std::bad_alloc();
        }
        handler();
    }
    return AfterAlloc(ptr, size);
}

struct Row {
    std::size_t site;
    std::uint64_t live;
};

std::string FrameName(std::uintptr_t pc) {
    Dl_info info{};
    if (pc != 0 && dladdr(reinterpret_cast<void*>(pc), &info) != 0 && info.dli_fname != nullptr) {
        const char* const slash = std::strrchr(info.dli_fname, '/');
        const char* const file = slash != nullptr ? slash + 1 : info.dli_fname;
        return fmt::format("{}+0x{:x}", file,
                           pc - reinterpret_cast<std::uintptr_t>(info.dli_fbase));
    }
    return fmt::format("0x{:x}", pc);
}

void Report(std::size_t pass) {
    static std::array<Site, MAX_SITES> copy{};
    std::size_t count = 0;
    std::uint64_t dropped = 0;
    std::size_t live_samples = 0;
    {
        std::scoped_lock lock{g_mutex};
        count = g_site_count;
        std::copy_n(g_sites.begin(), count, copy.begin());
        dropped = g_dropped;
        live_samples = g_addr_count;
    }
    std::vector<Row> rows;
    rows.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (copy[i].live_bytes != 0) {
            rows.push_back(Row{i, copy[i].live_bytes});
        }
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.live > b.live; });
    const auto mib = [](std::uint64_t bytes) { return static_cast<double>(bytes) / 1048576.0; };
    LOG_INFO(Common_Memory,
             "Heap sites pass #{}: C++ heap sampled live {:.1f} MiB at {} sites ({} live samples, "
             "{} frees matched, {} samples dropped, 1 per {} KiB) (DUFOLIUM_TEST_HEAP_SITES)",
             pass, mib(g_sampled_live.load(std::memory_order_relaxed)), rows.size(), live_samples,
             g_frees_matched.load(std::memory_order_relaxed), dropped,
             g_interval.load(std::memory_order_relaxed) / 1024);
    const std::size_t shown = (std::min)(rows.size(), std::size_t{12});
    for (std::size_t r = 0; r < shown; ++r) {
        const Site& site = copy[rows[r].site];
        std::string stack;
        for (const std::uintptr_t pc : site.frames) {
            if (pc == 0) {
                break;
            }
            stack += stack.empty() ? "" : " < ";
            stack += FrameName(pc);
        }
        LOG_INFO(Common_Memory,
                 "Heap sites pass #{} top {}: {:.1f} MiB live ({:.1f} MiB in blocks >= 64 KiB), "
                 "{} samples since start: {}",
                 pass, r + 1, mib(site.live_bytes), mib(site.large_bytes), site.samples, stack);
    }
}

#endif // HEAP_SITES_HOOK_NEW_DELETE

} // namespace

void HeapSitesStart() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_HEAP_SITES");
#ifdef HEAP_SITES_HOOK_NEW_DELETE
        // The first allocation can come before the app applies env.txt, so State() may have
        // stored off for good. Read the switch again here and arm the sampler from now on;
        // blocks allocated before this point are not sampled and their frees match nothing.
        if (State() != 2) {
            const std::size_t interval = ReadInterval();
            if (interval != 0) {
                g_interval.store(interval, std::memory_order_relaxed);
                g_state.store(2, std::memory_order_release);
            }
        }
        const bool on = State() == 2;
#else
        const bool on = false;
#endif
        LOG_INFO(Common_Memory, "Heap sites: {} (DUFOLIUM_TEST_HEAP_SITES={})",
                 on ? fmt::format("on, 1 sample per {} KiB of C++ heap allocated, report every "
                                  "60 s",
                                  g_interval.load(std::memory_order_relaxed) / 1024)
                    : std::string("off"),
                 value != nullptr ? value : "unset");
#ifdef HEAP_SITES_HOOK_NEW_DELETE
        if (on) {
            std::thread([] {
                for (std::size_t pass = 1;; ++pass) {
                    std::this_thread::sleep_for(std::chrono::seconds(60));
                    Report(pass);
                }
            }).detach();
        }
#endif
    });
}

} // namespace Common

#ifdef HEAP_SITES_HOOK_NEW_DELETE
// Replacement global allocation functions (C++ [replacement.functions]). Off: malloc/free with
// the standard new_handler loop, plus one relaxed load. The library links with -Bsymbolic, so
// its own calls bind here.
void* operator new(std::size_t size) {
    return Common::AllocOrThrow(size);
}
void* operator new[](std::size_t size) {
    return Common::AllocOrThrow(size);
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    try {
        return Common::AllocOrThrow(size);
    } catch (...) {
        return nullptr;
    }
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    try {
        return Common::AllocOrThrow(size);
    } catch (...) {
        return nullptr;
    }
}
void* operator new(std::size_t size, std::align_val_t align) {
    return Common::AlignedAllocOrThrow(size, align);
}
void* operator new[](std::size_t size, std::align_val_t align) {
    return Common::AlignedAllocOrThrow(size, align);
}
void* operator new(std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    try {
        return Common::AlignedAllocOrThrow(size, align);
    } catch (...) {
        return nullptr;
    }
}
void* operator new[](std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    try {
        return Common::AlignedAllocOrThrow(size, align);
    } catch (...) {
        return nullptr;
    }
}
void operator delete(void* ptr) noexcept {
    Common::BeforeFree(ptr);
    std::free(ptr);
}
void operator delete[](void* ptr) noexcept {
    Common::BeforeFree(ptr);
    std::free(ptr);
}
void operator delete(void* ptr, std::size_t) noexcept {
    Common::BeforeFree(ptr);
    std::free(ptr);
}
void operator delete[](void* ptr, std::size_t) noexcept {
    Common::BeforeFree(ptr);
    std::free(ptr);
}
void operator delete(void* ptr, const std::nothrow_t&) noexcept {
    Common::BeforeFree(ptr);
    std::free(ptr);
}
void operator delete[](void* ptr, const std::nothrow_t&) noexcept {
    Common::BeforeFree(ptr);
    std::free(ptr);
}
void operator delete(void* ptr, std::align_val_t) noexcept {
    Common::BeforeFree(ptr);
    std::free(ptr);
}
void operator delete[](void* ptr, std::align_val_t) noexcept {
    Common::BeforeFree(ptr);
    std::free(ptr);
}
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept {
    Common::BeforeFree(ptr);
    std::free(ptr);
}
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
    Common::BeforeFree(ptr);
    std::free(ptr);
}
void operator delete(void* ptr, std::align_val_t, const std::nothrow_t&) noexcept {
    Common::BeforeFree(ptr);
    std::free(ptr);
}
void operator delete[](void* ptr, std::align_val_t, const std::nothrow_t&) noexcept {
    Common::BeforeFree(ptr);
    std::free(ptr);
}
#endif // HEAP_SITES_HOOK_NEW_DELETE
