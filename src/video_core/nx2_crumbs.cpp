// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <ctime>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>

#include <fmt/format.h>

#include "video_core/nx2_crumbs.h"

namespace VideoCommon::Nx2Crumbs {
namespace {

constexpr size_t MaxSlots = 8;
constexpr size_t RingSize = 64;

struct Slot {
    std::atomic<u64> state{};  ///< phase | detail << 8
    std::atomic<u64> since{};  ///< steady clock, ms
    char name[16]{};
};

std::array<Slot, MaxSlots> slots;
std::atomic<u32> slot_count{};
/// slot (3 bits) | phase (5) | detail (24) | ms (32)
std::array<std::atomic<u64>, RingSize> ring{};
std::atomic<u32> ring_position{};

thread_local int t_slot = -1;
thread_local u64 t_state = 0;

constexpr const char* PhaseNames[] = {
    "none",          "front idle",       "front pending sleep", "front command",
    "front drain",   "front backoff sleep", "back wait",        "back idle hook",
    "back execute",  "acquire wait",     "draw",                "dispatch",
    "texture refresh", "texture keep",   "guest read flush",    "scheduler wait",
    "scheduler finish", "pipeline wait", "fence wait",
};
static_assert(std::size(PhaseNames) == static_cast<size_t>(Phase::Count));

u64 NowMs() noexcept {
#if defined(__linux__)
    // The kernel's tick-updated clock: a phase change happens at every draw, and this read costs
    // no counter read. Its few ms of resolution is enough for "how long in this phase".
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC_COARSE, &ts) == 0) {
        return static_cast<u64>(ts.tv_sec) * 1000ULL + static_cast<u64>(ts.tv_nsec) / 1'000'000ULL;
    }
#endif
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

u64 Pack(Phase phase, u32 detail) noexcept {
    return static_cast<u64>(phase) | (static_cast<u64>(detail & 0xffffff) << 8);
}

const char* Name(u64 state) noexcept {
    const size_t phase = state & 0xff;
    return phase < std::size(PhaseNames) ? PhaseNames[phase] : "?";
}

void Store(u64 state, bool to_ring) noexcept {
    Slot& slot = slots[static_cast<size_t>(t_slot)];
    const u64 now = NowMs();
    t_state = state;
    slot.state.store(state, std::memory_order_relaxed);
    slot.since.store(now, std::memory_order_relaxed);
    if (to_ring) {
        const u32 index = ring_position.fetch_add(1, std::memory_order_relaxed);
        ring[index % RingSize].store(static_cast<u64>(t_slot) | ((state & 0x1f) << 3) |
                                         (((state >> 8) & 0xffffff) << 8) | ((now & 0xffffffff) << 32),
                                     std::memory_order_relaxed);
    }
}

/// The phase word only: no clock read, no ring entry (Scope::Quiet).
void StoreState(u64 state) noexcept {
    t_state = state;
    slots[static_cast<size_t>(t_slot)].state.store(state, std::memory_order_relaxed);
}

} // Anonymous namespace

void RegisterThread(const char* name) noexcept {
    if (t_slot >= 0) {
        return;
    }
    const u32 index = slot_count.fetch_add(1, std::memory_order_relaxed);
    if (index >= MaxSlots) {
        return;
    }
    std::strncpy(slots[index].name, name, sizeof(slots[index].name) - 1);
    t_slot = static_cast<int>(index);
    Store(Pack(Phase::None, 0), false);
}

void Enter(Phase phase, u32 detail) noexcept {
    if (t_slot < 0) {
        return;
    }
    Store(Pack(phase, detail), true);
}

Phase PhaseOf(const char* name) noexcept {
    const u32 count = std::min<u32>(slot_count.load(std::memory_order_relaxed), MaxSlots);
    for (u32 i = 0; i < count; ++i) {
        if (std::strncmp(slots[i].name, name, sizeof(slots[i].name)) == 0) {
            return static_cast<Phase>(slots[i].state.load(std::memory_order_relaxed) & 0x1f);
        }
    }
    return Phase::Count;
}

const char* PhaseName(Phase phase) noexcept {
    return static_cast<size_t>(phase) < std::size(PhaseNames) ? PhaseNames[static_cast<size_t>(phase)]
                                                               : "unregistered";
}

std::string Describe() {
    const u64 now = NowMs();
    std::string out;
    const u32 count = std::min<u32>(slot_count.load(std::memory_order_relaxed), MaxSlots);
    for (u32 i = 0; i < count; ++i) {
        const u64 state = slots[i].state.load(std::memory_order_relaxed);
        const u64 since = slots[i].since.load(std::memory_order_relaxed);
        out += fmt::format("{}{}: {} ({:#x}) for {} ms", i == 0 ? "" : "; ", slots[i].name,
                           Name(state), state >> 8, now - since);
    }
    const u32 end = ring_position.load(std::memory_order_relaxed);
    const u32 first = end > 16 ? end - 16 : 0;
    out += "; last changes:";
    const u32 now32 = static_cast<u32>(now);
    for (u32 i = first; i < end; ++i) {
        const u64 entry = ring[i % RingSize].load(std::memory_order_relaxed);
        const u32 slot = static_cast<u32>(entry & 0x7);
        const u64 state = (entry >> 3) & 0x1f;
        const u64 detail = (entry >> 8) & 0xffffff;
        const u32 at = static_cast<u32>(entry >> 32);
        out += fmt::format(" [{} {} {:#x} -{} ms]", slot < count ? slots[slot].name : "?",
                           Name(state), detail, now32 - at);
    }
    return out;
}

Scope::Scope(Phase phase, u32 detail) noexcept : previous{t_state}, active{t_slot >= 0} {
    if (active) {
        Store(Pack(phase, detail), true);
    }
}

Scope::Scope(Phase phase, Quiet) noexcept
    : previous{t_state}, active{t_slot >= 0}, quiet{true} {
    if (active) {
        StoreState(Pack(phase, 0));
    }
}

Scope::~Scope() {
    if (active && quiet) {
        StoreState(previous);
    } else if (active) {
        Store(previous, false);
    }
}

void Scope::Set(Phase phase, u32 detail) noexcept {
    if (active) {
        Store(Pack(phase, detail), true);
    }
}

} // namespace VideoCommon::Nx2Crumbs
