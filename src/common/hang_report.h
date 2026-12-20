// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "common/common_types.h"

/// DUFOLIUM_HANG_REPORT=<seconds> (log only, default off; Core::GuestPcSampler): presents counted
/// here; when none comes for <seconds>, the GPU split, syncpoint and queued-release state and the
/// busy guest cores' registers are logged.
namespace Common::HangReport {

inline std::atomic<u64> g_presents{};

inline void NotePresent() {
    g_presents.fetch_add(1, std::memory_order_relaxed);
}

/// What each guest thread waits on, kept only while DUFOLIUM_HANG_REPORT is set (one cached-flag
/// branch otherwise) so that the report can name the handles of a wait that never ends: the
/// handles and object kinds of a synchronization wait, the session handle of a service call and
/// how far the service got with it, and when and by which host thread an event was last
/// signalled. Plain atomics, no locks and no allocation: the report reads while nothing moves.
inline bool WaitsEnabled() {
    static const bool enabled = [] {
        const char* const text = std::getenv("DUFOLIUM_HANG_REPORT");
        return text != nullptr && std::strtoul(text, nullptr, 10) != 0;
    }();
    return enabled;
}

inline u64 WaitClockNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

/// The calling host thread's kernel id (0 where there is none to read).
inline u32 HostThreadId() {
#if defined(__linux__)
    static thread_local const u32 id = static_cast<u32>(::syscall(SYS_gettid));
    return id;
#else
    return 0;
#endif
}

inline constexpr size_t MaxWaitHandles = 8;
inline constexpr u32 WaitNone = 0;
inline constexpr u32 WaitSync = 1;
inline constexpr u32 WaitService = 2;
/// How far a service call got: sent by the guest, taken by the service (before the service's own
/// lock), inside the service's handler, handler returned.
inline constexpr u32 StageSent = 0;
inline constexpr u32 StageTaken = 1;
inline constexpr u32 StageHandling = 2;
inline constexpr u32 StageReturned = 3;

struct WaitSlot {
    std::atomic<u64> thread_id{};
    std::atomic<u64> start_ns{};
    std::atomic<u32> kind{};
    std::atomic<u32> count{};
    std::atomic<s64> timeout_ns{};
    std::array<std::atomic<u32>, MaxWaitHandles> handles{};
    /// Static kind names (the object type's name), never freed.
    std::array<std::atomic<const char*>, MaxWaitHandles> kinds{};
    /// Addresses only, as keys for the event names and the signal records; never followed.
    std::array<std::atomic<const void*>, MaxWaitHandles> objects{};
    std::atomic<u32> stage{};
    std::atomic<u32> command{};
    /// The service's name, 31 characters packed into four words.
    std::array<std::atomic<u64>, 4> service{};
};
inline std::array<WaitSlot, 256> g_wait_slots{};

inline WaitSlot& SlotOf(u64 thread_id) {
    return g_wait_slots[thread_id % g_wait_slots.size()];
}

/// A guest thread starts a synchronization wait on `count` handles.
inline void NoteSyncWait(u64 thread_id, s64 timeout_ns, s32 count) {
    WaitSlot& slot = SlotOf(thread_id);
    slot.kind.store(WaitNone, std::memory_order_relaxed);
    slot.thread_id.store(thread_id, std::memory_order_relaxed);
    slot.start_ns.store(WaitClockNs(), std::memory_order_relaxed);
    slot.timeout_ns.store(timeout_ns, std::memory_order_relaxed);
    slot.count.store(static_cast<u32>(count < 0 ? 0 : count), std::memory_order_relaxed);
}

inline void NoteSyncHandle(u64 thread_id, s32 index, u32 handle, const char* kind,
                           const void* object) {
    if (index < 0 || static_cast<size_t>(index) >= MaxWaitHandles) {
        return;
    }
    WaitSlot& slot = SlotOf(thread_id);
    slot.handles[index].store(handle, std::memory_order_relaxed);
    slot.kinds[index].store(kind, std::memory_order_relaxed);
    slot.objects[index].store(object, std::memory_order_relaxed);
}

inline void OpenSyncWait(u64 thread_id) {
    SlotOf(thread_id).kind.store(WaitSync, std::memory_order_relaxed);
}

/// A guest thread sends a service call on a session handle and waits for the reply.
inline void NoteServiceWait(u64 thread_id, u32 handle) {
    WaitSlot& slot = SlotOf(thread_id);
    slot.kind.store(WaitNone, std::memory_order_relaxed);
    slot.thread_id.store(thread_id, std::memory_order_relaxed);
    slot.start_ns.store(WaitClockNs(), std::memory_order_relaxed);
    slot.handles[0].store(handle, std::memory_order_relaxed);
    slot.stage.store(StageSent, std::memory_order_relaxed);
    slot.command.store(0, std::memory_order_relaxed);
    for (auto& word : slot.service) {
        word.store(0, std::memory_order_relaxed);
    }
    slot.kind.store(WaitService, std::memory_order_relaxed);
}

/// The service side, for the calling guest thread's open service call.
inline void NoteServiceStage(u64 thread_id, u32 stage, const char* service, u32 command) {
    WaitSlot& slot = SlotOf(thread_id);
    if (slot.thread_id.load(std::memory_order_relaxed) != thread_id ||
        slot.kind.load(std::memory_order_relaxed) != WaitService) {
        return;
    }
    if (service != nullptr) {
        std::array<u64, 4> words{};
        char text[32]{};
        std::strncpy(text, service, sizeof(text) - 1);
        std::memcpy(words.data(), text, sizeof(text));
        for (size_t index = 0; index < words.size(); ++index) {
            slot.service[index].store(words[index], std::memory_order_relaxed);
        }
        slot.command.store(command, std::memory_order_relaxed);
    }
    slot.stage.store(stage, std::memory_order_relaxed);
}

inline void EndWait(u64 thread_id) {
    WaitSlot& slot = SlotOf(thread_id);
    if (slot.thread_id.load(std::memory_order_relaxed) == thread_id) {
        slot.kind.store(WaitNone, std::memory_order_relaxed);
    }
}

/// The last signal of each event, by the event's address (a later event at the same address or
/// another event in the same slot replaces it).
struct SignalSlot {
    std::atomic<const void*> object{};
    std::atomic<u64> time_ns{};
    std::atomic<u32> host_thread{};
    /// 1 when the signal found the event already signalled (nobody had cleared it).
    std::atomic<u32> already{};
};
inline std::array<SignalSlot, 1024> g_signal_slots{};

inline SignalSlot& SignalSlotOf(const void* object) {
    const u64 key = static_cast<u64>(reinterpret_cast<uintptr_t>(object)) >> 4;
    return g_signal_slots[(key * 0x9E3779B97F4A7C15ULL) >> 54];
}

inline void NoteSignal(const void* object, bool already) {
    SignalSlot& slot = SignalSlotOf(object);
    slot.object.store(object, std::memory_order_relaxed);
    slot.time_ns.store(WaitClockNs(), std::memory_order_relaxed);
    slot.host_thread.store(HostThreadId(), std::memory_order_relaxed);
    slot.already.store(already ? 1 : 0, std::memory_order_relaxed);
}

} // namespace Common::HangReport
