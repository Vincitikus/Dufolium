// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdint>
#include <thread>

#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace Common {

/// A recursive mutex that spins briefly before sleeping. The GPU caches' locks are taken tens of
/// thousands of times a second by the GPU thread, the fencing thread and CPU write traps, and
/// held for microseconds: std::recursive_mutex put a waiting thread to sleep at once, and its
/// wake-up took longer than the critical section (title 1's GPU thread spent ~8% asleep there).
class SpinRecursiveMutex {
public:
    void lock() {
        const std::thread::id self = std::this_thread::get_id();
        if (owner.load(std::memory_order_relaxed) == self) {
            ++depth;
            return;
        }
        std::uint32_t expected = 0;
        if (!state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
            LockContended();
        }
        owner.store(self, std::memory_order_relaxed);
        depth = 1;
    }

    bool try_lock() {
        const std::thread::id self = std::this_thread::get_id();
        if (owner.load(std::memory_order_relaxed) == self) {
            ++depth;
            return true;
        }
        std::uint32_t expected = 0;
        if (!state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
            return false;
        }
        owner.store(self, std::memory_order_relaxed);
        depth = 1;
        return true;
    }

    void unlock() {
        if (--depth != 0) {
            return;
        }
        owner.store(std::thread::id{}, std::memory_order_relaxed);
        if (state.exchange(0, std::memory_order_release) == 2) {
            Wake();
        }
    }

private:
    // About 10 microseconds of spinning before sleeping.
    static constexpr int SpinCount = 1024;

    static void Pause() {
        asm volatile("yield");
    }

    static std::uint64_t CounterNow() {
        std::uint64_t value;
        asm volatile("mrs %0, cntvct_el0" : "=r"(value));
        return value;
    }
    static std::uint64_t CounterFrequency() {
        std::uint64_t value;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(value));
        return value;
    }

    bool TryAcquireSpinning() {
        if (state.load(std::memory_order_relaxed) != 0) {
            return false;
        }
        std::uint32_t expected = 0;
        return state.compare_exchange_weak(expected, 1, std::memory_order_acquire,
                                           std::memory_order_relaxed);
    }

    void LockContended() {
        // Spin by time: an AArch64 yield is close to free, so 1024 of them lasted ~2 us on the
        // Snapdragon 8 Elite (not the ~10 us a count tuned on x86 pause gives), and waiters
        // slept through critical sections of a few microseconds.
        static const std::uint64_t spin_ticks = CounterFrequency() / 20000; // 50 us
        const std::uint64_t deadline = CounterNow() + spin_ticks;
        do {
            for (int spin = 0; spin < 64; ++spin) {
                Pause();
                if (TryAcquireSpinning()) {
                    return;
                }
            }
        } while (CounterNow() < deadline);
        // 2: held with (possible) sleepers; taken this way it stays marked, so its unlock wakes
        // the next sleeper.
        while (state.exchange(2, std::memory_order_acquire) != 0) {
            Wait();
        }
    }

    // A direct futex where there is one: libc++'s atomic wait on Android polls with sched_yield
    // and clock_gettime before it sleeps, which showed up as scheduler time in both the GPU back
    // thread and the guest cores.
    void Wait() {
        syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(&state), FUTEX_WAIT_PRIVATE, 2,
                nullptr, nullptr, 0);
    }

    void Wake() {
        syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(&state), FUTEX_WAKE_PRIVATE, 1,
                nullptr, nullptr, 0);
    }

    static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(std::uint32_t));
    std::atomic<std::uint32_t> state{0}; ///< 0 free, 1 held, 2 held with sleepers
    std::atomic<std::thread::id> owner{};
    std::uint32_t depth{}; ///< Recursion depth, touched only by the owner
};

} // namespace Common
