// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/thread_cpu_clock.h"

#include <pthread.h>
#include <time.h>

namespace Common {
namespace {

std::optional<u64> ReadNativeClock(std::intptr_t native_clock) {
    timespec time{};
    if (clock_gettime(static_cast<clockid_t>(native_clock), &time) != 0) {
        return std::nullopt;
    }
    return static_cast<u64>(time.tv_sec) * 1'000'000'000 + static_cast<u64>(time.tv_nsec);
}

} // namespace

std::optional<u64> CurrentThreadCpuTimeNs() {
    return ReadNativeClock(CLOCK_THREAD_CPUTIME_ID);
}

ThreadCpuClock::ThreadCpuClock(bool enabled) {
    if (!enabled) {
        return;
    }
    clockid_t clock{};
    if (pthread_getcpuclockid(pthread_self(), &clock) == 0) {
        native_clock = clock;
        available = true;
    }
}

ThreadCpuClock::~ThreadCpuClock() {
}

std::optional<u64> ThreadCpuClock::Read() const {
    return available ? ReadNativeClock(native_clock) : std::nullopt;
}

} // namespace Common
