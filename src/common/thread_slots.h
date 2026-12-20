// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace Common {

/// Per-thread copies of T kept in N slots claimed by thread pointer, for hot per-thread caches:
/// a thread_local in this dlopen'd library is reached through a TLS descriptor call, the thread
/// pointer is a register read. Get() returns the calling thread's slot, claiming a free one the
/// first time, or nullptr once all N are taken by other threads (the caller then falls back to
/// its thread_local). A slot is never released: a later thread given a dead thread's pointer
/// takes its slot over, so T must only hold data its user validates (a cache keyed by serials).
template <typename T, size_t N>
class ThreadSlots {
public:
    [[nodiscard]] T* Get() noexcept {
        const uintptr_t self = reinterpret_cast<uintptr_t>(__builtin_thread_pointer());
        for (size_t index = 0; index < N; ++index) {
            const uintptr_t owner = owners[index].load(std::memory_order_acquire);
            if (owner == self) {
                return &values[index];
            }
            if (owner == 0) {
                uintptr_t expected = 0;
                if (owners[index].compare_exchange_strong(expected, self,
                                                          std::memory_order_acq_rel)) {
                    return &values[index];
                }
                if (expected == self) {
                    return &values[index];
                }
            }
        }
        return nullptr;
    }

private:
    std::array<std::atomic<uintptr_t>, N> owners{};
    std::array<T, N> values{};
};

} // namespace Common
