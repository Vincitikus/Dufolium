// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>

#include "common/common_types.h"

/// A pause (the menu, or the app going to the background, which pauses the game) asks the
/// threads that save the learned tables every minute to save now: the app may be closed from the
/// recents list without an exit. Only a counter: the savers poll it on their own threads.
namespace Common::TableFlush {

inline std::atomic<u32> g_requests{0};

inline void Request() noexcept {
    g_requests.fetch_add(1, std::memory_order_relaxed);
}

[[nodiscard]] inline u32 Requests() noexcept {
    return g_requests.load(std::memory_order_relaxed);
}

} // namespace Common::TableFlush
