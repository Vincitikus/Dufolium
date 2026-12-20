// SPDX-FileCopyrightText: Copyright 2026 Dufolium Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include "common/logging.h"

/// Logs "Title-keyed path engaged: <tag>" at Info the first time this line runs in a process,
/// so a title-keyed gate that matched is visible in every log. Place it inside the branch that is
/// already taken when the gate is true: the false path gains nothing, the true path one relaxed
/// load. The tag is a neutral feature name (no game names or ids).
#define DUFOLIUM_TITLE_PATH_ENGAGED(tag)                                                       \
    do {                                                                                       \
        static std::atomic_bool dufolium_title_path_logged_{false};                            \
        if (!dufolium_title_path_logged_.load(std::memory_order_relaxed) &&                    \
            !dufolium_title_path_logged_.exchange(true, std::memory_order_relaxed)) {          \
            LOG_INFO(Common, "Title-keyed path engaged: {}", tag);                             \
        }                                                                                      \
    } while (0)
