// SPDX-FileCopyrightText: Copyright 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>

#include "common/logging.h"

namespace VideoCommon {

/// DUFOLIUM_PERF_DRAW_KEEP=1: less buffer cache work per
/// draw. A binding slot touches its buffer in the LRU once a frame, FindBuffer remembers recent
/// results by page until a buffer is deleted, and storage ranges found in one segment are
/// remembered until a GPU map changes. Read once; logs at first use when on.
[[nodiscard]] inline bool DrawKeep() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_DRAW_KEEP");
        const bool enabled = value != nullptr && value[0] == '1';
        if (enabled) {
            LOG_INFO(HW_GPU, "DUFOLIUM_PERF_DRAW_KEEP: buffer touches once a frame, remembered "
                             "buffer lookups and single-segment storage ranges");
        }
        return enabled;
    }();
    return on;
}

} // namespace VideoCommon
