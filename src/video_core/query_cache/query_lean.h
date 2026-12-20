// SPDX-FileCopyrightText: Copyright 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>

#include "common/logging.h"

namespace VideoCommon {

/// DUFOLIUM_PERF_QUERY_LEAN=1:
/// cheaper occlusion report bookkeeping. Query ids are freed a batch per streamer and reused a
/// batch per lock, report lookups skip pages that never held one, and the fencing thread is
/// woken only when it waits, with operation and flush lists kept for reuse. Read once.
[[nodiscard]] inline bool QueryLean() {
    static const bool lean = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_QUERY_LEAN");
        const bool on = value != nullptr && value[0] == '1';
        if (on) {
            LOG_INFO(HW_GPU, "DUFOLIUM_PERF_QUERY_LEAN: batched query frees and reuse, page-"
                             "filtered report lookups, fencing thread woken only when waiting");
        }
        return on;
    }();
    return lean;
}

} // namespace VideoCommon
