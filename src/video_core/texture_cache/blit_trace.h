// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

namespace VideoCommon {

/// Set around one caller's blit (network upscale replacement) so GetBlitImages logs why it
/// refuses it. Log only.
inline thread_local bool g_trace_blit = false;

} // namespace VideoCommon
