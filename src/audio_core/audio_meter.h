// SPDX-FileCopyrightText: Copyright 2026 Dufolium Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>

#include "common/logging.h"

namespace AudioCore {

/// DUFOLIUM_AUDIO_METER=1 (log only): every 5 s, lines for the game's voices (playing, started,
/// dropped), the render loop (cycles, render time, waits for the output) and each output stream
/// (frames queued and played against the host clock, underruns, queue depth). Tells a game that
/// starts voices early from audio that is rendered or played late, on a device nobody listens to.
[[nodiscard]] inline bool AudioMeterEnabled() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_AUDIO_METER");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(Audio, "Audio meter (DUFOLIUM_AUDIO_METER): {}", enabled ? "on" : "off");
        return enabled;
    }();
    return on;
}

} // namespace AudioCore
