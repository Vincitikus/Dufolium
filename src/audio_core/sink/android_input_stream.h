// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <memory>

#include "common/common_types.h"

namespace Core {
class System;
}

namespace AudioCore::Sink {

class SinkStream;

/**
 * Whether the app holds Android's permission to record audio. With request set and the
 * permission not held, the user is asked once per run; the call returns at once either way and a
 * later call reads the answer.
 */
[[nodiscard]] bool AndroidMicrophonePermission(bool request);

/**
 * A capture stream on the device's audio input (48 kHz, 16-bit), or null when the platform
 * refuses it. Only to be called with the permission held.
 */
[[nodiscard]] std::unique_ptr<SinkStream> OpenAndroidInputStream(Core::System& system,
                                                                 u32 system_channels);

} // namespace AudioCore::Sink
