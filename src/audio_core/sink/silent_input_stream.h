// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <optional>

#include "audio_core/common/common.h"
#ifdef __ANDROID__
#include "audio_core/sink/android_input_stream.h"
#endif
#include "audio_core/sink/sink_stream.h"
#include "common/logging.h"
#include "common/profile_dir.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/core_timing.h"

namespace AudioCore::Sink {

/**
 * Whether a guest capture stream may open the host's recording device. Android's recording
 * needs a permission the app does not hold, and asking the host library for the device without
 * it never returns: there the guest captures silence (SilentInputStream).
 */
[[nodiscard]] inline bool HostCaptureAllowed() {
#ifdef __ANDROID__
    return false;
#else
    return true;
#endif
}

/**
 * Guest capture stream that hears silence, used when the host microphone cannot be opened or
 * started. Console hardware always has a microphone, so games do not handle a failed capture
 * open. Silence arrives in blocks at the guest sample rate, like a host callback would deliver it.
 */
class SilentInputStream final : public SinkStream {
public:
    SilentInputStream(Core::System& system_, u32 system_channels_)
        : SinkStream{system_, StreamType::In},
          tick_event{
              Core::Timing::CreateEvent("SilentInputTick", [this](s64, std::chrono::nanoseconds) {
                  ProcessAudioIn(silence, TargetSampleCount);
                  return std::optional<std::chrono::nanoseconds>{};
              })} {
        system_channels = system_channels_;
    }

    ~SilentInputStream() override {
        Stop();
    }

    bool IsReady() const override {
        return !failed;
    }

    std::string InputHostState() const override {
        return "silent";
    }

    void Start(bool = false) override {
        if (!IsReady() || !paused) {
            return;
        }
        paused = false;
        system.CoreTiming().ScheduleLoopingEvent(BlockTime, BlockTime, tick_event);
    }

    void Stop() override {
        if (paused) {
            return;
        }
        system.CoreTiming().UnscheduleEvent(tick_event);
        SignalPause();
    }

private:
    static constexpr auto BlockTime =
        std::chrono::nanoseconds{std::chrono::seconds{TargetSampleCount}} / TargetSampleRate;
    static_assert(BlockTime == std::chrono::milliseconds{5});

    std::array<s16, TargetSampleCount * 2> silence{};
    std::shared_ptr<Core::Timing::EventType> tick_event;
};

/**
 * Whether the platform has an audio input of its own, apart from the host library's recording
 * device, that guest capture may use (Android). DUFOLIUM_MIC_CAPTURE=0 turns it off: capture is
 * then silent wherever the host library's device may not be opened.
 */
[[nodiscard]] inline bool DeviceInputEnabled() {
#ifdef __ANDROID__
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_MIC_CAPTURE");
        const bool off = value != nullptr && value[0] == '0';
        LOG_INFO(Audio_Sink, "Microphone capture from the device input: {} (DUFOLIUM_MIC_CAPTURE)",
                 off ? "off (DUFOLIUM_MIC_CAPTURE=0), silence" : "on (default), once permitted");
        return !off;
    }();
    return enabled;
#else
    return false;
#endif
}

/// Whether the device input can be opened now: capture is not switched off, the Microphone
/// setting is on and recording is permitted. Asks nobody and waits for nothing.
[[nodiscard]] inline bool DeviceInputPermitted() {
#ifdef __ANDROID__
    return DeviceInputEnabled() && Settings::values.microphone_enabled.GetValue() &&
           AndroidMicrophonePermission(false);
#else
    return false;
#endif
}

/**
 * The stream a guest captures from when the host library's recording device is not used. With
 * device_input set, the platform's own input if it is enabled, the Microphone setting is on,
 * recording is permitted and it opens. In every other case, silence; nobody is asked here. A
 * title that opens a capture stream while the setting is off or recording is not permitted is
 * added to the device's microphone list (Common::Profiles::NoteMicTitle), so that its next launch
 * asks. out_device_input tells which of the two was made.
 */
[[nodiscard]] inline std::unique_ptr<SinkStream> MakeOwnedInputStream(Core::System& system,
                                                                      u32 system_channels,
                                                                      bool device_input,
                                                                      bool& out_device_input) {
    out_device_input = false;
#ifdef __ANDROID__
    if (DeviceInputEnabled()) {
        const bool permitted = DeviceInputPermitted();
        if (!permitted) {
            Common::Profiles::NoteMicTitle(system.GetApplicationProcessProgramID());
        }
        if (device_input) {
            if (permitted) {
                if (auto stream = OpenAndroidInputStream(system, system_channels)) {
                    out_device_input = true;
                    return stream;
                }
            } else {
                LOG_INFO(Audio_Sink,
                         "Microphone capture: the Microphone setting is {} and recording is {}, "
                         "capturing silence",
                         Settings::values.microphone_enabled.GetValue() ? "on" : "off",
                         AndroidMicrophonePermission(false) ? "permitted" : "not permitted");
            }
        }
    }
#else
    static_cast<void>(device_input);
#endif
    return std::make_unique<SilentInputStream>(system, system_channels);
}

} // namespace AudioCore::Sink
