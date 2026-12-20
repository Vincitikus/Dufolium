// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "audio_core/audio_core.h"
#include "audio_core/sink/sink_details.h"
#include "common/settings.h"
#include "core/core.h"

namespace AudioCore {

AudioCore::AudioCore(Core::System& system) {
    audio_manager.emplace();
    CreateSinks();
    // Must be created after the sinks
    adsp.emplace(system, *output_sink);
}

AudioCore ::~AudioCore() {
    Shutdown();
}

void AudioCore::CreateSinks() {
    const auto& sink_id{Settings::values.sink_id};
    const auto& audio_output_device_id{Settings::values.audio_output_device_id};
    const auto& audio_input_device_id{Settings::values.audio_input_device_id};

    output_sink = Sink::CreateSinkFromID(sink_id.GetValue(), audio_output_device_id.GetValue());
    auto input_id = sink_id.GetValue();
#if defined(__ANDROID__) && defined(HAVE_CUBEB)
    // The app never asks for the microphone permission, and an SDL3 capture device opened
    // without it can wait for the permission forever (Auto picks SDL3 when cubeb reports a high
    // output latency). Cubeb fails to open instead, and the session falls back to silence.
    if (input_id != Settings::AudioEngine::Null) {
        input_id = Settings::AudioEngine::Cubeb;
    }
#endif
    input_sink = Sink::CreateSinkFromID(input_id, audio_input_device_id.GetValue());
    input_sink->SetDeviceVolume(Settings::values.microphone_volume.GetValue() / 100.0f);
}

void AudioCore::Shutdown() {
    audio_manager->Shutdown();
}

AudioManager& AudioCore::GetAudioManager() {
    return *audio_manager;
}

Sink::Sink& AudioCore::GetOutputSink() {
    return *output_sink;
}

Sink::Sink& AudioCore::GetInputSink() {
    return *input_sink;
}

ADSP::ADSP& AudioCore::ADSP() {
    return *adsp;
}

} // namespace AudioCore
