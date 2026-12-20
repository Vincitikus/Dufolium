// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>

#include <dlfcn.h>
#include <jni.h>
#include <fmt/format.h>

#include "audio_core/common/common.h"
#include "audio_core/sink/android_input_stream.h"
#include "audio_core/sink/sink_stream.h"
#include "common/android/id_cache.h"
#include "common/logging.h"
#include "core/core.h"
#include "core/core_timing.h"

namespace AudioCore::Sink {
namespace {

// The platform's audio library (Android 8.0 and later), reached by name at run time so that the
// app still loads on older systems, where capture stays silent.
struct AAudioStream;
struct AAudioStreamBuilder;
using DataCallback = int32_t (*)(AAudioStream*, void*, void*, int32_t);
using ErrorCallback = void (*)(AAudioStream*, void*, int32_t);

constexpr int32_t Ok = 0;
constexpr int32_t DirectionInput = 1;
constexpr int32_t FormatPcmI16 = 1;
constexpr int32_t CallbackContinue = 0;

struct AAudio {
    int32_t (*create_builder)(AAudioStreamBuilder**){};
    int32_t (*builder_delete)(AAudioStreamBuilder*){};
    int32_t (*builder_open)(AAudioStreamBuilder*, AAudioStream**){};
    void (*set_direction)(AAudioStreamBuilder*, int32_t){};
    void (*set_sample_rate)(AAudioStreamBuilder*, int32_t){};
    void (*set_channel_count)(AAudioStreamBuilder*, int32_t){};
    void (*set_format)(AAudioStreamBuilder*, int32_t){};
    void (*set_data_callback)(AAudioStreamBuilder*, DataCallback, void*){};
    void (*set_error_callback)(AAudioStreamBuilder*, ErrorCallback, void*){};
    int32_t (*get_sample_rate)(AAudioStream*){};
    int32_t (*get_channel_count)(AAudioStream*){};
    int32_t (*get_format)(AAudioStream*){};
    int32_t (*request_start)(AAudioStream*){};
    int32_t (*request_stop)(AAudioStream*){};
    int32_t (*close)(AAudioStream*){};
    // Meter reads only (optional: a missing call leaves the stream usable, the line says n/a).
    int32_t (*get_state)(AAudioStream*){};
    int32_t (*get_xrun_count)(AAudioStream*){};
    int64_t (*get_frames_read)(AAudioStream*){};
    bool loaded{};
};

template <typename T>
bool Load(void* library, const char* name, T& out) {
    out = reinterpret_cast<T>(dlsym(library, name));
    return out != nullptr;
}

const AAudio& Library() {
    static const AAudio library = [] {
        AAudio api{};
        void* const handle = dlopen("libaaudio.so", RTLD_NOW);
        if (handle == nullptr) {
            LOG_WARNING(Audio_Sink, "Microphone capture: the platform has no audio input library");
            return api;
        }
        api.loaded = Load(handle, "AAudio_createStreamBuilder", api.create_builder) &&
                     Load(handle, "AAudioStreamBuilder_delete", api.builder_delete) &&
                     Load(handle, "AAudioStreamBuilder_openStream", api.builder_open) &&
                     Load(handle, "AAudioStreamBuilder_setDirection", api.set_direction) &&
                     Load(handle, "AAudioStreamBuilder_setSampleRate", api.set_sample_rate) &&
                     Load(handle, "AAudioStreamBuilder_setChannelCount", api.set_channel_count) &&
                     Load(handle, "AAudioStreamBuilder_setFormat", api.set_format) &&
                     Load(handle, "AAudioStreamBuilder_setDataCallback", api.set_data_callback) &&
                     Load(handle, "AAudioStreamBuilder_setErrorCallback",
                          api.set_error_callback) &&
                     Load(handle, "AAudioStream_getSampleRate", api.get_sample_rate) &&
                     Load(handle, "AAudioStream_getChannelCount", api.get_channel_count) &&
                     Load(handle, "AAudioStream_getFormat", api.get_format) &&
                     Load(handle, "AAudioStream_requestStart", api.request_start) &&
                     Load(handle, "AAudioStream_requestStop", api.request_stop) &&
                     Load(handle, "AAudioStream_close", api.close);
        if (!api.loaded) {
            LOG_WARNING(Audio_Sink, "Microphone capture: the audio input library lacks a call");
        }
        Load(handle, "AAudioStream_getState", api.get_state);
        Load(handle, "AAudioStream_getXRunCount", api.get_xrun_count);
        Load(handle, "AAudioStream_getFramesRead", api.get_frames_read);
        return api;
    }();
    return library;
}

class AndroidInputStream final : public SinkStream {
public:
    AndroidInputStream(Core::System& system_, u32 system_channels_)
        : SinkStream{system_, StreamType::In},
          silence_event{Core::Timing::CreateEvent(
              "LostInputSilence", [this](s64, std::chrono::nanoseconds) {
                  ProcessAudioIn(std::span<const s16>{silence}.first(
                                     std::size_t{TargetSampleCount} * device_channels),
                                 TargetSampleCount);
                  return std::optional<std::chrono::nanoseconds>{};
              })} {
        system_channels = system_channels_;
        device_channels = 1;
        const AAudio& api = Library();
        if (!api.loaded) {
            return;
        }
        AAudioStreamBuilder* builder{};
        if (api.create_builder(&builder) != Ok || builder == nullptr) {
            LOG_WARNING(Audio_Sink, "Microphone capture: no stream builder");
            return;
        }
        api.set_direction(builder, DirectionInput);
        api.set_sample_rate(builder, static_cast<int32_t>(TargetSampleRate));
        api.set_channel_count(builder, 1);
        api.set_format(builder, FormatPcmI16);
        api.set_data_callback(builder, &AndroidInputStream::OnData, this);
        api.set_error_callback(builder, &AndroidInputStream::OnError, this);
        const int32_t result = api.builder_open(builder, &stream);
        api.builder_delete(builder);
        if (result != Ok || stream == nullptr) {
            LOG_WARNING(Audio_Sink, "Microphone capture: the device input did not open ({})",
                        result);
            stream = nullptr;
            return;
        }
        const int32_t rate = api.get_sample_rate(stream);
        const int32_t channels = api.get_channel_count(stream);
        const int32_t format = api.get_format(stream);
        if (rate != static_cast<int32_t>(TargetSampleRate) || format != FormatPcmI16 ||
            channels < 1 || channels > 2) {
            LOG_WARNING(Audio_Sink,
                        "Microphone capture: the device input opened as {} Hz, {} channels, "
                        "format {}; not used",
                        rate, channels, format);
            api.close(stream);
            stream = nullptr;
            return;
        }
        device_channels = static_cast<u32>(channels);
        LOG_INFO(Audio_Sink, "Microphone capture: device input open, {} Hz, {} channels", rate,
                 channels);
    }

    ~AndroidInputStream() override {
        if (stream != nullptr) {
            Stop();
            Library().close(stream);
        }
    }

    bool IsReady() const override {
        return stream != nullptr && !failed;
    }

    /// The platform stream's own state (AAUDIO_STREAM_STATE_*), its overrun count and the frames
    /// it has handed to our callback, next to our flags: tells a started stream that never calls
    /// back from one the platform stopped, disconnected or never started.
    std::string InputHostState() const override {
        const AAudio& api = Library();
        if (stream == nullptr) {
            return "device (not open)";
        }
        static constexpr std::array<const char*, 14> StateNames{
            "uninitialized", "unknown", "open",    "starting", "started",
            "pausing",       "paused",  "flushing", "flushed", "stopping",
            "stopped",       "closing", "closed",  "disconnected"};
        const int32_t state = api.get_state ? api.get_state(stream) : -1;
        const char* const state_name =
            state >= 0 && static_cast<std::size_t>(state) < StateNames.size() ? StateNames[state]
                                                                             : "n/a";
        const int32_t xruns = api.get_xrun_count ? api.get_xrun_count(stream) : -1;
        const int64_t frames_read = api.get_frames_read ? api.get_frames_read(stream) : -1;
        return fmt::format("device aaudio {} ({}), xruns {}, platform frames {}, lost {}, "
                           "start failed {}",
                           state_name, state, xruns, frames_read, lost.load(), failed.load());
    }

    void Start(bool = false) override {
        std::scoped_lock lock{state_mutex};
        if (!IsReady() || !paused) {
            return;
        }
        if (lost) {
            system.CoreTiming().ScheduleLoopingEvent(BlockTime, BlockTime, silence_event);
            paused = false;
            return;
        }
        if (const int32_t result = Library().request_start(stream); result != Ok) {
            failed = true;
            LOG_WARNING(Audio_Sink, "Microphone capture: the device input did not start ({})",
                        result);
            return;
        }
        paused = false;
    }

    void Stop() override {
        std::scoped_lock lock{state_mutex};
        if (stream == nullptr || paused) {
            return;
        }
        SignalPause();
        if (lost) {
            system.CoreTiming().UnscheduleEvent(silence_event);
            return;
        }
        if (const int32_t result = Library().request_stop(stream); result != Ok) {
            failed = true;
            LOG_WARNING(Audio_Sink, "Microphone capture: the device input did not stop ({})",
                        result);
        }
    }

private:
    static int32_t OnData(AAudioStream*, void* user, void* data, int32_t frames) {
        auto* const self = static_cast<AndroidInputStream*>(user);
        if (frames > 0 && data != nullptr && !self->paused && !self->lost) {
            const auto count = static_cast<std::size_t>(frames);
            self->ProcessAudioIn({static_cast<const s16*>(data), count * self->device_channels},
                                 count);
        } else if (frames > 0) {
            self->MeterInputSkipped(static_cast<std::size_t>(frames));
        }
        return CallbackContinue;
    }

    static void OnError(AAudioStream*, void* user, int32_t error) {
        // The input went away (its device was unplugged or taken) and sends no more blocks:
        // from here the guest captures silence, in the same 5 ms blocks as a stream that never
        // had a device.
        auto* const self = static_cast<AndroidInputStream*>(user);
        std::scoped_lock lock{self->state_mutex};
        if (self->lost.exchange(true)) {
            return;
        }
        LOG_WARNING(Audio_Sink,
                    "Microphone capture: the device input was lost ({}), capturing silence",
                    error);
        if (!self->paused) {
            self->system.CoreTiming().ScheduleLoopingEvent(BlockTime, BlockTime,
                                                           self->silence_event);
        }
    }

    static constexpr auto BlockTime =
        std::chrono::nanoseconds{std::chrono::seconds{TargetSampleCount}} / TargetSampleRate;

    AAudioStream* stream{};
    std::atomic<bool> lost{};
    std::mutex state_mutex;
    std::array<s16, TargetSampleCount * 2> silence{};
    std::shared_ptr<Core::Timing::EventType> silence_event;
};

} // namespace

bool AndroidMicrophonePermission(bool request) {
    return Common::Android::RunJNIOnFiber<bool>([request](JNIEnv* env) {
        const jclass native_library = Common::Android::GetNativeLibraryClass();
        const jmethodID method =
            env->GetStaticMethodID(native_library, "microphonePermission", "(Z)Z");
        if (method == nullptr) {
            env->ExceptionClear();
            return false;
        }
        const bool granted = env->CallStaticBooleanMethod(
                                 native_library, method, static_cast<jboolean>(request)) == JNI_TRUE;
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return false;
        }
        return granted;
    });
}

std::unique_ptr<SinkStream> OpenAndroidInputStream(Core::System& system, u32 system_channels) {
    auto stream = std::make_unique<AndroidInputStream>(system, system_channels);
    if (!stream->IsReady()) {
        return nullptr;
    }
    return stream;
}

} // namespace AudioCore::Sink
