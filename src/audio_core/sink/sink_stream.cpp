// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <span>
#include <vector>

#include <fmt/format.h>

#include "audio_core/audio_core.h"
#include "audio_core/audio_meter.h"
#include "audio_core/common/common.h"
#include "audio_core/sink/input_processing.h"
#include "audio_core/sink/sink_stream.h"
#include "common/common_types.h"
#include "common/fixed_point.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/core_timing.h"

namespace AudioCore::Sink {

namespace {
u32 SamplePeak(std::span<const s16> samples) {
    u32 peak{};
    for (const s16 sample : samples) {
        peak = (std::max)(peak, static_cast<u32>(std::abs(static_cast<s32>(sample))));
    }
    return peak;
}

void RaisePeak(std::atomic<u32>& peak, u32 value) {
    u32 previous = peak.load(std::memory_order_relaxed);
    while (previous < value &&
           !peak.compare_exchange_weak(previous, value, std::memory_order_relaxed)) {
    }
}
} // namespace

void SinkStream::AppendBuffer(SinkBuffer& buffer, std::span<s16> samples) {
    if (type == StreamType::In)
        return;

    constexpr s32 min = (std::numeric_limits<s16>::min)();
    constexpr s32 max = (std::numeric_limits<s16>::max)();

    auto dufolium_volume = Settings::Volume();
    if (dufolium_volume > 1.0f)
        dufolium_volume = 0.6f + 20.0f * std::log10(dufolium_volume);
    auto const volume = system_volume * device_volume * dufolium_volume;
    std::size_t pushed{};
    const auto device_samples = samples.size() / system_channels * device_channels;

    if (system_channels > device_channels) {
        static constexpr std::array<f32, 4> tcoeff{1.0f, 0.596f, 0.354f, 0.707f};
        for (u32 r_offs = 0, w_offs = 0; r_offs < samples.size(); r_offs += system_channels, w_offs += device_channels) {
            std::array<f32, 6> ccoeff{0.f};
            for (u32 i = 0; i < system_channels; ++i)
                ccoeff[i] = f32(samples[r_offs + i]);

            std::array<f32, 6> rcoeff{
                ccoeff[u32(Channels::FrontLeft)],
                ccoeff[u32(Channels::BackLeft)],
                ccoeff[u32(Channels::Center)],
                ccoeff[u32(Channels::LFE)],
                ccoeff[u32(Channels::BackRight)],
                ccoeff[u32(Channels::FrontRight)],
            };

            const f32 left  = rcoeff[0] * tcoeff[0] + rcoeff[2] * tcoeff[1] + rcoeff[3] * tcoeff[2] + rcoeff[1] * tcoeff[3];
            const f32 right = rcoeff[5] * tcoeff[0] + rcoeff[2] * tcoeff[1] + rcoeff[3] * tcoeff[2] + rcoeff[4] * tcoeff[3];

            samples[w_offs + 0] = s16(std::clamp(s32(left * volume),  min, max));
            samples[w_offs + 1] = s16(std::clamp(s32(right * volume), min, max));
        }

        pushed = samples_buffer.Push(samples.subspan(0, device_samples));
    } else if (system_channels < device_channels) {
        std::vector<s16> new_samples(samples.size() / system_channels * device_channels);
        for (u32 r_offs = 0, w_offs = 0; r_offs < samples.size(); r_offs += system_channels, w_offs += device_channels)
            for (u32 channel = 0; channel < system_channels; ++channel)
                new_samples[w_offs + channel] = s16(std::clamp(s32(f32(samples[r_offs + channel]) * volume), min, max));

        pushed = samples_buffer.Push(new_samples);
    } else {
        if (volume != 1.0f) {
            for (u32 i = 0; i < samples.size(); ++i)
                samples[i] = s16(std::clamp(s32(f32(samples[i]) * volume), min, max));
        }

        pushed = samples_buffer.Push(samples);
    }

    if (type == StreamType::Sysmix) {
        ASSERT(pushed == device_samples);
    }
    ++queued_buffers;
    if (AudioMeterEnabled()) {
        meter.queued_frames.fetch_add(buffer.frames, std::memory_order_relaxed);
        meter.queued_buffers.fetch_add(1, std::memory_order_relaxed);
        const u32 depth = queued_buffers.load();
        if (depth > meter.depth_max.load(std::memory_order_relaxed)) {
            meter.depth_max.store(depth, std::memory_order_relaxed);
        }
    }
    if (type == StreamType::Sysmix) {
        const bool queued = queue.TryEmplace(buffer);
        ASSERT(queued);
    } else {
        queue.EmplaceWait(buffer);
    }
}

bool SinkStream::TryAppendOutputBlock(SinkBuffer& buffer, std::span<s16> samples) {
    if (type != StreamType::Sysmix || !IsReady() || buffer.frames != TargetSampleCount ||
        buffer.frames_played != 0 || buffer.consumed || system_channels != 2 ||
        (device_channels != 2 && device_channels != 6) ||
        samples.size() != TargetSampleCount * system_channels || queued_buffers.load() >= 3) {
        return false;
    }
    AppendBuffer(buffer, samples);
    return true;
}

/// Return a guest-sized capture buffer with gain, channel conversion, and underrun padding.
std::vector<s16> SinkStream::ReleaseBuffer(u64 num_samples) {
    const auto frames = num_samples / system_channels;
    const auto captured = samples_buffer.Pop(frames * device_channels);
    const auto volume{system_volume * device_volume};
    auto converted =
        ConvertInputSamples(captured, num_samples, device_channels, system_channels, volume);
    {
        const u64 got = captured.size() / (std::max)(device_channels, 1u);
        input_meter.read_calls.fetch_add(1, std::memory_order_relaxed);
        input_meter.empty_reads.fetch_add(got == 0 ? 1 : 0, std::memory_order_relaxed);
        input_meter.read_frames.fetch_add(got, std::memory_order_relaxed);
        input_meter.padded_frames.fetch_add(frames > got ? frames - got : 0,
                                            std::memory_order_relaxed);
        RaisePeak(input_meter.read_peak, SamplePeak(converted));
        MeterInputLog();
    }
    return converted;
}

/// Consume fresh input without inventing frames during capture underruns.
std::vector<s16> SinkStream::DrainInputSamples(u64 max_frames) {
    const auto captured = samples_buffer.Pop(max_frames * device_channels);
    const auto frames = captured.size() / device_channels;
    const auto volume = system_volume * device_volume;
    auto converted = ConvertInputSamples(captured, frames * system_channels, device_channels,
                                         system_channels, volume);
    {
        input_meter.read_calls.fetch_add(1, std::memory_order_relaxed);
        input_meter.empty_reads.fetch_add(frames == 0 ? 1 : 0, std::memory_order_relaxed);
        input_meter.read_frames.fetch_add(frames, std::memory_order_relaxed);
        RaisePeak(input_meter.read_peak, SamplePeak(converted));
        MeterInputLog();
    }
    return converted;
}

void SinkStream::MeterInputSkipped(std::size_t frames) {
    input_meter.skipped_frames.fetch_add(frames, std::memory_order_relaxed);
    MeterInputLog();
}

std::string SinkStream::InputMeterSummary() const {
    const InputMeterState& m = input_meter;
    const auto get = [](const auto& value) { return value.load(std::memory_order_relaxed); };
    return fmt::format("device {} frames in {} calls (peak {}), skipped paused/lost {}, preview "
                       "{}, emulation paused {}, into ring {}, ring full {}, reads {} ({} empty) "
                       "took {} (peak {}), padded {}, ring now {}, volume {:.2f}, stream {}, from {}",
                       get(m.device_frames), get(m.device_calls), get(m.device_peak),
                       get(m.skipped_frames), get(m.preview_frames), get(m.paused_frames),
                       get(m.pushed_frames), get(m.ring_full_frames), get(m.read_calls),
                       get(m.empty_reads), get(m.read_frames), get(m.read_peak),
                       get(m.padded_frames), samples_buffer.Size() / (std::max)(device_channels, 1u),
                       system_volume * device_volume, paused ? "paused" : "running",
                       InputHostState());
}

void SinkStream::MeterInputLog() {
    if (!AudioMeterEnabled()) {
        return;
    }
    InputMeterState& m = input_meter;
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    constexpr s64 Window = 2'000'000'000;
    s64 next = m.next_log_ns.load(std::memory_order_relaxed);
    if (next == 0) {
        if (m.next_log_ns.compare_exchange_strong(next, now + Window)) {
            m.since_ns.store(now, std::memory_order_relaxed);
        }
        return;
    }
    if (now < next || !m.next_log_ns.compare_exchange_strong(next, now + Window)) {
        return;
    }
    const s64 since = m.since_ns.exchange(now, std::memory_order_relaxed);
    const u32 channels = (std::max)(device_channels, 1u);
    LOG_INFO(Audio,
             "Audio meter input {}: in {:.3f} s, device delivered {} frames in {} calls (peak {}), "
             "skipped paused/lost {}, preview {}, emulation paused {}, into ring {}, ring full {}; "
             "guest reads {} ({} empty) took {} frames (peak {}), padded {}; ring now {} frames, "
             "volume {:.2f}, stream {}, from {}",
             name, static_cast<double>(now - since) / 1e9,
             m.device_frames.exchange(0, std::memory_order_relaxed),
             m.device_calls.exchange(0, std::memory_order_relaxed),
             m.device_peak.exchange(0, std::memory_order_relaxed),
             m.skipped_frames.exchange(0, std::memory_order_relaxed),
             m.preview_frames.exchange(0, std::memory_order_relaxed),
             m.paused_frames.exchange(0, std::memory_order_relaxed),
             m.pushed_frames.exchange(0, std::memory_order_relaxed),
             m.ring_full_frames.exchange(0, std::memory_order_relaxed),
             m.read_calls.exchange(0, std::memory_order_relaxed),
             m.empty_reads.exchange(0, std::memory_order_relaxed),
             m.read_frames.exchange(0, std::memory_order_relaxed),
             m.read_peak.exchange(0, std::memory_order_relaxed),
             m.padded_frames.exchange(0, std::memory_order_relaxed),
             samples_buffer.Size() / channels, system_volume * device_volume,
             paused ? "paused" : "running", InputHostState());
}

void SinkStream::MeterCallback(std::size_t asked, std::size_t played, bool silent) {
    const auto now = std::chrono::steady_clock::now();
    MeterState& m = meter;
    if (m.since == std::chrono::steady_clock::time_point{}) {
        m.since = now;
        m.last_callback = now;
    }
    m.gap_max_ms = (std::max)(
        m.gap_max_ms, std::chrono::duration<double, std::milli>(now - m.last_callback).count());
    m.last_callback = now;
    ++m.callbacks;
    m.silent_callbacks += silent ? 1 : 0;
    m.asked_frames += asked;
    m.played_frames += played;
    if (!silent && played < asked) {
        ++m.underruns;
        m.repeated_frames += asked - played;
    }
    const double host = std::chrono::duration<double>(now - m.since).count();
    if (host < 5.0) {
        return;
    }
    const u64 queued = m.queued_frames.exchange(0, std::memory_order_relaxed);
    const u64 buffers = m.queued_buffers.exchange(0, std::memory_order_relaxed);
    const u32 depth = m.depth_max.exchange(0, std::memory_order_relaxed);
    LOG_INFO(Audio,
             "Audio meter output {} (type {}): in {:.3f} s of host time, queued {} frames in {} "
             "buffers ({:.3f} s of sound), played {} of {} frames asked ({:.3f} s), {} frames "
             "filled in over {} underruns, queue depth max {} now {}, {} callbacks ({} silent), "
             "longest gap {:.1f} ms",
             name, static_cast<u32>(type), host, queued, buffers,
             static_cast<double>(queued) / TargetSampleRate, m.played_frames, m.asked_frames,
             static_cast<double>(m.played_frames) / TargetSampleRate, m.repeated_frames,
             m.underruns, depth, queued_buffers.load(), m.callbacks, m.silent_callbacks,
             m.gap_max_ms);
    m.since = now;
    m.callbacks = 0;
    m.silent_callbacks = 0;
    m.asked_frames = 0;
    m.played_frames = 0;
    m.repeated_frames = 0;
    m.underruns = 0;
    m.gap_max_ms = 0.0;
}

void SinkStream::ClearQueue() {
    std::scoped_lock lk{release_mutex};

    samples_buffer.Pop();
    SinkBuffer tmp;
    while (queue.TryPop(tmp));

    queued_buffers = 0;
    playing_buffer = {};
    playing_buffer.consumed = true;
}

/// Update a preview peak or queue guest capture; previews also run while emulation is paused.
void SinkStream::ProcessAudioIn(std::span<const s16> input_buffer, std::size_t num_frames) {
    const bool metered = type == StreamType::In;
    if (metered) {
        input_meter.device_calls.fetch_add(1, std::memory_order_relaxed);
        input_meter.device_frames.fetch_add(num_frames, std::memory_order_relaxed);
        RaisePeak(input_meter.device_peak, SamplePeak(input_buffer));
    }
    SCOPE_EXIT {
        if (metered) {
            MeterInputLog();
        }
    };
    if (input_preview) {
        if (metered) {
            input_meter.preview_frames.fetch_add(num_frames, std::memory_order_relaxed);
        }
        const auto peak = InputPeak(input_buffer, input_preview_gain.load());
        auto previous = input_peak.load();
        while (previous < peak && !input_peak.compare_exchange_weak(previous, peak)) {
        }
        return;
    }
    const std::size_t num_channels = GetDeviceChannels();
    const std::size_t frame_size = num_channels;
    const std::size_t frame_size_bytes = frame_size * sizeof(s16);
    size_t frames_written{0};

    // If we're paused or going to shut down, we don't want to consume buffers as coretiming is
    // paused and we'll desync, so just return.
    if (system.IsPaused() || system.IsShuttingDown()) {
        if (metered) {
            input_meter.paused_frames.fetch_add(num_frames, std::memory_order_relaxed);
        }
        return;
    }

    const auto push = [&](const s16* samples, std::size_t frames) {
        const std::size_t pushed = samples_buffer.Push(samples, frames * frame_size);
        if (metered) {
            input_meter.pushed_frames.fetch_add(pushed / frame_size, std::memory_order_relaxed);
            input_meter.ring_full_frames.fetch_add(frames - pushed / frame_size,
                                                   std::memory_order_relaxed);
        }
    };

    while (frames_written < num_frames) {
        // If the playing buffer has been consumed or has no frames, we need a new one
        if (playing_buffer.consumed || playing_buffer.frames == 0) {
            if (!queue.TryPop(playing_buffer)) {
                // If no buffer was available we've underrun, just push the samples and
                // continue.
                push(&input_buffer[frames_written * frame_size], num_frames - frames_written);
                frames_written = num_frames;
                continue;
            }
            // Successfully dequeued a new buffer.
            queued_buffers--;
        }

        // Get the minimum frames available between the currently playing buffer, and the
        // amount we have left to fill
        size_t frames_available{std::min<u64>(playing_buffer.frames - playing_buffer.frames_played, num_frames - frames_written)};

        push(&input_buffer[frames_written * frame_size], frames_available);

        frames_written += frames_available;
        playing_buffer.frames_played += frames_available;

        // If that's all the frames in the current buffer, add its samples and mark it as
        // consumed
        if (playing_buffer.frames_played >= playing_buffer.frames)
            playing_buffer.consumed = true;
    }

    if (frames_written > 0) {
        std::memcpy(&last_frame[0], &input_buffer[(frames_written - 1) * frame_size], frame_size_bytes);
    }

    // update sample counts fuer audio-ins
    {
        std::scoped_lock lk{sample_count_lock};
        last_sample_count_update_time = system.CoreTiming().GetGlobalTimeNs();
        min_played_sample_count = max_played_sample_count;
        max_played_sample_count += frames_written;
    }
}

void SinkStream::ProcessAudioOutAndRender(std::span<s16> output_buffer, std::size_t num_frames) {
    if (num_frames == 0) {
        return;
    }
    const std::size_t num_channels = GetDeviceChannels();
    const std::size_t frame_size = num_channels;
    const std::size_t frame_size_bytes = frame_size * sizeof(s16);
    size_t frames_written{0};
    size_t actual_frames_written{0};

    if (system.IsPaused() || system.IsShuttingDown() ||
        (type == StreamType::Sysmix && !IsReady())) {
        if (system.IsShuttingDown()) {
            std::scoped_lock lk{release_mutex};
            queued_buffers.store(0);
            release_cv.notify_one();
        }
        for (size_t i = 0; i < num_frames; i++)
            std::memset(&output_buffer[i * frame_size], 0, frame_size_bytes);
        if (AudioMeterEnabled()) {
            MeterCallback(num_frames, 0, true);
        }
        return;
    }

    while (frames_written < num_frames) {
        if (playing_buffer.consumed || playing_buffer.frames == 0) {
            std::unique_lock lk{release_mutex};

            if (!queue.TryPop(playing_buffer)) {
                lk.unlock();
                for (size_t i = frames_written; i < num_frames; i++) {
                    if (type == StreamType::Sysmix) {
                        std::memset(&output_buffer[i * frame_size], 0, frame_size_bytes);
                    } else {
                        std::memcpy(&output_buffer[i * frame_size], last_frame.data(), frame_size_bytes);
                    }
                }
                frames_written = num_frames;
                continue;
            }

            --queued_buffers;
            lk.unlock();
            release_cv.notify_one();
        }

        const size_t frames_available = std::min<u64>(playing_buffer.frames - playing_buffer.frames_played, num_frames - frames_written);

        samples_buffer.Pop(&output_buffer[frames_written * frame_size], frames_available * frame_size);

        frames_written += frames_available;
        actual_frames_written += frames_available;
        playing_buffer.frames_played += frames_available;

        if (playing_buffer.frames_played >= playing_buffer.frames)
            playing_buffer.consumed = true;
    }

    std::memcpy(last_frame.data(), &output_buffer[(frames_written - 1) * frame_size], frame_size_bytes);

    if (AudioMeterEnabled()) {
        MeterCallback(num_frames, actual_frames_written, false);
    }

    // DUFOLIUM_AUDIO_LEVEL: log the output peak about every two seconds (is a game audible?).
    if (static const bool meter = std::getenv("DUFOLIUM_AUDIO_LEVEL") != nullptr;
        meter || type == StreamType::Sysmix) {
        for (size_t i = 0; i < num_frames * frame_size; ++i) {
            level_peak = std::max<s32>(level_peak, std::abs(static_cast<s32>(output_buffer[i])));
        }
        level_frames += num_frames;
        if (level_frames >= TargetSampleRate * 2) {
            LOG_INFO(Audio, "Audio output peak over {} frames: {} of 32767", level_frames, level_peak);
            level_frames = 0;
            level_peak = 0;
        }
    }

    {
        std::scoped_lock lk{sample_count_lock};
        last_sample_count_update_time = system.CoreTiming().GetGlobalTimeNs();
        min_played_sample_count = max_played_sample_count;
        max_played_sample_count += actual_frames_written;
    }
}

u64 SinkStream::GetExpectedPlayedSampleCount() {
    std::scoped_lock lk{sample_count_lock};
    auto cur_time{system.CoreTiming().GetGlobalTimeNs()};
    auto time_delta{cur_time - last_sample_count_update_time};
    auto exp_played_sample_count{min_played_sample_count + (TargetSampleRate * time_delta) / std::chrono::seconds{1}};

    // Add 25ms of latency in sample reporting to allow for some leeway in scheduler timings
    return std::min<u64>(exp_played_sample_count, max_played_sample_count) + TargetSampleCount * 5;
}

void SinkStream::WaitFreeSpace(std::stop_token stop_token) {
    std::unique_lock lk{release_mutex};

    auto can_continue = [this]() {
        return paused || queued_buffers < max_queue_size;
    };

    release_cv.wait_for(lk, std::chrono::milliseconds(7), can_continue);

    if (queued_buffers > max_queue_size + 3) {
        release_cv.wait(lk, stop_token, can_continue);
    }
}

void SinkStream::SignalPause() {
    {
        std::scoped_lock lk{release_mutex};
        paused = true;
    }
    release_cv.notify_one();
}

} // namespace AudioCore::Sink
