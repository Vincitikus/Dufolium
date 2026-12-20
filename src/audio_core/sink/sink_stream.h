// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "audio_core/common/common.h"
#include "common/bounded_threadsafe_queue.h"
#include "common/common_types.h"
#include "common/polyfill_thread.h"
#include "common/ring_buffer.h"
#include "common/thread.h"

namespace Core {
class System;
} // namespace Core

namespace AudioCore::Sink {

enum class StreamType {
    Render,
    Out,
    In,
    Sysmix,
};

struct SinkBuffer {
    u64 frames;
    u64 frames_played;
    u64 tag;
    bool consumed;
};

/**
 * Contains a real backend stream for outputting samples to hardware,
 * created only via a Sink (See Sink::AcquireSinkStream).
 *
 * Accepts a SinkBuffer and samples in PCM16 format to be output (see AppendBuffer).
 * Appended buffers act as a FIFO queue, and will be held until played.
 * You should regularly call IsBufferConsumed with the unique SinkBuffer tag to check if the buffer
 * has been consumed.
 *
 * Since these are a FIFO queue, IsBufferConsumed must be checked in the same order buffers were
 * appended, skipping a buffer will result in the queue getting stuck, and all following buffers to
 * never release.
 *
 * If the buffers appear to be stuck, you can stop and re-open an IAudioIn/IAudioOut service (this
 * is what games do), or call ClearQueue to flush all of the buffers without a full restart.
 */
class SinkStream {
public:
    explicit SinkStream(Core::System& system_, StreamType type_) : system{system_}, type{type_} {}
    virtual ~SinkStream() {}

    /**
     * Finalize the sink stream.
     */
    virtual void Finalize() {}

    /**
     * Start the sink stream.
     *
     * @param resume - Set to true if this is resuming the stream a previously-active stream.
     *                 Default false.
     */
    virtual void Start(bool resume = false) {}

    /**
     * Stop the sink stream.
     */
    virtual void Stop() {}

    virtual bool IsReady() const {
        return false;
    }

    void MarkFaulted() {
        failed = true;
    }

    virtual bool TryAppendOutputBlock(SinkBuffer& buffer, std::span<s16> samples);

    /**
     * Check if the stream is paused.
     *
     * @return True if paused, otherwise false.
     */
    bool IsPaused() const {
        return paused;
    }

    /**
     * Get the number of system channels in this stream.
     *
     * @return Number of system channels.
     */
    u32 GetSystemChannels() const {
        return system_channels;
    }

    /**
     * Set the number of channels the system expects.
     *
     * @param channels - New number of system channels.
     */
    void SetSystemChannels(u32 channels) {
        system_channels = channels;
    }

    /**
     * Get the number of channels the hardware supports.
     *
     * @return Number of channels supported.
     */
    u32 GetDeviceChannels() const {
        return device_channels;
    }

    /**
     * Get the system volume.
     *
     * @return The current system volume.
     */
    f32 GetSystemVolume() const {
        return system_volume;
    }

    /**
     * Get the device volume.
     *
     * @return The current device volume.
     */
    f32 GetDeviceVolume() const {
        return device_volume;
    }

    /**
     * Set the system volume.
     *
     * @param volume_ - The new system volume.
     */
    void SetSystemVolume(f32 volume_) {
        system_volume = volume_;
    }

    /**
     * Set the device volume.
     *
     * @param volume_ - The new device volume.
     */
    void SetDeviceVolume(f32 volume_) {
        device_volume = volume_;
    }

    /**
     * Get the number of queued audio buffers.
     *
     * @return The number of queued buffers.
     */
    u32 GetQueueSize() const {
        return queued_buffers.load();
    }

    /**
     * Whether the host still has audio to play: queued buffers or the rest of the one playing.
     * GetQueueSize drops to zero as soon as the last buffer starts, while its frames still play.
     */
    bool HasPendingAudio() const {
        return samples_buffer.Size() != 0;
    }

    /**
     * Set the maximum buffer queue size.
     */
    void SetRingSize(u32 ring_size) {
        max_queue_size = ring_size;
    }

    /**
     * Append a new buffer and its samples to a waiting queue to play.
     *
     * @param buffer  - Audio buffer information to be queued.
     * @param samples - The s16 samples to be queue for playback.
     */
    virtual void AppendBuffer(SinkBuffer& buffer, std::span<s16> samples);

    /**
     * Release a buffer. Audio In only, will fill a buffer with recorded samples.
     *
     * @param num_samples - Maximum number of samples to receive.
     * @return Vector of recorded samples. May have fewer than num_samples.
     */
    virtual std::vector<s16> ReleaseBuffer(u64 num_samples);

    /// Read only captured frames, without padding missing host input with silence.
    std::vector<s16> DrainInputSamples(u64 max_frames);

    /**
     * Empty out the buffer queue.
     */
    void ClearQueue();

    /**
     * Callback for AudioIn.
     *
     * @param input_buffer - Input buffer to be filled with samples.
     * @param num_frames - Number of frames to be filled.
     */
    void ProcessAudioIn(std::span<const s16> input_buffer, std::size_t num_frames);

    // Preview captures never feed guest buffers or depend on emulation timing.
    void EnableInputPreview() {
        input_preview = true;
    }

    void SetInputPreviewGain(float gain) {
        input_preview_gain.store(gain);
    }

    u32 TakeInputPeak() {
        return input_peak.exchange(0);
    }

    /// DUFOLIUM_AUDIO_METER: device input frames the platform delivered but that were not handed
    /// to ProcessAudioIn (stream paused or its device lost).
    void MeterInputSkipped(std::size_t frames);

    /// The capture counters as one text (since the stream opened, or since the last 2 s meter
    /// line when DUFOLIUM_AUDIO_METER=1), for a caller's own log line.
    [[nodiscard]] std::string InputMeterSummary() const;

    /// What delivers this capture stream's frames, for the meter lines: "silent" for generated
    /// silence, the platform stream's own state for a device input. Log text only.
    [[nodiscard]] virtual std::string InputHostState() const {
        return "host";
    }

    /**
     * Callback for AudioOut and AudioRenderer.
     *
     * @param output_buffer - Output buffer to be filled with samples.
     * @param num_frames - Number of frames to be filled.
     */
    void ProcessAudioOutAndRender(std::span<s16> output_buffer, std::size_t num_frames);

    /**
     * Get the total number of samples expected to have been played by this stream.
     *
     * @return The number of samples.
     */
    u64 GetExpectedPlayedSampleCount();

    /**
     * Waits for free space in the sample ring buffer
     */
    void WaitFreeSpace(std::stop_token stop_token);

protected:
    /**
     * Unblocks the ADSP if the stream is paused.
     */
    void SignalPause();

protected:
    /// Core system
    Core::System& system;
    /// Type of this stream
    StreamType type;
    /// Set by the audio render/in/out system which uses this stream
    u32 system_channels{2};
    /// Channels supported by hardware
    u32 device_channels{2};
    /// Is this stream currently paused?
    std::atomic<bool> paused{true};
    std::atomic<bool> failed{};
    /// Name of this stream
    std::string name{};

private:
    /// Ring buffer of the samples waiting to be played or consumed
    Common::RingBuffer<s16, 0x10000> samples_buffer;
    bool input_preview{};
    std::atomic<float> input_preview_gain{1.0f};
    std::atomic<u32> input_peak{};
    /// Audio buffers queued and waiting to play
    Common::SPSCQueue<SinkBuffer, 0x10000> queue;
    /// The currently-playing audio buffer
    SinkBuffer playing_buffer{};
    /// The last played (or received) frame of audio, used when the callback underruns
    std::array<s16, MaxChannels> last_frame{};
    /// DUFOLIUM_AUDIO_METER state. The first three are written by the thread that queues buffers,
    /// the rest only by the output callback.
    struct MeterState {
        std::atomic<u64> queued_frames{};
        std::atomic<u64> queued_buffers{};
        std::atomic<u32> depth_max{};
        std::chrono::steady_clock::time_point since{};
        std::chrono::steady_clock::time_point last_callback{};
        u64 callbacks{};
        u64 silent_callbacks{}; ///< paused, shutting down or not ready: zeros written
        u64 asked_frames{};
        u64 played_frames{};
        u64 repeated_frames{}; ///< nothing queued: the last frame (or zeros) written instead
        u64 underruns{};       ///< callbacks that ran out of queued buffers
        double gap_max_ms{};
    } meter;
    void MeterCallback(std::size_t asked, std::size_t played, bool silent);
    /// Capture counters (StreamType::In): where device frames went between the platform's
    /// callback and the reads that copy them to the guest. Always counted (relaxed atomics);
    /// DUFOLIUM_AUDIO_METER=1 logs and resets them every 2 s.
    struct InputMeterState {
        std::atomic<u64> device_frames{};   ///< frames ProcessAudioIn received
        std::atomic<u64> device_calls{};
        std::atomic<u32> device_peak{};     ///< largest |sample| delivered
        std::atomic<u64> skipped_frames{};  ///< delivered while paused or lost, never pushed
        std::atomic<u64> preview_frames{};  ///< taken by the settings preview, not the guest
        std::atomic<u64> paused_frames{};   ///< dropped: emulation paused or shutting down
        std::atomic<u64> pushed_frames{};   ///< written into the capture ring
        std::atomic<u64> ring_full_frames{};///< not written: the ring was full
        std::atomic<u64> read_calls{};      ///< ReleaseBuffer / DrainInputSamples calls
        std::atomic<u64> empty_reads{};     ///< calls that found the ring empty
        std::atomic<u64> read_frames{};     ///< frames taken out of the ring for the guest
        std::atomic<u64> padded_frames{};   ///< silence added by ReleaseBuffer for missing frames
        std::atomic<u32> read_peak{};       ///< largest |sample| handed to the guest (after volume)
        std::atomic<s64> next_log_ns{};
        std::atomic<s64> since_ns{};
    } input_meter;
    void MeterInputLog();
    /// DUFOLIUM_AUDIO_LEVEL meter state.
    s32 level_peak{};
    u64 level_frames{};
    /// Number of buffers waiting to be played
    std::atomic<u32> queued_buffers{};
    /// The ring size for audio out buffers (usually 4, rarely 2 or 8)
    u32 max_queue_size{};
    /// Locks access to sample count tracking info
    std::mutex sample_count_lock;
    /// Minimum number of total samples that have been played since the last callback
    u64 min_played_sample_count{};
    /// Maximum number of total samples that can be played since the last callback
    u64 max_played_sample_count{};
    /// The time the two above tracking variables were last written to
    std::chrono::nanoseconds last_sample_count_update_time{};
    /// Set by the audio render/in/out system which uses this stream
    f32 system_volume{1.0f};
    /// Set via IAudioDevice service calls
    f32 device_volume{1.0f};
    /// Signalled when ring buffer entries are consumed
    std::condition_variable_any release_cv;
    std::mutex release_mutex;
};

using SinkStreamPtr = std::unique_ptr<SinkStream>;

} // namespace AudioCore::Sink
