// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <cstdlib>
#include <string>

#include "audio_core/sink/silent_input_stream.h"
#include "audio_core/sink/sink.h"
#include "audio_core/sink/sink_stream.h"
#include "common/logging.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hle/kernel/k_event.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/service/audio/errors.h"
#include "core/hle/service/audio/nx2_sysmix.h"
#include "core/hle/service/kernel_helpers.h"
#include "core/memory.h"

namespace Service::Audio {
namespace {
constexpr u64 ReadOffset = 0x44;
constexpr u64 WriteOffset = 0x1004;
constexpr u64 PayloadOffset = 0x1040;
constexpr u32 BlockFrames = 240;

u64 AlignUp(u64 value, u64 alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}
} // namespace

struct SysmixOutput::Impl {
    Impl(Core::System& system_, Kernel::KProcess& process_, AudioCore::Sink::Sink& sink_, u32 id_,
         u64 buffer_, u64 size_, u32 creation_flags_, bool input_)
        : system{system_}, process{system.Kernel(), &process_}, sink{sink_},
          context{system, "sysmix"}, id{id_}, buffer{buffer_}, size{size_},
          creation_flags{creation_flags_}, input_stream{input_} {
        state_event = context.CreateEvent("sysmix state");
        data_event = context.CreateEvent("sysmix data");
    }

    ~Impl() {
        Close();
        context.CloseEvent(data_event);
        context.CloseEvent(state_event);
    }

    void Close() {
        std::scoped_lock lock{mutex};
        if (open && input_stream) {
            LogInputState("closed");
        }
        open = false;
        engaged = false;
        data_mode = 0;
        ReleaseHost();
        if (state_event) {
            state_event->Signal(system.Kernel());
        }
    }

    void ReleaseHost() {
        if (host == silent_input.get()) {
            silent_input.reset();
        } else {
            sink.CloseStream(host);
        }
        host = nullptr;
    }

    /// Replace a host microphone that failed to open or start with silence the guest can capture.
    void UseSilentInput(u32 guest_channels, bool try_device_input = false) {
        ReleaseHost();
        silent_input = AudioCore::Sink::MakeOwnedInputStream(system, guest_channels,
                                                             try_device_input, device_input);
        host = silent_input.get();
        if (!device_input) {
            LOG_WARNING(Service_Audio,
                        "sysmix stream {}: host microphone unavailable, capturing silence", id);
        }
    }

    /// Stop admission and notify the guest after invalid memory or a fatal host-stream failure.
    Result Fault(Result result = ResultInvalidAddressInfo) {
        faulted = true;
        engaged = false;
        ++counters.faults;
        if (host) {
            host->MarkFaulted();
        }
        state_event->Signal(system.Kernel());
        LOG_ERROR(Service_Audio, "sysmix stream {} fault {:#x}: copied={} accepted={} blocks={}",
                  id, result.raw, counters.copied_frames, counters.accepted_frames,
                  counters.admitted_blocks);
        return result;
    }

    /// Capture state for a stream that delivers nothing: the guest-side pump's exits and the
    /// host stream's counters (where the device frames went). Logged once a second after engage
    /// when no block has reached the guest yet, and at close.
    void LogInputState(const char* moment) {
        u32 read{}, write{}, filled{};
        const bool cursors = ReadOccupancy(read, write, filled);
        LOG_INFO(Service_Audio,
                 "sysmix input {} {}: blocks={} captured={} nonzero={} ticks={} lock misses={} "
                 "not engaged={} empty drains={} guest full={} guest took={} engaged={} "
                 "engages={} cursors {} read={} write={} filled={}; host {}",
                 id, moment, counters.admitted_blocks, counters.accepted_frames,
                 counters.nonzero_frames, counters.ticks,
                 lock_misses.load(std::memory_order_relaxed), not_engaged_ticks, empty_drains,
                 counters.backpressure, guest_read_frames, engaged, engages,
                 cursors ? "ok" : "bad", read, write, filled,
                 host ? host->InputMeterSummary() : std::string{"none"});
    }

    /// Read valid ring cursors and verify that the guest has not changed our owned cursor.
    bool ReadOccupancy(u32& read, u32& write, u32& filled) {
        auto& memory = process->GetMemory();
        if (!memory.Read32Acquire(buffer + ReadOffset, read) ||
            !memory.Read32Acquire(buffer + WriteOffset, write) ||
            (input_stream ? write : read) != consumer || read >= slots || write >= slots) {
            return false;
        }
        filled = static_cast<u32>((u64{write} + slots - read) % slots);
        return true;
    }

    /// Signal when captured input or free output space reaches the notification threshold.
    void Notify(u32 filled) {
        const auto available = input_stream ? filled : slots - 1 - filled;
        if (data_mode == 2 && available >= static_cast<u32>(threshold)) {
            data_event->Signal(system.Kernel());
        }
    }

    // emu_us is the guest clock; the wall clock is the timestamp every log line carries.
    // Comparing their deltas over consecutive windows shows whether emulated time runs at the
    // host's rate (48000 frames of output per second of wall time).
    void LogStatus(u32 filled) {
        const u64 emu_us = static_cast<u64>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                system.CoreTiming().GetGlobalTimeNs())
                .count());
        LOG_INFO(Service_Audio,
                 "sysmix stream {} output: copied={} accepted={} nonzero={} blocks={} full={} "
                 "queued={} retried={} padded={} deferred={} filled={} emu_us={}",
                 id, counters.copied_frames, counters.accepted_frames, counters.nonzero_frames,
                 counters.admitted_blocks, counters.backpressure,
                 host ? host->GetQueueSize() : 0, counters.retried_frames, counters.padded_frames,
                 counters.deferred, filled, emu_us);
    }

    Core::System& system;
    Kernel::KScopedAutoObject<Kernel::KProcess> process;
    AudioCore::Sink::Sink& sink;
    KernelHelpers::ServiceContext context;
    Kernel::KEvent* state_event{};
    Kernel::KEvent* data_event{};
    AudioCore::Sink::SinkStream* host{};
    std::unique_ptr<AudioCore::Sink::SinkStream> silent_input;
    bool device_input{}; ///< silent_input is the platform's device input, not silence
    mutable std::mutex mutex;
    u32 id;
    u64 buffer;
    u64 size;
    u32 creation_flags;
    bool input_stream;
    u32 channels{2};
    AudioCore::SampleFormat format{};
    u32 frame_bytes{};
    u32 slots{};
    u32 consumer{};
    u32 data_mode{};
    s32 threshold{};
    f32 gain{1.0f};
    bool open{};
    bool engaged{};
    bool faulted{};
    std::atomic<u64> lock_misses{}; ///< Pump calls that found the stream busy
    u64 not_engaged_ticks{};
    u64 empty_drains{};
    s64 engaged_at_ns{};            ///< guest time of the last engage (input streams)
    bool no_block_logged{};
    u64 blocks_at_engage{};
    u32 last_guest_read{};   ///< guest read cursor at the last tick (input streams)
    u64 guest_read_frames{}; ///< frames the guest moved its read cursor past: it reads this ring
    u64 engages{};
    std::array<u8, BlockFrames * 2 * sizeof(f32)> input{};
    std::array<s16, BlockFrames * 2> output{};
    SysmixOutputCounters counters{};
};

SysmixOutput::SysmixOutput(Core::System& system, Kernel::KProcess& process,
                           AudioCore::Sink::Sink& sink, u32 id, u64 buffer, u64 size,
                           u32 creation_flags, bool input)
    : impl{std::make_unique<Impl>(system, process, sink, id, buffer, size, creation_flags, input)} {
}

SysmixOutput::~SysmixOutput() = default;

/// Validate direction-specific creation flags and an aligned, mapped guest ring allocation.
Result SysmixOutput::ValidateRegion(Kernel::KProcess& process, u64 buffer, u64 size,
                                    u32 creation_flags, bool input) {
    R_UNLESS(creation_flags == (input ? 2U : 0x24U), ResultNotSupported);
    R_UNLESS(buffer != 0 && (buffer & 0xfff) == 0 && (size & 0xfff) == 0 && size >= 0x2000 &&
                 size <= std::numeric_limits<u64>::max() - buffer &&
                 process.GetMemory().IsValidVirtualAddressRange(buffer, size),
             ResultInvalidAddressInfo);
    R_SUCCEED();
}

bool SysmixOutput::IsFormatSupported(u32 sample_type, u32 channels, u32 rate) {
    return (sample_type == static_cast<u32>(AudioCore::SampleFormat::PcmInt16) ||
            sample_type == static_cast<u32>(AudioCore::SampleFormat::PcmFloat)) &&
           channels == 2 && rate == 48000;
}

/// Accept 48 kHz S16 or F32 microphone capture with one or two guest channels.
bool SysmixOutput::IsInputFormatSupported(u32 sample_type, u32 channels, u32 rate) {
    // A game that is told the console's microphone takes no format stops with a fatal error the
    // moment it wants to listen, so the formats are accepted and the stream opens. Where the host
    // recording device may not be opened (HostCaptureAllowed) the stream delivers silence.
    // DUFOLIUM_MIC_INPUT=0 refuses every input format, as before.
    static const bool refused = [] {
        const char* const value = std::getenv("DUFOLIUM_MIC_INPUT");
        const bool off = value != nullptr && value[0] == '0';
        LOG_INFO(Service_Audio, "Microphone input streams: {} (DUFOLIUM_MIC_INPUT=0 refuses them)",
                 off ? "refused"
                 : AudioCore::Sink::HostCaptureAllowed() ? "accepted (default), host capture"
                                                         : "accepted (default), silence");
        return off;
    }();
    return !refused &&
           (sample_type == static_cast<u32>(AudioCore::SampleFormat::PcmInt16) ||
            sample_type == static_cast<u32>(AudioCore::SampleFormat::PcmFloat)) &&
           (channels == 1 || channels == 2) && rate == 48000;
}

bool SysmixOutput::IsInput() const {
    return impl->input_stream;
}

/// Validate the ring layout and open the host stream, leaving it disengaged until requested.
Result SysmixOutput::Open(u32 sample_type, u32 channels, u32 rate, u32 frames, u32 prefill,
                          u32 flags) {
    auto& p = *impl;
    std::scoped_lock lock{p.mutex};
    R_UNLESS(!p.open, ResultOperationFailed);
    R_UNLESS((p.input_stream ? IsInputFormatSupported(sample_type, channels, rate)
                             : IsFormatSupported(sample_type, channels, rate)) &&
                 prefill == 0 && flags == 0,
             ResultNotSupported);
    R_UNLESS(frames > 0 && frames < static_cast<u32>(std::numeric_limits<s32>::max()),
             ResultInvalidArgument);
    R_TRY(ValidateRegion(*p.process, p.buffer, p.size, p.creation_flags, p.input_stream));
    const u64 slots = u64{frames} + 1;
    const auto format = static_cast<AudioCore::SampleFormat>(sample_type);
    const u32 frame_bytes =
        channels * (format == AudioCore::SampleFormat::PcmInt16 ? sizeof(s16) : sizeof(f32));
    const u64 timestamp_bytes = p.input_stream ? 0 : std::min<u64>(16, slots) * 8;
    const u64 minimum = AlignUp(0x1000 + AlignUp(0x40 + timestamp_bytes, 64) +
                                    AlignUp(slots * frame_bytes, 64),
                                0x1000);
    R_UNLESS(p.size >= minimum && PayloadOffset + slots * frame_bytes <= p.size,
             ResultInsufficientBuffer);
    R_UNLESS(p.state_event && p.data_event, ResultOutOfSessions);
    u32 read{}, write{};
    auto& memory = p.process->GetMemory();
    R_UNLESS(memory.Read32Acquire(p.buffer + ReadOffset, read) &&
                 memory.Read32Acquire(p.buffer + WriteOffset, write) && read < slots &&
                 write < slots,
             ResultInvalidAddressInfo);
    if (p.input_stream && !AudioCore::Sink::HostCaptureAllowed()) {
        p.UseSilentInput(channels, true);
    } else {
        p.host = p.sink.AcquireSinkStream(p.system, channels, "sysmix-" + std::to_string(p.id),
                                          p.input_stream ? AudioCore::Sink::StreamType::In
                                                         : AudioCore::Sink::StreamType::Sysmix);
        if (p.input_stream && (!p.host || !p.host->IsReady())) {
            p.UseSilentInput(channels);
        }
    }
    if (!p.host || !p.host->IsReady()) {
        p.ReleaseHost();
        R_RETURN(ResultOperationFailed);
    }
    p.slots = static_cast<u32>(slots);
    p.format = format;
    p.frame_bytes = frame_bytes;
    p.consumer = p.input_stream ? write : read;
    p.channels = channels;
    p.faulted = false;
    p.open = true;
    p.engaged = false;
    p.gain = 1.0f;
    p.counters = {};
    p.last_guest_read = read;
    p.guest_read_frames = 0;
    p.engages = 0;
    p.state_event->Signal(p.system.Kernel());
    p.Notify(static_cast<u32>((write + slots - read) % slots));
    LOG_INFO(Service_Audio,
             "sysmix stream {} host ready: input={} sample type {} channels={} 48000 slots={} "
             "payload={:#x} from {}",
             p.id, p.input_stream, sample_type, channels, p.slots, PayloadOffset,
             p.input_stream ? p.host->InputHostState() : std::string{"output"});
    R_SUCCEED();
}

void SysmixOutput::Close() {
    impl->Close();
}

Result SysmixOutput::SetEngaged(bool engaged) {
    auto& p = *impl;
    std::scoped_lock lock{p.mutex};
    R_UNLESS(p.open && !p.faulted && p.host && p.host->IsReady(), ResultOperationFailed);
    if (p.engaged == engaged) {
        R_SUCCEED();
    }
    if (engaged) {
        // Silence from an earlier refusal gives way to the device input once that is permitted.
        if (p.input_stream && p.host == p.silent_input.get() && !p.device_input &&
            AudioCore::Sink::DeviceInputPermitted()) {
            p.UseSilentInput(p.channels, true);
        }
        p.host->Start();
        if (p.input_stream && (!p.host->IsReady() || p.host->IsPaused())) {
            p.UseSilentInput(p.channels);
            p.host->Start();
        }
        R_UNLESS(p.host->IsReady() && !p.host->IsPaused(), ResultOperationFailed);
    } else {
        p.host->Stop();
        R_UNLESS(p.host->IsReady(), p.Fault(ResultOperationFailed));
    }
    p.engaged = engaged;
    if (engaged && p.input_stream) {
        // Which of a title's capture streams it engages, and what feeds it at that moment.
        if (++p.engages <= 8) {
            LOG_INFO(Service_Audio, "sysmix input {} engaged (#{}): from {}", p.id, p.engages,
                     p.host->InputHostState());
        }
        p.engaged_at_ns = p.system.CoreTiming().GetGlobalTimeNs().count();
        p.no_block_logged = false;
        p.blocks_at_engage = p.counters.admitted_blocks;
    }
    p.state_event->Signal(p.system.Kernel());
    R_SUCCEED();
}

Result SysmixOutput::SetDataNotification(u32 mode, s32 threshold) {
    auto& p = *impl;
    std::scoped_lock lock{p.mutex};
    R_UNLESS(mode == 0 || mode == 2, ResultNotSupported);
    R_UNLESS(p.open && !p.faulted && threshold >= 0 && static_cast<u32>(threshold) < p.slots,
             ResultInvalidArgument);
    u32 read{}, write{}, filled{};
    R_UNLESS(p.ReadOccupancy(read, write, filled), p.Fault());
    p.data_mode = mode;
    p.threshold = threshold;
    p.Notify(filled);
    R_SUCCEED();
}

/**
 * Discard up to frames of buffered input; zero also drains pending host capture.
 * Cursor contention is retried, then returns OperationFailed with purged zero while capture stays
 * engaged. Invalid memory or cursor ownership still faults the stream.
 */
Result SysmixOutput::Purge(u32 frames, u32& purged) {
    if (!impl->input_stream) {
        return PurgeOutput(static_cast<s32>(frames), purged);
    }
    auto& p = *impl;
    std::scoped_lock lock{p.mutex};
    purged = 0;
    R_UNLESS(p.input_stream && p.open && !p.faulted, ResultOperationFailed);
    auto& memory = p.process->GetMemory();
    u32 read{}, write{}, filled{};
    // The guest owns the read cursor and may advance it while this call is in flight.
    for (u32 attempt = 0; attempt < 8; ++attempt) {
        R_UNLESS(p.ReadOccupancy(read, write, filled), p.Fault());
        const auto count = frames == 0 ? filled : std::min(frames, filled);
        if (!memory.WriteExclusive32(p.buffer + ReadOffset, (read + count) % p.slots, read)) {
            continue;
        }
        R_UNLESS(p.ReadOccupancy(read, write, filled), p.Fault());
        purged = count;
        if (frames == 0) {
            p.host->DrainInputSamples(0x10000);
        }
        p.Notify(filled);
        R_SUCCEED();
    }
    R_UNLESS(p.ReadOccupancy(read, write, filled), p.Fault());
    R_RETURN(ResultOperationFailed);
}

Result SysmixOutput::SetGain(f32 gain, s64 ramp_ns) {
    R_UNLESS(ramp_ns == 0, ResultNotSupported);
    R_UNLESS(std::isfinite(gain) && gain >= 0.0f && gain <= 128.0f, ResultInvalidArgument);
    std::scoped_lock lock{impl->mutex};
    impl->gain = gain;
    R_SUCCEED();
}

// Drops up to `frames` queued frames by moving the read index past them.
Result SysmixOutput::PurgeOutput(s32 frames, u32& purged) {
    auto& p = *impl;
    std::scoped_lock lock{p.mutex};
    purged = 0;
    R_UNLESS(frames >= 0, ResultInvalidArgument);
    R_SUCCEED_IF(!p.open);
    R_UNLESS(!p.faulted, ResultOperationFailed);
    u32 read{}, write{}, filled{};
    R_UNLESS(p.ReadOccupancy(read, write, filled), p.Fault());
    const u32 taken = std::min(filled, static_cast<u32>(frames));
    if (taken) {
        const u32 next = (read + taken) % p.slots;
        R_UNLESS(p.process->GetMemory().WriteExclusive32(p.buffer + ReadOffset, next, read),
                 p.Fault());
        p.consumer = next;
    }
    purged = taken;
    p.Notify(filled - taken);
    R_SUCCEED();
}

f32 SysmixOutput::GetGain() const {
    std::scoped_lock lock{impl->mutex};
    return impl->gain;
}

u32 SysmixOutput::GetState() const {
    std::scoped_lock lock{impl->mutex};
    return impl->open && !impl->faulted ? (impl->engaged ? 2 : 1) : 0;
}

/// Transfer a bounded PCM block between host audio and the guest ring, preserving cursor ownership.
void SysmixOutput::Pump() {
    auto& p = *impl;
    std::unique_lock lock{p.mutex, std::try_to_lock};
    if (!lock) {
        p.lock_misses.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (!p.open || p.faulted || p.system.IsShuttingDown()) {
        return;
    }
    ++p.counters.ticks;
    u32 read{}, write{}, filled{};
    if (!p.ReadOccupancy(read, write, filled)) {
        p.Fault();
        return;
    }
    if (p.input_stream) {
        p.guest_read_frames += (read + p.slots - p.last_guest_read) % p.slots;
        p.last_guest_read = read;
    }
    if (!p.engaged) {
        ++p.not_engaged_ticks;
        p.Notify(filled);
        return;
    }
    if (!p.host->IsReady()) {
        p.Fault(ResultOperationFailed);
        return;
    }
    if (p.input_stream) {
        if (p.counters.admitted_blocks == p.blocks_at_engage && !p.no_block_logged &&
            p.system.CoreTiming().GetGlobalTimeNs().count() - p.engaged_at_ns >= 1'000'000'000) {
            p.no_block_logged = true;
            p.LogInputState("no block 1 s after engage");
        }
        const auto available = std::min(p.slots - 1 - filled, BlockFrames);
        if (!available) {
            ++p.counters.backpressure;
            p.Notify(filled);
            return;
        }
        const auto captured = p.host->DrainInputSamples(available);
        const auto taken = static_cast<u32>(captured.size() / p.channels);
        if (!taken) {
            ++p.empty_drains;
            p.Notify(filled);
            return;
        }
        u32 nonzero{};
        for (u32 frame = 0; frame < taken; ++frame) {
            bool audible{};
            for (u32 channel = 0; channel < p.channels; ++channel) {
                const auto index = frame * p.channels + channel;
                const auto value =
                    std::clamp(static_cast<f32>(captured[index]) * p.gain, -32768.0f, 32767.0f);
                audible |= value != 0;
                if (p.format == AudioCore::SampleFormat::PcmInt16) {
                    const auto sample = static_cast<s16>(value);
                    std::memcpy(p.input.data() + index * sizeof(sample), &sample, sizeof(sample));
                } else {
                    const auto sample = value / 32768.0f;
                    std::memcpy(p.input.data() + index * sizeof(sample), &sample, sizeof(sample));
                }
            }
            nonzero += audible;
        }
        const auto first = std::min(taken, p.slots - write);
        const auto second = taken - first;
        auto& memory = p.process->GetMemory();
        if (!memory.WriteBlock(p.buffer + PayloadOffset + u64{write} * p.frame_bytes,
                               p.input.data(), first * p.frame_bytes) ||
            (second &&
             !memory.WriteBlock(p.buffer + PayloadOffset, p.input.data() + first * p.frame_bytes,
                                second * p.frame_bytes)) ||
            !memory.WriteExclusive32(p.buffer + WriteOffset, (write + taken) % p.slots, write)) {
            p.Fault();
            return;
        }
        p.consumer = (write + taken) % p.slots;
        p.counters.copied_frames += taken;
        p.counters.accepted_frames += taken;
        p.counters.nonzero_frames += nonzero;
        ++p.counters.admitted_blocks;
        if (!p.ReadOccupancy(read, write, filled)) {
            p.Fault();
            return;
        }
        p.Notify(filled);
        if (p.counters.admitted_blocks <= 3 || p.counters.ticks % 400 == 0) {
            LOG_INFO(Service_Audio, "sysmix input {}: captured={} nonzero={} filled={}", p.id,
                     p.counters.accepted_frames, p.counters.nonzero_frames, filled);
        }
        return;
    }
    const u32 taken = std::min(filled, BlockFrames);
    // A short block is padded with silence. That is right for a real underrun, but while the host
    // still has audio to play the guest is only a little behind this tick, and padding would cut a
    // gap into continuous audio. Wait for a whole block until the host drains, so a guest that
    // waits on fewer than BlockFrames frames (a high notification threshold) still makes progress.
    // The queue size alone is not enough: it is zero while the last block is still playing.
    if (taken < BlockFrames && p.host->HasPendingAudio()) {
        ++p.counters.deferred;
        p.Notify(filled);
        return;
    }
    const u32 first = std::min(taken, p.slots - read);
    const u32 second = taken - first;
    auto& memory = p.process->GetMemory();
    if ((first && !memory.ReadBlock(p.buffer + PayloadOffset + u64{read} * p.frame_bytes,
                                    p.input.data(), first * p.frame_bytes)) ||
        (second &&
         !memory.ReadBlock(p.buffer + PayloadOffset, p.input.data() + first * p.frame_bytes,
                           second * p.frame_bytes))) {
        p.Fault();
        return;
    }
    p.counters.copied_frames += taken;
    p.output.fill(0);
    u32 nonzero{};
    for (u32 frame = 0; frame < taken; ++frame) {
        bool audible{};
        for (u32 channel = 0; channel < 2; ++channel) {
            const u32 index = frame * 2 + channel;
            f32 value;
            if (p.format == AudioCore::SampleFormat::PcmInt16) {
                s16 sample;
                std::memcpy(&sample, p.input.data() + index * sizeof(sample), sizeof(sample));
                value = static_cast<f32>(sample) / 32768.0f;
            } else {
                std::memcpy(&value, p.input.data() + index * sizeof(value), sizeof(value));
            }
            if (std::isfinite(value)) {
                const auto sample =
                    static_cast<s32>(std::clamp(value * p.gain, -1.0f, 1.0f) * 32768.0f);
                p.output[index] = static_cast<s16>(std::clamp(sample, -32768, 32767));
                audible |= p.output[index] != 0;
            }
        }
        nonzero += audible;
    }
    AudioCore::Sink::SinkBuffer block{BlockFrames, 0, p.counters.admitted_blocks, false};
    if (!p.host->TryAppendOutputBlock(block, p.output)) {
        if (!p.host->IsReady()) {
            p.Fault(ResultOperationFailed);
            return;
        }
        ++p.counters.backpressure;
        p.counters.retried_frames += taken;
        if (p.counters.backpressure <= 3) {
            LOG_INFO(Service_Audio, "sysmix stream {} host full: accepted={} blocks={}", p.id,
                     p.counters.accepted_frames, p.counters.admitted_blocks);
        }
        if (p.counters.ticks % 400 == 0) {
            p.LogStatus(filled);
        }
        return;
    }
    ++p.counters.admitted_blocks;
    if (taken < BlockFrames) {
        p.counters.padded_frames += BlockFrames - taken;
    }
    const u32 next = (read + taken) % p.slots;
    u32 checked{};
    if (!memory.Read32Acquire(p.buffer + ReadOffset, checked) || checked != read ||
        !memory.WriteExclusive32(p.buffer + ReadOffset, next, read) ||
        !memory.Read32Acquire(p.buffer + ReadOffset, checked) || checked != next) {
        p.Fault();
        return;
    }
    p.consumer = next;
    p.counters.accepted_frames += taken;
    p.counters.nonzero_frames += nonzero;
    if (!p.ReadOccupancy(read, write, filled)) {
        p.Fault();
        return;
    }
    p.Notify(filled);
    if (p.counters.admitted_blocks <= 3 || p.counters.ticks % 400 == 0 ||
        (nonzero && p.counters.nonzero_frames == nonzero)) {
        p.LogStatus(filled);
    }
}

Kernel::KReadableEvent* SysmixOutput::GetStateEvent() {
    return impl->state_event ? &impl->state_event->GetReadableEvent() : nullptr;
}

Kernel::KReadableEvent* SysmixOutput::GetDataEvent() {
    return impl->data_event ? &impl->data_event->GetReadableEvent() : nullptr;
}

SysmixOutputCounters SysmixOutput::GetCounters() const {
    std::scoped_lock lock{impl->mutex};
    return impl->counters;
}

bool SysmixOutput::IsOwnedBy(const Kernel::KProcess* process) const {
    return impl->process.GetPointerUnsafe() == process;
}

} // namespace Service::Audio
