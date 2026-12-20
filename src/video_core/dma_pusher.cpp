// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <span>
#include <utility>
#include <vector>

#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/memory.h"
#include "video_core/nx2_profile.h"
#include "video_core/dma_pusher.h"
#include "video_core/command_fetch_order.h"
#include "video_core/control/channel_state.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/kepler_memory.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/guest_memory.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_cmdpage_diag.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/rasterizer_interface.h"

namespace Tegra {

constexpr u32 MacroRegistersStart = 0xE00;
constexpr u32 MaxwellDmaRegisters = 0x800; // MaxwellDMA::NUM_REGS, private there
constexpr u32 ComputeInline = 0x6D;

// A macro's parameters, and an inline compute upload, continue in the next entry wherever it
// sits (title 4 puts a macro's remaining words in a subroutine entry). Compute macros use the
// same method range as Maxwell3D. This is only the fallback for a split the words don't decide:
// title 4 also ends an entry inside a compute macro whose parameters come at the sequential
// address, after another stream's entry (T-125).
bool CarriesAcrossEntries(Engines::EngineTypes engine, u32 method, bool non_incrementing) {
    if (method >= MacroRegistersStart && (engine == Engines::EngineTypes::Maxwell3D ||
                                          engine == Engines::EngineTypes::KeplerCompute)) {
        return true;
    }
    return engine == Engines::EngineTypes::KeplerCompute && method == ComputeInline &&
           non_incrementing;
}

bool DmaPusher::IsMemoryWriter(const Engines::EngineInterface& engine, Engines::EngineTypes type,
                              u32 method) {
    if (type == Engines::EngineTypes::KeplerCompute) {
        return static_cast<const Engines::KeplerCompute&>(engine).MayWriteMemory(method);
    }
    if (type == Engines::EngineTypes::MaxwellDMA) {
        return method >= MacroRegistersStart || engine.execution_mask[method];
    }
    return false;
}

DmaPusher::DmaPusher(Core::System& system_, MemoryManager& memory_manager_, Control::ChannelState& channel_state_)
    : system{system_}
    , memory_manager{memory_manager_}
    , channel_state{channel_state_}
    , signal_sync{false}
    , synced{false}
{}

DmaPusher::~DmaPusher() = default;

bool DmaPusher::CanResumeAcquire() {
    if (pending_list_tick) {
        if (Tegra::g_nx2_event_wake) {
            // PERF-5, before the check: a tick the host GPU passes after it wakes the GPU thread.
            Tegra::Nx2PendingWake::Get().WaitForGpuTick(*pending_list_tick);
        }
        return rasterizer->IsGpuTickDone(*pending_list_tick);
    }
    return puller.CanResumeAcquire(*this);
}

void DmaPusher::DispatchCalls() {
    // The sub-index is kept: a channel suspended on a semaphore resumes inside its command list.
    dma_state.is_last_call = true;
    while (system.IsPoweredOn()) {
        if (!Step()) {
            break;
        }
    }
    if (auto& split = VideoCommon::GpuSplit::Get(); split.Active()) {
        split.Defer([gpu = &system.GPU()] {
            gpu->FlushCommands();
            gpu->OnCommandListEnd();
        });
        split.Publish();
        return;
    }
    VideoCommon::Nx2FastDraw::BreakUnsplit(VideoCommon::Nx2FastDraw::Reason::Call);
    system.GPU().FlushCommands();
    system.GPU().OnCommandListEnd();
}

bool DmaPusher::Step() {
    if (!ib_enable || dma_pushbuffer.empty()) {
        return false;
    }
    // Waiting for the GPU's copy of a command list this channel reads next (ReadGpuWrittenCommands).
    if (pending_list_tick) {
        if (!rasterizer->IsGpuTickDone(*pending_list_tick)) {
            return false;
        }
        pending_list_tick.reset();
        resumed_list_read = true;
    }
    // Only for the entry that suspended: an acquire still waiting, the safe-read path or a stopped
    // split must not leave it set for a later list (which would then skip its writer wait).
    SCOPE_EXIT {
        resumed_list_read = false;
    };
    const u64 suspensions_before = suspensions.load(std::memory_order_relaxed);
    if (!puller.ResumeAcquire(*this)) {
        return false;
    }
    // Lists queued while the channel waited were read from memory, not as submitted: the game
    // writes the commands a list runs before it releases the acquire, so the words at submit time
    // could be older. Reading them as late as the parse is too late in another game's
    // fights: a command ring the game had already refilled for a later frame, read
    // as this frame's commands (methods on unbound subchannels, garbage QMDs, then a channel
    // waiting forever on a release it never got). The acquire is released now, so the commands
    // are written and the memory not yet reused: copy them here. DUFOLIUM_RESNAPSHOT=0: off.
    if (ResnapshotEnabled() && suspensions.load(std::memory_order_relaxed) != suspensions_before) {
        const u64 now = suspensions.load(std::memory_order_acquire);
        for (CommandList& list : dma_pushbuffer) {
            if (!list.submitted_offsets.empty()) {
                RefreshSnapshot(list, now);
            }
        }
    }

    CommandList& command_list = dma_pushbuffer.front();

    const size_t prefetch_size = command_list.prefetch_command_list.size();
    const size_t command_list_size = command_list.command_lists.size();

    if (prefetch_size == 0 && command_list_size == 0) {
        dma_pushbuffer.pop_front();
        dma_pushbuffer_subindex = 0;
        return true;
    }

    if (prefetch_size > 0) {
        const std::span<const CommandHeader> commands{command_list.prefetch_command_list};
        command_resume_offset +=
            ProcessCommands(commands.subspan(command_resume_offset), command_resume_offset);
        if (puller.HasPendingAcquire()) {
            return false;
        }
        command_resume_offset = 0;
        dma_pushbuffer.pop_front();
        return true;
    }

    auto& current_command = command_list.command_lists[dma_pushbuffer_subindex];
    const CommandListHeader& header = current_command;
    dma_state.dma_get = header.addr;

    if (signal_sync && !synced) {
        std::unique_lock lk(sync_mutex);
        sync_cv.wait(lk, [this]() { return synced.load(); });
        signal_sync = false;
        synced = false;
    }

    if (header.size > 0) {
        if (header.sync && g_nx2_ampere.load(std::memory_order_relaxed)) {
            VideoCommon::GpuSplit::Get().NoteSync();
        }
        // DUFOLIUM_FETCH_DRAIN=1: wait for the back before every entry, as before the split
        // overlapped the two halves again.
        static const bool fetch_drain = std::getenv("DUFOLIUM_FETCH_DRAIN") != nullptr;
        if (fetch_drain && g_nx2_ampere.load(std::memory_order_relaxed)) {
            VideoCommon::GpuSplit::Get().Drain(VideoCommon::DrainSite::FetchDrain);
        }
        bool gpu_written = IsGpuWrittenCommands(dma_state.dma_get,
                                                 size_t{header.size} * sizeof(u32));
        if (subchannels[dma_state.subchannel] && dma_state.method_count) {
            const auto engine = subchannel_type[dma_state.subchannel];
            if (CarriesAcrossEntries(engine, dma_state.method, dma_state.non_incrementing)) {
                const size_t words = std::min<size_t>(dma_state.method_count, header.size);
                auto* const engine_state = subchannels[dma_state.subchannel];
                if (auto& split = VideoCommon::GpuSplit::Get(); split.Active()) {
                    // The caches behind IsMemoryDirty belong to the split's back thread.
                    split.Defer([engine_state, memory = &memory_manager, address = GPUVAddr{dma_state.dma_get},
                                 bytes = words * sizeof(u32)] {
                        engine_state->current_dirty = memory->IsMemoryDirty(address, bytes);
                    }, VideoCommon::GpuSplit::FastDrawNeutral);
                } else {
                    engine_state->current_dirty = memory_manager.IsMemoryDirty(dma_state.dma_get, words * sizeof(u32));
                }
            }
        }
        if (command_resume_offset == 0) {
            // A method split by an entry end either continues in the next GP entry (title 4 ends
            // a main entry after a macro's first word and supplies the remaining parameters in a
            // 5-word subroutine entry) or waits for the entry that starts where the split one
            // ended, running the next entry with a clean state (title 4 also ends a 3-word call
            // inside a 4-word compute macro, then runs another buffer's semaphore acquire, T-125).
            // Both happen with compute macros (T-126 parked 0xe74 and its resume read commands
            // as parameters), so the next entry's words decide: the reading that gives valid
            // commands wins (CarrySplitMethod).
            // DUFOLIUM_PARK_SPLIT_METHODS parks every split method; DUFOLIUM_CARRY_SPLIT_METHODS
            // carries every one into the next entry; DUFOLIUM_SPLIT_BY_TYPE decides by the
            // method's type alone (DUF-101).
            static const bool park_split_methods = std::getenv("DUFOLIUM_PARK_SPLIT_METHODS") != nullptr;
            static const bool carry_split_methods = std::getenv("DUFOLIUM_CARRY_SPLIT_METHODS") != nullptr;
            static const bool split_by_type = std::getenv("DUFOLIUM_SPLIT_BY_TYPE") != nullptr;
            if (g_nx2_ampere) {
                if (static u32 split_logs{}; dma_state.method_count != 0 && split_logs < 64) {
                    ++split_logs;
                    LOG_DEBUG(HW_GPU, "Split method {:#x} ({} left) on ch {}: next entry {:#x} size {} raw {:#x} (level bit {}, priv bit {}), expected {:#x}, parked {}",
                             dma_state.method, dma_state.method_count, channel_state.bind_id,
                             u64{header.addr}, u64{header.size}, header.raw, u64{header.is_push_buffer},
                             u64{header.allow_flush}, split_method_end, parked_methods.size());
                    std::array<u32, 8> next_words{};
                    std::array<u32, 4> prev_words{};
                    memory_manager.ReadBlockUnsafe(header.addr, next_words.data(),
                                             std::min<size_t>(header.size, 8) * sizeof(u32));
                    memory_manager.ReadBlockUnsafe(split_method_end - sizeof(prev_words), prev_words.data(),
                                             sizeof(prev_words));
                    LOG_DEBUG(HW_GPU, "  previous entry ends {:08x}; next entry starts {:08x}",
                              fmt::join(prev_words, " "), fmt::join(next_words, " "));
                }
                if (!carry_split_methods) {
                    const auto engine = subchannel_type[dma_state.subchannel];
                    const bool payload = CarriesAcrossEntries(
                        engine, dma_state.method, dma_state.non_incrementing);
                    bool carry = payload && !park_split_methods;
                    if (!park_split_methods && !split_by_type && dma_state.method_count != 0 &&
                        header.addr != split_method_end) {
                        carry = CarrySplitMethod(header, command_list, payload);
                    }
                    ResolveSplitMethod(header.addr, carry);
                }
            }
            if (dma_pushbuffer_subindex < command_list.submit_hashes.size()) {
                CheckSubmitHash(header, command_list.submit_hashes[dma_pushbuffer_subindex]);
            }
        }
        // A resumed entry is read again: the words after the acquire may be new by now.
        // A safe read flushes the caches, which belong to the split's back thread while it runs
        // (the split only starts with unsafe reads; the settings can change mid-game).
        const bool use_safe = !VideoCommon::GpuSplit::Get().Active() &&
                              (Settings::IsDMALevelDefault() ? Settings::IsGPULevelHighAt(Settings::HighGate::DmaSafe) : Settings::IsDMALevelSafe());
        // Pages no GPU work has written yet may still get the list from compute or copy work
        // queued before it. The GPU fetches the list after that work only past a host-level wait
        // (NoteSync): later work is not ordered before the fetch, and the list does not wait for
        // it (nor for draws, which write memory too; draw-written lists wait for the last sync).
        if (!gpu_written && VideoCommon::GpuSplit::Get().Active()) {
            VideoCommon::GpuSplit::Get().WaitForSyncedWriters();
            gpu_written =
                IsGpuWrittenCommands(dma_state.dma_get, size_t{header.size} * sizeof(u32));
        }
        // Resume and GPU-written entries need live words, even after a flush cleared dirty state.
        const bool submitted = (command_list.snapshot_suspensions & 1) == 0 &&
                               command_list.snapshot_suspensions ==
                                   suspensions.load(std::memory_order_acquire) &&
                               VideoCommon::CanUseSubmittedCommands(
            command_resume_offset != 0,
            dma_pushbuffer_subindex < command_list.submitted_offsets.size() &&
                !std::ranges::binary_search(command_list.deferred_entries,
                                            static_cast<u32>(dma_pushbuffer_subindex)),
            gpu_written,
            use_safe && memory_manager.IsMemoryDirty(dma_state.dma_get,
                                                     header.size * sizeof(u32)));
        if (submitted) {
            const std::span<const CommandHeader> commands{
                command_list.submitted_words.data() +
                    command_list.submitted_offsets[dma_pushbuffer_subindex],
                header.size};
            RecordParsedEntry(header, commands,
                              static_cast<u32>(Nx2CmdPageDiag::Path::Submitted), gpu_written);
            Nx2CmdPageDiag::CountEntry(Nx2CmdPageDiag::Path::Submitted);
            command_resume_offset += ProcessCommands(commands, 0);
        } else if (use_safe) {
            Tegra::Memory::GpuGuestMemory<Tegra::CommandHeader, Tegra::Memory::GuestMemoryFlags::SafeRead>headers(memory_manager, dma_state.dma_get, header.size, &command_headers);
            const std::span<const CommandHeader> commands{headers.data(), headers.size()};
            RecordParsedEntry(header, commands, static_cast<u32>(Nx2CmdPageDiag::Path::Safe),
                              gpu_written);
            Nx2CmdPageDiag::CountEntry(Nx2CmdPageDiag::Path::Safe);
            command_resume_offset +=
                ProcessCommands(commands.subspan(command_resume_offset), command_resume_offset);
        } else if (bool pending = false;
                   ReadGpuWrittenCommands(dma_state.dma_get, static_cast<u32>(header.size),
                                          &pending) ||
                   pending) {
            if (pending) {
                // Parsed again once the GPU copied the list; other channels run meanwhile.
                return false;
            }
            const std::span<const CommandHeader> commands{command_headers.data(), header.size};
            RecordParsedEntry(header, commands, static_cast<u32>(Nx2CmdPageDiag::Path::Copy),
                              gpu_written);
            Nx2CmdPageDiag::CountEntry(Nx2CmdPageDiag::Path::Copy);
            command_resume_offset +=
                ProcessCommands(commands.subspan(command_resume_offset), command_resume_offset);
        } else {
            FlushGpuWrittenCommands(dma_state.dma_get, size_t{header.size} * sizeof(u32));
            Tegra::Memory::GpuGuestMemory<Tegra::CommandHeader, Tegra::Memory::GuestMemoryFlags::UnsafeRead>headers(memory_manager, dma_state.dma_get, header.size, &command_headers);
            const std::span<const CommandHeader> commands{headers.data(), headers.size()};
            RecordParsedEntry(header, commands, static_cast<u32>(Nx2CmdPageDiag::Path::Slow),
                              gpu_written);
            Nx2CmdPageDiag::CountEntry(Nx2CmdPageDiag::Path::Slow);
            command_resume_offset +=
                ProcessCommands(commands.subspan(command_resume_offset), command_resume_offset);
        }
        if (puller.HasPendingAcquire()) {
            return false;
        }
        command_resume_offset = 0;
        if (dma_state.method_count != 0) {
            split_method_end = header.addr + header.size * sizeof(u32);
        }
    }

    if (++dma_pushbuffer_subindex >= command_list_size) {
        // A split method resumes within the submission that split it; ring addresses repeat
        // every frame, so a stale one could otherwise swallow the headers of a later entry.
        for (const auto& parked : parked_methods) {
            static std::atomic<u32> reported{};
            if (reported.fetch_add(1) < 16) {
                LOG_WARNING(HW_GPU,
                            "Submission ended with parked method {:#x} (sub {}, {} words left, "
                            "resume {:#x})",
                            parked.method, parked.subchannel, parked.method_count,
                            parked.resume_address);
            }
        }
        parked_methods.clear();
        dma_pushbuffer.pop_front();
        dma_pushbuffer_subindex = 0;
    } else {
        signal_sync = command_list.command_lists[dma_pushbuffer_subindex].sync && Settings::values.sync_memory_operations.GetValue();
    }

    if (signal_sync) {
        VideoCommon::GpuSplit::Get().Run([this] {
            VideoCommon::Nx2Profile::CountSiteHere(0, std::source_location::current(), "fence from"); // PERF-29
            rasterizer->SignalFence([this]() {
                std::scoped_lock lk(sync_mutex);
                synced = true;
                sync_cv.notify_all();
            });
        }, VideoCommon::DrainSite::GpSyncFence);
    }

    return true;
}

size_t DmaPusher::ProcessCommands(std::span<const CommandHeader> commands, size_t word_offset) {
    for (size_t index = 0; index < commands.size();) {
        // Data word of methods command
        if (dma_state.method_count && dma_state.non_incrementing) {
            auto const& command_header = commands[index]; //must ref (MUltiMethod re)
            dma_state.dma_word_offset = u64((word_offset + index) * sizeof(u32));
            u32 max_write = u32(std::min<std::size_t>(index + dma_state.method_count, commands.size()) - index);
            if (g_nx2_ampere && dma_state.method < non_puller_methods) {
                max_write = 1; // a semaphore acquire may suspend the channel after any word
            }
            CallMultiMethod(&command_header.argument, max_write);
            dma_state.method_count -= max_write;
            dma_state.is_last_call = true;
            index += max_write;
        } else if (dma_state.method_count) {
            // Fast-path batching for consecutive non-execution methods in increasing mode
            if (!dma_state.non_incrementing && !dma_increment_once &&
                dma_state.method >= non_puller_methods &&
                !VideoCommon::GpuSplit::Get().Active() &&
                semaphore_watch == 0) {
                auto subchannel = subchannels[dma_state.subchannel];
                if (subchannel != nullptr) {
                    const size_t available = std::min<size_t>(dma_state.method_count, commands.size() - index);
                    u32 batch_count = 0;
                    while (batch_count < available &&
                           (dma_state.method + batch_count) < subchannel->execution_mask.size() &&
                           !subchannel->execution_mask[dma_state.method + batch_count]) {
                        ++batch_count;
                    }
                    if (batch_count > 1) {
                        if (!subchannel->reports_fast_draw_breaks) {
                            VideoCommon::Nx2FastDraw::BreakUnsplit(
                                VideoCommon::Nx2FastDraw::Reason::OtherEngine);
                        }
                        for (u32 i = 0; i < batch_count; ++i) {
                            subchannel->method_sink.emplace_back(dma_state.method + i, commands[index + i].argument);
                        }
                        dma_state.method += batch_count;
                        dma_state.method_count -= batch_count;
                        index += batch_count;
                        continue;
                    }
                }
            }

            auto const command_header = commands[index]; //can copy
            dma_state.dma_word_offset = u64((word_offset + index) * sizeof(u32));
            dma_state.is_last_call = dma_state.method_count <= 1;
            CallMethod(command_header.argument);
            dma_state.method += !dma_state.non_incrementing ? 1 : 0;
            dma_state.non_incrementing |= dma_increment_once;
            dma_state.method_count--;
            index++;
        } else {
            auto const command_header = commands[index]; //can copy
            // No command active - this is the first word of a new one
            switch (command_header.mode) {
            case SubmissionMode::Increasing:
                SetState(command_header);
                dma_state.non_incrementing = false;
                dma_increment_once = false;
                break;
            case SubmissionMode::NonIncreasing:
                SetState(command_header);
                dma_state.non_incrementing = true;
                dma_increment_once = false;
                break;
            case SubmissionMode::Inline:
                dma_state.method = command_header.method;
                dma_state.subchannel = command_header.subchannel;
                dma_state.dma_word_offset = u64(-s64(dma_state.dma_get)); // negate to set address as 0
                CallMethod(command_header.arg_count);
                dma_state.non_incrementing = true;
                dma_increment_once = false;
                break;
            case SubmissionMode::IncreaseOnce:
                SetState(command_header);
                dma_state.non_incrementing = false;
                dma_increment_once = true;
                break;
            default:
                break;
            }
            index++;
        }
        if (puller.HasPendingAcquire()) {
            return index;
        }
    }
    return commands.size();
}

// NVN on Switch 2 ends GPFIFO entries in the middle of a method's data and calls another command
// buffer (e.g. a compute dispatch) before the entry that carries the rest, which starts right
// where the first one ended. An entry starting anywhere else is such a call: run it with a clean
// method state and resume the unfinished method when the stream continues at that address.
void DmaPusher::ResolveSplitMethod(GPUVAddr entry_address, bool carry) {
    const auto continued = std::ranges::find(parked_methods, entry_address,
                                             &ParkedMethod::resume_address);
    std::optional<ParkedMethod> resume;
    if (continued != parked_methods.end()) {
        resume = *continued;
        parked_methods.erase(continued);
    }
    if (dma_state.method_count != 0 && entry_address != split_method_end && !carry) {
        static std::atomic<u32> parked_logs{};
        if (parked_logs.fetch_add(1) < 16) {
            LOG_INFO(HW_GPU,
                     "Split method {:#x} (sub {}, {} words left) parked on channel {}: the next "
                     "entry {:#x} starts elsewhere, resume at {:#x}",
                     dma_state.method, dma_state.subchannel, dma_state.method_count,
                     channel_state.bind_id, entry_address, split_method_end);
        }
        if (parked_methods.size() == MaxParkedMethods) {
            static std::atomic<u32> reported{};
            if (reported.fetch_add(1) < 8) {
                const auto& oldest = parked_methods.front();
                LOG_WARNING(HW_GPU,
                            "Dropping parked method {:#x} (sub {}, {} words left, resume {:#x})",
                            oldest.method, oldest.subchannel, oldest.method_count,
                            oldest.resume_address);
            }
            parked_methods.erase(parked_methods.begin());
        }
        parked_methods.push_back(ParkedMethod{
            .method = dma_state.method,
            .subchannel = dma_state.subchannel,
            .method_count = dma_state.method_count,
            .non_incrementing = dma_state.non_incrementing,
            .increment_once = dma_increment_once,
            .resume_address = split_method_end,
        });
        dma_state.method_count = 0;
        dma_increment_once = false;
    }
    if (resume && dma_state.method_count == 0) {
        static std::atomic<u32> resumed_logs{};
        if (resumed_logs.fetch_add(1) < 16) {
            LOG_INFO(HW_GPU, "Split method {:#x} (sub {}, {} words left) resumed at {:#x}",
                     resume->method, resume->subchannel, resume->method_count, entry_address);
        }
        dma_state.method = resume->method;
        dma_state.subchannel = resume->subchannel;
        dma_state.method_count = resume->method_count;
        dma_state.non_incrementing = resume->non_incrementing;
        dma_increment_once = resume->increment_once;
    }
}

int DmaPusher::CountCommands(std::span<const u32> words, size_t start) const {
    int commands = 0;
    for (size_t index = start; index < words.size();) {
        CommandHeader command{};
        command.argument = words[index];
        if (command.argument == 0) {
            ++index;
            continue;
        }
        switch (command.mode) {
        case SubmissionMode::Increasing:
        case SubmissionMode::NonIncreasing:
        case SubmissionMode::Inline:
        case SubmissionMode::IncreaseOnce:
            break;
        default:
            return -1;
        }
        const u32 method = command.method;
        // A run of puller methods never reaches the engine methods: a reading that starts a
        // header on a semaphore address word (0x3a then 0xad650010: puller method 0x10, 3429
        // words) is data read as commands. Without this check such a reading counted as valid,
        // the split went by type, a macro's last 2 parameters were carried into a called
        // semaphore entry and the channel then ate thousands of words.
        // DUFOLIUM_TEST_SPLIT_PULLER_CHECK=1 rejects such readings, =2 only counts them; both
        // log one line per 10 s with the count and the last run seen.
        static const int puller_check = [] {
            const char* value = std::getenv("DUFOLIUM_TEST_SPLIT_PULLER_CHECK");
            return value == nullptr ? 0 : (value[0] == '1' ? 1 : (value[0] == '2' ? 2 : 0));
        }();
        if (puller_check != 0 && method < non_puller_methods &&
            command.mode != SubmissionMode::Inline &&
            method + command.method_count.Value() > non_puller_methods) {
            static std::atomic<u64> runs{};
            static std::atomic<s64> last_log_ms{};
            const u64 total = runs.fetch_add(1) + 1;
            const s64 now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count();
            s64 last = last_log_ms.load(std::memory_order_relaxed);
            if (now_ms - last >= 10000 &&
                last_log_ms.compare_exchange_strong(last, now_ms, std::memory_order_relaxed)) {
                LOG_INFO(HW_GPU,
                         "Split puller check ({}): {} split readings so far had a puller run "
                         "reaching the engine methods; last: channel {} method {:#x} sub {} mode {} "
                         "{} words (DUFOLIUM_TEST_SPLIT_PULLER_CHECK={})",
                         puller_check == 1 ? "rejected" : "counted only", total,
                         channel_state.bind_id, method, command.subchannel.Value(),
                         static_cast<u32>(command.mode.Value()), command.method_count.Value(),
                         puller_check);
            }
            if (puller_check == 1) {
                return -1;
            }
        }
        if (method >= non_puller_methods) {
            if (subchannels[command.subchannel] == nullptr) {
                return -1;
            }
            bool fits = true;
            switch (subchannel_type[command.subchannel]) {
            case Engines::EngineTypes::KeplerCompute:
                fits = method < Engines::KeplerCompute::Regs::NUM_REGS ||
                       method >= MacroRegistersStart;
                break;
            case Engines::EngineTypes::KeplerMemory:
                fits = method < Engines::KeplerMemory::Regs::NUM_REGS;
                break;
            case Engines::EngineTypes::Fermi2D:
                fits = method < Engines::Fermi2D::Regs::NUM_REGS;
                break;
            case Engines::EngineTypes::MaxwellDMA:
                fits = method < MaxwellDmaRegisters;
                break;
            default:
                break;
            }
            if (!fits) {
                return -1;
            }
        }
        ++commands;
        index += 1 + (command.mode == SubmissionMode::Inline ? 0 : command.method_count.Value());
    }
    return commands;
}

bool DmaPusher::CarrySplitMethod(const CommandListHeader& header, const CommandList& command_list,
                                 bool by_type) {
    constexpr size_t MaxWords = 512;
    std::array<u32, MaxWords> buffer;
    const size_t size = std::min<size_t>(header.size, MaxWords);
    const size_t index = dma_pushbuffer_subindex;
    const bool snapshot =
        (command_list.snapshot_suspensions & 1) == 0 &&
        command_list.snapshot_suspensions == suspensions.load(std::memory_order_acquire) &&
        index < command_list.submitted_offsets.size() &&
        !std::ranges::binary_search(command_list.deferred_entries, static_cast<u32>(index));
    if (snapshot) {
        std::memcpy(buffer.data(),
                    command_list.submitted_words.data() + command_list.submitted_offsets[index],
                    size * sizeof(u32));
    } else {
        memory_manager.ReadBlockUnsafe(header.addr, buffer.data(), size * sizeof(u32));
    }
    const std::span<const u32> words{buffer.data(), size};
    const size_t data_words = dma_state.method_count;
    const int as_data = data_words >= size ? 0 : CountCommands(words, data_words);
    const int as_commands = CountCommands(words, 0);
    // T-129: carrying 3D methods other than macros into the next entry by their words stretched
    // geometry across the screen.
    static const bool words_carry_all = std::getenv("DUFOLIUM_SPLIT_WORDS_ALL") != nullptr;
    bool carry = by_type;
    const char* why = "both readings are valid, by type";
    if (as_data >= 0 && as_commands < 0 && !by_type && !words_carry_all) {
        why = "only the carried reading is valid, not a payload, kept parked";
        ++split_kept_parked;
    } else if (as_data >= 0 && as_commands < 0) {
        carry = true;
        why = "only the carried reading is valid";
        ++split_carried;
    } else if (as_commands >= 0 && as_data < 0) {
        carry = false;
        why = "only the parked reading is valid";
        ++split_parked;
    } else {
        if (as_data < 0) {
            why = "neither reading is valid, by type";
        }
        ++split_by_type;
    }
    const auto reading = [](int count) {
        return count < 0 ? std::string{"invalid"} : fmt::format("{} commands", count);
    };
    static std::atomic<u32> logged{};
    static std::atomic<u32> kept_logged{};
    static std::atomic<u32> against_type_logged{};
    const bool kept = as_data >= 0 && as_commands < 0 && !carry;
    if (carry != by_type) {
        ++split_against_type;
        if (against_type_logged.fetch_add(1) < 4096) {
            LOG_INFO(HW_GPU,
                     "Split method {:#x} (sub {}, {} words left) on channel {} {} against its "
                     "type ({} of them): the next entry {:#x} ({} words) carried: {}, parked: "
                     "{}; {}, first words {:08x}",
                     dma_state.method, dma_state.subchannel, dma_state.method_count,
                     channel_state.bind_id, carry ? "carried" : "parked", split_against_type,
                     u64{header.addr}, u64{header.size}, reading(as_data), reading(as_commands),
                     why, fmt::join(words.first(std::min<size_t>(size, 16)), " "));
        }
    } else if ((kept ? kept_logged : logged).fetch_add(1) < 16) {
        LOG_INFO(HW_GPU,
                 "Split method {:#x} (sub {}, {} words left) on channel {}: the next entry "
                 "{:#x} ({} words) carried: {}, parked: {}; {} ({}), first words {:08x}",
                 dma_state.method, dma_state.subchannel, dma_state.method_count,
                 channel_state.bind_id, u64{header.addr}, u64{header.size}, reading(as_data),
                 reading(as_commands), carry ? "carried" : "parked", why,
                 fmt::join(words.first(std::min<size_t>(size, 8)), " "));
    }
    if (const u64 total = split_carried + split_parked + split_by_type + split_kept_parked;
        (total & 255) == 0) {
        LOG_INFO(HW_GPU,
                 "Split methods on channel {}: {} carried and {} parked by their words, {} by "
                 "type, {} not payloads kept parked over their words, {} against their type",
                 channel_state.bind_id, split_carried, split_parked, split_by_type,
                 split_kept_parked, split_against_type);
    }
    return carry;
}

void DmaPusher::SetState(const CommandHeader& command_header) {
    dma_state.method = command_header.method;
    dma_state.subchannel = command_header.subchannel;
    dma_state.method_count = command_header.method_count;
}


void DmaPusher::WatchArgument(u32 method, u32 argument) const {
    const u32 watch = semaphore_watch;
    if ((argument & ~0xfU) == watch) {
        LOG_INFO(HW_GPU, "Semaphore watch: channel {} subchannel {} method {:#x} argument {:#x}",
                 channel_state.bind_id, dma_state.subchannel, method, argument);
    }
}

bool DmaPusher::WantsSegment() const {
    // Only macro parameters and compute uploads read the engine's current_dma_segment.
    const auto engine = subchannel_type[dma_state.subchannel];
    return engine == Engines::EngineTypes::KeplerCompute ||
           (engine == Engines::EngineTypes::Maxwell3D && dma_state.method >= MacroRegistersStart);
}

void DmaPusher::CallMethod(u32 argument) {
    if (semaphore_watch != 0) [[unlikely]] {
        WatchArgument(dma_state.method, argument);
    }
    auto& split = VideoCommon::GpuSplit::Get();
    if (dma_state.method < non_puller_methods) {
        puller.CallPullerMethod(*this, Engines::Puller::MethodCall{
            dma_state.method,
            argument,
            dma_state.subchannel,
            dma_state.method_count,
        });
    } else {
        auto subchannel = subchannels[dma_state.subchannel];
        if (subchannel == nullptr) {
            ReportUnboundSubchannel();
            return;
        }
        const auto engine_type = subchannel_type[dma_state.subchannel];
        if (engine_type == Engines::EngineTypes::KeplerMemory &&
            dma_state.method >= Engines::KeplerMemory::Regs::NUM_REGS) [[unlikely]] {
            ReportKeplerMemoryOverrun(dma_state.method, argument);
        }
        const bool writer = split.Active() &&
                            IsMemoryWriter(*subchannel, engine_type, dma_state.method);
        // Inline uploads and 2D copies write memory the front cannot place (DMA read snapshots).
        const bool unranged_writer = split.Active() && !writer &&
                                     (engine_type == Engines::EngineTypes::KeplerMemory ||
                                      engine_type == Engines::EngineTypes::Fermi2D);
        SCOPE_EXIT {
            if (writer) {
                split.NoteWriter();
            } else if (unranged_writer) {
                split.NoteUnrangedWriter();
            }
        };
        if (split.Active()) {
            const GPUVAddr segment = dma_state.dma_get + dma_state.dma_word_offset;
            if (split.FrontMacros()) {
                const auto type = subchannel_type[dma_state.subchannel];
                if (type == Engines::EngineTypes::Maxwell3D) {
                    auto* const maxwell3d = static_cast<Engines::Maxwell3D*>(subchannel);
                    if (maxwell3d->GetNativeMacroEngine().native_turing) {
                        maxwell3d->FrontCallMethod(system, split, dma_state.method, argument,
                                                   dma_state.is_last_call);
                        return;
                    }
                } else if (type == Engines::EngineTypes::KeplerCompute) {
                    auto* const compute = static_cast<Engines::KeplerCompute*>(subchannel);
                    if (compute->FrontRunsMacros()) {
                        compute->FrontCallMethod(system, split, dma_state.method, argument,
                                                 dma_state.is_last_call, &segment);
                        return;
                    }
                }
            }
            split.Method(subchannel, dma_state.method, argument, dma_state.is_last_call,
                         WantsSegment() ? &segment : nullptr);
            return;
        }
        if (!subchannel->execution_mask[dma_state.method]) {
            if (!subchannel->reports_fast_draw_breaks) {
                VideoCommon::Nx2FastDraw::BreakUnsplit(VideoCommon::Nx2FastDraw::Reason::OtherEngine);
            }
            subchannel->method_sink.emplace_back(dma_state.method, argument);
        } else {
            VideoCommon::Nx2Profile::Scope method_scope{VideoCommon::Nx2Profile::Zone::Method};
            subchannel->ConsumeSink(system);
            subchannel->current_dma_segment = dma_state.dma_get + dma_state.dma_word_offset;
            subchannel->CallMethod(system, dma_state.method, argument, dma_state.is_last_call);
        }
    }
}

void DmaPusher::CallMultiMethod(const u32* base_start, u32 num_methods) {
    if (semaphore_watch != 0) [[unlikely]] {
        for (u32 i = 0; i < num_methods; ++i) {
            WatchArgument(dma_state.method + (dma_state.non_incrementing ? 0 : i), base_start[i]);
        }
    }
    auto& split = VideoCommon::GpuSplit::Get();
    if (dma_state.method < non_puller_methods) {
        puller.CallMultiMethod(*this, dma_state.method, dma_state.subchannel, base_start, num_methods, dma_state.method_count);
    } else {
        auto subchannel = subchannels[dma_state.subchannel];
        if (subchannel == nullptr) {
            ReportUnboundSubchannel();
            return;
        }
        const auto engine_type = subchannel_type[dma_state.subchannel];
        if (engine_type == Engines::EngineTypes::KeplerMemory &&
            dma_state.method + (dma_state.non_incrementing ? 0 : num_methods - 1) >=
                Engines::KeplerMemory::Regs::NUM_REGS) [[unlikely]] {
            ReportKeplerMemoryOverrun(dma_state.method, base_start[0]);
        }
        const bool writer = split.Active() &&
                            IsMemoryWriter(*subchannel, engine_type, dma_state.method);
        // Inline uploads and 2D copies write memory the front cannot place (DMA read snapshots).
        const bool unranged_writer = split.Active() && !writer &&
                                     (engine_type == Engines::EngineTypes::KeplerMemory ||
                                      engine_type == Engines::EngineTypes::Fermi2D);
        SCOPE_EXIT {
            if (writer) {
                split.NoteWriter();
            } else if (unranged_writer) {
                split.NoteUnrangedWriter();
            }
        };
        if (split.Active()) {
            const GPUVAddr segment = dma_state.dma_get + dma_state.dma_word_offset;
            if (split.FrontMacros()) {
                const auto type = subchannel_type[dma_state.subchannel];
                if (type == Engines::EngineTypes::Maxwell3D) {
                    auto* const maxwell3d = static_cast<Engines::Maxwell3D*>(subchannel);
                    if (maxwell3d->GetNativeMacroEngine().native_turing) {
                        maxwell3d->FrontCallMultiMethod(system, split, dma_state.method, base_start,
                                                        num_methods, dma_state.method_count);
                        return;
                    }
                } else if (type == Engines::EngineTypes::KeplerCompute) {
                    auto* const compute = static_cast<Engines::KeplerCompute*>(subchannel);
                    if (compute->FrontRunsMacros()) {
                        compute->FrontCallMultiMethod(system, split, dma_state.method, base_start,
                                                      num_methods, dma_state.method_count, &segment);
                        return;
                    }
                }
            }
            split.MultiMethod(subchannel, dma_state.method, base_start, num_methods,
                              dma_state.method_count, WantsSegment() ? &segment : nullptr);
            return;
        }
        if (!subchannel->reports_fast_draw_breaks) {
            VideoCommon::Nx2FastDraw::BreakUnsplit(VideoCommon::Nx2FastDraw::Reason::OtherEngine);
        }
        VideoCommon::Nx2Profile::Scope method_scope{VideoCommon::Nx2Profile::Zone::Method};
        subchannel->ConsumeSink(system);
        subchannel->current_dma_segment = dma_state.dma_get + dma_state.dma_word_offset;
        subchannel->CallMultiMethod(system, dma_state.method, base_start, num_methods, dma_state.method_count);
    }
}

void DmaPusher::RefreshSnapshot(CommandList& list, u64 now) {
    list.snapshot_suspensions = now;
    for (size_t i = 0; i < list.command_lists.size() && i < list.submitted_offsets.size(); ++i) {
        const CommandListHeader& entry = list.command_lists[i];
        const u32 offset = list.submitted_offsets[i];
        if (offset + entry.size > list.submitted_words.size()) {
            continue;
        }
        memory_manager.ReadBlockUnsafe(entry.addr, list.submitted_words.data() + offset,
                                       entry.size * sizeof(u32));
    }
    list.deferred_entries.clear();
}

void DmaPusher::RefreshDeferredEntries(CommandList& list) {
    for (const u32 i : list.deferred_entries) {
        if (i >= list.command_lists.size() || i >= list.submitted_offsets.size()) {
            continue;
        }
        const CommandListHeader& entry = list.command_lists[i];
        const u32 offset = list.submitted_offsets[i];
        if (offset + entry.size > list.submitted_words.size()) {
            continue;
        }
        memory_manager.ReadBlockUnsafe(entry.addr, list.submitted_words.data() + offset,
                                       entry.size * sizeof(u32));
    }
    list.deferred_entries.clear();
}

bool DmaPusher::IsGpuWrittenCommands(GPUVAddr address, size_t size) {
    if (!Tegra::g_nx2_ampere.load(std::memory_order_relaxed) || size == 0) {
        return false;
    }
    for (GPUVAddr page = address & ~GPUVAddr{0xfff}; page < address + size; page += 0x1000) {
        if (const auto device = memory_manager.GpuToCpuAddress(page);
            device && Tegra::Nx2IsGpuWritten(*device)) {
            return true;
        }
    }
    return false;
}

bool DmaPusher::ReadGpuWrittenCommands(GPUVAddr address, u32 count, bool* pending) {
    // The pages are marked as command list pages: from the next write on, the buffer cache copies
    // them to host memory right after the dispatch or copy that writes them and submits. The
    // front then waits only for the back to run that work and for the GPU to finish the copy, not
    // for everything queued and a cache flush (FlushGpuWrittenCommands: ~400 GPU round trips a
    // second in another game's race, during which the back had nothing to do). Pages
    // FlushGpuWrittenCommands flushed whole and no GPU work wrote since are read from guest
    // memory.
    if (!Tegra::g_nx2_ampere.load(std::memory_order_relaxed) || count == 0 ||
        rasterizer == nullptr) {
        return false;
    }
    const GPUVAddr end = address + u64{count} * sizeof(u32);
    bool written = false;
    for (GPUVAddr page = address & ~GPUVAddr{0xfff}; page < end; page += 0x1000) {
        if (const auto device = memory_manager.GpuToCpuAddress(page);
            device && Tegra::Nx2IsGpuWritten(*device)) {
            Tegra::Nx2MarkCommandListPage(*device);
            written = true;
        }
    }
    if (!written) {
        return false;
    }
    auto& split = VideoCommon::GpuSplit::Get();
    // Resuming after the copy's tick: the back ran the list's writer before the suspension
    // (this wait ran then), and waiting again would wait for the other channels' work queued
    // meanwhile too.
    const bool resumed = std::exchange(resumed_list_read, false);
    if (split.Active() && !resumed) {
        split.WaitForWriters();
    }
    bool past_sync = !split.Active();
    using GpuWrittenList = VideoCore::RasterizerInterface::GpuWrittenList;
    command_headers.resize_destructive(count);
    u8* const out = reinterpret_cast<u8*>(command_headers.data());
    for (GPUVAddr chunk = address; chunk < end;) {
        const GPUVAddr chunk_end = (std::min)(end, (chunk & ~GPUVAddr{0xfff}) + 0x1000);
        const std::span<u8> part{out + (chunk - address), static_cast<size_t>(chunk_end - chunk)};
        const auto device = memory_manager.GpuToCpuAddress(chunk);
        if (!device) {
            return false;
        }
        GpuWrittenList where = GpuWrittenList::Synced;
        if (Tegra::Nx2IsGpuWritten(*device)) {
            u64 tick = 0;
            u64* const pending_tick = pending != nullptr ? &tick : nullptr;
            where = rasterizer->ReadGpuWrittenCommandList(*device, part, past_sync, pending_tick);
            if (where == GpuWrittenList::NeedsSync) {
                const auto wait_start = Nx2CmdPageDiag::g_enabled
                                            ? std::chrono::steady_clock::now()
                                            : std::chrono::steady_clock::time_point{};
                const bool waited = split.WaitForSync();
                if (Nx2CmdPageDiag::g_enabled && waited) {
                    Nx2CmdPageDiag::NoteSyncWait(std::chrono::steady_clock::now() - wait_start);
                }
                past_sync = true;
                where = rasterizer->ReadGpuWrittenCommandList(*device, part, true, pending_tick);
            }
            if (where == GpuWrittenList::Pending) {
                // The copy is still on the GPU: the channel waits for it without blocking the
                // others (Step parses this entry again once IsGpuTickDone).
                pending_list_tick = tick;
                *pending = true;
                return false;
            }
            if (Nx2CmdPageDiag::g_enabled) {
                auto& diag = Nx2CmdPageDiag::Get();
                const u64 page = *device & ~u64{0xfff};
                if (where == GpuWrittenList::Copied) {
                    diag.reads_copied.fetch_add(1, std::memory_order_relaxed);
                } else if (where == GpuWrittenList::Synced) {
                    diag.reads_synced.fetch_add(1, std::memory_order_relaxed);
                    if (split.Active() && Nx2CmdPageDiag::IsDrawPage(page)) {
                        // The back, at this list's place: did work sent before it write the page?
                        split.Defer([page, begin = static_cast<u32>(*device - page),
                                     end = static_cast<u32>(*device - page + part.size())] {
                            Nx2CmdPageDiag::CheckMissedWrite(page, begin, end);
                        }, VideoCommon::GpuSplit::FastDrawNeutral);
                    }
                } else {
                    diag.reads_unknown.fetch_add(1, std::memory_order_relaxed);
                    if (Nx2CmdPageDiag::IsDrawPage(page)) {
                        diag.reads_unknown_draw.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }
        if (where == GpuWrittenList::Unknown) {
            return false;
        }
        if (where == GpuWrittenList::Synced) {
            memory_manager.ReadBlockUnsafe(chunk, part.data(), part.size());
        }
        chunk = chunk_end;
    }
    return true;
}

bool DmaPusher::FlushGpuWrittenCommands(GPUVAddr address, size_t size) {
    if (!g_nx2_ampere.load(std::memory_order_relaxed) || size == 0) {
        return false;
    }
    if (!IsGpuWrittenCommands(address, size)) {
        return false;
    }
    // The caches belong to the split's back: it first runs what the front queued (the dispatch
    // that writes these words among it). The whole pages are flushed: their next lists read
    // guest memory until GPU work writes them again.
    const bool diag = Nx2CmdPageDiag::g_enabled;
    const auto diag_start =
        diag ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::vector<u32> diag_before;
    if (diag) {
        diag_before.resize(size / sizeof(u32));
        memory_manager.ReadBlockUnsafe(address, diag_before.data(), diag_before.size() * sizeof(u32));
    }
    VideoCommon::GpuSplit::Get().Drain(VideoCommon::DrainSite::ListFlush);
    const GPUVAddr first_page = address & ~GPUVAddr{0xfff};
    const GPUVAddr end_page = (address + size + 0xfff) & ~GPUVAddr{0xfff};
    const bool dirty = memory_manager.IsMemoryDirty(first_page, end_page - first_page,
                                                    VideoCommon::CacheType::BufferCache);
    if (rasterizer != nullptr) {
        std::vector<DAddr> pages;
        for (GPUVAddr page = first_page; page < end_page; page += 0x1000) {
            if (const auto device = memory_manager.GpuToCpuAddress(page)) {
                pages.push_back(*device);
            }
        }
        VideoCommon::GpuSplit::Get().Run(
            [rasterizer = rasterizer, pages = std::span<const DAddr>{pages}] {
                rasterizer->FlushGpuWrittenCommandListPages(pages);
            },
            VideoCommon::DrainSite::ListFlush);
    } else if (dirty) {
        VideoCommon::GpuSplit::Get().Run(
            [memory = &memory_manager, first_page, size = end_page - first_page] {
                memory->FlushRegion(first_page, size, VideoCommon::CacheType::BufferCache);
            },
            VideoCommon::DrainSite::ListFlush);
    }
    if (diag) {
        auto kind = Nx2CmdPageDiag::Kind::NoWrite;
        Nx2CmdPageDiag::PageView first_view;
        u64 first_device{};
        for (GPUVAddr page = first_page; page < end_page; page += 0x1000) {
            const auto device = memory_manager.GpuToCpuAddress(page);
            if (!device) {
                continue;
            }
            const u32 begin = static_cast<u32>((std::max)(address, page) - page);
            const u32 end = static_cast<u32>((std::min)(address + size, page + 0x1000) - page);
            const auto view = Nx2CmdPageDiag::TakePage(*device, begin, end);
            if (page == first_page) {
                first_view = view;
                first_device = *device;
            }
            kind = (std::max)(kind, view.kind);
        }
        std::vector<u32> after(diag_before.size());
        memory_manager.ReadBlockUnsafe(address, after.data(), after.size() * sizeof(u32));
        u64 changed{};
        for (size_t i = 0; i < after.size(); ++i) {
            changed += after[i] != diag_before[i] ? 1 : 0;
        }
        const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now() - diag_start)
                                            .count());
        Nx2CmdPageDiag::RecordSlow(kind, changed, dirty, ns, address, first_device,
                                   static_cast<u32>(address - first_page),
                                   static_cast<u32>((std::min)(address + size, first_page + 0x1000) -
                                                    first_page),
                                   first_view);
    }
    if (rasterizer != nullptr) {
        for (GPUVAddr page = first_page; page < end_page; page += 0x1000) {
            if (const auto device = memory_manager.GpuToCpuAddress(page);
                device && Tegra::Nx2IsCommandListPage(*device)) {
                rasterizer->NoteGpuWrittenCommandListSynced(*device);
            }
        }
    }
    return true;
}

void DmaPusher::ReportUnboundSubchannel() {
    // Methods sent to a subchannel with no engine (no SetObject yet) are dropped.
    static std::atomic<u32> reported{};
    if (reported.fetch_add(1) < 8) {
        LOG_WARNING(HW_GPU, "Dropping method {:#x} on unbound subchannel {}", dma_state.method,
                    dma_state.subchannel);
    }
}

void DmaPusher::CheckSubmitHash(const CommandListHeader& header, u64 submit_hash) {
    std::vector<u32> words(header.size);
    memory_manager.ReadBlockUnsafe(header.addr, words.data(), words.size() * sizeof(u32));
    static std::atomic<u64> checked{};
    static std::atomic<u64> changed{};
    ++checked;
    if (HashPushbufferWords(words) != submit_hash) {
        if (changed.fetch_add(1) < 16) {
            LOG_WARNING(HW_GPU, "pushbuffer entry {:#x}+{:#x} changed between submit and execution",
                        header.addr.Value(), header.size.Value());
        }
    }
    if ((checked % 20000) == 0) {
        LOG_WARNING(HW_GPU, "pushbuffer check: {} of {} entries changed after submit",
                    changed.load(), checked.load());
    }
}

void DmaPusher::RecordParsedEntry(const CommandListHeader& header,
                                  std::span<const CommandHeader> commands, u32 path,
                                  bool gpu_written) {
    entry_traces[entry_trace_count++ % entry_traces.size()] = {
        .raw = header.raw,
        .resume_offset = static_cast<u32>(command_resume_offset),
        .method = dma_state.method,
        .method_count = dma_state.method_count,
        .subchannel = dma_state.subchannel,
        .path = path,
        .non_incrementing = dma_state.non_incrementing,
        .gpu_written = gpu_written,
    };
    if (!record_parsed_entries) {
        return;
    }
    u64 hash = 0xcbf29ce484222325ULL;
    for (const CommandHeader& command : commands) {
        hash = (hash ^ command.argument) * 0x100000001b3ULL;
    }
    parsed_entries[parsed_entry_count++ % parsed_entries.size()] = {header.addr, static_cast<u32>(header.size), hash};
}

void DmaPusher::ReportKeplerMemoryOverrun(u32 method, u32 argument) {
    static std::atomic<bool> reported{};
    if (reported.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    LOG_WARNING(HW_GPU,
                "KeplerMemory method {:#x}={:#x} is past its registers on channel {} (sub {}, {} "
                "words left, non_inc {}, entry {:#x} word {:#x}): the parser is likely reading "
                "data as commands",
                method, argument, channel_state.bind_id, dma_state.subchannel,
                dma_state.method_count, dma_state.non_incrementing, dma_state.dma_get,
                dma_state.dma_word_offset);
    static constexpr std::array<const char*, 4> path_names{"submitted", "safe", "copy", "slow"};
    for (size_t i = 0; i < std::min(entry_trace_count, entry_traces.size()); ++i) {
        const auto& entry = entry_traces[(entry_trace_count - 1 - i) % entry_traces.size()];
        CommandListHeader header;
        header.raw = entry.raw;
        const std::string start =
            entry.method_count != 0
                ? fmt::format("inside method {:#x} (sub {}, {} words left, non_inc {})",
                              entry.method, entry.subchannel, entry.method_count,
                              entry.non_incrementing)
                : std::string{"at a header"};
        LOG_WARNING(HW_GPU,
                    "  entry -{}: {:#x}+{:#x} priv {} level {} sync {}, read {}, gpu_written {}, "
                    "resumed at word {:#x}, started {}",
                    i, header.addr.Value(), header.size.Value(), header.allow_flush.Value(),
                    header.is_push_buffer.Value(), header.sync.Value(),
                    entry.path < path_names.size() ? path_names[entry.path] : "?",
                    entry.gpu_written, entry.resume_offset, start);
    }
    if (!dma_pushbuffer.empty()) {
        const auto& list = dma_pushbuffer.front();
        const size_t index = dma_pushbuffer_subindex;
        if (index < list.command_lists.size() && index < list.submitted_offsets.size()) {
            const CommandListHeader& header = list.command_lists[index];
            const size_t begin = list.submitted_offsets[index];
            const size_t size = header.size;
            if (begin + size <= list.submitted_words.size()) {
                std::vector<u32> words(size);
                memory_manager.ReadBlockUnsafe(header.addr, words.data(), size * sizeof(u32));
                size_t changed = 0;
                size_t first_changed = 0;
                for (size_t word = 0; word < size; ++word) {
                    if (list.submitted_words[begin + word].argument == words[word]) {
                        continue;
                    }
                    if (changed++ == 0) {
                        first_changed = word;
                    }
                }
                const std::string first =
                    changed != 0
                        ? fmt::format(", first at word {:#x} ({:08x} at submit, {:08x} now)",
                                      first_changed,
                                      list.submitted_words[begin + first_changed].argument,
                                      words[first_changed])
                        : std::string{};
                LOG_WARNING(HW_GPU,
                            "  current entry {} of {}: {} of {} words differ from the "
                            "submit-time copy{}",
                            index, list.command_lists.size(), changed, size, first);
            }
        }
    }
    DumpCurrentEntry("KeplerMemory method past its registers");
}

void DmaPusher::DumpCurrentEntry(const char* reason) {
    // Entries whose memory changed after they were parsed (the CPU rewrote them meanwhile).
    for (size_t i = 0; i < std::min(parsed_entry_count, parsed_entries.size()); ++i) {
        const auto& entry = parsed_entries[(parsed_entry_count - 1 - i) % parsed_entries.size()];
        std::vector<u32> words(entry.size);
        memory_manager.ReadBlockUnsafe(entry.address, words.data(), words.size() * sizeof(u32));
        u64 hash = 0xcbf29ce484222325ULL;
        for (const u32 word : words) {
            hash = (hash ^ word) * 0x100000001b3ULL;
        }
        LOG_WARNING(HW_GPU, "  parsed -{}: {:#x}+{:#x} {}", i, entry.address, entry.size,
                    hash == entry.hash ? "unchanged" : "CHANGED since parsed");
    }
    // DUFOLIUM_PB_DUMP=<file>: also write the whole command list (u64 address, u32 size and the
    // current words of every entry, then the current entry index) for offline replay.
    if (static const char* const path = std::getenv("DUFOLIUM_PB_DUMP");
        path != nullptr && !dma_pushbuffer.empty()) {
        if (std::FILE* file = std::fopen(path, "wb")) {
            const auto& lists = dma_pushbuffer.front().command_lists;
            const u64 current = dma_pushbuffer_subindex;
            const u64 count = lists.size();
            std::fwrite(&count, sizeof(count), 1, file);
            std::fwrite(&current, sizeof(current), 1, file);
            for (const CommandListHeader& header : lists) {
                const u64 address = header.addr;
                const u32 size = static_cast<u32>(header.size);
                std::vector<u32> words(size);
                memory_manager.ReadBlockUnsafe(address, words.data(), words.size() * sizeof(u32));
                std::fwrite(&address, sizeof(address), 1, file);
                std::fwrite(&size, sizeof(size), 1, file);
                std::fwrite(words.data(), sizeof(u32), words.size(), file);
            }
            std::fclose(file);
        }
    }
    LOG_WARNING(HW_GPU, "pushbuffer dump ({}): method={:#x} sub={} count={} non_inc={} get={:#x}",
                reason, dma_state.method, dma_state.subchannel, dma_state.method_count,
                dma_state.non_incrementing, dma_state.dma_get);
    if (dma_pushbuffer.empty()) {
        return;
    }
    const auto& lists = dma_pushbuffer.front().command_lists;
    const size_t first = dma_pushbuffer_subindex >= 2 ? dma_pushbuffer_subindex - 2 : 0;
    for (size_t i = first; i <= dma_pushbuffer_subindex && i < lists.size(); ++i) {
        const CommandListHeader& header = lists[i];
        LOG_WARNING(HW_GPU, "  entry {} of {}: addr={:#x} size={:#x}", i, lists.size(),
                    header.addr.Value(), header.size.Value());
        for (u64 word = 0; word < std::min<u64>(header.size, 0x80); word += 8) {
            std::string gpu_line;
            std::string cpu_line;
            for (u64 j = word; j < std::min<u64>(header.size, word + 8); ++j) {
                const GPUVAddr address = header.addr + j * sizeof(u32);
                const u32 gpu_value = memory_manager.Read<u32>(address);
                const u32 cpu_value = system.ApplicationMemory().Read32(address);
                gpu_line += fmt::format(" {:08x}", gpu_value);
                cpu_line += gpu_value == cpu_value ? std::string(" ........")
                                                   : fmt::format(" {:08x}", cpu_value);
            }
            LOG_WARNING(HW_GPU, "    +{:03x}:{}", word * 4, gpu_line);
            LOG_WARNING(HW_GPU, "    cpu :{}", cpu_line);
        }
    }
}

void DmaPusher::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
}

} // namespace Tegra
