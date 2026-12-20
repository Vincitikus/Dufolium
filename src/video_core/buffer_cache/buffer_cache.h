// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "video_core/buffer_cache/uniform_cache_history.h"
#include "common/switch_use.h"
#include "common/hitch_meter.h"
#include "common/title_key.h"
#include "video_core/buffer_cache/nx2_upload_stats.h"
#include "video_core/buffer_cache/nx2_gpu_mark_stats.h"

#include <algorithm>
#include <dlfcn.h>
#include <unwind.h>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>
#include <fmt/ranges.h>
#include "common/nx2_our_writes.h"
#include "common/cityhash.h"
#include "common/hot_switch.h"
#include "common/thread_slots.h"
#include "common/host_memory.h"

#include "common/range_sets.inc"
#include "video_core/buffer_cache/buffer_cache_base.h"
#include "video_core/buffer_cache/multi_range_refresh.h"
#include "video_core/buffer_cache/uniform_stream_reuse.h"
#include "common/scope_exit.h"
#include "common/title_path_log.h"
#include "video_core/gpu_split.h"
#include "video_core/guest_memory.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_cmdpage_diag.h"
#include "video_core/nx2_perf.h"
#include "video_core/nx2_profile.h"
#include "shader_recompiler/profile.h"
#include "video_core/texture_cache/host_memory_limit.h"
#include "video_core/texture_cache/util.h"

namespace VideoCommon {

using Core::DEVICE_PAGESIZE;

template <class P>
BufferCache<P>::BufferCache(Tegra::MaxwellDeviceMemoryManager& device_memory_, Runtime& runtime_)
    : runtime{runtime_}, device_memory{device_memory_}, memory_tracker{device_memory} {
    // A new runtime has a new scheduler (its ticks restart) and a new stream buffer: whatever the
    // stream uniform reuse remembers refers to the old ones. Before the early return below.
    VideoCommon::ResetUniformStreamReuse<Runtime>();
    // Ensure the first slot is used for the null buffer
    void(slot_buffers.insert(runtime, NullBufferParams{}));
    gpu_modified_ranges.Clear();
    inline_buffer_id = NULL_BUFFER_ID;
#ifdef DUFOLIUM_LEGACY
    immediately_free = (Settings::values.vram_usage_mode.GetValue() == Settings::VramUsageMode::Aggressive);
#endif
    if (!runtime.CanReportMemoryUsage()) {
        minimum_memory = DEFAULT_EXPECTED_MEMORY;
        critical_memory = DEFAULT_CRITICAL_MEMORY;
        ApplyMemoryTargetOverride();
        return;
    }

    const s64 device_local_memory = static_cast<s64>(runtime.GetDeviceLocalMemory());
    const s64 min_spacing_expected = device_local_memory - 1_GiB;
    const s64 min_spacing_critical = device_local_memory - 512_MiB;
    const s64 mem_threshold = (std::min)(device_local_memory, TARGET_THRESHOLD);
    const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
    const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
    minimum_memory = static_cast<u64>(
        (std::max)((std::min)(device_local_memory - min_vacancy_expected, min_spacing_expected),
                 DEFAULT_EXPECTED_MEMORY));
    critical_memory = static_cast<u64>(
        (std::max)((std::min)(device_local_memory - min_vacancy_critical, min_spacing_critical),
                 DEFAULT_CRITICAL_MEMORY));
    ApplyMemoryTargetOverride();
}

// DUFOLIUM_TEST_BUFFER_CACHE_MIB=<n> (a test, restart): the buffer cache starts collecting
// buffers unused for a while above n MiB and collects aggressively (GPU-written buffers too,
// downloaded first) above 2n MiB, instead of the targets worked out from the device's memory
// and, for titles with native tiling, instead of the fixed 512 MiB / 1 GiB of buffer bytes.
// Unset or 0: as before.
template <class P>
void BufferCache<P>::ApplyMemoryTargetOverride() {
    const char* const value = std::getenv("DUFOLIUM_TEST_BUFFER_CACHE_MIB");
    const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
    if (mib != 0) {
        minimum_memory = mib << 20;
        critical_memory = (mib * 2) << 20;
        native_collect_bytes = mib << 20;
        native_aggressive_bytes = (mib * 2) << 20;
        Common::SwitchUse::Arm(Common::SwitchUse::Id::BufferCacheMib);
    }
    LOG_INFO(HW_GPU,
             "Buffer cache memory targets: expected {} MiB, critical {} MiB; native-tiling titles "
             "collect at {} MiB of buffers, aggressively at {} MiB "
             "(DUFOLIUM_TEST_BUFFER_CACHE_MIB={})",
             minimum_memory >> 20, critical_memory >> 20, native_collect_bytes >> 20,
             native_aggressive_bytes >> 20, value != nullptr ? value : "unset");
}

template <class P>
BufferCache<P>::~BufferCache() {
    VideoCore::g_read_downloads.fetch_sub(static_cast<u32>(read_downloads.size()),
                                          std::memory_order_relaxed);
}

template <class P>
BufferCensusStats BufferCache<P>::GetMemoryCensusStats() {
    BufferCensusStats stats{};
    for (const auto [buffer_id, buffer] : slot_buffers) {
        if (!buffer_id) {
            continue;
        }
        const u64 bytes = buffer->SizeBytes();
        stats.total_bytes += bytes;
        stats.largest_bytes = (std::max)(stats.largest_bytes, bytes);
        ++stats.count;
    }
    stats.deleted_bytes = gpu_sentenced_buffer_bytes;
    stats.deleted_count = gpu_sentenced_buffers.size();
    return stats;
}

template <class P>
void BufferCache<P>::CollectCensusRanges(std::vector<std::pair<u64, u64>>& out) {
    for (const auto [buffer_id, buffer] : slot_buffers) {
        if (!buffer_id || buffer->SizeBytes() == 0) {
            continue;
        }
        out.emplace_back(static_cast<u64>(buffer->CpuAddr()), buffer->SizeBytes());
    }
}

template <class P>
u64 BufferCache<P>::MappedBytesOf(DAddr device_addr, u64 size) {
    constexpr u64 Page = Core::DEVICE_PAGESIZE;
    u64 mapped = 0;
    const u64 end = device_addr + size;
    for (u64 address = device_addr & ~(Page - 1); address < end; address += Page) {
        if (device_memory.template GetPointer<u8>(address) != nullptr) {
            const u64 begin = (std::max)(address, u64{device_addr});
            mapped += (std::min)(address + Page, end) - begin;
        }
    }
    return mapped;
}

template <class P>
void BufferCache<P>::CollectLargeBufferFacts(std::vector<LargeBufferFact>& out) {
    constexpr u64 LargeBytes = u64{16} << 20;
    std::unordered_map<u32, u64> idle;
    for (const u64 frames : {u64{120}, u64{600}}) {
        if (frame_tick <= frames) {
            continue;
        }
        lru_cache.ForEachItemBelow(frame_tick - frames, [&](BufferId buffer_id) {
            idle[buffer_id.index] = frames;
            return false;
        });
    }
    for (const auto [buffer_id, buffer] : slot_buffers) {
        if (!buffer_id || buffer->SizeBytes() < LargeBytes) {
            continue;
        }
        LargeBufferFact fact{};
        fact.device_addr = static_cast<u64>(buffer->CpuAddr());
        fact.bytes = buffer->SizeBytes();
        fact.mapped_bytes = MappedBytesOf(buffer->CpuAddr(), buffer->SizeBytes());
        if (const auto it = idle.find(buffer_id.index); it != idle.end()) {
            fact.idle_frames = it->second;
        }
        fact.gpu_written = gpu_modified_ranges.Intersects(buffer->CpuAddr(), buffer->SizeBytes());
        out.push_back(fact);
    }
}

// DUFOLIUM_TEST_DROP_UNMAPPED_BUFFERS=1 (a test, restart): once a second, buffers of 16 MiB or
// more that no draw used for 120 frames, that hold no GPU-written data and of whose guest range
// at least a quarter (and 4 MiB) is no longer mapped by the game are deleted, up to 4 a pass.
// A buffer never shrinks when the game unmaps part of its range, so it keeps GPU memory for
// addresses that hold nothing; a later use makes a buffer over the range it needs. Same
// deletion as the idle collector (no download: no GPU-written data).
template <class P>
void BufferCache<P>::DropUnmappedBuffers() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_DROP_UNMAPPED_BUFFERS");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU,
                 "Drop idle buffers over unmapped guest memory: {} "
                 "(DUFOLIUM_TEST_DROP_UNMAPPED_BUFFERS, a test)",
                 enabled ? 1 : 0);
        return enabled;
    }();
    if (!on || frame_tick % 60 != 0 || frame_tick <= 120) {
        return;
    }
    constexpr u64 LargeBytes = u64{16} << 20;
    boost::container::small_vector<std::pair<BufferId, u64>, 4> doomed;
    lru_cache.ForEachItemBelow(frame_tick - 120, [&](BufferId buffer_id) {
        const Buffer& buffer = slot_buffers[buffer_id];
        if (buffer.SizeBytes() < LargeBytes ||
            gpu_modified_ranges.Intersects(buffer.CpuAddr(), buffer.SizeBytes())) {
            return false;
        }
        // A buffer at a start address dropped before was used and remade since (its size may
        // differ by a few pages): leave it for good, before walking its range again.
        if (const auto it = unmapped_drop_records.find(static_cast<u64>(buffer.CpuAddr()));
            it != unmapped_drop_records.end()) {
            UnmappedDropRecord& record = it->second;
            if (record.remakes == 0) {
                record.remakes = 1; // only the value changes during the walk, not the map
                ++unmapped_drop_remakes;
            }
            ++unmapped_drop_left;
            if ((unmapped_drop_left & (unmapped_drop_left - 1)) == 0) {
                LOG_INFO(HW_GPU,
                         "Left idle buffer {:#x} of {} MiB over unmapped guest memory: remade "
                         "after its drop ({} times left in all, {} remade buffers; "
                         "DUFOLIUM_TEST_DROP_UNMAPPED_BUFFERS)",
                         buffer.CpuAddr(), buffer.SizeBytes() >> 20, unmapped_drop_left,
                         unmapped_drop_remakes);
            }
            return false;
        }
        const u64 mapped = MappedBytesOf(buffer.CpuAddr(), buffer.SizeBytes());
        const u64 unmapped = buffer.SizeBytes() - (std::min)(mapped, buffer.SizeBytes());
        if (unmapped * 4 >= buffer.SizeBytes() && unmapped >= (u64{4} << 20)) {
            doomed.emplace_back(buffer_id, unmapped);
        }
        return doomed.size() == doomed.static_capacity;
    });
    for (const auto& [buffer_id, unmapped] : doomed) {
        const u64 bytes = slot_buffers[buffer_id].SizeBytes();
        const u64 key = static_cast<u64>(slot_buffers[buffer_id].CpuAddr());
        if (unmapped_drop_records.size() >= 4096) {
            unmapped_drop_records.clear(); // bounded; the back-off starts over
        }
        unmapped_drop_records[key].last_drop_frame = frame_tick;
        ++unmapped_drops;
        unmapped_drop_bytes += bytes;
        unmapped_drop_unmapped_bytes += unmapped;
        if (unmapped_drops <= 32 || unmapped_drops % 100 == 0) {
            LOG_INFO(HW_GPU,
                     "Dropped idle buffer {:#x} of {} MiB, {} MiB of its guest range unmapped "
                     "({} dropped, {} MiB, {} MiB unmapped in all; {} remade after a drop and "
                     "left, {} times; DUFOLIUM_TEST_DROP_UNMAPPED_BUFFERS)",
                     slot_buffers[buffer_id].CpuAddr(), bytes >> 20, unmapped >> 20,
                     unmapped_drops, unmapped_drop_bytes >> 20,
                     unmapped_drop_unmapped_bytes >> 20, unmapped_drop_remakes,
                     unmapped_drop_left);
        }
        DeleteBuffer(buffer_id);
    }
}

template <class P>
std::array<u64, 3> BufferCache<P>::ReleaseFinishedDeletedBuffers() {
    u64 bytes = 0;
    u64 count = 0;
    if constexpr (requires { runtime.CurrentTick(); }) {
        while (!gpu_sentenced_buffers.empty() &&
               runtime.IsFree(gpu_sentenced_buffers.front().tick)) {
            bytes += gpu_sentenced_buffers.front().bytes;
            ++count;
            gpu_sentenced_buffer_bytes -= gpu_sentenced_buffers.front().bytes;
            gpu_sentenced_buffers.pop_front();
        }
    }
    return {bytes, count, gpu_sentenced_buffer_bytes};
}

template <class P>
void BufferCache<P>::RunGarbageCollector(bool aggressive_gc, u64 idle_frames) {
    // idle_frames != 0 (DUFOLIUM_TEST_BUFFER_IDLE_COLLECT_FRAMES): a pass under the size trigger
    // over buffers unused for that many frames; aggressive_gc is false, so buffers holding
    // GPU-written data stay.
    if (idle_frames != 0 && frame_tick <= idle_frames) {
        return;
    }
    const u64 ticks_to_destroy = idle_frames != 0 ? idle_frames : aggressive_gc ? 60 : 120;
    int num_iterations = aggressive_gc ? 64 : 32;
    // Their GPU-written data is downloaded first, all with one wait for the GPU: one wait per
    // buffer stalled the GPU thread every frame on title 1 (an 8 GB GPU near its budget, no
    // per-fence downloads keeping the buffers clean), ~2.5% of its time.
    boost::container::small_vector<BufferId, 64> evicted;
    lru_cache.ForEachItemBelow(frame_tick - ticks_to_destroy, [&](BufferId buffer_id) {
        if (num_iterations == 0) {
            return true;
        }
        --num_iterations;
        // Below the critical threshold, buffers holding GPU-written data stay: evicting one
        // means downloading it first. The thresholds compare the whole device's use (mostly
        // textures) with fixed headroom, so on an 8 GB GPU the collector ran every frame once a
        // title 1 course was loaded, and the downloads were ~2.7% of the GPU thread.
        const Buffer& buffer = slot_buffers[buffer_id];
        if (!aggressive_gc && gpu_modified_ranges.Intersects(buffer.CpuAddr(), buffer.SizeBytes())) {
            return false;
        }
        evicted.push_back(buffer_id);
        return false;
    });
    if constexpr (USE_MEMORY_MAPS) {
        DownloadBuffersMemory(evicted);
    } else {
        for (const BufferId buffer_id : evicted) {
            DownloadBufferMemory(slot_buffers[buffer_id]);
        }
    }
    // Use counts (log only): idle passes, or passes at the DUFOLIUM_TEST_BUFFER_CACHE_MIB targets.
    Common::SwitchUse::Add(idle_frames != 0 ? Common::SwitchUse::Id::BufferIdleCollectFrames
                                            : Common::SwitchUse::Id::BufferCacheMib,
                           evicted.size());
    if (idle_frames != 0 && !evicted.empty()) {
        static u64 idle_buffers{}, idle_bytes{};
        static auto next_log = std::chrono::steady_clock::now();
        for (const BufferId buffer_id : evicted) {
            ++idle_buffers;
            idle_bytes += slot_buffers[buffer_id].SizeBytes();
        }
        if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
            next_log = now + std::chrono::seconds{10};
            LOG_INFO(HW_GPU,
                     "Idle buffer collect: {} buffers, {} MiB freed in all (unused for {} frames "
                     "or more; {} MiB of buffers now)",
                     idle_buffers, idle_bytes >> 20, idle_frames, buffer_bytes >> 20);
        }
    }
    for (const BufferId buffer_id : evicted) {
        DeleteBuffer(buffer_id);
    }
}

template <class P>
void BufferCache<P>::TickFrame() {
    // Homebrew console apps don't create or bind any channels, so this will be nullptr.
    if (!channel_state) {
        return;
    }
    runtime.TickFrame(slot_buffers);
    frame_created_buffers.clear();
    const u64 sticky_pages = memory_tracker.RollStickyFrame();
    native_indirect_uniforms_this_frame.clear();
    native_bank_ranges.clear();
    native_bank_page_hashes.clear();
    ++native_bank_frame;
    {
        static auto protect_log_time = std::chrono::steady_clock::now();
        static u64 logged_calls{};
        static u64 logged_bytes{};
        static u64 sticky_peak{};
        sticky_peak = (std::max)(sticky_peak, sticky_pages);
        const auto now = std::chrono::steady_clock::now();
        if (now - protect_log_time >= std::chrono::seconds{10}) {
            const double seconds = std::chrono::duration<double>(now - protect_log_time).count();
            protect_log_time = now;
            const u64 calls = Common::g_protect_calls.load(std::memory_order_relaxed);
            const u64 bytes = Common::g_protect_bytes.load(std::memory_order_relaxed);
            LOG_INFO(HW_GPU,
                     "Write protection: {:.0f} protect calls/s ({} MiB in 10 s), {} in all; {} "
                     "pages left unprotected (peak {})",
                     double(calls - logged_calls) / seconds, (bytes - logged_bytes) >> 20, calls,
                     sticky_pages, sticky_peak);
            LOG_INFO(HW_GPU,
                     "Buffers created: {:.0f}/s ({} KiB in 10 s): {} with no overlap, {} overlaps "
                     "joined, {} cut, {} at a start address created before; {} deleted in 10 s",
                     double(create_stats.creates) / seconds, create_stats.bytes >> 10,
                     create_stats.without_overlap, create_stats.overlaps_joined, create_stats.cut,
                     create_stats.same_begin_again, buffer_deletions - create_stats.deletions_logged);
            create_stats.creates = create_stats.bytes = create_stats.without_overlap = 0;
            create_stats.overlaps_joined = create_stats.cut = create_stats.same_begin_again = 0;
            create_stats.deletions_logged = buffer_deletions;
            logged_calls = calls;
            logged_bytes = bytes;
            sticky_peak = 0;
        }
    }
    if (const GeometryStats& stats = geometry_stats; frame_tick % 600 == 0 && stats.syncs != 0) {
        if (Nx2Profile::Enabled() || Nx2Perf::Verify()) {
            LOG_INFO(HW_GPU,
                     "Geometry upload scans in 600 frames: {} of {} skipped, {} verify mismatches",
                     stats.syncs_skipped, stats.syncs, stats.verify_mismatches);
        }
        geometry_stats = {};
    }
    // DUFOLIUM_PERF_STORAGE_SYNC_MEMO: its echo (only counts while it is on).
    if (frame_tick % 600 == 0 && storage_sync_stats.syncs != 0) {
        LOG_INFO(HW_GPU,
                 "Storage upload scans in 600 frames: {} of {} skipped, {} verify mismatches",
                 storage_sync_stats.skipped, storage_sync_stats.syncs,
                 storage_sync_stats.verify_mismatches);
        storage_sync_stats = {};
    }
    if (static u64 frames{}; ++frames % 600 == 0) {
        u64 total{};
        size_t count{};
        std::vector<std::pair<u64, VAddr>> largest;
        for (const auto [buffer_id, buffer] : slot_buffers) {
            total += buffer->SizeBytes();
            ++count;
            largest.emplace_back(buffer->SizeBytes(), buffer->CpuAddr());
        }
        std::partial_sort(largest.begin(), largest.begin() + std::min<size_t>(6, largest.size()),
                          largest.end(), std::greater<>{});
        LOG_INFO(HW_GPU, "Buffer cache: {} buffers {} MiB; largest {}", count, total >> 20,
                 fmt::join(largest.begin(), largest.begin() + std::min<size_t>(6, largest.size()), ", "));
    }

    // Calculate hits and shots and move hit bits to the right
    const u32 hits = std::reduce(channel_state->uniform_cache_hits.begin(),
                                 channel_state->uniform_cache_hits.end());
    const u32 shots = std::reduce(channel_state->uniform_cache_shots.begin(),
                                  channel_state->uniform_cache_shots.end());
    AdvanceUniformCacheHistory(channel_state->uniform_cache_hits);
    AdvanceUniformCacheHistory(channel_state->uniform_cache_shots);

    const bool skip_preferred = hits * 256 < shots * 251;
    channel_state->uniform_buffer_skip_cache_size = skip_preferred ? DEFAULT_SKIP_CACHE_SIZE : 0;
    // DUFOLIUM_UBO_STREAM_KIB=<n> (DUF-171 C): uniform buffers up to n KiB are always streamed
    // (copied from guest memory into fresh stream memory and bound there, the path small uniform
    // buffers take when the cache misses), instead of being synchronized into the cached buffer.
    // A synchronize into a region a draw of this command buffer already used ends the render pass
    // (vk_buffer_cache.cpp CopyBuffer: T-173, about 1,590 of 3,200 pass ends a second in town).
    static const u32 forced_stream_bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_UBO_STREAM_KIB");
        const u32 kib = value != nullptr ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 0;
        if (kib != 0) {
            LOG_INFO(HW_GPU, "Uniform buffers up to {} KiB always streamed (DUFOLIUM_UBO_STREAM_KIB)",
                     kib);
        }
        return kib * 1024;
    }();
    if (forced_stream_bytes != 0) {
        channel_state->uniform_buffer_skip_cache_size = forced_stream_bytes;
    }
    // DUFOLIUM_BIND_TIMING=1: each part's time per draw every 10 s (log only).
    if (BindTimingOn()) {
        const auto now = std::chrono::steady_clock::now();
        if (bind_timing.next_log == std::chrono::steady_clock::time_point{}) {
            VideoCommon::UniformReuseTimingState() = {};
            bind_timing = {};
            bind_timing.next_log = now + std::chrono::seconds{10};
        } else if (now >= bind_timing.next_log && bind_timing.updates != 0) {
            static constexpr std::array<const char*, static_cast<size_t>(BindPart::Count)> names{
                "update index", "update vertex", "update feedback", "update uniform",
                "update storage", "update texture", "update indirect", "update segments",
                "bind index", "bind vertex", "bind feedback", "bind indirect", "bind uniform",
                "bind storage", "bind texture", "vertex sync", "uniform cached path",
                "uniform checks before the path", "checks: touch", "checks: native bank",
                "checks: GPU-modified test", "native bank uploads", "storage: write extents",
                "storage: multi-range", "storage: touch+sync", "storage: written marks",
                "storage: runtime bind", "storage: LRU touch", "storage: sync uploads"};
            static const double tick_ns = BindTickNs();
            const double draws = static_cast<double>(bind_timing.updates);
            std::string text;
            double total = 0;
            for (size_t part = 0; part < names.size(); ++part) {
                const double ns = static_cast<double>(bind_timing.ticks[part]) * tick_ns / draws;
                total += ns;
                if (part >= BindPartsTotal) {
                    total -= ns;
                }
                if (bind_timing.ticks[part] != 0) {
                    text += fmt::format("{}{}{} {:.0f}", text.empty() ? "" : ", ",
                                        part == BindPartsTotal ? "of which: " : "", names[part], ns);
                }
            }
            {
                const auto part_ns = [&](BindPart part) {
                    return static_cast<double>(bind_timing.ticks[static_cast<size_t>(part)]) *
                           tick_ns / draws;
                };
                text += fmt::format(", storage: dirty walk + usage {:.0f}",
                                    part_ns(BindPart::StorageSync) -
                                        part_ns(BindPart::StorageTouch) -
                                        part_ns(BindPart::StorageSyncUpload));
            }
            LOG_INFO(HW_GPU, "Buffer update and bind in 10 s: {} draws, {:.0f} ns a draw ({})",
                     bind_timing.updates, total, text);
            // Small uniform binds (stream reuse) and vertex buffer syncs, per draw and per bind.
            auto& reuse = VideoCommon::UniformReuseTimingState();
            const double binds = static_cast<double>((std::max<u64>)(reuse.binds, 1));
            LOG_INFO(HW_GPU,
                     "Small uniform binds in 10 s: {} ({:.1f} a draw, {:.0f} bytes each), "
                     "{} rebound, {} compared in place; compare {:.0f} ns and copy {:.0f} ns a "
                     "draw ({:.0f} and {:.0f} ns a bind); vertex syncs {} skipped of {}; native "
                     "bank uploads {} ({} KiB), {} with the same bytes as their last upload, {} "
                     "wholly inside ranges uploaded earlier in the frame ({} KiB covered), {} of "
                     "them with every page as the frame's last upload of it left it; storage "
                     "binds {} ({} KiB each), {} uploaded ({} KiB)",
                     reuse.binds, static_cast<double>(reuse.binds) / draws,
                     static_cast<double>(reuse.bytes) / binds, reuse.rebinds, reuse.in_place,
                     static_cast<double>(reuse.compare_ticks) * tick_ns / draws,
                     static_cast<double>(reuse.copy_ticks) * tick_ns / draws,
                     static_cast<double>(reuse.compare_ticks) * tick_ns / binds,
                     static_cast<double>(reuse.copy_ticks) * tick_ns / binds,
                     bind_timing.geometry_skipped, bind_timing.geometry_syncs,
                     bind_timing.bank_uploads, bind_timing.bank_upload_bytes >> 10,
                     bind_timing.bank_uploads_same, bind_timing.bank_uploads_covered,
                     bind_timing.bank_upload_bytes_covered >> 10,
                     bind_timing.bank_uploads_covered_same, bind_timing.storage_binds,
                     (bind_timing.storage_bytes_bound /
                      (std::max<u64>)(bind_timing.storage_binds, 1)) >> 10,
                     bind_timing.storage_uploads, bind_timing.storage_upload_bytes >> 10);
            reuse = {};
            bind_timing = {};
            bind_timing.next_log = now + std::chrono::seconds{10};
        }
    }
    // DUFOLIUM_UBO_STATS=1: the binds by path every 10 s (log only).
    static const bool ubo_stats_on = [] {
        const char* const value = std::getenv("DUFOLIUM_UBO_STATS");
        return value != nullptr && value[0] == '1';
    }();
    if (ubo_stats_on) {
        ubo_stats.frames += 1;
        ubo_stats.skip_frames += channel_state->uniform_buffer_skip_cache_size != 0 ? 1 : 0;
        ubo_stats.hits += hits;
        ubo_stats.shots += shots;
        const auto now = std::chrono::steady_clock::now();
        if (ubo_stats.next_log == std::chrono::steady_clock::time_point{}) {
            ubo_stats = {};
            ubo_stats.next_log = now + std::chrono::seconds{10};
        } else if (now >= ubo_stats.next_log) {
            LOG_INFO(HW_GPU,
                     "Uniform binds in 10 s: streamed {} copied ({} KiB), {} reused; cached {} "
                     "clean, {} uploaded ({} KiB); {} binds skipped; small buffers streamed in "
                     "{} of {} frames (window hits {} of {} shots)",
                     ubo_stats.streamed_copied, ubo_stats.streamed_copied_bytes >> 10,
                     ubo_stats.streamed_reused, ubo_stats.cached_clean,
                     ubo_stats.cached_uploaded, ubo_stats.cached_uploaded_bytes >> 10,
                     ubo_stats.bind_skipped, ubo_stats.skip_frames, ubo_stats.frames,
                     ubo_stats.hits, ubo_stats.shots);
            ubo_stats = {};
            ubo_stats.next_log = now + std::chrono::seconds{10};
        }
    }

    // If we can obtain the memory info, use it instead of the estimate.
    if (runtime.CanReportMemoryUsage()) {
        total_used_memory = runtime.GetDeviceMemoryUsage();
    }
    if (gpu_memory != nullptr && gpu_memory->UsesNativeTiling()) {
        // Switch 2 titles fill the device with textures (their collector watches the budget);
        // title 1's buffers were ~200 MiB of an 8 GB GPU's ~6.8 GB in use, yet this collector
        // ran aggressively every frame on the device-wide figure, evicting up to 64 buffers (and
        // downloading the GPU-written ones, ~5% of the GPU thread) that were recreated later.
        // Collect when the buffers themselves are large. At 1 GiB it held geometry of scenes
        // long gone: title 1's title screen grew to ~0.9 GB of buffers in ten minutes.
        if (buffer_bytes >= native_collect_bytes) {
            RunGarbageCollector(buffer_bytes >= native_aggressive_bytes);
        } else {
            // DUFOLIUM_TEST_BUFFER_IDLE_COLLECT_FRAMES=<n> (off by default; 1 = 3600): under
            // the 512 MiB trigger nothing is ever deleted, so buffers of menus and past scenes
            // stay for the whole session. With it, up to 32 buffers a frame that went unused for
            // n frames are deleted, never ones holding GPU-written data.
            static const u64 idle_collect_frames = [] {
                const char* const value = std::getenv("DUFOLIUM_TEST_BUFFER_IDLE_COLLECT_FRAMES");
                u64 frames = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
                frames = frames == 1 ? 3600 : frames;
                if (frames != 0) {
                    Common::SwitchUse::Arm(Common::SwitchUse::Id::BufferIdleCollectFrames);
                }
                if (value != nullptr) {
                    LOG_INFO(HW_GPU,
                             "Idle buffer collect: {} (DUFOLIUM_TEST_BUFFER_IDLE_COLLECT_FRAMES={}"
                             "), buffers unused for {} frames, under the 512 MiB trigger",
                             frames != 0 ? "on" : "off", value, frames);
                }
                return frames;
            }();
            if (idle_collect_frames != 0) [[unlikely]] {
                RunGarbageCollector(false, idle_collect_frames);
            }
        }
    } else if (total_used_memory >= minimum_memory) {
        RunGarbageCollector(total_used_memory >= critical_memory);
    }
    DropUnmappedBuffers();
    ++frame_tick;
    if constexpr (requires { runtime.CurrentTick(); }) {
        while (!gpu_sentenced_buffers.empty() && runtime.IsFree(gpu_sentenced_buffers.front().tick)) {
            gpu_sentenced_buffer_bytes -= gpu_sentenced_buffers.front().bytes;
            gpu_sentenced_buffers.pop_front();
        }
    }
    delayed_destruction_ring.Tick();

    // Pages draws wrote: their early downloads, now that the frame's work is recorded.
    RecordEarlyDownloads();
    early_bytes_this_frame = 0;
    // Read downloads no thread waited for (the other ranges the guest read before, early ones).
    if constexpr (!IS_OPENGL) {
        if (!read_downloads.empty()) {
            (void)runtime.IsFreeNow(read_downloads.front().tick);
        }
    }
    WriteCompletedReadDownloads();
    for (auto& buffer : async_buffers_death_ring) {
        runtime.FreeDeferredStagingBuffer(buffer);
    }
    async_buffers_death_ring.clear();
}

template <class P>
void BufferCache<P>::UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size) {
    if constexpr (requires { runtime.BindMultiRangeStorageBuffer(u64{}, bool{}); }) {
        virtual_ranges.Unmap(as_id, gpu_addr, size);
    }
}

template <class P>
void BufferCache<P>::WriteMemory(DAddr device_addr, u64 size, bool keep_page_gpu_data) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    Nx2NoteListHostWrite(device_addr, size);
    // DUFOLIUM_READ_CHECK: a newer value where an early download landed, as ClearDownload
    // forgets one over GPU-modified bytes: without early downloads the write had taken the bytes
    // out of the GPU-modified ones, and the read's synchronous flush leaves them. Landed bytes
    // are no longer GPU-modified, so the write reaches no ClearDownload: written back to the
    // landed value after an upload of another, they read as GPU bytes the download missed.
    if (!early_landed.empty()) {
        ForgetEarlyLanded(device_addr, size);
    }
    // The written range lies within its pages: when they hold no GPU-written data, both lookups
    // below find nothing, so one lookup answers them.
    if (keep_page_gpu_data) {
        const DAddr page_begin = Common::AlignDown(device_addr, DEVICE_PAGESIZE);
        const DAddr page_end = Common::AlignUp(device_addr + size, DEVICE_PAGESIZE);
        if (!gpu_modified_ranges.Intersects(page_begin, page_end - page_begin)) {
            if (!Nx2Perf::Verify()) {
                memory_tracker.MarkRegionAsCpuModified(device_addr, size);
                MarkVertexBuffersStale(device_addr, size);
                return;
            }
            static std::atomic<u32> logged{};
            if (IsRegionGpuModified(device_addr, size) &&
                logged.fetch_add(1, std::memory_order_relaxed) < 64) {
                LOG_ERROR(HW_GPU, "Nx2Perf texture-writes: GPU-written data in {:#x}+{:#x} outside its pages",
                          device_addr, size);
            }
        }
    }
    if (IsRegionGpuModified(device_addr, size)) {
        ClearReplacedDownload(device_addr, size);
        gpu_modified_ranges.Subtract(device_addr, size);
    }
    // The tracker marks whole pages CPU-modified, which drops their GPU-modified state: GPU-written
    // bytes elsewhere on these pages would never be downloaded, and the page's next upload would
    // send the stale guest copy over them. Another game writes small
    // structures next to the draw arguments its compute dispatches fill in; the draws then read
    // leftover bytes as vertex counts. Download those bytes first (the CPU's own were subtracted
    // above, so they aren't overwritten).
    // Only the scheduler's owner may download (it records and submits): unmaps and other writes
    // reach this from CPU and service threads too, and submitting there raced the GPU thread's
    // own submissions (crashes in Scheduler::SubmitExecution). Those keep the old behaviour;
    // guest CPU writes come through TryCacheInvalidation, which sends such pages to the GPU thread.
    const DAddr page_begin = Common::AlignDown(device_addr, DEVICE_PAGESIZE);
    const DAddr page_end = Common::AlignUp(device_addr + size, DEVICE_PAGESIZE);
    if (keep_page_gpu_data && VideoCommon::GpuSplit::OwnsScheduler() &&
        gpu_modified_ranges.Intersects(page_begin, page_end - page_begin)) {
        // Switch 2 titles: upload the CPU's bytes into the buffer instead, so the page stays
        // GPU-owned and nothing waits for the host GPU.
        static const int forced = [] {
            const char* value = std::getenv("DUFOLIUM_INLINE_PAGE_WRITES");
            return value == nullptr ? -1 : (value[0] == '0' ? 0 : 1);
        }();
        const bool inline_writes =
            forced >= 0 ? forced == 1 : Tegra::g_nx2_ampere.load(std::memory_order_relaxed);
        if (inline_writes && IsRegionRegistered(device_addr, size)) {
            tmp_buffer.resize_destructive(size);
            device_memory.ReadBlockUnsafe(device_addr, tmp_buffer.data(), size);
            InlineMemoryImplementation(device_addr, size, tmp_buffer);
            return;
        }
        DownloadMemory(page_begin, page_end - page_begin);
    }
    memory_tracker.MarkRegionAsCpuModified(device_addr, size);
    MarkVertexBuffersStale(device_addr, size);
}

template <class P>
bool BufferCache<P>::OnCPUWrite(DAddr device_addr, u64 size) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    const bool is_dirty = IsRegionRegistered(device_addr, size);
    if (!is_dirty) {
        return false;
    }
    if (memory_tracker.IsRegionGpuModified(device_addr, size)) {
        return true;
    }
    // GPU-written bytes elsewhere on the pages: only the scheduler's owner keeps them (it uploads
    // or downloads), WriteMemory elsewhere marks the whole pages CPU-modified and loses them.
    // Collected, the write reaches WriteMemory on the GPU thread.
    if (!VideoCommon::GpuSplit::OwnsScheduler()) {
        const DAddr page_begin = Common::AlignDown(device_addr, DEVICE_PAGESIZE);
        const DAddr page_end = Common::AlignUp(device_addr + size, DEVICE_PAGESIZE);
        if (gpu_modified_ranges.Intersects(page_begin, page_end - page_begin)) {
            return true;
        }
    }
    WriteMemory(device_addr, size);
    return false;
}

/// DUFOLIUM_TEST_READBACK_COPY_BATCH (restart; on by default, "0" turns it off): a download's
/// ranges are copied to its staging buffer with one copy call per source buffer, not one per range.
inline bool ReadbackCopyBatch() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_READBACK_COPY_BATCH");
        const bool on = !(value != nullptr && value[0] == '0' && value[1] == '\0');
        LOG_INFO(HW_GPU, "Readback copies per buffer: {} (DUFOLIUM_TEST_READBACK_COPY_BATCH)",
                 on ? "batched (default)" : "one call per range (=0)");
        return on;
    }();
    return enabled;
}

/// Counter of the switch above: copy calls made and the ranges they carried.
inline void NoteReadbackCopyBatch(size_t ranges) {
    static std::atomic<u64> calls{0};
    static std::atomic<u64> total{0};
    const u64 sum = total.fetch_add(ranges, std::memory_order_relaxed) + ranges;
    const u64 n = calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1 || (n & 0x3FFF) == 0) {
        LOG_INFO(HW_GPU, "Readback copies per buffer: {} copy calls carried {} ranges", n, sum);
    }
}

template <class P>
std::optional<VideoCore::RasterizerDownloadArea> BufferCache<P>::GetFlushArea(DAddr device_addr,
                                                                              u64 size) {
    std::optional<VideoCore::RasterizerDownloadArea> area{};
    area.emplace();
    DAddr device_addr_start_aligned = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
    DAddr device_addr_end_aligned = Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE);
    area->start_address = device_addr_start_aligned;
    area->end_address = device_addr_end_aligned;
    // DUFOLIUM_READ_RUN: a read run's speculative copy over this range that has not landed yet
    // can still be discarded, so the Preflushable shortcut below waits for it to land first.
    const u64 aligned_size = device_addr_end_aligned - device_addr_start_aligned;
    const bool speculative =
        read_run_page_allowed &&
        std::ranges::any_of(read_downloads, [&](const ReadDownload& download) {
            return download.speculative_clean_ranges &&
                   download.speculative_clean_ranges->Intersects(device_addr_start_aligned,
                                                                  aligned_size);
        });
    const bool speculative_pending =
        speculative && !WriteFinishedReadDownloads(device_addr_start_aligned, aligned_size);
    if (!speculative_pending && memory_tracker.IsRegionPreflushable(device_addr, size)) {
        // Fence downloads keep it, once the first read's download is in guest memory.
        area->in_flight = std::ranges::any_of(read_downloads, [&](const ReadDownload& download) {
            return download.write_ranges.Intersects(
                device_addr_start_aligned, device_addr_end_aligned - device_addr_start_aligned);
        });
        area->preemtive = !area->in_flight;
        return area;
    }
    area->preemtive = !IsRegionGpuModified(device_addr_start_aligned,
                                           device_addr_end_aligned - device_addr_start_aligned);
    NoteReadBack(device_addr_start_aligned, device_addr_end_aligned, !area->preemtive);
    // DUFOLIUM_READ_CHECK: a read an early download serves takes a flush, which compares
    // what it finds with the GPU's bytes now.
    const bool check_early =
        ReadChecks() && EarlyDownloadServes(device_addr_start_aligned,
                                            device_addr_end_aligned - device_addr_start_aligned);
    if (!area->preemtive && !check_early && !read_downloads.empty() &&
        ReadDownloadsCover(device_addr_start_aligned,
                           device_addr_end_aligned - device_addr_start_aligned)) {
        // All of it on its way, for an earlier read or right behind its GPU write: no new copies.
        // The core took the trap, as below.
        read_trapped_ranges.Subtract(device_addr_start_aligned,
                                     device_addr_end_aligned - device_addr_start_aligned);
        if (!WriteFinishedReadDownloads(device_addr_start_aligned,
                                        device_addr_end_aligned - device_addr_start_aligned)) {
            area->in_flight = true;
            return area;
        }
        // The host GPU had run them: in guest memory now, nothing is left to wait for.
        area->preemtive = !IsRegionGpuModified(device_addr_start_aligned,
                                               device_addr_end_aligned - device_addr_start_aligned);
        if (area->preemtive) {
            return area;
        }
    }
    if (check_early) {
        area->preemtive = false;
    }
    // A preflushable mark persists and downloads later GPU writes at every fence. Native titles
    // instead keep read traps and flush on demand. A game preflushes: under NCE its CPU
    // writes and reads of a few GPU-written pages faulted ~500 times a second on a phone, each
    // waiting for the host GPU; with their writes copied back at fences most faults find the data
    // already in guest memory (TryCacheInvalidation) and wait for nothing.
    static constexpr Common::TitleKey TargetTitleId{0x17ab3805a57ee2e5ULL};
    bool preflush = !Tegra::g_nx2_ampere.load(std::memory_order_relaxed);
    if (!preflush && Settings::GetCurrentProgramID() == TargetTitleId) {
        DUFOLIUM_TITLE_PATH_ENGAGED("preflush GPU writes at fences");
        preflush = true;
    }
    if (!area->preemtive) {
        if (Nx2DownloadTrace::g_enabled) [[unlikely]] {
            Nx2DownloadTrace::Marked(device_addr_start_aligned,
                                     device_addr_end_aligned - device_addr_start_aligned, preflush);
        }
        if (preflush) {
            memory_tracker.MarkRegionAsPreflushable(
                device_addr_start_aligned, device_addr_end_aligned - device_addr_start_aligned);
        } else {
            if constexpr (USE_MEMORY_MAPS) {
                cpu_read_ranges.Add(area->start_address, area->end_address - area->start_address);
                download_cpu_read_ranges = true;
            }
            // The core consumed this trap before GetFlushArea. Forget it so the next GPU write
            // really rearms the core instead of being skipped by the deduplication cache.
            read_trapped_ranges.Subtract(
                device_addr_start_aligned, device_addr_end_aligned - device_addr_start_aligned);
        }
    } else {
        // The core keeps this area and has no mark. The next GPU write here must arm the range
        // again, which ends the area and sets the trap.
        read_trapped_ranges.Subtract(device_addr_start_aligned,
                                     device_addr_end_aligned - device_addr_start_aligned);
    }
    return area;
}

template <class P>
void BufferCache<P>::DownloadMemory(DAddr device_addr, u64 size) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    if constexpr (USE_MEMORY_MAPS) {
        if (download_cpu_read_ranges) {
            download_cpu_read_ranges = false;
            boost::container::small_vector<std::pair<DAddr, u64>, 16> ranges{{device_addr, size}};
            cpu_read_ranges.ForEach([&](DAddr lower, DAddr upper) {
                gpu_modified_ranges.ForEachInRange(lower, upper - lower,
                                                   [&](DAddr start, DAddr end) {
                                                       ranges.emplace_back(start, end - start);
                                                   });
            });
            DownloadRangesMemory(ranges);
            return;
        }
    }
    ForEachBufferInRange(device_addr, size, [&](BufferId, Buffer& buffer) {
        const DAddr start = (std::max)(device_addr, buffer.CpuAddr());
        const DAddr end = (std::min)(device_addr + size, buffer.CpuAddr() + buffer.SizeBytes());
        if (start < end) {
            DownloadBufferMemory(buffer, start, end - start);
        }
    });
}

template <class P>
void BufferCache<P>::DownloadRangesMemory(std::span<const std::pair<DAddr, u64>> ranges) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    constexpr bool has_mapped = requires(Buffer& buffer) { buffer.Mapped(); };
    if constexpr (!USE_MEMORY_MAPS) {
        for (const auto& [device_addr, size] : ranges) {
            DownloadMemory(device_addr, size);
        }
    } else {
        struct Download {
            BufferId buffer_id;
            BufferCopy copy;
        };
        boost::container::small_vector<Download, 16> staged;
        boost::container::small_vector<Download, 16> mapped;
        u64 total_size_bytes = 0;
        for (const auto& [device_addr, size] : ranges) {
            ForEachBufferInRange(device_addr, size, [&](BufferId buffer_id, Buffer& buffer) {
                const DAddr buffer_addr = buffer.CpuAddr();
                const DAddr begin = (std::max)(device_addr, buffer_addr);
                const DAddr end = (std::min)(device_addr + size, buffer_addr + buffer.SizeBytes());
                if (begin >= end) {
                    return;
                }
                bool is_mapped = false;
                if constexpr (has_mapped) {
                    is_mapped = !buffer.Mapped().empty();
                }
                memory_tracker.ForEachDownloadRangeAndClear(
                    begin, end - begin, [&](u64 device_addr_out, u64 range_size) {
                        gpu_modified_ranges.ForEachInRange(
                            device_addr_out, range_size, [&](DAddr start, DAddr range_end) {
                                const BufferCopy copy{
                                    .src_offset = start - buffer_addr,
                                    .dst_offset = total_size_bytes,
                                    .size = range_end - start,
                                };
                                if (is_mapped) {
                                    mapped.push_back({buffer_id, copy});
                                    return;
                                }
                                staged.push_back({buffer_id, copy});
                                total_size_bytes += Common::AlignUp(range_end - start, 64);
                            });
                        ClearReplacedDownload(device_addr_out, range_size);
                        gpu_modified_ranges.Subtract(device_addr_out, range_size);
                    });
            });
        }
        if (staged.empty() && mapped.empty()) {
            return;
        }
        // Once the host GPU ran the copies: the CPU writes collected meanwhile keep their bytes
        // too.
        const auto land = [&](const Async_Buffer* staging) {
            DAddr landing_begin = ~DAddr{0};
            DAddr landing_end = 0;
            const auto cover = [&](const Download& download) {
                const DAddr address =
                    slot_buffers[download.buffer_id].CpuAddr() + download.copy.src_offset;
                landing_begin = (std::min)(landing_begin, address);
                landing_end = (std::max)(landing_end, address + download.copy.size);
            };
            std::ranges::for_each(staged, cover);
            std::ranges::for_each(mapped, cover);
            const VideoCore::DownloadLanding landing{landing_begin, landing_end};
            const Common::RangeSet<DAddr> cpu_written = PendingCpuWriteRanges();
            if (staging != nullptr) {
                for (const Download& download : staged) {
                    WriteDownloadedMemory(
                        cpu_written,
                        slot_buffers[download.buffer_id].CpuAddr() + download.copy.src_offset,
                        staging->mapped_span.data() + (download.copy.dst_offset - staging->offset),
                        download.copy.size);
                }
            }
            if constexpr (has_mapped) {
                for (const Download& download : mapped) {
                    Buffer& buffer = slot_buffers[download.buffer_id];
                    WriteDownloadedMemory(cpu_written, buffer.CpuAddr() + download.copy.src_offset,
                                          buffer.Mapped().data() + download.copy.src_offset,
                                          download.copy.size);
                }
            }
        };
        if (staged.empty()) {
            if constexpr (has_mapped) {
                if constexpr (requires { runtime.WaitForHostRead(u64{}); }) {
                    u64 last_use = 0;
                    for (const Download& download : mapped) {
                        const Buffer& buffer = slot_buffers[download.buffer_id];
                        last_use = (std::max)({last_use, buffer.LastGpuWriteTick(),
                                               buffer.getWriteTick()});
                    }
                    runtime.WaitForHostRead(last_use, std::source_location::current());
                } else {
                    runtime.FinishForHostRead();
                }
            }
            land(nullptr);
        } else {
            auto staging = runtime.DownloadStagingBuffer(total_size_bytes);
            if (ReadbackCopyBatch()) {
                // One copy call per source buffer instead of one per range.
                std::ranges::stable_sort(staged, {}, [](const Download& download) {
                    return download.buffer_id.index;
                });
                boost::container::small_vector<BufferCopy, 16> buffer_copies;
                for (size_t i = 0; i < staged.size();) {
                    const BufferId buffer_id = staged[i].buffer_id;
                    Buffer& buffer = slot_buffers[buffer_id];
                    buffer_copies.clear();
                    while (i < staged.size() && staged[i].buffer_id == buffer_id) {
                        Download& download = staged[i++];
                        download.copy.dst_offset += staging.offset;
                        buffer.MarkUsage(download.copy.src_offset, download.copy.size);
                        buffer_copies.push_back(download.copy);
                    }
                    NoteReadbackCopyBatch(buffer_copies.size());
                    runtime.CopyBuffer(staging.buffer, buffer, buffer_copies, true);
                }
            } else {
                for (Download& download : staged) {
                    download.copy.dst_offset += staging.offset;
                    Buffer& buffer = slot_buffers[download.buffer_id];
                    buffer.MarkUsage(download.copy.src_offset, download.copy.size);
                    runtime.CopyBuffer(staging.buffer, buffer, std::span{&download.copy, 1}, true);
                }
            }
            if constexpr (has_mapped) {
                runtime.FinishForHostRead();
            } else {
                runtime.Finish();
            }
            land(&staging);
        }
    }
}

template <class P>
void BufferCache<P>::DownloadMemoryForRead(DAddr device_addr, u64 size) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    if constexpr (IS_OPENGL || !USE_MEMORY_MAPS) {
        DownloadMemory(device_addr, size);
    } else {
        WriteCompletedReadDownloads();
        // Early downloads still to record are of older writes: they go first.
        RecordEarlyDownloads();
        // The ranges DownloadMemory takes: the guest CPU soon reads those it read before too.
        boost::container::small_vector<std::pair<DAddr, u64>, 16> ranges{{device_addr, size}};
        if (download_cpu_read_ranges) {
            download_cpu_read_ranges = false;
            cpu_read_ranges.ForEach([&](DAddr lower, DAddr upper) {
                gpu_modified_ranges.ForEachInRange(
                    lower, upper - lower,
                    [&](DAddr start, DAddr end) { ranges.emplace_back(start, end - start); });
            });
        }
        const std::array own{std::pair<DAddr, u64>{device_addr, size}};
        const auto extra = AdjacentReadRanges(device_addr, size);
        RecordReadDownload(ranges, own, false, extra);
    }
}

template <class P>
auto BufferCache<P>::AdjacentReadRanges(DAddr addr, u64 size)
    -> std::array<std::pair<DAddr, u64>, 2> {
    constexpr u64 MaxRunBytes = 256_KiB;
    if (!read_run_page_allowed || size == 0 || !IsRegionGpuModified(addr, size)) {
        return {};
    }
    const DAddr begin = Common::AlignDown(addr, DEVICE_PAGESIZE);
    const DAddr end = Common::AlignUp(addr + size, DEVICE_PAGESIZE);
    if (end - begin >= MaxRunBytes) {
        return {};
    }
    const BufferId id = page_table[begin >> CACHING_PAGEBITS];
    if (!id) {
        return {};
    }
    const Buffer& buffer = slot_buffers[id];
    const DAddr buffer_begin = buffer.CpuAddr();
    const DAddr buffer_end = buffer_begin + buffer.SizeBytes();
    if (begin < buffer_begin || end > buffer_end) {
        return {};
    }

    const auto pending = PendingCpuWriteRanges();
    const auto eligible = [&](DAddr page) {
        return gpu_modified_ranges.Intersects(page, DEVICE_PAGESIZE) &&
               memory_tracker.IsRegionGpuModified(page, DEVICE_PAGESIZE) &&
               !memory_tracker.IsRegionCpuModified(page, DEVICE_PAGESIZE) &&
               !memory_tracker.IsRegionPreflushable(page, DEVICE_PAGESIZE) &&
               !pending.Intersects(page, DEVICE_PAGESIZE) &&
               read_run_page_allowed(page, DEVICE_PAGESIZE);
    };
    DAddr run_begin = begin;
    DAddr run_end = end;
    while (run_end - run_begin < MaxRunBytes && buffer_end - run_end >= DEVICE_PAGESIZE &&
           eligible(run_end)) {
        run_end += DEVICE_PAGESIZE;
    }
    while (run_end - run_begin < MaxRunBytes && run_begin - buffer_begin >= DEVICE_PAGESIZE &&
           eligible(run_begin - DEVICE_PAGESIZE)) {
        run_begin -= DEVICE_PAGESIZE;
    }
    if (const u64 added = (run_end - end) + (begin - run_begin); added != 0) {
        // Use counter (this runs on the GPU thread only): the 1st, 2nd, 4th ... read with a run.
        static u64 runs{}, run_bytes{};
        ++runs;
        run_bytes += added;
        if ((runs & (runs - 1)) == 0) {
            LOG_INFO(HW_GPU,
                     "DUFOLIUM_READ_RUN: {} reads took adjacent pages too so far, {} KiB added",
                     runs, run_bytes >> 10);
        }
    }
    return {{{end, run_end - end}, {run_begin, begin - run_begin}}};
}

template <class P>
void BufferCache<P>::RecordReadDownload(std::span<const std::pair<DAddr, u64>> ranges,
                                        std::span<const std::pair<DAddr, u64>> own, bool early,
                                        std::span<const std::pair<DAddr, u64>> extra) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        struct Copy {
            BufferId buffer_id;
            BufferCopy copy;
        };
        boost::container::small_vector<Copy, 16> copies;
        ReadDownload download;
        download.early = early;
        u64 total_size_bytes = 0;
        const auto add_copy = [&](BufferId buffer_id, DAddr buffer_addr, DAddr begin, DAddr end,
                                  bool speculative) {
            copies.push_back({buffer_id, BufferCopy{
                                             .src_offset = begin - buffer_addr,
                                             .dst_offset = total_size_bytes,
                                             .size = end - begin,
                                         }});
            total_size_bytes += Common::AlignUp(end - begin, 64);
            download.write_ranges.Add(begin, end - begin);
            if (speculative) {
                if (!download.speculative_clean_ranges) {
                    download.speculative_clean_ranges.emplace();
                }
                download.speculative_clean_ranges->Add(begin, end - begin);
            } else {
                download.clean_ranges.Add(begin, end - begin);
                read_download_ranges.Add(begin, end - begin);
            }
        };
        // DUFOLIUM_READ_CHECK: what a synchronous flush (DownloadRangesMemory) copies for
        // the read itself.
        std::unique_ptr<ReadCheck> check;
        boost::container::small_vector<Copy, 16> check_copies;
        u64 check_size = 0;
        const u64 check_every = read_check.every != 0 ? read_check.every : ReadCheckEvery();
        if (check_every != 0 && read_check.next++ % check_every == 0) {
            check = std::make_unique<ReadCheck>();
            check->read_begin = ~DAddr{0};
            for (const auto& [own_addr, own_size] : own) {
                check->read_begin = (std::min)(check->read_begin, own_addr);
                check->read_end = (std::max)(check->read_end, own_addr + own_size);
            }
            check->early = early;
            for (const auto& [own_addr, own_size] : own) {
                ForEachBufferInRange(own_addr, own_size, [&](BufferId buffer_id, Buffer& buffer) {
                    const DAddr buffer_addr = buffer.CpuAddr();
                    const DAddr begin = (std::max)(own_addr, buffer_addr);
                    const DAddr end =
                        (std::min)(own_addr + own_size, buffer_addr + buffer.SizeBytes());
                    if (begin >= end) {
                        return;
                    }
                    memory_tracker.ForEachDownloadRange(
                        begin, end - begin, false, [&](u64 run_addr, u64 run_size) {
                            gpu_modified_ranges.ForEachInRange(
                                run_addr, run_size, [&](DAddr start, DAddr range_end) {
                                    check_copies.push_back(
                                        {buffer_id, BufferCopy{
                                                        .src_offset = start - buffer_addr,
                                                        .dst_offset = check_size,
                                                        .size = range_end - start,
                                                    }});
                                    check_size += Common::AlignUp(range_end - start, 64);
                                });
                        });
                });
            }
        }
        boost::container::small_vector<std::pair<DAddr, DAddr>, 8> gaps;
        const auto record_range = [&](DAddr range_addr, u64 range_size, bool speculative) {
            ForEachBufferInRange(range_addr, range_size, [&](BufferId buffer_id, Buffer& buffer) {
                const DAddr buffer_addr = buffer.CpuAddr();
                const DAddr begin = (std::max)(range_addr, buffer_addr);
                const DAddr end =
                    (std::min)(range_addr + range_size, buffer_addr + buffer.SizeBytes());
                if (begin >= end) {
                    return;
                }
                // The bytes DownloadRangesMemory takes, but they stay GPU-modified until they
                // are in guest memory (WriteReadDownloads).
                memory_tracker.ForEachDownloadRange(
                    begin, end - begin, false, [&](u64 run_addr, u64 run_size) {
                        gpu_modified_ranges.ForEachInRange(
                            run_addr, run_size, [&](DAddr start, DAddr range_end) {
                                // Skip bytes a required copy already brings. Speculative copies
                                // can be discarded and cannot stand in for a required copy.
                                gaps.clear();
                                DAddr next = start;
                                read_download_ranges.ForEachInRange(
                                    start, range_end - start, [&](DAddr lower, DAddr upper) {
                                        if (lower > next) {
                                            gaps.emplace_back(next, lower);
                                        }
                                        next = (std::max)(next, upper);
                                    });
                                if (next < range_end) {
                                    gaps.emplace_back(next, range_end);
                                }
                                for (const auto& [gap_begin, gap_end] : gaps) {
                                    add_copy(buffer_id, buffer_addr, gap_begin, gap_end,
                                             speculative);
                                }
                            });
                        // The downloads taken at fences are older: they must not land over these.
                        if (!speculative) {
                            ClearFenceDownloads(run_addr, run_size);
                        }
                    });
            });
        };
        for (const auto& [range_addr, range_size] : ranges) {
            record_range(range_addr, range_size, false);
        }
        download.first_extra_copy = copies.size();
        if (!copies.empty()) {
            for (const auto& [range_addr, range_size] : extra) {
                if (range_size != 0) {
                    record_range(range_addr, range_size, true);
                }
            }
        }
        if (check) {
            // Each byte a synchronous flush copies is in this download or an earlier one (kept).
            for (const Copy& entry : check_copies) {
                const DAddr start = slot_buffers[entry.buffer_id].CpuAddr() + entry.copy.src_offset;
                Common::RangeSet<DAddr> rest;
                rest.Add(start, entry.copy.size);
                const auto take_out = [&](const Common::RangeSet<DAddr>& taken, bool earlier_one) {
                    taken.ForEachInRange(start, entry.copy.size, [&](DAddr lower, DAddr upper) {
                        if (earlier_one) {
                            rest.ForEachInRange(lower, upper - lower, [&](DAddr from, DAddr to) {
                                check->kept.Add(from, to - from);
                            });
                        }
                        rest.Subtract(lower, upper - lower);
                    });
                };
                take_out(download.write_ranges, false);
                for (const ReadDownload& earlier : read_downloads) {
                    take_out(earlier.write_ranges, true);
                }
                rest.ForEach([&](DAddr lower, DAddr upper) {
                    if (read_check.logged++ < 16) {
                        LOG_ERROR(HW_GPU,
                                  "Read download check: {:#x}+{:#x} of the {} [{:#x}, {:#x}) is "
                                  "GPU-modified but no download brings it",
                                  lower, upper - lower, early ? "early download" : "read",
                                  own.front().first, own.back().first + own.back().second);
                    }
                    read_check.uncovered += upper - lower;
                });
            }
        }
        // DUFOLIUM_READ_CHECK: what early downloads brought to the read's pages before it
        // came. No longer GPU-modified, they are compared as they landed.
        struct LandedCopy {
            u64 offset; ///< In the check's staging, past its own offset
            std::vector<u8> as_landed;
        };
        boost::container::small_vector<LandedCopy, 4> landed_copies;
        if (check && !early && !early_landed.empty()) {
            const auto add_landed = [&](DAddr lower, DAddr upper, const u8* as_landed) {
                ForEachBufferInRange(lower, upper - lower, [&](BufferId buffer_id, Buffer& buffer) {
                    const DAddr buffer_addr = buffer.CpuAddr();
                    const DAddr begin = (std::max)(lower, buffer_addr);
                    const DAddr end = (std::min)(upper, buffer_addr + buffer.SizeBytes());
                    if (begin >= end) {
                        return;
                    }
                    const u8* const bytes = as_landed + (begin - lower);
                    landed_copies.push_back(
                        {check_size, std::vector<u8>(bytes, bytes + (end - begin))});
                    check_copies.push_back({buffer_id, BufferCopy{
                                                           .src_offset = begin - buffer_addr,
                                                           .dst_offset = check_size,
                                                           .size = end - begin,
                                                       }});
                    check_size += Common::AlignUp(end - begin, 64);
                    check->kept.Add(begin, end - begin);
                    check->landed.Add(begin, end - begin);
                });
            };
            for (const auto& [own_addr, own_size] : own) {
                TakeEarlyLanded(own_addr, own_size, add_landed);
            }
        }
        // DUFOLIUM_READ_CHECK: a check whose read's bytes other downloads bring is a download of its own.
        const bool check_only = !early && copies.empty() && check && !check_copies.empty();
        if (copies.empty() && !check_only) {
            return;
        }
        if (!copies.empty()) {
            auto staging = runtime.DownloadStagingBuffer(total_size_bytes, true);
            const bool batch = ReadbackCopyBatch();
            for (Copy& entry : copies) {
                Buffer& buffer = slot_buffers[entry.buffer_id];
                entry.copy.dst_offset += staging.offset;
                buffer.MarkUsage(entry.copy.src_offset, entry.copy.size);
                // Mapped buffers too: the GPU thread's later work may write them before the copy
                // is read.
                if (!batch) {
                    runtime.CopyBuffer(staging.buffer, buffer, std::span{&entry.copy, 1}, true);
                }
                download.copies.push_back(BufferCopy{
                    .src_offset = buffer.CpuAddr() + entry.copy.src_offset,
                    .dst_offset = entry.copy.dst_offset,
                    .size = entry.copy.size,
                });
            }
            if (batch) {
                // One copy call per source buffer; download.copies keeps the order above.
                boost::container::small_vector<Copy, 16> by_buffer{copies.begin(), copies.end()};
                std::ranges::stable_sort(by_buffer, {},
                                         [](const Copy& entry) { return entry.buffer_id.index; });
                boost::container::small_vector<BufferCopy, 16> buffer_copies;
                for (size_t i = 0; i < by_buffer.size();) {
                    const BufferId buffer_id = by_buffer[i].buffer_id;
                    Buffer& buffer = slot_buffers[buffer_id];
                    buffer_copies.clear();
                    while (i < by_buffer.size() && by_buffer[i].buffer_id == buffer_id) {
                        buffer_copies.push_back(by_buffer[i++].copy);
                    }
                    NoteReadbackCopyBatch(buffer_copies.size());
                    runtime.CopyBuffer(staging.buffer, buffer, buffer_copies, true);
                }
            }
            download.staging = staging;
        }
        if (check && !check_copies.empty()) {
            // The same bytes again, from the same point of the GPU's work: what a synchronous
            // flush would have written.
            check->staging = runtime.DownloadStagingBuffer(check_size, true);
            for (Copy& entry : check_copies) {
                Buffer& buffer = slot_buffers[entry.buffer_id];
                entry.copy.dst_offset += check->staging.offset;
                buffer.MarkUsage(entry.copy.src_offset, entry.copy.size);
                runtime.CopyBuffer(check->staging.buffer, buffer, std::span{&entry.copy, 1}, true);
                check->copies.push_back(BufferCopy{
                    .src_offset = buffer.CpuAddr() + entry.copy.src_offset,
                    .dst_offset = entry.copy.dst_offset,
                    .size = entry.copy.size,
                });
                if (check_only) {
                    check->own.Add(buffer.CpuAddr() + entry.copy.src_offset, entry.copy.size);
                }
            }
            if (!check->kept.Empty()) {
                check->landed_bytes.resize(check_size);
            }
            for (const LandedCopy& landed : landed_copies) {
                std::ranges::copy(landed.as_landed, check->landed_bytes.data() + landed.offset);
            }
            ++(early ? read_check.early_recorded
                     : (check_only ? read_check.alone_recorded : read_check.reads_recorded));
            download.check = std::move(check);
        }
        // A read waits for its copies; an early download's go with the next submission.
        download.tick = early ? runtime.QueueForHostRead() : runtime.SubmitForHostRead();
        if (early) {
            ++pending_early_downloads;
            early_bytes_this_frame += total_size_bytes;
        }
        read_downloads.push_back(std::move(download));
        VideoCore::g_read_downloads.fetch_add(1, std::memory_order_release);
    }
}

template <class P>
std::optional<u64> BufferCache<P>::FinishReadDownloads(DAddr device_addr, u64 size) {
    if constexpr (!IS_OPENGL) {
        std::unique_lock lock{mutex};
        // The newest one over the range: those before it are written first.
        std::optional<u64> tick;
        const bool finished_only = VideoCore::AsyncReadback::t_finished_reads_only;
        if (finished_only) {
            VideoCore::AsyncReadback::g_fence_read_checks.fetch_add(1, std::memory_order_relaxed);
        }
        for (const ReadDownload& download : read_downloads) {
            // DUFOLIUM_READ_CHECK: a check alone is waited for too, as its read's download.
            if (download.write_ranges.Intersects(device_addr, size) ||
                (download.check && download.check->own.Intersects(device_addr, size))) {
                if (finished_only && !runtime.IsFree(download.tick)) {
                    VideoCore::AsyncReadback::g_fence_read_skips.fetch_add(
                        1, std::memory_order_relaxed);
                    continue; // DUFOLIUM_FENCE_FINISHED_READS
                }
                tick = download.tick;
            }
        }
        if (!tick) {
            return std::nullopt;
        }
        u64 waited = 0;
        if (!runtime.IsFree(*tick)) {
            lock.unlock();
            const u64 wait_start = VideoCore::AsyncReadback::Now();
            runtime.WaitForHostRead(*tick, std::source_location::current());
            waited = (std::max)(VideoCore::AsyncReadback::Now() - wait_start, u64{1});
            VideoCore::AsyncReadback::CountHostWait(waited);
            lock.lock();
        }
        WriteReadDownloads(*tick, VideoCore::AsyncReadback::t_reading
                                      ? VideoCore::AsyncReadback::Landing::Reader
                                      : VideoCore::AsyncReadback::Landing::GpuSideWrite);
        return waited;
    }
    return std::nullopt;
}

template <class P>
void BufferCache<P>::OutdateReadDownloads(DAddr device_addr, u64 size) {
    // DUFOLIUM_READ_CHECK: the GPU's copy gets newer bytes where an early download landed,
    // which no read compares. A query result copy (SyncValues) is no GPU write the cache records:
    // a synchronous flush doesn't download it, and guest memory gets the result once the query
    // cache writes it there. MarkWrittenBuffer's bytes are GPU-modified from now on, which
    // TakeEarlyLanded leaves out, and every way out of that forgets them too.
    if (!early_landed.empty()) {
        ForgetEarlyLanded(device_addr, size);
    }
    // The bytes stay GPU-modified when the downloads land, so a later read downloads them.
    if (!read_downloads.empty()) {
        for (ReadDownload& download : read_downloads) {
            download.clean_ranges.Subtract(device_addr, size);
            if (download.speculative_clean_ranges) {
                download.speculative_clean_ranges->ForEachInRange(
                    device_addr, size, [&](DAddr lower, DAddr upper) {
                        download.write_ranges.Subtract(lower, upper - lower);
                    });
                download.speculative_clean_ranges->Subtract(device_addr, size);
            }
        }
        read_download_ranges.Subtract(device_addr, size);
    }
}

template <class P>
bool BufferCache<P>::WriteFinishedReadDownloads(DAddr device_addr, u64 size) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    if constexpr (!IS_OPENGL) {
        std::optional<u64> tick;
        for (const ReadDownload& download : read_downloads) {
            if (download.write_ranges.Intersects(device_addr, size)) {
                tick = download.tick;
            }
        }
        if (!tick || !runtime.IsFreeNow(*tick)) {
            return false;
        }
        WriteReadDownloads(*tick);
        return true;
    } else {
        return false;
    }
}

template <class P>
void BufferCache<P>::NoteWorkRecorded(bool dispatch) {
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        if (dispatch) {
            // Outside any render pass: the copies go right behind the dispatch.
            RecordEarlyDownloads();
        }
        // Early downloads the host GPU ran go to guest memory, where their reads then find them.
        // Asking the host GPU is a call: after each dispatch, and every few draws.
        if (pending_early_downloads != 0 && (dispatch || ++early_landing_checks % 32 == 0) &&
            runtime.IsFreeNow(read_downloads.front().tick)) {
            WriteCompletedReadDownloads();
        }
    }
}

template <class P>
void BufferCache<P>::NoteReadBack(DAddr begin, DAddr end, bool gpu_modified) {
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        if (!gpu_modified && read_back_pages.empty()) {
            return;
        }
        for (DAddr page = begin; page < end; page += DEVICE_PAGESIZE) {
            auto it = std::ranges::lower_bound(read_back_pages, page, {}, &ReadBackPage::page);
            if (it == read_back_pages.end() || it->page != page) {
                // Learned from reads that find GPU writes.
                if (!gpu_modified) {
                    continue;
                }
                if (read_back_pages.size() >= MaxReadBackPages) {
                    // The page whose writes were read longest ago makes room.
                    read_back_pages.erase(
                        std::ranges::min_element(read_back_pages, {}, &ReadBackPage::last_read));
                    it = std::ranges::lower_bound(read_back_pages, page, {}, &ReadBackPage::page);
                }
                it = read_back_pages.insert(it, ReadBackPage{.page = page, .written = true});
                read_back_first.store(read_back_pages.front().page, std::memory_order_release);
                read_back_last.store(read_back_pages.back().page, std::memory_order_release);
            }
            if (!it->written) {
                // Nothing new since its last read.
                continue;
            }
            it->written = false;
            it->unread_writes = 0;
            it->reads = (std::min)(static_cast<u16>(it->reads + 1), EarlyAfterReads);
            it->last_read = ++read_back_reads;
        }
    }
}

template <class P>
bool BufferCache<P>::NoteReportPending(DAddr device_addr, u64 size) {
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        const DAddr page = Common::AlignDown(device_addr, DEVICE_PAGESIZE);
        if (std::ranges::binary_search(read_back_pages, page, {}, &ReadBackPage::page)) {
            pending_reports.push_back({device_addr, size, false});
            return true;
        }
    }
    return false;
}

template <class P>
void BufferCache<P>::FinishReport(DAddr device_addr, u64 size) {
    const auto it = std::ranges::find_if(pending_reports, [&](const PendingReport& report) {
        return report.addr == device_addr && report.size == size;
    });
    if (it != pending_reports.end()) {
        pending_reports.erase(it);
    }
}

template <class P>
void BufferCache<P>::NoteReadBackWrite(DAddr device_addr, u64 size) {
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        for (PendingReport& report : pending_reports) {
            if (report.addr < device_addr + size && device_addr < report.addr + report.size) {
                report.rewritten = true;
            }
        }
        if (read_back_pages.empty()) {
            return;
        }
        const DAddr end = device_addr + size;
        for (auto it = std::ranges::lower_bound(read_back_pages,
                                                Common::AlignDown(device_addr, DEVICE_PAGESIZE), {},
                                                &ReadBackPage::page);
             it != read_back_pages.end() && it->page < end; ++it) {
            it->written = true;
            if (it->unread_writes < MaxUnreadWrites) {
                ++it->unread_writes;
            } else {
                // The guest no longer reads it after its writes.
                it->reads = 0;
            }
            if (it->reads >= EarlyAfterReads &&
                std::ranges::find(early_pages, it->page) == early_pages.end()) {
                early_pages.push_back(it->page);
            }
        }
    }
}

template <class P>
void BufferCache<P>::RecordEarlyDownloads() {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        if (early_pages.empty()) {
            return;
        }
        boost::container::small_vector<std::pair<DAddr, u64>, 8> pages;
        for (const DAddr page : early_pages) {
            pages.emplace_back(page, DEVICE_PAGESIZE);
        }
        early_pages.clear();
        // Bounded: past it, the reads of these pages flush on demand.
        if (pending_early_downloads >= MaxPendingEarlyDownloads ||
            early_bytes_this_frame >= EarlyBytesPerFrame) {
            return;
        }
        RecordReadDownload(pages, pages, true);
    }
}

template <class P>
bool BufferCache<P>::EarlyDownloadServes(DAddr device_addr, u64 size) const {
    if (std::ranges::any_of(read_downloads, [&](const ReadDownload& download) {
            return download.early && download.write_ranges.Intersects(device_addr, size);
        })) {
        return true;
    }
    for (DAddr page = Common::AlignDown(device_addr, DEVICE_PAGESIZE); page < device_addr + size;
         page += DEVICE_PAGESIZE) {
        const auto it = early_landed.find(page);
        if (it != early_landed.end() && it->second.bytes.Intersects(device_addr, size)) {
            return true;
        }
    }
    return false;
}

template <class P>
void BufferCache<P>::NoteEarlyLanded(const ReadDownload& download,
                                     const Common::RangeSet<DAddr>& cpu_written) {
    // Pages no read came for since keep theirs until a download lands there. Bounded: past it,
    // their reads are not compared.
    if (early_landed.size() >= 4 * MaxReadBackPages) {
        early_landed.clear();
    }
    download.clean_ranges.ForEach([&](DAddr start, DAddr end) {
        Common::RangeSet<DAddr> landed;
        landed.Add(start, end - start);
        cpu_written.ForEachInRange(start, end - start, [&](DAddr lower, DAddr upper) {
            landed.Subtract(lower, upper - lower);
        });
        landed.ForEach([&](DAddr lower, DAddr upper) {
            for (DAddr page = Common::AlignDown(lower, DEVICE_PAGESIZE); page < upper;
                 page += DEVICE_PAGESIZE) {
                const DAddr from = (std::max)(lower, page);
                const DAddr to = (std::min)(upper, page + DEVICE_PAGESIZE);
                EarlyLanded& entry = early_landed[page];
                entry.as_landed.resize(DEVICE_PAGESIZE);
                device_memory.ReadBlockUnsafe(from, entry.as_landed.data() + (from - page),
                                              to - from);
                entry.bytes.Add(from, to - from);
            }
        });
    });
}

template <class P>
template <typename Func>
void BufferCache<P>::TakeEarlyLanded(DAddr device_addr, u64 size, Func&& func) {
    for (DAddr page = Common::AlignDown(device_addr, DEVICE_PAGESIZE); page < device_addr + size;
         page += DEVICE_PAGESIZE) {
        const auto it = early_landed.find(page);
        if (it == early_landed.end()) {
            continue;
        }
        Common::RangeSet<DAddr> taken;
        it->second.bytes.ForEachInRange(
            device_addr, size, [&](DAddr lower, DAddr upper) { taken.Add(lower, upper - lower); });
        // A newer GPU write's bytes are the read's own again.
        gpu_modified_ranges.ForEachInRange(page, DEVICE_PAGESIZE, [&](DAddr lower, DAddr upper) {
            taken.Subtract(lower, upper - lower);
        });
        taken.ForEach([&](DAddr lower, DAddr upper) {
            func(lower, upper, it->second.as_landed.data() + (lower - page));
            it->second.bytes.Subtract(lower, upper - lower);
        });
        if (it->second.bytes.Empty()) {
            early_landed.erase(it);
        }
    }
}

template <class P>
void BufferCache<P>::ForgetRewrittenEarlyLanded(DAddr device_addr, u64 size) {
    std::array<u8, DEVICE_PAGESIZE> guest;
    for (DAddr page = Common::AlignDown(device_addr, DEVICE_PAGESIZE); page < device_addr + size;
         page += DEVICE_PAGESIZE) {
        const auto it = early_landed.find(page);
        if (it == early_landed.end()) {
            continue;
        }
        EarlyLanded& entry = it->second;
        Common::RangeSet<DAddr> rewritten;
        entry.bytes.ForEachInRange(device_addr, size, [&](DAddr lower, DAddr upper) {
            const u64 length = upper - lower;
            device_memory.ReadBlockUnsafe(lower, guest.data(), length);
            const u8* const landed = entry.as_landed.data() + (lower - page);
            for (u64 i = 0; i < length;) {
                if (guest[i] == landed[i]) {
                    ++i;
                    continue;
                }
                u64 end = i + 1;
                while (end < length && guest[end] != landed[end]) {
                    ++end;
                }
                rewritten.Add(lower + i, end - i);
                i = end;
            }
        });
        rewritten.ForEach(
            [&](DAddr lower, DAddr upper) { entry.bytes.Subtract(lower, upper - lower); });
        if (entry.bytes.Empty()) {
            early_landed.erase(it);
        }
    }
}

template <class P>
void BufferCache<P>::ForgetEarlyLanded(DAddr device_addr, u64 size) {
    for (DAddr page = Common::AlignDown(device_addr, DEVICE_PAGESIZE); page < device_addr + size;
         page += DEVICE_PAGESIZE) {
        const auto it = early_landed.find(page);
        if (it == early_landed.end()) {
            continue;
        }
        it->second.bytes.Subtract(device_addr, size);
        if (it->second.bytes.Empty()) {
            early_landed.erase(it);
        }
    }
}

template <class P>
void BufferCache<P>::WriteReadDownloads(u64 tick, VideoCore::AsyncReadback::Landing landed_by) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    if constexpr (!IS_OPENGL) {
        while (!read_downloads.empty() && read_downloads.front().tick <= tick) {
            ReadDownload& download = read_downloads.front();
            // Guest memory this writes, and what its read check reads. The guest CPU writes
            // collected from now on store their bytes once this download is in guest memory.
            DAddr landing_begin = ~DAddr{0};
            DAddr landing_end = 0;
            const auto cover = [&](const BufferCopy& copy) {
                landing_begin = (std::min)(landing_begin, static_cast<DAddr>(copy.src_offset));
                landing_end =
                    (std::max)(landing_end, static_cast<DAddr>(copy.src_offset + copy.size));
            };
            std::ranges::for_each(download.copies, cover);
            if (download.check) {
                std::ranges::for_each(download.check->copies, cover);
            }
            const VideoCore::DownloadLanding landing{landing_begin, landing_end};
            // CPU writes are collected before they reach guest memory, and stay pending until
            // applied, which takes them out of write_ranges (ClaimCpuWrites): either way they
            // keep their bytes.
            const Common::RangeSet<DAddr> cpu_written = PendingCpuWriteRanges();
            for (size_t i = download.first_extra_copy; i < download.copies.size(); ++i) {
                const BufferCopy& copy = download.copies[i];
                const DAddr end = copy.src_offset + copy.size;
                for (DAddr start = copy.src_offset; start < end;) {
                    const DAddr page_end = Common::AlignDown(start, DEVICE_PAGESIZE) +
                                           DEVICE_PAGESIZE;
                    const DAddr stop = (std::min)(end, page_end);
                    if (!memory_tracker.IsRegionGpuModified(start, stop - start) ||
                        memory_tracker.IsRegionCpuModified(start, stop - start)) {
                        download.speculative_clean_ranges->Subtract(start, stop - start);
                        download.write_ranges.Subtract(start, stop - start);
                    }
                    start = stop;
                }
            }
            const u8* const base = download.staging.mapped_span.data();
            for (const BufferCopy& copy : download.copies) {
                const DAddr copy_addr = static_cast<DAddr>(copy.src_offset);
                const u8* const data = base + (copy.dst_offset - download.staging.offset);
                download.write_ranges.ForEachInRange(
                    copy_addr, copy.size, [&](DAddr start, DAddr end) {
                        WriteDownloadedMemory(cpu_written, start, data + (start - copy_addr),
                                              end - start);
                    });
            }
            // DUFOLIUM_READ_CHECK: what early downloads brought, for the reads they serve.
            if (download.early && ReadChecks()) {
                NoteEarlyLanded(download, cpu_written);
            }
            // DUFOLIUM_READ_CHECK: what later reads' checks find of an earlier download where they kept its bytes.
            for (size_t later = 1; later < read_downloads.size(); ++later) {
                if (read_downloads[later].check) {
                    NoteLandedBytes(*read_downloads[later].check, download.write_ranges,
                                    cpu_written);
                }
            }
            if (download.check) {
                CheckReadDownload(*download.check, cpu_written, landed_by);
                async_buffers_death_ring.push_back(download.check->staging);
            }
            // A query result older than these bytes lands over them later: they stay
            // GPU-modified, for a later read to download again.
            for (const PendingReport& report : pending_reports) {
                if (report.rewritten) {
                    download.clean_ranges.Subtract(report.addr, report.size);
                    if (download.speculative_clean_ranges) {
                        download.speculative_clean_ranges->Subtract(report.addr, report.size);
                    }
                    read_download_ranges.Subtract(report.addr, report.size);
                }
            }
            download.clean_ranges.ForEach([&](DAddr start, DAddr end) {
                gpu_modified_ranges.Subtract(start, end - start);
                read_download_ranges.Subtract(start, end - start);
            });
            if (download.speculative_clean_ranges) {
                download.speculative_clean_ranges->ForEach([&](DAddr start, DAddr end) {
                    gpu_modified_ranges.Subtract(start, end - start);
                });
            }
            // As a synchronous download leaves them: pages without GPU-modified bytes left are
            // clean in the tracker too.
            const auto clean_tracker = [&](DAddr start, DAddr end) {
                const DAddr last = Common::AlignUp(end, DEVICE_PAGESIZE);
                for (DAddr page = Common::AlignDown(start, DEVICE_PAGESIZE); page < last;
                     page += DEVICE_PAGESIZE) {
                    if (!gpu_modified_ranges.Intersects(page, DEVICE_PAGESIZE)) {
                        memory_tracker.UnmarkRegionAsGpuModified(page, DEVICE_PAGESIZE);
                    }
                }
            };
            download.clean_ranges.ForEach(clean_tracker);
            if (download.speculative_clean_ranges) {
                download.speculative_clean_ranges->ForEach(clean_tracker);
            }
            // Freed by the GPU thread (TickFrame). A read check alone has none.
            if (!download.copies.empty()) {
                async_buffers_death_ring.push_back(download.staging);
            }
            if (download.early) {
                --pending_early_downloads;
            }
            read_downloads.pop_front();
            VideoCore::g_read_downloads.fetch_sub(1, std::memory_order_release);
        }
    }
}

template <class P>
void BufferCache<P>::WriteCompletedReadDownloads() {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    if constexpr (!IS_OPENGL) {
        while (!read_downloads.empty() && runtime.IsFree(read_downloads.front().tick)) {
            WriteReadDownloads(read_downloads.front().tick);
        }
    }
}

template <class P>
bool BufferCache<P>::ReadDownloadsCover(DAddr device_addr, u64 size) const {
    bool covered = true;
    gpu_modified_ranges.ForEachInRange(device_addr, size, [&](DAddr start, DAddr end) {
        DAddr next = start;
        read_download_ranges.ForEachInRange(start, end - start, [&](DAddr lower, DAddr upper) {
            covered = covered && lower <= next;
            next = (std::max)(next, upper);
        });
        covered = covered && next >= end;
    });
    return covered;
}

template <class P>
void BufferCache<P>::CheckReadDownload(const ReadCheck& check,
                                       const Common::RangeSet<DAddr>& cpu_written,
                                       VideoCore::AsyncReadback::Landing landing) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    // Guest memory now holds this download and the earlier ones: compare it with the synchronous
    // copy, except where a newer value replaced it since (CPU writes, ClearDownload). Writes
    // collected since the download was written count as newer too. Where an earlier download
    // brought the bytes (kept), the synchronous flush of its own read left them, and guest memory
    // keeps what the GPU's side writes there after that, as without these downloads: those bytes
    // are compared as they landed (NoteLandedBytes).
    const Common::RangeSet<DAddr> cpu_written_since = PendingCpuWriteRanges();
    const u8* const base = check.staging.mapped_span.data();
    enum class Source : u8 {
        Own,    ///< This download brings it
        Kept,   ///< An earlier one was to bring it, and hasn't
        Landed, ///< An earlier one brought it
    };
    enum class Result : u8 {
        Same,
        Rewritten, ///< Newer bytes since an earlier download landed it
        Differs,   ///< This download's bytes differ
        Outdated,  ///< An earlier download's bytes differ: the GPU wrote them since
        NotLanded, ///< No earlier download wrote it
    };
    const auto report = [this, &check, landing](Result result, DAddr address, u64 size, u8 found,
                                                u8 wanted) {
        if (result == Result::Rewritten) {
            read_check.rewritten += size;
            if (read_check.logged_rewrites++ < 16) {
                LOG_INFO(HW_GPU,
                         "Read download check: guest memory {:#x}+{:#x} got newer bytes after an "
                         "earlier read's download brought it, as it does after synchronous "
                         "flushes: not compared (written by {})",
                         address, size, VideoCore::ReadCheckWrites::Find(address, size));
            }
            return;
        }
        read_check.mismatched += size;
        read_check.mismatched_by_landing[static_cast<size_t>(landing)] += size;
        if (read_check.logged++ >= 16) {
            return;
        }
        const char* const why =
            result == Result::Outdated
                ? ": an earlier read's download brought it, and the GPU wrote it since without "
                  "taking it out of that download"
                : (result == Result::NotLanded ? ": no earlier read's download wrote it" : "");
        LOG_ERROR(HW_GPU,
                  "Read download check: guest memory {:#x}+{:#x} differs from a synchronous "
                  "flush ({:#04x} for {:#04x} at its start){}; {} download of [{:#x}, {:#x}), "
                  "written to guest memory by {}",
                  address, size, found, wanted, why,
                  check.early ? "early" : (check.own.Empty() ? "read" : "check-only"),
                  check.read_begin, check.read_end,
                  VideoCore::AsyncReadback::landing_names[static_cast<size_t>(landing)]);
    };
    std::vector<u8> guest;
    std::vector<Source> sources;
    for (const BufferCopy& copy : check.copies) {
        const DAddr copy_addr = static_cast<DAddr>(copy.src_offset);
        const u64 copy_offset = copy.dst_offset - check.staging.offset;
        const u8* const expected = base + copy_offset;
        const u8* const landed =
            check.landed_bytes.empty() ? nullptr : check.landed_bytes.data() + copy_offset;
        Common::RangeSet<DAddr> compared;
        compared.Add(copy_addr, copy.size);
        const auto take_out = [&](const Common::RangeSet<DAddr>& taken) {
            taken.ForEachInRange(copy_addr, copy.size, [&](DAddr lower, DAddr upper) {
                compared.Subtract(lower, upper - lower);
            });
        };
        take_out(check.changed);
        take_out(cpu_written);
        take_out(cpu_written_since);
        compared.ForEach([&](DAddr start, DAddr end) {
            const u64 length = end - start;
            guest.resize(length);
            device_memory.ReadBlockUnsafe(start, guest.data(), length);
            read_check.compared += length;
            const u64 offset = start - copy_addr;
            sources.assign(length, Source::Own);
            const auto mark = [&](const Common::RangeSet<DAddr>& ranges, Source source) {
                ranges.ForEachInRange(start, length, [&](DAddr lower, DAddr upper) {
                    std::fill(sources.begin() + static_cast<std::ptrdiff_t>(lower - start),
                              sources.begin() + static_cast<std::ptrdiff_t>(upper - start), source);
                });
            };
            mark(check.kept, Source::Kept);
            mark(check.landed, Source::Landed);
            const auto result_at = [&](u64 i) {
                const u8 wanted = expected[offset + i];
                switch (sources[i]) {
                case Source::Own:
                    return guest[i] == wanted ? Result::Same : Result::Differs;
                case Source::Kept:
                    return guest[i] == wanted ? Result::Same : Result::NotLanded;
                case Source::Landed:
                    if (guest[i] != landed[offset + i]) {
                        return Result::Rewritten;
                    }
                    return guest[i] == wanted ? Result::Same : Result::Outdated;
                }
                return Result::Same;
            };
            for (u64 i = 0; i < length;) {
                const Result result = result_at(i);
                if (result == Result::Same) {
                    ++i;
                    continue;
                }
                u64 run_end = i + 1;
                while (run_end < length && result_at(run_end) == result) {
                    ++run_end;
                }
                report(result, start + i, run_end - i, guest[i], expected[offset + i]);
                i = run_end;
            }
        });
    }
    ++read_check.checked;
    const u64 now = static_cast<u64>(std::chrono::duration_cast<std::chrono::seconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count());
    if (now >= read_check.last_log + 10) {
        read_check.last_log = now;
        LOG_INFO(HW_GPU,
                 "Read download check (DUFOLIUM_READ_CHECK): {} downloads compared "
                 "with a synchronous flush, {} KiB; {} bytes differ (landed by the reading "
                 "thread {}, by a GPU-side write {}, after the host GPU ran them {}), {} "
                 "GPU-modified bytes no download brought (both must stay 0); {} bytes got newer "
                 "values after an earlier read's download brought them (not compared)",
                 read_check.checked, read_check.compared / 1024, read_check.mismatched,
                 read_check.mismatched_by_landing[0], read_check.mismatched_by_landing[1],
                 read_check.mismatched_by_landing[2], read_check.uncovered, read_check.rewritten);
    }
}

template <class P>
void BufferCache<P>::NoteLandedBytes(ReadCheck& check, const Common::RangeSet<DAddr>& written,
                                     const Common::RangeSet<DAddr>& cpu_written) {
    if (check.kept.Empty()) {
        return;
    }
    for (const BufferCopy& copy : check.copies) {
        const DAddr copy_addr = static_cast<DAddr>(copy.src_offset);
        u8* const landed = check.landed_bytes.data() + (copy.dst_offset - check.staging.offset);
        written.ForEachInRange(copy_addr, copy.size, [&](DAddr lower, DAddr upper) {
            check.kept.ForEachInRange(lower, upper - lower, [&](DAddr start, DAddr end) {
                device_memory.ReadBlockUnsafe(start, landed + (start - copy_addr), end - start);
                check.landed.Add(start, end - start);
                // A guest write collected and not yet applied kept its bytes from the download:
                // newer than both copies, as a synchronous flush leaves it. Applied before this
                // check lands, it no longer counts as collected, and would read as landed.
                cpu_written.ForEachInRange(start, end - start, [&](DAddr from, DAddr to) {
                    check.changed.Add(from, to - from);
                });
            });
        });
    }
}

template <class P>
void BufferCache<P>::ClearDownload(DAddr device_addr, u64 size) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    if (const std::optional<u64> waited = FinishReadDownloads(device_addr, size)) {
        VideoCore::AsyncReadback::CountClearLanding(*waited);
    }
    ClearReplacedDownload(device_addr, size);
}

template <class P>
void BufferCache<P>::ClearReplacedDownload(DAddr device_addr, u64 size) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    ClearFenceDownloads(device_addr, size);
    // DUFOLIUM_READ_CHECK: a newer value there, as without early downloads.
    if (!early_landed.empty()) {
        ForgetEarlyLanded(device_addr, size);
    }
    if (!read_downloads.empty()) {
        for (ReadDownload& download : read_downloads) {
            download.write_ranges.Subtract(device_addr, size);
            download.clean_ranges.Subtract(device_addr, size);
            if (download.speculative_clean_ranges) {
                download.speculative_clean_ranges->Subtract(device_addr, size);
            }
            if (download.check) {
                download.check->changed.Add(device_addr, size);
            }
        }
        read_download_ranges.Subtract(device_addr, size);
    }
}

template <class P>
void BufferCache<P>::ClearFenceDownloads(DAddr device_addr, u64 size) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    for (auto& ranges : pending_download_ranges) {
        ranges.Subtract(device_addr, size);
    }
    uncommitted_gpu_modified_ranges.Subtract(device_addr, size);
    for (auto& interval_set : committed_gpu_modified_ranges) {
        interval_set.Subtract(device_addr, size);
    }
}

template <class P>
bool BufferCache<P>::DMACopy(GPUVAddr src_address, GPUVAddr dest_address, u64 amount) {
    const std::optional<DAddr> cpu_src_address = gpu_memory->GpuToCpuAddress(src_address);
    const std::optional<DAddr> cpu_dest_address = gpu_memory->GpuToCpuAddress(dest_address);
    if (!cpu_src_address || !cpu_dest_address) {
        return false;
    }
    const bool source_dirty = IsRegionRegistered(*cpu_src_address, amount);
    const bool dest_dirty = IsRegionRegistered(*cpu_dest_address, amount);
    if (!source_dirty && !dest_dirty) {
        return false;
    }

    ClearDownload(*cpu_dest_address, amount);
    MarkVertexBuffersStale(*cpu_dest_address, amount);

    BufferId buffer_a;
    BufferId buffer_b;
    do {
        channel_state->has_deleted_buffers = false;
        buffer_a = FindBuffer(*cpu_src_address, static_cast<u32>(amount), false);
        buffer_b = FindBuffer(*cpu_dest_address, static_cast<u32>(amount), false);
    } while (channel_state->has_deleted_buffers);
    auto& src_buffer = slot_buffers[buffer_a];
    auto& dest_buffer = slot_buffers[buffer_b];
    SynchronizeBuffer(src_buffer, *cpu_src_address, static_cast<u32>(amount));
    SynchronizeBuffer(dest_buffer, *cpu_dest_address, static_cast<u32>(amount));
    std::array copies{BufferCopy{
        .src_offset = src_buffer.Offset(*cpu_src_address),
        .dst_offset = dest_buffer.Offset(*cpu_dest_address),
        .size = amount,
    }};

    boost::container::small_vector<std::pair<DAddr, size_t>, 4> tmp_intervals;
    auto mirror = [&](DAddr base_address, DAddr base_address_end) {
        const u64 size = base_address_end - base_address;
        const DAddr diff = base_address - *cpu_src_address;
        const DAddr new_base_address = *cpu_dest_address + diff;
        tmp_intervals.push_back({new_base_address, size});
        if (Tegra::Nx2ReadSkipLocks() && Tegra::g_nx2_ampere.load(std::memory_order_relaxed))
            [[unlikely]] {
            // Before the read traps are armed: guest reads skip this cache's lock on pages
            // without the mark (RasterizerVulkan::GetFlushArea).
            Tegra::Nx2MarkGpuWritten(new_base_address, size);
        }
        QueueFenceDownload(new_base_address, size);
    };
    gpu_modified_ranges.ForEachInRange(*cpu_src_address, amount, mirror);
    // This subtraction in this order is important for overlapping copies.
    gpu_modified_ranges.Subtract(*cpu_dest_address, amount);
    const bool has_new_downloads = tmp_intervals.size() != 0;
    for (const auto& pair : tmp_intervals) {
        gpu_modified_ranges.Add(pair.first, pair.second);
        NoteReadBackWrite(pair.first, pair.second);
        if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
            Tegra::Nx2MarkGpuWritten(pair.first, pair.second);
            Nx2NoteListWrite(buffer_b, pair.first, pair.second);
        }
    }
    const auto& copy = copies[0];
    src_buffer.MarkUsage(copy.src_offset, copy.size);
    dest_buffer.MarkUsage(copy.dst_offset, copy.size);
    runtime.CopyBuffer(dest_buffer, src_buffer, copies, true);
    if (has_new_downloads) {
        if constexpr (!IS_OPENGL) {
            dest_buffer.NoteGpuWrite(runtime.CurrentTick());
        }
        memory_tracker.MarkRegionAsGpuModified(*cpu_dest_address, amount);
        if (Nx2GpuMarkStats::Enabled()) [[unlikely]] {
            Nx2GpuMarkStats::NoteMark(0, "::DMACopy(", *cpu_dest_address, amount);
        }
        const bool should_sync = Settings::IsGPUFenceBehaviorBalanced() || Settings::IsGPUFenceBehaviorAccurate();
        if (should_sync) {
            runtime.Finish();
        }
    }

    Tegra::Memory::DeviceGuestMemoryScoped<u8, Tegra::Memory::GuestMemoryFlags::UnsafeReadWrite>
        tmp(device_memory, *cpu_src_address, amount, &tmp_buffer);
    tmp.SetAddressAndSize(*cpu_dest_address, amount);
    return true;
}

template <class P>
bool BufferCache<P>::DMAClear(GPUVAddr dst_address, u64 amount, u32 value) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    const std::optional<DAddr> cpu_dst_address = gpu_memory->GpuToCpuAddress(dst_address);
    if (!cpu_dst_address) {
        return false;
    }
    const bool dest_dirty = IsRegionRegistered(*cpu_dst_address, amount);
    if (!dest_dirty) {
        return false;
    }

    const size_t size = amount * sizeof(u32);
    ClearDownload(*cpu_dst_address, size);
    gpu_modified_ranges.Subtract(*cpu_dst_address, size);

    const BufferId buffer = FindBuffer(*cpu_dst_address, static_cast<u32>(size), false);
    Buffer& dest_buffer = slot_buffers[buffer];
    const u32 offset = dest_buffer.Offset(*cpu_dst_address);
    runtime.ClearBuffer(dest_buffer, offset, size, value);
    dest_buffer.MarkUsage(offset, size);
    return true;
}

template <class P>
std::pair<typename P::Buffer*, u32> BufferCache<P>::ObtainBuffer(GPUVAddr gpu_addr, u32 size,
                                                                 ObtainBufferSynchronize sync_info,
                                                                 ObtainBufferOperation post_op) {
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!device_addr) {
        return {&slot_buffers[NULL_BUFFER_ID], 0};
    }
    return ObtainCPUBuffer(*device_addr, size, sync_info, post_op);
}

template <class P>
std::pair<typename P::Buffer*, u32> BufferCache<P>::ObtainCPUBuffer(
    DAddr device_addr, u32 size, ObtainBufferSynchronize sync_info, ObtainBufferOperation post_op) {
    const BufferId buffer_id = FindBuffer(device_addr, size, false);
    Buffer& buffer = slot_buffers[buffer_id];

    // synchronize op
    switch (sync_info) {
    case ObtainBufferSynchronize::FullSynchronize:
        SynchronizeBuffer(buffer, device_addr, size);
        break;
    default:
        break;
    }

    switch (post_op) {
    case ObtainBufferOperation::MarkAsWritten:
        MarkWrittenBuffer(buffer_id, device_addr, size);
        buffer.MarkUsage(buffer.Offset(device_addr), size);
        break;
    case ObtainBufferOperation::DiscardWrite: {
        ClearDownload(device_addr, size);
        gpu_modified_ranges.Subtract(device_addr, size);
        break;
    }
    default:
        break;
    }

    return {&buffer, buffer.Offset(device_addr)};
}

template <class P>
u32 BufferCache<P>::BindMemoMask() {
    static const u32 mask = [] {
        const char* const value = std::getenv("DUFOLIUM_BIND_MEMO");
        const u32 parsed = value ? static_cast<u32>(std::strtoul(value, nullptr, 0)) & 3U : 0U;
        if (parsed != 0) {
            LOG_INFO(HW_GPU, "DUFOLIUM_BIND_MEMO={} (1 uniform, 2 storage)", parsed);
        }
        return parsed;
    }();
    return mask;
}

template <class P>
void BufferCache<P>::BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr,
                                               u32 size) {
    UniformBindMemo& memo = uniform_bind_memo[stage][index];
    Binding& current = channel_state->uniform_buffers[stage][index];
    // DUFOLIUM_BIND_MEMO & 1: the same GPU range bound again, with the mappings and the set of
    // buffers unchanged, translates to the same device range and FindBuffer would return the
    // same buffer, so the binding keeps its resolved buffer_id. Contents are still read at the
    // draw as before.
    const bool use_memo = (BindMemoMask() & 1U) != 0 && !Settings::IsGPUFenceBehaviorAccurate();
    const u64 map_serial = gpu_memory->MapSerial();
    const size_t as_id = gpu_memory->GetID();
    if (use_memo && memo.epoch == binding_epoch && memo.gpu_addr == gpu_addr &&
        memo.size == size && memo.channel == static_cast<const void*>(channel_state) &&
        current.device_addr == memo.device_addr && current.size == size &&
        memo.as_id == as_id && memo.map_serial == map_serial) {
        g_uniform_bind_memo_uses.Note(true);
        if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
            channel_state->dirty_uniform_buffers[stage] |= 1U << index;
        }
        return;
    }
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!device_addr) {
        current = NULL_BINDING;
        memo.epoch = 0;
        return;
    }
    current = Binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = BufferId{},
    };
    if (use_memo) {
        g_uniform_bind_memo_uses.Note(false);
        // map_serial from before the translation: a mapping change during it never matches.
        memo = UniformBindMemo{
            .epoch = binding_epoch,
            .map_serial = map_serial,
            .as_id = as_id,
            .channel = channel_state,
            .gpu_addr = gpu_addr,
            .device_addr = *device_addr,
            .size = size,
        };
    } else {
        memo.epoch = 0;
    }
}

template <class P>
void BufferCache<P>::DisableGraphicsUniformBuffer(size_t stage, u32 index) {
    uniform_bind_memo[stage][index].epoch = 0;
    auto& current = channel_state->uniform_buffers[stage][index];
    if (current.device_addr == 0 && current.size == 0 && current.buffer_id == NULL_BUFFER_ID)
        [[likely]] {
        return;
    }
    current = NULL_BINDING;
}

template <class P>
void BufferCache<P>::UpdateGraphicsBuffers(bool is_indexed) {
    do {
        channel_state->has_deleted_buffers = false;
        DoUpdateGraphicsBuffers(is_indexed);
    } while (channel_state->has_deleted_buffers);
}

template <class P>
void BufferCache<P>::UpdateComputeBuffers() {
    do {
        channel_state->has_deleted_buffers = false;
        DoUpdateComputeBuffers();
    } while (channel_state->has_deleted_buffers);
}

template <class P>
u64 BufferCache<P>::KeptGraphicsBindingsHash(bool vertex, bool storage, bool texture) const {
    u64 hash = 0xcbf29ce484222325ULL;
    const auto mix = [&](u64 value) { hash = (hash ^ value) * 0x100000001b3ULL; };
    const auto mix_binding = [&](const Binding& binding) {
        mix(binding.device_addr);
        mix(binding.size);
    };
    if (vertex) {
        for (const Binding& binding : channel_state->vertex_buffers) {
            mix_binding(binding);
        }
    }
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        if (storage) {
            mix(channel_state->enabled_storage_buffers[stage]);
            mix(channel_state->written_storage_buffers[stage]);
            ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
                mix_binding(channel_state->storage_buffers[stage][index]);
            });
        }
        if (texture) {
            mix(channel_state->enabled_texture_buffers[stage]);
            ForEachEnabledBit(channel_state->enabled_texture_buffers[stage], [&](u32 index) {
                const TextureBufferBinding& binding = channel_state->texture_buffers[stage][index];
                mix_binding(binding);
                mix(static_cast<u64>(binding.format));
            });
        }
    }
    return hash;
}

template <class P>
void BufferCache<P>::BindHostGeometryBuffers(bool is_indexed) {
    if (is_indexed) {
        TimeBindPart(BindPart::BindIndex, [&] { BindHostIndexBuffer(); });
    } else if constexpr (!HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT) {
        const auto& draw_state = maxwell3d->draw_manager.draw_state;
        if (draw_state.topology == Maxwell::PrimitiveTopology::Quads ||
            draw_state.topology == Maxwell::PrimitiveTopology::QuadStrip) {
            runtime.BindQuadIndexBuffer(draw_state.topology, draw_state.vertex_buffer.first,
                                        draw_state.vertex_buffer.count);
        }
    }
    TimeBindPart(BindPart::BindVertex, [&] { BindHostVertexBuffers(); });
    TimeBindPart(BindPart::BindFeedback, [&] { BindHostTransformFeedbackBuffers(); });
    if (current_draw_indirect) {
        TimeBindPart(BindPart::BindIndirect, [&] { BindHostDrawIndirectBuffers(); });
    }
}

template <class P>
void BufferCache<P>::BindHostStageBuffers(size_t stage) {
    TimeBindPart(BindPart::BindUniform, [&] { BindHostGraphicsUniformBuffers(stage); });
    if (channel_state->enabled_storage_buffers[stage] != 0) {
        TimeBindPart(BindPart::BindStorage, [&] { BindHostGraphicsStorageBuffers(stage); });
    }
    if (channel_state->enabled_texture_buffers[stage] != 0) {
        TimeBindPart(BindPart::BindTexture, [&] { BindHostGraphicsTextureBuffers(stage); });
    }
}

template <class P>
void BufferCache<P>::BindHostComputeBuffers() {
    BindHostComputeUniformBuffers();
    if (channel_state->enabled_compute_storage_buffers != 0) {
        BindHostComputeStorageBuffers();
    }
    if (channel_state->enabled_compute_texture_buffers != 0) {
        BindHostComputeTextureBuffers();
    }
    if (any_buffer_uploaded) {
        runtime.PostCopyBarrier();
        any_buffer_uploaded = false;
    }
}

template <class P>
void BufferCache<P>::SetUniformBuffersState(const std::array<u32, NUM_STAGES>& mask,
                                            const UniformBufferSizes* sizes) {
    if (channel_state->enabled_uniform_buffer_masks == mask &&
        channel_state->uniform_buffer_sizes == sizes) [[likely]] {
        return;
    }
    if (channel_state->enabled_uniform_buffer_masks != mask) {
        channel_state->fast_bound_uniform_buffers.fill(0);
        if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
            channel_state->dirty_uniform_buffers.fill(~u32{0});
            channel_state->uniform_buffer_binding_sizes.fill({});
        }
        channel_state->enabled_uniform_buffer_masks = mask;
    }
    channel_state->uniform_buffer_sizes = sizes;
}

template <class P>
void BufferCache<P>::SetComputeUniformBufferState(u32 mask,
                                                  const ComputeUniformBufferSizes* sizes) {
    channel_state->enabled_compute_uniform_buffer_mask = mask;
    channel_state->compute_uniform_buffer_sizes = sizes;
}

template <class P>
void BufferCache<P>::UnbindGraphicsStorageBuffers(size_t stage) {
    // The write extents slot is not a guest storage buffer: it never counted toward the limit.
    const u32 extents_bit = graphics_write_extents[stage].index < 32
                                ? 1U << graphics_write_extents[stage].index
                                : 0U;
    graphics_write_extents[stage] = {};
    if (channel_state->enabled_storage_buffers[stage] == 0) {
        return;
    }
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers()) {
            channel_state->total_graphics_storage_buffers -= static_cast<u32>(
                std::popcount(channel_state->enabled_storage_buffers[stage] & ~extents_bit));
        }
    }
    channel_state->enabled_storage_buffers[stage] = 0;
    channel_state->written_storage_buffers[stage] = 0;
}

template <class P>
bool BufferCache<P>::BindGraphicsStorageBuffer(size_t stage, size_t ssbo_index, u32 cbuf_index,
                                               u32 cbuf_offset, bool is_written,
                                               u32 indirect_offset) {
    if (stage >= NUM_STAGES || ssbo_index >= NUM_STORAGE_BUFFERS) {
        LOG_ERROR(HW_GPU, "Invalid graphics storage buffer binding: stage {}, index {}",
                  stage, ssbo_index);
        return false;
    }
    const bool already_enabled =
        ((channel_state->enabled_storage_buffers[stage] >> ssbo_index) & 1U) != 0;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            const u32 max_bindings = runtime.GetMaxDynamicStorageBuffers();
            if (channel_state->total_graphics_storage_buffers >= max_bindings) {
                LOG_WARNING(HW_GPU,
                            "Skipping graphics storage buffer {} due to driver limit {}",
                            ssbo_index, max_bindings);
                return false;
            }
        }
    }
    channel_state->enabled_storage_buffers[stage] |= u64{1} << ssbo_index;
    channel_state->written_storage_buffers[stage] |= u64{is_written ? 1U : 0U} << ssbo_index;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            ++channel_state->total_graphics_storage_buffers;
        }
    }

    const auto& cbufs = maxwell3d->state.shader_stages[stage];
    GPUVAddr ssbo_addr = cbufs.const_buffers[cbuf_index].address + cbuf_offset;
    GPUVAddr holder{};
    if (indirect_offset != ~0U) {
        // The pointer is an entry of a table the constant buffer points to.
        holder = gpu_memory->Read<u64>(ssbo_addr);
        if (holder == 0) {
            channel_state->storage_buffers[stage][ssbo_index] = NULL_BINDING;
            return false;
        }
        ssbo_addr = holder + indirect_offset;
    }
    channel_state->storage_buffers[stage][ssbo_index] =
        StorageBufferBinding(ssbo_addr, cbuf_index, is_written,
                             maxwell3d->GetNativeMacroEngine().native_turing ||
                                 indirect_offset != ~0U,
                             indirect_offset != ~0U);
    if (indirect_offset != ~0U) {
        TraceTablePointer(false, stage, ssbo_index, cbuf_index, cbuf_offset, indirect_offset, holder,
                          channel_state->storage_buffers[stage][ssbo_index]);
    }
    return (channel_state->storage_buffers[stage][ssbo_index].buffer_id != NULL_BUFFER_ID);
}

template <class P>
void BufferCache<P>::UnbindGraphicsTextureBuffers(size_t stage) {
    if (channel_state->enabled_texture_buffers[stage] == 0) {
        return;
    }
    channel_state->enabled_texture_buffers[stage] = 0;
    channel_state->written_texture_buffers[stage] = 0;
    channel_state->image_texture_buffers[stage] = 0;
}

template <class P>
void BufferCache<P>::BindGraphicsTextureBuffer(size_t stage, size_t tbo_index, GPUVAddr gpu_addr,
                                               u32 size, PixelFormat format, bool is_written,
                                               bool is_image) {
    channel_state->enabled_texture_buffers[stage] |= 1U << tbo_index;
    channel_state->written_texture_buffers[stage] |= (is_written ? 1U : 0U) << tbo_index;
    if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
        channel_state->image_texture_buffers[stage] |= (is_image ? 1U : 0U) << tbo_index;
    }
    channel_state->texture_buffers[stage][tbo_index] =
        GetTextureBufferBinding(gpu_addr, size, format);
}

template <class P>
void BufferCache<P>::BindGraphicsWriteExtents(size_t stage, size_t ssbo_index, u32 tracked_mask) {
    if constexpr (HAS_WRITE_EXTENTS) {
        if (stage >= NUM_STAGES || ssbo_index >= NUM_STORAGE_BUFFERS) {
            return;
        }
        channel_state->enabled_storage_buffers[stage] |= 1U << ssbo_index;
        channel_state->storage_buffers[stage][ssbo_index] = NULL_BINDING;
        graphics_write_extents[stage] = {.index = static_cast<u32>(ssbo_index),
                                         .mask = tracked_mask};
    }
}

template <class P>
void BufferCache<P>::BindComputeWriteExtents(size_t ssbo_index, u32 tracked_mask) {
    if constexpr (HAS_WRITE_EXTENTS) {
        if (ssbo_index >= channel_state->compute_storage_buffers.size()) {
            return;
        }
        channel_state->enabled_compute_storage_buffers |= 1U << ssbo_index;
        channel_state->compute_storage_buffers[ssbo_index] = NULL_BINDING;
        compute_write_extents = {.index = static_cast<u32>(ssbo_index), .mask = tracked_mask};
    }
}

template <class P>
u32 BufferCache<P>::WriteExtentMarkSize(DAddr device_addr, u32 full_size) const {
    const auto it = learned_write_extents.find(device_addr);
    if (it == learned_write_extents.end()) {
        return full_size;
    }
    // Exactly the bytes written so far (64-byte granularity), no margin: the CPU's own data
    // starts right after what the shader writes (a game: a 64 KiB margin covered it and
    // kept the CPU stores trapping). A draw that writes further is marked late
    // (ProcessWriteExtents).
    return static_cast<u32>((std::min<u64>)(it->second, full_size));
}

template <class P>
void BufferCache<P>::NoteWriteExtent(const WriteExtentBinding& extents, u32 index,
                                     DAddr device_addr, u32 full_size, u32 marked_size) {
    pending_write_extents.push_back({
        .tick = runtime.CurrentTick(),
        .slot = extents.slot,
        .index = index,
        .device_addr = device_addr,
        .full_size = full_size,
        .marked_size = marked_size,
    });
}

template <class P>
void BufferCache<P>::ProcessWriteExtents() {
    if constexpr (HAS_WRITE_EXTENTS) {
        while (!pending_write_extents.empty() &&
               runtime.IsFree(pending_write_extents.front().tick)) {
            const PendingWriteExtent pending = pending_write_extents.front();
            pending_write_extents.pop_front();
            const u32 end = (std::min)(runtime.ReadWriteExtent(pending.slot, pending.index),
                                       pending.full_size);
            {
                static std::atomic<u64> done{}, zero{}, sum_end{}, sum_full{}, sum_marked{};
                const u64 n = done.fetch_add(1, std::memory_order_relaxed) + 1;
                zero += end == 0 ? 1 : 0;
                sum_end += end;
                sum_full += pending.full_size;
                sum_marked += pending.marked_size;
                if ((n & 16383) == 0) {
                    LOG_INFO(HW_GPU, "Write extents: {} reports, {} empty, avg written {} KiB of {} KiB bound, marked {} KiB, {} pointers learned",
                             n, zero.load(), sum_end.load() / n / 1024, sum_full.load() / n / 1024,
                             sum_marked.load() / n / 1024, learned_write_extents.size());
                }
            }
            // Zero is a report too: every store and atomic to a tracked binding reports, so the
            // draw wrote nothing there. Marking stays at the 64 KiB margin until one writes more.
            u32& learned = learned_write_extents[pending.device_addr];
            learned = (std::max)(learned, end);
            if (end <= pending.marked_size) {
                continue;
            }
            // Written past the marking (the pass grew): mark the rest now, before the CPU reads
            // it. Whatever buffers hold it now.
            const DAddr begin = pending.device_addr + pending.marked_size;
            const DAddr last = pending.device_addr + end;
            ForEachBufferInRange(begin, last - begin, [&](BufferId buffer_id, Buffer& buffer) {
                const DAddr from = (std::max)(begin, buffer.CpuAddr());
                const DAddr to = (std::min)(last, buffer.CpuAddr() + buffer.SizeBytes());
                if (to > from) {
                    MarkWrittenBuffer(buffer_id, from, static_cast<u32>(to - from));
                }
            });
            static std::atomic<u64> late{};
            if ((late.fetch_add(1, std::memory_order_relaxed) & 1023) == 0) {
                LOG_INFO(HW_GPU, "Storage write extents: {:#x} wrote {:#x} past a {:#x} marking ({} so far)",
                         pending.device_addr, end, pending.marked_size, late.load());
            }
        }
    }
}

template <class P>
void BufferCache<P>::UnbindComputeStorageBuffers() {
    const u32 extents_bit =
        compute_write_extents.index < 32 ? 1U << compute_write_extents.index : 0U;
    compute_write_extents = {};
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers()) {
            channel_state->total_compute_storage_buffers -= static_cast<u32>(
                std::popcount(channel_state->enabled_compute_storage_buffers & ~extents_bit));
        }
    }
    channel_state->enabled_compute_storage_buffers = 0;
    channel_state->written_compute_storage_buffers = 0;
    channel_state->native_compute_storage_buffers = 0;
    channel_state->image_compute_texture_buffers = 0;
}

template <class P>
void BufferCache<P>::BindComputeStorageBuffer(size_t ssbo_index, u32 cbuf_index, u32 cbuf_offset,
                                              bool is_written, u32 indirect_offset,
                                              const Shader::StorageWriteExtent& write_extent) {
    if (ssbo_index >= channel_state->compute_storage_buffers.size()) [[unlikely]] {
        LOG_ERROR(HW_GPU, "Storage buffer index {} exceeds maximum storage buffer count",
                  ssbo_index);
        return;
    }
    const bool already_enabled =
        ((channel_state->enabled_compute_storage_buffers >> ssbo_index) & 1U) != 0;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            const u32 max_bindings = runtime.GetMaxDynamicStorageBuffers();
            if (channel_state->total_compute_storage_buffers >= max_bindings) {
                LOG_WARNING(HW_GPU,
                            "Skipping compute storage buffer {} due to driver limit {}",
                            ssbo_index, max_bindings);
                return;
            }
        }
    }
    channel_state->enabled_compute_storage_buffers |= u64{1} << ssbo_index;
    channel_state->written_compute_storage_buffers |= u64{is_written ? 1U : 0U} << ssbo_index;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            ++channel_state->total_compute_storage_buffers;
        }
    }

    const auto& launch_desc = kepler_compute->launch_description;
    if (((launch_desc.const_buffer_enable_mask >> cbuf_index) & 1) == 0) {
        LOG_WARNING(HW_GPU, "Skipped binding SSBO: cbuf index {} is not enabled", cbuf_index);
        return;
    }
    ASSERT(((launch_desc.const_buffer_enable_mask >> cbuf_index) & 1) != 0);

    const auto& cbufs = launch_desc.const_buffer_config;
    GPUVAddr ssbo_addr = cbufs[cbuf_index].Address() + cbuf_offset;
    GPUVAddr holder{};
    const bool table_pointer = indirect_offset != ~0U;
    if (table_pointer) {
        holder = gpu_memory->Read<u64>(ssbo_addr);
        ssbo_addr = holder + indirect_offset;
    }
    const bool native_pointer = kepler_compute->IsNativeMode();
    channel_state->native_compute_storage_buffers =
        (channel_state->native_compute_storage_buffers & ~(u64{1} << ssbo_index)) |
        (u64{native_pointer ? 1U : 0U} << ssbo_index);
    const Binding binding =
        table_pointer && holder == 0
            ? NULL_BINDING
            : StorageBufferBinding(ssbo_addr, cbuf_index, is_written, native_pointer,
                                   table_pointer);
    channel_state->compute_storage_buffers[ssbo_index] = binding;
    if (table_pointer && holder != 0) {
        TraceTablePointer(true, 0, ssbo_index, cbuf_index, cbuf_offset, indirect_offset, holder,
                          binding);
    }

    // How much of the binding the dispatch marks GPU-written. A native pointer has no size, so the
    // binding is up to 8 MiB past it, and marking all of it defers the CPU's later writes to those
    // pages until the next fence and has fences copy the over-marked range back.
    u64 mark = binding.size;
    if (native_pointer && is_written && binding.size != 0) {
        switch (Settings::values.native_compute_write_mark.GetValue()) {
        case Settings::NativeComputeWriteMark::Auto: {
            const auto& qmd = launch_desc;
            const std::array<u32, 3> block{qmd.block_dim_x.Value(), qmd.block_dim_y.Value(),
                                           qmd.block_dim_z.Value()};
            std::optional<std::array<u32, 3>> grid;
            if (!kepler_compute->GetIndirectComputeAddress()) {
                grid = std::array<u32, 3>{qmd.grid_dim_x.Value(), qmd.grid_dim_y.Value(),
                                          qmd.grid_dim_z.Value()};
            }
            if (const auto extent = Shader::ResolveStorageWriteExtent(write_extent, block, grid)) {
                // The extent counts from the pointer, the binding from the pointer aligned down.
                const GPUVAddr pointer = gpu_memory->Read<u64>(ssbo_addr);
                const u64 pad = pointer >= binding.gpu_addr ? pointer - binding.gpu_addr : 0;
                mark = std::min<u64>(binding.size, pad + *extent);
            }
            break;
        }
        case Settings::NativeComputeWriteMark::Full:
            break;
        }
    }
    channel_state->compute_storage_write_marks[ssbo_index] = static_cast<u32>(mark);
}

template <class P>
void BufferCache<P>::UnbindComputeTextureBuffers() {
    channel_state->enabled_compute_texture_buffers = 0;
    channel_state->written_compute_texture_buffers = 0;
    channel_state->image_compute_texture_buffers = 0;
}

template <class P>
void BufferCache<P>::BindComputeTextureBuffer(size_t tbo_index, GPUVAddr gpu_addr, u32 size,
                                              PixelFormat format, bool is_written, bool is_image) {
    if (tbo_index >= channel_state->compute_texture_buffers.size()) [[unlikely]] {
        LOG_ERROR(HW_GPU, "Texture buffer index {} exceeds maximum texture buffer count",
                  tbo_index);
        return;
    }
    channel_state->enabled_compute_texture_buffers |= 1U << tbo_index;
    channel_state->written_compute_texture_buffers |= (is_written ? 1U : 0U) << tbo_index;
    if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
        channel_state->image_compute_texture_buffers |= (is_image ? 1U : 0U) << tbo_index;
    }
    channel_state->compute_texture_buffers[tbo_index] =
        GetTextureBufferBinding(gpu_addr, size, format);
}

template <class P>
void BufferCache<P>::FlushCachedWrites() {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    memory_tracker.FlushCachedWrites();
}

template <class P>
void BufferCache<P>::RedirtyStickyPages() {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    // What WriteMemory does besides marking: repacked vertex buffers (scaled vertex formats on
    // Qualcomm) refresh only when marked stale, and a per-frame vertex buffer on a sticky page
    // kept its old repacked copy (a speech bubble drawn black in a game).
    memory_tracker.RedirtySticky([this](DAddr addr, u64 size) {
        MarkVertexBuffersStale(addr, size);
    });
}

template <class P>
bool BufferCache<P>::HasUncommittedFlushes() const noexcept {
    return !uncommitted_gpu_modified_ranges.Empty() || !committed_gpu_modified_ranges.empty();
}

template <class P>
void BufferCache<P>::AccumulateFlushes() {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    if (uncommitted_gpu_modified_ranges.Empty()) {
        return;
    }
    committed_gpu_modified_ranges.emplace_back(std::move(uncommitted_gpu_modified_ranges));
}

template <class P>
bool BufferCache<P>::ShouldWaitAsyncFlushes() const noexcept {
    return (!async_buffers.empty() && async_buffers.front().has_value());
}

template <class P>
void BufferCache<P>::CommitAsyncFlushesHigh() {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    AccumulateFlushes();

    if (committed_gpu_modified_ranges.empty()) {
        async_buffers.emplace_back(std::optional<Async_Buffer>{});
        return;
    }
    // When the host GPU falls behind, every fence still takes a new staging buffer and none
    // is reused until the GPU passes it: one title's ~1.5 GB/s of downloads reached 7 GB in
    // seconds and the process was killed for memory. Past the cap, keep the ranges for a
    // later fence; a CPU read before then downloads them on the spot.
    static constexpr u64 MaxAsyncDownloadBytes = 512_MiB;
    if (async_download_bytes >= MaxAsyncDownloadBytes) {
        auto& merged = committed_gpu_modified_ranges.front();
        for (auto next = std::next(committed_gpu_modified_ranges.begin());
             next != committed_gpu_modified_ranges.end(); ++next) {
            next->ForEach([&merged](DAddr start, DAddr end) { merged.Add(start, end - start); });
        }
        committed_gpu_modified_ranges.resize(1);
        async_buffers.emplace_back(std::optional<Async_Buffer>{});
        return;
    }

    auto it = committed_gpu_modified_ranges.begin();
    while (it != committed_gpu_modified_ranges.end()) {
        auto& current_intervals = *it;
        auto next_it = std::next(it);
        while (next_it != committed_gpu_modified_ranges.end()) {
            next_it->ForEach([&current_intervals](DAddr start, DAddr end) {
                current_intervals.Subtract(start, end - start);
            });
            next_it++;
        }
        it++;
    }

    boost::container::small_vector<std::pair<BufferCopy, BufferId>, 16> downloads;
    u64 total_size_bytes = 0;
    u64 largest_copy = 0;
    for (const Common::RangeSet<DAddr>& range_set : committed_gpu_modified_ranges) {
        range_set.ForEach([&](DAddr interval_lower, DAddr interval_upper) {
            const std::size_t size = interval_upper - interval_lower;
            const DAddr device_addr = interval_lower;
            ForEachBufferInRange(device_addr, size, [&](BufferId buffer_id, Buffer& buffer) {
                const DAddr buffer_start = buffer.CpuAddr();
                const DAddr buffer_end = buffer_start + buffer.SizeBytes();
                const DAddr new_start = (std::max)(buffer_start, device_addr);
                const DAddr new_end = (std::min)(buffer_end, device_addr + size);
                memory_tracker.ForEachDownloadRange(
                    new_start, new_end - new_start, false,
                    [&](u64 device_addr_out, u64 range_size) {
                        const DAddr buffer_addr = buffer.CpuAddr();
                        const auto add_download = [&](DAddr start, DAddr end) {
                            const u64 new_offset = start - buffer_addr;
                            const u64 new_size = end - start;
                            downloads.push_back({
                                BufferCopy{
                                    .src_offset = new_offset,
                                    .dst_offset = total_size_bytes,
                                    .size = new_size,
                                },
                                buffer_id,
                            });
                            // Align up to avoid cache conflicts
                            constexpr u64 align = 64ULL;
                            constexpr u64 mask = ~(align - 1ULL);
                            total_size_bytes += (new_size + align - 1) & mask;
                            largest_copy = (std::max)(largest_copy, new_size);
                        };

                        gpu_modified_ranges.ForEachInRange(device_addr_out, range_size,
                                                           add_download);
                    });
            });
        });
    }
    committed_gpu_modified_ranges.clear();
    if (downloads.empty()) {
        async_buffers.emplace_back(std::optional<Async_Buffer>{});
        return;
    }
    Nx2Profile::Add(Nx2Profile::Counter::DownloadBytes, total_size_bytes);
    Nx2Profile::Add(Nx2Profile::Counter::DownloadCopies, downloads.size());
    auto download_staging = runtime.DownloadStagingBuffer(total_size_bytes, true);
    boost::container::small_vector<BufferCopy, 4> normalized_copies;
    Common::RangeSet<DAddr> download_ranges;
    runtime.PreCopyBarrier();
    for (auto& [copy, buffer_id] : downloads) {
        copy.dst_offset += download_staging.offset;
        const std::array copies{copy};
        BufferCopy second_copy{copy};
        Buffer& buffer = slot_buffers[buffer_id];
        second_copy.src_offset = static_cast<size_t>(buffer.CpuAddr()) + copy.src_offset;
        const DAddr orig_device_addr = static_cast<DAddr>(second_copy.src_offset);
        if (Nx2Profile::Enabled()) {
            u64 on_dma_pages = 0;
            const auto& pages = Nx2Profile::DmaReadPages();
            for (DAddr page = orig_device_addr >> 12; page <= (orig_device_addr + copy.size - 1) >> 12;
                 ++page) {
                if (pages.contains(page)) {
                    const DAddr begin = (std::max)(orig_device_addr, page << 12);
                    const DAddr end = (std::min)(orig_device_addr + copy.size, (page + 1) << 12);
                    on_dma_pages += end - begin;
                }
            }
            Nx2Profile::Add(Nx2Profile::Counter::DownloadBytesOnDmaPages, on_dma_pages);
        }
        if (Nx2DownloadTrace::g_enabled) [[unlikely]] {
            Nx2DownloadTrace::Copied(orig_device_addr, copy.size);
        }
        download_ranges.Add(orig_device_addr, copy.size);
        buffer.MarkUsage(copy.src_offset, copy.size);
        runtime.CopyBuffer(download_staging.buffer, buffer, copies, false);
        normalized_copies.push_back(second_copy);
    }
    runtime.PostCopyBarrier();
    pending_downloads.emplace_back(std::move(normalized_copies));
    pending_download_ranges.emplace_back(std::move(download_ranges));
    async_download_bytes += download_staging.mapped_span.size();
    async_buffers.emplace_back(download_staging);
}

template <class P>
void BufferCache<P>::CommitAsyncFlushes() {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    CommitAsyncFlushesHigh();
}

template <class P>
void BufferCache<P>::PopAsyncFlushes() {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    PopAsyncBuffers();
}

template <class P>
void BufferCache<P>::ClaimCpuWrites(std::span<const std::pair<DAddr, u64>> ranges) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    for (const auto& [device_addr, size] : ranges) {
        if (IsRegionGpuModified(device_addr, size)) {
            ClearReplacedDownload(device_addr, size);
            gpu_modified_ranges.Subtract(device_addr, size);
        }
    }
}

template <class P>
Common::RangeSet<DAddr> BufferCache<P>::PendingCpuWriteRanges() {
    Common::RangeSet<DAddr> ranges;
    if (pending_cpu_writes) {
        pending_cpu_writes(
            [&ranges](DAddr device_addr, size_t size) { ranges.Add(device_addr, size); });
    }
    return ranges;
}

template <class P>
void BufferCache<P>::WriteDownloadedMemory(const Common::RangeSet<DAddr>& cpu_written,
                                           DAddr device_addr, const u8* data, u64 size) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    Tegra::Nx2SemaphoreWaiters::Get().NoteRangeWrite(
        device_addr, size, VideoCommon::Nx2WaitReasons::WordWriter::BufferDownload);
    // DUFOLIUM_READ_CHECK: newer GPU bytes than an early download brought before.
    if (!early_landed.empty()) {
        ForgetEarlyLanded(device_addr, size);
    }
    // DUFOLIUM_PROTECT_STATS (log only): does the download change guest memory?
    const auto note_download = [this](DAddr start, const u8* bytes, u64 amount) {
        static thread_local std::vector<u8> guest;
        guest.resize(amount);
        device_memory.ReadBlockUnsafe(start, guest.data(), amount);
        Nx2GpuMarkStats::NoteDownload(start, guest.data(), bytes, amount);
    };
    const bool mark_stats = Nx2GpuMarkStats::Enabled();
    if (!cpu_written.Intersects(device_addr, size)) {
        if (mark_stats) [[unlikely]] {
            note_download(device_addr, data, size);
        }
        {
            Common::Nx2OurWrites::Scope writer{Common::Nx2OurWrites::Tag{.kind = "buffer download"}};
            device_memory.WriteBlockUnsafe(device_addr, data, size);
        }
        return;
    }
    Common::RangeSet<DAddr> parts;
    parts.Add(device_addr, size);
    cpu_written.ForEachInRange(device_addr, size, [&](DAddr start, DAddr end) {
        parts.Subtract(start, end - start);
        if (mark_stats) [[unlikely]] {
            const DAddr from = (std::max)(start, device_addr);
            const DAddr to = (std::min)(end, device_addr + size);
            Nx2GpuMarkStats::NoteSkipped(to > from ? to - from : 0);
        }
    });
    parts.ForEach([&](DAddr start, DAddr end) {
        if (mark_stats) [[unlikely]] {
            note_download(start, data + (start - device_addr), end - start);
        }
        {
            Common::Nx2OurWrites::Scope writer{Common::Nx2OurWrites::Tag{.kind = "buffer download"}};
            device_memory.WriteBlockUnsafe(start, data + (start - device_addr), end - start);
        }
    });
}

template <class P>
void BufferCache<P>::PopAsyncBuffers() {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    // The host GPU is past this fence: the read downloads taken before its copies are complete,
    // and go to guest memory first. Those taken after took their bytes out of its copies.
    WriteCompletedReadDownloads();
    if (async_buffers.empty()) {
        return;
    }
    if (!async_buffers.front().has_value()) {
        async_buffers.pop_front();
        return;
    }
    auto& downloads = pending_downloads.front();
    auto& ranges = pending_download_ranges.front();
    auto& async_buffer = async_buffers.front();
    u8* base = async_buffer->mapped_span.data();
    const size_t base_offset = async_buffer->offset;
    DAddr landing_begin = ~DAddr{0};
    DAddr landing_end = 0;
    for (const auto& copy : downloads) {
        landing_begin = (std::min)(landing_begin, static_cast<DAddr>(copy.src_offset));
        landing_end = (std::max)(landing_end, static_cast<DAddr>(copy.src_offset + copy.size));
    }
    const VideoCore::DownloadLanding landing{landing_begin, landing_end};
    // This runs on the fencing thread while the CPU keeps writing: CPU writes collected since the
    // copy was taken are newer than it, and the GPU thread hasn't dropped them from `ranges` yet.
    const Common::RangeSet<DAddr> cpu_written = PendingCpuWriteRanges();
    for (const auto& copy : downloads) {
        const DAddr device_addr = static_cast<DAddr>(copy.src_offset);
        const u64 dst_offset = copy.dst_offset - base_offset;
        const u8* read_mapped_memory = base + dst_offset;
        // Only what no write replaced since the copy was taken: the rest is older than guest
        // memory (CPU writes) or than the GPU's copy (GPU writes, still to be downloaded).
        ranges.ForEachInRange(device_addr, copy.size, [&](DAddr start, DAddr end) {
            WriteDownloadedMemory(cpu_written, start, &read_mapped_memory[start - device_addr],
                                  end - start);
            gpu_modified_ranges.Subtract(start, end - start);
        });
    }
    // Its data is read: free it now rather than at the next frame, which is seconds away when
    // the GPU is behind. It is reused only once the GPU passes the current tick.
    async_download_bytes -= async_buffer->mapped_span.size();
    runtime.FreeDeferredStagingBuffer(*async_buffer);
    async_buffers.pop_front();
    pending_downloads.pop_front();
    pending_download_ranges.pop_front();
}

template <class P>
bool BufferCache<P>::TryDownloadIdle(DAddr device_addr, u64 size) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    if (!gpu_modified_ranges.Intersects(device_addr, size)) {
        return true;
    }
    if constexpr (requires { runtime.IsHostReadReady(u64{}); }) {
        bool ready = true;
        ForEachBufferInRange(device_addr, size, [&](BufferId, Buffer& buffer) {
            const DAddr start = (std::max)(buffer.CpuAddr(), device_addr);
            const DAddr end = (std::min)(buffer.CpuAddr() + buffer.SizeBytes(), device_addr + size);
            if (!ready || start >= end || !gpu_modified_ranges.Intersects(start, end - start)) {
                return;
            }
            ready = !buffer.Mapped().empty() &&
                    runtime.IsHostReadReady(
                        (std::max)(buffer.LastGpuWriteTick(), buffer.getWriteTick()));
        });
        if (!ready) {
            return false;
        }
        ForEachBufferInRange(device_addr, size, [&](BufferId, Buffer& buffer) {
            const DAddr start = (std::max)(buffer.CpuAddr(), device_addr);
            const DAddr end = (std::min)(buffer.CpuAddr() + buffer.SizeBytes(), device_addr + size);
            if (start < end) {
                DownloadBufferMemory(buffer, start, end - start);
            }
        });
        return !gpu_modified_ranges.Intersects(device_addr, size);
    } else {
        return false;
    }
}

template <class P>
bool BufferCache<P>::IsRegionGpuModified(DAddr addr, size_t size) {
    // One lookup instead of visiting every range inside (~4% of the GPU thread for title 1's
    // inline uploads once GPU-written ranges are no longer cleared by downloads).
    return gpu_modified_ranges.Intersects(addr, size);
}

template <class P>
bool BufferCache<P>::IsRegionFullyGpuModified(DAddr addr, size_t size) {
    if (size == 0) {
        return true;
    }
    size_t covered = 0;
    gpu_modified_ranges.ForEachInRange(addr, size,
                                       [&](DAddr lower, DAddr upper) { covered += upper - lower; });
    return covered >= size;
}

template <class P>
bool BufferCache<P>::ComputeWritesHoldGpuData() {
    // DUFOLIUM_ASYNC_COMPUTE_SKIP.
    bool holds = true;
    ForEachEnabledBit(channel_state->enabled_compute_storage_buffers &
                          channel_state->written_compute_storage_buffers,
                      [&](u32 index) {
                          const Binding& binding = channel_state->compute_storage_buffers[index];
                          // As much as BindHostComputeStorageBuffers marks written
                          const bool native =
                              ((channel_state->native_compute_storage_buffers >> index) & 1) != 0;
                          const u32 size =
                              native ? (std::min)(binding.size,
                                                  channel_state->compute_storage_write_marks[index])
                                     : binding.size;
                          // A binding split over device ranges is not judged: it waits.
                          holds = holds && binding.segment_count <= 1 &&
                                  IsRegionFullyGpuModified(binding.device_addr, size);
                      });
    ForEachEnabledBit(channel_state->enabled_compute_texture_buffers &
                          channel_state->written_compute_texture_buffers,
                      [&](u32 index) {
                          const Binding& binding = channel_state->compute_texture_buffers[index];
                          holds = holds &&
                                  IsRegionFullyGpuModified(binding.device_addr, binding.size);
                      });
    return holds;
}

template <class P>
bool BufferCache<P>::IsRegionRegistered(DAddr addr, size_t size) {
    const DAddr end_addr = addr + size;
    const u64 page_end = Common::DivCeil(end_addr, CACHING_PAGESIZE);
    for (u64 page = addr >> CACHING_PAGEBITS; page < page_end;) {
        const BufferId buffer_id = page_table[page];
        if (!buffer_id) {
            ++page;
            continue;
        }
        Buffer& buffer = slot_buffers[buffer_id];
        const DAddr buf_start_addr = buffer.CpuAddr();
        const DAddr buf_end_addr = buf_start_addr + buffer.SizeBytes();
        if (buf_start_addr < end_addr && addr < buf_end_addr) {
            return true;
        }
        page = Common::DivCeil(end_addr, CACHING_PAGESIZE);
    }
    return false;
}

template <class P>
bool BufferCache<P>::IsRegionCpuModified(DAddr addr, size_t size) {
    return memory_tracker.IsRegionCpuModified(addr, size);
}

template <class P>
void BufferCache<P>::BindHostIndexBuffer() {
    Buffer& buffer = slot_buffers[channel_state->index_buffer.buffer_id];
    TouchBuffer(buffer, channel_state->index_buffer.buffer_id);
    const u32 offset = buffer.Offset(channel_state->index_buffer.device_addr);
    const u32 size = channel_state->index_buffer.size;
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    if constexpr (requires { runtime.BindHostUint8IndexBuffer(std::span<const u8>{}); }) {
        if (draw_state.index_buffer.format == Maxwell::IndexFormat::UnsignedByte &&
            draw_state.topology != Maxwell::PrimitiveTopology::Quads &&
            draw_state.topology != Maxwell::PrimitiveTopology::QuadStrip &&
            runtime.WidensUint8IndicesOnHost()) {
            std::span<const u8> indices;
            const auto& index_buffer = draw_state.index_buffer;
            const u32 guest_size = (std::min)(
                static_cast<u32>(index_buffer.EndAddress() - index_buffer.StartAddress()),
                index_buffer.first + index_buffer.count);
            if (!draw_state.inline_index_draw_indexes.empty()) {
                indices = std::span{draw_state.inline_index_draw_indexes.data(), size};
            } else if (guest_size != 0 &&
                       !IsRegionGpuModified(channel_state->index_buffer.device_addr, guest_size)) {
                guest_uint8_indices.resize(guest_size);
                device_memory.ReadBlockUnsafe(channel_state->index_buffer.device_addr,
                                              guest_uint8_indices.data(), guest_size);
                indices = guest_uint8_indices;
            }
            if (!indices.empty()) {
                runtime.BindHostUint8IndexBuffer(indices);
                return;
            }
        }
    }
    if (draw_state.inline_index_draw_indexes.empty()) {
        SynchronizeGeometryBuffer(NUM_VERTEX_BUFFERS, channel_state->index_buffer.buffer_id,
                                  channel_state->index_buffer.device_addr, size);
    } else {
        if constexpr (USE_MEMORY_MAPS_FOR_UPLOADS) {
            auto upload_staging = runtime.UploadStagingBuffer(size);
            std::array<BufferCopy, 1> copies{{BufferCopy{.src_offset = upload_staging.offset, .dst_offset = 0, .size = size}}};
            std::memcpy(upload_staging.mapped_span.data(), draw_state.inline_index_draw_indexes.data(), size);
            runtime.CopyBuffer(buffer, upload_staging.buffer, copies, true);
        } else {
            buffer.ImmediateUpload(0, draw_state.inline_index_draw_indexes);
        }
    }
    if constexpr (HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT) {
        const u32 new_offset = offset + draw_state.index_buffer.first * u32(draw_state.index_buffer.FormatSizeInBytes());
        runtime.BindIndexBuffer(buffer, new_offset, size);
    } else {
        buffer.MarkUsage(offset, size);
        runtime.BindIndexBuffer(draw_state.topology, draw_state.index_buffer.format, draw_state.index_buffer.first, draw_state.index_buffer.count, buffer, offset, size);
    }
}

template <class P>
void BufferCache<P>::BindHostVertexBuffer(u32 index, Buffer& buffer, u32 offset, u32 size,
                                          u32 stride) {
    if constexpr (IS_OPENGL) {
        runtime.BindVertexBuffer(index, buffer, offset, size, stride);
    } else {
        runtime.BindVertexBuffer(index, buffer.Handle(), offset, size, stride);
    }
}

template <class P>
Binding& BufferCache<P>::VertexBufferSlot(u32 index) {
    ASSERT(index < NUM_VERTEX_BUFFERS);
    return v_buffer[index];
}

template <class P>
const Binding& BufferCache<P>::VertexBufferSlot(u32 index) const {
    ASSERT(index < NUM_VERTEX_BUFFERS);
    return v_buffer[index];
}

template <class P>
void BufferCache<P>::UpdateVertexBufferSlot(u32 index, const Binding& binding) {
    Binding& slot = VertexBufferSlot(index);
    if (slot.device_addr != binding.device_addr || slot.size != binding.size) {
        ++vertex_buffers_serial;
    }
    slot = binding;
    if (binding.buffer_id != NULL_BUFFER_ID && binding.size != 0) {
        enabled_vertex_buffers_mask |= (1u << index);
    } else {
        enabled_vertex_buffers_mask &= ~(1u << index);
    }
}

template <class P>
void BufferCache<P>::MarkVertexBuffersStale(DAddr device_addr, u64 size) {
    if constexpr (requires { runtime.IsVertexRepacked(u32{}); }) {
        u32 mask = enabled_vertex_buffers_mask;
        while (mask != 0) {
            const u32 index = std::countr_zero(mask);
            mask &= mask - 1;
            const Binding& binding = v_buffer[index];
            if (device_addr < binding.device_addr + binding.size &&
                binding.device_addr < device_addr + size) {
                stale_vertex_buffers_mask |= 1U << index;
            }
        }
    }
}

template <class P>
void BufferCache<P>::RefreshRepackedVertexBuffers() {
    if constexpr (requires { runtime.IsVertexRepacked(u32{}); }) {
        u32 mask = std::exchange(stale_vertex_buffers_mask, 0) & enabled_vertex_buffers_mask;
        auto& flags = maxwell3d->dirty.flags;
        while (mask != 0) {
            const u32 index = std::countr_zero(mask);
            mask &= mask - 1;
            if (runtime.IsVertexRepacked(index)) {
                flags[Dirty::VertexBuffer0 + index] = true;
            }
        }
    }
}

template <class P>
void BufferCache<P>::BindHostVertexBuffers() {
    RefreshRepackedVertexBuffers();

    const bool use_optimized_vertex_buffers = UseOptimizedVertexBuffers();

    if (use_optimized_vertex_buffers) {
        auto& flags = maxwell3d->dirty.flags;
        u32 enabled_mask = enabled_vertex_buffers_mask;
        HostBindings<Buffer> bindings{};
        u32 last_index = (std::numeric_limits<u32>::max)();
        const auto flush_bindings = [&]() {
            if (bindings.buffers.empty()) {
                return;
            }
            bindings.max_index = bindings.min_index + static_cast<u32>(bindings.buffers.size());
            runtime.BindVertexBuffers(bindings);
            bindings = HostBindings<Buffer>{};
            last_index = (std::numeric_limits<u32>::max)();
        };
        while (enabled_mask != 0) {
            const u32 index = std::countr_zero(enabled_mask);
            enabled_mask &= (enabled_mask - 1);
            const Binding& binding = VertexBufferSlot(index);
            Buffer& buffer = slot_buffers[binding.buffer_id];
            TouchBufferOnce(vertex_touches[index], buffer, binding.buffer_id);
            TimeBindPart(BindPart::VertexSync, [&] {
                SynchronizeGeometryBuffer(index, binding.buffer_id, binding.device_addr,
                                          binding.size);
            });
            const u64 tick = UsageTick();
            if (!flags[Dirty::VertexBuffer0 + index]) {
                if (vertex_usage_tick[index] != tick) {
                    vertex_usage_tick[index] = tick;
                    buffer.MarkUsage(buffer.Offset(binding.device_addr), binding.size);
                }
                flush_bindings();
                continue;
            }
            flags[Dirty::VertexBuffer0 + index] = false;
            const u32 stride = maxwell3d->regs.vertex_streams[index].stride;
            const u32 offset = buffer.Offset(binding.device_addr);
            buffer.MarkUsage(offset, binding.size);
            vertex_usage_tick[index] = tick;
            if (!bindings.buffers.empty() && index != last_index + 1) {
                flush_bindings();
            }
            if (bindings.buffers.empty()) {
                bindings.min_index = index;
            }
            bindings.buffers.push_back(&buffer);
            bindings.offsets.push_back(offset);
            bindings.sizes.push_back(binding.size);
            bindings.strides.push_back(stride);
            last_index = index;
        }
        flush_bindings();
    } else {
        HostBindings<typename P::Buffer> host_bindings;
        bool any_valid{false};
        auto& flags = maxwell3d->dirty.flags;
        for (u32 index = 0; index < NUM_VERTEX_BUFFERS; ++index) {
            const Binding& binding = channel_state->vertex_buffers[index];
            Buffer& buffer = slot_buffers[binding.buffer_id];
            TouchBuffer(buffer, binding.buffer_id);
            SynchronizeBuffer(buffer, binding.device_addr, binding.size);
            if (!flags[Dirty::VertexBuffer0 + index]) {
                const u64 tick = UsageTick();
                if (vertex_usage_tick[index] != tick) {
                    vertex_usage_tick[index] = tick;
                    buffer.MarkUsage(buffer.Offset(binding.device_addr), binding.size);
                }
                continue;
            }
            flags[Dirty::VertexBuffer0 + index] = false;

            host_bindings.min_index = (std::min)(host_bindings.min_index, index);
            host_bindings.max_index = (std::max)(host_bindings.max_index, index);
            any_valid = true;
        }

        if (any_valid) {
            host_bindings.max_index++;
            for (u32 index = host_bindings.min_index; index < host_bindings.max_index; index++) {
                flags[Dirty::VertexBuffer0 + index] = false;

                const Binding& binding = channel_state->vertex_buffers[index];
                Buffer& buffer = slot_buffers[binding.buffer_id];

                const u32 stride = maxwell3d->regs.vertex_streams[index].stride;
                const u32 offset = buffer.Offset(binding.device_addr);
                buffer.MarkUsage(offset, binding.size);

                host_bindings.buffers.push_back(&buffer);
                host_bindings.offsets.push_back(offset);
                host_bindings.sizes.push_back(binding.size);
                host_bindings.strides.push_back(stride);
            }
            runtime.BindVertexBuffers(host_bindings);
        }
    }
}

template <class P>
void BufferCache<P>::BindHostDrawIndirectBuffers() {
    const auto bind_buffer = [this](const Binding& binding) {
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        SynchronizeBuffer(buffer, binding.device_addr, binding.size);
        if (Nx2UploadStats::MarkIndirectUsage()) {
            buffer.MarkUsage(buffer.Offset(binding.device_addr), binding.size);
        }
    };
    if (current_draw_indirect->include_count) {
        bind_buffer(channel_state->count_buffer_binding);
    }
    bind_buffer(channel_state->indirect_buffer_binding);
}

template <class P>
void BufferCache<P>::BindHostGraphicsUniformBuffers(size_t stage) {
    u32 dirty = ~0U;
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        dirty = std::exchange(channel_state->dirty_uniform_buffers[stage], 0);
    }
    u32 binding_index = 0;
    ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[stage], [&](u32 index) {
        const bool needs_bind = ((dirty >> index) & 1) != 0;
        BindHostGraphicsUniformBuffer(stage, index, binding_index, needs_bind);
        if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
            ++binding_index;
        }
    });
}

template <class P>
void BufferCache<P>::BindHostGraphicsUniformBuffer(size_t stage, u32 index, u32 binding_index, bool needs_bind) {
    u64 checks_start = BindTimingOn() ? BindTicks() : 0;
    ++channel_state->uniform_cache_shots[0];
    // Bank 24 (root table 0, NVN2's push constants) is read from bank 17, which such games do not
    // bind: stream the table's current words as that buffer.
    if (index == 17 && maxwell3d->root_tables.loaded && channel_state->uniform_buffers[stage][index].size == 0) {
        const auto& words = maxwell3d->root_tables.tables[0];
        const u32 size = (*channel_state->uniform_buffer_sizes)[stage][index];
        const u32 copied = (std::min)(size, static_cast<u32>(sizeof(words)));
        if constexpr (IS_OPENGL) {
            std::array<u8, sizeof(words)> data{};
            std::memcpy(data.data(), words.data(), copied);
            runtime.BindFastUniformBuffer(stage, binding_index, copied);
            runtime.PushFastUniformBuffer(stage, binding_index, std::span<const u8>(data.data(), copied));
        } else {
            const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
            std::memset(span.data(), 0, span.size());
            std::memcpy(span.data(), words.data(), copied);
        }
        channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
        channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
        Nx2Profile::CountSite("ubo root table", 0, copied);
        return;
    }
    const Binding& binding = channel_state->uniform_buffers[stage][index];
    const DAddr device_addr = binding.device_addr;
    const u32 size = (std::min)(binding.size, (*channel_state->uniform_buffer_sizes)[stage][index]);
    Buffer& buffer = slot_buffers[binding.buffer_id];
    const u64 touch_start = BindTimingOn() ? BindTicks() : 0;
    TouchBufferOnce(uniform_touches[stage][index], buffer, binding.buffer_id);
    u64 bank_start = BindTimingOn() ? BindTicks() : 0;
    if (BindTimingOn()) {
        bind_timing.ticks[static_cast<size_t>(BindPart::UniformCheckTouch)] +=
            bank_start - touch_start;
    }
    const bool has_host_buffer = binding.buffer_id != NULL_BUFFER_ID;
    const u32 offset = has_host_buffer ? buffer.Offset(device_addr) : 0;
    const bool needs_alignment_stream = [&]() {
        if constexpr (IS_OPENGL) {
            return false;
        } else {
            if (!has_host_buffer) {
                return false;
            }
            const u32 alignment = runtime.GetUniformBufferAlignment();
            return alignment > 1 && (offset % alignment) != 0;
        }
    }();
    // Native programs keep tables next to their code in a 64 KiB bank read with indirect offsets
    // (another game: the dialogue box corners in c1). Writes to that memory can go unnoticed by
    // the memory tracker, leaving stale host contents, so upload such a bank again once per frame.
    const auto upload_bank = [&] {
        const u64 upload_start = BindTimingOn() ? BindTicks() : 0;
        // The bank size is only an upper limit: stop at the end of the mapped memory.
        u64 mapped_size = 0;
        while (mapped_size < size &&
               device_memory.template GetPointer<u8>(device_addr + mapped_size) != nullptr) {
            mapped_size += Core::DEVICE_PAGESIZE - ((device_addr + mapped_size) & Core::DEVICE_PAGEMASK);
        }
        const u64 upload_size = (std::min<u64>)(mapped_size, size);
        if (upload_size != 0) {
            std::array<BufferCopy, 1> copies{BufferCopy{
                .src_offset = 0,
                .dst_offset = buffer.Offset(device_addr),
                .size = upload_size,
            }};
            UploadMemory(buffer, upload_size, upload_size, copies);
        }
        if (BindTimingOn()) {
            const u64 upload_end = BindTicks();
            bind_timing.ticks[static_cast<size_t>(BindPart::UniformBankUpload)] +=
                upload_end - upload_start;
            // Sizing a skip of unchanged banks (outside the timed part, which resumes below).
            ++bind_timing.bank_uploads;
            bind_timing.bank_upload_bytes += upload_size;
            if (upload_size != 0) {
                native_bank_scratch.resize(upload_size);
                device_memory.ReadBlockUnsafe(device_addr, native_bank_scratch.data(), upload_size);
                const u64 hash = Common::CityHash64(
                    reinterpret_cast<const char*>(native_bank_scratch.data()), upload_size);
                const auto [it, fresh] = native_bank_hashes.try_emplace(device_addr, hash);
                if (!fresh) {
                    bind_timing.bank_uploads_same += it->second == hash ? 1 : 0;
                    it->second = hash;
                }
                // Bytes earlier uploads this frame already covered, then merge this range in.
                DAddr begin = device_addr;
                DAddr end = device_addr + upload_size;
                u64 covered = 0;
                auto range = native_bank_ranges.upper_bound(begin);
                if (range != native_bank_ranges.begin()) {
                    --range;
                }
                while (range != native_bank_ranges.end() && range->first <= end) {
                    if (range->second < begin) {
                        ++range;
                        continue;
                    }
                    covered += (std::min)(range->second, device_addr + upload_size) -
                               (std::max)(range->first, device_addr);
                    begin = (std::min)(begin, range->first);
                    end = (std::max)(end, range->second);
                    range = native_bank_ranges.erase(range);
                }
                native_bank_ranges.emplace(begin, end);
                bind_timing.bank_upload_bytes_covered += covered;
                bind_timing.bank_uploads_covered += covered == upload_size ? 1 : 0;
                // Pages already carried this frame with the same bytes: a skip is only safe
                // for an upload whose every page matches the last upload of it this frame.
                bool all_same = true;
                std::array<u8, Core::DEVICE_PAGESIZE> page_bytes;
                for (DAddr page = device_addr & ~static_cast<DAddr>(Core::DEVICE_PAGEMASK);
                     page < device_addr + upload_size; page += Core::DEVICE_PAGESIZE) {
                    device_memory.ReadBlockUnsafe(page, page_bytes.data(), page_bytes.size());
                    const u64 page_hash = Common::CityHash64(
                        reinterpret_cast<const char*>(page_bytes.data()), page_bytes.size());
                    const auto [entry, first] = native_bank_page_hashes.try_emplace(page, page_hash);
                    all_same &= !first && entry->second == page_hash;
                    entry->second = page_hash; // the bytes the host buffer now holds
                }
                bind_timing.bank_uploads_covered_same += covered == upload_size && all_same ? 1 : 0;
            }
            // Leave the hashing out of the checks timers.
            const u64 hashed = BindTicks() - upload_end;
            checks_start += hashed;
            bank_start += hashed;
        }
    };
    // DUFOLIUM_PERF_UBO_BANK_MEMO=1: a slot that found the same bank in the set this frame skips
    // the hash lookup (the bank was uploaded, or found, earlier this frame). Same uploads.
    static const bool bank_memo_on = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_UBO_BANK_MEMO");
        return value != nullptr && value[0] == '1';
    }();
    if (bank_memo_on && !Nx2Perf::Verify()) {
        if (has_host_buffer && (*channel_state->uniform_buffer_sizes)[stage][index] == 0x10000 &&
            size != 0 && gpu_memory != nullptr && gpu_memory->UsesNativeTiling()) {
            NativeBankMemo& memo = native_bank_memos[stage][index];
            if (memo.device_addr != device_addr || memo.frame != native_bank_frame) {
                bool in_set = native_indirect_uniforms_this_frame.contains(device_addr);
                if (!in_set && !memory_tracker.IsRegionGpuModified(device_addr, size)) {
                    native_indirect_uniforms_this_frame.insert(device_addr);
                    upload_bank();
                    in_set = true;
                }
                if (in_set) {
                    memo = {device_addr, native_bank_frame};
                }
            }
        }
    } else if (has_host_buffer && (*channel_state->uniform_buffer_sizes)[stage][index] == 0x10000 &&
               size != 0 && gpu_memory != nullptr && gpu_memory->UsesNativeTiling() &&
               (Nx2Perf::Verify() || !native_indirect_uniforms_this_frame.contains(device_addr)) &&
               !memory_tracker.IsRegionGpuModified(device_addr, size) &&
               native_indirect_uniforms_this_frame.insert(device_addr).second) {
        upload_bank();
    }
    const u64 modified_start = BindTimingOn() ? BindTicks() : 0;
    const bool use_fast_buffer = needs_alignment_stream
        || (has_host_buffer && size <= channel_state->uniform_buffer_skip_cache_size
            && !memory_tracker.IsRegionGpuModified(device_addr, size));
    if (BindTimingOn()) {
        const u64 checks_end = BindTicks();
        bind_timing.ticks[static_cast<size_t>(BindPart::UniformChecks)] += checks_end - checks_start;
        bind_timing.ticks[static_cast<size_t>(BindPart::UniformCheckBank)] +=
            modified_start - bank_start;
        bind_timing.ticks[static_cast<size_t>(BindPart::UniformCheckGpuModified)] +=
            checks_end - modified_start;
    }
    if (use_fast_buffer) {
        if constexpr (IS_OPENGL) {
            if (runtime.HasFastBufferSubData()) {
                // Fast path for Nvidia
                const bool should_fast_bind =
                    !HasFastUniformBufferBound(stage, binding_index) ||
                    channel_state->uniform_buffer_binding_sizes[stage][binding_index] != size;
                if (should_fast_bind) {
                    // We only have to bind when the currently bound buffer is not the fast version
                    channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
                    channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
                    runtime.BindFastUniformBuffer(stage, binding_index, size);
                }
                const auto span = ImmediateBufferWithData(device_addr, size);
                runtime.PushFastUniformBuffer(stage, binding_index, span);
                return;
            }
        }
        channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
        channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
        // Stream buffer path to avoid stalling on non-Nvidia drivers or Vulkan
        bool streamed = false;
        if constexpr (!IS_OPENGL && VideoCommon::StreamUniformReusable<Runtime>) {
            // The same bytes as this slot's previous bind, in the same command buffer: bind that
            // stream allocation again instead of allocating and copying (uniform_stream_reuse.h).
            // DUFOLIUM_UBOREUSE=0 turns it off.
            if (VideoCommon::UniformStreamReuseEnabled()) {
                streamed = VideoCommon::BindSmallUniformReusing(
                    runtime, device_memory, stage, index, binding_index, device_addr, size);
            }
        }
        if (!streamed) {
            const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
            device_memory.ReadBlockUnsafe(device_addr, span.data(), size);
        }
        // PERF-25: small uniform buffers streamed (copied) or the previous copy reused.
        if (!streamed) {
            Nx2Profile::CountSite("ubo stream copied (no reuse)", 0, size);
            ++ubo_stats.streamed_copied;
            ubo_stats.streamed_copied_bytes += size;
        } else {
            ++ubo_stats.streamed_reused;
        }
        return;
    }
    // Classic cached path
    const u64 cached_start = BindTimingOn() ? BindTicks() : 0;
    SCOPE_EXIT {
        if (BindTimingOn()) {
            bind_timing.ticks[static_cast<size_t>(BindPart::UniformCached)] +=
                BindTicks() - cached_start;
        }
    };
    if (SynchronizeBuffer(buffer, device_addr, size)) {
        ++channel_state->uniform_cache_hits[0];
        Nx2Profile::CountSite("ubo cached clean", 0);
        ++ubo_stats.cached_clean;
    } else {
        Nx2Profile::CountSite("ubo cached uploaded", 0, size);
        ++ubo_stats.cached_uploaded;
        ubo_stats.cached_uploaded_bytes += size;
    }
    // Skip binding if it's not needed and if the bound buffer is not the fast version
    // This exists to avoid instances where the fast buffer is bound and a GPU write happens
    needs_bind |= HasFastUniformBufferBound(stage, binding_index);
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        needs_bind |= channel_state->uniform_buffer_binding_sizes[stage][binding_index] != size;
    }
    if (!needs_bind) {
        Nx2Profile::CountSite("ubo bind skipped (unchanged)", 0);
        ++ubo_stats.bind_skipped;
        return;
    }
    Nx2Profile::CountSite("ubo bound", 0, size);
    if constexpr (IS_OPENGL) {
        // Mark the index as dirty if offset doesn't match
        const bool is_copy_bind = offset != 0 && !runtime.SupportsNonZeroUniformOffset();
        channel_state->dirty_uniform_buffers[stage] |= (is_copy_bind ? 1U : 0U) << index;
    }
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
    }
    buffer.MarkUsage(offset, size);
    if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
        runtime.BindUniformBuffer(stage, binding_index, buffer, offset, size);
    } else {
        runtime.BindUniformBuffer(buffer, offset, size);
    }
    channel_state->fast_bound_uniform_buffers[stage] &= ~(1u << binding_index);
}

template <class P>
void BufferCache<P>::RefreshMultiRangeSegments(std::vector<MultiRangeSegment>& pool) {
    if constexpr (requires { runtime.BindMultiRangeStorageBuffer(u64{}, bool{}); }) {
        VideoCommon::RefreshMultiRangeSegments(
            std::span{pool}, [this](BufferId id) { return slot_buffers.contains(id); },
            [this](DAddr address, u32 size) {
                return FindBuffer(address, size, runtime.PrefersSparseSources());
            });
    }
}

template <class P>
void BufferCache<P>::ResolveMultiRangeStorage(Binding& binding, bool is_written,
                                              std::vector<MultiRangeSegment>& pool) {
    binding.segment_first = 0;
    binding.segment_count = 0;
    if constexpr (requires { runtime.BindMultiRangeStorageBuffer(u64{}, bool{}); }) {
        if (binding.gpu_addr == 0 || binding.size == 0) {
            return;
        }
        if (is_written && !runtime.PrefersSparseSources()) {
            return;
        }
        // PERF-55: a read-only pool clipped at a seam spans its whole GPU range here.
        const u32 range_size = binding.span_size > binding.size ? binding.span_size : binding.size;
        // A range inside one 4 KiB page has one segment at most. Another game binds a new written
        // address in most draws; each such miss walked the page table and added a cache entry.
        if ((binding.gpu_addr >> 12) == ((binding.gpu_addr + range_size - 1) >> 12)) {
            return;
        }
        // DUFOLIUM_PERF_DRAW_KEEP: ranges found in one segment,
        // until a map changes: the query is a hash lookup, for every storage binding of every
        // draw.
        const bool keep = DrawKeep();
        const u64 map_serial = keep ? gpu_memory->MapSerial() : 0;
        SingleRangeMemo& memo = single_ranges[(binding.gpu_addr >> 8) % single_ranges.size()];
        const bool memo_hit = keep && memo.memory == gpu_memory && memo.map_serial == map_serial &&
                              memo.gpu_addr == binding.gpu_addr && range_size <= memo.size;
        if (memo_hit && !Nx2Perf::Verify()) {
            return;
        }
        const VirtualSegments* found =
            virtual_ranges.Query(*gpu_memory, binding.gpu_addr, range_size);
        if (!found || found->size() < 2) {
            // No segments also means a gap: a shorter range at the address may still be split.
            if (keep && found && found->size() == 1) {
                memo = {gpu_memory, map_serial, binding.gpu_addr, range_size};
            }
            return;
        }
        if (memo_hit) {
            LOG_ERROR(HW_GPU, "Nx2Perf storage range: {:#x}+{:#x} remembered in one segment, has {}",
                      binding.gpu_addr, range_size, found->size());
        }
        const VirtualSegments segments = *found;
        const u32 first = static_cast<u32>(pool.size());
        const bool prefer_sparse = runtime.PrefersSparseSources();
        for (const VirtualSegment& segment : segments) {
            const BufferId buffer_id =
                FindBuffer(segment.device_addr, segment.size, prefer_sparse);
            if (!buffer_id) {
                pool.resize(first);
                return;
            }
            pool.push_back(MultiRangeSegment{
                .buffer_id = buffer_id,
                .device_addr = segment.device_addr,
                .size = segment.size,
            });
        }
        binding.segment_first = first;
        binding.segment_count = static_cast<u32>(segments.size());
    }
}

template <class P>
bool BufferCache<P>::BindMultiRangeStorage(const Binding& binding, bool is_written,
                                           std::span<const MultiRangeSegment> pool,
                                           u64 write_mark_limit) {
    if constexpr (requires { runtime.BindMultiRangeStorageBuffer(u64{}, bool{}); }) {
        if (binding.segment_count < 2) {
            return false;
        }
        if (binding.segment_first > pool.size() ||
            binding.segment_count > pool.size() - binding.segment_first) {
            return false;
        }
        const auto segments = pool.subspan(binding.segment_first, binding.segment_count);
        if (!MultiRangeSegmentsLive(segments,
                                    [this](BufferId id) { return slot_buffers.contains(id); })) {
            return false;
        }
        const u64 key = (static_cast<u64>(gpu_memory->GetID()) << 48) ^ binding.gpu_addr;
        runtime.ResetMultiRange();
        for (u32 index = 0; index < binding.segment_count; ++index) {
            const MultiRangeSegment& segment = pool[binding.segment_first + index];
            Buffer& buffer = slot_buffers[segment.buffer_id];
            TouchBuffer(buffer, segment.buffer_id);
            SynchronizeBuffer(buffer, segment.device_addr, segment.size);
            const u32 offset = buffer.Offset(segment.device_addr);
            buffer.MarkUsage(offset, segment.size);
            if (is_written && write_mark_limit != 0) {
                // write_mark_limit: the native write mark (BindComputeStorageBuffer), spread over
                // the segments in order.
                const u32 mark = static_cast<u32>(std::min<u64>(segment.size, write_mark_limit));
                MarkWrittenBuffer(segment.buffer_id, segment.device_addr, mark);
                if (write_mark_limit != ~u64{0}) {
                    write_mark_limit -= mark;
                }
            }
            runtime.PushMultiRangeSource(buffer, offset, segment.size);
        }
        return BindFreshMultiRangeStorage(runtime, key, is_written);
    } else {
        return false;
    }
}

template <class P>
void BufferCache<P>::BindHostGraphicsStorageBuffers(size_t stage) {
    u32 binding_index = 0;
    WriteExtentBinding& extents = graphics_write_extents[stage];
    // DUFOLIUM_BIND_TIMING=1: the parts of the storage binds (log only).
    const bool timing = BindTimingOn();
    u64 mark = timing ? BindTicks() : 0;
    const auto lap = [&](BindPart part) {
        if (timing) {
            const u64 now = BindTicks();
            bind_timing.ticks[static_cast<size_t>(part)] += now - mark;
            mark = now;
        }
    };
    if constexpr (HAS_WRITE_EXTENTS) {
        ProcessWriteExtents();
        if (extents.mask != 0) {
            extents.slot = runtime.AllocateWriteExtents(extents.index);
        }
    }
    lap(BindPart::StorageExtents);
    ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
        if constexpr (HAS_WRITE_EXTENTS) {
            if (index == extents.index) {
                runtime.BindWriteExtents(extents.slot, extents.index);
                lap(BindPart::StorageExtents);
                return;
            }
        }
        const Binding& binding = channel_state->storage_buffers[stage][index];
        const bool is_written = ((channel_state->written_storage_buffers[stage] >> index) & 1) != 0;
        if (BindMultiRangeStorage(binding, is_written, graphics_segments)) {
            lap(BindPart::StorageMultiRange);
            return;
        }
        lap(BindPart::StorageMultiRange);
        Buffer& buffer = slot_buffers[binding.buffer_id];
        const u64 touch_start = mark;
        TouchBuffer(buffer, binding.buffer_id);
        if (timing) {
            bind_timing.ticks[static_cast<size_t>(BindPart::StorageTouch)] +=
                BindTicks() - touch_start;
        }
        const u32 size = binding.size;
        const u64 upload_ticks_before = timing ? bind_timing.sync_upload_ticks : 0;
        const u64 upload_bytes_before = timing ? bind_timing.sync_upload_bytes : 0;
        // DUFOLIUM_PERF_STORAGE_SYNC_MEMO=1: skip the scan of a binding no CPU mark reached since
        // its last scan (the vertex buffers' rule, SynchronizeGeometryBuffer).
        static const bool storage_sync_memo = [] {
            const char* const value = std::getenv("DUFOLIUM_PERF_STORAGE_SYNC_MEMO");
            const bool on = value != nullptr && value[0] == '1';
            LOG_INFO(HW_GPU, "Perf storage sync memo: {} (DUFOLIUM_PERF_STORAGE_SYNC_MEMO)",
                     on ? "on" : "off");
            return on;
        }();
        if (storage_sync_memo) {
            SynchronizeStorageBuffer(stage, index, binding.buffer_id, binding.device_addr, size);
        } else {
            SynchronizeBuffer(buffer, binding.device_addr, size);
        }
        if (timing) {
            ++bind_timing.storage_binds;
            bind_timing.storage_bytes_bound += size;
            bind_timing.ticks[static_cast<size_t>(BindPart::StorageSyncUpload)] +=
                bind_timing.sync_upload_ticks - upload_ticks_before;
            if (bind_timing.sync_upload_bytes != upload_bytes_before) {
                ++bind_timing.storage_uploads;
                bind_timing.storage_upload_bytes +=
                    bind_timing.sync_upload_bytes - upload_bytes_before;
            }
        }

        const u32 offset = buffer.Offset(binding.device_addr);
        buffer.MarkUsage(offset, size);
        lap(BindPart::StorageSync);

        if (is_written) {
            u32 marked = size;
            if constexpr (HAS_WRITE_EXTENTS) {
                if (((extents.mask >> index) & 1) != 0) {
                    marked = WriteExtentMarkSize(binding.device_addr, size);
                    NoteWriteExtent(extents, index, binding.device_addr, size, marked);
                }
            }
            if (marked != 0) {
                MarkWrittenBuffer(binding.buffer_id, binding.device_addr, marked);
            }
        }
        lap(BindPart::StorageMarkWritten);

        if constexpr (NEEDS_BIND_STORAGE_INDEX) {
            runtime.BindStorageBuffer(stage, binding_index, buffer, offset, size, is_written);
            ++binding_index;
        } else {
            runtime.BindStorageBuffer(buffer, offset, size, is_written);
        }
        lap(BindPart::StorageRuntimeBind);
    });
}

template <class P>
void BufferCache<P>::BindHostGraphicsTextureBuffers(size_t stage) {
    ForEachEnabledBit(channel_state->enabled_texture_buffers[stage], [&](u32 index) {
        const TextureBufferBinding& binding = channel_state->texture_buffers[stage][index];
        Buffer& buffer = slot_buffers[binding.buffer_id];
        const u32 size = binding.size;
        SynchronizeBuffer(buffer, binding.device_addr, size);

        const bool is_written = ((channel_state->written_texture_buffers[stage] >> index) & 1) != 0;
        if (is_written) {
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size);
        }

        const u32 offset = buffer.Offset(binding.device_addr);
        const PixelFormat format = binding.format;
        buffer.MarkUsage(offset, size);
        if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
            if (((channel_state->image_texture_buffers[stage] >> index) & 1) != 0) {
                runtime.BindImageBuffer(buffer, offset, size, format);
            } else {
                runtime.BindTextureBuffer(buffer, offset, size, format);
            }
        } else {
            runtime.BindTextureBuffer(buffer, offset, size, format);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostTransformFeedbackBuffers() {
    if (maxwell3d->regs.transform_feedback_enabled == 0) {
        return;
    }
    HostBindings<typename P::Buffer> host_bindings;
    for (u32 index = 0; index < NUM_TRANSFORM_FEEDBACK_BUFFERS; ++index) {
        const Binding& binding = channel_state->transform_feedback_buffers[index];
        const auto& control = maxwell3d->regs.transform_feedback.controls[index];
        const bool has_layout = control.varying_count != 0 || control.stride != 0;

        Buffer* host_buffer = &slot_buffers[NULL_BUFFER_ID];
        u32 offset = 0;
        u32 size = 0;

        if (has_layout && binding.buffer_id != NULL_BUFFER_ID && binding.size != 0) {
            Buffer& buffer = slot_buffers[binding.buffer_id];
            TouchBuffer(buffer, binding.buffer_id);
            size = binding.size;
            SynchronizeBuffer(buffer, binding.device_addr, size);
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size);
            offset = buffer.Offset(binding.device_addr);
            buffer.MarkUsage(offset, size);
            host_buffer = &buffer;
        }

        host_bindings.buffers.push_back(host_buffer);
        host_bindings.offsets.push_back(offset);
        host_bindings.sizes.push_back(size);
    }
    runtime.BindTransformFeedbackBuffers(host_bindings);
}

template <class P>
void BufferCache<P>::BindHostComputeUniformBuffers() {
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        // Mark all uniform buffers as dirty
        channel_state->dirty_uniform_buffers.fill(~u32{0});
        channel_state->fast_bound_uniform_buffers.fill(0);
    }
    u32 binding_index = 0;
    ForEachEnabledBit(channel_state->enabled_compute_uniform_buffer_mask, [&](u32 index) {
        const Binding& binding = channel_state->compute_uniform_buffers[index];
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        const u32 size =
            (std::min)(binding.size, (*channel_state->compute_uniform_buffer_sizes)[index]);
        const bool has_host_buffer = binding.buffer_id != NULL_BUFFER_ID;
        const u32 offset = has_host_buffer ? buffer.Offset(binding.device_addr) : 0;
        const bool needs_alignment_stream = [&]() {
            if constexpr (IS_OPENGL) {
                return false;
            } else {
                if (!has_host_buffer) {
                    return false;
                }
                const u32 alignment = runtime.GetUniformBufferAlignment();
                return alignment > 1 && (offset % alignment) != 0;
            }
        }();
        // Small buffers the GPU has not written are streamed, as graphics ones are: synchronizing
        // them made every dispatch re-protect pages an inline upload had just unprotected (two
        // VirtualProtect calls per dispatch, ~4,000 dispatches a second in title 1).
        const bool use_fast_buffer =
            needs_alignment_stream ||
            (has_host_buffer && size <= channel_state->uniform_buffer_skip_cache_size &&
             !memory_tracker.IsRegionGpuModified(binding.device_addr, size));
        if constexpr (!IS_OPENGL) {
            if (use_fast_buffer) {
                const std::span<u8> span =
                    runtime.BindMappedUniformBuffer(0, binding_index, size);
                device_memory.ReadBlockUnsafe(binding.device_addr, span.data(), size);
                return;
            }
        }

        SynchronizeBuffer(buffer, binding.device_addr, size);

        buffer.MarkUsage(offset, size);
        if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
            runtime.BindComputeUniformBuffer(binding_index, buffer, offset, size);
            ++binding_index;
        } else {
            runtime.BindUniformBuffer(buffer, offset, size);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostComputeStorageBuffers() {
    u32 binding_index = 0;
    WriteExtentBinding& extents = compute_write_extents;
    if constexpr (HAS_WRITE_EXTENTS) {
        ProcessWriteExtents();
        if (extents.mask != 0) {
            extents.slot = runtime.AllocateWriteExtents(extents.index);
        }
    }
    ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
        if constexpr (HAS_WRITE_EXTENTS) {
            if (index == extents.index) {
                runtime.BindWriteExtents(extents.slot, extents.index);
                return;
            }
        }
        const Binding& binding = channel_state->compute_storage_buffers[index];
        const bool is_written =
            ((channel_state->written_compute_storage_buffers >> index) & 1) != 0;
        // A native program's binding is min(layout, 8 MiB) because its pointer has no size, and
        // marking all of it GPU-written defers the CPU's later writes to those pages. Mark only
        // what BindComputeStorageBuffer worked out the dispatch can write; the binding keeps its
        // size so the shader can still read all of it.
        const bool native =
            ((channel_state->native_compute_storage_buffers >> index) & 1) != 0;
        const u64 write_mark_limit =
            native ? u64{channel_state->compute_storage_write_marks[index]} : ~u64{0};
        if (BindMultiRangeStorage(binding, is_written, compute_segments, write_mark_limit)) {
            return;
        }
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        const u32 size = binding.size;
        SynchronizeBuffer(buffer, binding.device_addr, size);

        const u32 offset = buffer.Offset(binding.device_addr);
        buffer.MarkUsage(offset, size);

        if (is_written) {
            u32 marked = static_cast<u32>(std::min<u64>(size, write_mark_limit));
            if constexpr (HAS_WRITE_EXTENTS) {
                if (((extents.mask >> index) & 1) != 0) {
                    marked = (std::min)(marked, WriteExtentMarkSize(binding.device_addr, size));
                    NoteWriteExtent(extents, index, binding.device_addr, size, marked);
                }
            }
            if (Nx2GpuMarkStats::Enabled()) [[unlikely]] {
                bool tracked = false;
                if constexpr (HAS_WRITE_EXTENTS) {
                    tracked = ((extents.mask >> index) & 1) != 0;
                }
                Nx2GpuMarkStats::NoteComputeBind(native, size, marked, tracked);
            }
            if (marked != 0 && !MarkedOnce(binding.buffer_id, binding.device_addr, marked)) {
                MarkWrittenBuffer(binding.buffer_id, binding.device_addr, marked, true);
            }
        }

        if constexpr (NEEDS_BIND_STORAGE_INDEX) {
            runtime.BindComputeStorageBuffer(binding_index, buffer, offset, size, is_written);
            ++binding_index;
        } else {
            runtime.BindStorageBuffer(buffer, offset, size, is_written);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostComputeTextureBuffers() {
    ForEachEnabledBit(channel_state->enabled_compute_texture_buffers, [&](u32 index) {
        const TextureBufferBinding& binding = channel_state->compute_texture_buffers[index];
        Buffer& buffer = slot_buffers[binding.buffer_id];
        const u32 size = binding.size;
        SynchronizeBuffer(buffer, binding.device_addr, size);

        const bool is_written =
            ((channel_state->written_compute_texture_buffers >> index) & 1) != 0;
        if (is_written) {
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size);
        }

        const u32 offset = buffer.Offset(binding.device_addr);
        const PixelFormat format = binding.format;
        buffer.MarkUsage(offset, size);
        if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
            if (((channel_state->image_compute_texture_buffers >> index) & 1) != 0) {
                runtime.BindImageBuffer(buffer, offset, size, format);
            } else {
                runtime.BindTextureBuffer(buffer, offset, size, format);
            }
        } else {
            runtime.BindTextureBuffer(buffer, offset, size, format);
        }
    });
}

template <class P>
void BufferCache<P>::DoUpdateGraphicsBuffers(bool is_indexed) {
    graphics_segments.clear();
    ++bind_timing.updates;
    BufferOperations([&]() {
        if (is_indexed) {
            TimeBindPart(BindPart::UpdateIndex, [&] { UpdateIndexBuffer(); });
        }
        TimeBindPart(BindPart::UpdateVertex, [&] { UpdateVertexBuffers(); });
        TimeBindPart(BindPart::UpdateFeedback, [&] { UpdateTransformFeedbackBuffers(); });
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            TimeBindPart(BindPart::UpdateUniform, [&] { UpdateUniformBuffers(stage); });
            TimeBindPart(BindPart::UpdateStorage, [&] { UpdateStorageBuffers(stage); });
            TimeBindPart(BindPart::UpdateTexture, [&] { UpdateTextureBuffers(stage); });
        }
        if (current_draw_indirect) {
            TimeBindPart(BindPart::UpdateIndirect, [&] { UpdateDrawIndirect(); });
        }
        TimeBindPart(BindPart::UpdateSegments,
                     [&] { RefreshMultiRangeSegments(graphics_segments); });
    });
}

template <class P>
void BufferCache<P>::DoUpdateComputeBuffers() {
    compute_segments.clear();
    BufferOperations([&]() {
        UpdateComputeUniformBuffers();
        UpdateComputeStorageBuffers();
        UpdateComputeTextureBuffers();
        RefreshMultiRangeSegments(compute_segments);
    });
}

template <class P>
void BufferCache<P>::UpdateIndexBuffer() {
    // We have to check for the dirty flags and index count
    // The index count is currently changed without updating the dirty flags
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    const auto& index_buffer_ref = draw_state.index_buffer;
    auto& flags = maxwell3d->dirty.flags;
    if (!flags[Dirty::IndexBuffer]) {
        return;
    }
    flags[Dirty::IndexBuffer] = false;
    if (!draw_state.inline_index_draw_indexes.empty()) [[unlikely]] {
        auto inline_index_size = static_cast<u32>(draw_state.inline_index_draw_indexes.size());
        u32 buffer_size = Common::AlignUp(inline_index_size, CACHING_PAGESIZE);
        if (inline_buffer_id == NULL_BUFFER_ID) [[unlikely]] {
            inline_buffer_id = CreateBuffer(0, buffer_size, false);
        }
        if (slot_buffers[inline_buffer_id].SizeBytes() < buffer_size) [[unlikely]] {
            if (AllChannelScrub()) {
                // Unregister the old buffer and keep
                // it alive for draws already recorded, instead of erasing it on the spot.
                DeleteBuffer(inline_buffer_id);
            } else {
                ++buffer_deletions;
                slot_buffers.erase(inline_buffer_id);
            }
            ++binding_epoch; // bind memos
            inline_buffer_id = CreateBuffer(0, buffer_size, false);
        }
        channel_state->index_buffer = Binding{
            .device_addr = 0,
            .size = inline_index_size,
            .buffer_id = inline_buffer_id,
        };
        return;
    }

    const GPUVAddr gpu_addr_begin = index_buffer_ref.StartAddress();
    const GPUVAddr gpu_addr_end = index_buffer_ref.EndAddress();
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr_begin);
    const u32 address_size = static_cast<u32>(gpu_addr_end - gpu_addr_begin);
    const u32 draw_size = (index_buffer_ref.count + index_buffer_ref.first) * u32(index_buffer_ref.FormatSizeInBytes());
    const u32 size = (std::min)(address_size, draw_size);
    if (size == 0 || !device_addr) {
        channel_state->index_buffer = NULL_BINDING;
        return;
    }
    channel_state->index_buffer = Binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = FindBuffer(*device_addr, size, false),
    };
}

template <class P>
void BufferCache<P>::UpdateVertexBuffers() {
    auto& flags = maxwell3d->dirty.flags;
    if (!maxwell3d->dirty.flags[Dirty::VertexBuffers]) {
        return;
    }
    flags[Dirty::VertexBuffers] = false;

    for (u32 index = 0; index < NUM_VERTEX_BUFFERS; ++index) {
        UpdateVertexBuffer(index);
    }
}

template <class P>
void BufferCache<P>::UpdateVertexBuffer(u32 index) {
    if (!maxwell3d->dirty.flags[Dirty::VertexBuffer0 + index]) {
        return;
    }
    const auto& array = maxwell3d->regs.vertex_streams[index];
    const auto& limit = maxwell3d->regs.vertex_stream_limits[index];
    const GPUVAddr gpu_addr_begin = array.Address();
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    const u64 native_size = native ? maxwell3d->regs.NativeVertexStreamSize(index) : 0;
    if (native && array.enable != 0 && native_size > (std::numeric_limits<u32>::max)()) {
        throw std::runtime_error("Native vertex stream exceeds supported 32-bit buffer size");
    }
    const GPUVAddr gpu_addr_end = native ? gpu_addr_begin + native_size : limit.Address() + 1;
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr_begin);
    const u32 address_size = static_cast<u32>(gpu_addr_end - gpu_addr_begin);
    u32 size = address_size; // TODO: Analyze stride and number of vertices
    if (array.enable == 0 || size == 0 || !device_addr) {
        channel_state->vertex_buffers[index] = NULL_BINDING;
        UpdateVertexBufferSlot(index, NULL_BINDING);
        // DUFOLIUM_PERF_VB_NULL_CLEAN=1 (PERF-47): the optimized
        // bind path binds enabled streams only and so never clears a disabled one's flag: every
        // vertex stream change resolved all the disabled streams again. Nothing binds them.
        static const bool null_clean = [] {
            const char* const value = std::getenv("DUFOLIUM_PERF_VB_NULL_CLEAN");
            const bool on = value != nullptr && value[0] == '1';
            LOG_INFO(HW_GPU, "Perf disabled vertex streams leave the dirty set: {} "
                             "(DUFOLIUM_PERF_VB_NULL_CLEAN)",
                     on ? "on" : "off");
            return on;
        }();
        if (null_clean && UseOptimizedVertexBuffers()) {
            maxwell3d->dirty.flags[Dirty::VertexBuffer0 + index] = false;
        }
        return;
    }
    if (!gpu_memory->IsWithinGPUAddressRange(gpu_addr_end) || size >= 64_MiB) {
        size = static_cast<u32>(gpu_memory->MaxContinuousRange(gpu_addr_begin, size));
    }
    const BufferId buffer_id = FindBuffer(*device_addr, size, false);
    const Binding binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = buffer_id,
    };
    channel_state->vertex_buffers[index] = binding;
    UpdateVertexBufferSlot(index, binding);
}

template <class P>
void BufferCache<P>::UpdateDrawIndirect() {
    const auto update = [this](GPUVAddr gpu_addr, size_t size, Binding& binding) {
        const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        if (!device_addr) {
            binding = NULL_BINDING;
            return;
        }
        binding = Binding{
            .device_addr = *device_addr,
            .size = static_cast<u32>(size),
            .buffer_id = FindBuffer(*device_addr, static_cast<u32>(size), false),
        };
    };
    if (current_draw_indirect->include_count) {
        update(current_draw_indirect->count_start_address, sizeof(u32),
               channel_state->count_buffer_binding);
    }
    update(current_draw_indirect->indirect_start_address, current_draw_indirect->buffer_size,
           channel_state->indirect_buffer_binding);
}

template <class P>
void BufferCache<P>::UpdateUniformBuffers(size_t stage) {
    if (channel_state->enabled_uniform_buffer_masks[stage] == 0) [[likely]] {
        return;
    }
    ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[stage], [&](u32 index) {
        Binding& binding = channel_state->uniform_buffers[stage][index];
        if (binding.buffer_id) {
            // Already updated
            return;
        }
        // Mark as dirty
        if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
            channel_state->dirty_uniform_buffers[stage] |= 1U << index;
        }
        // Resolve buffer
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
    });
}

template <class P>
void BufferCache<P>::UpdateStorageBuffers(size_t stage) {
    if (channel_state->enabled_storage_buffers[stage] == 0) [[likely]] {
        return;
    }
    ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
        if (index == graphics_write_extents[stage].index) {
            return;
        }
        // Resolve buffer
        Binding& binding = channel_state->storage_buffers[stage][index];
        const bool is_written = ((channel_state->written_storage_buffers[stage] >> index) & 1) != 0;
        ResolveStorageBinding(stage, index, binding, is_written, graphics_segments);
    });
}

template <class P>
void BufferCache<P>::ResolveStorageBinding(size_t memo_stage, u32 index, Binding& binding,
                                           bool is_written, std::vector<MultiRangeSegment>& pool) {
    StorageBindingMemo& memo = storage_binding_memo[memo_stage][index];
    // DUFOLIUM_BIND_MEMO & 2: reuse what FindBuffer and a single-range ResolveMultiRangeStorage
    // gave last time while the binding, the mappings and the set of buffers are unchanged.
    const bool use_memo = (BindMemoMask() & 2U) != 0 && !Settings::IsGPUFenceBehaviorAccurate();
    // Before the lookup: a mapping change during it leaves a memo that never matches.
    const u64 map_serial = gpu_memory->MapSerial();
    const size_t as_id = gpu_memory->GetID();
    if (use_memo && memo.epoch == binding_epoch && memo.device_addr == binding.device_addr &&
        memo.gpu_addr == binding.gpu_addr && memo.size == binding.size &&
        memo.is_written == is_written && memo.map_serial == map_serial && memo.as_id == as_id &&
        memo.channel == static_cast<const void*>(channel_state)) {
        g_storage_bind_memo_uses.Note(true);
        binding.buffer_id = memo.buffer_id;
        binding.segment_first = 0;
        binding.segment_count = 0;
        return;
    }
    if (use_memo) {
        g_storage_bind_memo_uses.Note(false);
    }
    binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
    ResolveMultiRangeStorage(binding, is_written, pool);
    memo.epoch = 0;
    if (use_memo && binding.segment_count == 0) {
        // binding_epoch after the lookup: a buffer it created is part of what the memo holds.
        memo = StorageBindingMemo{
            .epoch = binding_epoch,
            .map_serial = map_serial,
            .as_id = as_id,
            .channel = channel_state,
            .device_addr = binding.device_addr,
            .gpu_addr = binding.gpu_addr,
            .size = binding.size,
            .is_written = is_written,
            .buffer_id = binding.buffer_id,
        };
    }
}

template <class P>
void BufferCache<P>::UpdateTextureBuffers(size_t stage) {
    if (channel_state->enabled_texture_buffers[stage] == 0) [[likely]] {
        return;
    }
    ForEachEnabledBit(channel_state->enabled_texture_buffers[stage], [&](u32 index) {
        Binding& binding = channel_state->texture_buffers[stage][index];
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
    });
}

template <class P>
void BufferCache<P>::UpdateTransformFeedbackBuffers() {
    if (maxwell3d->regs.transform_feedback_enabled == 0) {
        return;
    }
    for (u32 index = 0; index < NUM_TRANSFORM_FEEDBACK_BUFFERS; ++index) {
        UpdateTransformFeedbackBuffer(index);
    }
}

template <class P>
void BufferCache<P>::UpdateTransformFeedbackBuffer(u32 index) {
    const auto& binding = maxwell3d->regs.transform_feedback.buffers[index];
    const GPUVAddr gpu_addr = binding.Address() + binding.start_offset;
    const u32 size = binding.size;
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (binding.enable == 0 || size == 0 || !device_addr) {
        channel_state->transform_feedback_buffers[index] = NULL_BINDING;
        return;
    }
    const BufferId buffer_id = FindBuffer(*device_addr, size, false);
    channel_state->transform_feedback_buffers[index] = Binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = buffer_id,
    };
}

template <class P>
void BufferCache<P>::UpdateComputeUniformBuffers() {
    ForEachEnabledBit(channel_state->enabled_compute_uniform_buffer_mask, [&](u32 index) {
        Binding& binding = channel_state->compute_uniform_buffers[index];
        binding = NULL_BINDING;
        const auto& launch_desc = kepler_compute->launch_description;
        if (((launch_desc.const_buffer_enable_mask >> index) & 1) != 0) {
            const auto& cbuf = launch_desc.const_buffer_config[index];
            const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(cbuf.Address());
            if (device_addr) {
                binding.device_addr = *device_addr;
                binding.size = cbuf.size;
            }
        }
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
    });
}

template <class P>
void BufferCache<P>::UpdateComputeStorageBuffers() {
    ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
        if (index == compute_write_extents.index) {
            return;
        }
        // Resolve buffer
        Binding& binding = channel_state->compute_storage_buffers[index];
        const bool is_written =
            ((channel_state->written_compute_storage_buffers >> index) & 1) != 0;
        ResolveStorageBinding(NUM_STAGES, index, binding, is_written, compute_segments);
    });
}

template <class P>
void BufferCache<P>::UpdateComputeTextureBuffers() {
    ForEachEnabledBit(channel_state->enabled_compute_texture_buffers, [&](u32 index) {
        Binding& binding = channel_state->compute_texture_buffers[index];
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
    });
}

template <class P>
bool BufferCache<P>::MarkedOnce(BufferId buffer_id, DAddr device_addr, u32 size) {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_MARK_ONCE");
        return value != nullptr && value[0] == '1';
    }();
    if (!enabled) {
        return false;
    }
    u64 tick{};
    if constexpr (!IS_OPENGL) {
        tick = runtime.CurrentTick();
    }
    for (const MarkOnce& mark : mark_once_recent) {
        if (mark.buffer_id == buffer_id && mark.device_addr == device_addr && mark.size == size &&
            mark.tick == tick && mark.generation == mark_once_generation && mark.size != 0) {
            Nx2Profile::CountSite("GPU-written mark skipped (marked this submission)", 0, size);
            return true;
        }
    }
    // Recorded before the mark, whose own steps don't bump the generation.
    mark_once_recent[mark_once_next++ % mark_once_recent.size()] = MarkOnce{
        .buffer_id = buffer_id,
        .device_addr = device_addr,
        .size = size,
        .tick = tick,
        .generation = mark_once_generation,
    };
    return false;
}

template <class P>
void BufferCache<P>::MarkWrittenBuffer(BufferId buffer_id, DAddr device_addr, u32 size, bool needs_sync,
                                       std::source_location location) {
    // PERF-25: the bytes each site marks GPU-written, which the fences then download.
    Nx2Profile::CountSiteHere(size, location, "GPU-written");
    // PERF-27: the time marks take.
    const Nx2Profile::SiteTimer mark_timer{"MarkWrittenBuffer time"};
    if (Nx2GpuMarkStats::Enabled()) [[unlikely]] {
        Nx2GpuMarkStats::NoteMark(location.line(), location.function_name(), device_addr, size);
    }
    if constexpr (!IS_OPENGL) {
        Buffer& buffer = slot_buffers[buffer_id];
        buffer.NoteGpuWrite(runtime.CurrentTick());
        if (needs_sync) {
            buffer.setWriteTick(runtime.CurrentTick());
        }
    }
    // The downloads already taken over this range hold older bytes: when their fences pop
    // they must not write them over this write's result in guest memory, nor drop the range
    // from gpu_modified_ranges (the next fence downloads it instead).
    for (auto& ranges : pending_download_ranges) {
        ranges.Subtract(device_addr, size);
    }
    OutdateReadDownloads(device_addr, size);
    NoteReadBackWrite(device_addr, size);
    memory_tracker.MarkRegionAsGpuModified(device_addr, size);
    MarkVertexBuffersStale(device_addr, size);
    {
        // Which bindings the GPU writes: the first 64 distinct ranges, then every 4096th call.
        static std::vector<std::pair<DAddr, u32>> seen;
        static u64 calls{};
        ++calls;
        if ((seen.size() < 64 &&
             std::ranges::find(seen, std::pair<DAddr, u32>{device_addr, size}) == seen.end()) ||
            (calls & 4095) == 0) {
            if (seen.size() < 64) {
                seen.emplace_back(device_addr, size);
            }
            LOG_INFO(HW_GPU, "GPU-written binding {:#x}+{:#x} (buffer {} at {:#x}+{:#x}), call {}",
                     device_addr, size, buffer_id.index, slot_buffers[buffer_id].CpuAddr(),
                     slot_buffers[buffer_id].SizeBytes(), calls);
        }
    }
    gpu_modified_ranges.Add(device_addr, size);
    if (Tegra::Nx2ReadSkipLocks() && Tegra::g_nx2_ampere.load(std::memory_order_relaxed))
        [[unlikely]] {
        // Before QueueFenceDownload arms read traps: guest reads skip this cache's lock on pages
        // without the mark (RasterizerVulkan::GetFlushArea).
        Tegra::Nx2MarkGpuWritten(device_addr, size);
    }
    QueueFenceDownload(device_addr, size);
    if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
        Tegra::Nx2MarkGpuWritten(device_addr, size);
        Nx2NoteListWrite(buffer_id, device_addr, size);
    }
}

template <class P>
void BufferCache<P>::Nx2NoteListWrite(BufferId buffer_id, DAddr device_addr, u64 size) {
    if constexpr (!IS_OPENGL) {
        if (size == 0 || !Tegra::g_nx2_has_command_list_pages.load(std::memory_order_relaxed)) {
            return;
        }
        constexpr u64 page_bits = Tegra::Nx2WrittenPageBits;
        const u64 last = (std::min<u64>)((device_addr + size - 1) >> page_bits,
                                         Tegra::g_nx2_command_list_pages.size() * 64 - 1);
        for (u64 page = device_addr >> page_bits; page <= last;) {
            // Storage buffers can be large: skip 64 pages at a time where none is a list page.
            const u64 word =
                Tegra::g_nx2_command_list_pages[page / 64].load(std::memory_order_relaxed) >>
                (page % 64);
            if (word == 0) {
                page = (page / 64 + 1) * 64;
                continue;
            }
            if (word & 1) {
                const DAddr page_addr = page << page_bits;
                {
                    std::scoped_lock lock{nx2_list_mutex};
                    Nx2ListPage& entry = nx2_list_pages[page_addr];
                    ++entry.writes;
                    if (!nx2_collect_list_copies && !entry.draw_written) {
                        entry.draw_written = true;
                        LOG_INFO(HW_GPU, "Command list page {:#x} is written by draws too: its "
                                         "lists wait for the work before the last host sync",
                                 page_addr);
                    }
                }
                if (nx2_collect_list_copies) {
                    nx2_list_copy_requests.emplace_back(buffer_id, page_addr);
                }
                if (Tegra::Nx2CmdPageDiag::g_enabled) {
                    Tegra::Nx2CmdPageDiag::NoteWrite(page_addr, device_addr, size,
                                                     !nx2_collect_list_copies);
                }
            }
            ++page;
        }
    }
}

template <class P>
bool BufferCache<P>::Nx2CopyListPages(u64 tick) {
    if constexpr (IS_OPENGL) {
        return false;
    } else {
        if (nx2_list_copy_requests.empty()) {
            return false;
        }
        std::ranges::sort(nx2_list_copy_requests, {}, &std::pair<BufferId, DAddr>::second);
        constexpr DAddr page_size = DAddr{1} << Tegra::Nx2WrittenPageBits;
        bool recorded = false;
        for (size_t i = 0; i < nx2_list_copy_requests.size(); ++i) {
            const auto [buffer_id, page] = nx2_list_copy_requests[i];
            if (i + 1 < nx2_list_copy_requests.size() &&
                nx2_list_copy_requests[i + 1].second == page) {
                continue;
            }
            Buffer& buffer = slot_buffers[buffer_id];
            const DAddr begin = (std::max<DAddr>)(page, buffer.CpuAddr());
            const DAddr end =
                (std::min<DAddr>)(page + page_size, buffer.CpuAddr() + buffer.SizeBytes());
            if (begin >= end) {
                continue;
            }
            Nx2Staging staging = runtime.DownloadStagingBuffer(page_size, true);
            const BufferCopy copy{
                .src_offset = buffer.Offset(begin),
                .dst_offset = staging.offset + (begin - page),
                .size = end - begin,
            };
            buffer.MarkUsage(copy.src_offset, copy.size);
            runtime.CopyBuffer(staging.buffer, buffer, std::span{&copy, 1}, true);
            recorded = true;
            std::scoped_lock lock{nx2_list_mutex};
            Nx2ListPage& entry = nx2_list_pages[page];
            if (entry.copy) {
                nx2_retired_list_copies.emplace_back(entry.copy_tick, std::move(*entry.copy));
            }
            entry.copy = staging;
            entry.copy_writes = entry.writes;
            entry.copy_tick = tick;
            entry.copy_begin = static_cast<u32>(begin - page);
            entry.copy_end = static_cast<u32>(end - page);
        }
        nx2_list_copy_requests.clear();
        std::erase_if(nx2_retired_list_copies, [this](auto& retired) {
            if (!runtime.IsFree(retired.first)) {
                return false;
            }
            runtime.FreeDeferredStagingBuffer(retired.second);
            return true;
        });
        return recorded;
    }
}

template <class P>
auto BufferCache<P>::Nx2ReadListCopy(DAddr device_addr, std::span<u8> out, bool past_sync,
                                     u64* pending_tick) -> Nx2ListRead {
    if constexpr (IS_OPENGL) {
        return Nx2ListRead::Unknown;
    } else {
        constexpr DAddr page_size = DAddr{1} << Tegra::Nx2WrittenPageBits;
        const DAddr page = device_addr & ~(page_size - 1);
        const u64 offset = device_addr - page;
        if (offset + out.size() > page_size) {
            return Nx2ListRead::Unknown;
        }
        const auto current = [&](const Nx2ListPage& entry) {
            return entry.copy && !entry.draw_written && entry.copy_writes == entry.writes &&
                   offset >= entry.copy_begin && offset + out.size() <= entry.copy_end;
        };
        u64 tick{};
        u64 writes{};
        {
            std::scoped_lock lock{nx2_list_mutex};
            const auto it = nx2_list_pages.find(page);
            if (it == nx2_list_pages.end()) {
                return Nx2ListRead::Unknown;
            }
            const Nx2ListPage& entry = it->second;
            if (entry.draw_written) {
                // DUFOLIUM_CMDPAGE_DRAIN=1: drain and flush for every list on such pages.
                static const bool always_drain = std::getenv("DUFOLIUM_CMDPAGE_DRAIN") != nullptr;
                if (always_drain) {
                    return Nx2ListRead::Unknown;
                }
                if (!past_sync) {
                    return Nx2ListRead::NeedsSync;
                }
                return entry.synced_writes == entry.writes ? Nx2ListRead::Synced
                                                           : Nx2ListRead::Unknown;
            }
            // Pages the CPU writes the lists of (GPU-written once, long before) stay synced.
            if (entry.synced_writes == entry.writes) {
                return Nx2ListRead::Synced;
            }
            if (!current(entry)) {
                return Nx2ListRead::Unknown;
            }
            // The lists after the first of a batch find the copy done: read it at once.
            if (runtime.IsFree(entry.copy_tick)) {
                std::memcpy(out.data(), entry.copy->mapped_span.data() + offset, out.size());
                return Nx2ListRead::Copied;
            }
            tick = entry.copy_tick;
            writes = entry.copy_writes;
            if (pending_tick != nullptr) {
                *pending_tick = tick;
                return Nx2ListRead::Pending;
            }
        }
        // Submitted with the work that wrote the page (Nx2CopyListPages's caller flushes).
        runtime.WaitSubmittedTick(tick);
        std::scoped_lock lock{nx2_list_mutex};
        const auto it = nx2_list_pages.find(page);
        if (it == nx2_list_pages.end() || !current(it->second) || it->second.copy_tick != tick ||
            it->second.copy_writes != writes) {
            return Nx2ListRead::Unknown;
        }
        std::memcpy(out.data(), it->second.copy->mapped_span.data() + offset, out.size());
        return Nx2ListRead::Copied;
    }
}

template <class P>
void BufferCache<P>::Nx2NoteListSynced(DAddr page) {
    if constexpr (!IS_OPENGL) {
        std::scoped_lock lock{nx2_list_mutex};
        Nx2ListPage& entry = nx2_list_pages[page];
        entry.synced_writes = entry.writes;
    }
}

template <class P>
void BufferCache<P>::Nx2FlushListPages(std::span<const DAddr> pages) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    constexpr u64 page_size = u64{1} << Tegra::Nx2WrittenPageBits;
    boost::container::small_vector<std::pair<DAddr, u64>, 16> ranges;
    for (const DAddr page : pages) {
        ranges.emplace_back(page, page_size);
    }
    boost::container::small_vector<std::pair<DAddr, u64>, 16> drawn;
    if constexpr (!IS_OPENGL) {
        std::scoped_lock lock{nx2_list_mutex};
        for (const auto& [page, entry] : nx2_list_pages) {
            if (entry.draw_written && entry.synced_writes != entry.writes) {
                ranges.emplace_back(page, page_size);
                drawn.emplace_back(page, entry.writes);
            }
        }
    }
    DownloadRangesMemory(ranges);
    if constexpr (!IS_OPENGL) {
        std::scoped_lock lock{nx2_list_mutex};
        for (const auto& [page, writes] : drawn) {
            const auto it = nx2_list_pages.find(page);
            if (it != nx2_list_pages.end() && it->second.writes == writes) {
                it->second.synced_writes = writes;
            }
        }
    }
}

template <class P>
void BufferCache<P>::Nx2NoteListHostWrite(DAddr device_addr, u64 size) {
    if constexpr (!IS_OPENGL) {
        if (size == 0 || !Tegra::g_nx2_has_command_list_pages.load(std::memory_order_relaxed)) {
            return;
        }
        constexpr u64 page_bits = Tegra::Nx2WrittenPageBits;
        const u64 last = (std::min<u64>)((device_addr + size - 1) >> page_bits,
                                         Tegra::g_nx2_command_list_pages.size() * 64 - 1);
        for (u64 page = device_addr >> page_bits; page <= last; ++page) {
            if (!((Tegra::g_nx2_command_list_pages[page / 64].load(std::memory_order_relaxed) >>
                   (page % 64)) &
                  1)) {
                continue;
            }
            std::scoped_lock lock{nx2_list_mutex};
            const auto it = nx2_list_pages.find(page << page_bits);
            if (it == nx2_list_pages.end()) {
                continue;
            }
            Nx2ListPage& entry = it->second;
            const bool synced = entry.synced_writes == entry.writes;
            ++entry.writes;
            if (synced) {
                entry.synced_writes = entry.writes;
            }
        }
    }
}

template <class P>
BufferId BufferCache<P>::FindBuffer(DAddr device_addr, u32 size, bool sparse_compatible) {
    const u64 page = device_addr >> CACHING_PAGEBITS;
    if (device_addr == 0 || page >= page_table.size()) {
        return NULL_BUFFER_ID;
    }
    // DUFOLIUM_PERF_DRAW_KEEP: a recent result for the page,
    // found without touching the buffer (draws look up ~20 ranges each). Only a deletion takes a
    // buffer off the page table: a bigger one joining it deletes it.
    const bool should_sync = Settings::IsGPUFenceBehaviorAccurate();
    const bool keep = DrawKeep();
    FindMemo& memo = find_memos[page % find_memos.size()];
    const bool memo_hit = keep && !should_sync && memo.page == page &&
                          memo.deletions == buffer_deletions && device_addr >= memo.begin &&
                          device_addr + size <= memo.end &&
                          (memo.sparse_compatible || !sparse_compatible);
    if (memo_hit && !Nx2Perf::Verify()) {
        return memo.buffer_id;
    }
    const BufferId buffer_id = page_table[page];
    if (buffer_id) {
        Buffer& buffer = slot_buffers[buffer_id];
        if (buffer.IsInBounds(device_addr, size)) {
            if (should_sync) {
                SynchronizeBufferWrites(buffer);
            }
            bool sparse = true;
            if constexpr (requires { buffer.IsSparseCompatible(); }) {
                sparse = buffer.IsSparseCompatible();
            }
            if (!sparse_compatible || sparse) {
                if (memo_hit && memo.buffer_id != buffer_id) {
                    LOG_ERROR(HW_GPU,
                              "Nx2Perf find buffer: {:#x}+{:#x} remembered in {}, found in {}",
                              device_addr, size, memo.buffer_id.index, buffer_id.index);
                }
                if (keep) {
                    memo = {page,
                            buffer_deletions,
                            buffer.CpuAddr(),
                            buffer.CpuAddr() + buffer.SizeBytes(),
                            buffer_id,
                            sparse};
                }
                return buffer_id;
            }
        }
    }
    if (memo_hit) {
        LOG_ERROR(HW_GPU, "Nx2Perf find buffer: {:#x}+{:#x} remembered in {}, not in the page table",
                  device_addr, size, memo.buffer_id.index);
    }
    return CreateBuffer(device_addr, size, sparse_compatible);
}

template <class P>
void BufferCache<P>::SynchronizeBufferWrites(Buffer& buffer) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    if constexpr (!IS_OPENGL) {
        const u64 buffer_tick = buffer.getWriteTick();
        if (!runtime.IsFree(buffer_tick)) {
            runtime.Wait(buffer_tick);
        }
    }
}

template <class P>
typename BufferCache<P>::OverlapResult BufferCache<P>::ResolveOverlaps(DAddr device_addr,
                                                                       u32 wanted_size) {
    static constexpr int STREAM_LEAP_THRESHOLD = 16;
    boost::container::small_vector<BufferId, 16> overlap_ids;
    boost::container::small_vector<BufferId, 2> cut_ids;
    DAddr begin = device_addr;
    DAddr end = device_addr + wanted_size;
    const DAddr wanted_begin = begin;
    const DAddr wanted_end = end;
    static constexpr u64 CHAIN_LIMIT = 128_MiB;
    int stream_score = 0;
    bool has_stream_leap = false;
    auto expand_begin = [&](DAddr add_value) {
        static constexpr DAddr min_page = CACHING_PAGESIZE + Core::DEVICE_PAGESIZE;
        if (add_value > begin - min_page) {
            begin = min_page;
            device_addr = Core::DEVICE_PAGESIZE;
            return;
        }
        begin -= add_value;
        device_addr = begin - CACHING_PAGESIZE;
    };
    auto expand_end = [&](DAddr add_value) {
        static constexpr DAddr max_page = 1ULL << Tegra::MaxwellDeviceMemoryManager::AS_BITS;
        if (add_value > max_page - end) {
            end = max_page;
            return;
        }
        end += add_value;
    };
    if (begin == 0) {
        return OverlapResult{
            .ids = std::move(overlap_ids),
            .cut = std::move(cut_ids),
            .begin = begin,
            .end = end,
            .has_stream_leap = has_stream_leap,
        };
    }
    for (; device_addr >> CACHING_PAGEBITS < Common::DivCeil(end, CACHING_PAGESIZE);
         device_addr += CACHING_PAGESIZE) {
        const BufferId overlap_id = page_table[device_addr >> CACHING_PAGEBITS];
        if (!overlap_id) {
            continue;
        }
        Buffer& overlap = slot_buffers[overlap_id];
        if (overlap.IsPicked()) {
            continue;
        }
        const DAddr overlap_device_addr = overlap.CpuAddr();
        if (overlap.SizeBytes() >= CHAIN_LIMIT &&
            std::ranges::find(frame_created_buffers, overlap_id) == frame_created_buffers.end()) {
            const DAddr shared_begin = (std::max)(overlap_device_addr, wanted_begin);
            const DAddr shared_end =
                (std::min)(overlap_device_addr + overlap.SizeBytes(), wanted_end);
            if (shared_end <= shared_begin + CACHING_PAGESIZE) {
                overlap.Pick();
                cut_ids.push_back(overlap_id);
                continue;
            }
        }
        overlap_ids.push_back(overlap_id);
        overlap.Pick();
        const bool expands_left = overlap_device_addr < begin;
        if (expands_left) {
            begin = overlap_device_addr;
        }
        const DAddr overlap_end = overlap_device_addr + overlap.SizeBytes();
        const bool expands_right = overlap_end > end;
        if (overlap_end > end) {
            end = overlap_end;
        }
        stream_score += overlap.StreamScore();
        if (stream_score > STREAM_LEAP_THRESHOLD && !has_stream_leap) {
            // When this memory region has been joined a bunch of times, we assume it's being used
            // as a stream buffer. Increase the size to skip constantly recreating buffers.
            has_stream_leap = true;
            if (expands_right) {
                expand_begin(CACHING_PAGESIZE * 128);
            }
            if (expands_left) {
                expand_end(CACHING_PAGESIZE * 128);
            }
        }
    }
    return OverlapResult{
        .ids = std::move(overlap_ids),
        .cut = std::move(cut_ids),
        .begin = begin,
        .end = end,
        .has_stream_leap = has_stream_leap,
    };
}

template <class P>
void BufferCache<P>::JoinOverlap(BufferId new_buffer_id, BufferId overlap_id,
                                 bool accumulate_stream_score) {
    Buffer& new_buffer = slot_buffers[new_buffer_id];
    Buffer& overlap = slot_buffers[overlap_id];
    if (accumulate_stream_score) {
        new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
    }
    boost::container::small_vector<BufferCopy, 10> copies;
    const size_t dst_base_offset = overlap.CpuAddr() - new_buffer.CpuAddr();
    copies.push_back(BufferCopy{
        .src_offset = 0,
        .dst_offset = dst_base_offset,
        .size = overlap.SizeBytes(),
    });
    new_buffer.MarkUsage(copies[0].dst_offset, copies[0].size);
    runtime.CopyBuffer(new_buffer, overlap, copies, true);
#ifdef DUFOLIUM_LEGACY
    if (immediately_free)
        runtime.Finish();
#endif
    DeleteBuffer(overlap_id, true);
}

template <class P>
BufferId BufferCache<P>::CreateBuffer(DAddr device_addr, u32 wanted_size,
                                      bool sparse_compatible) {
    DAddr device_addr_end = Common::AlignUp(device_addr + wanted_size, CACHING_PAGESIZE);
    device_addr = Common::AlignDown(device_addr, CACHING_PAGESIZE);
    wanted_size = static_cast<u32>(device_addr_end - device_addr);
    // DUFOLIUM_GPU_PROFILE: phase times of creates of 16 MiB or more (log only).
    const bool time_phases = VideoCommon::Nx2Profile::Enabled();
    const u64 phase_start = time_phases ? VideoCommon::Nx2Profile::Now() : 0;
    const OverlapResult overlap = ResolveOverlaps(device_addr, wanted_size);
    const u64 phase_resolved = time_phases ? VideoCommon::Nx2Profile::Now() : 0;
    for (const BufferId cut_id : overlap.cut) {
        DownloadBufferMemory(slot_buffers[cut_id]);
        DeleteBuffer(cut_id);
    }
    const u64 phase_cut = time_phases ? VideoCommon::Nx2Profile::Now() : 0;
    const u32 size = static_cast<u32>(overlap.end - overlap.begin);
    // DUFOLIUM_FREE_ROOM_FLOOR: one branch for buffers under 16 MiB; larger ones read free memory.
    if (VideoCommon::HostFreeLowFor(size)) [[unlikely]] {
        large_create_bytes.store(size, std::memory_order_relaxed);
        large_create_low_room.store(true, std::memory_order_relaxed);
    }
    const BufferId new_buffer_id =
        slot_buffers.insert(runtime, overlap.begin, size, sparse_compatible);
    const u64 phase_made = time_phases ? VideoCommon::Nx2Profile::Now() : 0;
    frame_created_buffers.push_back(new_buffer_id);
    auto& new_buffer = slot_buffers[new_buffer_id];
    const size_t size_bytes = new_buffer.SizeBytes();
    runtime.ClearBuffer(new_buffer, 0, size_bytes, 0);
    {
        // For the 10 s "Buffers created" line (not a hot path: a buffer is being created).
        auto& stats = create_stats;
        ++stats.creates;
        stats.bytes += size_bytes;
        stats.without_overlap += overlap.ids.empty() ? 1 : 0;
        stats.overlaps_joined += overlap.ids.size();
        stats.cut += overlap.cut.size();
        u64& seen = stats.seen_begin[(overlap.begin >> 12) & (stats.seen_begin.size() - 1)];
        stats.same_begin_again += seen == overlap.begin ? 1 : 0;
        seen = overlap.begin;
    }
    new_buffer.MarkUsage(0, size_bytes);
    const u64 phase_cleared = time_phases ? VideoCommon::Nx2Profile::Now() : 0;
    u64 overlapped_bytes = 0;
    if (time_phases) {
        for (const BufferId overlap_id : overlap.ids) {
            overlapped_bytes += slot_buffers[overlap_id].SizeBytes();
        }
    }
    for (const BufferId overlap_id : overlap.ids) {
        JoinOverlap(new_buffer_id, overlap_id, !overlap.has_stream_leap);
    }
    const u64 phase_joined = time_phases ? VideoCommon::Nx2Profile::Now() : 0;
    Register(new_buffer_id);
    TouchBuffer(new_buffer, new_buffer_id);
    if (time_phases && size_bytes >= (size_t{16} << 20)) {
        static u32 phase_logged{};
        if (phase_logged++ < 200) {
            const u64 phase_end = VideoCommon::Nx2Profile::Now();
            const auto ms = [](u64 from, u64 to) { return static_cast<double>(to - from) / 1e6; };
            LOG_INFO(HW_GPU,
                     "Buffer cache create {} MiB: {:.2f} ms = resolve {:.2f} + cut {:.2f} ({} cut, "
                     "downloaded and deleted) + make {:.2f} (allocation and buffer object; the "
                     "allocator's \"Large buffer made\" line is its allocation part) + clear "
                     "record {:.2f} + join {:.2f} ({} joined, {} MiB overlapped: copy record and "
                     "old buffers freed) + register {:.2f}",
                     size_bytes >> 20, ms(phase_start, phase_end),
                     ms(phase_start, phase_resolved), ms(phase_resolved, phase_cut),
                     overlap.cut.size(), ms(phase_cut, phase_made), ms(phase_made, phase_cleared),
                     ms(phase_cleared, phase_joined), overlap.ids.size(), overlapped_bytes >> 20,
                     ms(phase_joined, phase_end));
        }
    }
    // DUFOLIUM_GPU_PROFILE: large buffers, which the periodic summary (every 600 frames) misses
    // when frames take seconds.
    if (VideoCommon::Nx2Profile::Enabled() && size_bytes >= (size_t{32} << 20)) {
        static u32 logged{};
        if (logged++ < 64) {
            LOG_INFO(HW_GPU, "Buffer cache: new {} MiB buffer at {:#x} ({} joined); {} MiB in all",
                     size_bytes >> 20, overlap.begin, overlap.ids.size(), buffer_bytes >> 20);
        }
    }
    return new_buffer_id;
}

template <class P>
void BufferCache<P>::Register(BufferId buffer_id) {
    ChangeRegister<true>(buffer_id);
}

template <class P>
void BufferCache<P>::Unregister(BufferId buffer_id) {
    ChangeRegister<false>(buffer_id);
}

template <class P>
template <bool insert>
void BufferCache<P>::ChangeRegister(BufferId buffer_id) {
    ++binding_epoch; // bind memos: the set of buffers changed
    Buffer& buffer = slot_buffers[buffer_id];
    const auto size = buffer.SizeBytes();
    if (insert) {
        buffer_bytes += Common::AlignUp(size, 1024);
        total_used_memory += Common::AlignUp(size, 1024);
        buffer.setLRUID(lru_cache.Insert(buffer_id, frame_tick));
    } else {
        buffer_bytes -= Common::AlignUp(size, 1024);
        total_used_memory -= Common::AlignUp(size, 1024);
        lru_cache.Free(buffer.getLRUID());
    }
    const DAddr device_addr_begin = buffer.CpuAddr();
    const DAddr device_addr_end = device_addr_begin + size;
    const u64 page_begin = device_addr_begin / CACHING_PAGESIZE;
    const u64 page_end = Common::DivCeil(device_addr_end, CACHING_PAGESIZE);
    for (u64 page = page_begin; page != page_end; ++page) {
        if constexpr (insert) {
            page_table[page] = buffer_id;
        } else {
            page_table[page] = BufferId{};
        }
    }
}

template <class P>
void BufferCache<P>::TouchBuffer(Buffer& buffer, BufferId buffer_id) noexcept {
    if (buffer_id != NULL_BUFFER_ID) {
        lru_cache.Touch(buffer.getLRUID(), frame_tick);
    }
}

template <class P>
void BufferCache<P>::TouchBufferOnce(TouchMemo& memo, Buffer& buffer, BufferId buffer_id) noexcept {
    // DUFOLIUM_PERF_DRAW_KEEP: the collector goes by the frame
    // of a buffer's last touch, so one a frame is enough.
    if (!DrawKeep()) {
        TouchBuffer(buffer, buffer_id);
        return;
    }
    if (memo.frame != frame_tick || memo.buffer_id != buffer_id ||
        memo.deletions != buffer_deletions) {
        memo = {frame_tick, buffer_id, buffer_deletions};
        TouchBuffer(buffer, buffer_id);
    }
}

template <class P>
bool BufferCache<P>::SynchronizeBuffer(Buffer& buffer, DAddr device_addr, u32 size) {
    // Null bindings (device address 0, e.g. the 32-slot vertex scan) have nothing to upload.
    if (device_addr == 0 || size == 0) {
        return true;
    }
    // An upload over a clean word of the tracker (word_manager.h) finds and changes nothing:
    // walk only the dirty ones. Verify walks every word and checks the clean words.
    const bool skip_clean = !Nx2Perf::Verify();
    if (Nx2Perf::Verify()) {
        static std::atomic<u32> logged{};
        if (!memory_tracker.CleanWordsHold(device_addr, size) &&
            logged.fetch_add(1, std::memory_order_relaxed) < 64) {
            LOG_ERROR(HW_GPU, "Nx2Perf draw-binds: clean tracker words wrong near {:#x}+{:#x}",
                      device_addr, size);
        }
    }
    const auto for_each_upload_range = [&](auto&& func) {
        if (skip_clean) {
            memory_tracker.ForEachDirtyUploadRange(device_addr, size, func);
        } else {
            memory_tracker.ForEachUploadRange(device_addr, size, func);
        }
    };
    const bool use_optimized_vertex_buffers = UseOptimizedVertexBuffers();

    if (use_optimized_vertex_buffers) {
        upload_copies.clear();
        u64 total_size_bytes = 0;
        u64 largest_copy = 0;
        const DAddr buffer_start = buffer.cpu_addr_cached;
        const auto add_upload = [&](DAddr start, DAddr end) {
            if (start == end) return;
            const u64 range_size = end - start;
            ForgetUploadedEarlyLanded(start, range_size);  // DUFOLIUM_READ_CHECK
            upload_copies.push_back(BufferCopy{
                .src_offset = total_size_bytes,
                .dst_offset = start - buffer_start,
                .size = range_size,
            });
            total_size_bytes += range_size;
            largest_copy = (std::max)(largest_copy, range_size);
        };
        for_each_upload_range([&](u64 device_addr_out, u64 range_size) {
            DAddr upload_start = device_addr_out;
            gpu_modified_ranges.ForEachInRange(device_addr_out, range_size, [&](DAddr gpu_start, DAddr gpu_end) {
                add_upload(upload_start, gpu_start);
                upload_start = gpu_end;
            });
            add_upload(upload_start, device_addr_out + range_size);
        });
        if (total_size_bytes == 0) {
            return true;
        }
        const std::span<BufferCopy> copies_span(upload_copies.data(), upload_copies.size());
        const u64 sync_upload_start = BindTimingOn() ? BindTicks() : 0;
        UploadMemory(buffer, total_size_bytes, largest_copy, copies_span);
        if (BindTimingOn()) {
            bind_timing.sync_upload_ticks += BindTicks() - sync_upload_start;
            bind_timing.sync_upload_bytes += total_size_bytes;
        }
        // Mapped uploads carry their own barriers (or run in the upload command buffer, which
        // ends with one); another barrier here only ended the render pass (~50 times a frame in
        // another game).
        if constexpr (!USE_MEMORY_MAPS_FOR_UPLOADS) {
            any_buffer_uploaded = true;
        }
        return false;
    } else {
        boost::container::small_vector<BufferCopy, 4> copies;
        u64 total_size_bytes = 0;
        u64 largest_copy = 0;
        DAddr buffer_start = buffer.CpuAddr();
        for_each_upload_range([&](u64 device_addr_out, u64 range_size) {
            ForgetUploadedEarlyLanded(device_addr_out, range_size);  // DUFOLIUM_READ_CHECK
            copies.push_back(BufferCopy{
                .src_offset = total_size_bytes,
                .dst_offset = device_addr_out - buffer_start,
                .size = range_size,
            });
            total_size_bytes += range_size;
            largest_copy = (std::max)(largest_copy, range_size);
        });
        if (total_size_bytes == 0) {
            return true;
        }
        const std::span<BufferCopy> copies_span(copies.data(), copies.size());
        const u64 sync_upload_start = BindTimingOn() ? BindTicks() : 0;
        UploadMemory(buffer, total_size_bytes, largest_copy, copies_span);
        if (BindTimingOn()) {
            bind_timing.sync_upload_ticks += BindTicks() - sync_upload_start;
            bind_timing.sync_upload_bytes += total_size_bytes;
        }
        return false;
    }
}

template <class P>
void BufferCache<P>::SynchronizeGeometryBuffer(u32 slot, BufferId buffer_id, DAddr device_addr,
                                               u32 size) {
    Buffer& buffer = slot_buffers[buffer_id];
    // The deletion count keeps a freed and reused buffer id from passing for the scanned one.
    GeometrySync& sync = geometry_syncs[slot];
    ++geometry_stats.syncs;
    bind_timing.geometry_syncs += BindTimingOn() ? 1 : 0;
    if (memory_tracker.IsSynchronized(slot) && sync.buffer_id == buffer_id &&
        sync.device_addr == device_addr && sync.size == size &&
        sync.deletions == buffer_deletions) {
        ++geometry_stats.syncs_skipped;
        bind_timing.geometry_skipped += BindTimingOn() ? 1 : 0;
        if (Nx2Perf::Verify() && !SynchronizeBuffer(buffer, device_addr, size)) {
            ++geometry_stats.verify_mismatches;
        }
        return;
    }
    SynchronizeBuffer(buffer, device_addr, size);
    sync = GeometrySync{
        .buffer_id = buffer_id,
        .device_addr = device_addr,
        .size = size,
        .deletions = buffer_deletions,
    };
    memory_tracker.WatchSynchronized(slot, device_addr, size);
}

template <class P>
bool BufferCache<P>::SynchronizeStorageBuffer(size_t stage, u32 index, BufferId buffer_id,
                                              DAddr device_addr, u32 size) {
    Buffer& buffer = slot_buffers[buffer_id];
    const u32 local = static_cast<u32>((stage * NUM_STORAGE_BUFFERS + index) % NumStorageSyncSlots);
    const u32 slot = FirstStorageSyncSlot + local;
    GeometrySync& sync = storage_syncs[local];
    ++storage_sync_stats.syncs;
    if (memory_tracker.IsSynchronized(slot) && sync.buffer_id == buffer_id &&
        sync.device_addr == device_addr && sync.size == size &&
        sync.deletions == buffer_deletions) {
        ++storage_sync_stats.skipped;
        if (Nx2Perf::Verify() && !SynchronizeBuffer(buffer, device_addr, size)) {
            ++storage_sync_stats.verify_mismatches;
        }
        return true;
    }
    SynchronizeBuffer(buffer, device_addr, size);
    sync = GeometrySync{
        .buffer_id = buffer_id,
        .device_addr = device_addr,
        .size = size,
        .deletions = buffer_deletions,
    };
    memory_tracker.WatchSynchronized(slot, device_addr, size);
    return false;
}

template <class P>
void BufferCache<P>::UploadMemory(Buffer& buffer, u64 total_size_bytes, u64 largest_copy,
                                  std::span<BufferCopy> copies) {
    const Common::HitchMeter::ScopedSpan span{Common::HitchMeter::Span::BufferUpload};
    // DUFOLIUM_TEST_UPLOAD_HOLES=1 (log only): of buffer upload copies of 64 KiB and up, how many
    // bytes come from guest pages the host holds no page for (never written or punched); reading
    // them commits a fresh zero page of game RAM each. Texture uploads have their own line.
    static const bool upload_holes = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_UPLOAD_HOLES");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    if (upload_holes) [[unlikely]] {
        struct HoleMeter {
            u64 copies{}, bytes{}, hole_bytes{}, hole_copies{}, ns{};
            std::chrono::steady_clock::time_point next_log{};
        };
        static HoleMeter meter;
        const auto start = std::chrono::steady_clock::now();
        for (const BufferCopy& copy : copies) {
            if (copy.size < (u64{64} << 10)) {
                continue;
            }
            const u64 holes =
                device_memory.BackingHoleBytes(buffer.CpuAddr() + copy.dst_offset, copy.size);
            ++meter.copies;
            meter.bytes += copy.size;
            meter.hole_bytes += holes;
            meter.hole_copies += holes != 0 ? 1 : 0;
        }
        const auto stop = std::chrono::steady_clock::now();
        meter.ns += static_cast<u64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count());
        if (meter.next_log == std::chrono::steady_clock::time_point{}) {
            meter.next_log = stop + std::chrono::seconds{10};
        } else if (stop >= meter.next_log) {
            LOG_INFO(HW_GPU,
                     "Buffer upload holes in 10 s (DUFOLIUM_TEST_UPLOAD_HOLES): {} copies of 64 KiB "
                     "and up, {} MiB; {} read never-held pages, {} MiB of them; checked in {} ms",
                     meter.copies, meter.bytes >> 20, meter.hole_copies, meter.hole_bytes >> 20,
                     meter.ns / 1'000'000);
            meter = HoleMeter{};
            meter.next_log = stop + std::chrono::seconds{10};
        }
    }
    if constexpr (USE_MEMORY_MAPS_FOR_UPLOADS) {
        MappedUploadMemory(buffer, total_size_bytes, copies);
    } else {
        ImmediateUploadMemory(buffer, largest_copy, copies);
    }
}

template <class P>
void BufferCache<P>::ImmediateUploadMemory([[maybe_unused]] Buffer& buffer,
                                           [[maybe_unused]] u64 largest_copy,
                                           [[maybe_unused]] std::span<const BufferCopy> copies) {
    if constexpr (!USE_MEMORY_MAPS_FOR_UPLOADS) {
        std::span<u8> immediate_buffer;
        for (const BufferCopy& copy : copies) {
            std::span<const u8> upload_span;
            const DAddr device_addr = buffer.CpuAddr() + copy.dst_offset;
            if (IsRangeGranular(device_addr, copy.size)) {
                auto* const ptr = device_memory.GetPointer<u8>(device_addr);
                if (ptr != nullptr) {
                    upload_span = std::span(ptr, copy.size);
                }
            } else {
                if (immediate_buffer.empty()) {
                    immediate_buffer = ImmediateBuffer(largest_copy);
                }
                device_memory.ReadBlockUnsafe(device_addr, immediate_buffer.data(), copy.size);
                upload_span = immediate_buffer.subspan(0, copy.size);
            }
            buffer.ImmediateUpload(copy.dst_offset, upload_span);
        }
    }
}

template <class P>
void BufferCache<P>::MappedUploadMemory([[maybe_unused]] Buffer& buffer,
                                        [[maybe_unused]] u64 total_size_bytes,
                                        [[maybe_unused]] std::span<BufferCopy> copies) {
    if constexpr (USE_MEMORY_MAPS) {
        // DUFOLIUM_TEST_STAGING_CHUNK_MIB=<n> (default off): an upload larger than n MiB takes
        // one staging buffer per piece of at most n MiB instead of one for the whole upload, and
        // when free memory is under the floor before a piece (HostFreeLowFor) the recorded pieces
        // are submitted and waited for, so their staging can be reused. A kill came at a 214 MiB
        // storage-buffer upload (one 256 MiB staging buffer) with 35 MiB free.
        static const u64 chunk_bytes = [] {
            const char* const value = std::getenv("DUFOLIUM_TEST_STAGING_CHUNK_MIB");
            const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
            if (mib != 0) {
                LOG_INFO(HW_GPU,
                         "Staging chunk: uploads over {} MiB go in pieces of {} MiB "
                         "(DUFOLIUM_TEST_STAGING_CHUNK_MIB)",
                         mib, mib);
            } else {
                LOG_INFO(HW_GPU,
                         "Staging chunk: off, one staging buffer per upload "
                         "(DUFOLIUM_TEST_STAGING_CHUNK_MIB unset or 0)");
            }
            return mib << 20;
        }();
        if (chunk_bytes != 0 && total_size_bytes > chunk_bytes) [[unlikely]] {
            ChunkedUploadMemory(buffer, total_size_bytes, chunk_bytes, copies);
            return;
        }
        auto upload_staging = runtime.UploadStagingBuffer(total_size_bytes);
        const std::span<u8> staging_pointer = upload_staging.mapped_span;
        for (BufferCopy& copy : copies) {
            u8* const src_pointer = staging_pointer.data() + copy.src_offset;
            const DAddr device_addr = buffer.CpuAddr() + copy.dst_offset;
            ReadUploadSource(device_addr, src_pointer, copy.size);
            // Apply the staging offset
            copy.src_offset += upload_staging.offset;
        }
        const bool can_reorder = runtime.CanReorderUpload(buffer, copies);
        Nx2UploadStats::Note(Nx2UploadStats::Origin::Mapped, can_reorder, total_size_bytes);
        runtime.CopyBuffer(buffer, upload_staging.buffer, copies, true, can_reorder);
    }
}

template <class P>
void BufferCache<P>::ReadUploadSource(DAddr device_addr, u8* dest, size_t size) {
    // DUFOLIUM_TEST_BUFFER_HOLE_SKIP=1 (off when unset or 0): a copy of 64 KiB and up whose guest
    // pages the host holds none of (never written or punched) reads as zero, so the staging bytes
    // are zeroed instead of read and no fresh zero page of game RAM is committed. Same bytes.
    // An unbacked device page or any backing run with data means the normal read.
    static const bool hole_skip = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_BUFFER_HOLE_SKIP");
        const bool on = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(HW_GPU, "Buffer hole skip: {} (DUFOLIUM_TEST_BUFFER_HOLE_SKIP={})",
                 on ? "on" : "off", value != nullptr ? value : "unset");
        return on;
    }();
    if (size < (size_t{64} << 10)) [[likely]] {
        device_memory.ReadBlockUnsafe(device_addr, dest, size);
        return;
    }
    if (!hole_skip) [[likely]] {
        // DUFOLIUM_TEST_HOLE_RUNS_AS_ZERO=1: read page run by page run; never-held pages are
        // zero-filled without a read, so a copy the game filled only in part commits none.
        if (Common::HoleRunsAsZero()) [[unlikely]] {
            const auto start = std::chrono::steady_clock::now();
            const u64 zeroed = device_memory.ReadBlockHolesAsZero(device_addr, dest, size);
            Common::NoteHoleRunsRead(
                false, size, zeroed,
                static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - start)
                                     .count()));
            return;
        }
        device_memory.ReadBlockUnsafe(device_addr, dest, size);
        return;
    }
    struct SkipMeter {
        u64 checked{}, skipped{}, skipped_bytes{}, ns{};
        std::chrono::steady_clock::time_point next_log{};
    };
    static SkipMeter meter;
    const auto start = std::chrono::steady_clock::now();
    const bool from_zero = device_memory.BackingAllHoles(device_addr, size);
    const auto stop = std::chrono::steady_clock::now();
    if (from_zero) {
        std::memset(dest, 0, size);
    } else if (Common::HoleRunsAsZero()) {
        const u64 zeroed = device_memory.ReadBlockHolesAsZero(device_addr, dest, size);
        Common::NoteHoleRunsRead(false, size, zeroed, 0);
    } else {
        device_memory.ReadBlockUnsafe(device_addr, dest, size);
    }
    ++meter.checked;
    meter.skipped += from_zero ? 1 : 0;
    meter.skipped_bytes += from_zero ? size : 0;
    meter.ns += static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count());
    if (meter.next_log == std::chrono::steady_clock::time_point{}) {
        meter.next_log = stop + std::chrono::seconds{10};
    } else if (stop >= meter.next_log) {
        LOG_INFO(HW_GPU,
                 "Buffer hole skip in 10 s (DUFOLIUM_TEST_BUFFER_HOLE_SKIP): {} copies checked, "
                 "{} made from zeros, {} MiB of guest reads skipped; checked in {} ms",
                 meter.checked, meter.skipped, meter.skipped_bytes >> 20, meter.ns / 1'000'000);
        meter = SkipMeter{};
        meter.next_log = stop + std::chrono::seconds{10};
    }
}

template <class P>
void BufferCache<P>::ChunkedUploadMemory([[maybe_unused]] Buffer& buffer,
                                         [[maybe_unused]] u64 total_size_bytes,
                                         [[maybe_unused]] u64 chunk_bytes,
                                         [[maybe_unused]] std::span<BufferCopy> copies) {
    if constexpr (USE_MEMORY_MAPS) {
        // Pieces of at most chunk_bytes, in the order of the copies; a copy larger than a piece is
        // split by offset. Each group of pieces gets its own staging buffer and its own CopyBuffer,
        // recorded before the next group's staging is asked for.
        static std::atomic<u64> uploads{0};
        static std::atomic<u64> finishes{0};
        const u64 upload_count = uploads.fetch_add(1, std::memory_order_relaxed) + 1;
        u64 group_finishes = 0;
        u64 groups = 0;
        boost::container::small_vector<BufferCopy, 16> group;
        u64 group_bytes = 0;
        const auto flush_group = [&] {
            if (group.empty()) {
                return;
            }
            if (groups != 0 && VideoCommon::HostFreeLowFor(group_bytes)) {
                if constexpr (requires { runtime.FinishForStagingRoom(); }) {
                    runtime.FinishForStagingRoom();
                    ++group_finishes;
                }
            }
            auto upload_staging = runtime.UploadStagingBuffer(group_bytes);
            u8* const staging_base = upload_staging.mapped_span.data();
            u64 local = 0;
            for (BufferCopy& piece : group) {
                const DAddr device_addr = buffer.CpuAddr() + piece.dst_offset;
                ReadUploadSource(device_addr, staging_base + local, piece.size);
                piece.src_offset = upload_staging.offset + local;
                local += piece.size;
            }
            const std::span<BufferCopy> group_span{group.data(), group.size()};
            const bool can_reorder = runtime.CanReorderUpload(buffer, group_span);
            Nx2UploadStats::Note(Nx2UploadStats::Origin::Mapped, can_reorder, group_bytes);
            runtime.CopyBuffer(buffer, upload_staging.buffer, group_span, true, can_reorder);
            ++groups;
            group.clear();
            group_bytes = 0;
        };
        for (const BufferCopy& copy : copies) {
            u64 done = 0;
            while (done < copy.size) {
                const u64 room = chunk_bytes - group_bytes;
                const u64 piece_size = (std::min)(static_cast<u64>(copy.size) - done, room);
                group.push_back(BufferCopy{
                    .src_offset = 0,
                    .dst_offset = copy.dst_offset + done,
                    .size = static_cast<size_t>(piece_size),
                });
                group_bytes += piece_size;
                done += piece_size;
                if (group_bytes == chunk_bytes) {
                    flush_group();
                }
            }
        }
        flush_group();
        const u64 finish_count =
            finishes.fetch_add(group_finishes, std::memory_order_relaxed) + group_finishes;
        if (upload_count <= 8 || (upload_count & (upload_count - 1)) == 0) {
            LOG_INFO(HW_GPU,
                     "Staging chunk: a {} MiB upload in {} pieces, {} GPU waits for free memory; "
                     "{} chunked uploads, {} waits this run (DUFOLIUM_TEST_STAGING_CHUNK_MIB)",
                     total_size_bytes >> 20, groups, group_finishes, upload_count, finish_count);
        }
    }
}

template <class P>
bool BufferCache<P>::InlineMemory(DAddr dest_address, size_t copy_size,
                                  std::span<const u8> inlined_buffer) {
    const bool is_dirty = IsRegionRegistered(dest_address, copy_size);
    if (!is_dirty) {
        return false;
    }
    DAddr aligned_start = Common::AlignDown(dest_address, DEVICE_PAGESIZE);
    DAddr aligned_end = Common::AlignUp(dest_address + copy_size, DEVICE_PAGESIZE);
    if (!IsRegionGpuModified(aligned_start, aligned_end - aligned_start)) {
        return false;
    }

    InlineMemoryImplementation(dest_address, copy_size, inlined_buffer);

    return true;
}

template <class P>
void BufferCache<P>::InlineMemoryImplementation(DAddr dest_address, size_t copy_size,
                                                std::span<const u8> inlined_buffer) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    ClearDownload(dest_address, copy_size);
    gpu_modified_ranges.Subtract(dest_address, copy_size);
    MarkVertexBuffersStale(dest_address, copy_size);

    BufferId buffer_id = FindBuffer(dest_address, static_cast<u32>(copy_size), false);
    auto& buffer = slot_buffers[buffer_id];
    SynchronizeBuffer(buffer, dest_address, static_cast<u32>(copy_size));

    if constexpr (USE_MEMORY_MAPS_FOR_UPLOADS) {
        auto upload_staging = runtime.UploadStagingBuffer(copy_size);
        std::array copies{BufferCopy{
            .src_offset = upload_staging.offset,
            .dst_offset = buffer.Offset(dest_address),
            .size = copy_size,
        }};
        u8* const src_pointer = upload_staging.mapped_span.data();
        std::memcpy(src_pointer, inlined_buffer.data(), copy_size);
        const bool can_reorder = runtime.CanReorderUpload(buffer, copies);
        Nx2UploadStats::Note(Nx2UploadStats::Origin::Inline, can_reorder, copy_size);
        runtime.CopyBuffer(buffer, upload_staging.buffer, copies, true, can_reorder);
    } else {
        buffer.ImmediateUpload(buffer.Offset(dest_address), inlined_buffer.first(copy_size));
    }
}

template <class P>
void BufferCache<P>::DownloadBufferMemory(Buffer& buffer) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    DownloadBufferMemory(buffer, buffer.CpuAddr(), buffer.SizeBytes());
}

template <class P>
void BufferCache<P>::DownloadBuffersMemory(std::span<const BufferId> buffer_ids) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    struct Download {
        BufferId buffer_id;
        BufferCopy copy;
    };
    std::vector<Download> downloads;
    u64 total_size_bytes = 0;
    for (const BufferId buffer_id : buffer_ids) {
        Buffer& buffer = slot_buffers[buffer_id];
        const DAddr buffer_addr = buffer.CpuAddr();
        memory_tracker.ForEachDownloadRangeAndClear(
            buffer_addr, buffer.SizeBytes(), [&](u64 device_addr_out, u64 range_size) {
                gpu_modified_ranges.ForEachInRange(device_addr_out, range_size,
                                                   [&](DAddr start, DAddr end) {
                    downloads.push_back({buffer_id, BufferCopy{
                                                        .src_offset = start - buffer_addr,
                                                        .dst_offset = total_size_bytes,
                                                        .size = end - start,
                                                    }});
                    total_size_bytes += Common::AlignUp(end - start, 64);
                });
                ClearReplacedDownload(device_addr_out, range_size);
                gpu_modified_ranges.Subtract(device_addr_out, range_size);
            });
    }
    if (total_size_bytes == 0) {
        return;
    }
    auto download_staging = runtime.DownloadStagingBuffer(total_size_bytes);
    for (Download& download : downloads) {
        download.copy.dst_offset += download_staging.offset;
        Buffer& buffer = slot_buffers[download.buffer_id];
        buffer.MarkUsage(download.copy.src_offset, download.copy.size);
        runtime.CopyBuffer(download_staging.buffer, buffer, std::span{&download.copy, 1}, true);
    }
    runtime.Finish();
    const u8* const mapped_memory = download_staging.mapped_span.data();
    DAddr landing_begin = ~DAddr{0};
    DAddr landing_end = 0;
    for (const Download& download : downloads) {
        const DAddr address = slot_buffers[download.buffer_id].CpuAddr() + download.copy.src_offset;
        landing_begin = (std::min)(landing_begin, address);
        landing_end = (std::max)(landing_end, address + download.copy.size);
    }
    const VideoCore::DownloadLanding landing{landing_begin, landing_end};
    const Common::RangeSet<DAddr> cpu_written = PendingCpuWriteRanges();
    for (const Download& download : downloads) {
        const DAddr device_addr = slot_buffers[download.buffer_id].CpuAddr() + download.copy.src_offset;
        WriteDownloadedMemory(
            cpu_written, device_addr,
            mapped_memory + (download.copy.dst_offset - download_staging.offset),
            download.copy.size);
    }
}

// DUFOLIUM_DOWNLOAD_STACKS=1 (Android): every 64th download that waits for the host GPU logs
// its return addresses as offsets into their libraries, for llvm-symbolizer (32 samples).
inline void Nx2SampleDownloadStack() {
    static const bool enabled = std::getenv("DUFOLIUM_DOWNLOAD_STACKS") != nullptr;
    static std::atomic<u32> calls{};
    if (!enabled || (calls.fetch_add(1, std::memory_order_relaxed) & 63) != 0) {
        return;
    }
    static std::atomic<u32> samples{};
    if (samples.fetch_add(1, std::memory_order_relaxed) >= 32) {
        return;
    }
    struct State {
        std::array<uintptr_t, 12> pcs{};
        size_t count{};
    } state;
    _Unwind_Backtrace(
        [](_Unwind_Context* context, void* arg) -> _Unwind_Reason_Code {
            auto* s = static_cast<State*>(arg);
            if (s->count >= s->pcs.size()) {
                return _URC_END_OF_STACK;
            }
            s->pcs[s->count++] = _Unwind_GetIP(context);
            return _URC_NO_REASON;
        },
        &state);
    std::string text;
    for (size_t i = 0; i < state.count; ++i) {
        Dl_info info{};
        if (dladdr(reinterpret_cast<void*>(state.pcs[i]), &info) != 0 && info.dli_fbase) {
            text += fmt::format(" {:#x}", state.pcs[i] - reinterpret_cast<uintptr_t>(info.dli_fbase));
        }
    }
    LOG_INFO(HW_GPU, "Download stack:{}", text);
}

template <class P>
void BufferCache<P>::DownloadBufferMemory(Buffer& buffer, DAddr device_addr, u64 size) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    boost::container::small_vector<BufferCopy, 1> copies;
    u64 total_size_bytes = 0;
    u64 largest_copy = 0;
    memory_tracker.ForEachDownloadRangeAndClear(
        device_addr, size, [&](u64 device_addr_out, u64 range_size) {
            const DAddr buffer_addr = buffer.CpuAddr();
            const auto add_download = [&](DAddr start, DAddr end) {
                const u64 new_offset = start - buffer_addr;
                const u64 new_size = end - start;
                copies.push_back(BufferCopy{
                    .src_offset = new_offset,
                    .dst_offset = total_size_bytes,
                    .size = new_size,
                });
                // Align up to avoid cache conflicts
                constexpr u64 align = 64ULL;
                constexpr u64 mask = ~(align - 1ULL);
                total_size_bytes += (new_size + align - 1) & mask;
                largest_copy = (std::max)(largest_copy, new_size);
            };

            gpu_modified_ranges.ForEachInRange(device_addr_out, range_size, add_download);
            ClearReplacedDownload(device_addr_out, range_size);
            gpu_modified_ranges.Subtract(device_addr_out, range_size);
        });
    if (total_size_bytes == 0) {
        return;
    }
    // Guest memory is written once the host GPU ran the copies: the CPU writes collected meanwhile
    // keep their bytes too.
    DAddr landing_begin = ~DAddr{0};
    DAddr landing_end = 0;
    for (const BufferCopy& copy : copies) {
        landing_begin = (std::min)(landing_begin, buffer.CpuAddr() + copy.src_offset);
        landing_end = (std::max)(landing_end, buffer.CpuAddr() + copy.src_offset + copy.size);
    }

    if constexpr (requires { buffer.Mapped(); }) {
        if (const auto mapped = buffer.Mapped(); !mapped.empty()) {
            runtime.FinishForHostRead();
            const VideoCore::DownloadLanding landing{landing_begin, landing_end};
            const Common::RangeSet<DAddr> cpu_written = PendingCpuWriteRanges();
            for (const BufferCopy& copy : copies) {
                WriteDownloadedMemory(cpu_written, buffer.CpuAddr() + copy.src_offset,
                                      mapped.data() + copy.src_offset, copy.size);
            }
            return;
        }
    }
    if constexpr (USE_MEMORY_MAPS) {
        auto download_staging = runtime.DownloadStagingBuffer(total_size_bytes);
        const u8* const mapped_memory = download_staging.mapped_span.data();
        const std::span<BufferCopy> copies_span(copies.data(), copies.data() + copies.size());
        for (BufferCopy& copy : copies) {
            // Modify copies to have the staging offset in mind
            copy.dst_offset += download_staging.offset;
            buffer.MarkUsage(copy.src_offset, copy.size);
        }
        runtime.CopyBuffer(download_staging.buffer, buffer, copies_span, true);
        Nx2SampleDownloadStack();
        runtime.Finish();
        const VideoCore::DownloadLanding landing{landing_begin, landing_end};
        const Common::RangeSet<DAddr> cpu_written = PendingCpuWriteRanges();
        for (const BufferCopy& copy : copies) {
            const DAddr copy_device_addr = buffer.CpuAddr() + copy.src_offset;
            // Undo the modified offset
            const u64 dst_offset = copy.dst_offset - download_staging.offset;
            const u8* copy_mapped_memory = mapped_memory + dst_offset;
            WriteDownloadedMemory(cpu_written, copy_device_addr, copy_mapped_memory, copy.size);
        }
    } else {
        const std::span<u8> immediate_buffer = ImmediateBuffer(largest_copy);
        for (const BufferCopy& copy : copies) {
            buffer.ImmediateDownload(copy.src_offset, immediate_buffer.subspan(0, copy.size));
            const DAddr copy_device_addr = buffer.CpuAddr() + copy.src_offset;
            const VideoCore::DownloadLanding landing{copy_device_addr,
                                                     copy_device_addr + copy.size};
            const Common::RangeSet<DAddr> cpu_written = PendingCpuWriteRanges();
            WriteDownloadedMemory(cpu_written, copy_device_addr, immediate_buffer.data(), copy.size);
        }
    }
}

template <class P>
void BufferCache<P>::DeleteBuffer(BufferId buffer_id, bool do_not_mark) {
    ++mark_once_generation; // PERF-27: marks before this may need repeating
    ++buffer_deletions;
    if constexpr (requires { runtime.OnBufferDeleted(slot_buffers[buffer_id]); }) {
        runtime.OnBufferDeleted(slot_buffers[buffer_id]);
    }
    read_trapped_ranges.Subtract(slot_buffers[buffer_id].CpuAddr(),
                                 slot_buffers[buffer_id].SizeBytes());
    cpu_read_ranges.Subtract(slot_buffers[buffer_id].CpuAddr(), slot_buffers[buffer_id].SizeBytes());
    bool dirty_index{false};
    boost::container::small_vector<u64, NUM_VERTEX_BUFFERS> dirty_vertex_buffers;
    const auto scalar_replace = [buffer_id](Binding& binding) {
        if (binding.buffer_id == buffer_id) {
            binding.buffer_id = BufferId{};
        }
    };
    const auto replace = [scalar_replace](std::span<Binding> bindings) {
        std::ranges::for_each(bindings, scalar_replace);
    };

    if (channel_state->index_buffer.buffer_id == buffer_id) {
        channel_state->index_buffer.buffer_id = BufferId{};
        dirty_index = true;
    }

    for (u32 index = 0; index < channel_state->vertex_buffers.size(); index++) {
        auto& binding = channel_state->vertex_buffers[index];
        if (binding.buffer_id == buffer_id) {
            binding.buffer_id = BufferId{};
            UpdateVertexBufferSlot(index, binding);
            dirty_vertex_buffers.push_back(index);
        }
    }
    std::ranges::for_each(channel_state->uniform_buffers, replace);
    std::ranges::for_each(channel_state->storage_buffers, replace);
    replace(channel_state->transform_feedback_buffers);
    replace(channel_state->compute_uniform_buffers);
    replace(channel_state->compute_storage_buffers);

    // Adapted from the pre-refresh branch: merged buffers invalidate segment references too.
    InvalidateMultiRangeSegments(std::span{graphics_segments}, buffer_id);
    InvalidateMultiRangeSegments(std::span{compute_segments}, buffer_id);

    // Mark the whole buffer as CPU written to stop tracking CPU writes
    if (!do_not_mark) {
        Buffer& buffer = slot_buffers[buffer_id];
        memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddr(), buffer.SizeBytes());
    }

    Unregister(buffer_id);
    if (buffer_id == inline_buffer_id && AllChannelScrub()) {
        // DUFOLIUM_ALL_CHANNEL_SCRUB: the collector may delete the
        // inline index buffer; the next inline index draw must not use the freed slot.
        inline_buffer_id = NULL_BUFFER_ID;
    }

#ifdef DUFOLIUM_LEGACY
    if (!do_not_mark || !immediately_free)
#endif
    {
#if !defined(DUFOLIUM_LEGACY)
        if constexpr (requires { runtime.CurrentTick(); }) {
            gpu_sentenced_buffer_bytes += slot_buffers[buffer_id].SizeBytes();
            gpu_sentenced_buffers.push_back(
                {runtime.CurrentTick(), slot_buffers[buffer_id].SizeBytes(),
                 std::move(slot_buffers[buffer_id])});
        } else {
            delayed_destruction_ring.Push(std::move(slot_buffers[buffer_id]));
        }
#else
        delayed_destruction_ring.Push(std::move(slot_buffers[buffer_id]));
#endif
    }

    slot_buffers.erase(buffer_id);

    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        channel_state->dirty_uniform_buffers.fill(~u32{0});
        channel_state->uniform_buffer_binding_sizes.fill({});
    }

    auto& flags = maxwell3d->dirty.flags;
    if (dirty_index) {
        flags[Dirty::IndexBuffer] = true;
    }

    if (dirty_vertex_buffers.size() > 0) {
        flags[Dirty::VertexBuffers] = true;
        for (auto index : dirty_vertex_buffers) {
            flags[Dirty::VertexBuffer0 + index] = true;
        }
    }
    channel_state->has_deleted_buffers = true;

    if (AllChannelScrub()) {
        // DUFOLIUM_ALL_CHANNEL_SCRUB: every channel keeps its
        // own bindings, and a resolved uniform buffer id survives across its draws, so a channel
        // left out addresses whatever buffer reuses the slot next at the old offset until the
        // slot is bound again: one frame of wrong constants. Scrub the other active channels too. Their host vertex
        // slots are left alone: a channel switch makes every dirty flag dirty anyway.
        for (const size_t channel_id : active_channel_ids) {
            BufferCacheChannelInfo& channel = channel_storage[channel_id];
            if (&channel == channel_state) {
                continue;
            }
            auto& channel_flags = channel.maxwell3d.dirty.flags;
            if (channel.index_buffer.buffer_id == buffer_id) {
                channel.index_buffer.buffer_id = BufferId{};
                channel_flags[Dirty::IndexBuffer] = true;
            }
            for (u32 index = 0; index < channel.vertex_buffers.size(); index++) {
                Binding& binding = channel.vertex_buffers[index];
                if (binding.buffer_id == buffer_id) {
                    binding.buffer_id = BufferId{};
                    channel_flags[Dirty::VertexBuffers] = true;
                    channel_flags[Dirty::VertexBuffer0 + index] = true;
                }
            }
            for (auto& stage : channel.uniform_buffers) {
                std::ranges::for_each(stage, scalar_replace);
            }
            for (auto& stage : channel.storage_buffers) {
                std::ranges::for_each(stage, scalar_replace);
            }
            for (auto& stage : channel.texture_buffers) {
                std::ranges::for_each(stage, scalar_replace);
            }
            std::ranges::for_each(channel.transform_feedback_buffers, scalar_replace);
            scalar_replace(channel.count_buffer_binding);
            scalar_replace(channel.indirect_buffer_binding);
            std::ranges::for_each(channel.compute_uniform_buffers, scalar_replace);
            std::ranges::for_each(channel.compute_storage_buffers, scalar_replace);
            std::ranges::for_each(channel.compute_texture_buffers, scalar_replace);
            if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
                channel.dirty_uniform_buffers.fill(~u32{0});
                channel.uniform_buffer_binding_sizes.fill({});
            }
            channel.has_deleted_buffers = true;
        }
    }
}

template <class P>
bool BufferCache<P>::GraphicsBindingsOverlap(
    std::span<const std::pair<u64, u64>> ranges) const {
    const auto hits = [ranges](const Binding& binding) {
        if (binding.size == 0) {
            return false;
        }
        const u64 begin = binding.device_addr;
        const u64 end = begin + binding.size;
        return std::ranges::any_of(ranges, [begin, end](const std::pair<u64, u64>& range) {
            return begin < range.second && range.first < end;
        });
    };
    const BufferCacheChannelInfo& c = *channel_state;
    if (hits(c.index_buffer) || hits(c.count_buffer_binding) || hits(c.indirect_buffer_binding) ||
        std::ranges::any_of(c.vertex_buffers, hits) ||
        std::ranges::any_of(c.transform_feedback_buffers, hits)) {
        return true;
    }
    for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
        if (std::ranges::any_of(c.uniform_buffers[stage], hits) ||
            std::ranges::any_of(c.storage_buffers[stage], hits) ||
            std::ranges::any_of(c.texture_buffers[stage], hits)) {
            return true;
        }
    }
    return false;
}

template <class P>
bool BufferCache<P>::AllChannelScrub() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_ALL_CHANNEL_SCRUB");
        const bool enabled = value != nullptr && value[0] == '1';
        if (enabled) {
            LOG_INFO(HW_GPU, "DUFOLIUM_ALL_CHANNEL_SCRUB: a deleted buffer leaves every "
                             "channel's bindings, not only the current one's");
        }
        return enabled;
    }();
    return on;
}

template <class P>
void BufferCache<P>::TraceTablePointer(bool compute, size_t stage, size_t ssbo_index,
                                       u32 cbuf_index, u32 cbuf_offset, u32 indirect_offset,
                                       GPUVAddr holder, const Binding& binding) {
    // A table entry is read here from guest memory, and again by the shader from the holder's
    // host buffer. Logs each change of a slot's entry or size, and whether the two copies of the
    // entry can differ: GPU-written (host newer) or CPU-written and not yet uploaded (guest newer).
    static const bool enabled = std::getenv("DUFOLIUM_TABLE_POINTER_TRACE") != nullptr;
    if (!enabled) {
        return;
    }
    const GPUVAddr entry_addr = holder + indirect_offset;
    const GPUVAddr entry = gpu_memory->Read<u64>(entry_addr);
    const u64 key = (u64{compute} << 63) | (u64{stage & 7} << 60) | (u64{ssbo_index & 63} << 54) |
                    (u64{cbuf_index & 31} << 49) | (u64{cbuf_offset & 0x7ffff} << 30) |
                    (indirect_offset & 0x3fffffff);
    const std::pair<GPUVAddr, u32> state{entry, binding.size};
    const auto [it, inserted] = traced_table_pointers.try_emplace(key, state);
    if (!inserted && it->second == state) {
        return;
    }
    it->second = state;
    static constexpr u64 max_lines = 100000;
    static u64 lines{};
    if (++lines > max_lines) {
        if (lines == max_lines + 1) {
            LOG_INFO(HW_GPU, "Table pointer trace stopped after {} lines", max_lines);
        }
        return;
    }
    const std::optional<DAddr> entry_device = gpu_memory->GpuToCpuAddress(entry_addr);
    const bool gpu_modified =
        entry_device && memory_tracker.IsRegionGpuModified(*entry_device, sizeof(u64));
    const bool cpu_modified =
        entry_device && memory_tracker.IsRegionCpuModified(*entry_device, sizeof(u64));
    LOG_INFO(HW_GPU,
             "Table pointer frame={} {} stage={} ssbo={} c{}[{:#x}]+{:#x}: holder={:#x} "
             "entry={:#x} bound={:#x} size={:#x} entry_gpu_modified={} entry_cpu_modified={}",
             frame_tick, compute ? "compute" : "graphics", stage, ssbo_index, cbuf_index,
             cbuf_offset, indirect_offset, holder, entry, binding.device_addr, binding.size,
             gpu_modified, cpu_modified);
}

template <class P>
Binding BufferCache<P>::StorageBufferBinding(GPUVAddr ssbo_addr, u32 cbuf_index, bool is_written,
                                             bool native_pointer, bool table_pointer) const {
    const GPUVAddr gpu_addr = gpu_memory->Read<u64>(ssbo_addr);

    if (gpu_addr == 0) {
        return NULL_BINDING;
    }

    const bool reads_size_word = !(table_pointer && !is_written) && !native_pointer;
    const u32 alignment = runtime.GetStorageBufferAlignment();
    const u64 next_qword = reads_size_word ? gpu_memory->Read<u64>(ssbo_addr + 8) : 0;
    struct CachedBinding {
        size_t owner;
        GPUVAddr gpu_addr;
        u64 next_qword;
        u64 serial;
        u32 alignment;
        u32 flags;
        Binding binding;
    };
    constexpr size_t ways = 4;
    // DUFOLIUM_PERF_TLS_FREE_CACHES=1 (a hot switch): the cache is found by thread pointer
    // (Common::ThreadSlots) instead of a thread_local; each copy checks owner and serial.
    using BindingCache = std::array<std::array<CachedBinding, ways>, 512>;
    thread_local BindingCache tls_binding_cache{};
    static Common::ThreadSlots<BindingCache, 4> slot_binding_caches;
    BindingCache* binding_cache_ptr = nullptr;
    if (Common::HotSwitch::On(Common::HotSwitch::Id::TlsFreeCaches)) {
        binding_cache_ptr = slot_binding_caches.Get();
        if (binding_cache_ptr != nullptr) {
            Common::HotSwitch::Used(Common::HotSwitch::Id::TlsFreeCaches);
        }
    }
    BindingCache& binding_cache = binding_cache_ptr != nullptr ? *binding_cache_ptr
                                                              : tls_binding_cache;
    const u32 flags =
        (is_written ? 1U : 0U) | (native_pointer ? 2U : 0U) | (table_pointer ? 4U : 0U);
    const size_t owner = gpu_memory->GetID() + 1;
    const u64 serial = gpu_memory->MapSerial();
    auto& set = binding_cache[((gpu_addr ^ next_qword ^ flags) * 0x9E3779B97F4A7C15ULL) >> 55];
    for (size_t way = 0; way < ways; ++way) {
        const CachedBinding& cached = set[way];
        if (cached.owner == owner && cached.gpu_addr == gpu_addr &&
            cached.next_qword == next_qword && cached.serial == serial &&
            cached.alignment == alignment && cached.flags == flags && !Nx2Perf::Verify()) {
            const Binding hit = cached.binding;
            std::rotate(set.begin(), set.begin() + way, set.begin() + way + 1);
            return hit;
        }
    }
    const Binding binding = [&]() -> Binding {
        u32 size = [&]() {
            const u32 memory_layout_size = static_cast<u32>((std::min)(
                u64{gpu_memory->GetMemoryLayoutSize(gpu_addr)}, u64{(std::numeric_limits<u32>::max)()}));
            // A pointer read from a table in memory is the base of an object pool, read anywhere in
            // it: bound to the end of its mapping, as far as a storage buffer may reach (at most
            // 1 GiB). A game's grass instances lie 12-18 MiB past theirs (an 8 MiB cap
            // culled every blade), and its light probe records reach about 130 MiB past theirs: a
            // 64 MiB cap left the far probes outside the binding, and the fog took one overbright
            // constant from them. Written pools keep a cap: a write marks the whole binding
            // GPU-modified.
            if (table_pointer && !is_written) {
                const u64 reach = (std::min)(runtime.GetMaxStorageBufferRange(), u64{1_GiB});
                const u32 limit = static_cast<u32>(reach - (std::min)(reach, u64{64_KiB}));
                return (std::min)(memory_layout_size, limit);
            }
            // A native (Switch 2) compute program's pointer is bare: the word after it is another
            // parameter (a dimension, stride or texture handle), not an NVN buffer size. Taking it
            // as one bound Fortune's Weave's DLSS input features to 266 bytes and dropped the rest.
            if (native_pointer) {
                return (std::min)(memory_layout_size, static_cast<u32>(8_MiB));
            }
            const u32 packed_size = static_cast<u32>(next_qword);
            const bool next_qword_is_size = static_cast<u32>(next_qword >> 32) == 0 &&
                                            packed_size != 0 && packed_size <= memory_layout_size;
            if (next_qword_is_size) {
                return packed_size;
            }
            return (std::min)(memory_layout_size, static_cast<u32>(8_MiB));
        }();
        u32 span_size = 0;
        // DUFOLIUM_PERF_POOL_SEAMS=1: a read-only table pool keeps its whole GPU range (up to
        // 64 MiB) for the multi-range path, which binds its device segments as one buffer; the
        // clipped binding stays the fallback.
        static const bool across_seams = [] {
            const char* const value = std::getenv("DUFOLIUM_PERF_POOL_SEAMS");
            return value != nullptr && value[0] == '1';
        }();
        if (table_pointer && !is_written && size != 0 && gpu_memory->GpuToCpuAddress(gpu_addr + size)) {
            // PERF-55b: the pool's mapping ends but the memory after it is mapped too (another
            // map call): reads past the end get 0 under a one-candidate route. Logged at powers
            // of two; with POOL_SEAMS the pool spans the mappings that follow.
            GPUVAddr end = gpu_addr + size;
            for (u32 step = 0; step < 16 && end - gpu_addr < 64_MiB; ++step) {
                if (!gpu_memory->GpuToCpuAddress(end)) {
                    break;
                }
                const size_t next = gpu_memory->GetMemoryLayoutSize(end);
                if (next == 0) {
                    break;
                }
                end += next;
            }
            static std::atomic<u64> boundaries{};
            const u64 n = ++boundaries;
            if ((n & (n - 1)) == 0) {
                LOG_INFO(HW_GPU,
                         "Storage pool ends at a mapping boundary with more mapped after "
                         "(PERF-55b): {} so far, gpu {:#x} bound {:#x}, mapped on to {:#x} (+{:#x})",
                         n, gpu_addr, size, end, end - gpu_addr - size);
            }
            if (across_seams) {
                span_size = static_cast<u32>((std::min<u64>)(end - gpu_addr, 64_MiB));
            }
        }
        if ((native_pointer || table_pointer) && size != 0) {
            // Stop where the mapping or its device range does: the binding is one device range, and
            // a written one isn't split into separate ranges without sparse sources.
            const u32 mapped = size;
            size = static_cast<u32>(gpu_memory->MaxContinuousRange(gpu_addr, size));
            if (size < mapped) {
                // PERF-55: a pool cut at a device range seam reads 0 past it (foliage dropout
                // suspect). Logged at powers of two.
                static std::atomic<u64> clips{};
                const u64 n = ++clips;
                if ((n & (n - 1)) == 0) {
                    LOG_INFO(HW_GPU,
                             "Storage pool clipped at a device range seam (PERF-55): {} so far, "
                             "gpu {:#x} mapped {:#x} bound {:#x} table_pointer={} written={} "
                             "native={}",
                             n, gpu_addr, mapped, size, table_pointer, is_written, native_pointer);
                }
                if (across_seams && table_pointer && !is_written) {
                    span_size = (std::max)(span_size, (std::min)(mapped, static_cast<u32>(64_MiB)));
                }
            }
        }

        // Alignment only applies to the offset of the buffer
        const GPUVAddr aligned_gpu_addr = Common::AlignDown(gpu_addr, alignment);
        const u32 aligned_size = static_cast<u32>(gpu_addr - aligned_gpu_addr) + size;

        const std::optional<DAddr> aligned_device_addr =
            gpu_memory->GpuToCpuAddress(aligned_gpu_addr);
        if (!aligned_device_addr || size == 0) {
            LOG_DEBUG(HW_GPU, "Failed to find storage buffer for cbuf index {}", cbuf_index);
            return NULL_BINDING;
        }
        const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        ASSERT_MSG(device_addr, "Unaligned storage buffer address not found for cbuf index {}",
                   cbuf_index);
        // The end address used for size calculation does not need to be aligned
        const DAddr cpu_end = Common::AlignUp(*device_addr + size, Core::DEVICE_PAGESIZE);

        u32 binding_size = static_cast<u32>(cpu_end - *aligned_device_addr);
        if (is_written) {
            binding_size = aligned_size;
        }
        Binding result{
            .device_addr = *aligned_device_addr,
            .gpu_addr = aligned_gpu_addr,
            .size = binding_size,
            .buffer_id = BufferId{},
        };
        if (span_size > size) {
            result.span_size = static_cast<u32>(gpu_addr - aligned_gpu_addr) + span_size;
        }
        return result;
    }();
    std::rotate(set.begin(), set.end() - 1, set.end());
    set[0] = {owner, gpu_addr, next_qword, serial, alignment, flags, binding};
    return binding;
}

template <class P>
TextureBufferBinding BufferCache<P>::GetTextureBufferBinding(GPUVAddr gpu_addr, u32 size,
                                                             PixelFormat format) {
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    TextureBufferBinding binding;
    if (!device_addr || size == 0) {
        binding.device_addr = 0;
        binding.size = 0;
        binding.buffer_id = NULL_BUFFER_ID;
        binding.format = PixelFormat::Invalid;
    } else {
        binding.device_addr = *device_addr;
        binding.size = size;
        binding.buffer_id = BufferId{};
        binding.format = format;
    }
    return binding;
}

template <class P>
std::span<const u8> BufferCache<P>::ImmediateBufferWithData(DAddr device_addr, size_t size) {
    u8* const base_pointer = device_memory.GetPointer<u8>(device_addr);
    if (IsRangeGranular(device_addr, size) ||
        base_pointer + size == device_memory.GetPointer<u8>(device_addr + size)) {
        return std::span(base_pointer, size);
    } else {
        const std::span<u8> span = ImmediateBuffer(size);
        device_memory.ReadBlockUnsafe(device_addr, span.data(), size);
        return span;
    }
}

template <class P>
std::span<u8> BufferCache<P>::ImmediateBuffer(size_t wanted_capacity) {
    immediate_buffer_alloc.resize_destructive(wanted_capacity);
    return std::span<u8>(immediate_buffer_alloc.data(), wanted_capacity);
}

template <class P>
bool BufferCache<P>::HasFastUniformBufferBound(size_t stage, u32 binding_index) const noexcept {
    return ((channel_state->fast_bound_uniform_buffers[stage] >> binding_index) & 1u) != 0;
}

template <class P>
std::pair<typename BufferCache<P>::Buffer*, u32> BufferCache<P>::GetDrawIndirectCount() {
    auto& buffer = slot_buffers[channel_state->count_buffer_binding.buffer_id];
    return std::make_pair(&buffer, buffer.Offset(channel_state->count_buffer_binding.device_addr));
}

template <class P>
std::pair<typename BufferCache<P>::Buffer*, u32> BufferCache<P>::GetDrawIndirectBuffer() {
    auto& buffer = slot_buffers[channel_state->indirect_buffer_binding.buffer_id];
    return std::make_pair(&buffer,
                          buffer.Offset(channel_state->indirect_buffer_binding.device_addr));
}

} // namespace VideoCommon
