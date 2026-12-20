// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <numeric>
#include <cstdlib>
#include <cstring>
#include <new>
#include <limits>
#include <map>
#include <vector>
#include <unordered_set>
#include <tuple>
#include <optional>
#include <bit>
#include <string>
#include <string_view>
#include <utility>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "common/lz4_compression.h"
#include "common/zstd_compression.h"
#include "common/memory_holders_meter.h"
#include "common/hitch_meter.h"
#include "common/container/unordered_map.h"
#include "common/title_defaults.h"
#include <boost/container/small_vector.hpp>

#include "common/alignment.h"
#include "common/cityhash.h"
#include "common/host_memory.h"
#include "common/memory_detect.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/slot_vector.h"
#include "core/nx2_protect_stats.h"
#include "video_core/control/channel_state.h"
#include "video_core/dirty_flags.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/guest_memory.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_profile.h"
#include "video_core/render_trace.h"
#include "video_core/texture_cache/blit_trace.h"
#include "video_core/texture_cache/conversion.h"
#include "video_core/texture_cache/eviction_age.h"
#include "video_core/texture_cache/host_memory_limit.h"
#include "video_core/texture_cache/host_mip_limits.h"
#include "video_core/texture_cache/image_view_base.h"
#include "video_core/texture_cache/samples_helper.h"
#include "video_core/texture_cache/texture_cache_base.h"
#include "video_core/nx2_crumbs.h"
#include "video_core/texture_cache/util.h"
#include "video_core/textures/decoders.h"

namespace VideoCommon {

/// DUFOLIUM_TC_LOG: images deleted by reason, logged with the 600-frame texture cache lines.
namespace Nx2DeleteReasons {
enum Reason : size_t { Collector, Unmap, JoinRemapped, SupersededAtCreate, Joined, Superseded, Count };
inline std::array<u64, Count> g_counts{};
inline u64 g_created_joining{}; ///< Images created that join overlapping images
inline size_t g_last{Count}; ///< Reason noted for the next DeleteImage (DUFOLIUM_TEST_EVICT_LOG)
inline void Note(Reason reason) {
    ++g_counts[reason];
    g_last = reason;
}
} // namespace Nx2DeleteReasons

/// DUFOLIUM_NATIVE_DRAW_DIAGNOSTICS is read once: getenv scans the whole environment block on Windows.
[[nodiscard]] inline bool NativeDrawDiagnostics() {
    static const bool enabled = std::getenv("DUFOLIUM_NATIVE_DRAW_DIAGNOSTICS") != nullptr;
    return enabled;
}

/// DUFOLIUM_FREE_SUPERSEDED (on by default; =0 turns it off): free an image once newer GPU writes hold its whole guest range
/// (TextureCache::FreeSupersededImages). Read once, logged at the first read.
[[nodiscard]] inline bool FreeSupersededEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_FREE_SUPERSEDED");
        // DUF-159 A: on by default since T-158 (white flicker gone, images under 1.8 GiB).
        const bool on = value == nullptr || value[0] != '0';
        LOG_INFO(HW_GPU, "Free superseded images: {}",
                 !on ? "off (DUFOLIUM_FREE_SUPERSEDED=0)"
                 : value == nullptr ? "on (default)"
                                    : "on (DUFOLIUM_FREE_SUPERSEDED=1)");
        return on;
    }();
    return enabled;
}

/// DUFOLIUM_IMAGE_THRESHOLDS=1: the collector's lines on the image scale (see TickFrame).
[[nodiscard]] inline bool ImageThresholdsOn() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_IMAGE_THRESHOLDS");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Image-scale collector thresholds: {}",
                 enabled ? "on (DUFOLIUM_IMAGE_THRESHOLDS=1)" : "off (default)");
        return enabled;
    }();
    return on;
}

/// DUFOLIUM_DOWNLOAD_CAP_MIB=<n>: the collector downloads at most n MiB of GPU-written images a
/// frame (the first one always goes), outside a failed allocation. Default 8 (memory leftovers
/// MMB-1, flat = win); =0: no cap.
[[nodiscard]] inline u64 DownloadCapBytes() {
    static const u64 cap = [] {
        const char* const value = std::getenv("DUFOLIUM_DOWNLOAD_CAP_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 8;
        if (mib != 0) {
            LOG_INFO(HW_GPU, "Collector download cap: {} MiB a frame (DUFOLIUM_DOWNLOAD_CAP_MIB{})",
                     mib, value == nullptr ? ", default" : "");
        } else {
            LOG_INFO(HW_GPU, "Collector download cap: off (DUFOLIUM_DOWNLOAD_CAP_MIB=0)");
        }
        return mib << 20;
    }();
    return cap;
}

/// DUFOLIUM_TEST_ROOM_DOWNLOAD_RESIDENT=<n>: under the room line, the collector also takes idle
/// GPU-written images whose whole guest range is in RAM now (mincore): their contents are
/// written back into those pages (no new RAM) and their device memory is freed. At most n MiB a
/// frame (the first image always goes); images over 64 MiB stay. Unset or 0: off.
[[nodiscard]] inline u64 RoomDownloadResidentBytes() {
    static const u64 cap = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_ROOM_DOWNLOAD_RESIDENT");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        if (mib != 0) {
            LOG_INFO(HW_GPU,
                     "Room resident download: on, {} MiB a frame "
                     "(DUFOLIUM_TEST_ROOM_DOWNLOAD_RESIDENT)",
                     mib);
        } else {
            LOG_INFO(HW_GPU, "Room resident download: off (default)");
        }
        return mib << 20;
    }();
    return cap;
}

/// DUFOLIUM_TEST_LOAD_DOWNLOAD_RESIDENT=1: DUFOLIUM_TEST_ROOM_DOWNLOAD_RESIDENT also runs in the
/// sweeps of a detected scene load (DUFOLIUM_LOAD_DETECT_MIB), not only under the room line, so
/// the previous scene's idle GPU-written images go before the new scene allocates.
[[nodiscard]] inline bool LoadDownloadResident() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_LOAD_DOWNLOAD_RESIDENT");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Room resident download at scene loads: {}",
                 on ? "on (DUFOLIUM_TEST_LOAD_DOWNLOAD_RESIDENT=1)" : "off (default)");
        return on;
    }();
    return enabled;
}

/// DUFOLIUM_FREE_SUPERSEDED_AT_CREATE (on by default since DUF-162 A; =0 turns it off): a new image
/// a clear overwrites whole frees, as it is made, the images wholly inside it that it doesn't copy
/// from and that weren't used this frame.
[[nodiscard]] inline bool FreeSupersededAtCreateEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_FREE_SUPERSEDED_AT_CREATE");
        const bool on = value == nullptr || value[0] != '0';
        LOG_INFO(HW_GPU, "Free superseded images at creation: {}",
                 on ? (value == nullptr ? "on (default)" : "on (DUFOLIUM_FREE_SUPERSEDED_AT_CREATE)")
                    : "off (DUFOLIUM_FREE_SUPERSEDED_AT_CREATE=0)");
        return on;
    }();
    return enabled;
}

/// DUFOLIUM_ROOM_RECENT_MS=<ms>: under the host room line (HostEmergencyRoom), the collector keeps
/// only images used in the last <ms> instead of the frame ages (60 frames at critical, 10 s for a
/// spill). Default 1000 ms (the value of the 11-26 town-load tests, where town loads stopped
/// being killed); it acts only under the room line, so a game with memory to spare never sees it.
/// 0: off.
inline constexpr u64 DefaultRoomRecentMs = 1000;
[[nodiscard]] inline std::chrono::milliseconds RoomRecentTime() {
    static const std::chrono::milliseconds time = [] {
        const char* const value = std::getenv("DUFOLIUM_ROOM_RECENT_MS");
        const bool set = value != nullptr && value[0] != '\0';
        const u64 ms = set ? std::strtoull(value, nullptr, 10) : DefaultRoomRecentMs;
        if (ms != 0) {
            LOG_INFO(HW_GPU, "Room collect keeps images used in the last {} ms ({})", ms,
                     set ? "DUFOLIUM_ROOM_RECENT_MS" : "default");
        } else {
            LOG_INFO(HW_GPU, "Room collect recent-use time: off (DUFOLIUM_ROOM_RECENT_MS=0)");
        }
        return std::chrono::milliseconds{static_cast<s64>(ms)};
    }();
    return time;
}

/// DUFOLIUM_SWAP_ROOM_MIB=<n>: once more than half the swap is used, the host room line
/// (HostEmergencyRoom) rises by the swap used past half, up to n MiB, so the collector gives RAM
/// back before the low-memory killer counts the swap as gone.
/// 0 or unset: off.
[[nodiscard]] inline u64 SwapRoomCap() {
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_SWAP_ROOM_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        if (mib != 0) {
            LOG_INFO(HW_GPU, "Swap-aware room line: up to {} MiB more once half the swap is used "
                             "(DUFOLIUM_SWAP_ROOM_MIB)", mib);
        } else {
            LOG_INFO(HW_GPU, "Swap-aware room line: off (default)");
        }
        return mib << 20;
    }();
    return bytes;
}

/// DUFOLIUM_TEST_EMERGENCY_PROTECT_FRAMES=<K> (a test, restart): under the host room line, the
/// collector never deletes an image used in the last K frames (a deleted image the next frame
/// makes again frees nothing). Failed allocations and load sweeps ignore it. 0 or unset: off.
[[nodiscard]] inline u64 EmergencyProtectFrames() {
    static const u64 frames = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_EMERGENCY_PROTECT_FRAMES");
        const u64 k = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        LOG_INFO(HW_GPU, "Room-line collect protects images used in the last {} frames{}", k,
                 k != 0 ? " (DUFOLIUM_TEST_EMERGENCY_PROTECT_FRAMES, a test)" : " (off, default)");
        return k;
    }();
    return frames;
}

/// DUFOLIUM_TEST_ROOM_FEEDBACK_MIB=<n> (a test, restart): under the host room line, at each 250 ms
/// check after a check that collected, the collect goes on only if MemAvailable rose or our kgsl
/// bytes fell by n MiB or more since; otherwise it backs off for DUFOLIUM_TEST_ROOM_BACKOFF_MS
/// (default 2000). Never backs off under half the line. 0 or unset: off.
[[nodiscard]] inline u64 RoomFeedbackBytes() {
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_ROOM_FEEDBACK_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        if (mib != 0) {
            LOG_INFO(HW_GPU, "Room-line collect feedback: on, needs {} MiB freed per 250 ms "
                             "(DUFOLIUM_TEST_ROOM_FEEDBACK_MIB, a test)", mib);
        }
        return mib << 20;
    }();
    return bytes;
}
[[nodiscard]] inline std::chrono::milliseconds RoomBackoffTime() {
    static const std::chrono::milliseconds time = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_ROOM_BACKOFF_MS");
        const u64 ms = value != nullptr ? std::strtoull(value, nullptr, 10) : 2000;
        return std::chrono::milliseconds{static_cast<s64>(ms)};
    }();
    return time;
}

/// DUFOLIUM_THRASH_GUARD=<MiB>: an image the collector deleted and the game asked for again
/// within 10 s (same address and shape) is guarded: the collector leaves it alone while it was used
/// in the last 1.25x the frames between its last use and its delete-and-remake (2 to 600 frames).
/// Other images are collected as before, so ROOM_RECENT_MS and the load sweeps still free the
/// rest. Bounds: guarded images hold at most <MiB> (later remakes are not guarded), load sweeps
/// and failed allocations ignore it, and so does every pass while MemAvailable is under half the
/// room line. T-166: 56,511 images collected in town, 22,345 made again within 10 s.
/// 0 or unset: off.
[[nodiscard]] inline u64 ThrashGuardCap() {
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_THRASH_GUARD");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        if (mib != 0) {
            LOG_INFO(HW_GPU, "Thrash guard: on, guarded images up to {} MiB "
                             "(DUFOLIUM_THRASH_GUARD)", mib);
        } else {
            LOG_INFO(HW_GPU, "Thrash guard: off (default)");
        }
        return mib << 20;
    }();
    return bytes;
}

/// DUFOLIUM_LOAD_DETECT_MIB=<n>: a scene load is detected when texture uploads from guest memory
/// reach n MiB within one second. For the next 2 s each frame then sweeps images unused for the
/// last DUFOLIUM_ROOM_RECENT_MS (1000 ms when that is off), before memory runs low. 0 or unset: off.
[[nodiscard]] inline u64 LoadDetectBytes() {
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_LOAD_DETECT_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        if (mib != 0) {
            LOG_INFO(HW_GPU, "Scene load detection: on at {} MiB of uploads in 1 s "
                             "(DUFOLIUM_LOAD_DETECT_MIB)", mib);
        } else {
            LOG_INFO(HW_GPU, "Scene load detection: off (default)");
        }
        return mib << 20;
    }();
    return bytes;
}

/// DUFOLIUM_LOW_ROOM_SWEEP_AT_CREATE=0 turns off the sweep at image creation (default on): every
/// other collect runs once per presented frame, and a scene load can spend seconds in one frame
/// while it allocates. Checked at most every 250 ms of wall time, only in a frame that has not
/// presented for 250 ms, only with MemAvailable under the room line.
[[nodiscard]] inline bool LowRoomSweepAtCreate() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_LOW_ROOM_SWEEP_AT_CREATE");
        const bool on = value == nullptr || value[0] != '0';
        LOG_INFO(HW_GPU, "Sweep at image creation under the room line: {}",
                 on ? (value == nullptr ? "on (default; DUFOLIUM_LOW_ROOM_SWEEP_AT_CREATE=0 "
                                          "turns it off)"
                                        : "on (DUFOLIUM_LOW_ROOM_SWEEP_AT_CREATE)")
                    : "off (DUFOLIUM_LOW_ROOM_SWEEP_AT_CREATE=0)");
        return on;
    }();
    return enabled;
}

/// DUFOLIUM_ROOM_DROP_MIB=<n>: free memory (MemAvailable) falling n MiB between two 250 ms checks
/// starts the same 2 s sweep as a detected load. 0 or unset: off.
[[nodiscard]] inline u64 RoomDropBytes() {
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_ROOM_DROP_MIB");
        // Default 256 since DUF-166 A (T-166: ~10 town loads with no kill); =0 turns it off.
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 256;
        if (mib != 0) {
            LOG_INFO(HW_GPU, "Sweep on a fall in free memory: on at {} MiB in 250 ms "
                             "(DUFOLIUM_ROOM_DROP_MIB)", mib);
        } else {
            LOG_INFO(HW_GPU, "Sweep on a fall in free memory: off (DUFOLIUM_ROOM_DROP_MIB=0)");
        }
        return mib << 20;
    }();
    return bytes;
}

/// Time a detected load keeps sweeping, and the most images one sweep frees.
constexpr std::chrono::seconds LoadSweepTime{2};
constexpr size_t LoadSweepImages = 2048;

/// DUFOLIUM_OVERSIZE_ALIAS=1: see OversizeTexture.
[[nodiscard]] inline bool OversizeAliasEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_OVERSIZE_ALIAS");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Oversized depth textures sample a smaller image at their address: {}",
                 on ? "on (DUFOLIUM_OVERSIZE_ALIAS=1)" : "off (default)");
        return on;
    }();
    return enabled;
}

/// Textures wider or taller than this log their TIC (and may alias, above).
constexpr u32 OversizeSide = 8192;

using Tegra::Texture::TICEntry;
using Tegra::Texture::TSCEntry;
using VideoCore::Surface::GetFormatType;
using VideoCore::Surface::PixelFormat;
using VideoCore::Surface::SurfaceType;
using namespace Common::Literals;

template <class P>
TextureCache<P>::TextureCache(Runtime& runtime_, Tegra::MaxwellDeviceMemoryManager& device_memory_)
    : runtime{runtime_}, device_memory{device_memory_} {
    debug_stats = std::getenv("DUFOLIUM_TC_LOG") != nullptr &&
                  Common::Log::IsLevelEnabled(Common::Log::Class::HW_GPU, Common::Log::Level::Debug);

    // Configure null sampler
    TSCEntry sampler_descriptor{};
    sampler_descriptor.min_filter.Assign(Tegra::Texture::TextureFilter::Linear);
    sampler_descriptor.mag_filter.Assign(Tegra::Texture::TextureFilter::Linear);
    sampler_descriptor.mipmap_filter.Assign(Tegra::Texture::TextureMipmapFilter::Linear);
    sampler_descriptor.cubemap_anisotropy.Assign(1);

    // These values were chosen based on typical peak swizzle data sizes seen in some titles
    constexpr size_t SWIZZLE_DATA_BUFFER_INITIAL_CAPACITY = 8_MiB;
    constexpr size_t UNSWIZZLE_DATA_BUFFER_INITIAL_CAPACITY = 1_MiB;
    swizzle_data_buffer.resize_destructive(SWIZZLE_DATA_BUFFER_INITIAL_CAPACITY);
    unswizzle_data_buffer.resize_destructive(UNSWIZZLE_DATA_BUFFER_INITIAL_CAPACITY);

    // Make sure the first index is reserved for the null resources
    // This way the null resource becomes a compile time constant
    void(slot_images.insert(NullImageParams{}));
    void(slot_image_views.insert(runtime, NullImageViewParams{}));
    void(slot_samplers.insert(runtime, sampler_descriptor));

    if constexpr (HAS_DEVICE_MEMORY_INFO) {
        const s64 device_local_memory = static_cast<s64>(runtime.GetDeviceLocalMemory());
        const s64 min_spacing_expected = device_local_memory - 1_GiB;
        const s64 min_spacing_critical = device_local_memory - 512_MiB;
        const s64 mem_threshold = (std::min)(device_local_memory, TARGET_THRESHOLD);
        const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
        const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
        expected_memory = static_cast<u64>(
            (std::max)((std::min)(device_local_memory - min_vacancy_expected, min_spacing_expected),
                     DEFAULT_EXPECTED_MEMORY));
        critical_memory = static_cast<u64>(
            (std::max)((std::min)(device_local_memory - min_vacancy_critical, min_spacing_critical),
                     DEFAULT_CRITICAL_MEMORY));
        minimum_memory = static_cast<u64>((device_local_memory - mem_threshold) / 2);
    } else {
        expected_memory = DEFAULT_EXPECTED_MEMORY + 512_MiB;
        critical_memory = DEFAULT_CRITICAL_MEMORY + 1_GiB;
        minimum_memory = 0;
    }
    ApplyThresholdOverrides();

    const bool gpu_unswizzle_enabled = Settings::values.gpu_unswizzle_enabled.GetValue();

    if (gpu_unswizzle_enabled) {
        switch (Settings::values.gpu_unswizzle_texture_size.GetValue()) {
            case Settings::GpuUnswizzleSize::VerySmall:    gpu_unswizzle_maxsize = 16_MiB; break;
            case Settings::GpuUnswizzleSize::Small:        gpu_unswizzle_maxsize = 32_MiB; break;
            case Settings::GpuUnswizzleSize::Normal:       gpu_unswizzle_maxsize = 128_MiB; break;
            case Settings::GpuUnswizzleSize::Large:        gpu_unswizzle_maxsize = 256_MiB; break;
            case Settings::GpuUnswizzleSize::VeryLarge:    gpu_unswizzle_maxsize = 512_MiB; break;
            default:                                       gpu_unswizzle_maxsize = 128_MiB; break;
        }

        switch (Settings::values.gpu_unswizzle_stream_size.GetValue()) {
            case Settings::GpuUnswizzle::VeryLow: swizzle_chunk_size = 4_MiB; break;
            case Settings::GpuUnswizzle::Low:     swizzle_chunk_size = 8_MiB; break;
            case Settings::GpuUnswizzle::Normal:  swizzle_chunk_size = 16_MiB; break;
            case Settings::GpuUnswizzle::Medium:  swizzle_chunk_size = 32_MiB; break;
            case Settings::GpuUnswizzle::High:    swizzle_chunk_size = 64_MiB; break;
            default:                              swizzle_chunk_size = 16_MiB;
        }

        switch (Settings::values.gpu_unswizzle_chunk_size.GetValue()) {
            case Settings::GpuUnswizzleChunk::VeryLow: swizzle_slices_per_batch = 32; break;
            case Settings::GpuUnswizzleChunk::Low:     swizzle_slices_per_batch = 64; break;
            case Settings::GpuUnswizzleChunk::Normal:  swizzle_slices_per_batch = 128; break;
            case Settings::GpuUnswizzleChunk::Medium:  swizzle_slices_per_batch = 256; break;
            case Settings::GpuUnswizzleChunk::High:    swizzle_slices_per_batch = 512; break;
            default:                                   swizzle_slices_per_batch = 128;
        }
    } else {
        gpu_unswizzle_maxsize = 0;
        swizzle_chunk_size = 0;
        swizzle_slices_per_batch = 0;
    }
}

template <class P>
u32 TextureCache<P>::KeepReadMode() {
    // Default 2 (keep at learned keys); DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN=0 turns it off, =1
    // keeps every such image (up to the same cap). Resolved at each game start (env, else the
    // title's default) and echoed there.
    return Common::TitleDefaults::Get().keep_read_mode;
}

template <class P>
bool TextureCache<P>::KeepReadGpuWritten() {
    return KeepReadMode() != 0;
}

template <class P>
bool TextureCache<P>::KeepReadLostTracking() {
    // With the switch off, DUFOLIUM_TEST_KEEP_READ_SIZE=1 counts the lost-contents reads and the
    // keys =2 would learn (log only), to size =2 from a lap where images are still dropped.
    // The mode is read on each call: it is resolved at each game start.
    static const bool size_only = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_KEEP_READ_SIZE");
        return value != nullptr && value[0] == '1';
    }();
    return KeepReadMode() == 2 || size_only;
}

template <class P>
u64 TextureCache<P>::KeepReadKey(const ImageBase& image) noexcept {
    u64 key = image.gpu_addr;
    key = key * 0x9E3779B97F4A7C15ULL ^ image.info.size.width;
    key = key * 0x9E3779B97F4A7C15ULL ^ image.info.size.height;
    key = key * 0x9E3779B97F4A7C15ULL ^ static_cast<u64>(image.info.format);
    return key;
}

template <class P>
bool TextureCache<P>::KeepReadLearnDropped() {
    // DUFOLIUM_TEST_KEEP_READ_LEARN_DROPPED=1: a lost-contents read also learns the keys of the
    // recorded drops its image overlaps (the dropped image's shape, which =2 checks at the next
    // drop), not only the key of the image made over them.
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_KEEP_READ_LEARN_DROPPED");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Keep read: learn the dropped image's key at a lost-contents read: {}",
                 enabled ? "on (DUFOLIUM_TEST_KEEP_READ_LEARN_DROPPED=1)" : "off (default)");
        return enabled;
    }();
    return on;
}

template <class P>
bool TextureCache<P>::KeepReadUnread() {
    // DUFOLIUM_TEST_KEEP_READ_UNREAD=1 (with =2): an image at a learned key is kept even when it
    // was not read since its last GPU write. Its contents are read through another image made
    // over it later (another shape at its address), which a drop loses: O1 lost reads stayed
    // flat while the drops they overlapped were never read as themselves.
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_KEEP_READ_UNREAD");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Keep read: keep learned-key images not read since written: {}",
                 enabled ? "on (DUFOLIUM_TEST_KEEP_READ_UNREAD=1)" : "off (default)");
        return enabled;
    }();
    return on;
}

template <class P>
void TextureCache<P>::NoteLostSample(ImageBase& image) {
    // Made over a dropped GPU-written image, left undefined, and now read before any GPU write:
    // the game samples contents the cache lost. Learn its key so =2 keeps it next time.
    image.lost_sample_noted = true;
    ++tc_lost_sampled;
    ++tc_lost_sampled_total;
    if (tc_lost_sampled <= 256) {
        if (ParkMode() != 0) {
            // The newest park events over its range, newest first (at most 8).
            std::string fate;
            u32 shown = 0;
            for (size_t back = 1; back <= park_events.size() && shown < 8; ++back) {
                const ParkEvent& event =
                    park_events[(park_events_next + park_events.size() - back) %
                                park_events.size()];
                if (event.end == 0) {
                    break;
                }
                if (event.begin < image.cpu_addr + image.guest_size_bytes &&
                    image.cpu_addr < event.end) {
                    fate += fmt::format("{}{} {:#x}+{:#x} {} frames ago", shown != 0 ? "; " : "",
                                        ParkEventNames[event.kind], event.begin,
                                        event.end - event.begin, frame_tick - event.frame);
                    ++shown;
                }
            }
            LOG_INFO(HW_GPU, "Lost contents read at {:#x} (cpu {:#x}): park events over it: {}",
                     image.gpu_addr, image.cpu_addr, fate.empty() ? "none" : fate);
        }
        // The first 256 of each 600-frame window, all session long.
        LOG_INFO(HW_GPU,
                 "Lost contents read: {:#x}, guest {} bytes, format {}, type {}, {}x{}x{}, levels "
                 "{}, layers {}, left undefined {} frames ago, flags {:#x}",
                 image.gpu_addr, image.guest_size_bytes, static_cast<u32>(image.info.format),
                 static_cast<u32>(image.info.type), image.info.size.width, image.info.size.height,
                 image.info.size.depth, image.info.resources.levels, image.info.resources.layers,
                 frame_tick - (std::min)(frame_tick, image.undefined_frame),
                 static_cast<u32>(image.flags));
    }
    {
        const u64 own_key = KeepReadKey(image);
        const GPUVAddr begin = image.gpu_addr;
        const GPUVAddr end = image.gpu_addr + image.guest_size_bytes;
        bool same = false;
        bool other = false;
        const bool learn = KeepReadLearnDropped();
        const KeepReadDrop* newest = nullptr;
        for (const KeepReadDrop& drop : keep_read_drops) {
            if (drop.end == 0 || drop.begin >= end || begin >= drop.end) {
                continue;
            }
            if (newest == nullptr || drop.sequence > newest->sequence) {
                newest = &drop;
            }
            if (drop.key == own_key) {
                same = true;
                continue;
            }
            other = true;
            if (learn && !keep_read_learned.contains(drop.key)) {
                if (keep_read_learned.size() >= 1024) {
                    ++tc_learn_refused;
                } else {
                    keep_read_learned.insert(drop.key);
                    ++tc_learned_from_drop;
                }
            }
        }
        if (same) {
            ++tc_lost_same_key;
        } else if (other) {
            ++tc_lost_other_key;
        } else {
            ++tc_lost_no_record;
        }
        // One line per lost-contents read (the first 16 of each 600-frame window, all session):
        // the image read, the newest drop it overlaps and whether its key was learned before.
        if (tc_lost_sampled <= 16) {
            static constexpr std::array<const char*, 5> reasons{"bad overlap", "trimmed levels", "msaa",
                                                                "unbacked", "other"};
            if (newest != nullptr) {
                LOG_INFO(HW_GPU,
                         "Lost contents read: {:#x}, {} bytes, format {}, {}x{}; newest drop "
                         "overlapping it: {:#x}, {} bytes, format {}, {}x{}, {}, {} frames ago, read "
                         "since written: {}, same key: {}; key learned before: {}",
                         image.gpu_addr, image.guest_size_bytes,
                         static_cast<u32>(image.info.format), image.info.size.width,
                         image.info.size.height, newest->begin, newest->bytes, newest->format,
                         newest->width, newest->height,
                         reasons[(std::min<size_t>)(newest->reason, reasons.size() - 1)],
                         frame_tick - newest->frame, newest->read ? "yes" : "no",
                         newest->key == own_key ? "yes" : "no",
                         keep_read_learned.contains(own_key) ? "yes" : "no");
            } else {
                LOG_INFO(HW_GPU,
                         "Lost contents read: {:#x}, {} bytes, format {}, {}x{}; no recorded drop "
                         "overlaps it; key learned before: {}",
                         image.gpu_addr, image.guest_size_bytes,
                         static_cast<u32>(image.info.format), image.info.size.width,
                         image.info.size.height,
                         keep_read_learned.contains(own_key) ? "yes" : "no");
            }
        }
        if (newest != nullptr && LostLog() && tc_lost_sampled <= 256) [[unlikely]] {
            LOG_INFO(HW_GPU,
                     "Lost contents read at {:#x}: its dropped image ({:#x}+{:#x}, the newest "
                     "drop it overlaps) had a shared-page mark left out: {}",
                     image.gpu_addr, newest->begin, newest->end - newest->begin,
                     newest->shared_kept ? "yes" : "no");
        }
        if (newest != nullptr) {
            ++(newest->read ? tc_lost_by_read_drop : tc_lost_by_unread_drop);
            ++tc_lost_by_reason[(std::min<size_t>)(newest->reason, tc_lost_by_reason.size() - 1)];
        }
    }
    if (keep_read_learned.size() >= 1024) {
        tc_learn_refused += keep_read_learned.contains(KeepReadKey(image)) ? 0 : 1;
        return;
    }
    keep_read_learned.insert(KeepReadKey(image));
}

template <class P>
u64 TextureCache<P>::KeepReadCapBytes() const {
    // DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN_MIB=<n> sets it. Unset, it follows the device: 1/6 of
    // the cache's critical line (its texture budget), between 512 MiB (small devices) and
    // 1024 MiB (the largest cap measured: B224c peak 572 MiB on the 16 GB Odin).
    static const u64 env_mib = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN_MIB");
        return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ULL;
    }();
    if (env_mib != 0) {
        return env_mib << 20;
    }
    return std::clamp<u64>(critical_memory / 6, 512_MiB, 1024_MiB);
}

template <class P>
bool TextureCache<P>::IsKeptRead(const Image& image) const {
    const bool must_download =
        IsDownloadable(image) && False(image.flags & ImageFlagBits::BadOverlap);
    if (must_download || True(image.flags & ImageFlagBits::CpuModified) ||
        False(image.flags & ImageFlagBits::GpuModified)) {
        return false;
    }
    if (KeepReadMode() != 2) {
        return image.read_since_gpu_write;
    }
    // =2: at learned keys; with DUFOLIUM_TEST_KEEP_READ_UNREAD, read since written or not.
    return (image.read_since_gpu_write || KeepReadUnread()) &&
           keep_read_learned.contains(KeepReadKey(image));
}

template <class P>
void TextureCache<P>::EnforceKeepReadCap() {
    // The collector only walks old images and only runs near the memory budget, so a cap applied
    // inside it never held (B224: peak 685 MiB on a 512 MiB cap). Here the kept images are summed
    // every 30 frames and, over the cap, the least recently used of them are released down to
    // 7/8 of it (images used in the last LastUseEvictionAge frames stay).
    if (!KeepReadGpuWritten() || frame_tick % 30 != 0) [[likely]] {
        return;
    }
    const u64 cap = KeepReadCapBytes();
    u64 held = 0;
    for (const auto [image_id, image] : slot_images) {
        if (IsKeptRead(*image)) {
            held += ImageMemoryBytes(*image);
        }
    }
    keep_read_held_bytes = held;
    if (held <= cap || frame_tick < LastUseEvictionAge) {
        return;
    }
    u64 over = held - cap + cap / 8;
    std::vector<ImageId> release;
    lru_cache.ForEachItemBelow(frame_tick - LastUseEvictionAge, [&](ImageId image_id) {
        const Image& image = slot_images[image_id];
        if (False(image.flags & ImageFlagBits::IsDecoding) && IsKeptRead(image)) {
            release.push_back(image_id);
            over -= (std::min)(over, ImageMemoryBytes(image));
        }
        return over == 0;
    });
    for (const ImageId image_id : release) {
        ++tc_capped_read;
        tc_capped_read_bytes += ImageMemoryBytes(slot_images[image_id]);
        keep_read_released = image_id; // over the cap: an allowed drop
        EvictImage(image_id, false);
    }
}

template <class P>
void TextureCache<P>::RunGarbageCollector(bool out_of_memory, bool at_critical) {
    evict_pass_failed_allocation = out_of_memory;
    room_resident_pending = ImageId{};
    if (RoomDownloadResidentBytes() != 0) [[unlikely]] {
        static_cast<void>(LoadDownloadResident());
        const auto now = std::chrono::steady_clock::now();
        if (now - room_resident_log_time >= std::chrono::seconds{10}) {
            room_resident_log_time = now;
            LOG_INFO(HW_GPU,
                     "Room resident download last 10 s: {} GPU-written images written back and "
                     "freed ({} in scene-load sweeps), device {} MiB, guest {} MiB, {} ms; left: {} "
                     "not wholly in RAM ({} range checks), {} over the frame cap, {} over 64 MiB",
                     room_resident_images, room_resident_load_images, room_resident_device_bytes >> 20,
                     room_resident_guest_bytes >> 20,
                     std::chrono::duration_cast<std::chrono::milliseconds>(room_resident_time)
                         .count(),
                     room_resident_not_resident, room_resident_checks, room_resident_deferred,
                     room_resident_too_large);
            room_resident_images = room_resident_device_bytes = room_resident_guest_bytes = 0;
            room_resident_not_resident = room_resident_checks = room_resident_deferred = 0;
            room_resident_too_large = room_resident_load_images = 0;
            room_resident_time = {};
        }
    }
    if (KeepSampledFrames() != 0 || HoldsOutside()) [[unlikely]] {
        const auto now = std::chrono::steady_clock::now();
        if (now - tc_recent_log_time >= std::chrono::seconds{10}) {
            tc_recent_log_time = now;
            if (KeepSampledMaxSeconds() != 0) {
                LOG_INFO(HW_GPU,
                         "Sampled keep cap last 10 s: {} checks ({} MiB) let an image unused for {} s "
                         "past the keep over the critical line, {} kept as GPU-written and not "
                         "downloadable (per check); evicted because of the cap: {} images, {} MiB "
                         "released",
                         keep_cap_passed, keep_cap_passed_bytes >> 20, KeepSampledMaxSeconds(),
                         keep_cap_held_written, keep_cap_evicted, keep_cap_evicted_bytes >> 20);
                keep_cap_passed = keep_cap_passed_bytes = keep_cap_held_written = 0;
                keep_cap_evicted = keep_cap_evicted_bytes = 0;
            }
            LOG_INFO(HW_GPU,
                     "Collector last 10 s: left as used in the last {} frames {} (per refusal), "
                     "such images passed to a room-line or failed-allocation pass {}; expected "
                     "line {} MiB (set {} + kept-read {} + park keep {}, critical {})",
                     KeepSampledFrames(), tc_recent_skipped, tc_recent_emergency,
                     ExpectedLine() >> 20, expected_memory >> 20, keep_read_held_bytes >> 20,
                     park_keep_live_bytes >> 20, critical_memory >> 20);
            tc_recent_skipped = tc_recent_emergency = 0;
        }
    }
    if (ParkMode() != 0 && frame_tick - park_keep_checked >= 60) [[unlikely]] {
        EnforceParkKeepCap();
    }
    bool high_priority_mode = false;
    bool aggressive_mode = false;
    bool evict_old_costly = false;
    bool evict_downloads = DownloadEvictionAge == 0 || out_of_memory;
    u64 ticks_to_destroy = 0;
    size_t num_iterations = 0;
    // DUFOLIUM_LOAD_DETECT_MIB: a detected scene load sweeps the previous scene in full instead
    // of 10 to 40 images a pass that stop once usage is under critical.
    const bool load_sweep = scene_load && !out_of_memory;
    const auto Configure = [&](bool allow_aggressive) {
        high_priority_mode =
            out_of_memory || at_critical || total_used_memory >= ExpectedLine();
        aggressive_mode = allow_aggressive &&
                          (out_of_memory || at_critical || total_used_memory >= critical_memory);
        if (ImageThresholdsOn()) {
            image_thresholds_aggressive += aggressive_mode ? 1 : 0;
            image_thresholds_high += high_priority_mode && !aggressive_mode ? 1 : 0;
        }
        const u64 mode_age = aggressive_mode ? 10ULL : high_priority_mode ? 25ULL : 50ULL;
        // DUFOLIUM_TC_MIN_AGE=<frames>: never evict images used more recently (thrash tests).
        static const u64 min_age = [] {
            const char* value = std::getenv("DUFOLIUM_TC_MIN_AGE");
            return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ULL;
        }();
        ticks_to_destroy =
            EvictionAge(mode_age, min_age, total_used_memory, retention_limit, out_of_memory);
        num_iterations = aggressive_mode ? 40 : (high_priority_mode ? 20 : 10);
        if (load_sweep) {
            num_iterations = LoadSweepImages;
        }
    };
    // DUFOLIUM_THRASH_GUARD: off for load sweeps, failed allocations and deep room.
    const bool thrash_guard = [&] {
        if (ThrashGuardCap() == 0 || out_of_memory || load_sweep) {
            return false;
        }
        if (host_room < HostRoomLine() / 2) {
            ++thrash_deep_passes;
            return false;
        }
        return true;
    }();
    const bool emergency_protect =
        EmergencyProtectFrames() != 0 && host_emergency && !out_of_memory && !load_sweep;
    // DUFOLIUM_TEST_KEEP_SAMPLED_MAX_S: over critical, the keep covers only the last N seconds.
    const u64 keep_cap_frames = [&]() -> u64 {
        const u64 seconds = KeepSampledMaxSeconds();
        if (seconds == 0 || KeepSampledFrames() == 0 || total_used_memory < critical_memory) {
            return 0;
        }
        return (std::max)(FramesBackFor(std::chrono::seconds{seconds}), CriticalCollectAge);
    }();
    const auto CanEvict = [this, &high_priority_mode, &aggressive_mode, &evict_old_costly,
                           &evict_downloads, thrash_guard, emergency_protect, load_sweep,
                           out_of_memory, keep_cap_frames](ImageId image_id,
                                                           bool* out_must_download = nullptr) {
        const auto& image = slot_images[image_id];
        if (True(image.flags & ImageFlagBits::IsDecoding)) {
            return false;
        }
        // The sweep at image creation drops only what guest memory still holds: an image the GPU
        // wrote would need a download, a park or one of the keep rules below, mid-frame.
        if (create_sweep && True(image.flags & ImageFlagBits::GpuModified)) [[unlikely]] {
            ++create_sweep_gpu_kept;
            return false;
        }
        if (emergency_protect &&
            frame_tick - (std::min)(frame_tick, lru_cache.GetTick(image.lru_index)) <
                EmergencyProtectFrames()) {
            ++emergency_protected;
            ++emergency_pass_protected;
            return false;
        }
        if (thrash_guard && image.thrash_keep_frames != 0 &&
            frame_tick - (std::min)(frame_tick, lru_cache.GetTick(image.lru_index)) <=
                image.thrash_keep_frames) {
            ++thrash_kept;
            thrash_kept_bytes += ImageMemoryBytes(image);
            return false;
        }
        if (const u64 keep = KeepSampledFrames();
            keep != 0 &&
            frame_tick - (std::min)(frame_tick, lru_cache.GetTick(image.lru_index)) < keep)
            [[unlikely]] {
            // Not at a scene load either: its frames are seconds apart, so N frames would keep
            // the whole previous scene while the next one allocates (T-160 / T-161).
            if (!out_of_memory && !host_emergency && !load_sweep) {
                const u64 age = frame_tick - (std::min)(frame_tick, lru_cache.GetTick(image.lru_index));
                if (keep_cap_frames == 0 || age < keep_cap_frames) {
                    ++tc_recent_skipped;
                    return false;
                }
                if (True(image.flags & ImageFlagBits::GpuModified) && !IsDownloadable(image)) {
                    ++keep_cap_held_written;
                    ++tc_recent_skipped;
                    return false;
                }
                ++keep_cap_passed;
                keep_cap_passed_bytes += ImageMemoryBytes(image);
                keep_cap_last = true;
            } else {
                ++tc_recent_emergency;
            }
        }
        if (image.park_keep && !out_of_memory && !host_emergency) [[unlikely]] {
            ++park_kept;
            park_kept_bytes += ImageMemoryBytes(image);
            return false;
        }
        const bool must_download =
            IsDownloadable(image) && False(image.flags & ImageFlagBits::BadOverlap);
        if (out_must_download != nullptr) {
            *out_must_download = must_download;
        }
        // Keep read GPU-written images (default =2): a GPU-written image the cache can't download
        // that was read since its last GPU write holds contents in use (a texture the GPU made,
        // not a target it left behind): dropped, it comes back from older guest bytes. At a
        // learned key (=2; =1: any) it is kept except when an allocation failed; EnforceKeepReadCap releases what is over the cap.
        if (KeepReadGpuWritten() && !must_download && IsKeptRead(image)) {
            // The cap is enforced apart (EnforceKeepReadCap, each frame before the collector):
            // here such an image only goes when an allocation failed.
            if (out_of_memory) {
                keep_read_released = image_id; // an allowed drop
            } else {
                ++tc_kept_read;
                tc_kept_read_bytes += ImageMemoryBytes(image);
                tc_kept_unread += image.read_since_gpu_write ? 0 : 1;
                return false;
            }
        }
        if (!aggressive_mode && !evict_old_costly && True(image.flags & ImageFlagBits::CostlyLoad)) {
            return false;
        }
        if (must_download && (!high_priority_mode || !evict_downloads) &&
            !RoomResidentDownloadAllowed(image_id, out_of_memory)) {
            return false;
        }
        return true;
    };
    const auto Cleanup = [this, &num_iterations, &high_priority_mode, &aggressive_mode, &CanEvict,
                          out_of_memory, load_sweep](ImageId image_id) {
        if (num_iterations == 0) {
            return true;
        }
        bool must_download = false;
        room_resident_pending = ImageId{};
        keep_cap_last = false;
        if (!CanEvict(image_id, &must_download)) {
            // DUFOLIUM_TEST_EMERGENCY_PROTECT_FRAMES: recent images never meet the byte target, so
            // a pass would walk the whole LRU; stop after 4096 protected images.
            if (emergency_pass_protected >= 4096) {
                ++emergency_walk_capped;
                return true;
            }
            return false;
        }
        if (ParkMode() != 0 && !must_download && IsParkable(slot_images[image_id])) [[unlikely]] {
            // Each parked image waits for the GPU like a download: past the frame's share it
            // waits for a later frame. A failed allocation drops it unparked.
            if (out_of_memory) {
                park_skip = image_id;
            } else {
                if (park_frame != frame_tick) {
                    park_frame = frame_tick;
                    park_frame_bytes = 0;
                }
                const u64 bytes = slot_images[image_id].unswizzled_size_bytes;
                if (park_frame_bytes != 0 && park_frame_bytes + bytes > ParkFrameCapBytes()) {
                    ++park_deferred;
                    return false;
                }
                park_frame_bytes += bytes;
            }
        }
        // DUFOLIUM_DOWNLOAD_CAP_MIB: each download waits for the GPU (EvictImage), and a pass at
        // critical took up to 40 (T-151: 591 downloads, a 14.5 s present at a load). Past the cap
        // the image waits for a later frame; DUF-149 used 128 MiB a frame.
        if (const u64 cap = DownloadCapBytes(); cap != 0 && must_download && !out_of_memory) {
            if (download_cap_frame != frame_tick) {
                download_cap_frame = frame_tick;
                download_cap_bytes = 0;
            }
            const u64 bytes = slot_images[image_id].unswizzled_size_bytes;
            if (download_cap_bytes != 0 && download_cap_bytes + bytes > cap) {
                ++download_cap_deferred;
                download_cap_deferred_bytes += bytes;
                return false;
            }
            download_cap_bytes += bytes;
        }
        --num_iterations;
        emergency_evicted += host_emergency ? 1 : 0;
        if (keep_cap_last) [[unlikely]] {
            // DUFOLIUM_TEST_KEEP_SAMPLED_MAX_S use count: evicted only because the cap let it go.
            ++keep_cap_evicted;
            keep_cap_evicted_bytes += ImageMemoryBytes(slot_images[image_id]);
        }
        if (must_download && room_resident_pending == image_id) [[unlikely]] {
            room_resident_pending = ImageId{};
            const auto& image = slot_images[image_id];
            room_resident_frame_bytes += image.unswizzled_size_bytes;
            room_resident_device_bytes += ImageMemoryBytes(image);
            room_resident_guest_bytes += image.guest_size_bytes;
            ++room_resident_images;
            room_resident_load_images += room_resident_pending_load ? 1 : 0;
            const auto start = std::chrono::steady_clock::now();
            EvictImage(image_id, true);
            room_resident_time += std::chrono::steady_clock::now() - start;
        } else {
            EvictImage(image_id, must_download);
        }
        if (out_of_memory) {
            return false;
        }
        if (load_sweep) {
            ++load_sweep_images;
            load_sweep_bytes += ImageMemoryBytes(slot_images[image_id]);
            return false;
        }
        if (aggressive_mode && total_used_memory < critical_memory) {
            num_iterations >>= 2;
            aggressive_mode = false;
        } else if (high_priority_mode && total_used_memory < ExpectedLine()) {
            num_iterations >>= 1;
            high_priority_mode = false;
        }
        return false;
    };
    // Deleting by age alone left every device memory block partly used: the collector deletes
    // thousands of images a minute and new ones land in the holes, so blocks seldom empty (title
    // 1: ~0.8 GB of holes in ~190 32 MiB blocks after ten minutes, which the driver counts as
    // used). Among the oldest candidates (8 per image this pass may delete), those in the
    // emptiest blocks go first, so blocks drain and go back to the driver; placement already
    // prefers the fullest blocks (best fit). Images with memory of their own sit in the middle.
    // A spill (or the room floor) with the cache under critical keeps the working set: nothing
    // used in the last RecentUseTime, and no image the GPU wrote (that needs a download).
    const bool spill_only =
        at_critical && !out_of_memory && total_used_memory < critical_memory;
    const u64 recent_age = spill_only ? RecentUseAge() : 0;
    // DUFOLIUM_ROOM_RECENT_MS: at a scene load the frames are seconds apart, so 60 frames (and
    // 10 s) keep the whole previous scene while the next one allocates (T-161: 3.4 GB of images
    // made in 10 s leaving town; T-160/T-161 killed 2 to 8 s into a town load). Under the room
    // line every pass keeps only what was used in the last <ms>; GPU-written images still stay
    // unless a pass already takes them.
    u64 room_age = 0;
    if (const auto room_time = RoomRecentTime(); room_time.count() != 0 && host_emergency &&
                                                 !out_of_memory) {
        room_age = (std::max)(FramesBackFor(room_time), LastUseEvictionAge);
        ++room_recent_collects;
    }
    if (load_sweep) {
        const auto room_time = RoomRecentTime();
        const auto keep = room_time.count() != 0 ? std::chrono::steady_clock::duration{room_time}
                                                 : std::chrono::steady_clock::duration{std::chrono::seconds{1}};
        room_age = (std::max)(FramesBackFor(keep), LastUseEvictionAge);
        if (create_sweep && !recent_frames.empty()) [[unlikely]] {
            // No frame was presented since the newest record: the keep time counts back from
            // now, not from that record.
            const auto since = std::chrono::steady_clock::now() - recent_frames.back().second;
            room_age = since >= keep
                           ? LastUseEvictionAge
                           : (std::max)(FramesBackFor(keep - since), LastUseEvictionAge);
        }
        ++load_sweep_passes;
    }
    const auto Collect = [&](u64 age_override = 0) {
        const u64 required_age =
            room_age != 0 ? room_age
                          : (std::max)({age_override != 0 ? age_override : ticks_to_destroy,
                                        recent_age, LastUseEvictionAge});
        if (num_iterations == 0 || frame_tick < required_age) {
            return;
        }
        const u64 last_tick = frame_tick - required_age;
        if constexpr (requires(const Image& image) { image.MemoryBlock(); }) {
            std::vector<ImageId> candidates;
            const size_t limit = num_iterations * 8;
            lru_cache.ForEachItemBelow(last_tick, [&](ImageId image_id) {
                if (CanEvict(image_id)) {
                    candidates.push_back(image_id);
                }
                return candidates.size() >= limit;
            });
            if (candidates.empty()) {
                return;
            }
            if (block_image_bytes_frame == ~0ULL || frame_tick - block_image_bytes_frame >= 60) {
                block_image_bytes_frame = frame_tick;
                block_image_bytes.clear();
                for (const auto [image_id, image] : slot_images) {
                    const auto block = image->MemoryBlock();
                    if (block.block != 0) {
                        block_image_bytes[block.block] += block.size;
                    }
                }
            }
            std::vector<std::pair<double, ImageId>> ordered;
            ordered.reserve(candidates.size());
            for (const ImageId image_id : candidates) {
                const auto block = slot_images[image_id].MemoryBlock();
                double fill = 0.5;
                if (block.block != 0 && block.block_size != 0) {
                    const auto it = block_image_bytes.find(block.block);
                    fill = it != block_image_bytes.end()
                               ? static_cast<double>(it->second) / static_cast<double>(block.block_size)
                               : 0.0;
                }
                ordered.emplace_back(fill, image_id);
            }
            std::stable_sort(ordered.begin(), ordered.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            for (const auto& [fill, image_id] : ordered) {
                if (Cleanup(image_id)) {
                    break;
                }
            }
        } else {
            lru_cache.ForEachItemBelow(last_tick, Cleanup);
        }
    };
    const u64 usage_at_start = total_used_memory;
    const u64 deletes_at_start = gc_deletes + gc_costly_deletes;
    if (out_of_memory || at_critical || total_used_memory >= critical_memory) {
        Configure(true);
        if (out_of_memory) {
            for (const u64 age : RoomCollectAges) {
                Collect(age);
            }
        } else {
            Collect(CriticalCollectAge);
        }
    }
    Configure(false);
    static const u64 old_age = [] {
        const char* value = std::getenv("DUFOLIUM_TC_OLD_AGE");
        return value != nullptr ? std::strtoull(value, nullptr, 10) : 1800ULL;
    }();
    const bool young_downloads_kept = !evict_downloads;
    if (high_priority_mode && old_age != 0 && frame_tick > old_age) {
        evict_old_costly = true;
        evict_downloads = !spill_only;
        Collect((std::max)(old_age, DownloadEvictionAge));
        evict_old_costly = false;
        evict_downloads = !young_downloads_kept;
    }
    Collect();
    // A collect at critical takes the aggressive pass only while the passes above freed nothing.
    if (out_of_memory || total_used_memory >= critical_memory ||
        (at_critical && total_used_memory >= usage_at_start)) {
        Configure(true);
        Collect();
        // Over critical, images the GPU wrote go too once no draw used them for the critical
        // age, copied back to guest memory first: at 600 frames they stayed past the kill.
        if (young_downloads_kept && !spill_only && total_used_memory >= critical_memory) {
            Configure(true);
            evict_downloads = true;
            const u64 downloads_before = gc_download_deletes;
            const u64 usage_before = total_used_memory;
            Collect(CriticalCollectAge);
            critical_download_evictions += gc_download_deletes - downloads_before;
            critical_download_bytes += usage_before - (std::min)(usage_before, total_used_memory);
        }
    }
    if (at_critical) {
        ++spill_runs;
        spill_run_images += gc_deletes + gc_costly_deletes - deletes_at_start;
        spill_run_bytes += usage_at_start - (std::min)(usage_at_start, total_used_memory);
    }
}

template <class P>
bool TextureCache<P>::SweepAtCreate(u64 new_bytes, bool for_buffer) {
    if constexpr (HostEmergencyRoom != 0 && RecentUseTime.count() != 0) {
        if (create_sweep || park_restoring || !LowRoomSweepAtCreate()) {
            return false;
        }
        constexpr std::chrono::milliseconds Period{250};
        const auto now = std::chrono::steady_clock::now();
        // DUFOLIUM_FREE_ROOM_FLOOR: an allocation of 16 MiB or more that would take free memory
        // under the floor sweeps now (one size compare for smaller ones). At most one such sweep
        // per 250 ms unless the allocation would take free memory under the min watermarks; a
        // rate-limited one falls back to the rule below.
        VideoCommon::LargeAllocationRead large_read{};
        bool large = HostFreeLowFor(new_bytes, &large_read);
        if (large && !large_read.urgent && now - large_sweep_time < Period) {
            ++large_alloc_rate_limited;
            large = false;
        }
        if (!large && recent_frames.empty()) {
            return false;
        }
        const auto since_present = recent_frames.empty()
                                       ? std::chrono::steady_clock::duration{}
                                       : now - recent_frames.back().second;
        if (!large && (since_present < Period || now - create_sweep_check < Period)) {
            return false;
        }
        if (large) {
            large_sweep_time = now;
        } else {
            create_sweep_check = now;
        }
        const std::optional<u64> room = large ? std::optional<u64>{} : VideoCommon::HostRoom();
        static_assert(std::is_same_v<decltype(VideoCommon::HostRoom()), std::optional<u64>>);
        if (!large && (!room || *room >= HostRoomLine())) {
            return false;
        }
        const u64 images_before = load_sweep_images;
        const u64 bytes_before = load_sweep_bytes;
        const bool was_scene_load = scene_load;
        create_sweep_gpu_kept = 0;
        scene_load = true;
        create_sweep = true;
        RunGarbageCollector(false, true);
        create_sweep = false;
        scene_load = was_scene_load;
        const u64 images = load_sweep_images - images_before;
        const u64 bytes = load_sweep_bytes - bytes_before;
        ++create_sweeps;
        if constexpr (requires { runtime.CurrentTick(); }) {
            // A large image under the floor always asks for the wait. For a large buffer the
            // caller asks (FlushWork): only when images were swept or deleted buffers wait.
            if (images != 0 || (large && !for_buffer)) {
                create_sweep_pending_bytes += bytes;
                low_room_release_wanted.store(true, std::memory_order_relaxed);
            }
        }
        if (large) {
            ++large_alloc_sweeps;
            LOG_INFO(HW_GPU,
                     "Low room before a large allocation: {} MiB free (floor {} MiB{}), {} MiB "
                     "{} about to be allocated, last present {} ms ago, swept {} images ({} MiB), "
                     "left {} the GPU wrote (per refusal); sweep {} of this run, {} held back by "
                     "the 250 ms limit",
                     large_read.free >> 20, HostFreeFloor() >> 20,
                     large_read.urgent ? ", under the min watermarks" : "", new_bytes >> 20,
                     for_buffer ? "(buffer)" : "(image)",
                     std::chrono::duration_cast<std::chrono::milliseconds>(since_present)
                         .count(),
                     images, bytes >> 20, create_sweep_gpu_kept, large_alloc_sweeps,
                     large_alloc_rate_limited);
            return images != 0;
        }
        LOG_INFO(HW_GPU,
                 "Low room at image creation: {} MiB available (room line {} MiB), no frame "
                 "presented for {} ms, swept {} images ({} MiB), left {} the GPU wrote (per "
                 "refusal); sweep {} of this run",
                 *room >> 20, HostRoomLine() >> 20,
                 std::chrono::duration_cast<std::chrono::milliseconds>(since_present).count(),
                 images, bytes >> 20, create_sweep_gpu_kept, create_sweeps);
        return images != 0;
    }
    return false;
}

template <class P>
void TextureCache<P>::ReleaseAfterLowRoomSweep(u64 waited_ms) {
    low_room_release_wanted.store(false, std::memory_order_relaxed);
    if constexpr (requires { runtime.CurrentTick(); }) {
        u64 released = 0;
        u64 count = 0;
        while (!gpu_sentenced_images.empty() &&
               runtime.IsFree(gpu_sentenced_images.front().tick)) {
            released += gpu_sentenced_images.front().bytes;
            ++count;
            gpu_sentenced_bytes -= gpu_sentenced_images.front().bytes;
            gpu_sentenced_images.pop_front();
        }
        // Released images of 8 MiB or more may wait for reuse (DUFOLIUM_PERF_IMAGE_RECYCLE, up
        // to 160 MiB for 3 s): with memory low they go back to the driver now.
        if constexpr (requires { runtime.ReleaseRecycledImages(); }) {
            runtime.ReleaseRecycledImages();
        }
        const std::optional<u64> room = Common::GetSystemCommitRoom();
        LOG_INFO(HW_GPU,
                 "Low room at image creation: released {} MiB ({} images; the sweeps dropped {} "
                 "MiB), waited {} ms for the GPU, {} MiB still wait; {} MiB available now",
                 released >> 20, count, create_sweep_pending_bytes >> 20, waited_ms,
                 gpu_sentenced_bytes >> 20, room ? *room >> 20 : 0);
        create_sweep_pending_bytes = 0;
    }
}

template <class P>
bool TextureCache<P>::LoadParked(const ParkedImage& entry, std::span<u8> out) {
    if (out.size() < entry.size) {
        return false;
    }
    if (entry.pack) {
        const auto start = std::chrono::steady_clock::now();
        std::scoped_lock pack_lock{entry.pack->mutex};
        bool ok = false;
        if (!entry.pack->done) {
            ok = entry.pack->raw.size() == entry.size;
            if (ok) {
                std::memcpy(out.data(), entry.pack->raw.data(), entry.size);
            }
        } else {
            // LZ4 reads back what it already wrote (its matches). `out` is usually an upload
            // staging buffer (sequential-write host memory, uncached), where those reads are
            // slow: unpack into cached heap first, then copy out in one sequential write.
            if (park_unpack_scratch.size() < entry.size) {
                park_unpack_scratch.resize(entry.size);
            }
            if (entry.pack->zstd) {
                // Zstandard also reads back its own output (matches): same scratch first.
                const std::size_t written = Common::Compression::DecompressDataZSTD(
                    entry.pack->packed, std::span<u8>{park_unpack_scratch.data(), entry.size});
                ok = written == entry.size;
            } else {
                const int written = Common::Compression::DecompressDataLZ4(
                    park_unpack_scratch.data(), entry.size, entry.pack->packed.data(),
                    entry.pack->packed.size());
                ok = written >= 0 && static_cast<u64>(written) == entry.size;
            }
            if (ok) {
                std::memcpy(out.data(), park_unpack_scratch.data(), entry.size);
            }
            const u64 us = static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                std::chrono::steady_clock::now() - start)
                                                .count());
            ++park_unpacked;
            park_unpack_us += us;
            park_unpack_us_max = (std::max)(park_unpack_us_max, us);
        }
        park_unpack_failed += ok ? 0 : 1;
        return ok;
    }
    if (entry.bytes.size() != entry.size) {
        return false;
    }
    std::memcpy(out.data(), entry.bytes.data(), entry.size);
    return true;
}

template <class P>
bool TextureCache<P>::ParkPackOn() {
    // DUFOLIUM_TEST_PARK_PACK=1 (off when unset or 0): parked copies held in process memory are
    // packed (LZ4, lossless) on a worker thread and unpacked when put back. Same copies, same
    // caps (they count the unpacked size); only the heap they hold changes.
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PARK_PACK");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Park: pack parked copies in memory: {}",
                 enabled ? "on (DUFOLIUM_TEST_PARK_PACK=1)" : "off (default)");
        return enabled;
    }();
    return on;
}

template <class P>
int TextureCache<P>::ParkPackZstdLevel() {
    // DUFOLIUM_TEST_PARK_PACK_ZSTD=<level 1..19> (with DUFOLIUM_TEST_PARK_PACK=1; unset or 0:
    // LZ4 as before): the worker packs parked copies as Zstandard frames at that level instead
    // of LZ4. Still lossless and on the worker thread; put-backs unpack with Zstandard (the park
    // pack line times every unpack; level 3 measured 2.3 ms longest vs LZ4 9.7, O2 12-20).
    static const int level = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PARK_PACK_ZSTD");
        const long parsed = value != nullptr ? std::strtol(value, nullptr, 10) : 0;
        const int result = parsed >= 1 && parsed <= 19 ? static_cast<int>(parsed) : 0;
        LOG_INFO(HW_GPU, "Park pack with Zstandard: {} (DUFOLIUM_TEST_PARK_PACK_ZSTD={})",
                 result != 0 ? fmt::format("on, level {}", result) : std::string{"off (LZ4)"},
                 value != nullptr ? value : "unset");
        return result;
    }();
    return level;
}

template <class P>
void TextureCache<P>::PackParked(ParkedImage& entry) {
    if (!ParkPackOn() || entry.pending || entry.pack ||
        entry.bytes.size() != entry.size || entry.size == 0) {
        return;
    }
    if (!park_pack_worker) {
        park_pack_stats = std::make_shared<ParkPackStats>();
        park_pack_worker.reset(new Common::ThreadWorker(1, "ParkPack", {},
                                                        Common::ThreadPlacement::Background));
    }
    auto job = std::make_shared<ParkPack>();
    job->raw = std::move(entry.bytes);
    entry.bytes = std::vector<u8>{};
    entry.pack = job;
    const int zstd_level = ParkPackZstdLevel();
    park_pack_worker->QueueWork([job = std::move(job), stats = park_pack_stats, zstd_level] {
        if (job.use_count() == 1) {
            ++stats->skipped; // freed (put back, voided or capped) before its turn
            return;
        }
        const auto start = std::chrono::steady_clock::now();
        // Only this thread changes `raw`, so reading it unlocked is safe.
        std::vector<u8> packed =
            zstd_level != 0
                ? Common::Compression::CompressDataZSTD(job->raw.data(), job->raw.size(),
                                                        zstd_level)
                : Common::Compression::CompressDataLZ4(job->raw.data(), job->raw.size());
        const u64 raw_size = job->raw.size();
        const bool smaller = !packed.empty() && packed.size() < raw_size - raw_size / 8;
        if (smaller) {
            packed.shrink_to_fit(); // the vector was sized to the LZ4 / Zstandard bound
        }
        const u64 us = static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - start)
                                            .count());
        stats->pack_us += us;
        u64 seen = stats->pack_us_max.load(std::memory_order_relaxed);
        while (us > seen && !stats->pack_us_max.compare_exchange_weak(seen, us)) {
        }
        stats->in_bytes += raw_size;
        if (!smaller) {
            ++stats->kept_raw;
            return;
        }
        const u64 packed_size = packed.size();
        {
            std::scoped_lock lock{job->mutex};
            job->packed = std::move(packed);
            job->zstd = zstd_level != 0;
            job->done = true;
            job->raw = std::vector<u8>{}; // frees the raw copy
        }
        ++stats->packed;
        stats->zstd += zstd_level != 0 ? 1 : 0;
        stats->out_bytes += packed_size;
        stats->saved_bytes += raw_size - packed_size;
    });
}

template <class P>
int TextureCache<P>::ParkMode() {
    // DUFOLIUM_TEST_PARK_BAD_OVERLAP=1: a GPU-written image the cache drops without a download
    // because other images overlap it (writing it to guest memory would damage those) is read
    // back into host memory instead, and put into a re-made image of its shape when a new image
    // is made over its range. =1 parks those read since their last GPU write, =2 all of them.
    // Resolved at each game start (env, else the title's default) and echoed there.
    return Common::TitleDefaults::Get().park_bad_overlap;
}

template <class P>
u64 TextureCache<P>::ParkCapBytes() {
    // DUFOLIUM_TEST_PARK_CAP_MIB (0 or unset: 512), resolved at each game start.
    return Common::TitleDefaults::Get().park_cap_bytes;
}

template <class P>
u64 TextureCache<P>::ParkFrameCapBytes() {
    static const u64 cap = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PARK_FRAME_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        return (mib != 0 ? mib : 64) << 20;
    }();
    return cap;
}

template <class P>
u64 TextureCache<P>::ParkKeepBytes() {
    // DUFOLIUM_TEST_PARK_KEEP_MIB (default 256, 0 = off): an image put back from park was needed
    // by a new image, but is itself never used again (the game reads it through the other
    // shape), so the age passes dropped it ~50 frames later and the next image made there put it
    // back again. Up to this many bytes of put-back images stay through the age passes; a pass
    // at the room line or after a failed allocation still parks them.
    static const u64 cap = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PARK_KEEP_MIB");
        return (value != nullptr ? std::strtoull(value, nullptr, 10) : 256ULL) << 20;
    }();
    return cap;
}

template <class P>
bool TextureCache<P>::ParkRelease() {
    // DUFOLIUM_TEST_PARK_RELEASE=1: a put-back image lives only for the join that needed it and
    // its bytes stay parked, so a put-back holds no GPU memory after the join and dropping it
    // again needs no download. Each later image made over the range costs one upload.
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PARK_RELEASE");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Park: release put-back images after the join: {}",
                 enabled ? "on (DUFOLIUM_TEST_PARK_RELEASE=1)" : "off (default)");
        return enabled;
    }();
    return on;
}

template <class P>
u64 TextureCache<P>::KeepSampledFrames() {
    // DUFOLIUM_TEST_TC_KEEP_SAMPLED_FRAMES=N: the age passes leave an image used in the last N
    // frames (they took images 10 to 50 frames after their last use: with the expected line
    // under the working set, thousands were deleted and re-made within seconds). A pass at the
    // host's room line or after a failed allocation still takes them. Resolved at each game
    // start (env, else the title's default) and echoed there.
    return Common::TitleDefaults::Get().keep_sampled_frames;
}

template <class P>
u64 TextureCache<P>::KeepSampledMaxSeconds() {
    // DUFOLIUM_TEST_KEEP_SAMPLED_MAX_S=N (2..10, a test): while the cache is over its critical
    // line, the sampled keep protects only images used in the last N seconds (at least the
    // critical age, 60 frames). Over critical the keep held the previous scene: at the O2 kill
    // of 12-19 11:01 the census had 1722 MiB of images over a 1536 critical line, 344 MiB of them
    // unused for 2 s or more. What the keep then lets go takes the collector's usual path; a
    // GPU-written image that can't be downloaded stays (its guest bytes are stale), so each image
    // let go comes back exactly (an upload from guest memory, or after its download).
    static const u64 seconds = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_KEEP_SAMPLED_MAX_S");
        const u64 parsed = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        const u64 clamped = parsed == 0 ? 0 : std::clamp<u64>(parsed, 2, 10);
        LOG_INFO(HW_GPU, "Sampled keep over the critical line: {} s (DUFOLIUM_TEST_KEEP_SAMPLED_MAX_S"
                         ", a test; 0 = the full keep)",
                 clamped);
        return clamped;
    }();
    return seconds;
}

template <class P>
bool TextureCache<P>::HoldsOutside() {
    // DUFOLIUM_TEST_TC_HOLDS_OUTSIDE=1: the bytes the cache itself refuses to collect (kept-read
    // images, put-back park images) do not count toward the expected line, up to critical.
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_TC_HOLDS_OUTSIDE");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Collector: kept-read and park-keep bytes outside the expected line: {} "
                         "(DUFOLIUM_TEST_TC_HOLDS_OUTSIDE)",
                 enabled ? "on" : "off (default)");
        return enabled;
    }();
    return on;
}

template <class P>
bool TextureCache<P>::SampleWatch() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_SAMPLE_WATCH");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Sampled texture watch (log only): {} (DUFOLIUM_TEST_SAMPLE_WATCH)",
                 enabled ? "on" : "off (default)");
        return enabled;
    }();
    return on;
}

template <class P>
bool TextureCache<P>::BackingCheck() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_BACKING_CHECK");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Upload backing check (log only): {} (DUFOLIUM_TEST_BACKING_CHECK)",
                 enabled ? "on" : "off (default)");
        return enabled;
    }();
    return on;
}

template <class P>
bool TextureCache<P>::SharedPageKeep() {
    // DUFOLIUM_TEST_SHARED_PAGE_KEEP=0 turns it off, =1 on; unset, it is on for every title.
    // A page-aligned whole-page write that reaches a GPU-written image only in the edge pages it
    // shares with other data leaves the image's contents alone (e.g. boot-made colour LUTs
    // next to data the game writes every frame).
    static const int env = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_SHARED_PAGE_KEEP");
        return value == nullptr || value[0] == '\0' ? -1 : value[0] == '1' ? 1 : 0;
    }();
    static std::atomic<int> decided{-1};
    if (const int known = decided.load(std::memory_order_relaxed); known >= 0) {
        return known != 0;
    }
    const bool enabled = env != 0;
    int expected = -1;
    if (decided.compare_exchange_strong(expected, enabled ? 1 : 0, std::memory_order_relaxed)) {
        LOG_INFO(HW_GPU,
                 "GPU-written images keep their contents on writes to pages they only share: {} "
                 "(DUFOLIUM_TEST_SHARED_PAGE_KEEP)",
                 env == 1   ? "on (DUFOLIUM_TEST_SHARED_PAGE_KEEP=1)"
                 : env == 0 ? "off (DUFOLIUM_TEST_SHARED_PAGE_KEEP=0)"
                            : "on (default)");
    }
    return enabled;
}

template <class P>
u32 TextureCache<P>::TraceFormat() {
    static const u32 format = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_TRACE_FORMAT");
        const u32 number = value != nullptr ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 0;
        LOG_INFO(HW_GPU, "Image event trace: {} (DUFOLIUM_TEST_TRACE_FORMAT)",
                 number != 0 ? fmt::format("format {}", number) : std::string{"off (default)"});
        return number;
    }();
    return format;
}

template <class P>
void TextureCache<P>::Trace(const ImageBase& image, std::string_view event,
                            std::string_view detail) {
    static const u64 after_frame = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_TRACE_AFTER_FRAME");
        const u64 frame = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        if (frame != 0) {
            LOG_INFO(HW_GPU, "Image event trace starts at frame {} "
                             "(DUFOLIUM_TEST_TRACE_AFTER_FRAME)", frame);
        }
        return frame;
    }();
    if (trace_lines >= 60000 || frame_tick < after_frame) {
        return;
    }
    ++trace_lines;
    const std::optional<DAddr> mapped = ImageCpuAddress(image.gpu_addr, image.guest_size_bytes);
    const std::string map_state =
        !mapped ? std::string{" GPU RANGE NOT MAPPED NOW"}
        : *mapped != image.cpu_addr
            ? fmt::format(" GPU RANGE NOW MAPS DEVICE {:#x}, image has {:#x}", *mapped,
                          image.cpu_addr)
            : std::string{};
    LOG_INFO(HW_GPU,
             "TRACE f{} {:#x}+{:#x} {}x{} L{} M{} [{}{}{}{}{}] tick {} wrote {}: {} {}{}", frame_tick,
             image.gpu_addr, image.guest_size_bytes, image.info.size.width, image.info.size.height,
             image.info.resources.layers, image.info.resources.levels,
             True(image.flags & ImageFlagBits::GpuModified) ? "G" : "-",
             True(image.flags & ImageFlagBits::CpuModified) ? "C" : "-",
             True(image.flags & ImageFlagBits::Tracked) ? "T" : "-",
             True(image.flags & ImageFlagBits::BadOverlap) ? "B" : "-",
             True(image.flags & ImageFlagBits::Alias) ? "A" : "-", image.modification_tick,
             image.gpu_write_frame, event, detail, map_state);
}

template <class P>
void TextureCache<P>::NoteStale(u32 kind, const ImageBase& image, const ImageBase* other) {
    using Key = std::array<u32, 5>;
    static std::map<Key, u64> classes;
    static std::array<u64, 2> counts{}, named{};
    static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    if (kind < 2) {
        ++counts[kind];
        ++classes[{kind, static_cast<u32>(image.info.format), image.info.size.width,
                   image.info.size.height, static_cast<u32>(image.info.resources.levels)}];
        if (named[kind] < 4) {
            ++named[kind];
            if (kind == 0) {
                LOG_INFO(HW_GPU,
                         "Read of a once GPU-drawn image that holds guest bytes: {:#x}+{:#x} "
                         "format {} {}x{} levels {} flags {:#x}, uploaded {} frames ago, last "
                         "GPU write {} frames ago, {} aliases, {} bad overlaps",
                         image.gpu_addr, image.guest_size_bytes,
                         static_cast<u32>(image.info.format), image.info.size.width,
                         image.info.size.height, image.info.resources.levels,
                         static_cast<u32>(image.flags),
                         frame_tick - (std::min)(frame_tick, image.upload_frame),
                         frame_tick - (std::min)(frame_tick, image.gpu_write_frame),
                         image.aliased_images.size(), image.overlapping_images.size());
            } else if (other != nullptr) {
                LOG_INFO(HW_GPU,
                         "Collector download written over a newer GPU-written image: downloaded "
                         "{:#x}+{:#x} format {} {}x{} levels {} last GPU write {} frames ago, "
                         "last upload {} frames ago; newer image {:#x}+{:#x} format {} {}x{} "
                         "GPU-written {} frames ago, CPU-marked {}",
                         image.gpu_addr, image.guest_size_bytes,
                         static_cast<u32>(image.info.format), image.info.size.width,
                         image.info.size.height, image.info.resources.levels,
                         frame_tick - (std::min)(frame_tick, image.gpu_write_frame),
                         frame_tick - (std::min)(frame_tick, image.upload_frame), other->gpu_addr,
                         other->guest_size_bytes, static_cast<u32>(other->info.format),
                         other->info.size.width, other->info.size.height,
                         frame_tick - (std::min)(frame_tick, other->gpu_write_frame),
                         True(other->flags & ImageFlagBits::CpuModified) ? "yes" : "no");
            }
        }
    }
    if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
        LOG_INFO(HW_GPU,
                 "Stale contents in 10 s: once GPU-drawn images read while holding guest bytes "
                 "for 60 frames {}; collector downloads written over a newer GPU-written image "
                 "{} (must be 0)",
                 counts[0], counts[1]);
        std::vector<std::pair<Key, u64>> order(classes.begin(), classes.end());
        std::ranges::sort(order, [](const auto& left, const auto& right) {
            return left.second > right.second;
        });
        for (size_t n = 0; n < order.size() && n < 8; ++n) {
            const Key& key = order[n].first;
            LOG_INFO(HW_GPU, "Stale contents class {} of {}: {}: format {} {}x{} levels {}: {}",
                     n + 1, order.size(), key[0] == 0 ? "read holding guest bytes" : "download",
                     key[1], key[2], key[3], key[4], order[n].second);
        }
        classes.clear();
        counts = named = {};
        next_log = now + std::chrono::seconds{10};
    }
}

template <class P>
bool TextureCache<P>::VerifyUploads() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_VERIFY_UPLOADS");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU,
                 "Guest bytes of clean images that are read are re-hashed: {} "
                 "(DUFOLIUM_TEST_VERIFY_UPLOADS)",
                 enabled ? "on (log only, about 8 MiB a frame)" : "off (default)");
        return enabled;
    }();
    return on;
}

template <class P>
bool TextureCache<P>::DupCensus() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_TEXTURE_DUP_CENSUS");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU,
                 "Texture duplicate census: {} (DUFOLIUM_TEST_TEXTURE_DUP_CENSUS, log only: "
                 "hashes the guest bytes of each upload)",
                 enabled ? "on" : "off");
        return enabled;
    }();
    return on;
}

template <class P>
void TextureCache<P>::DupCensusAdd(ImageBase& image, std::span<const u8> guest_bytes) {
    if (image.dup_key != 0) {
        DupCensusDrop(image);
    }
    auto& census = dup_census;
    const auto start = std::chrono::steady_clock::now();
    const ImageInfo& info = image.info;
    // Shape first: identical bytes only count as shareable for the same format and layout.
    const std::array<u64, 4> shape{
        (u64{static_cast<u32>(info.format)} << 32) | static_cast<u32>(info.type),
        (u64{info.size.width} << 32) | info.size.height,
        (u64{info.size.depth} << 32) | static_cast<u32>(info.resources.levels),
        (u64{static_cast<u32>(info.resources.layers)} << 32) |
            (u64{info.num_samples} << 8) | image.host_level_offset};
    const u64 seed = Common::CityHash64(reinterpret_cast<const char*>(shape.data()),
                                        sizeof(shape));
    u64 key = Common::CityHash64WithSeed(reinterpret_cast<const char*>(guest_bytes.data()),
                                         guest_bytes.size(), seed);
    key = key == 0 ? 1 : key;
    const u64 bytes = True(image.flags & ImageFlagBits::Converted) ? image.converted_size_bytes
                                                                    : image.unswizzled_size_bytes;
    DupGroup& group = census.groups[key];
    if (group.count++ > 0) {
        ++census.extra_images;
        census.extra_bytes += bytes;
        census.peak_extra_bytes = (std::max)(census.peak_extra_bytes, census.extra_bytes);
        if (image.gpu_addr == group.first_gpu_addr) {
            image.dup_same_address = true;
            ++group.same_address;
            ++census.same_address_images;
            census.same_address_bytes += bytes;
        }
    } else {
        group.first_gpu_addr = image.gpu_addr;
        // Once per group: blank/constant content can be shared without a copy at all.
        group.uniform = guest_bytes.size() > 16 &&
                        std::memcmp(guest_bytes.data(), guest_bytes.data() + 16,
                                    guest_bytes.size() - 16) == 0;
        if (guest_bytes.size() >= sizeof(u64)) {
            std::memcpy(&group.first_word, guest_bytes.data(), sizeof(u64));
        }
        group.bytes = bytes;
        group.format = static_cast<u32>(info.format);
        group.width = info.size.width;
        group.height = info.size.height;
    }
    image.dup_key = key;
    image.dup_bytes = bytes;
    ++census.live_images;
    census.live_bytes += bytes;
    ++census.hashed;
    census.hashed_bytes += guest_bytes.size();
    census.hash_ns += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - start)
                                           .count());
    DupCensusLog();
}

template <class P>
void TextureCache<P>::DupCensusDrop(ImageBase& image) {
    auto& census = dup_census;
    const auto it = census.groups.find(image.dup_key);
    if (it != census.groups.end()) {
        if (--it->second.count > 0) {
            --census.extra_images;
            census.extra_bytes -= image.dup_bytes;
            if (image.dup_same_address) {
                --it->second.same_address;
                --census.same_address_images;
                census.same_address_bytes -= image.dup_bytes;
            }
        } else {
            census.groups.erase(it);
        }
        --census.live_images;
        census.live_bytes -= image.dup_bytes;
    }
    image.dup_key = 0;
    image.dup_bytes = 0;
    image.dup_same_address = false;
}

template <class P>
void TextureCache<P>::DupCensusLog() {
    auto& census = dup_census;
    const auto now = std::chrono::steady_clock::now();
    if (census.next_log == std::chrono::steady_clock::time_point{}) {
        census.next_log = now + std::chrono::seconds{10};
        return;
    }
    if (now < census.next_log) {
        return;
    }
    census.next_log = now + std::chrono::seconds{10};
    // The largest groups by the bytes their extra copies hold.
    std::vector<std::pair<u64, const DupGroup*>> top;
    for (const auto& [key, group] : census.groups) {
        if (group.count >= 2) {
            top.emplace_back(u64{group.count - 1} * group.bytes, &group);
        }
    }
    const size_t shown = (std::min<size_t>)(top.size(), 4);
    std::partial_sort(top.begin(), top.begin() + shown, top.end(),
                      [](const auto& lhs, const auto& rhs) { return lhs.first > rhs.first; });
    std::string groups;
    for (size_t n = 0; n < shown; ++n) {
        const DupGroup& group = *top[n].second;
        groups += fmt::format(" [format {} {}x{} x{} = {} KiB extra, {} at the first's address, "
                              "{} {:016x}]",
                              group.format, group.width, group.height, group.count,
                              top[n].first >> 10, group.same_address,
                              group.uniform ? "uniform" : "varied", group.first_word);
    }
    LOG_INFO(HW_GPU,
             "Texture duplicate census (DUFOLIUM_TEST_TEXTURE_DUP_CENSUS): live counted {} images "
             "{} MiB; identical extra copies {} images {} MiB (peak {} MiB; at their group's first "
             "GPU address {} images {} MiB); {} groups; dropped at "
             "GPU write {}; 10 s: {} uploads hashed ({} MiB) in {} ms; top:{}",
             census.live_images, census.live_bytes >> 20, census.extra_images,
             census.extra_bytes >> 20, census.peak_extra_bytes >> 20,
             census.same_address_images, census.same_address_bytes >> 20, census.groups.size(),
             census.dropped_written, census.hashed,
             census.hashed_bytes >> 20, census.hash_ns / 1'000'000,
             groups.empty() ? std::string{" none"} : groups);
    census.hashed = census.hashed_bytes = census.hash_ns = 0;
}

template <class P>
bool TextureCache<P>::ShareContent() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_IMAGE_SHARE_CONTENT");
        // Default on; =0 turns it off.
        const bool enabled = value == nullptr || value[0] != '0';
        LOG_INFO(HW_GPU,
                 "Image share by content: {} (DUFOLIUM_TEST_IMAGE_SHARE_CONTENT, block-compressed "
                 "images with the same guest bytes and shape share one host image)",
                 value == nullptr ? "on (default)" : enabled ? "on" : "off (=0)");
        return enabled;
    }();
    return on;
}

template <class P>
void TextureCache<P>::ShareSetRole(Image& image, u8 role) {
    // The collector's byte count sees a borrower as 0 bytes: deleting one frees nothing.
    const u64 before = ImageMemoryBytes(image);
    image.share_role = role;
    const u64 after = ImageMemoryBytes(image);
    if (True(image.flags & ImageFlagBits::Registered)) {
        total_used_memory = after >= before
                                ? total_used_memory + (after - before)
                                : total_used_memory - (std::min)(total_used_memory, before - after);
    }
    if (role == 0) {
        image.share_key = 0;
    }
}

template <class P>
bool TextureCache<P>::ShareTryAttach(Image& image, ImageId image_id) {
    if constexpr (!requires(Image& a, const Image& b) {
                      a.ShareBorrow(b);
                      a.ShareDetach(true);
                      b.ShareNeverUsed();
                  }) {
        return false;
    } else {
        constexpr auto excluded =
            ImageFlagBits::Converted | ImageFlagBits::AcceleratedUpload |
            ImageFlagBits::AsynchronousDecode | ImageFlagBits::Unbacked | ImageFlagBits::Sparse |
            ImageFlagBits::SparseLayers | ImageFlagBits::SparseTiles |
            ImageFlagBits::UnwrittenSparse |
            ImageFlagBits::Rescaled | ImageFlagBits::TrimmedLevels | ImageFlagBits::GpuModified |
            ImageFlagBits::Remapped;
        const ImageInfo& info = image.info;
        if (!IsPixelFormatBCn(info.format) || True(image.flags & excluded) ||
            info.type != ImageType::e2D || info.num_samples != 1 || image.host_level_offset != 0 ||
            image.guest_size_bytes < (1U << 20) || !image.aliased_images.empty()) {
            return false;
        }
        const auto start = std::chrono::steady_clock::now();
        share_scratch.resize(image.guest_size_bytes);
        gpu_memory->ReadBlockUnsafe(image.gpu_addr, share_scratch.data(), share_scratch.size());
        // The census key: guest bytes seeded with the shape.
        const std::array<u64, 4> shape{
            (u64{static_cast<u32>(info.format)} << 32) | static_cast<u32>(info.type),
            (u64{info.size.width} << 32) | info.size.height,
            (u64{info.size.depth} << 32) | static_cast<u32>(info.resources.levels),
            (u64{static_cast<u32>(info.resources.layers)} << 32) |
                (u64{info.num_samples} << 8) | image.host_level_offset};
        const u64 seed = Common::CityHash64(reinterpret_cast<const char*>(shape.data()),
                                            sizeof(shape));
        u64 key = Common::CityHash64WithSeed(reinterpret_cast<const char*>(share_scratch.data()),
                                             share_scratch.size(), seed);
        key = key == 0 ? 1 : key;
        ++share_stats.hashed;
        share_stats.hashed_bytes += share_scratch.size();
        const auto finish = [&](bool attached) {
            share_stats.hash_ns += static_cast<u64>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start)
                    .count());
            ShareLog();
            return attached;
        };
        const auto it = share_groups.find(key);
        if (it == share_groups.end()) {
            share_groups.emplace(key, ShareGroup{.owner = image_id, .borrowers = {}});
            image.share_key = key;
            ShareSetRole(image, 1);
            ++share_stats.no_match;
            return finish(false);
        }
        if (!image.ShareNeverUsed()) {
            // Its own VkImage may be in a command still in flight: freeing it now could lose the
            // device. It keeps its copy.
            ++share_stats.in_use;
            return finish(false);
        }
        Image& owner = slot_images[it->second.owner];
        constexpr auto owner_dirty = ImageFlagBits::CpuModified | ImageFlagBits::GpuModified |
                                     ImageFlagBits::Remapped | ImageFlagBits::Rescaled;
        if (True(owner.flags & owner_dirty) || owner.info.format != info.format ||
            owner.info.size.width != info.size.width ||
            owner.info.size.height != info.size.height ||
            owner.info.resources.levels != info.resources.levels ||
            owner.info.resources.layers != info.resources.layers ||
            owner.guest_size_bytes != image.guest_size_bytes ||
            (owner.flags & excluded) != (image.flags & excluded)) {
            ++share_stats.owner_dirty;
            return finish(false);
        }
        // The owner's guest bytes still equal its image (clean, not remapped): compare them all.
        share_scratch_owner.resize(owner.guest_size_bytes);
        gpu_memory->ReadBlockUnsafe(owner.gpu_addr, share_scratch_owner.data(),
                                    share_scratch_owner.size());
        if (std::memcmp(share_scratch.data(), share_scratch_owner.data(), share_scratch.size()) !=
            0) {
            ++share_stats.mismatch;
            return finish(false);
        }
        if (!image.image_view_ids.empty()) {
            InvalidateScale(image); // views made from its own VkImage go before it does
        }
        if (!image.ShareBorrow(owner)) {
            ++share_stats.owner_dirty;
            return finish(false);
        }
        it->second.borrowers.push_back(image_id);
        image.share_key = key;
        ShareSetRole(image, 2);
        ++share_stats.attached;
        return finish(true);
    }
}

template <class P>
void TextureCache<P>::ShareRelease(Image& image, bool keep_contents, bool upload) {
    if constexpr (requires(Image& a, Image& b) {
                      a.ShareTakeOwnership(b);
                      a.ShareDetach(true);
                  }) {
        const auto it = share_groups.find(image.share_key);
        if (it == share_groups.end()) {
            ShareSetRole(image, 0);
            return;
        }
        ShareGroup& group = it->second;
        if (image.share_role == 1) {
            if (group.borrowers.empty()) {
                share_groups.erase(it); // alone: its VkImage is its own already
                ShareSetRole(image, 0);
                return;
            }
            // A borrower takes the VkImage (its views stay valid); this one borrows it now.
            const ImageId heir_id = group.borrowers.back();
            group.borrowers.pop_back();
            Image& heir = slot_images[heir_id];
            heir.ShareTakeOwnership(image);
            group.owner = heir_id;
            ShareSetRole(heir, 1);
            ++share_stats.handed;
        } else {
            std::erase_if(group.borrowers,
                          [&](ImageId id) { return &slot_images[id] == &image; });
        }
        // Its own VkImage now: views made from the shared one go.
        const int detached = image.ShareDetach(keep_contents);
        if (detached == 2) {
            ++share_stats.detach_failed;
            LOG_ERROR(HW_GPU,
                      "Image share by content: no memory for a copy of {:#x} and no unbacked "
                      "stand-in, it keeps writing the shared image",
                      image.gpu_addr);
        }
        if (!image.image_view_ids.empty()) {
            InvalidateScale(image);
        }
        ShareSetRole(image, 0);
        if (detached == 1) {
            // No memory: the write goes into an unbacked stand-in and is dropped, as for an
            // unwritten sparse image. Lookups skip a remapped image, so its next use makes a
            // backed one from guest memory (or skips it, as for any image with no memory).
            ++share_stats.stand_in;
            const u64 before = ImageMemoryBytes(image);
            image.flags |= ImageFlagBits::Unbacked | ImageFlagBits::CpuModified |
                           ImageFlagBits::Remapped;
            const u64 after = ImageMemoryBytes(image);
            if (True(image.flags & ImageFlagBits::Registered)) {
                const u64 freed = before - (std::min)(before, after);
                total_used_memory -= (std::min)(total_used_memory, freed);
            }
        }
        if (upload) {
            ++share_stats.released_upload;
        } else {
            ++share_stats.released_write;
            share_stats.copied_bytes += keep_contents ? image.guest_size_bytes : 0;
        }
        ShareLog();
    }
}

template <class P>
void TextureCache<P>::ShareForget(Image& image) {
    if constexpr (requires(Image& a, Image& b) { a.ShareTakeOwnership(b); }) {
        const auto it = share_groups.find(image.share_key);
        if (it != share_groups.end()) {
            ShareGroup& group = it->second;
            if (image.share_role == 1) {
                if (group.borrowers.empty()) {
                    share_groups.erase(it);
                } else {
                    const ImageId heir_id = group.borrowers.back();
                    group.borrowers.pop_back();
                    Image& heir = slot_images[heir_id];
                    heir.ShareTakeOwnership(image); // the deleted image keeps a borrowed handle
                    group.owner = heir_id;
                    ShareSetRole(heir, 1);
                    ++share_stats.handed;
                }
            } else {
                std::erase_if(group.borrowers,
                              [&](ImageId id) { return &slot_images[id] == &image; });
            }
        }
        // Back to its own byte count before the collector's total drops it.
        ShareSetRole(image, 0);
    }
}

template <class P>
void TextureCache<P>::ShareLog() {
    const auto now = std::chrono::steady_clock::now();
    if (share_stats.next_log == std::chrono::steady_clock::time_point{}) {
        share_stats.next_log = now + std::chrono::seconds{10};
        return;
    }
    if (now < share_stats.next_log) {
        return;
    }
    share_stats.next_log = now + std::chrono::seconds{10};
    u64 borrowers = 0;
    u64 saved = 0;
    for (const auto& [key, group] : share_groups) {
        borrowers += group.borrowers.size();
        for (const ImageId id : group.borrowers) {
            saved += slot_images[id].unswizzled_size_bytes;
        }
    }
    auto& st = share_stats;
    LOG_INFO(HW_GPU,
             "Image share by content (DUFOLIUM_TEST_IMAGE_SHARE_CONTENT): {} groups, {} borrowers "
             "holding {} MiB less; 10 s: hashed {} ({} MiB, {} ms), attached {}, new owner {}, "
             "owner not clean or other shape {}, already used {}, bytes differ {}; released at "
             "upload {}, at a GPU write {} ({} MiB copied), owner handed on {}, no memory: "
             "replaced {} / kept writing shared {}",
             share_groups.size(), borrowers, saved >> 20, st.hashed, st.hashed_bytes >> 20,
             st.hash_ns / 1'000'000, st.attached, st.no_match, st.owner_dirty, st.in_use, st.mismatch,
             st.released_upload, st.released_write, st.copied_bytes >> 20, st.handed,
             st.stand_in, st.detach_failed);
    const auto next = st.next_log;
    st = ShareStats{};
    st.next_log = next;
}

template <class P>
Common::Nx2OurWrites::Tag TextureCache<P>::WriterTag(const char* kind, const ImageBase& image,
                                                     const char* pass) {
    return Common::Nx2OurWrites::Tag{.kind = kind,
                                     .pass = pass,
                                     .gpu_addr = image.gpu_addr,
                                     .gpu_write_frame = image.gpu_write_frame,
                                     .format = static_cast<u32>(image.info.format),
                                     .width = image.info.size.width,
                                     .height = image.info.size.height};
}

template <class P>
bool TextureCache<P>::OwnedPages() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_DOWNLOAD_OWNED_PAGES");
        const bool own = value != nullptr && value[0] == '1';
        const bool enabled = own || SettledWriteBack() != 0;
        LOG_INFO(HW_GPU,
                 "Downloads leave alone the pages a later GPU write owns: {} "
                 "(DUFOLIUM_TEST_DOWNLOAD_OWNED_PAGES)",
                 own       ? "on"
                 : enabled ? "on (with the settled write-back)"
                           : "off");
        return enabled;
    }();
    return on;
}

template <class P>
void TextureCache<P>::StampOwnedPages(const ImageBase& image) {
    if (True(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::SparseTiles |
                            ImageFlagBits::Unbacked | ImageFlagBits::UnwrittenSparse)) ||
        image.guest_size_bytes == 0) {
        return;
    }
    const u32 stamp = static_cast<u32>(frame_tick);
    u64 page = image.cpu_addr >> 12;
    const u64 last = (image.cpu_addr + image.guest_size_bytes - 1) >> 12;
    while (page <= last) {
        auto& block = page_stamps[page >> 10];
        if (!block) {
            block = std::make_unique<std::array<u32, 1024>>();
            block->fill(0);
        }
        const u64 block_last = (std::min)(last, (page | 1023));
        std::fill(block->begin() + (page & 1023), block->begin() + (block_last & 1023) + 1, stamp);
        page = block_last + 1;
    }
}

template <class P>
void TextureCache<P>::OwnedPagesSave(const ImageBase& image) {
    // The pages a later GPU write (by any image, alive or not) owns keep their guest bytes: they
    // are saved, the whole image is written as before, and they are put back. Pages are whole
    // 4 KiB device pages cut to the image's range.
    auto& runs = owned_runs;
    auto& saved = owned_saved;
    runs.clear();
    const bool checkable =
        False(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::SparseTiles |
                             ImageFlagBits::Unbacked | ImageFlagBits::UnwrittenSparse |
                             ImageFlagBits::Remapped)) &&
        image.guest_size_bytes != 0 &&
        ImageCpuAddress(image.gpu_addr, image.guest_size_bytes) == image.cpu_addr;
    u64 pages = 0;
    if (checkable) {
        const u32 own = static_cast<u32>(image.gpu_write_frame);
        const u64 begin = image.cpu_addr;
        const u64 end = image.cpu_addr + image.guest_size_bytes;
        for (u64 page = begin >> 12; page <= (end - 1) >> 12; ++page) {
            const auto it = page_stamps.find(page >> 10);
            if (it == page_stamps.end() || (*it->second)[page & 1023] <= own) {
                continue;
            }
            ++pages;
            const u64 run_begin = (std::max)(begin, page << 12);
            const u64 run_end = (std::min)(end, (page + 1) << 12);
            if (!runs.empty() && runs.back().second == run_begin) {
                runs.back().second = run_end;
            } else {
                runs.emplace_back(run_begin, run_end);
            }
        }
    }
    owned_unchecked = !checkable;
    owned_run_pages = pages;
    if (!runs.empty()) {
        u64 total = 0;
        for (const auto& [run_begin, run_end] : runs) {
            total += run_end - run_begin;
        }
        saved.resize(total);
        u64 offset = 0;
        for (const auto& [run_begin, run_end] : runs) {
            device_memory.ReadBlockUnsafe(run_begin, saved.data() + offset, run_end - run_begin);
            offset += run_end - run_begin;
        }
    }
}

template <class P>
void TextureCache<P>::OwnedPagesPutBack(const ImageBase& image) {
    using Key = std::array<u32, 3>;
    static std::map<Key, std::array<u64, 2>> classes;
    static u64 kept_pages{}, partial{}, full{}, unchecked{}, named{};
    static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    auto& runs = owned_runs;
    auto& saved = owned_saved;
    const u64 pages = owned_run_pages;
    unchecked += owned_unchecked ? 1 : 0;
    if (runs.empty()) {
        ++full;
        if (!SettledLog()) [[likely]] {
            return;
        }
    } else {
        u64 offset = 0;
        {
            Common::Nx2OurWrites::Scope writer{WriterTag("owned pages put back", image)};
            for (const auto& [run_begin, run_end] : runs) {
                device_memory.WriteBlockUnsafe(run_begin, saved.data() + offset,
                                               run_end - run_begin);
                offset += run_end - run_begin;
            }
        }
        if (!SettledLog()) [[likely]] {
            return;
        }
        ++partial;
        kept_pages += pages;
        auto& entry = classes[{static_cast<u32>(image.info.format), image.info.size.width,
                               image.info.size.height}];
        ++entry[0];
        entry[1] += pages;
        if (named < 8) {
            ++named;
            LOG_INFO(HW_GPU,
                     "Download left pages alone: {:#x}+{:#x} device {:#x} format {} {}x{} levels "
                     "{}, its last GPU write {} frames ago; {} of {} pages owned by a later GPU "
                     "write, {} runs, first at device {:#x}",
                     image.gpu_addr, image.guest_size_bytes, image.cpu_addr,
                     static_cast<u32>(image.info.format), image.info.size.width,
                     image.info.size.height, image.info.resources.levels,
                     frame_tick - (std::min)(frame_tick, image.gpu_write_frame), pages,
                     (image.guest_size_bytes + 4095) >> 12, runs.size(), runs.front().first);
        }
    }
    if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
        LOG_INFO(HW_GPU,
                 "Download pages left alone because newer GPU contents own them: {} pages in {} "
                 "downloads ({} KiB); downloads written in full: {}; not checkable (sparse, "
                 "remapped or moved range): {}",
                 kept_pages, partial, kept_pages * 4, full, unchecked);
        std::vector<std::pair<Key, std::array<u64, 2>>> order(classes.begin(), classes.end());
        std::ranges::sort(order, [](const auto& left, const auto& right) {
            return left.second[1] > right.second[1];
        });
        for (size_t n = 0; n < order.size() && n < 8; ++n) {
            const Key& key = order[n].first;
            LOG_INFO(HW_GPU, "Owned pages class {} of {}: format {} {}x{}: {} downloads, {} pages",
                     n + 1, order.size(), key[0], key[1], key[2], order[n].second[0],
                     order[n].second[1]);
        }
        classes.clear();
        kept_pages = partial = full = unchecked = named = 0;
        next_log = now + std::chrono::seconds{10};
    }
}

template <class P>
void TextureCache<P>::VerifyTick() {
    // An image that is clean (no CPU write mark pending, never written by the GPU) shows what
    // guest memory held at its last upload. Its guest bytes are hashed by 4 KiB piece when it is
    // first seen clean and again each time its turn comes. A difference with no mark, upload,
    // GPU write or map change in between is a write we never saw: the picture is stale. Marks
    // are applied late (gathered per command list), so a difference is only counted when the
    // image is still unmarked 120 frames later.
    struct Entry {
        GPUVAddr gpu_addr{};
        DAddr cpu_addr{};
        u64 size{};
        u64 serial{};
        u32 format{};
        u32 write_marks{};
        u32 upload_count{};
        u64 gpu_write_frame{};
        u64 hashed_frame{};
        u64 differed_frame{};
        u32 first_piece{}, last_piece{}, pieces_differ{};
        std::vector<u64> hashes;
    };
    constexpr ImageFlagBits BySparse = ImageFlagBits::Sparse | ImageFlagBits::SparseTiles;
    static constexpr std::array reasons{
        "CPU write mark pending",   "GPU-written",          "remapped, unbacked or unwritten",
        "decoding",                 "written layers pending", "range not mapped here",
        "over 256 MiB or empty",    "not registered"};
    static std::map<std::array<u32, 5>, std::array<u64, 2>> skip_classes;
    static u64 compared{}, by_gpu_address{}, never_uploaded{};
    constexpr u64 Piece = 4096;
    constexpr u64 Budget = 8_MiB;
    constexpr u64 Confirm = 120;
    using Key = std::array<u32, 4>;
    static std::unordered_map<u32, Entry> entries;
    static std::vector<u8> bytes;
    static std::vector<u64> now_hashes;
    static std::map<Key, u64> classes;
    static u64 checked{}, checked_bytes{}, changed{}, marked_later{}, skipped{}, named{};
    static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    static u64 our_writes{}, our_write_bytes{}, our_over_clean{}, our_over_clean_bytes{};
    static std::vector<Common::Nx2OurWrites::Record> fresh;
    Common::Nx2OurWrites::g_frame.store(frame_tick, std::memory_order_relaxed);
    Common::Nx2OurWrites::g_on.store(true, std::memory_order_relaxed);
    Common::Nx2OurWrites::TakeFresh(fresh);
    for (const auto& record : fresh) {
        ++our_writes;
        our_write_bytes += record.size;
        bool over = false;
        ForEachImageInRegion(record.addr, record.size, [&](ImageId, ImageBase& other) {
            if (False(other.flags & (ImageFlagBits::CpuModified | ImageFlagBits::GpuModified)) &&
                other.gpu_addr != record.tag.gpu_addr) {
                over = true;
            }
            return false;
        });
        if (over) {
            ++our_over_clean;
            our_over_clean_bytes += record.size;
        }
    }
    u64 spent = 0;
    size_t turns = verify_queue.size();
    while (turns-- != 0 && spent < Budget) {
        const u32 index = verify_queue.front();
        verify_queue.pop_front();
        const ImageId image_id{index};
        if (!slot_images.contains(image_id)) {
            entries.erase(index);
            continue;
        }
        Image& image = slot_images[image_id];
        image.verify_queued = false;
        const bool same = [&] {
            const auto it = entries.find(index);
            return it != entries.end() && it->second.serial == image.verify_serial &&
                   it->second.gpu_addr == image.gpu_addr &&
                   it->second.cpu_addr == image.cpu_addr &&
                   it->second.size == image.guest_size_bytes &&
                   it->second.format == static_cast<u32>(image.info.format);
        }();
        // Sparse images read through the GPU address (pages with no memory read zero); the
        // others must still map the device range the image was made over.
        const bool sparse = True(image.flags & BySparse);
        const u32 reason =
            False(image.flags & ImageFlagBits::Registered)   ? 7
            : True(image.flags & ImageFlagBits::CpuModified) ? 0
            : True(image.flags & ImageFlagBits::GpuModified) ? 1
            : True(image.flags & (ImageFlagBits::Remapped | ImageFlagBits::Unbacked |
                                  ImageFlagBits::UnwrittenSparse))
                ? 2
            : True(image.flags & ImageFlagBits::IsDecoding) ? 3
            : !image.dirty_layers.empty()                   ? 4
            : image.guest_size_bytes == 0 || image.guest_size_bytes > 256_MiB ? 6
            : !sparse &&
                      ImageCpuAddress(image.gpu_addr, image.guest_size_bytes) != image.cpu_addr
                ? 5
                : 8;
        if (reason != 8) {
            auto& skip = skip_classes[{reason, static_cast<u32>(image.info.format),
                                       image.info.size.width, image.info.size.height,
                                       static_cast<u32>(image.info.resources.layers)}];
            ++skip[0];
            skip[1] += image.guest_size_bytes;
            if (same && entries[index].differed_frame != 0) {
                ++marked_later;
            }
            entries.erase(index);
            ++skipped;
            continue;
        }
        Entry& entry = entries[index];
        const bool untouched = same && entry.write_marks == image.write_marks &&
                               entry.upload_count == image.upload_count &&
                               entry.gpu_write_frame == image.gpu_write_frame;
        if (same && !untouched && entry.differed_frame != 0) {
            ++marked_later;
        }
        if (untouched && entry.differed_frame != 0 && frame_tick < entry.differed_frame + Confirm) {
            // Waiting to see whether a late mark explains the difference.
            image.verify_queued = true;
            verify_queue.push_back(index);
            continue;
        }
        const u64 size = image.guest_size_bytes;
        bytes.resize(size);
        if (sparse) {
            gpu_memory->ReadBlockUnsafe(image.gpu_addr, bytes.data(), size);
            ++by_gpu_address;
        } else {
            device_memory.ReadBlockUnsafe(image.cpu_addr, bytes.data(), size);
        }
        const size_t pieces = static_cast<size_t>((size + Piece - 1) / Piece);
        now_hashes.resize(pieces);
        for (size_t n = 0; n < pieces; ++n) {
            const u64 begin = n * Piece;
            now_hashes[n] = Common::CityHash64(reinterpret_cast<const char*>(bytes.data()) + begin,
                                               static_cast<size_t>((std::min)(Piece, size - begin)));
        }
        spent += size;
        ++checked;
        checked_bytes += size;
        if (untouched && entry.differed_frame != 0) {
            // Still unmarked 120 frames after its guest bytes changed.
            ++changed;
            never_uploaded += image.upload_count == 0 ? 1 : 0;
            ++classes[{static_cast<u32>(image.info.format), image.info.size.width,
                       image.info.size.height, static_cast<u32>(image.info.resources.layers)}];
            if (named < 8) {
                ++named;
                LOG_INFO(HW_GPU,
                         "Clean image whose guest bytes changed without a mark: {:#x}+{:#x} "
                         "device {:#x} format {} {}x{}x{} layers {} levels {} flags {:#x}; {} of "
                         "{} 4 KiB pieces differ, bytes {:#x}..{:#x} of the image; uploaded {} "
                         "frames ago ({} uploads), hashed the same {} frames before the change "
                         "was seen, seen {} frames ago; pages tracked {}, uploads by layer {}, "
                         "sparse layers {}, sparse (read by GPU address) {}, {} aliases, {} "
                         "overlaps",
                         image.gpu_addr, size, image.cpu_addr,
                         static_cast<u32>(image.info.format), image.info.size.width,
                         image.info.size.height, image.info.size.depth,
                         image.info.resources.layers, image.info.resources.levels,
                         static_cast<u32>(image.flags), entry.pieces_differ, pieces,
                         u64{entry.first_piece} * Piece, (u64{entry.last_piece} + 1) * Piece,
                         frame_tick - (std::min)(frame_tick, image.upload_frame),
                         image.upload_count, entry.differed_frame - entry.hashed_frame,
                         frame_tick - entry.differed_frame,
                         True(image.flags & ImageFlagBits::Tracked) ? "yes" : "NO",
                         UploadsByLayer(image) ? "yes" : "no",
                         True(image.flags & ImageFlagBits::SparseLayers) ? "yes" : "no",
                         sparse ? "yes" : "no", image.aliased_images.size(),
                         image.overlapping_images.size());
                Common::Nx2OurWrites::Record writer;
                if (Common::Nx2OurWrites::Find(image.cpu_addr + u64{entry.first_piece} * Piece,
                                               (u64{entry.last_piece} - entry.first_piece + 1) *
                                                   Piece,
                                               writer)) {
                    LOG_INFO(HW_GPU,
                             "  changed range last written by: {}, device {:#x}+{:#x}, image "
                             "format {} {}x{} at {:#x}, its last GPU write {} frames before the "
                             "write, pass {}, {} frames before the change was seen",
                             writer.tag.kind != nullptr ? writer.tag.kind
                                                        : "a writer with no tag (inline to "
                                                          "memory, query result or other)",
                             writer.addr, writer.size, writer.tag.format, writer.tag.width,
                             writer.tag.height, writer.tag.gpu_addr,
                             writer.frame - (std::min)(writer.frame, writer.tag.gpu_write_frame),
                             writer.tag.pass[0] != 0 ? writer.tag.pass : "none",
                             static_cast<s64>(entry.differed_frame) -
                                 static_cast<s64>(writer.frame));
                } else {
                    const u64 oldest = Common::Nx2OurWrites::OldestFrame();
                    LOG_INFO(HW_GPU,
                             "  no write of ours in the last 32,768 covers the changed range "
                             "(guest or unknown writer); the ring goes back {} frames, the "
                             "image was last hashed the same {} frames ago",
                             oldest == 0 ? 0 : frame_tick - (std::min)(frame_tick, oldest),
                             frame_tick - entry.hashed_frame);
                }
            }
            entry.differed_frame = 0;
        } else if (untouched && entry.hashes.size() == pieces) {
            ++compared;
            u32 differ = 0, first = 0, last = 0;
            for (size_t n = 0; n < pieces; ++n) {
                if (entry.hashes[n] != now_hashes[n]) {
                    if (differ++ == 0) {
                        first = static_cast<u32>(n);
                    }
                    last = static_cast<u32>(n);
                }
            }
            if (differ != 0) {
                entry.differed_frame = frame_tick;
                entry.first_piece = first;
                entry.last_piece = last;
                entry.pieces_differ = differ;
                // Keep the hashes of before; its turn comes again after the wait.
                image.verify_queued = true;
                verify_queue.push_back(index);
                continue;
            }
        } else {
            entry.differed_frame = 0;
        }
        entry.gpu_addr = image.gpu_addr;
        entry.cpu_addr = image.cpu_addr;
        entry.serial = image.verify_serial;
        entry.size = size;
        entry.format = static_cast<u32>(image.info.format);
        entry.write_marks = image.write_marks;
        entry.upload_count = image.upload_count;
        entry.gpu_write_frame = image.gpu_write_frame;
        entry.hashed_frame = frame_tick;
        entry.hashes.swap(now_hashes);
    }
    if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
        LOG_INFO(HW_GPU,
                 "Clean images whose guest bytes changed without a mark: {} (must be 0); "
                 "checked {} images, {} MiB in 10 s; a difference explained by a later mark or "
                 "upload {}; not checkable {}; {} waiting, {} remembered; {} of the checked were "
                 "compared with an earlier hash, {} read by GPU address (sparse)",
                 changed, checked, checked_bytes >> 20, marked_later, skipped,
                 verify_queue.size(), entries.size(), compared, by_gpu_address);
        {
            std::vector<std::pair<std::array<u32, 5>, std::array<u64, 2>>> skips(
                skip_classes.begin(), skip_classes.end());
            std::ranges::sort(skips, [](const auto& left, const auto& right) {
                return left.second[1] > right.second[1];
            });
            for (size_t n = 0; n < skips.size() && n < 8; ++n) {
                const auto& key = skips[n].first;
                LOG_INFO(HW_GPU,
                         "Not checkable class {} of {}: format {} {}x{} layers {}: {}: {} times, "
                         "{} MiB",
                         n + 1, skips.size(), key[1], key[2], key[3], key[4],
                         reasons[(std::min<size_t>)(key[0], reasons.size() - 1)],
                         skips[n].second[0], skips[n].second[1] >> 20);
            }
            LOG_INFO(HW_GPU,
                     "Unmarked guest writes of ours in 10 s: {} ({} MiB); over pages of a clean "
                     "cached image that is not their source: {} ({} MiB); of the changed images "
                     "{} were never uploaded from guest memory (their contents came another way)",
                     our_writes, our_write_bytes >> 20, our_over_clean,
                     our_over_clean_bytes >> 20, never_uploaded);
            never_uploaded = 0;
            our_writes = our_write_bytes = our_over_clean = our_over_clean_bytes = 0;
            skip_classes.clear();
            compared = by_gpu_address = 0;
        }
        std::vector<std::pair<Key, u64>> order(classes.begin(), classes.end());
        std::ranges::sort(order, [](const auto& left, const auto& right) {
            return left.second > right.second;
        });
        for (size_t n = 0; n < order.size() && n < 8; ++n) {
            const Key& key = order[n].first;
            LOG_INFO(HW_GPU, "Changed without a mark, class {} of {}: format {} {}x{} layers {}: {}",
                     n + 1, order.size(), key[0], key[1], key[2], key[3], order[n].second);
        }
        classes.clear();
        checked = checked_bytes = changed = marked_later = skipped = named = 0;
        next_log = now + std::chrono::seconds{10};
    }
}

template <class P>
void TextureCache<P>::GaugeGuestBytes(ImageId image_id, bool tick) {
    // In the state: drawn by the GPU once (itself, or an image of the same shape deleted at its
    // address), then given guest bytes by an upload, and not drawn again. Out of it at its next
    // GPU write or its deletion.
    struct Entry {
        GPUVAddr gpu_addr{};
        u64 created_frame{};
        u64 since{};
        u64 last_read{};
    };
    static std::unordered_map<u32, Entry> entries;
    static u64 entered{}, left_drawn{}, left_deleted{}, window_begin{};
    static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    const auto in_state = [&](const ImageBase& image) {
        return (image.upload_frame > image.gpu_write_frame && image.gpu_write_frame != 0) ||
               image.remade_after_draw;
    };
    if (!tick) {
        const ImageBase& image = slot_images[image_id];
        Entry& entry = entries[image_id.index];
        if (entry.gpu_addr != image.gpu_addr || entry.created_frame != image.created_frame ||
            entry.since == 0) {
            entry = Entry{image.gpu_addr, image.created_frame, (std::max)(frame_tick, u64{1}), 0};
            ++entered;
            static constexpr std::array marks{
                "no write recorded",        "a write only in shared end pages",
                "a write in its own pages", "a write covering it",
                "a GPU map change"};
            const bool remade = image.remade_after_draw;
            LOG_INFO(HW_GPU,
                     "Guest bytes gauge, enters: {:#x}+{:#x} device {:#x} format {} {}x{} layers "
                     "{} levels {} flags {:#x}, {} aliases, {} bad overlaps; {}",
                     image.gpu_addr, image.guest_size_bytes, image.cpu_addr,
                     static_cast<u32>(image.info.format), image.info.size.width,
                     image.info.size.height, image.info.resources.layers,
                     image.info.resources.levels, static_cast<u32>(image.flags),
                     image.aliased_images.size(), image.overlapping_images.size(),
                     remade
                         ? fmt::format("made {} frames ago where a GPU-drawn image of this shape "
                                       "was deleted {} frames ago (reason {}, pass {}, its bytes "
                                       "{}), that image's last GPU write {} frames ago; uploads "
                                       "since made {}",
                                       frame_tick - (std::min)(frame_tick, image.created_frame),
                                       frame_tick - (std::min)(frame_tick,
                                                               image.remade_delete_frame),
                                       image.remade_reason != nullptr ? image.remade_reason : "?",
                                       image.remade_pass[0] != 0 ? image.remade_pass : "none",
                                       image.remade_downloaded ? "written to guest memory"
                                                               : "dropped or already in guest "
                                                                 "memory",
                                       frame_tick - (std::min)(frame_tick,
                                                               image.remade_prior_write),
                                       image.upload_count)
                         : fmt::format("uploaded {} frames ago after a CPU mark by {} ({}), its "
                                       "last GPU write {} frames ago by {}",
                                       frame_tick - (std::min)(frame_tick, image.upload_frame),
                                       image.mark_origin != nullptr ? image.mark_origin : "?",
                                       marks[(std::min<size_t>)(image.upload_mark_kind, 4)],
                                       frame_tick - (std::min)(frame_tick, image.gpu_write_frame),
                                       image.last_gpu_write_origin != nullptr
                                           ? image.last_gpu_write_origin
                                           : "not recorded"));
        }
        entry.last_read = frame_tick;
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now < next_log) {
        return;
    }
    using Key = std::array<u32, 4>;
    std::map<Key, std::array<u64, 2>> classes;
    u64 read = 0, longest = 0;
    for (auto it = entries.begin(); it != entries.end();) {
        const ImageId id{it->first};
        const bool alive = slot_images.contains(id) &&
                           slot_images[id].gpu_addr == it->second.gpu_addr &&
                           slot_images[id].created_frame == it->second.created_frame &&
                           True(slot_images[id].flags & ImageFlagBits::Registered);
        if (!alive || !in_state(slot_images[id])) {
            ++(alive ? left_drawn : left_deleted);
            it = entries.erase(it);
            continue;
        }
        const ImageBase& image = slot_images[id];
        const bool read_now = it->second.last_read >= window_begin;
        read += read_now ? 1 : 0;
        longest = (std::max)(longest, frame_tick - it->second.since);
        auto& entry = classes[{static_cast<u32>(image.info.format), image.info.size.width,
                               image.info.size.height,
                               static_cast<u32>(image.info.resources.levels)}];
        ++entry[0];
        entry[1] += read_now ? 1 : 0;
        ++it;
    }
    LOG_INFO(HW_GPU,
             "Once GPU-drawn images being read while holding guest bytes: {} now; read in this "
             "window {}; longest in this state {} frames; in 10 s: entered {}, left by a new GPU "
             "write {}, left by deletion {}",
             entries.size(), read, longest, entered, left_drawn, left_deleted);
    std::vector<std::pair<Key, std::array<u64, 2>>> order(classes.begin(), classes.end());
    std::ranges::sort(order, [](const auto& left, const auto& right) {
        return left.second[0] > right.second[0];
    });
    for (size_t n = 0; n < order.size() && n < 8; ++n) {
        const Key& key = order[n].first;
        LOG_INFO(HW_GPU,
                 "Guest bytes gauge class {} of {}: format {} {}x{} levels {}: {} now, {} read "
                 "in this window",
                 n + 1, order.size(), key[0], key[1], key[2], key[3], order[n].second[0],
                 order[n].second[1]);
    }
    entered = left_drawn = left_deleted = 0;
    window_begin = frame_tick;
    next_log = now + std::chrono::seconds{10};
}

template <class P>
u32 TextureCache<P>::MarkContentFormat() {
    static const u32 format = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_MARK_CONTENT_FORMAT");
        const u32 number =
            value != nullptr ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : ~u32{0};
        LOG_INFO(HW_GPU, "CPU write content class on GPU-drawn images: {} "
                         "(DUFOLIUM_TEST_MARK_CONTENT_FORMAT)",
                 value != nullptr ? fmt::format("format {}", number)
                                  : std::string{"off (default)"});
        return number;
    }();
    return format;
}

template <class P>
void TextureCache<P>::MarkContent(ImageId image_id, DAddr write_addr, size_t write_size,
                                  const char* origin) {
    // The written bytes, by whole 4 KiB device page inside both the write and the image:
    // one repeated 32-bit value / the same as a page of guest memory under a GPU-drawn image of
    // this format that no CPU write has marked (its drawn contents were never written there, so
    // a guest copy from it carries what was there before the draw) / other.
    constexpr u64 Piece = 4096;
    static std::array<u64, 4> pieces{}; // repeated, copy of a drawn image's guest bytes, other, marks
    static u64 from_written_back{}; // of the copies: the source's drawing was in guest memory
    static u64 named{};
    static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    static std::vector<u8> bytes;
    static std::unordered_map<u64, std::pair<u32, u64>> sources; // hash -> image, device address
    const ImageBase& image = slot_images[image_id];
    const u64 begin = ((std::max<u64>)(write_addr, image.cpu_addr) + Piece - 1) & ~(Piece - 1);
    const u64 end = (std::min<u64>)(write_addr + write_size, image.cpu_addr_end) & ~(Piece - 1);
    ++pieces[3];
    if (begin < end && end - begin <= 64_MiB) {
        // Guest bytes under the other GPU-drawn images of the format, as they are now.
        sources.clear();
        for (const auto [other_id, other] : slot_images) {
            if (other_id == image_id || other->info.format != image.info.format ||
                False(other->flags & ImageFlagBits::Registered) || other->gpu_write_frame == 0 ||
                False(other->flags & ImageFlagBits::GpuModified) ||
                True(other->flags & (ImageFlagBits::CpuModified | ImageFlagBits::Sparse |
                                     ImageFlagBits::SparseTiles | ImageFlagBits::Unbacked |
                                     ImageFlagBits::Remapped)) ||
                other->guest_size_bytes > 16_MiB) {
                continue;
            }
            const u64 other_begin = (other->cpu_addr + Piece - 1) & ~(Piece - 1);
            const u64 other_end = other->cpu_addr_end & ~(Piece - 1);
            if (other_begin >= other_end) {
                continue;
            }
            bytes.resize(other_end - other_begin);
            device_memory.ReadBlockUnsafe(other_begin, bytes.data(), bytes.size());
            for (u64 offset = 0; offset < bytes.size(); offset += Piece) {
                if (other_begin + offset >= write_addr &&
                    other_begin + offset < write_addr + write_size) {
                    continue; // the written bytes themselves, seen through an alias
                }
                sources.try_emplace(
                    Common::CityHash64(reinterpret_cast<const char*>(bytes.data()) + offset, Piece),
                    other_id.index, other_begin + offset);
            }
        }
        bytes.resize(end - begin);
        device_memory.ReadBlockUnsafe(begin, bytes.data(), bytes.size());
        std::array<u64, 3> here{};
        u32 first_value = 0;
        u32 source_image = 0;
        u64 source_addr = 0, source_at = 0;
        for (u64 offset = 0; offset < bytes.size(); offset += Piece) {
            const u8* const piece = bytes.data() + offset;
            u32 value;
            std::memcpy(&value, piece, sizeof(value));
            bool repeated = true;
            for (u64 n = 4; n < Piece && repeated; n += 4) {
                repeated = std::memcmp(piece + n, &value, 4) == 0;
            }
            if (repeated) {
                if (here[0]++ == 0) {
                    first_value = value;
                }
                continue;
            }
            const auto it =
                sources.find(Common::CityHash64(reinterpret_cast<const char*>(piece), Piece));
            if (it != sources.end()) {
                const ImageBase& from = slot_images[ImageId{it->second.first}];
                from_written_back += from.written_back_frame != 0 &&
                                             from.written_back_frame >= from.gpu_write_frame
                                         ? 1
                                         : 0;
                if (here[1]++ == 0) {
                    source_image = it->second.first;
                    source_addr = it->second.second;
                    source_at = begin + offset;
                }
            } else {
                ++here[2];
            }
        }
        pieces[0] += here[0];
        pieces[1] += here[1];
        pieces[2] += here[2];
        if (named < 16) {
            ++named;
            std::string source;
            if (here[1] != 0) {
                const ImageBase& other = slot_images[ImageId{source_image}];
                source = fmt::format(
                    "; first copy: device {:#x} holds the guest bytes at device {:#x} (offset "
                    "{:#x} into the image at {:#x} device {:#x}, {}x{} levels {}, drawn {} frames "
                    "ago, its drawn contents never written to guest memory)",
                    source_at, source_addr, source_addr - other.cpu_addr, other.gpu_addr,
                    other.cpu_addr, other.info.size.width, other.info.size.height,
                    other.info.resources.levels,
                    frame_tick - (std::min)(frame_tick, other.gpu_write_frame));
            }
            LOG_INFO(HW_GPU,
                     "CPU write content on a GPU-drawn image: {:#x} device {:#x}+{:#x} {}x{} "
                     "levels {}, drawn {} frames ago, write device {:#x}+{:#x} by {}; pages: "
                     "one repeated value {} (first {:#010x}), same as guest bytes under another "
                     "GPU-drawn image {}, other {}{}",
                     image.gpu_addr, image.cpu_addr, image.guest_size_bytes,
                     image.info.size.width, image.info.size.height, image.info.resources.levels,
                     frame_tick - (std::min)(frame_tick, image.gpu_write_frame), write_addr,
                     write_size, origin != nullptr ? origin : "?", here[0], first_value, here[1],
                     here[2], source);
        }
    }
    if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
        LOG_INFO(HW_GPU,
                 "CPU write content on GPU-drawn images of the format in 10 s: {} marks; pages "
                 "with one repeated value {}, same as guest bytes under another GPU-drawn image "
                 "{} ({} of them from a source whose drawing had been written back, the rest "
                 "read before it was), other {}",
                 pieces[3], pieces[0], pieces[1], from_written_back, pieces[2]);
        from_written_back = 0;
        pieces = {};
        named = 0;
        next_log = now + std::chrono::seconds{10};
    }
}

template <class P>
bool TextureCache<P>::AliasSafeCopy() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_ALIAS_SAFE_COPY");
        const bool off = value != nullptr && value[0] == '0';
        LOG_INFO(HW_GPU,
                 "Alias sync leaves out copies from images a CPU write has marked: {} "
                 "(DUFOLIUM_TEST_ALIAS_SAFE_COPY)",
                 off                ? "off (DUFOLIUM_TEST_ALIAS_SAFE_COPY=0)"
                 : value != nullptr ? "on"
                                    : "on (default)");
        return !off;
    }();
    return on;
}

template <class P>
void TextureCache<P>::NoteAliasCopy(const ImageBase& image, const ImageBase& source,
                                    bool left_out) {
    // The alias sync copies from every alias with a newer tick. One a CPU write has marked
    // still holds what the GPU drew before the write: its copy puts the old picture over the
    // destination, also over a fresh upload of the written bytes.
    using Key = std::array<u32, 7>;
    static std::map<Key, u64> classes;
    static u64 marked{}, uploaded_since{}, over_upload{}, skipped{}, named{};
    static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    const bool pending = True(source.flags & ImageFlagBits::CpuModified);
    const bool same_prepare = image.upload_frame == frame_tick && image.upload_frame != 0;
    ++(pending ? marked : uploaded_since);
    over_upload += pending && same_prepare ? 1 : 0;
    skipped += left_out ? 1 : 0;
    if (pending) {
        ++classes[{static_cast<u32>(image.info.format), image.info.size.width,
                   image.info.size.height, static_cast<u32>(image.info.resources.levels),
                   static_cast<u32>(source.info.format), source.info.size.width,
                   source.info.size.height}];
        if (named < 8) {
            ++named;
            LOG_INFO(HW_GPU,
                     "Alias copy from a CPU-marked source{}: into {:#x}+{:#x} format {} {}x{} "
                     "levels {} tick {} (uploaded from guest memory this frame: {}); source "
                     "{:#x}+{:#x} format {} {}x{} levels {} tick {}, last GPU write {} frames "
                     "ago, CPU mark {} frames ago by {}",
                     left_out ? " (left out)" : "", image.gpu_addr, image.guest_size_bytes,
                     static_cast<u32>(image.info.format), image.info.size.width,
                     image.info.size.height, image.info.resources.levels,
                     image.modification_tick, same_prepare ? "yes" : "no", source.gpu_addr,
                     source.guest_size_bytes, static_cast<u32>(source.info.format),
                     source.info.size.width, source.info.size.height,
                     source.info.resources.levels, source.modification_tick,
                     frame_tick - (std::min)(frame_tick, source.gpu_write_frame),
                     frame_tick - (std::min)(frame_tick, source.cpu_mark_frame),
                     source.mark_origin != nullptr ? source.mark_origin : "?");
        }
    }
    if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
        LOG_INFO(HW_GPU,
                 "Alias copies from a CPU-marked source in 10 s: {} (must be 0), {} of them "
                 "over a destination uploaded from guest memory that frame, {} left out by the "
                 "test; from a source marked and uploaded again since its last GPU write: {}",
                 marked, over_upload, skipped, uploaded_since);
        std::vector<std::pair<Key, u64>> order(classes.begin(), classes.end());
        std::ranges::sort(order, [](const auto& left, const auto& right) {
            return left.second > right.second;
        });
        for (size_t n = 0; n < order.size() && n < 8; ++n) {
            const Key& key = order[n].first;
            LOG_INFO(HW_GPU,
                     "Marked alias copy class {} of {}: into format {} {}x{} levels {}, from "
                     "format {} {}x{}: {}",
                     n + 1, order.size(), key[0], key[1], key[2], key[3], key[4], key[5], key[6],
                     order[n].second);
        }
        classes.clear();
        marked = uploaded_since = over_upload = skipped = named = 0;
        next_log = now + std::chrono::seconds{10};
    }
}

template <class P>
u32 TextureCache<P>::SettledWriteBack() {
    // 0: off. ~0: every colour image. ~0 - 1: format 0 only. Else: that format only.
    static const u32 mode = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_SETTLED_WRITE_BACK");
        const bool off = value != nullptr && value[0] == '0';
        const char* const only = std::getenv("DUFOLIUM_TEST_SETTLED_WRITE_BACK_FORMAT");
        const u32 format =
            only != nullptr ? static_cast<u32>(std::strtoul(only, nullptr, 10)) : ~u32{0};
        LOG_INFO(HW_GPU,
                 "Settled GPU-written images up to 1 MiB are written to guest memory: {} "
                 "(DUFOLIUM_TEST_SETTLED_WRITE_BACK, _FORMAT)",
                 off               ? std::string{"off (DUFOLIUM_TEST_SETTLED_WRITE_BACK=0)"}
                 : only != nullptr ? fmt::format("on, format {} only", format)
                 : value != nullptr ? std::string{"on, every colour format"}
                                    : std::string{"on (default), every colour format"});
        return off ? 0 : (only != nullptr && format == 0 ? ~u32{0} - 1 : format);
    }();
    return mode;
}

template <class P>
bool TextureCache<P>::SettledLog() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_SETTLED_WRITE_BACK_LOG");
        return (value != nullptr && value[0] == '1') || LostLog() || SettledCount();
    }();
    return on;
}

template <class P>
u64 TextureCache<P>::SettleRangeHash(DAddr addr, u64 size) {
    static std::vector<u8> bytes;
    bytes.resize(size);
    device_memory.ReadBlockUnsafe(addr, bytes.data(), bytes.size());
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return hash != 0 ? hash : 1;
}

template <class P>
u64 TextureCache<P>::SettleGuestHash(const ImageBase& image) {
    return SettleRangeHash(image.cpu_addr, image.guest_size_bytes);
}

template <class P>
void TextureCache<P>::SettleOwnWrite(DAddr addr, u64 size, bool before) {
    for (SettleFlying& entry : settle_flying) {
        if (&entry == settle_landing || entry.foreign || entry.cpu_addr >= addr + size ||
            addr >= entry.cpu_addr + entry.guest_bytes) {
            continue;
        }
        const u64 hash = SettleRangeHash(entry.cpu_addr, entry.guest_bytes);
        if (before) {
            entry.foreign = hash != entry.guest_hash;
        } else {
            settle_own_changes += hash != entry.guest_hash ? 1 : 0;
            entry.guest_hash = hash;
        }
    }
}

template <class P>
bool TextureCache<P>::SettlePendingOverlaps(DAddr addr, u64 size) const {
    for (const auto& [begin, length] : settle_pending) {
        if (begin < addr + size && addr < begin + length) {
            return true;
        }
    }
    return false;
}

template <class P>
void TextureCache<P>::NoteSettleHit(ImageId image_id, const ImageBase& image, DAddr addr,
                                    size_t size, const char* origin) {
    if (settle_hit_lines >= 16) {
        return;
    }
    ++settle_hit_lines;
    const DAddr begin = (std::max)(addr, image.cpu_addr);
    const DAddr end = (std::min)(addr + size, image.cpu_addr_end);
    const u64 length = image.cpu_addr_end - image.cpu_addr;
    const char* bytes_now = "not hashed at the landing";
    if (const auto it = settle_landed_hash.find(image_id.index);
        it != settle_landed_hash.end() && it->second[0] == image.created_frame) {
        bytes_now = SettleGuestHash(image) == it->second[1]
                        ? "the same as right after the landing"
                        : "changed since the landing";
    }
    const u32 serial = ++settle_hit_serial;
    LOG_INFO(HW_GPU,
             "Settled write-back, CPU write mark after a landing #{}: format {} {}x{} levels {} "
             "alias {}, {} KiB at device {:#x}; mark by {} {} frames after the landing; write "
             "{:#x}+{:#x} ({}) covers {} of its {} bytes; its guest bytes now are {}; it was {}",
             serial, static_cast<u32>(image.info.format), image.info.size.width,
             image.info.size.height, image.info.resources.levels,
             image.aliased_images.empty() ? "no" : "yes", image.guest_size_bytes >> 10,
             image.cpu_addr, origin != nullptr ? origin : "unknown",
             frame_tick - image.written_back_frame, addr, size,
             (addr & 0xfff) == 0 && (size & 0xfff) == 0 ? "whole 4 KiB pages" : "not page-sized",
             end > begin ? end - begin : 0, length, bytes_now,
             True(image.flags & ImageFlagBits::CpuModified) ? "already CPU-marked"
                                                            : "not CPU-marked before");
    settle_hits.push_back(SettleHit{image_id.index, serial, image.upload_count,
                                    image.created_frame, frame_tick, image.gpu_write_frame});
}

template <class P>
void TextureCache<P>::FollowSettleHits() {
    if (settle_hits.empty()) [[likely]] {
        return;
    }
    std::erase_if(settle_hits, [this](const SettleHit& hit) {
        if (frame_tick < hit.mark_frame + 60) {
            return false;
        }
        const ImageId image_id{hit.index};
        if (!slot_images.contains(image_id) ||
            slot_images[image_id].created_frame != hit.created_frame) {
            LOG_INFO(HW_GPU,
                     "Settled write-back, CPU write mark after a landing #{}, 60 frames on: the "
                     "image was deleted",
                     hit.serial);
            return true;
        }
        const ImageBase& image = slot_images[image_id];
        const bool drawn = image.gpu_write_frame != hit.gpu_write_frame;
        const u32 uploads = image.upload_count - hit.upload_count;
        LOG_INFO(HW_GPU,
                 "Settled write-back, CPU write mark after a landing #{}, 60 frames on: still "
                 "alive; uploads from guest memory since the mark {} (last {} frames after it); "
                 "drawn again {}; read from guest memory before its next draw {}",
                 hit.serial, uploads,
                 uploads != 0 ? image.upload_frame - (std::min)(image.upload_frame, hit.mark_frame)
                              : 0,
                 drawn ? fmt::format("yes, last {} frames after the mark",
                                     image.gpu_write_frame -
                                         (std::min)(image.gpu_write_frame, hit.mark_frame))
                       : std::string{"no"},
                 uploads == 0 ? "no"
                 : !drawn || image.upload_frame <= image.gpu_write_frame
                     ? "yes"
                     : "not known (its last upload came after a draw)");
        return true;
    });
}

template <class P>
void TextureCache<P>::QueueSettle(ImageId image_id) noexcept {
    const u32 mode = SettledWriteBack();
    if (mode == 0 && !SettledCount()) [[likely]] {
        return;
    }
    ImageBase& image = slot_images[image_id];
    if (!image.settle_queued && (image.guest_size_bytes <= 1_MiB || mode == 0) &&
        (mode == 0 || mode == ~u32{0} || mode == static_cast<u32>(image.info.format) ||
         (mode == ~u32{0} - 1 && static_cast<u32>(image.info.format) == 0))) {
        image.settle_queued = true;
        image.settle_since = frame_tick;
        settle_queue.push_back(image_id.index);
    }
}

template <class P>
bool TextureCache<P>::SettledCount() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_SETTLED_WRITE_BACK_COUNT");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU,
                 "Count of what a settled write-back would take: {} "
                 "(DUFOLIUM_TEST_SETTLED_WRITE_BACK_COUNT)",
                 enabled ? "on (log only, nothing is written)" : "off (default)");
        return enabled;
    }();
    return on;
}

template <class P>
void TextureCache<P>::SettledWriteBackTick() {
    if constexpr (requires { runtime.CurrentTick(); }) {
    // A drawn image's contents live only in its host image; guest memory under it keeps what
    // was there before the draw, and every fallback (an upload after a partial CPU write, a
    // drop, a new image over its pages, a guest CPU copy of the memory) reads that. Here an
    // image left alone for SettleFrames is written to guest memory, as the console's GPU would
    // have done at the draw. The copy is recorded now into a staging buffer and lands in guest
    // memory on a later frame, once the GPU has run it: the frame never waits for the GPU.
    constexpr u64 SettleFrames = 4;
    constexpr u64 FrameBudget = 2_MiB;
    constexpr size_t FrameImages = 24;
    constexpr u64 GiveUpFrames = 600;
    static constexpr std::array reasons{"deleted",          "CPU write mark pending",
                                        "not downloadable", "range moved",
                                        "drawn again",      "already written back",
                                        "GPU never finished"};
    const bool writes = SettledWriteBack() != 0;
    // The general shape takes colour images only; one format asked for by number is taken as is.
    const bool any_format = !writes || SettledWriteBack() == ~u32{0};
    using ShapeKey = std::array<u32, 5>;
    static std::map<ShapeKey, std::array<u64, 2>> shape_classes;
    static std::array<u64, 2> shape_images{}, shape_bytes{}; // no alias, has an alias
    static u64 shape_depth{};
    u64 never_settling = 0, longest_wait = 0; // waiting now, drawn again every few frames
    constexpr u64 FlightBudget = 16_MiB; // staging held by copies the GPU has not run yet
    using Flying = SettleFlying;
    auto& flying = settle_flying;
    static u64 waiting_flight{}, over_cap_images{}, over_cap_bytes{};
    static u64 waiting_pending{};
    static std::array<u64, 7> skipped{};  // before the copy is recorded
    static std::array<u64, 7> dropped{};  // at landing
    static u64 recorded{}, landed{}, bytes{}, nanos{}, frames_with{}, waiting_budget{};
    static u64 flight_frames{}, longest_flight{};
    static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    constexpr ImageFlagBits Unfit =
        ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels | ImageFlagBits::Sparse |
        ImageFlagBits::SparseTiles | ImageFlagBits::SparseLayers |
        ImageFlagBits::UnwrittenSparse | ImageFlagBits::Remapped | ImageFlagBits::Rescaled |
        ImageFlagBits::IsDecoding;
    const bool log = SettledLog();
    const auto begin = log ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};
    bool worked = false;
    settle_pending.clear();
    if (writes && settle_pending_source && (!flying.empty() || !settle_queue.empty())) {
        settle_pending_source(
            [this](DAddr addr, size_t size) { settle_pending.emplace_back(addr, size); });
    }
    // Land the copies the GPU has finished, oldest first.
    while (!flying.empty()) {
        Flying& entry = flying.front();
        const bool done = runtime.IsFree(entry.tick);
        if (!done && frame_tick < entry.frame + GiveUpFrames) {
            break;
        }
        worked = true;
        u32 reason = 7;
        if (!done) {
            reason = 6;
        } else if (!slot_images.contains(entry.image_id)) {
            reason = 0;
        } else {
            Image& image = slot_images[entry.image_id];
            reason = image.gpu_addr != entry.gpu_addr ||
                             image.created_frame != entry.created_frame ||
                             False(image.flags & ImageFlagBits::Registered)
                         ? 0
                     : True(image.flags & ImageFlagBits::CpuModified) ||
                               image.cpu_mark_frame >= entry.frame
                         ? 1
                     : image.gpu_write_frame != entry.gpu_write_frame ? 4
                     : True(image.flags & Unfit)                      ? 2
                     : ImageCpuAddress(image.gpu_addr, image.guest_size_bytes) != image.cpu_addr
                         ? 3
                         : 7;
            if (reason == 7) {
                // The guest bytes must still be the ones the copy was recorded over, give or
                // take this cache's own downloads: a write by anyone else (its mark may come
                // later, or never) is newer than the drawing and stays.
                const bool pending = SettlePendingOverlaps(entry.cpu_addr, entry.guest_bytes);
                if (pending || entry.foreign || SettleGuestHash(image) != entry.guest_hash) {
                    reason = 5;
                    if (log && settle_hit_lines < 16) {
                        ++settle_hit_lines;
                        LOG_INFO(HW_GPU,
                                 "Settled write-back dropped at landing, guest bytes changed in "
                                 "flight ({}): format {} {}x{} levels {} alias {}, {} KiB at "
                                 "device {:#x}, recorded at frame {}, landing at frame {}",
                                 pending ? "a collected CPU write not applied yet"
                                         : "no CPU write mark",
                                 static_cast<u32>(image.info.format), image.info.size.width,
                                 image.info.size.height, image.info.resources.levels,
                                 image.aliased_images.empty() ? "no" : "yes",
                                 image.guest_size_bytes >> 10, image.cpu_addr, entry.frame,
                                 frame_tick);
                    }
                }
            }
            if (reason == 7) {
                settle_landing = &entry;
                Common::Nx2OurWrites::Scope writer{WriterTag("settled write-back", image)};
                SwizzleOwnedPages(image, [&] {
                    SwizzleImage(*gpu_memory, image.gpu_addr, image.info, entry.copies,
                                 entry.map.mapped_span, swizzle_data_buffer);
                });
                settle_landing = nullptr;
                image.written_back_frame = frame_tick;
                if (log) {
                    if (settle_landed_hash.size() > 65536) {
                        settle_landed_hash.clear();
                    }
                    settle_landed_hash[entry.image_id.index] = {image.created_frame,
                                                                SettleGuestHash(image)};
                }
                ++landed;
                bytes += image.guest_size_bytes;
                flight_frames += frame_tick - entry.frame;
                longest_flight = (std::max)(longest_flight, frame_tick - entry.frame);
            }
        }
        if (reason != 7) {
            ++dropped[reason];
        }
        settle_flying_bytes -= (std::min)(settle_flying_bytes, entry.bytes);
        runtime.FreeDeferredStagingBuffer(entry.map);
        flying.pop_front();
    }
    // Record the copies of the images that have settled.
    u64 spent = 0;
    size_t taken = 0;
    size_t turns = settle_queue.size();
    while (turns-- != 0) {
        const u32 index = settle_queue.front();
        settle_queue.pop_front();
        const ImageId image_id{index};
        if (!slot_images.contains(image_id)) {
            ++skipped[0];
            continue;
        }
        Image& image = slot_images[image_id];
        if (False(image.flags & ImageFlagBits::Registered) || !image.settle_queued) {
            image.settle_queued = false;
            ++skipped[0];
            continue;
        }
        if (frame_tick < image.gpu_write_frame + SettleFrames) {
            settle_queue.push_back(index); // still being drawn
            const u64 wait = frame_tick - (std::min)(frame_tick, image.settle_since);
            never_settling += wait >= 120 ? 1 : 0;
            longest_wait = (std::max)(longest_wait, wait);
            continue;
        }
        if (!writes && image.guest_size_bytes > 1_MiB) {
            // Count mode only: what the 1 MiB cap leaves out.
            image.settle_queued = false;
            if (True(image.flags & ImageFlagBits::GpuModified) &&
                False(image.flags & (ImageFlagBits::CpuModified | Unfit)) &&
                image.info.num_samples == 1 &&
                VideoCore::Surface::GetFormatType(image.info.format) ==
                    VideoCore::Surface::SurfaceType::ColorTexture &&
                !(image.written_back_frame >= image.gpu_write_frame &&
                  image.written_back_frame != 0)) {
                image.written_back_frame = frame_tick;
                ++over_cap_images;
                over_cap_bytes += image.guest_size_bytes;
                auto& shape =
                    shape_classes[{static_cast<u32>(image.info.format), image.info.size.width,
                                   image.info.size.height,
                                   static_cast<u32>(image.info.resources.levels),
                                   image.aliased_images.empty() ? 2U : 3U}];
                ++shape[0];
                shape[1] += image.guest_size_bytes;
            }
            continue;
        }
        if (writes && (taken >= FrameImages || spent + image.guest_size_bytes > FrameBudget)) {
            settle_queue.push_back(index);
            ++waiting_budget;
            continue;
        }
        if (writes && settle_flying_bytes + image.unswizzled_size_bytes > FlightBudget) {
            settle_queue.push_back(index);
            ++waiting_flight;
            continue;
        }
        if (writes && SettlePendingOverlaps(image.cpu_addr, image.guest_size_bytes)) {
            // A guest core wrote these pages and no cache has been told yet: wait for the mark.
            settle_queue.push_back(index);
            ++waiting_pending;
            continue;
        }
        image.settle_queued = false;
        const u32 reason =
            True(image.flags & ImageFlagBits::CpuModified) ? 1
            : False(image.flags & ImageFlagBits::GpuModified) || True(image.flags & Unfit) ||
                      image.info.num_samples > 1 || image.unswizzled_size_bytes == 0
                ? 2
            : ImageCpuAddress(image.gpu_addr, image.guest_size_bytes) != image.cpu_addr ? 3
            : image.written_back_frame >= image.gpu_write_frame && image.written_back_frame != 0
                ? 5
                : 7;
        if (reason != 7) {
            ++skipped[reason];
            continue;
        }
        if (any_format && VideoCore::Surface::GetFormatType(image.info.format) !=
                              VideoCore::Surface::SurfaceType::ColorTexture) {
            ++shape_depth;
            continue;
        }
        if (any_format && log) {
            const u32 alias = image.aliased_images.empty() ? 0U : 1U;
            ++shape_images[alias];
            shape_bytes[alias] += image.guest_size_bytes;
            auto& shape = shape_classes[{static_cast<u32>(image.info.format),
                                         image.info.size.width, image.info.size.height,
                                         static_cast<u32>(image.info.resources.levels), alias}];
            ++shape[0];
            shape[1] += image.guest_size_bytes;
        }
        if (!writes) {
            image.written_back_frame = frame_tick; // counted once for this draw
            continue;
        }
        worked = true;
        AsyncBuffer map{};
        auto copies = FullDownloadCopies(image.info);
        bool have_map = false;
        try {
            map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes, true);
            have_map = true;
            image.DownloadMemory(map, copies);
        } catch (...) {
            // No staging memory or a failed copy: this image is not written back this time.
            if (have_map) {
                runtime.FreeDeferredStagingBuffer(map);
            }
            ++settle_failed;
            continue;
        }
        spent += image.guest_size_bytes;
        ++taken;
        ++recorded;
        settle_flying_bytes += image.unswizzled_size_bytes;
        flying.push_back(Flying{image_id, image.gpu_addr, image.created_frame,
                                image.gpu_write_frame, frame_tick, runtime.CurrentTick(),
                                image.unswizzled_size_bytes, std::move(map), std::move(copies)});
        flying.back().cpu_addr = image.cpu_addr;
        flying.back().guest_bytes = image.guest_size_bytes;
        flying.back().guest_hash = SettleGuestHash(image);
    }
    if (!log) [[likely]] {
        return;
    }
    FollowSettleHits();
    if (worked) {
        ++frames_with;
        nanos += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now() - begin)
                                      .count());
    }
    if (const auto now = std::chrono::steady_clock::now(); now >= next_log && any_format) {
        LOG_INFO(HW_GPU,
                 "Settled write-back candidates in 10 s{}: with an alias {} images, {} KiB; "
                 "no alias {} images, {} KiB; left out: depth or stencil {}, CPU write mark "
                 "pending {}, not downloadable {}, range moved {}; over 1 MiB (count mode "
                 "only) {} images, {} KiB; turns put off because 16 MiB of copies were in "
                 "flight {}; drops whose drawing was already in guest memory (no dropped mark "
                 "set) {}; copies that could not be recorded {}",
                 writes ? "" : " (count only, nothing written)", shape_images[1],
                 shape_bytes[1] >> 10, shape_images[0], shape_bytes[0] >> 10, shape_depth,
                 skipped[1], skipped[2], skipped[3], over_cap_images, over_cap_bytes >> 10,
                 waiting_flight, settle_drop_clean, settle_failed);
        settle_failed = 0;
        over_cap_images = over_cap_bytes = waiting_flight = 0;
        settle_drop_clean = 0;
        std::vector<std::pair<ShapeKey, std::array<u64, 2>>> order(shape_classes.begin(),
                                                                   shape_classes.end());
        std::ranges::sort(order, [](const auto& left, const auto& right) {
            return left.second[1] > right.second[1];
        });
        for (size_t n = 0; n < order.size() && n < 8; ++n) {
            const ShapeKey& key = order[n].first;
            LOG_INFO(HW_GPU,
                     "Settled candidate class {} of {}: format {} {}x{} levels {}, alias {}: {} "
                     "images, {} KiB",
                     n + 1, order.size(), key[0], key[1], key[2], key[3],
                     key[4] == 0   ? "no"
                     : key[4] == 1 ? "yes"
                     : key[4] == 2 ? "no (over 1 MiB, left out)"
                                   : "yes (over 1 MiB, left out)",
                     order[n].second[0], order[n].second[1] >> 10);
        }
        std::ranges::sort(order, [](const auto& left, const auto& right) {
            return left.second[0] > right.second[0];
        });
        for (size_t n = 0; n < order.size() && n < 8; ++n) {
            const ShapeKey& key = order[n].first;
            LOG_INFO(HW_GPU,
                     "Settled candidate class by count {} of {}: format {} {}x{} levels {}, "
                     "alias {}: {} images, {} KiB",
                     n + 1, order.size(), key[0], key[1], key[2], key[3],
                     key[4] == 0   ? "no"
                     : key[4] == 1 ? "yes"
                     : key[4] == 2 ? "no (over 1 MiB, left out)"
                                   : "yes (over 1 MiB, left out)",
                     order[n].second[0], order[n].second[1] >> 10);
        }
        LOG_INFO(HW_GPU,
                 "Settled write-back, images that do not settle: {} waiting 120 frames or more "
                 "now (drawn again every few frames, never written back), longest wait {} frames",
                 never_settling, longest_wait);
        shape_classes.clear();
        shape_images = shape_bytes = {};
        shape_depth = 0;
        if (!writes) {
            skipped = {};
            next_log = now + std::chrono::seconds{10};
        }
    }
    if (const auto now = std::chrono::steady_clock::now(); now >= next_log && writes) {
        LOG_INFO(HW_GPU,
                 "Settled write-backs in 10 s: {} copies recorded, {} landed ({} KiB), {} ms on "
                 "{} frames, {} frames from copy to landing on average (longest {}), {} in "
                 "flight; not recorded: {} {}, {} {}, {} {}, {} {}, {} {}; dropped at landing: "
                 "{} {}, {} {}, {} {}, {} {}, {} {}, {} {}, guest bytes changed in flight {} "
                 "(a write that was not this cache's; the drawing is older and is not landed); "
                 "copies in flight that took a download of this cache through an alias {}; "
                 "records put off because a collected CPU write was not applied yet {}; turns "
                 "put off by the frame budget {}; waiting to settle {}; CPU write marks within "
                 "2 frames after a landing on the same image {} (each may be a guest store the "
                 "write-back went over)",
                 recorded, landed, bytes >> 10, nanos / 1'000'000, frames_with,
                 landed != 0 ? flight_frames / landed : 0, longest_flight, flying.size(),
                 reasons[0], skipped[0], reasons[1], skipped[1], reasons[2], skipped[2],
                 reasons[3], skipped[3], reasons[5], skipped[5], reasons[0], dropped[0],
                 reasons[1], dropped[1], reasons[4], dropped[4], reasons[2], dropped[2],
                 reasons[3], dropped[3], reasons[6], dropped[6], dropped[5],
                 settle_own_changes, waiting_pending, waiting_budget, settle_queue.size(),
                 settle_marks_after);
        settle_marks_after = 0;
        settle_own_changes = 0;
        waiting_pending = 0;
        settle_hit_lines = 0;
        skipped = {};
        dropped = {};
        recorded = landed = bytes = nanos = frames_with = waiting_budget = 0;
        flight_frames = longest_flight = 0;
        next_log = now + std::chrono::seconds{10};
    }
    }
}

template <class P>
void TextureCache<P>::CheckSiblingRead(const ImageBase& image) {
    // Bad-overlap siblings share guest bytes with the image but are neither joined nor aliased:
    // no copy runs between them. One that the GPU wrote after this image last took its contents
    // (its upload, its own GPU write, its last alias sync) holds data the image never received.
    using Key = std::array<u32, 7>;
    static std::map<Key, u64> classes;
    static u64 reads{}, named{};
    static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    for (const ImageId other_id : image.overlapping_images) {
        const ImageBase& other = slot_images[other_id];
        if (False(other.flags & ImageFlagBits::GpuModified) ||
            True(other.flags & ImageFlagBits::CpuModified) ||
            other.modification_tick <= image.modification_tick ||
            other.gpu_write_frame <= image.upload_frame ||
            other.gpu_write_frame <= image.gpu_write_frame) {
            continue;
        }
        const u64 begin = (std::max<u64>)(image.gpu_addr, other.gpu_addr);
        const u64 end = (std::min<u64>)(image.gpu_addr + image.guest_size_bytes,
                                        other.gpu_addr + other.guest_size_bytes);
        if (begin >= end) {
            continue;
        }
        ++reads;
        ++classes[{static_cast<u32>(image.info.format), image.info.size.width,
                   image.info.size.height, static_cast<u32>(image.info.resources.levels),
                   static_cast<u32>(other.info.format), other.info.size.width,
                   other.info.size.height}];
        if (named < 4) {
            ++named;
            LOG_INFO(HW_GPU,
                     "Read of an image whose bad-overlap sibling holds newer GPU contents: read "
                     "{:#x}+{:#x} format {} {}x{} levels {} tick {} uploaded {} frames ago; sibling "
                     "{:#x}+{:#x} format {} {}x{} levels {} tick {} GPU-written {} frames ago; "
                     "{} bytes shared",
                     image.gpu_addr, image.guest_size_bytes, static_cast<u32>(image.info.format),
                     image.info.size.width, image.info.size.height, image.info.resources.levels,
                     image.modification_tick,
                     frame_tick - (std::min)(frame_tick, image.upload_frame), other.gpu_addr,
                     other.guest_size_bytes, static_cast<u32>(other.info.format),
                     other.info.size.width, other.info.size.height, other.info.resources.levels,
                     other.modification_tick,
                     frame_tick - (std::min)(frame_tick, other.gpu_write_frame), end - begin);
        }
    }
    if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
        LOG_INFO(HW_GPU,
                 "Reads of images whose bad-overlap sibling holds newer GPU contents in 10 s: {} "
                 "(must be 0)",
                 reads);
        std::vector<std::pair<Key, u64>> order(classes.begin(), classes.end());
        std::ranges::sort(order, [](const auto& left, const auto& right) {
            return left.second > right.second;
        });
        for (size_t n = 0; n < order.size() && n < 8; ++n) {
            const Key& key = order[n].first;
            LOG_INFO(HW_GPU,
                     "Sibling read class {} of {}: read format {} {}x{} levels {}, sibling format "
                     "{} {}x{}: {}",
                     n + 1, order.size(), key[0], key[1], key[2], key[3], key[4], key[5], key[6],
                     order[n].second);
        }
        classes.clear();
        reads = named = 0;
        next_log = now + std::chrono::seconds{10};
    }
}

template <class P>
bool TextureCache<P>::LostLog() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_GPU_WRITE_LOST_LOG");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

template <class P>
bool TextureCache<P>::ResyncUpload() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_RESYNC_AFTER_UPLOAD");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU,
                 "Uploads copy clean GPU-written aliases back in: {} "
                 "(DUFOLIUM_TEST_RESYNC_AFTER_UPLOAD)",
                 enabled ? "on (a test)" : "off (default)");
        return enabled;
    }();
    return on;
}

template <class P>
void TextureCache<P>::ResyncAfterUpload(ImageId image_id) {
    // The upload replaced every level of the image with guest bytes. An alias the GPU wrote and
    // no CPU write has marked holds contents guest memory never received; the alias sync only
    // copies from aliases with a newer tick, so it does not bring them back.
    using Key = std::array<u32, 7>;
    static std::map<Key, std::array<u64, 2>> classes;
    static u64 uploads{}, sources{}, copied{}, left_out{}, named{}, not_newer{};
    static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    const bool resync = ResyncUpload();
    boost::container::small_vector<const AliasedImage*, 8> clean;
    {
        const Image& image = slot_images[image_id];
        const bool async = True(image.flags & (ImageFlagBits::AsynchronousDecode |
                                               ImageFlagBits::IsDecoding));
        for (const AliasedImage& aliased : image.aliased_images) {
            const ImageBase& source = slot_images[aliased.id];
            if (!source.IsSafeGpuCopy()) {
                continue;
            }
            const bool fit = !async && source.info.num_samples == image.info.num_samples &&
                             False((source.flags ^ image.flags) & ImageFlagBits::Rescaled);
            ++sources;
            // With a tick that is not newer the alias sync after this upload will not copy it.
            not_newer += source.modification_tick <= image.modification_tick ? 1 : 0;
            auto& entry = classes[{static_cast<u32>(image.info.format), image.info.size.width,
                                   image.info.size.height,
                                   static_cast<u32>(image.info.resources.levels),
                                   static_cast<u32>(source.info.format), source.info.size.width,
                                   source.info.size.height}];
            ++entry[0];
            entry[1] = (std::max)(entry[1],
                                  frame_tick - (std::min)(frame_tick, source.gpu_write_frame));
            if (named < 4) {
                ++named;
                LOG_INFO(HW_GPU,
                         "Upload over an image whose alias holds GPU-written contents: image "
                         "{:#x}+{:#x} format {} {}x{} levels {} tick {} uploaded for {}; alias "
                         "{:#x}+{:#x} format {} {}x{} levels {} tick {} GPU-written {} frames "
                         "ago, {} copy regions",
                         image.gpu_addr, image.guest_size_bytes,
                         static_cast<u32>(image.info.format), image.info.size.width,
                         image.info.size.height, image.info.resources.levels,
                         image.modification_tick, refresh_use == 0 ? "a read" : "other",
                         source.gpu_addr, source.guest_size_bytes,
                         static_cast<u32>(source.info.format), source.info.size.width,
                         source.info.size.height, source.info.resources.levels,
                         source.modification_tick,
                         frame_tick - (std::min)(frame_tick, source.gpu_write_frame),
                         aliased.copies.size());
            }
            if (!resync) {
                continue;
            }
            if (fit) {
                clean.push_back(&aliased);
            } else {
                ++left_out;
            }
        }
        uploads += 1;
    }
    if (!clean.empty()) {
        std::ranges::sort(clean, [this](const AliasedImage* lhs, const AliasedImage* rhs) {
            return slot_images[lhs->id].modification_tick < slot_images[rhs->id].modification_tick;
        });
        for (const AliasedImage* const aliased : clean) {
            CopyImage(image_id, aliased->id, aliased->copies);
            ++copied;
        }
        slot_images[image_id].flags |= ImageFlagBits::GpuModified;
    }
    if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
        LOG_INFO(HW_GPU,
                 "Uploads over images with aliases in 10 s: {} uploads, {} aliases still held "
                 "GPU-written contents, {} of them the alias sync will not copy back (must be 0 "
                 "while the copy back is off); copied back {}, left out {}",
                 uploads, sources, not_newer, copied, left_out);
        not_newer = 0;
        std::vector<std::pair<Key, std::array<u64, 2>>> order(classes.begin(), classes.end());
        std::ranges::sort(order, [](const auto& left, const auto& right) {
            return left.second[0] > right.second[0];
        });
        for (size_t n = 0; n < order.size() && n < 8; ++n) {
            const Key& key = order[n].first;
            LOG_INFO(HW_GPU,
                     "Upload over alias class {} of {}: image format {} {}x{} levels {}, alias "
                     "format {} {}x{}: {}, longest since the alias was drawn {} frames",
                     n + 1, order.size(), key[0], key[1], key[2], key[3], key[4], key[5], key[6],
                     order[n].second[0], order[n].second[1]);
        }
        classes.clear();
        uploads = sources = copied = left_out = named = 0;
        next_log = now + std::chrono::seconds{10};
    }
}

template <class P>
bool TextureCache<P>::JoinSafeCopy() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_JOIN_SAFE_COPY");
        const bool enabled = value == nullptr || value[0] != '0';
        LOG_INFO(HW_GPU,
                 "Joins leave out copies from GPU-written images a CPU write has marked: {} "
                 "(DUFOLIUM_TEST_JOIN_SAFE_COPY)",
                 !enabled ? "off (=0)" : value == nullptr ? "on (default)" : "on");
        return enabled;
    }();
    return on;
}

template <class P>
u64 TextureCache<P>::EvictLogFloor(const ImageBase& image) {
    static const bool small = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_SMALL_IMAGE_LOG");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU,
                 "Eviction log also covers GPU-written images from 64 KiB: {} "
                 "(DUFOLIUM_TEST_SMALL_IMAGE_LOG)",
                 enabled ? "on" : "off (default)");
        return enabled;
    }();
    return small && True(image.flags & ImageFlagBits::GpuModified) ? 64_KiB : 2_MiB;
}

template <class P>
bool TextureCache<P>::MapChurn() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_MAP_CHURN");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Map churn counts (log only): {} (DUFOLIUM_TEST_MAP_CHURN)",
                 enabled ? "on" : "off (default)");
        return enabled;
    }();
    return on;
}

template <class P>
std::string TextureCache<P>::WatchDescribe(const ImageBase& image) const {
    return fmt::format(
        "{:#x} (cpu {:#x}) format {} {}x{}x{} levels {} layers {} guest {} bytes, flags {:#x}{}{}{}"
        "{}, made {} frames ago, uploads from guest memory {}, last GPU write {}",
        image.gpu_addr, image.cpu_addr, static_cast<u32>(image.info.format),
        image.info.size.width, image.info.size.height, image.info.size.depth,
        image.info.resources.levels, image.info.resources.layers, image.guest_size_bytes,
        static_cast<u32>(image.flags),
        True(image.flags & ImageFlagBits::GpuModified) ? " GPU-written" : "",
        True(image.flags & ImageFlagBits::CpuModified) ? " CPU-modified" : "",
        True(image.flags & ImageFlagBits::Remapped) ? " remapped" : "",
        image.undefined_frame != 0 ? " left-undefined" : "",
        frame_tick - (std::min)(frame_tick, image.created_frame), image.upload_count,
        image.gpu_write_frame == 0
            ? std::string{"never"}
            : fmt::format("{} frames ago",
                          frame_tick - (std::min)(frame_tick, image.gpu_write_frame)));
}

template <class P>
void TextureCache<P>::SampleWatchTick() {
    if (++sample_watch_frames % 600 != 0) {
        return;
    }
    if (BackingCheck()) {
        LOG_INFO(HW_GPU,
                 "Upload backing check, last 600 frames: {} uploads checked, {} read old memory "
                 "({} pages) (must be 0)",
                 backing_checked, backing_stale_uploads, backing_stale_pages);
        backing_checked = backing_stale_uploads = backing_stale_pages = 0;
        backing_logged = 0;
    }
    if (MapChurn()) {
        static constexpr std::array names{"GPU unmap", "CPU unmap", "CPU write"};
        std::string text;
        for (size_t i = 0; i < map_churn.size(); ++i) {
            text += fmt::format("{}{}: {} calls, {} KiB, images hit GPU-written {}, other {}",
                                i == 0 ? "" : "; ", names[i], map_churn[i].calls,
                                map_churn[i].bytes >> 10, map_churn[i].images_gpu,
                                map_churn[i].images_other);
        }
        LOG_INFO(HW_GPU, "Map churn, last 600 frames: {}", text);
        LOG_INFO(HW_GPU,
                 "DMA copies, last 600 frames: buffer to image: no image {}, through guest memory "
                 "{} (image not GPU-written) + {} (other), on the host image only {}; image to "
                 "buffer: no image {}, through guest memory {} + {}, from the host image {}",
                 dma_counts[0], dma_counts[1], dma_counts[2], dma_counts[3], dma_counts[4],
                 dma_counts[5], dma_counts[6], dma_counts[7]);
        dma_counts = {};
        map_churn = {};
    }
    if (!SampleWatch()) {
        return;
    }
    // The 24 largest images sampled in the window, largest first, then most read.
    std::vector<std::pair<u64, u32>> order;
    for (const u32 index : sample_watch_ids) {
        const ImageId image_id{index};
        if (!slot_images.contains(image_id) || slot_images[image_id].watch_uses == 0) {
            continue;
        }
        order.emplace_back(slot_images[image_id].guest_size_bytes, index);
    }
    std::ranges::sort(order, [this](const auto& a, const auto& b) {
        if (a.first != b.first) {
            return a.first > b.first;
        }
        return slot_images[ImageId{a.second}].watch_uses >
               slot_images[ImageId{b.second}].watch_uses;
    });
    const auto shape = [](const ImageBase& image) {
        return (u64{image.info.size.width} << 40) ^ (u64{image.info.size.height} << 20) ^
               (u64{static_cast<u32>(image.info.resources.layers)} << 8) ^
               static_cast<u64>(image.info.format);
    };
    std::unordered_map<u64, u64> keys;
    LOG_INFO(HW_GPU, "Sampled texture watch: {} images of 1 MiB or more sampled in 600 frames",
             order.size());
    for (size_t n = 0; n < order.size(); ++n) {
        ImageBase& image = slot_images[ImageId{order[n].second}];
        if (n < 24) {
            const auto old = sample_watch_keys.find(image.gpu_addr);
            LOG_INFO(HW_GPU, "Sampled texture {}: {}, read {} times{}", n, WatchDescribe(image),
                     image.watch_uses,
                     old == sample_watch_keys.end()  ? ", NEW in the set"
                     : old->second != shape(image)   ? ", SHAPE CHANGED at this address"
                                                     : "");
            keys.insert_or_assign(image.gpu_addr, shape(image));
        }
        image.watch_uses = 0;
    }
    sample_watch_keys = std::move(keys);
    sample_watch_ids.clear();
    sample_watch_logged = 0;
}

template <class P>
bool TextureCache<P>::EvictLog() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_EVICT_LOG");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Eviction log (images of 2 MiB or more used in the last 120 frames, "
                         "and images made over them): {} (DUFOLIUM_TEST_EVICT_LOG)",
                 enabled ? "on" : "off (default)");
        return enabled;
    }();
    return on;
}

template <class P>
bool TextureCache<P>::ParkReadersOnly() {
    // DUFOLIUM_TEST_PARK_READERS_ONLY (default on with park, 0 = off): a parked image is put
    // back only when the new image would copy from it (an overlap or alias). One the new image
    // only badly overlaps is read by nobody: it stays parked and the new image is uploaded from
    // guest memory, as it was after a put-back (O1: 94% of put-backs, each an image re-made and
    // uploaded, then kept or parked again).
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PARK_READERS_ONLY");
        const bool enabled = value == nullptr || value[0] != '0';
        LOG_INFO(HW_GPU, "Park: put back only for a new image that copies from it: {} "
                         "(DUFOLIUM_TEST_PARK_READERS_ONLY)",
                 enabled ? "on" : "off");
        return enabled;
    }();
    return on;
}

template <class P>
bool TextureCache<P>::ParkWriteBack() {
    // DUFOLIUM_TEST_PARK_WRITE_BACK=1 (with park): when a new image is made over a parked image
    // it would not copy from (another layout of the same guest memory), the parked bytes are
    // written to guest memory first, so the new image's upload reads what the old image drew,
    // as the console's one memory would give it. Without this it reads older guest bytes. Only
    // while nothing else wrote guest bytes of that range since the park; the copy then ends.
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PARK_WRITE_BACK");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Park: write a parked image to guest memory for a new image that "
                         "would not copy from it: {}",
                 enabled ? "on (DUFOLIUM_TEST_PARK_WRITE_BACK=1)" : "off (default)");
        return enabled;
    }();
    return on;
}

template <class P>
void TextureCache<P>::ReleasePutBack() {
    park_busy = 0;
    for (ParkedImage& entry : parked_images) {
        if (!entry.busy) {
            continue;
        }
        entry.busy = false;
        ImageId found{};
        ForEachImageInRegion(entry.cpu_addr, entry.guest_size,
                             [&](ImageId image_id, ImageBase& image) {
                                 if (image.park_temp && image.gpu_addr == entry.gpu_addr &&
                                     image.info.size == entry.info.size &&
                                     image.info.format == entry.info.format) {
                                     found = image_id;
                                 }
                                 return false;
                             });
        if (!found) {
            // The join merged it into the new image (or it was never made): the contents live
            // on there, or the parked copy no longer fits.
            if (!entry.dead) {
                entry.dead = true;
                parked_bytes -= entry.size;
                FreeParked(entry);
                ++park_consumed;
            }
            continue;
        }
        Image& image = slot_images[found];
        // What the join made of it: an alias (the new image copied from it), only a bad overlap
        // (nothing read it; the new image was uploaded from guest memory), or no link at all.
        if (!image.aliased_images.empty()) {
            ++park_pair_alias;
        } else if (!image.overlapping_images.empty()) {
            ++park_pair_bad;
        } else {
            ++park_pair_none;
        }
        image.park_temp = false;
        MarkStale(image); // before UntrackImage, as when the collector dropped it
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, found);
        }
        UnregisterImage(found);
        DeleteImage(found);
        ++park_released;
    }
}

template <class P>
void TextureCache<P>::EnforceParkKeepCap() {
    park_keep_checked = frame_tick;
    boost::container::small_vector<std::pair<u64, ImageId>, 64> kept;
    u64 bytes = 0;
    for (const auto [image_id, image] : slot_images) {
        if (image->park_keep) {
            kept.emplace_back(image->park_back_frame, image_id);
            bytes += ImageMemoryBytes(*image);
        }
    }
    if (bytes > ParkKeepBytes()) {
        std::ranges::sort(kept, {}, [](const auto& entry) { return entry.first; });
        for (const auto& [frame, image_id] : kept) {
            Image& image = slot_images[image_id];
            image.park_keep = false; // the age passes may park it again
            NotePark(5, image.cpu_addr, image.guest_size_bytes);
            bytes -= ImageMemoryBytes(image);
            ++park_keep_released;
            if (bytes <= ParkKeepBytes()) {
                break;
            }
        }
    }
    park_keep_live = 0;
    park_keep_live_bytes = bytes;
    for (const auto [image_id, image] : slot_images) {
        park_keep_live += image->park_keep ? 1 : 0;
    }
}

template <class P>
bool TextureCache<P>::IsParkable(const ImageBase& image) const {
    constexpr ImageFlagBits Unfit =
        ImageFlagBits::CpuModified | ImageFlagBits::Converted | ImageFlagBits::AcceleratedUpload |
        ImageFlagBits::Rescaled | ImageFlagBits::Sparse | ImageFlagBits::Unbacked |
        ImageFlagBits::Remapped | ImageFlagBits::SparseLayers | ImageFlagBits::SparseTiles |
        ImageFlagBits::UnwrittenSparse | ImageFlagBits::AsynchronousDecode |
        ImageFlagBits::IsDecoding;
    // Stale pages (MarkStale) are what report a later CPU write into the range.
    return Tegra::g_nx2_ampere.load(std::memory_order_relaxed) &&
           True(image.flags & ImageFlagBits::GpuModified) &&
           True(image.flags & ImageFlagBits::BadOverlap) && False(image.flags & Unfit) &&
           (ParkMode() == 2 || image.read_since_gpu_write) && image.unswizzled_size_bytes != 0 &&
           image.unswizzled_size_bytes <= ParkCapBytes() && IsDownloadable(image);
}

template <class P>
u64 TextureCache<P>::ParkDeferBytes() {
    // DUFOLIUM_TEST_PARK_DEFER_WAIT=1 (off when unset or 0): a park records the GPU copy of the
    // image and goes on without waiting for the GPU (runtime.Finish() per park before); the copy
    // lands in the parked bytes at a later frame once its GPU tick is done,
    // or with a wait when a restore needs it or more than the limit is in flight. =1: 64 MiB of
    // copies in flight; =<n> over 1: n MiB.
    static const u64 bytes = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_PARK_DEFER_WAIT");
        // Digits only: "-1" would parse as a huge limit.
        const bool digits = value != nullptr && value[0] >= '0' && value[0] <= '9';
        const u64 parsed = digits ? std::strtoull(value, nullptr, 10) : 0;
        const u64 result = parsed == 0 ? 0 : (parsed == 1 ? u64{64} : parsed) << 20;
        LOG_INFO(HW_GPU,
                 "Park: deferred GPU wait: {} (DUFOLIUM_TEST_PARK_DEFER_WAIT={})",
                 result != 0 ? fmt::format("on, up to {} MiB of copies in flight", result >> 20)
                             : std::string{"off, each park waits for the GPU"},
                 value != nullptr ? value : "unset");
        return result;
    }();
    return bytes;
}

template <class P>
bool TextureCache<P>::CompleteParkCopy(ParkedImage& entry, bool wait) {
    if (!entry.pending) {
        return true;
    }
    if constexpr (requires { runtime.CurrentTick(); }) {
        if (!runtime.IsFree(entry.pending_tick)) {
            if (!wait) {
                return false;
            }
            const auto start = std::chrono::steady_clock::now();
            runtime.Finish();
            park_defer_wait_us += static_cast<u64>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start)
                    .count());
        }
        std::memcpy(entry.bytes.data(), entry.pending_map.mapped_span.data(), entry.size);
        runtime.FreeDeferredStagingBuffer(entry.pending_map);
        entry.pending = false;
        park_pending_bytes -= (std::min)(park_pending_bytes, entry.size);
        --park_pending_count;
        ++park_defer_completed;
        park_defer_longest_frames =
            (std::max)(park_defer_longest_frames, frame_tick - entry.pending_frame);
        PackParked(entry);
    }
    return true;
}

template <class P>
void TextureCache<P>::CompleteParkCopies(bool wait) {
    // Only reached on the GPU thread (TickFrame, ParkImage), the staging pool's own thread.
    for (AsyncBuffer& map : park_maps_to_free) {
        runtime.FreeDeferredStagingBuffer(map);
    }
    park_maps_to_free.clear();
    if (park_pending_count != 0) {
        for (ParkedImage& entry : parked_images) {
            if (entry.pending && !entry.dead) {
                // One wait settles every copy recorded before it.
                CompleteParkCopy(entry, wait);
            }
        }
    }
    static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    if (park_defer_queued == 0 || std::chrono::steady_clock::now() < next_log) {
        return;
    }
    next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    LOG_INFO(HW_GPU,
             "Park deferred GPU wait last 10 s: {} copies queued, {} landed, forced waits {} "
             "for a restore and {} at the in-flight limit ({} ms waited), {} discarded "
             "(voided or dropped while in flight), longest in flight {} frames; in flight now "
             "{} ({} MiB) (DUFOLIUM_TEST_PARK_DEFER_WAIT)",
             park_defer_queued, park_defer_completed, park_defer_forced_restore,
             park_defer_forced_cap, park_defer_wait_us / 1000, park_defer_discarded,
             park_defer_longest_frames, park_pending_count, park_pending_bytes >> 20);
    park_defer_queued = park_defer_completed = park_defer_forced_restore = 0;
    park_defer_forced_cap = park_defer_discarded = park_defer_longest_frames = 0;
    park_defer_wait_us = 0;
}

template <class P>
void TextureCache<P>::ParkImage(Image& image) {
    ParkedImage entry{
        .info = image.info,
        .gpu_addr = image.gpu_addr,
        .cpu_addr = image.cpu_addr,
        .guest_size = image.guest_size_bytes,
        .modification_tick = image.modification_tick,
        .gpu_write_frame = image.gpu_write_frame,
        .read = image.read_since_gpu_write,
        .baked = image.read_since_gpu_write && frame_tick - image.gpu_write_frame >= 600,
    };
    if (image.park_back_frame != 0 && frame_tick - image.park_back_frame <= 600) {
        ++park_again;
    }
    try {
        entry.bytes.resize(image.unswizzled_size_bytes);
    } catch (const std::bad_alloc&) {
        ++park_not_parked;
        return;
    }
    const auto copies = FullDownloadCopies(image.info);
    bool deferred = false;
    if constexpr (requires { runtime.CurrentTick(); }) {
        if (const u64 defer_bytes = ParkDeferBytes(); defer_bytes != 0) [[unlikely]] {
            if (park_pending_bytes + entry.bytes.size() > defer_bytes) {
                // Too much in flight: settle the queued copies first (one GPU wait).
                const u64 before = park_pending_count;
                CompleteParkCopies(true);
                park_defer_forced_cap += before != park_pending_count ? 1 : 0;
            }
            AsyncBuffer map{};
            bool have_map = false;
            try {
                map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes, true);
                have_map = true;
                if (map.mapped_span.size() < entry.bytes.size()) {
                    runtime.FreeDeferredStagingBuffer(map);
                    ++park_not_parked;
                    return;
                }
                image.DownloadMemory(map, copies);
            } catch (...) {
                if (have_map) {
                    runtime.FreeDeferredStagingBuffer(map);
                }
                ++park_not_parked;
                return;
            }
            entry.pending = true;
            entry.pending_tick = runtime.CurrentTick();
            entry.pending_frame = frame_tick;
            entry.pending_map = std::move(map);
            entry.size = entry.bytes.size();
            ++park_pending_count;
            park_pending_bytes += entry.size;
            ++park_defer_queued;
            deferred = true;
        }
    }
    if (!deferred) {
        auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes);
        if (map.mapped_span.size() < entry.bytes.size()) {
            ++park_not_parked;
            return;
        }
        image.DownloadMemory(map, copies);
        runtime.Finish();
        std::memcpy(entry.bytes.data(), map.mapped_span.data(), entry.bytes.size());
        entry.size = entry.bytes.size();
        PackParked(entry);
    }
    parked_bytes += entry.size;
    ++park_parked;
    ++park_total_parked;
    park_parked_bytes += entry.size;
    NotePark(0, entry.cpu_addr, entry.guest_size);
    parked_images.push_back(std::move(entry));
    // Over the cap the oldest go, their contents lost as before the switch: first those the
    // game wrote in the 600 frames before they were parked or never read (targets it redraws),
    // and only then baked ones (drawn once and sampled since: the game never redraws those).
    for (const bool read_too : {false, true}) {
        for (size_t index = 0;
             parked_bytes > ParkCapBytes() && index + 1 < parked_images.size();) {
            ParkedImage& old = parked_images[index];
            if (old.busy || (!old.dead && old.baked && !read_too)) {
                ++index;
                continue;
            }
            if (!old.dead) {
                NotePark(4, old.cpu_addr, old.guest_size);
                ++park_cap_dropped;
                park_cap_dropped_read += old.baked ? 1 : 0;
                if (old.baked) {
                    LOG_INFO(HW_GPU, "Park: baked copy of {:#x} ({} bytes) dropped at the cap",
                             old.gpu_addr, old.guest_size);
                }
                parked_bytes -= old.size;
                FreeParked(old);
            }
            parked_images.erase(parked_images.begin() + index);
        }
    }
}

template <class P>
void TextureCache<P>::InvalidateParked(DAddr cpu_addr, size_t size, u8 kind) {
    // A CPU write, a download or an unmap changed guest bytes of the range. A live image would
    // be uploaded from guest memory whole after that, so the whole parked copy is void.
    for (ParkedImage& entry : parked_images) {
        if (!entry.dead && entry.cpu_addr < cpu_addr + size &&
            cpu_addr < entry.cpu_addr + entry.guest_size) {
            entry.dead = true;
            parked_bytes -= entry.size;
            FreeParked(entry);
            ++park_invalidated;
            NotePark(kind, entry.cpu_addr, entry.guest_size);
            if (entry.baked || entry.guest_size >= 2_MiB) {
                LOG_INFO(HW_GPU,
                         "Park: copy of {:#x} ({} bytes, {}x{} format {}, baked {}) voided: {} "
                         "at {:#x}+{:#x}, frame {}",
                         entry.gpu_addr, entry.guest_size, entry.info.size.width,
                         entry.info.size.height, static_cast<u32>(entry.info.format),
                         entry.baked ? "yes" : "no", ParkEventNames[kind], cpu_addr, size,
                         frame_tick);
            }
            // A live image would be uploaded from guest memory whole after such a write, and so
            // would a new image made over the rest of its range: none of it is stale any more.
            park_own_clear = true;
            ClearStale(entry.cpu_addr, entry.guest_size);
            park_own_clear = false;
        }
    }
}

template <class P>
void TextureCache<P>::RestoreParkedOver(const ImageInfo& new_info, GPUVAddr new_gpu_addr,
                                        DAddr cpu_addr, size_t size) {
    // Re-make each parked image the range overlaps, in its own shape and with its own write
    // order, before the new image joins: the join then copies from it what it would have copied
    // had it never been dropped. Parked images overlapping a re-made one come back too, so none
    // is left over pages only the re-made image tracks.
    park_restoring = true;
    bool upload_guest = false;
    const auto creator = insert_creator;
    boost::container::small_vector<std::pair<DAddr, u64>, 8> ranges{{cpu_addr, size}};
    for (size_t range_index = 0; range_index < ranges.size(); ++range_index) {
        const auto [begin, bytes] = ranges[range_index];
        for (size_t index = 0; index < parked_images.size();) {
            ParkedImage& parked = parked_images[index];
            if (parked.dead) {
                parked_images.erase(parked_images.begin() + index);
                continue;
            }
            if (parked.busy || parked.cpu_addr >= begin + bytes ||
                begin >= parked.cpu_addr + parked.guest_size) {
                ++index;
                continue;
            }
            if (range_index == 0 && ParkReadersOnly()) {
                // The join's own tests (region_check): would the new image copy from it?
                const ImageBase old(parked.info, parked.gpu_addr, parked.cpu_addr);
                const bool new_linear = new_info.type == ImageType::Linear;
                const bool old_linear = parked.info.type == ImageType::Linear;
                bool reader = false;
                if (new_linear || old_linear) {
                    reader = new_linear && old_linear && new_info.pitch == parked.info.pitch &&
                             new_gpu_addr == parked.gpu_addr;
                } else {
                    const bool pair_broken =
                        runtime.HasBrokenTextureViewFormats() ||
                        runtime.ExactFormatPair(new_info.format, parked.info.format);
                    const bool native_bgr = runtime.HasNativeBgr();
                    constexpr auto options = RelaxedOptions::Size | RelaxedOptions::Format;
                    const ImageBase made(new_info, new_gpu_addr, cpu_addr);
                    reader = ResolveOverlap(new_info, new_gpu_addr, cpu_addr, old, true,
                                            pair_broken, native_bgr)
                                 .has_value() ||
                             IsSubresource(new_info, old, new_gpu_addr, options, pair_broken,
                                           native_bgr) ||
                             IsSubresource(parked.info, made, parked.gpu_addr, options,
                                           pair_broken, native_bgr);
                }
                if (!reader && ParkWriteBack()) {
                    const std::optional<DAddr> mapped =
                        ImageCpuAddress(parked.gpu_addr, parked.guest_size);
                    if (parked.pending) [[unlikely]] {
                        ++park_defer_forced_restore;
                        CompleteParkCopy(parked, true);
                    }
                    park_scratch.resize(parked.size);
                    if (!parked.guest_touched && mapped && *mapped == parked.cpu_addr &&
                        LoadParked(parked, park_scratch)) {
                        const auto copies = FullDownloadCopies(parked.info);
                        Common::Nx2OurWrites::Scope writer{Common::Nx2OurWrites::Tag{
                            .kind = "park write-back",
                            .gpu_addr = parked.gpu_addr,
                            .gpu_write_frame = parked.gpu_write_frame,
                            .format = static_cast<u32>(parked.info.format),
                            .width = parked.info.size.width,
                            .height = parked.info.size.height}};
                        SwizzleImage(*gpu_memory, parked.gpu_addr, parked.info, copies,
                                     std::span<const u8>{park_scratch}, swizzle_data_buffer);
                        NotePark(8, parked.cpu_addr, parked.guest_size);
                        ++park_written_back;
                        park_written_back_bytes += parked.size;
                        // Guest memory holds the contents now: the range is no longer stale and
                        // the copy is done. Other parked copies over it count as written over.
                        const DAddr written_addr = parked.cpu_addr;
                        const u64 written_size = parked.guest_size;
                        parked_bytes -= parked.size;
                        FreeParked(parked);
                        parked_images.erase(parked_images.begin() + index);
                        ClearStale(written_addr, written_size);
                        continue;
                    }
                    ++park_write_back_refused;
                }
                if (!reader) {
                    ++park_left_parked;
                    NotePark(2, parked.cpu_addr, parked.guest_size);
                    upload_guest = true;
                    ++index;
                    continue;
                }
            }
            if (parked.pending) [[unlikely]] {
                // The restore needs the bytes now.
                ++park_defer_forced_restore;
                CompleteParkCopy(parked, true);
            }
            const bool release = ParkRelease();
            ParkedImage entry;
            if (release) {
                // The entry stays (ReleasePutBack settles it after the join).
                parked.busy = true;
                ++park_busy;
                entry.info = parked.info;
                entry.gpu_addr = parked.gpu_addr;
                entry.cpu_addr = parked.cpu_addr;
                entry.guest_size = parked.guest_size;
                entry.modification_tick = parked.modification_tick;
                entry.gpu_write_frame = parked.gpu_write_frame;
                entry.read = parked.read;
            } else {
                entry = std::move(parked);
                parked_images.erase(parked_images.begin() + index);
                parked_bytes -= entry.size;
            }
            const size_t entry_index = index;
            // Out of the pool (not PARK_RELEASE): its file space goes back however this ends.
            struct FreeAtEnd {
                TextureCache& cache;
                ParkedImage* entry;
                ~FreeAtEnd() {
                    if (entry != nullptr) {
                        cache.FreeParked(*entry);
                    }
                }
            } free_at_end{*this, release ? nullptr : &entry};
            const std::optional<DAddr> mapped = ImageCpuAddress(entry.gpu_addr, entry.guest_size);
            if (!mapped || *mapped != entry.cpu_addr) {
                ++park_restore_failed;
                continue;
            }
            insert_creator = "parked image";
            // May mark other parked images dead (a join's downloads), never adds or removes one.
            const ImageId image_id = InsertImage(entry.info, entry.gpu_addr, RelaxedOptions{});
            index = 0;
            if (!image_id) {
                ++park_restore_failed;
                continue;
            }
            Image& image = slot_images[image_id];
            // InsertImage neither adds nor removes parked entries, so the index still holds.
            const ParkedImage& held = release ? parked_images[entry_index] : entry;
            constexpr ImageFlagBits Unfit =
                ImageFlagBits::Converted | ImageFlagBits::AcceleratedUpload |
                ImageFlagBits::Rescaled | ImageFlagBits::Sparse | ImageFlagBits::Unbacked |
                ImageFlagBits::Remapped | ImageFlagBits::SparseLayers |
                ImageFlagBits::SparseTiles | ImageFlagBits::UnwrittenSparse |
                ImageFlagBits::AsynchronousDecode | ImageFlagBits::IsDecoding;
            if (image.gpu_addr != entry.gpu_addr || image.info.format != entry.info.format ||
                image.info.type != entry.info.type || image.info.size != entry.info.size ||
                image.info.resources.levels != entry.info.resources.levels ||
                image.info.resources.layers != entry.info.resources.layers ||
                image.info.num_samples != entry.info.num_samples ||
                held.dead || image.unswizzled_size_bytes != held.size ||
                True(image.flags & Unfit)) {
                // The join gave another shape (it merged older images): leave it as made.
                ++park_restore_failed;
                continue;
            }
            auto staging = runtime.UploadStagingBuffer(held.size);
            if (!LoadParked(held, staging.mapped_span)) {
                ++park_restore_failed;
                continue;
            }
            const auto copies = FullDownloadCopies(image.info);
            image.UploadMemory(staging, copies);
            runtime.InsertUploadMemoryBarrier();
            image.flags |= ImageFlagBits::GpuModified;
            image.flags &= ~ImageFlagBits::CpuModified;
            image.dirty_layers.clear();
            if (False(image.flags & ImageFlagBits::Tracked)) {
                TrackImage(image, image_id);
            }
            image.undefined_frame = 0;
            image.gpu_write_frame = entry.gpu_write_frame;
            image.read_since_gpu_write = entry.read;
            SetModificationTick(slot_images, image, entry.modification_tick);
            image.park_back_frame = (std::max)(frame_tick, u64{1});
            image.park_keep = !release && ParkKeepBytes() != 0;
            image.park_temp = release;
            // As while it lived: its pages are not stale (the image itself tracks them).
            park_own_clear = true;
            ClearStaleImage(image);
            park_own_clear = false;
            ++park_restored;
            ++park_total_restored;
            NotePark(1, entry.cpu_addr, entry.guest_size);
            ranges.emplace_back(entry.cpu_addr, entry.guest_size);
        }
    }
    insert_creator = creator;
    park_restoring = false;
    park_upload_guest = upload_guest; // for the new image's RefreshContents; the join resets it
}

template <class P>
void TextureCache<P>::EvictImage(ImageId image_id, bool must_download) {
    auto& image = slot_images[image_id];
    if (EvictLog()) [[unlikely]] {
        const u64 idle = frame_tick - (std::min)(frame_tick, lru_cache.GetTick(image.lru_index));
        if (idle < 120 && (std::max<u64>)(image.guest_size_bytes, ImageMemoryBytes(image)) >=
                              EvictLogFloor(image)) {
            recent_evicts[recent_evicts_next] =
                RecentEvict{image.cpu_addr, image.cpu_addr + image.guest_size_bytes,
                            (std::max)(frame_tick, u64{1})};
            recent_evicts_next = (recent_evicts_next + 1) % recent_evicts.size();
            if (frame_tick - evict_log_window >= 600) {
                evict_log_window = frame_tick;
                evict_logged = remake_logged = other_delete_logged = 0;
            }
            if (evict_logged < 96) {
                ++evict_logged;
                const bool gpu_written = True(image.flags & ImageFlagBits::GpuModified) &&
                                         False(image.flags & ImageFlagBits::CpuModified);
                const bool parked = !image.park_temp && ParkMode() != 0 && !must_download &&
                                    IsParkable(image) && !park_restoring &&
                                    park_skip != image_id;
                LOG_INFO(HW_GPU,
                         "Evicted in use: {:#x} (cpu {:#x}), guest {} bytes, host {} bytes, "
                         "format {}, {}x{}x{}, levels {}, layers {}, flags {:#x}, used {} frames "
                         "ago, GPU-written {}, bad overlap {}, pass: {}; contents: {}",
                         image.gpu_addr, image.cpu_addr, image.guest_size_bytes,
                         ImageMemoryBytes(image), static_cast<u32>(image.info.format),
                         image.info.size.width, image.info.size.height, image.info.size.depth,
                         image.info.resources.levels, image.info.resources.layers,
                         static_cast<u32>(image.flags), idle, gpu_written ? "yes" : "no",
                         True(image.flags & ImageFlagBits::BadOverlap) ? "yes" : "no",
                         evict_pass_failed_allocation ? "failed allocation"
                         : scene_load                 ? "scene load"
                         : host_emergency             ? "room line"
                                                      : "age",
                         must_download  ? "written to guest memory"
                         : !gpu_written ? "guest memory already holds them"
                         : parked       ? "parked"
                                        : "dropped");
            }
        }
    }
    if (image.park_temp) [[unlikely]] {
        // Its bytes are still parked (a collect during the join that needed it).
    } else if (ParkMode() != 0 && !must_download && IsParkable(image)) [[unlikely]] {
        if (park_restoring || park_skip == image_id) {
            NotePark(6, image.cpu_addr, image.guest_size_bytes);
            ++park_not_parked;
            park_skip = ImageId{};
        } else {
            ParkImage(image);
        }
    }
    if (must_download) {
        auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes);
        const auto copies = FullDownloadCopies(image.info);
        image.DownloadMemory(map, copies);
        runtime.Finish();
        if ((LostLog() || VerifyUploads()) &&
            frame_tick > image.gpu_write_frame + 600) [[unlikely]] {
            // Log only: a download of contents the GPU last wrote long ago. The guest may have
            // put other data there since without a write we saw.
            using Key = std::array<u32, 4>;
            static std::map<Key, std::array<u64, 2>> classes;
            static u64 count{}, bytes{}, with_newer{}, named{};
            static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
            u32 newer = 0;
            u64 newest_made = 0;
            GPUVAddr newer_addr = 0;
            ForEachImageInRegion(image.cpu_addr, image.guest_size_bytes,
                                 [&](ImageId, ImageBase& other) {
                                     if (&other != static_cast<ImageBase*>(&image) &&
                                         other.created_frame > image.gpu_write_frame) {
                                         ++newer;
                                         if (other.created_frame >= newest_made) {
                                             newest_made = other.created_frame;
                                             newer_addr = other.gpu_addr;
                                         }
                                     }
                                     return false;
                                 });
            const char* const pass = evict_pass_failed_allocation ? "failed allocation"
                                     : scene_load                 ? "scene load"
                                     : host_emergency             ? "room line"
                                                                  : "age";
            ++count;
            bytes += image.guest_size_bytes;
            with_newer += newer != 0 ? 1 : 0;
            auto& entry = classes[{static_cast<u32>(image.info.format), image.info.size.width,
                                   image.info.size.height, newer != 0 ? 1U : 0U}];
            ++entry[0];
            entry[1] += image.guest_size_bytes;
            if (named < 8) {
                ++named;
                LOG_INFO(HW_GPU,
                         "Collector download of old GPU contents: {:#x}+{:#x} device {:#x} "
                         "format {} {}x{} levels {}, last GPU write {} frames ago, made {} "
                         "frames ago, pass {}, flags {:#x}; images made after that GPU write "
                         "on its device pages: {} (newest at {:#x}, made {} frames ago)",
                         image.gpu_addr, image.guest_size_bytes, image.cpu_addr,
                         static_cast<u32>(image.info.format), image.info.size.width,
                         image.info.size.height, image.info.resources.levels,
                         frame_tick - image.gpu_write_frame,
                         frame_tick - (std::min)(frame_tick, image.created_frame), pass,
                         static_cast<u32>(image.flags), newer, newer_addr,
                         newer != 0 ? frame_tick - newest_made : 0);
            }
            if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
                LOG_INFO(HW_GPU,
                         "Collector downloads of images whose last GPU write is older than 600 "
                         "frames in 10 s: {} ({} MiB); {} of them over device pages of an image "
                         "made after that GPU write",
                         count, bytes >> 20, with_newer);
                std::vector<std::pair<Key, std::array<u64, 2>>> order(classes.begin(),
                                                                      classes.end());
                std::ranges::sort(order, [](const auto& left, const auto& right) {
                    return left.second[1] > right.second[1];
                });
                for (size_t n = 0; n < order.size() && n < 8; ++n) {
                    const Key& key = order[n].first;
                    LOG_INFO(HW_GPU,
                             "Old download class {} of {}: format {} {}x{}, newer image on its "
                             "pages {}: {} ({} KiB)",
                             n + 1, order.size(), key[0], key[1], key[2],
                             key[3] != 0 ? "yes" : "no", order[n].second[0],
                             order[n].second[1] >> 10);
                }
                classes.clear();
                count = bytes = with_newer = named = 0;
                next_log = now + std::chrono::seconds{10};
            }
        }
        if (LostLog()) [[unlikely]] {
            // Log only: its bytes go over guest memory that a newer GPU-written image covers.
            const auto check = [&](ImageId other_id) {
                const ImageBase& other = slot_images[other_id];
                if (True(other.flags & ImageFlagBits::GpuModified) &&
                    other.gpu_write_frame > image.gpu_write_frame &&
                    other.gpu_addr < image.gpu_addr + image.guest_size_bytes &&
                    image.gpu_addr < other.gpu_addr + other.guest_size_bytes) {
                    NoteStale(1, image, &other);
                }
            };
            for (const ImageId other_id : image.overlapping_images) {
                check(other_id);
            }
            for (const AliasedImage& alias : image.aliased_images) {
                check(alias.id);
            }
        }
        last_download_addr = image.gpu_addr;
        last_download_frame = frame_tick;
        {
            Common::Nx2OurWrites::Scope writer{WriterTag("collector download", image,
                                                             evict_pass_failed_allocation
                                                                 ? "failed allocation"
                                                             : scene_load     ? "scene load"
                                                             : host_emergency ? "room line"
                                                                              : "age")};
            SwizzleOwnedPages(image, [&] {
                SwizzleImage(*gpu_memory, image.gpu_addr, image.info, copies, map.mapped_span,
                             swizzle_data_buffer);
            });
        }
        ++gc_download_deletes;
        ClearStaleImage(image);
    } else {
        if (True(image.flags & ImageFlagBits::GpuModified) &&
            False(image.flags & ImageFlagBits::CpuModified)) {
            const char* reason = "other";
            VideoTraceImage("dropped without a download", image, "pages marked next");
            if (True(image.flags & ImageFlagBits::Unbacked)) {
                ++tc_dropped_unbacked;
                reason = "unbacked";
            } else if (True(image.flags & ImageFlagBits::TrimmedLevels)) {
                ++tc_dropped_trimmed;
                reason = "trimmed levels";
            } else if (image.info.num_samples > 1) {
                ++tc_dropped_msaa;
                reason = "msaa";
            } else if (True(image.flags & ImageFlagBits::BadOverlap)) {
                ++tc_dropped_bad_overlap;
                reason = "bad overlap";
            } else {
                ++tc_dropped_other;
            }
            if (KeepReadLostTracking()) {
                const u8 reason_index = True(image.flags & ImageFlagBits::Unbacked)         ? 3
                                        : True(image.flags & ImageFlagBits::TrimmedLevels) ? 1
                                        : image.info.num_samples > 1                       ? 2
                                        : True(image.flags & ImageFlagBits::BadOverlap)    ? 0
                                                                                           : 4;
                keep_read_drops[keep_read_drops_next] = KeepReadDrop{
                    .begin = image.gpu_addr,
                    .end = image.gpu_addr + image.guest_size_bytes,
                    .key = KeepReadKey(image),
                    .sequence = ++keep_read_drop_sequence,
                    .reason = reason_index,
                    .read = image.read_since_gpu_write,
                    .frame = frame_tick,
                    .width = image.info.size.width,
                    .height = image.info.size.height,
                    .format = static_cast<u32>(image.info.format),
                    .bytes = image.guest_size_bytes,
                    .shared_kept = image.shared_mark_left_out,
                };
                keep_read_drops_next = (keep_read_drops_next + 1) % keep_read_drops.size();
            }
            if (!image.read_since_gpu_write && KeepReadGpuWritten() &&
                keep_read_released != image_id && IsKeptRead(image)) [[unlikely]] {
                ++tc_dropped_read_unallowed; // an unread learned-key image (KEEP_READ_UNREAD)
                ++tc_dropped_read_unallowed_total;
            }
            if (image.read_since_gpu_write) {
                ++tc_dropped_read;
                tc_dropped_read_bytes += ImageMemoryBytes(image);
                // With the switch on, every such drop must be one it allowed (a failed
                // allocation, or over the cap).
                if (KeepReadGpuWritten() && keep_read_released != image_id &&
                    IsKeptRead(image)) {
                    ++tc_dropped_read_unallowed;
                    ++tc_dropped_read_unallowed_total;
                }
            }
            if (LostLog()) [[unlikely]] {
                // Log only: what was dropped, for the uploads that later read its pages.
                using Key = std::array<u32, 5>;
                static std::map<Key, std::array<u64, 2>> classes;
                static u64 unread{}, unread_bytes{}, flag_only{};
                static auto next_log =
                    std::chrono::steady_clock::now() + std::chrono::seconds{10};
                const char* const pass = evict_pass_failed_allocation ? "failed allocation"
                                         : scene_load                 ? "scene load"
                                         : host_emergency             ? "room line"
                                                                      : "age";
                if (dropped_ring.empty()) {
                    dropped_ring.resize(4096);
                }
                dropped_ring[dropped_ring_count++ % dropped_ring.size()] = DroppedRecord{
                    image.cpu_addr,
                    image.guest_size_bytes,
                    frame_tick,
                    frame_tick - (std::min)(frame_tick, image.gpu_write_frame),
                    image.gpu_addr,
                    static_cast<u32>(image.info.format),
                    image.info.size.width,
                    image.info.size.height,
                    pass,
                    reason,
                    image.read_since_gpu_write};
                if (!image.read_since_gpu_write) {
                    ++unread;
                    unread_bytes += image.guest_size_bytes;
                    const bool bad = True(image.flags & ImageFlagBits::BadOverlap);
                    // The flag is set with two overlaps and stays when they are deleted.
                    const bool stale_flag = bad && image.overlapping_images.size() < 2;
                    flag_only += stale_flag ? 1 : 0;
                    auto& entry = classes[{static_cast<u32>(image.info.format),
                                           image.info.size.width, image.info.size.height,
                                           bad ? 1U : 0U, stale_flag ? 1U : 0U}];
                    ++entry[0];
                    entry[1] += image.guest_size_bytes;
                }
                if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
                    LOG_INFO(HW_GPU,
                             "GPU-written images dropped unread without a download in 10 s: {} "
                             "({} KiB); {} of them flagged bad overlap with fewer than 2 "
                             "overlaps left",
                             unread, unread_bytes >> 10, flag_only);
                    std::vector<std::pair<Key, std::array<u64, 2>>> order(classes.begin(),
                                                                          classes.end());
                    std::ranges::sort(order, [](const auto& left, const auto& right) {
                        return left.second[1] > right.second[1];
                    });
                    for (size_t n = 0; n < order.size() && n < 8; ++n) {
                        const Key& key = order[n].first;
                        LOG_INFO(HW_GPU,
                                 "Dropped unread class {} of {}: format {} {}x{}, bad overlap "
                                 "{}, flag left over {}: {} ({} KiB)",
                                 n + 1, order.size(), key[0], key[1], key[2],
                                 key[3] != 0 ? "yes" : "no", key[4] != 0 ? "yes" : "no",
                                 order[n].second[0], order[n].second[1] >> 10);
                    }
                    classes.clear();
                    unread = unread_bytes = flag_only = 0;
                    next_log = now + std::chrono::seconds{10};
                }
            }
            // Per 600-frame window, all session: DUFOLIUM_TC_LOG=1 logs up to 64 drops (to name the
            // lost images); else 32. Plus up to 32 read since written either way.
            static const bool tc_log_many = [] {
                const char* const value = std::getenv("DUFOLIUM_TC_LOG");
                return value != nullptr && value[0] == '1';
            }();
            if ((tc_log_many && tc_dropped_logged < 64) || tc_dropped_logged < 32 ||
                (image.read_since_gpu_write && tc_dropped_read_logged < 32)) {
                ++tc_dropped_logged;
                tc_dropped_read_logged += image.read_since_gpu_write ? 1 : 0;
                // Log only: the flags that keep an image out of the park (IsParkable), so a drop
                // the park could not take is named with its class.
                static constexpr std::array<std::pair<ImageFlagBits, const char*>, 10> unfit{{
                    {ImageFlagBits::Converted, " converted"},
                    {ImageFlagBits::AcceleratedUpload, " accelerated-upload"},
                    {ImageFlagBits::Rescaled, " rescaled"},
                    {ImageFlagBits::Sparse, " sparse"},
                    {ImageFlagBits::Remapped, " remapped"},
                    {ImageFlagBits::SparseLayers, " sparse-layers"},
                    {ImageFlagBits::SparseTiles, " sparse-tiles"},
                    {ImageFlagBits::UnwrittenSparse, " unwritten-sparse"},
                    {ImageFlagBits::AsynchronousDecode, " async-decode"},
                    {ImageFlagBits::IsDecoding, " decoding"},
                }};
                std::string unparkable;
                for (const auto& [bit, name] : unfit) {
                    if (True(image.flags & bit)) {
                        unparkable += name;
                    }
                }
                LOG_INFO(HW_GPU,
                         "GPU-written image dropped without a download: {:#x}, {} bytes, format {}, "
                         "{}x{}x{}, levels {}, {}, written {} frames ago, read since: {}{}{}",
                         image.gpu_addr, image.guest_size_bytes, static_cast<u32>(image.info.format),
                         image.info.size.width, image.info.size.height, image.info.size.depth,
                         image.info.resources.levels, reason, frame_tick - image.gpu_write_frame,
                         image.read_since_gpu_write ? "yes" : "no",
                         unparkable.empty() ? "" : "; park can't take it:", unparkable);
            }
        }
        if (SettledWriteBack() != 0 && image.written_back_frame != 0 &&
            image.written_back_frame >= image.gpu_write_frame) [[unlikely]] {
            // Its drawing was written to guest memory after its last draw: a later image over
            // these pages may upload them, they are not dropped contents.
            ++settle_drop_clean;
        } else {
            MarkStale(image); // before UntrackImage (see MarkStale)
        }
    }
    if (True(image.flags & ImageFlagBits::Tracked)) {
        UntrackImage(image, image_id);
    }
    if constexpr (requires(const Image& img) { img.MemoryBlock(); }) {
        const auto block = image.MemoryBlock();
        if (block.block != 0) {
            const auto it = block_image_bytes.find(block.block);
            if (it != block_image_bytes.end()) {
                it->second -= (std::min)(it->second, block.size);
            }
        }
    }
    ++(True(image.flags & ImageFlagBits::CostlyLoad) ? gc_costly_deletes : gc_deletes);
    UnregisterImage(image_id);
    collecting_image = true;
    Nx2DeleteReasons::Note(Nx2DeleteReasons::Collector); // TC_LOG
    DeleteImage(image_id, image.scale_tick > frame_tick + 5);
    collecting_image = false;
}

template <class P>
u64 TextureCache<P>::RecentUseAge() const {
    if (RecentUseTime.count() == 0) {
        return 0;
    }
    return FramesBackFor(RecentUseTime);
}

template <class P>
u64 TextureCache<P>::FramesBackFor(std::chrono::steady_clock::duration time) const {
    if (recent_frames.empty()) {
        return 0;
    }
    const auto cutoff = recent_frames.back().second - time;
    // The newest frame at or before the cutoff; the times are in order.
    auto it = std::upper_bound(recent_frames.begin(), recent_frames.end(), cutoff,
                               [](const auto& value, const auto& entry) {
                                   return value < entry.second;
                               });
    if (it != recent_frames.begin()) {
        --it;
    }
    return frame_tick - it->first;
}

template <class P>
void TextureCache<P>::MarkStale(const ImageBase& image) {
    if (!Tegra::g_nx2_ampere.load(std::memory_order_relaxed) ||
        False(image.flags & ImageFlagBits::GpuModified) ||
        True(image.flags & (ImageFlagBits::CpuModified | ImageFlagBits::Sparse |
                            ImageFlagBits::Unbacked))) {
        return;
    }
    // Tracked from here on so CPU writes reach WriteMemory. Marking before the image's own
    // tracking goes keeps the pages' write protection from switching off and on again.
    const Core::Nx2ProtectStats::OwnerScope owner{Core::Nx2ProtectStats::Owner::DroppedMark};
    stale_pages.Mark(image.cpu_addr, image.guest_size_bytes, [this](DAddr addr, u64 size) {
        device_memory.UpdatePagesCachedCount(addr, size, 1);
    });
}

template <class P>
void TextureCache<P>::VideoTraceImage(const char* what, const ImageBase& image,
                                      const char* detail) {
    // The video decoder's trace prints the device addresses of each frame it writes; these lines
    // print the device range of each image uploaded from guest memory, left undefined or dropped
    // without a download, so the two can be tested for overlap. Each image once per 600 frames,
    // at most 24 lines per kind in that time. The byte figures are of 256 guest bytes spread
    // evenly over the image's range.
    static const bool on = std::getenv("DUFOLIUM_VDEC_TRACE") != nullptr;
    if (!on || image.guest_size_bytes < 1_MiB) [[likely]] {
        return;
    }
    struct Seen {
        const char* what;
        DAddr addr;
    };
    static std::vector<Seen> seen;
    static u64 window{~u64{0}};
    if (frame_tick / 600 != window) {
        window = frame_tick / 600;
        seen.clear();
    }
    size_t of_kind = 0;
    for (const Seen& entry : seen) {
        if (entry.what == what) {
            ++of_kind;
            if (entry.addr == image.cpu_addr) {
                return;
            }
        }
    }
    if (of_kind >= 24) {
        return;
    }
    seen.push_back({what, image.cpu_addr});
    if (detail == nullptr) {
        detail = stale_pages.IsAll(image.cpu_addr, image.guest_size_bytes)
                     ? "all pages carry the dropped mark"
                     : "not all pages carry the dropped mark";
    }
    constexpr u64 Samples = 256;
    u32 lowest = 255, highest = 0;
    u64 sum = 0;
    for (u64 n = 0; n < Samples; ++n) {
        u8 byte{};
        device_memory.ReadBlockUnsafe(image.cpu_addr + image.guest_size_bytes / Samples * n, &byte,
                                      1);
        lowest = (std::min<u32>)(lowest, byte);
        highest = (std::max<u32>)(highest, byte);
        sum += byte;
    }
    LOG_INFO(HW_GPU,
             "Video trace image {}: device {:#x}+{:#x}, GPU address {:#x}, format {} {}x{}x{} "
             "levels {}, frame {}, uploads {}, last CPU write mark by {} at frame {}, "
             "GPU-written {}, {}; guest bytes lowest {} highest {} mean {}",
             what, image.cpu_addr, image.guest_size_bytes, image.gpu_addr,
             static_cast<u32>(image.info.format), image.info.size.width, image.info.size.height,
             image.info.size.depth, image.info.resources.levels, frame_tick, image.upload_count,
             image.mark_origin != nullptr ? image.mark_origin : "none", image.cpu_mark_frame,
             True(image.flags & ImageFlagBits::GpuModified) ? "yes" : "no", detail, lowest, highest,
             sum / Samples);
}

template <class P>
void TextureCache<P>::ClearStale(DAddr addr, size_t size) {
    if (!parked_images.empty() && !park_own_clear) [[unlikely]] {
        for (ParkedImage& entry : parked_images) {
            if (entry.cpu_addr < addr + size && addr < entry.cpu_addr + entry.guest_size) {
                entry.guest_touched = true;
            }
        }
    }
    const Core::Nx2ProtectStats::OwnerScope owner{Core::Nx2ProtectStats::Owner::DroppedClear};
    stale_pages.Clear(addr, size, [this](DAddr run_addr, u64 run_size) {
        device_memory.UpdatePagesCachedCount(run_addr, run_size, -1);
    });
}

template <class P>
void TextureCache<P>::ClearStaleImage(const ImageBase& image) {
    if (stale_pages.Count() == 0) {
        return;
    }
    if (False(image.flags & ImageFlagBits::Sparse)) {
        ClearStale(image.cpu_addr, image.guest_size_bytes);
        return;
    }
    ClearStaleGpu(image.gpu_addr, image.guest_size_bytes);
}

template <class P>
void TextureCache<P>::ClearStaleGpu(GPUVAddr gpu_addr, size_t size) {
    if (stale_pages.Count() == 0) {
        return;
    }
    // Each piece is contiguous in device memory (GetSubmappedRange splits where it is not).
    for (const auto& [piece_addr, piece_size] : gpu_memory->GetSubmappedRange(gpu_addr, size)) {
        if (const auto device_addr = gpu_memory->GpuToCpuAddress(piece_addr)) {
            ClearStale(*device_addr, piece_size);
        }
    }
}

template <class P>
void TextureCache<P>::ApplyThresholdOverrides(bool log) {
    // Past what a frame needs, more device memory only keeps the textures of earlier scenes
    // (title 1 filled 6.7 GB of an 8 GB card and draws its races in ~5 GB), so collect from
    // MaxCriticalMemory on rather than near the card's budget. Larger cards get 5/8 of the
    // driver's budget (GetDeviceLocalMemory is capped near 7 GiB): at 5 GiB title 1's races
    // recreate and upload ~8 MiB of render targets a frame (16 GB card: 53 -> 59 fps at 10 GiB).
    // What the device budget allows (budget minus margins), before that cap.
    const u64 budget_critical = critical_memory;
    const u64 budget_expected = expected_memory;
    // Images only. On the Odin (15.0 GB) the game's guest pages hold ~7 GB (T-150 census 7,065
    // MiB) and the driver ~2.5 GB more outside images (buffers, block slack, pipelines); T-150
    // was killed with 3,039 MiB of images, T-140 lived 40 minutes with kgsl at 4,618 MB.
    const u64 max_critical = MaxImageMemory;
    critical_memory = (std::min)(critical_memory, max_critical);
    expected_memory =
        (std::min)(expected_memory, critical_memory - (std::min)(critical_memory, u64{768_MiB}));
    minimum_memory =
        (std::min)(minimum_memory, expected_memory - (std::min)(expected_memory, u64{1_GiB}));
    // DUFOLIUM_TC_EXPECTED_MIB / DUFOLIUM_TC_CRITICAL_MIB raise the collector's thresholds past
    // MaxCriticalMemory, but never past what the device budget allows: set outright, they kept
    // the cache above a shrinking budget (other programs' video memory, out-of-memory margins) and
    // the driver paged (drops to 9 fps on an 8 GB card in a game's forest area).
    // DUFOLIUM_TEST_TC_OVERRIDE_HOST=1 (a test): the two values below apply even past the
    // budget and the host bound.
    static const bool override_host = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_TC_OVERRIDE_HOST");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Collector: DUFOLIUM_TC_EXPECTED_MIB / CRITICAL_MIB beat the host "
                         "bound: {} (DUFOLIUM_TEST_TC_OVERRIDE_HOST)",
                 enabled ? "on" : "off (default)");
        return enabled;
    }();
    // DUFOLIUM_TC_EXPECTED_MIB is resolved at each game start (env, else the title's default).
    if (const std::optional<u64> expected_mib = Common::TitleDefaults::Get().tc_expected_mib) {
        const u64 wanted = *expected_mib << 20;
        expected_memory = override_host ? wanted : (std::min)(wanted, budget_expected);
    }
    if (const char* value = std::getenv("DUFOLIUM_TC_CRITICAL_MIB")) {
        const u64 wanted = static_cast<u64>(std::strtoull(value, nullptr, 10)) << 20;
        critical_memory = override_host ? wanted : (std::min)(wanted, budget_critical);
    }
    if (override_host) {
        critical_memory = (std::max)(critical_memory, expected_memory);
    }
    expected_memory = (std::min)(expected_memory, critical_memory);
    if (log) {
        LOG_INFO(HW_GPU, "Texture cache thresholds: expected {} MiB, critical {} MiB, minimum {} MiB",
                 expected_memory >> 20, critical_memory >> 20, minimum_memory >> 20);
    }
}

template <class P>
void TextureCache<P>::TickFrame() {
    bool spill_collect = false;
    if (park_pending_count != 0 || park_defer_queued != 0 || !park_maps_to_free.empty())
        [[unlikely]] {
        CompleteParkCopies(false);
    }
    if (Common::MapsCensusEnabled()) [[unlikely]] {
        // DUFOLIUM_MAPS_CENSUS: the dropped-image pages kept protected, for the maps census.
        static std::chrono::steady_clock::time_point next_census{};
        if (const auto now = std::chrono::steady_clock::now(); now >= next_census) {
            next_census = now + std::chrono::seconds{30};
            Common::g_maps_census.stale_pages.store(stale_pages.Count(), std::memory_order_relaxed);
            Common::g_maps_census.stale_runs.store(stale_pages.Runs(), std::memory_order_relaxed);
        }
    }
    if constexpr (RecentUseTime.count() != 0) {
        const auto now = std::chrono::steady_clock::now();
        recent_frames.emplace_back(frame_tick, now);
        while (recent_frames.size() >= 2 && recent_frames[1].second <= now - CriticalKeepTime) {
            recent_frames.pop_front();
        }
    }
    if (const auto now = std::chrono::steady_clock::now();
        now - recent_deletions_pruned >= std::chrono::seconds{1}) {
        recent_deletions_pruned = now;
        std::erase_if(recent_deletions, [now](const auto& entry) {
            return now - entry.second.at > RecentDeletionTime;
        });
    }
    // Upload buffers grown for one huge image (title 1's 341 MiB terrain layer pools) are freed
    // rather than kept for the rest of the session.
    // DUFOLIUM_TEST_SCRATCH_KEEP_MIB=<1 to 64> (a test, restart): the size above which they are
    // freed, instead of 64 MiB (a buffer of exactly 64 MiB is kept today). The log counts the
    // frees: a buffer freed and grown again every few frames costs more than it saves.
    static const size_t scratch_keep = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_SCRATCH_KEEP_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        if (mib < 1 || mib > 64) {
            return size_t{LargeScratchCapacity};
        }
        LOG_INFO(HW_GPU,
                 "Texture upload scratch buffers over {} MiB are freed each frame "
                 "(DUFOLIUM_TEST_SCRATCH_KEEP_MIB, a test)",
                 mib);
        return static_cast<size_t>((mib << 20) - 1);
    }();
    for (auto* const scratch : {&swizzle_data_buffer, &unswizzle_data_buffer}) {
        if (scratch->capacity() > scratch_keep) {
            if (scratch_keep != LargeScratchCapacity) {
                static u64 frees{};
                if (++frees <= 16 || frees % 256 == 0) {
                    LOG_INFO(HW_GPU, "Texture upload scratch buffer of {} MiB freed ({} so far)",
                             scratch->capacity() >> 20, frees);
                }
                ++scratch_keep_frees;
                scratch_keep_freed_bytes += scratch->capacity();
                // Freed here but kept by the 64 MiB rule: the switch's own effect.
                scratch_keep_extra_frees += scratch->capacity() <= LargeScratchCapacity ? 1 : 0;
            }
            scratch->release();
        }
    }
    if (scratch_keep != LargeScratchCapacity) {
        // DUFOLIUM_TEST_SCRATCH_KEEP_MIB use count, every 10 s: frees, the ones the default
        // 64 MiB rule would have kept, and what the two scratch buffers hold after this frame.
        const auto now = std::chrono::steady_clock::now();
        if (now - scratch_keep_log_time >= std::chrono::seconds{10}) {
            scratch_keep_log_time = now;
            LOG_INFO(HW_GPU,
                     "Texture upload scratch in 10 s: {} freed ({} MiB), {} of them kept by the "
                     "64 MiB rule; held now {} + {} MiB (keep up to {} MiB, "
                     "DUFOLIUM_TEST_SCRATCH_KEEP_MIB)",
                     scratch_keep_frees, scratch_keep_freed_bytes >> 20, scratch_keep_extra_frees,
                     swizzle_data_buffer.capacity() >> 20, unswizzle_data_buffer.capacity() >> 20,
                     (scratch_keep + 1) >> 20);
            scratch_keep_frees = scratch_keep_freed_bytes = scratch_keep_extra_frees = 0;
        }
    }
    if constexpr (HAS_DEVICE_MEMORY_INFO) {
        // Switch 2 titles (native tiling) stream far more texture data than Dufolium's thresholds
        // were tuned for: title 1's attract loop alone keeps ~5.3 GB resident, so the collector
        // sat in aggressive mode evicting decoded ASTC (and decoding it again). Total use is
        // measured from the driver, so collect only near the device budget instead.
        if (!native_thresholds_applied && gpu_memory != nullptr && gpu_memory->UsesNativeTiling()) {
            native_thresholds_applied = true;
            const u64 device_local = runtime.GetDeviceLocalMemory();
            critical_memory = (std::max)(critical_memory, device_local - 256_MiB);
            expected_memory = (std::max)(expected_memory, device_local - 1280_MiB);
            ApplyThresholdOverrides();
            native_critical_memory = critical_memory;
            native_expected_memory = expected_memory;
        }
        // Follow the driver's budget (re-read now and then): it shrinks when other programs use
        // VRAM (another game: 7.0 -> 6.4 GB), and collecting only past it means the driver pages
        // textures out. It is also the room to use: Dufolium's device memory figure is capped near
        // 7 GB, which on a 12 GB card (11.2 GB budget) kept title 1 evicting textures with 3 GB
        // unused. Both thresholds stay under it with a margin (1/8 of it, at most 1 GiB): past it
        // allocations fail and images end up unbacked (garbage textures), and Windows shrinks the
        // budget as the card fills (16 GB card: 13.5 GB left mid-race), hence the re-read every 30
        // frames. DUFOLIUM_TC_*_MIB overrides can raise the thresholds up to this budget.
        if constexpr (requires { runtime.GetDeviceMemoryBudget(); }) {
            if constexpr (requires { runtime.MemoryPressureEvents(); }) {
                // Images that did not fit (made in host memory or with nothing bound) mean the
                // thresholds sit too high for this card and driver: leave more room until the
                // pressure has been gone for a while.
                if (native_thresholds_applied) {
                    const u32 events = runtime.MemoryPressureEvents();
                    if (events != seen_pressure_events) {
                        seen_pressure_events = events;
                        pressure_margin = (std::min)(pressure_margin + 512_MiB, 3_GiB);
                        pressure_quiet_frames = 0;
                        budget_check_frames = 0; // thresholds are recomputed below
                        LOG_WARNING(HW_GPU, "Out of device memory: keeping {} MiB more free",
                                    pressure_margin >> 20);
                    } else if (pressure_margin != 0 && ++pressure_quiet_frames % 600 == 0) {
                        pressure_margin -= (std::min)(pressure_margin, 128_MiB);
                        budget_check_frames = 0;
                    }
                }
            }
            if constexpr (requires { runtime.TakeSpilledBytes(); }) {
                if (native_thresholds_applied) {
                    constexpr u64 SpillWindowFrames = 120;
                    constexpr u64 SpillGraceFrames = 60;
                    constexpr u64 SpillCollectSpacing = 15;
                    constexpr u32 MaxSpillCollects = 4;
                    constexpr u64 SpillDecayFrames = 240;
                    constexpr u64 SpillEpisodeEndFrames = 300;
                    const u64 spilled = runtime.TakeSpilledBytes();
                    if (frame_tick - spill_window_start >= SpillWindowFrames) {
                        spill_window_start = frame_tick;
                        spill_window_bytes = 0;
                    }
                    spill_log_bytes += spilled;
                    if (spilled != 0) {
                        spill_window_bytes += spilled;
                        spill_quiet_frames = 0;
                        if (spill_collect_tick == 0) {
                            spill_collect_tick = frame_tick + 1;
                        }
                        const u64 since = frame_tick + 1 - spill_collect_tick;
                        if (spill_forced_collects < MaxSpillCollects) {
                            if (spill_forced_collects == 0 ||
                                frame_tick >= spill_last_collect + SpillCollectSpacing) {
                                spill_last_collect = frame_tick;
                                ++spill_forced_collects;
                                ++spill_log_collects;
                                spill_collect = true;
                            }
                        } else if (since >= SpillGraceFrames) {
                            const u64 target = (std::min)(spill_window_bytes + 128_MiB, 768_MiB);
                            if (target > spill_margin) {
                                spill_margin = target;
                                budget_check_frames = 0;
                                LOG_WARNING(HW_GPU,
                                            "Still spilling to host memory after {} forced "
                                            "collects: keeping {} MiB more free",
                                            spill_forced_collects, spill_margin >> 20);
                            }
                        }
                    } else {
                        ++spill_quiet_frames;
                        if (spill_quiet_frames == SpillEpisodeEndFrames) {
                            spill_collect_tick = 0;
                            spill_forced_collects = 0;
                        }
                        if (spill_margin != 0 && spill_quiet_frames % SpillDecayFrames == 0) {
                            spill_margin -= (std::min)(spill_margin, 128_MiB);
                            budget_check_frames = 0;
                        }
                    }
                    if (spill_margin != 0 || spill_log_bytes != 0) {
                        const auto now = std::chrono::steady_clock::now();
                        if (now - spill_log_time >= std::chrono::seconds{10}) {
                            spill_log_time = now;
                            LOG_INFO(HW_GPU,
                                     "Host spill: {} MiB placed in host memory and {} forced "
                                     "collects since the last line; spill margin {} MiB, out of "
                                     "memory margin {} MiB, critical {} MiB",
                                     spill_log_bytes >> 20, spill_log_collects, spill_margin >> 20,
                                     pressure_margin >> 20, critical_memory >> 20);
                            spill_log_bytes = 0;
                            spill_log_collects = 0;
                        }
                    }
                }
            }
            const u64 fit_margin = (std::max)(pressure_margin, spill_margin);
            if (native_thresholds_applied && budget_check_frames++ % 30 == 0) {
                const u64 budget = runtime.GetDeviceMemoryBudget();
                retention_limit = 0;
                if (budget > 2_GiB) {
                    const u64 margin = (std::min)(budget / 8, 1_GiB);
                    if constexpr (requires { runtime.GetDeviceMemorySlack(); }) {
                        // The usage counted here leaves out the unused part of the allocator's
                        // blocks, which the driver counts and a full heap cannot hand to a new
                        // image (RX 7800 XT: 1.06 GiB of it, the whole margin, with the heap at
                        // its budget for a minute before images stopped fitting). Reserve it
                        // too: at once when it grows, slowly when it shrinks, so evicting images
                        // (which leaves partly used blocks) does not chase the threshold down.
                        const u64 slack = (std::min)(runtime.GetDeviceMemorySlack(), 1536_MiB);
                        slack_margin = slack >= slack_margin
                                           ? slack
                                           : slack_margin - (std::min)(slack_margin - slack, 16_MiB);
                    }
                    critical_memory = budget - (std::min)(margin + fit_margin + slack_margin, budget / 2);
                    const std::optional<u64> commit_room = Common::GetSystemCommitRoom();
                    // DUFOLIUM_TEST_HOST_CRITICAL_FLOOR_MIB=N raises the floor of the host
                    // bound (default 1536 MiB: critical never under it).
                    static const u64 host_floor = [] {
                        const char* const value =
                            std::getenv("DUFOLIUM_TEST_HOST_CRITICAL_FLOOR_MIB");
                        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
                        LOG_INFO(HW_GPU, "Host critical floor: {} MiB "
                                         "(DUFOLIUM_TEST_HOST_CRITICAL_FLOOR_MIB; default {})",
                                 mib != 0 ? mib : MinHostCriticalMemory >> 20,
                                 MinHostCriticalMemory >> 20);
                        return mib << 20;
                    }();
                    const u64 host_critical =
                        commit_room
                            ? (std::max)(HostCriticalMemory(total_used_memory, *commit_room),
                                         host_floor)
                            : (std::numeric_limits<u64>::max)();
                    critical_memory = (std::min)(critical_memory, host_critical);
                    const u64 room_margin = (std::min)(fit_margin + slack_margin, budget / 2);
                    retention_limit = (std::min)(budget - room_margin, host_critical);
                    expected_memory = critical_memory - (std::min)(margin, critical_memory / 2);
                    // DUFOLIUM_IMAGE_THRESHOLDS=1: since DUF-151 total_used_memory counts image
                    // bytes only, but the line above takes the driver's whole budget less block
                    // slack, which images-only counting already leaves out (T-151: critical 1,536
                    // to 1,640 MiB, under the 2 GiB image cap, moving every 30 frames). On the
                    // image scale: the image cap less the out-of-memory margin, and the host's room.
                    if (ImageThresholdsOn()) {
                        const u64 budget_critical = critical_memory;
                        critical_memory =
                            (std::min)(MaxImageMemory - (std::min)(pressure_margin, MaxImageMemory / 2),
                                       host_critical);
                        retention_limit = host_critical;
                        expected_memory = critical_memory; // ApplyThresholdOverrides: less 768 MiB
                        // Use counter (10 s line): checks where the image line replaced a
                        // different budget line, and the two lines.
                        ++image_thresholds_checks;
                        image_thresholds_changed += budget_critical != critical_memory ? 1 : 0;
                        image_thresholds_budget_line = budget_critical;
                    }
                    // Log the first values and real changes (the budget moves by a few MiB all
                    // the time).
                    const u64 change = critical_memory > logged_critical_memory
                                           ? critical_memory - logged_critical_memory
                                           : logged_critical_memory - critical_memory;
                    const bool log = budget_check_frames == 1 || change >= 256_MiB;
                    ApplyThresholdOverrides(log);
                    if (log) {
                        logged_critical_memory = critical_memory;
                        LOG_INFO(HW_GPU,
                                 "Memory margins: base {} MiB, out of memory {} MiB, host spill {} "
                                 "MiB, block slack {} MiB",
                                 margin >> 20, pressure_margin >> 20, spill_margin >> 20,
                                 slack_margin >> 20);
                        if (commit_room) {
                            LOG_INFO(HW_GPU, "Host memory: {} MiB of commit left, {}",
                                     *commit_room >> 20,
                                     critical_memory == host_critical
                                         ? "which bounds the thresholds"
                                         : "the device budget bounds the thresholds");
                        }
                    }
                }
            }
        }
    }
    if constexpr (requires { runtime.CurrentTick(); }) {
        while (!gpu_sentenced_images.empty() &&
               runtime.IsFree(gpu_sentenced_images.front().tick)) {
            gpu_sentenced_bytes -= gpu_sentenced_images.front().bytes;
            gpu_sentenced_images.pop_front();
        }
    }
    // total_used_memory stays the images' own bytes (RegisterImage adds, DeleteImage takes away).
    // The driver's figure adds buffers, staging and the allocator's unused block space, which no
    // eviction frees: T-150 at 695 s had 1,105 MiB of images, 2,730 MiB in the driver's figure
    // and a critical threshold of 1,333 MiB the collector could never reach.
    // Every 600 frames: device memory in use against the collector's thresholds.
    // Skip expensive heap allocation, map construction, and sorting unless debug logging is explicitly enabled.
    if (SampleWatch() || MapChurn() || BackingCheck()) [[unlikely]] {
        SampleWatchTick();
    }
    if (VerifyUploads()) [[unlikely]] {
        VerifyTick();
    }
    if (LostLog()) [[unlikely]] {
        GaugeGuestBytes(ImageId{}, true);
    }
    if (SettledWriteBack() != 0 || SettledCount()) [[unlikely]] {
        SettledWriteBackTick();
    }
    static const bool log_tc = std::getenv("DUFOLIUM_TC_LOG") != nullptr;
    static u64 frames{};
    if (log_tc && ++frames % 600 == 0) {
        u64 image_bytes{};
        size_t images{};
        std::vector<std::pair<u64, const Image*>> largest;
        std::map<u32, std::pair<u64, u32>> by_format;
        for (const auto [image_id, image] : slot_images) {
            const u64 bytes = GetScaledImageSizeBytes(*image);
            image_bytes += bytes;
            ++images;
            if (debug_stats) {
                largest.emplace_back(bytes, image);
                auto& format = by_format[static_cast<u32>(image->info.format)];
                format.first += bytes;
                ++format.second;
            }
        }
        LOG_INFO(HW_GPU, "Texture cache: device memory {} MiB (expected {} MiB, critical {} MiB), {} images {} MiB",
                 total_used_memory >> 20, expected_memory >> 20, critical_memory >> 20, images,
                 image_bytes >> 20);
        std::partial_sort(largest.begin(), largest.begin() + std::min<size_t>(12, largest.size()),
                          largest.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < std::min<size_t>(12, largest.size()); ++i) {
            const Image& image = *largest[i].second;
            LOG_DEBUG(HW_GPU, "  {} MiB: {:#x} {}x{}x{} layers {} levels {} format {} type {} flags {:#x}",
                     largest[i].first >> 20, image.gpu_addr, image.info.size.width, image.info.size.height,
                     image.info.size.depth, image.info.resources.layers, image.info.resources.levels,
                     static_cast<u32>(image.info.format), static_cast<u32>(image.info.type),
                     static_cast<u32>(image.flags));
        }
        std::vector<std::pair<u64, u32>> formats;
        for (const auto& [format, total] : by_format) formats.emplace_back(total.first, format);
        std::sort(formats.rbegin(), formats.rend());
        for (size_t i = 0; i < std::min<size_t>(8, formats.size()); ++i) {
            LOG_DEBUG(HW_GPU, "  format {}: {} MiB in {} images", formats[i].second, formats[i].first >> 20,
                     by_format[formats[i].second].second);
        }
        if constexpr (requires { runtime.LogMemoryStatistics(); }) {
            runtime.LogMemoryStatistics();
        }
        LOG_INFO(HW_GPU, "Texture cache last 600 frames: created {} images, deleted {} (collector {}, {} costly, {} downloaded), {} async decodes, ASTC {} opaque / {} alpha",
                 images_created, images_deleted, gc_deletes + gc_costly_deletes, gc_costly_deletes,
                 gc_download_deletes,
                 async_decodes_queued, astc_opaque_images, astc_alpha_images);
        {
            auto& counts = Nx2DeleteReasons::g_counts;
            LOG_INFO(HW_GPU,
                     "Texture cache last 600 frames: deleted by reason: collector {}, unmap {}, "
                     "join (remapped) {}, joined into a new image {}, superseded at create {}, "
                     "superseded {}; created joining overlaps {}",
                     counts[Nx2DeleteReasons::Collector], counts[Nx2DeleteReasons::Unmap],
                     counts[Nx2DeleteReasons::JoinRemapped], counts[Nx2DeleteReasons::Joined],
                     counts[Nx2DeleteReasons::SupersededAtCreate],
                     counts[Nx2DeleteReasons::Superseded], Nx2DeleteReasons::g_created_joining);
            counts.fill(0);
            Nx2DeleteReasons::g_created_joining = 0;
        }
        LOG_INFO(HW_GPU,
                 "Texture cache last 600 frames: clears that dropped the upload of a target "
                 "they do not write {} ({} with an upload pending; must be 0 with "
                 "DUFOLIUM_TEST_CLEAR_WRITES_TARGET=1), prepared as for a draw instead {}",
                 tc_clear_unwritten_dropped, tc_clear_unwritten_pending, tc_clear_unwritten_kept);
        tc_clear_unwritten_dropped = tc_clear_unwritten_pending = tc_clear_unwritten_kept = 0;
        LOG_INFO(HW_GPU, "Texture cache last 600 frames: {} uploads from guest memory, {} MiB (largest {} MiB, {} by layer)",
                 images_uploaded, uploaded_bytes >> 20, largest_upload >> 20, layer_uploads);
        LOG_INFO(HW_GPU,
                 "Texture cache last 600 frames: stale uploads skipped {} ({} MiB), {} uploaded "
                 "for buffer-written pages; {} MiB of pages marked stale",
                 tc_stale_skips, tc_stale_skip_bytes >> 20, tc_stale_gpu_written,
                 (stale_pages.Count() << StalePages::PAGE_BITS) >> 20);
        LOG_INFO(HW_GPU,
                 "Texture cache last 600 frames: images re-created over a dropped GPU-written "
                 "image: uploaded {}, cleared {}, left undefined {}",
                 tc_keep_uploaded, tc_keep_cleared, tc_stale_skips);
        LOG_INFO(HW_GPU,
                 "Texture cache last 600 frames: dropped without a download: bad overlap {}, "
                 "trimmed levels {}, msaa {}, unbacked {}, other {}",
                 tc_dropped_bad_overlap,
                 tc_dropped_trimmed, tc_dropped_msaa, tc_dropped_unbacked, tc_dropped_other);
        {
            // Undownloadable GPU-written images read since their last write, live now (the
            // memory DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN would hold at most).
            u64 live = 0;
            u64 live_bytes = 0;
            u64 learned_live = 0;
            u64 learned_live_bytes = 0;
            for (const auto [image_id, image] : slot_images) {
                if (image->read_since_gpu_write &&
                    True(image->flags & ImageFlagBits::GpuModified) &&
                    False(image->flags & ImageFlagBits::CpuModified) &&
                    (!IsDownloadable(*image) || True(image->flags & ImageFlagBits::BadOverlap))) {
                    ++live;
                    live_bytes += ImageMemoryBytes(*image);
                    if (!keep_read_learned.empty() &&
                        keep_read_learned.contains(KeepReadKey(*image))) {
                        ++learned_live;
                        learned_live_bytes += ImageMemoryBytes(*image);
                    }
                }
            }
            LOG_INFO(HW_GPU,
                     "Texture cache last 600 frames: bad-overlap flags set {} (depth formats "
                     "{}); images absorbed as layers of a new depth array {}; depth targets "
                     "looked up at the square size {}, left as asked {} "
                     "(DUFOLIUM_TEST_DEPTH_SQUARE)",
                     tc_bad_overlap_set, tc_bad_overlap_set_depth, depth_layers_absorbed,
                     depth_square_resolved, depth_square_refused);
            tc_bad_overlap_set = depth_square_resolved = depth_square_refused = 0;
            tc_bad_overlap_set_depth = depth_layers_absorbed = 0;
            if (tc_undefined_filled != 0 || tc_undefined_not_filled != 0) {
                LOG_INFO(HW_GPU,
                         "Texture cache last 600 frames: undefined images filled {} "
                         "(DUFOLIUM_TEST_UNDEFINED_FILL), not filled (converted, rescaled or "
                         "msaa) {}",
                         tc_undefined_filled, tc_undefined_not_filled);
                tc_undefined_filled = tc_undefined_not_filled = 0;
            }
            if (ParkMode() != 0) {
                std::erase_if(parked_images, [](const ParkedImage& entry) { return entry.dead; });
                LOG_INFO(HW_GPU,
                         "Texture cache last 600 frames: parked bad-overlap images: parked {} ({} "
                         "MiB), put back {}, not put back (shape or mapping changed) {}, dropped "
                         "at the cap {} (baked ones {}, must be 0), voided by guest writes {}, waited for a later frame {}, "
                         "dropped unparked {}; held now {} ({} MiB of {}); since boot parked {}, "
                         "put back {}; put back then parked again within 600 frames {} (target "
                         "0); put-back images the age passes left {} (per refusal), live {} ({} "
                         "MiB of {}, DUFOLIUM_TEST_PARK_KEEP_MIB), let go over that cap {}; "
                         "left parked for a new image that would not copy from it {}, "
                         "written to guest memory for it {} ({} MiB), not written (guest bytes "
                         "changed since) {}; "
                         "released after the join {} (the new image's alias {}, only its "
                         "bad overlap {}, no link {}), merged into the new image {} "
                         "(DUFOLIUM_TEST_PARK_RELEASE)",
                         park_parked, park_parked_bytes >> 20, park_restored, park_restore_failed,
                         park_cap_dropped, park_cap_dropped_read, park_invalidated, park_deferred, park_not_parked,
                         parked_images.size(), parked_bytes >> 20, ParkCapBytes() >> 20,
                         park_total_parked, park_total_restored, park_again, park_kept,
                         park_keep_live, park_keep_live_bytes >> 20, ParkKeepBytes() >> 20,
                         park_keep_released, park_left_parked, park_written_back,
                         park_written_back_bytes >> 20, park_write_back_refused, park_released,
                         park_pair_alias,
                         park_pair_bad,
                         park_pair_none, park_consumed);
                park_released = park_consumed = park_left_parked = 0;
                park_written_back = park_written_back_bytes = park_write_back_refused = 0;
                park_pair_alias = park_pair_bad = park_pair_none = 0;
                park_again = park_kept = park_kept_bytes = park_keep_released = 0;
                park_parked = park_parked_bytes = park_restored = park_restore_failed = 0;
                park_cap_dropped_read = 0;
                park_cap_dropped = park_invalidated = park_deferred = park_not_parked = 0;
                if (park_pack_stats) {
                    u64 held_packed = 0;
                    u64 held_raw = 0;
                    u64 held_copies = 0;
                    for (const ParkedImage& entry : parked_images) {
                        if (entry.pack) {
                            std::scoped_lock pack_lock{entry.pack->mutex};
                            held_packed += entry.pack->packed.capacity();
                            held_raw += entry.pack->raw.capacity();
                            held_copies += entry.size;
                        }
                    }
                    ParkPackStats& stats = *park_pack_stats;
                    LOG_INFO(HW_GPU,
                             "Park pack since boot: packed {} ({} as Zstandard; raw {} MiB to "
                             "{} MiB, saved {} MiB), kept unpacked (not 1/8 smaller) {}, freed before packing {}, "
                             "pack {} ms total (longest {} us, worker thread); last 600 frames "
                             "unpacked {} ({} ms total, longest {} us), unpack failed {} (must "
                             "be 0); held now {} MiB of copies in {} MiB packed + {} MiB "
                             "unpacked, unpack scratch {} KiB (DUFOLIUM_TEST_PARK_PACK)",
                             stats.packed.load(), stats.zstd.load(),
                             stats.in_bytes.load() >> 20,
                             stats.out_bytes.load() >> 20, stats.saved_bytes.load() >> 20,
                             stats.kept_raw.load(), stats.skipped.load(),
                             stats.pack_us.load() / 1000, stats.pack_us_max.load(),
                             park_unpacked, park_unpack_us / 1000, park_unpack_us_max,
                             park_unpack_failed, held_copies >> 20, held_packed >> 20,
                             held_raw >> 20, park_unpack_scratch.capacity() >> 10);
                    park_unpacked = park_unpack_us = park_unpack_us_max = 0;
                }
            }
            if (KeepReadLostTracking()) {
                LOG_INFO(HW_GPU,
                         "Texture cache last 600 frames: lost contents read {} ({} since boot); "
                         "keys learned {} (refused at the 1024 limit {}); of the live images "
                         "above, at learned keys {} ({} MiB)",
                         tc_lost_sampled, tc_lost_sampled_total, keep_read_learned.size(),
                         tc_learn_refused, learned_live, learned_live_bytes >> 20);
                LOG_INFO(HW_GPU,
                         "Texture cache last 600 frames: lost contents reads over a recorded "
                         "drop at the same key {}, only at other keys {} (=2 never keeps those "
                         "without DUFOLIUM_TEST_KEEP_READ_LEARN_DROPPED), over no recorded drop "
                         "{}; keys learned from drops {}",
                         tc_lost_same_key, tc_lost_other_key, tc_lost_no_record,
                         tc_learned_from_drop);
                LOG_INFO(HW_GPU,
                         "Texture cache last 600 frames: lost contents reads by the newest drop "
                         "they overlap: read since written {}, not read since written {}; bad "
                         "overlap {}, trimmed levels {}, msaa {}, unbacked {}, other {}; learned-key "
                         "images kept though unread {} (per refusal, KEEP_READ_UNREAD)",
                         tc_lost_by_read_drop, tc_lost_by_unread_drop, tc_lost_by_reason[0],
                         tc_lost_by_reason[1], tc_lost_by_reason[2], tc_lost_by_reason[3],
                         tc_lost_by_reason[4], tc_kept_unread);
                tc_lost_sampled = 0;
                // The drop lines' budget is per window too, so a loss hours in is still named.
                tc_dropped_logged = 0;
                tc_dropped_read_logged = 0;
                tc_lost_same_key = tc_lost_other_key = tc_lost_no_record = 0;
                tc_learned_from_drop = 0;
                tc_lost_by_read_drop = tc_lost_by_unread_drop = tc_kept_unread = 0;
                tc_lost_by_reason = {};
            }
            tc_read_live_peak_bytes = (std::max)(tc_read_live_peak_bytes, live_bytes);
            LOG_INFO(HW_GPU,
                     "Texture cache last 600 frames: undownloadable GPU-written images read since "
                     "written: live {} ({} MiB, peak {} MiB); dropped {} ({} MiB); kept {} ({} MiB, "
                     "per refusal, DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN); released over the {} MiB "
                     "cap {} ({} MiB); dropped without the switch allowing it {} ({} since boot, "
                     "must be 0 with the switch on)",
                     live, live_bytes >> 20, tc_read_live_peak_bytes >> 20, tc_dropped_read,
                     tc_dropped_read_bytes >> 20, tc_kept_read, tc_kept_read_bytes >> 20,
                     KeepReadCapBytes() >> 20, tc_capped_read, tc_capped_read_bytes >> 20,
                     tc_dropped_read_unallowed, tc_dropped_read_unallowed_total);
            tc_dropped_read = tc_dropped_read_bytes = tc_kept_read = tc_kept_read_bytes = 0;
            tc_capped_read = tc_capped_read_bytes = tc_dropped_read_unallowed = 0;
        }
        tc_dropped_bad_overlap = tc_dropped_trimmed = tc_dropped_msaa = 0;
        tc_dropped_unbacked = tc_dropped_other = 0;
        tc_stale_skips = tc_stale_skip_bytes = tc_stale_gpu_written = 0;
        tc_keep_uploaded = tc_keep_cleared = 0;
        images_uploaded = uploaded_bytes = largest_upload = layer_uploads = 0;
        astc_opaque_images = astc_alpha_images = 0;
        std::vector<std::pair<u32, u64>> shapes;
        for (const auto& [key, value] : created_shapes) shapes.emplace_back(value.first, key);
        std::sort(shapes.rbegin(), shapes.rend());
        for (size_t i = 0; i < std::min<size_t>(10, shapes.size()); ++i) {
            const u64 key = shapes[i].second;
            LOG_DEBUG(HW_GPU, "  created {}x: format {} type {} levels {} layers {} {}x{} (last at {:#x})",
                     shapes[i].first, key >> 56, (key >> 52) & 0xF, (key >> 48) & 0xF,
                     (key >> 36) & 0xFFF, (key >> 18) & 0x3FFFF, key & 0x3FFFF,
                     created_shapes[key].second);
        }
        created_shapes.clear();
        // The per-image and per-shape tallies only feed debug lines: skip them while those are off.
        debug_stats = Common::Log::IsLevelEnabled(Common::Log::Class::HW_GPU, Common::Log::Level::Debug);
        gc_deletes = gc_costly_deletes = gc_download_deletes = async_decodes_queued = 0;
        images_created = images_deleted = 0;
    }
    // An image that could not be made at all: the driver is out of memory whatever the counts
    // say, so collect as at the critical threshold.
    bool out_of_memory = false;
    if constexpr (requires { runtime.FailedImages(); }) {
        const u32 failed = runtime.FailedImages();
        out_of_memory = failed != seen_failed_images;
        seen_failed_images = failed;
    }
    // Slow frames during a scene load can be seconds apart: the room is checked by time.
    if constexpr (HostEmergencyRoom != 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now - host_check_time >= std::chrono::milliseconds{250}) {
            host_check_time = now;
            // room (clamped by the free-memory floor with DUFOLIUM_FREE_ROOM_PERIODIC=1) sets
            // host_emergency and host_room; the feedback and fall checks compare MemAvailable
            // itself, so the clamp never reads as a fall.
            const VideoCommon::HostRoomReads reads = VideoCommon::ReadHostRoomForRules();
            const std::optional<u64> room = reads.room;
            const std::optional<u64> raw_room = reads.available;
            u64 room_line = HostRoomLine();
            if (const u64 swap_cap = SwapRoomCap(); swap_cap != 0) {
                const Common::SwapState swap = Common::GetSwapState();
                if (swap.present && swap.free < swap.total / 2) {
                    room_line += (std::min)(swap_cap, swap.total / 2 - swap.free);
                }
            }
            host_emergency = room && *room < room_line;
            host_room = room ? *room : ~0ULL;
            // DUFOLIUM_TEST_ROOM_FEEDBACK_MIB: deletes that free nothing back off.
            if (const u64 need = RoomFeedbackBytes(); need != 0 && raw_room) {
                // A failed kgsl read (0) skips the kgsl half of this check and the next.
                const u64 kgsl = Common::GetProcessKgslBytes().value_or(0);
                if (feedback_collected && feedback_room != 0) {
                    const s64 room_delta =
                        static_cast<s64>(*raw_room) - static_cast<s64>(feedback_room);
                    const s64 kgsl_delta =
                        kgsl != 0 && feedback_kgsl != 0
                            ? static_cast<s64>(feedback_kgsl) - static_cast<s64>(kgsl)
                            : 0;
                    ++feedback_checks;
                    feedback_room_delta_sum += room_delta;
                    feedback_kgsl_delta_sum += kgsl_delta;
                    if (room_delta < static_cast<s64>(need) && kgsl_delta < static_cast<s64>(need) &&
                        *raw_room >= room_line / 2) {
                        feedback_backoff_until = now + RoomBackoffTime();
                        ++feedback_backoffs;
                    }
                }
                feedback_room = *raw_room;
                feedback_kgsl = kgsl;
                feedback_collected = false;
                if (host_emergency && now < feedback_backoff_until && *raw_room >= room_line / 2) {
                    host_emergency = false;
                    ++feedback_backoff_checks;
                }
            }
            if (ThrashGuardCap() != 0 && (thrash_marked != 0 || thrash_kept != 0) &&
                now - thrash_log_time >= std::chrono::seconds{10}) {
                thrash_log_time = now;
                LOG_INFO(HW_GPU,
                         "Thrash guard last 10 s: {} remade images guarded (mean keep {} "
                         "frames), {} not guarded at the {} MiB cap; {} collector refusals ({} "
                         "MiB); {} passes ignored it under half the room line; {} MiB guarded",
                         thrash_marked,
                         thrash_marked != 0 ? thrash_keep_sum / thrash_marked : 0,
                         thrash_marked_full, ThrashGuardCap() >> 20, thrash_kept,
                         thrash_kept_bytes >> 20, thrash_deep_passes,
                         thrash_guarded_bytes >> 20);
                thrash_marked = thrash_marked_full = thrash_kept = thrash_kept_bytes = 0;
                thrash_deep_passes = thrash_keep_sum = 0;
            }
            // DUFOLIUM_ROOM_DROP_MIB: T-163 died with free memory 895 to 164 MiB within one
            // second of a load, before the upload detector or the room line could act. A fall
            // of n MiB in one 250 ms check starts the load sweep at once.
            if (const u64 drop = RoomDropBytes(); drop != 0 && raw_room) {
                if (last_room != 0 && last_room > *raw_room && last_room - *raw_room >= drop) {
                    ++room_drop_sweeps;
                    LOG_INFO(HW_GPU,
                             "Free memory fell {} MiB in 250 ms ({} to {} MiB): sweeping images "
                             "unused for {} ms for {} s ({} so far)",
                             (last_room - *raw_room) >> 20, last_room >> 20, *raw_room >> 20,
                             RoomRecentTime().count() != 0 ? RoomRecentTime().count() : 1000,
                             LoadSweepTime.count(), room_drop_sweeps);
                    load_sweep_until = now + LoadSweepTime;
                }
                last_room = *raw_room;
            }
            if (host_emergency && now - host_emergency_log_time >= std::chrono::seconds{10}) {
                host_emergency_log_time = now;
                LOG_WARNING(HW_GPU,
                            "Host memory: {} MiB of room, under {} MiB: collecting young images "
                            "({} emergency collects so far, {} keeping only {} ms of use)",
                            *room >> 20, room_line >> 20, host_emergency_collects,
                            room_recent_collects, RoomRecentTime().count());
            }
        }
        host_emergency_collects += host_emergency ? 1 : 0;
        emergency_window_collects += host_emergency ? 1 : 0;
        feedback_collected |= host_emergency;
        if (now - emergency_log_time >= std::chrono::seconds{10}) {
            const double seconds =
                std::chrono::duration<double>(now - emergency_log_time).count();
            if (emergency_log_time != std::chrono::steady_clock::time_point{} &&
                (emergency_window_collects != 0 || EmergencyProtectFrames() != 0)) {
                LOG_INFO(HW_GPU,
                         "Room-line collect per second: {:.1f} frames under the line, {:.1f} "
                         "images deleted, {:.1f} left for use in the last {} frames; {:.1f} "
                         "images made; collector {:.2f} ms/s on those frames, {:.1f} passes/s "
                         "stopped at the 4096 protected-image walk cap",
                         static_cast<double>(emergency_window_collects) / seconds,
                         static_cast<double>(emergency_evicted) / seconds,
                         static_cast<double>(emergency_protected) / seconds,
                         EmergencyProtectFrames(),
                         static_cast<double>(emergency_window_created) / seconds,
                         static_cast<double>(emergency_collect_ns) / 1e6 / seconds,
                         static_cast<double>(emergency_walk_capped) / seconds);
            }
            if (emergency_log_time != std::chrono::steady_clock::time_point{} &&
                RoomFeedbackBytes() != 0) {
                LOG_INFO(HW_GPU,
                         "Room-line feedback per second: {:.1f} checks after a collect, {:.2f} "
                         "back-offs, {:.1f} checks held off; per check after a collect "
                         "MemAvailable {:+.1f} MiB, our kgsl {:+.1f} MiB freed",
                         static_cast<double>(feedback_checks) / seconds,
                         static_cast<double>(feedback_backoffs) / seconds,
                         static_cast<double>(feedback_backoff_checks) / seconds,
                         feedback_checks == 0 ? 0.0
                                              : static_cast<double>(feedback_room_delta_sum) /
                                                    1048576.0 / static_cast<double>(feedback_checks),
                         feedback_checks == 0 ? 0.0
                                              : static_cast<double>(feedback_kgsl_delta_sum) /
                                                    1048576.0 / static_cast<double>(feedback_checks));
                feedback_checks = feedback_backoffs = feedback_backoff_checks = 0;
                feedback_room_delta_sum = feedback_kgsl_delta_sum = 0;
            }
            emergency_log_time = now;
            emergency_window_collects = emergency_evicted = emergency_protected = 0;
            emergency_window_created = emergency_collect_ns = emergency_walk_capped = 0;
        }
        if ((spill_runs != spill_logged_runs ||
             images_remade_after_collect != logged_remade_after_collect ||
             images_made_over_recent_address != logged_made_over_recent_address) &&
            now - allocation_log_time >= std::chrono::seconds{10}) {
            allocation_log_time = now;
            spill_logged_runs = spill_runs;
            logged_remade_after_collect = images_remade_after_collect;
            logged_made_over_recent_address = images_made_over_recent_address;
            LOG_INFO(HW_GPU,
                     "Texture cache: {} spill collects ({} under the room floor): {} images, {} "
                     "MiB; {} images remade within 10 s of their collect, {} images made over a "
                     "recent image's address ({} over a collected image, the rest over one the "
                     "game replaced)",
                     spill_runs, spill_runs_room, spill_run_images, spill_run_bytes >> 20,
                     images_remade_after_collect, images_made_over_recent_address,
                     images_made_over_collected_address);
        }
    }
    if (FreeSupersededEnabled()) {
        FreeSupersededImages();
    }
    // DUFOLIUM_LOAD_DETECT_MIB: uploads are summed in four 250 ms windows. A load (T-161: 3.4 GB
    // of images in 10 s leaving town, a kill 2 s into the next town load) uploads far more than
    // play does, and sweeping the previous scene then beats waiting for the room line.
    if (const u64 detect = LoadDetectBytes(); detect != 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now - load_window_time >= std::chrono::milliseconds{250}) {
            load_window_time = now;
            u64 second = 0;
            for (const u64 bytes : load_window_bytes) {
                second += bytes;
            }
            if (second >= detect && now >= load_sweep_until) {
                ++load_detects;
                LOG_INFO(HW_GPU,
                         "Scene load detected: {} MiB uploaded in 1 s; sweeping images unused "
                         "for {} ms over the next {} s (load {}, {} MiB in {} images freed by "
                         "earlier sweeps)",
                         second >> 20,
                         RoomRecentTime().count() != 0 ? RoomRecentTime().count() : 1000,
                         LoadSweepTime.count(), load_detects, load_sweep_bytes >> 20,
                         load_sweep_images);
            }
            if (second >= detect) {
                load_sweep_until = now + LoadSweepTime;
            }
            load_window_index = (load_window_index + 1) % load_window_bytes.size();
            load_window_bytes[load_window_index] = 0;
        }
        scene_load = now < load_sweep_until;
    } else if (RoomDropBytes() != 0) {
        scene_load = std::chrono::steady_clock::now() < load_sweep_until;
    }
    if (ImageThresholdsOn()) {
        const auto now = std::chrono::steady_clock::now();
        if (now - image_thresholds_log_time >= std::chrono::seconds{10}) {
            image_thresholds_log_time = now;
            LOG_INFO(HW_GPU,
                     "Image-scale thresholds in 10 s: {} checks, {} changed the line (budget "
                     "line {} MiB, image line {} MiB, expected {} MiB); collector passes {} at "
                     "critical, {} at expected (DUFOLIUM_IMAGE_THRESHOLDS)",
                     image_thresholds_checks, image_thresholds_changed,
                     image_thresholds_budget_line >> 20, critical_memory >> 20,
                     expected_memory >> 20, image_thresholds_aggressive, image_thresholds_high);
            image_thresholds_checks = image_thresholds_changed = 0;
            image_thresholds_aggressive = image_thresholds_high = 0;
        }
    }
    if (DownloadCapBytes() != 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now - download_cap_log_time >= std::chrono::seconds{10}) {
            download_cap_log_time = now;
            if (download_cap_deferred != 0) {
                LOG_INFO(HW_GPU,
                         "Collector downloads put off by the {} MiB cap in 10 s: {} ({} MiB)",
                         DownloadCapBytes() >> 20, download_cap_deferred,
                         download_cap_deferred_bytes >> 20);
            }
            download_cap_deferred = download_cap_deferred_bytes = 0;
        }
    }
    // A spill or the room floor collects as at the critical threshold: it stops once usage is
    // under it and keeps the retention floor. Collecting as out of memory deleted every image
    // unused for 10 frames, downloads included, each frame the room stayed low (T-143: 2,458
    // emergency frames, 55,492 images created per 600 frames), and the scene made them again.
    EnforceKeepReadCap();
    if (out_of_memory || spill_collect || host_emergency || scene_load ||
        total_used_memory > minimum_memory) {
        const bool at_critical = !out_of_memory && (spill_collect || host_emergency || scene_load);
        spill_runs_room += at_critical && host_emergency && !spill_collect ? 1 : 0;
        const auto collect_start = host_emergency ? std::chrono::steady_clock::now()
                                                  : std::chrono::steady_clock::time_point{};
        emergency_pass_protected = 0;
        RunGarbageCollector(out_of_memory, at_critical);
        if (host_emergency) {
            emergency_collect_ns += static_cast<u64>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - collect_start)
                    .count());
        }
    }
    if (out_of_memory) {
        // Textures left out for lack of memory are made again on their next read, once a frame
        // while images keep failing.
        for (size_t c : active_channel_ids) {
            channel_storage[c].graphics_image_table.Invalidate();
            channel_storage[c].compute_image_table.Invalidate();
        }
    }
    sentenced_images.Tick();
    sentenced_image_index = (sentenced_image_index + 1) % TICKS_TO_DESTROY;
    sentenced_image_bytes[sentenced_image_index] = 0;
    sentenced_framebuffers.Tick();
    sentenced_image_view.Tick();
    TickAsyncDecode();
    TickAsyncUnswizzle();

    runtime.TickFrame();
    ++frame_tick;
    {
        // DUFOLIUM_TEST_FRAME_TICK_LOG=1 (log only): the frame number every 30 frames.
        static const bool tick_log = [] {
            const char* const value = std::getenv("DUFOLIUM_TEST_FRAME_TICK_LOG");
            const bool enabled = value != nullptr && value[0] == '1';
            LOG_INFO(HW_GPU, "Frame number line every 30 frames: {} (DUFOLIUM_TEST_FRAME_TICK_LOG)",
                     enabled ? "on" : "off (default)");
            return enabled;
        }();
        if (tick_log && frame_tick % 30 == 0) [[unlikely]] {
            LOG_INFO(HW_GPU, "Frame tick {}", frame_tick);
        }
    }
    // Descriptor pools the guest CPU rewrote are seen once a frame by draws that reuse their
    // bindings (GraphicsPipeline::ConfigureImpl): every reuse is checked again after a present.
    ++binding_generation;

    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        for (auto& buffer : async_buffers_death_ring) {
            runtime.FreeDeferredStagingBuffer(buffer);
        }
        async_buffers_death_ring.clear();
    }
}

template <class P>
const typename P::ImageView& TextureCache<P>::GetImageView(ImageViewId id) const noexcept {
    return slot_image_views[id];
}

template <class P>
std::vector<TextureCensusImage> TextureCache<P>::GetMemoryCensusImages() {
    std::vector<TextureCensusImage> census;
    census.reserve(slot_images.size());
    std::unordered_map<u32, u8> last_use;
    for (const auto [time, bucket] : {std::pair{std::chrono::seconds{2}, u8{1}},
                                      std::pair{std::chrono::seconds{10}, u8{2}}}) {
        const u64 back = FramesBackFor(time);
        if (back == 0 || frame_tick < back) {
            continue;
        }
        lru_cache.ForEachItemBelow(frame_tick - back, [&](ImageId image_id) {
            last_use[image_id.index] = bucket;
        });
    }
    const u64 back_10s = FramesBackFor(std::chrono::seconds{10});
    const u64 back_60s = FramesBackFor(std::chrono::seconds{60});
    for (const auto [image_id, image] : slot_images) {
        if (!image_id) {
            continue;
        }
        TextureCensusImage entry{};
        entry.gpu_written = True(image->flags & ImageFlagBits::GpuModified);
        if (const auto it = last_use.find(image_id.index); it != last_use.end()) {
            entry.last_use = it->second;
        }
        entry.host_bytes = GetScaledImageSizeBytes(*image);
        entry.guest_bytes = image->guest_size_bytes;
        entry.cpu_addr = image->cpu_addr;
        entry.guest_format = static_cast<u32>(image->info.format);
        entry.width = image->info.size.width;
        entry.height = image->info.size.height;
        entry.layers = static_cast<u32>(image->info.resources.layers);
        entry.levels = static_cast<u32>(image->info.resources.levels);
        entry.sampled = True(image->flags & ImageFlagBits::Strong);
        // Not GetFormatType: it asserts on formats past the depth-stencil range.
        const auto format = image->info.format;
        entry.depth_target = !entry.sampled &&
                             format >= VideoCore::Surface::PixelFormat::MaxColorFormat &&
                             format < VideoCore::Surface::PixelFormat::MaxDepthStencilFormat;
        if constexpr (requires(const Image& img) { img.HostFormatForCensus(); }) {
            entry.host_format = static_cast<u32>(image->HostFormatForCensus());
        } else {
            entry.host_format = entry.guest_format;
        }
        if constexpr (requires(const Image& img) { img.SampledStorageForCensus(); }) {
            entry.sampled_storage = image->SampledStorageForCensus();
        }
        if constexpr (requires(const Image& img) { img.AllocatedBytesForCensus(); }) {
            if (Common::MemoryHoldersMeter::Enabled()) [[unlikely]] {
                entry.alloc_bytes = image->AllocatedBytesForCensus();
            }
        }
        if (entry.gpu_written && Common::MemoryHoldersMeter::Enabled()) [[unlikely]] {
            // Q14c: which collector rule keeps a GPU-written image (CanEvict's order).
            const bool safe_copy = image->IsSafeGpuCopy();
            const bool unbacked_or_trimmed =
                True(image->flags & (ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels));
            const bool downloadable = IsDownloadable(*image);
            const bool bad_overlap = True(image->flags & ImageFlagBits::BadOverlap);
            entry.gpu_hold = downloadable && !bad_overlap ? 1
                             : KeepReadGpuWritten() && IsKeptRead(*image) ? 2
                             : !safe_copy                                ? 3
                             : unbacked_or_trimmed                       ? 4
                             : !downloadable                             ? 5
                                                                         : 6;
            entry.costly = True(image->flags & ImageFlagBits::CostlyLoad);
            entry.park_keep = image->park_keep;
        }
        entry.upload_count = image->upload_count;
        entry.cpu_write_pending = True(image->flags & ImageFlagBits::CpuModified);
        if (image->upload_count == 0) {
            entry.upload_age = 3;
        } else {
            const u64 age = frame_tick - (std::min)(frame_tick, image->upload_frame);
            entry.upload_age = back_60s != 0 && age >= back_60s   ? 2
                               : back_10s != 0 && age >= back_10s ? 1
                                                                  : 0;
        }
        census.push_back(entry);
    }
    return census;
}

template <class P>
typename P::ImageView& TextureCache<P>::GetImageView(ImageViewId id) noexcept {
    return slot_image_views[id];
}

template <class P>
typename P::ImageView& TextureCache<P>::GetImageView(u32 index) noexcept {
    // Not compute!
    const auto image_view_id = VisitImageView(index, false);
    return slot_image_views[image_view_id];
}

template <class P>
void TextureCache<P>::MarkModification(ImageId id) noexcept {
    MarkModification(slot_images[id]);
    QueueSettle(id);
}

namespace Nx2StorageWrites {
[[nodiscard]] inline u32 LevelMask(const SubresourceRange& range) noexcept {
    if (range.base.level < 0 || range.base.level >= 32 || range.extent.levels <= 0) {
        return 0;
    }
    const u32 levels = (std::min)(static_cast<u32>(range.extent.levels), 32U);
    const u32 mask = levels >= 32 ? ~0U : (1U << levels) - 1;
    return mask << range.base.level;
}
} // namespace Nx2StorageWrites

template <class P>
void TextureCache<P>::MarkStorageWrite(ImageViewId id) noexcept {
    const ImageViewBase& view = slot_image_views[id];
    if (!view.image_id) {
        return;
    }
    ImageBase& image = slot_images[view.image_id];
    const u32 levels_before =
        image.storage_write_tick == image.modification_tick ? image.storage_written_levels : 0;
    MarkModification(image);
    const bool every_layer =
        view.range.base.layer == 0 && view.range.extent.layers >= image.info.resources.layers;
    image.storage_written_levels =
        levels_before | (every_layer ? Nx2StorageWrites::LevelMask(view.range) : 0);
    image.storage_write_tick = image.modification_tick;
}

template <class P>
bool TextureCache<P>::StorageViewHoldsShaderWrites(ImageViewId id) const noexcept {
    const ImageViewBase& view = slot_image_views[id];
    if (!view.image_id) {
        return true;
    }
    const ImageBase& image = slot_images[view.image_id];
    const u32 mask = Nx2StorageWrites::LevelMask(view.range);
    return True(image.flags & ImageFlagBits::GpuModified) &&
           False(image.flags & ImageFlagBits::CpuModified) && mask != 0 &&
           image.storage_write_tick == image.modification_tick &&
           (image.storage_written_levels & mask) == mask;
}

template <class P>
bool TextureCache<P>::PublishComputeCollisionImage(u32 index) {
    const auto view_id = VisitImageView(index, true);
    if (!view_id || !slot_image_views[view_id].image_id) {
        return false;
    }
    const ImageId image_id = slot_image_views[view_id].image_id;
    Image& image = slot_images[image_id];
    const auto& info = image.info;
    // The title writes a CPU-readable 256x256 pitch-linear SNORM height map.
    if (info.type != ImageType::Linear || info.format != PixelFormat::R16G16B16A16_SNORM ||
        info.size.width != 256 || info.size.height != 256 || info.size.depth != 1 ||
        info.pitch != 2048 || info.resources.layers != 1 || info.resources.levels != 1 ||
        !IsDownloadable(image) ||
        !gpu_memory->IsFullyMappedRange(image.gpu_addr, image.guest_size_bytes)) {
        return false;
    }
    // Downloaded with the next fence's flushes and written back once the GPU reaches that fence,
    // as a preemptively downloaded render target is, instead of waiting for the GPU here.
    uncommitted_downloads.emplace_back(PendingDownload{true, 0, image_id});
    return true;
}

template <class P>
void TextureCache<P>::FillImageViews(std::span<ImageViewInOut> views, bool compute, bool blacklist) {
    bool has_blacklisted = false;
    do {
        has_deleted_images = false;
        if (blacklist) {
            has_blacklisted = false;
        }
        for (ImageViewInOut& view : views) {
            view.id = VisitImageView(view.index, compute);
            if (blacklist) {
                if (view.blacklist && view.id != NULL_IMAGE_VIEW_ID) {
                    const ImageViewBase& image_view = slot_image_views[view.id];
                    if (image_view.image_id == NULL_IMAGE_ID) {
                        continue;
                    }
                    auto& image = slot_images[image_view.image_id];
                    has_blacklisted |= ScaleDown(image);
                    image.scale_rating = 0;
                }
            }
        }
    } while (has_deleted_images || (blacklist && has_blacklisted));
}

template <class P>
bool TextureCache<P>::ResolveMemoizedTextures(SampledTextureMemo& memo,
                                              std::span<const GPUVAddr> handle_addresses,
                                              std::span<ImageViewInOut> views,
                                              std::span<SamplerId> samplers) {
    const auto& image_table = channel_state->graphics_image_table;
    const auto& sampler_table = channel_state->graphics_sampler_table;
    const bool via_header_index =
        maxwell3d->regs.sampler_binding == Tegra::Engines::Maxwell3D::Regs::SamplerBinding::ViaHeaderBinding;
    if (!memo.valid || memo.memory != gpu_memory || memo.image_table != &image_table ||
        memo.image_changes != image_table.changes ||
        memo.sampler_changes != sampler_table.changes ||
        memo.via_header_index != via_header_index ||
        memo.entries.size() != handle_addresses.size() || views.size() != handle_addresses.size() ||
        samplers.size() != handle_addresses.size() ||
        memo.host_serial != gpu_memory->HostPointerSerial()) {
        return false;
    }
    // The bytes the ids came from are what they were: the handle words, then the texture and
    // sampler descriptors they select. Nothing else decides the views and samplers.
    for (size_t i = 0; i < handle_addresses.size(); ++i) {
        const SampledTextureMemo::Entry& entry = memo.entries[i];
        if (entry.handle_address != handle_addresses[i] ||
            std::memcmp(entry.handle_host, &entry.raw, sizeof(entry.raw)) != 0 ||
            std::memcmp(entry.tic_host, &entry.tic, sizeof(entry.tic)) != 0 ||
            std::memcmp(entry.tsc_host, &entry.tsc, sizeof(entry.tsc)) != 0) {
            return false;
        }
    }
    has_deleted_images = false;
    for (size_t i = 0; i < handle_addresses.size(); ++i) {
        const SampledTextureMemo::Entry& entry = memo.entries[i];
        views[i] = ImageViewInOut{.index = entry.view_index, .blacklist = false, .id = entry.view};
        samplers[i] = entry.sampler;
        PrepareImageView(entry.view, false, false);
    }
    if (has_deleted_images) {
        // Preparing an image deleted others: the full path resolves the views again.
        memo.valid = false;
        return false;
    }
    return true;
}

template <class P>
void TextureCache<P>::MemoizeTextures(SampledTextureMemo& memo,
                                      std::span<const TextureHandleRead> reads,
                                      std::span<const ImageViewInOut> views,
                                      std::span<const SamplerId> samplers) {
    memo.valid = false;
    memo.entries.clear();
    auto& image_table = channel_state->graphics_image_table;
    auto& sampler_table = channel_state->graphics_sampler_table;
    if (image_table.invalidated || sampler_table.invalidated || reads.size() != views.size() ||
        reads.size() != samplers.size()) {
        return;
    }
    const bool via_header_index =
        maxwell3d->regs.sampler_binding == Tegra::Engines::Maxwell3D::Regs::SamplerBinding::ViaHeaderBinding;
    const bool native_tiling = gpu_memory->UsesNativeTiling();
    // The descriptors are read through one host page each (see DescriptorTable::Read).
    const auto host_of = [&](GPUVAddr address, size_t size) -> const u8* {
        if ((address & Core::Memory::DUFOLIUM_PAGEMASK) + size > Core::Memory::DUFOLIUM_PAGESIZE) {
            return nullptr;
        }
        return gpu_memory->GetPointer(address);
    };
    for (size_t i = 0; i < reads.size(); ++i) {
        const auto [view_index, sampler_index] = Tegra::Texture::TexturePair(reads[i].raw, via_header_index);
        const u32 tic_index =
            Tegra::Texture::TextureHeaderIndex(view_index, image_table.current_limit, native_tiling);
        if (!views[i].id || !samplers[i] || tic_index > image_table.current_limit ||
            sampler_index > sampler_table.current_limit) {
            return;
        }
        SampledTextureMemo::Entry entry{
            .handle_address = reads[i].address,
            .handle_host = host_of(reads[i].address, sizeof(u32)),
            .tic_host = host_of(image_table.current_gpu_addr + tic_index * sizeof(TICEntry),
                                sizeof(TICEntry)),
            .tsc_host = host_of(sampler_table.current_gpu_addr + sampler_index * sizeof(TSCEntry),
                                sizeof(TSCEntry)),
            .tic = image_table.descriptors[tic_index],
            .tsc = sampler_table.descriptors[sampler_index],
            .raw = reads[i].raw,
            .view_index = view_index,
            .view = views[i].id,
            .sampler = samplers[i],
        };
        if (entry.handle_host == nullptr || entry.tic_host == nullptr || entry.tsc_host == nullptr ||
            std::memcmp(entry.handle_host, &entry.raw, sizeof(entry.raw)) != 0 ||
            std::memcmp(entry.tic_host, &entry.tic, sizeof(entry.tic)) != 0 ||
            std::memcmp(entry.tsc_host, &entry.tsc, sizeof(entry.tsc)) != 0) {
            memo.entries.clear();
            return;
        }
        memo.entries.push_back(entry);
    }
    memo.memory = gpu_memory;
    memo.image_table = &image_table;
    memo.host_serial = gpu_memory->HostPointerSerial();
    memo.image_changes = image_table.changes;
    memo.sampler_changes = sampler_table.changes;
    memo.via_header_index = via_header_index;
    memo.valid = true;
}

template <class P>
void TextureCache<P>::CheckFeedbackLoop(std::span<const ImageViewInOut> views) {
    if (!Settings::values.barrier_feedback_loops.GetValue()) {
        return;
    }
    const auto& regs = maxwell3d->regs;
    const bool writes_depth_stencil = regs.depth_write_enabled != 0 || regs.stencil_enable != 0;
    const auto barrier = [&] {
        if (feedback_depth_dirty) {
            runtime.BarrierFeedbackLoop();
            feedback_depth_dirty = false;
        }
    };
    SCOPE_EXIT {
        if (writes_depth_stencil) {
            feedback_depth_dirty = true;
        }
    };

    if (render_targets_serial == last_feedback_loop_serial &&
        texture_bindings_serial == last_feedback_texture_serial) {
        if (last_feedback_loop_result) {
            barrier();
        }
        return;
    }
    if (render_targets_serial != last_feedback_loop_serial) {
        feedback_depth_dirty = true;
    }

    if (rt_active_mask == 0) {
        last_feedback_loop_serial = render_targets_serial;
        last_feedback_texture_serial = texture_bindings_serial;
        last_feedback_loop_result = false;
        return;
    }
    const u32 depth_bit = 1u << NUM_RT;
    const bool depth_active = (rt_active_mask & depth_bit) != 0;

    const bool requires_barrier = [&] {
        for (const auto& view : views) {
            if (!view.id) {
                continue;
            }

            {
                bool is_continue = false;
                for (size_t i = 0; i < 8; ++i)
                    is_continue |= (rt_active_mask & (1u << i)) && view.id == render_targets.color_buffer_ids[i];
                if (is_continue)
                    continue;
            }

            if (depth_active && view.id == render_targets.depth_buffer_id)
                continue;

            const ImageId view_image_id = slot_image_views[view.id].image_id;
            {
                bool is_continue = false;
                for (size_t i = 0; i < 8; ++i)
                    is_continue |= (rt_active_mask & (1u << i)) && view_image_id == rt_image_id[i];
                if (is_continue)
                    continue;
            }
            if (depth_active && view_image_id == rt_depth_image_id) {
                return true;
            }
        }

        return false;
    }();

    last_feedback_loop_serial = render_targets_serial;
    last_feedback_texture_serial = texture_bindings_serial;
    last_feedback_loop_result = requires_barrier;
    if (requires_barrier) {
        barrier();
    }
}

template <class P>
bool TextureCache<P>::SamplesRenderTarget(std::span<const ImageViewInOut> views) {
    if (rt_active_mask == 0) {
        return false;
    }
    const bool depth_active = (rt_active_mask & (1u << NUM_RT)) != 0;
    for (const auto& view : views) {
        if (!view.id) {
            continue;
        }
        const ImageId image_id = slot_image_views[view.id].image_id;
        if (depth_active && image_id == rt_depth_image_id) {
            return true;
        }
        for (size_t i = 0; i < NUM_RT; ++i) {
            if ((rt_active_mask & (1u << i)) != 0 && image_id == rt_image_id[i]) {
                return true;
            }
        }
    }
    return false;
}

template <class P>
typename P::Sampler* TextureCache<P>::GetSampler(u32 index, bool compute) {
    return &slot_samplers[GetSamplerId(index, compute)];
}

template <class P>
SamplerId TextureCache<P>::GetSamplerId(u32 index, bool compute) {
    auto& table = compute ? channel_state->compute_sampler_table : channel_state->graphics_sampler_table;
    if (index > table.current_limit) {
        LOG_TRACE(HW_GPU, "Invalid sampler index={}", index);
        return NULL_SAMPLER_ID;
    }
    auto const [descriptor, is_new] = table.Read(*gpu_memory, index);
    if (is_new) {
        auto const id = FindSampler(descriptor, compute);
        table.bound_ids[index] = id;
        return id;
    }
    return table.bound_ids[index];
}

template <class P>
const typename P::Sampler& TextureCache<P>::GetSampler(SamplerId id) const noexcept {
    return slot_samplers[id];
}

template <class P>
typename P::Sampler& TextureCache<P>::GetSampler(SamplerId id) noexcept {
    return slot_samplers[id];
}

template <class P>
void TextureCache<P>::SynchronizeDescriptors(bool compute) {
    if (compute) {
        const bool linked_tsc = kepler_compute->launch_description.linked_tsc;
        const u32 tic_limit = kepler_compute->regs.tic.limit;
        const u32 tsc_limit = linked_tsc ? tic_limit : kepler_compute->regs.tsc.limit;
        bool bindings_changed = false;
        if (channel_state->compute_sampler_table.Synchronize(kepler_compute->regs.tsc.Address(), tsc_limit))
            bindings_changed = true;
        if (channel_state->compute_image_table.Synchronize(kepler_compute->regs.tic.Address(), tic_limit))
            bindings_changed = true;
        if (bindings_changed) {
            ++texture_bindings_serial;
            ++binding_generation;
        }
    } else {
        const bool linked_tsc = maxwell3d->regs.sampler_binding == Tegra::Engines::Maxwell3D::Regs::SamplerBinding::ViaHeaderBinding;
        const u32 tic_limit = maxwell3d->regs.tex_header.limit;
        const u32 tsc_limit = linked_tsc ? tic_limit : maxwell3d->regs.tex_sampler.limit;
        bool bindings_changed = false;
        if (channel_state->graphics_sampler_table.Synchronize(maxwell3d->regs.tex_sampler.Address(), tsc_limit))
            bindings_changed = true;
        if (channel_state->graphics_image_table.Synchronize(maxwell3d->regs.tex_header.Address(), tic_limit))
            bindings_changed = true;
        if (bindings_changed) {
            ++texture_bindings_serial;
            ++binding_generation;
        }
    }
}

template <class P>
bool TextureCache<P>::RescaleRenderTargets() {
    auto& flags = maxwell3d->dirty.flags;
    u32 scale_rating = 0;
    bool rescaled = false;
    std::array<ImageId, NUM_RT> tmp_color_images{};
    ImageId tmp_depth_image{};
    do {
        flags[Dirty::RenderTargets] = false;

        has_deleted_images = false;
        // Render target control is used on all render targets, so force look ups when this one is
        // up
        const bool force = flags[Dirty::RenderTargetControl];
        flags[Dirty::RenderTargetControl] = false;

        scale_rating = 0;
        bool any_rescaled = false;
        bool can_rescale = true;
        const auto check_rescale = [&](ImageViewId view_id, ImageId& id_save) {
            if (view_id != NULL_IMAGE_VIEW_ID && view_id != ImageViewId{}) {
                const auto& view = slot_image_views[view_id];
                const auto image_id = view.image_id;
                id_save = image_id;
                auto& image = slot_images[image_id];
                can_rescale &= ImageCanRescale(image);
                any_rescaled |= True(image.flags & ImageFlagBits::Rescaled) ||
                                GetFormatType(image.info.format) != SurfaceType::ColorTexture;
                scale_rating = std::max<u32>(scale_rating, image.scale_tick <= frame_tick
                                                               ? image.scale_rating + 1U
                                                               : image.scale_rating);
            } else {
                id_save = CORRUPT_ID;
            }
        };
        for (size_t index = 0; index < NUM_RT; ++index) {
            ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
            if (flags[Dirty::ColorBuffer0 + index] || force) {
                flags[Dirty::ColorBuffer0 + index] = false;
                BindRenderTarget(&color_buffer_id, FindColorBuffer(index));
            }
            check_rescale(color_buffer_id, tmp_color_images[index]);
        }
        if (flags[Dirty::ZetaBuffer] || force) {
            flags[Dirty::ZetaBuffer] = false;
            BindRenderTarget(&render_targets.depth_buffer_id, FindDepthBuffer());
        }
        check_rescale(render_targets.depth_buffer_id, tmp_depth_image);

        if (can_rescale) {
            rescaled = any_rescaled || scale_rating >= 2;
            const auto scale_up = [this](ImageId image_id) {
                if (image_id != CORRUPT_ID) {
                    Image& image = slot_images[image_id];
                    ScaleUp(image);
                }
            };
            if (rescaled) {
                for (size_t index = 0; index < NUM_RT; ++index) {
                    scale_up(tmp_color_images[index]);
                }
                scale_up(tmp_depth_image);
                scale_rating = 2;
            }
        } else {
            rescaled = false;
            const auto scale_down = [this](ImageId image_id) {
                if (image_id != CORRUPT_ID) {
                    Image& image = slot_images[image_id];
                    ScaleDown(image);
                }
            };
            for (size_t index = 0; index < NUM_RT; ++index) {
                scale_down(tmp_color_images[index]);
            }
            scale_down(tmp_depth_image);
            scale_rating = 1;
        }
    } while (has_deleted_images);
    const auto set_rating = [this, scale_rating](ImageId image_id) {
        if (image_id != CORRUPT_ID) {
            Image& image = slot_images[image_id];
            image.scale_rating = scale_rating;
            if (image.scale_tick <= frame_tick) {
                image.scale_tick = frame_tick + 1;
            }
        }
    };
    for (size_t index = 0; index < NUM_RT; ++index) {
        set_rating(tmp_color_images[index]);
    }
    set_rating(tmp_depth_image);

    return rescaled;
}

// A draw that leaves depth and stencil alone does not modify the depth buffer. Counting it as a
// modification made every texture aliasing that buffer copy it again: a game samples its
// 854x480 depth between draws into the 864x480 one with depth writes off, ~90 copies a frame in
// a forest area, each ending the render pass.
template <class P>
bool TextureCache<P>::WritesDepthStencil() const {
    const auto& regs = maxwell3d->regs;
    if (regs.depth_write_enabled != 0) {
        return true;
    }
    return regs.stencil_enable != 0 &&
           (regs.stencil_front_mask != 0 ||
            (regs.stencil_two_side_enable != 0 && regs.stencil_back_mask != 0));
}

template <class P>
void TextureCache<P>::UpdateRenderTargets(bool is_clear) {
    using namespace VideoCommon::Dirty;
    struct ClearingScope {
        bool& flag;
        ~ClearingScope() {
            flag = false;
        }
    } clearing_scope{clearing_render_targets};
    clearing_render_targets = is_clear;
    auto& flags = maxwell3d->dirty.flags;
    if (!flags[Dirty::RenderTargets]) {
        for (size_t index = 0; index < NUM_RT; ++index) {
            ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
            gpu_write_origin = "render target";
            PrepareImageView(color_buffer_id, true,
                             is_clear && ClearInvalidates(color_buffer_id, ClearWritesColor(index)));
            gpu_write_origin = "copy, storage image or other";
        }
        const ImageViewId depth_buffer_id = render_targets.depth_buffer_id;
        PrepareImageView(depth_buffer_id, is_clear || WritesDepthStencil(),
                         is_clear &&
                             ClearInvalidates(depth_buffer_id, ClearWritesDepth(depth_buffer_id)));
        return;
    }

    const VideoCommon::RenderTargets previous_render_targets = render_targets;
    const bool rescaled = RescaleRenderTargets();
    if (is_rescaling != rescaled) {
        flags[Dirty::RescaleViewports] = true;
        flags[Dirty::RescaleScissors] = true;
        is_rescaling = rescaled;
    }

    for (size_t index = 0; index < NUM_RT; ++index) {
        ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
        gpu_write_origin = "render target";
        PrepareImageView(color_buffer_id, true,
                         is_clear && ClearInvalidates(color_buffer_id, ClearWritesColor(index)));
        gpu_write_origin = "copy, storage image or other";
    }
    const ImageViewId depth_buffer_id = render_targets.depth_buffer_id;

    PrepareImageView(depth_buffer_id, is_clear || WritesDepthStencil(),
                     is_clear && ClearInvalidates(depth_buffer_id, ClearWritesDepth(depth_buffer_id)));

    rt_active_mask = 0;
    rt_image_id = {};
    for (size_t i = 0; i < rt_image_id.size(); ++i) {
        if (ImageViewId const view = render_targets.color_buffer_ids[i]; view) {
            rt_active_mask |= 1u << i;
            rt_image_id[i] = slot_image_views[view].image_id;
        }
    }
    if (depth_buffer_id) {
        rt_active_mask |= (1u << NUM_RT);
        rt_depth_image_id = slot_image_views[depth_buffer_id].image_id;
    } else {
        rt_depth_image_id = ImageId{};
    }

    for (size_t index = 0; index < NUM_RT; ++index) {
        render_targets.draw_buffers[index] = static_cast<u8>(maxwell3d->regs.rt_control.Map(index));
    }
    u32 up_scale = 1;
    u32 down_shift = 0;
    if (is_rescaling) {
        up_scale = Settings::values.resolution_info.up_scale;
        down_shift = Settings::values.resolution_info.down_shift;
    }
    render_targets.size = Extent2D{
        (maxwell3d->regs.surface_clip.width * up_scale) >> down_shift,
        (maxwell3d->regs.surface_clip.height * up_scale) >> down_shift,
    };
    render_targets.is_rescaled = is_rescaling;

    if (render_targets != previous_render_targets) {
        ++render_targets_serial;
    }

    flags[Dirty::DepthBiasGlobal] = true;
}

template <class P>
typename P::Framebuffer* TextureCache<P>::GetFramebuffer() {
    if (last_framebuffer_id && last_framebuffer_serial == render_targets_serial) {
        return &slot_framebuffers[last_framebuffer_id];
    }
    const FramebufferId framebuffer_id = GetFramebufferId(render_targets);
    last_framebuffer_id = framebuffer_id;
    last_framebuffer_serial = render_targets_serial;
    return &slot_framebuffers[framebuffer_id];
}

template <class P>
ImageViewId TextureCache<P>::VisitImageView(u32 index, bool compute) {
    auto& table = compute ? channel_state->compute_image_table : channel_state->graphics_image_table;
    index = Tegra::Texture::TextureHeaderIndex(index, table.current_limit,
                                               gpu_memory->UsesNativeTiling());
    if (index > table.current_limit) {
        LOG_TRACE(HW_GPU, "Invalid image view index={}", index);
        return NULL_IMAGE_VIEW_ID;
    }
    auto const [descriptor, is_new] = table.Read(*gpu_memory, index);
    if (is_new) {
        if (IsValidEntry(*gpu_memory, descriptor)) {
            const auto [pair, is_new_tc] = channel_state->image_views.try_emplace(descriptor);
            if (is_new_tc) {
                const auto failed_images = [&]() -> u32 {
                    if constexpr (requires { runtime.FailedImages(); }) {
                        return runtime.FailedImages();
                    } else {
                        return 0;
                    }
                };
                const u32 failed_before = failed_images();
                pair->second = CreateImageView(descriptor);
                if (pair->second == NULL_IMAGE_VIEW_ID && failed_images() != failed_before) {
                    // No memory for its image: TickFrame invalidates the table after collecting,
                    // and the descriptor's next read makes the image again.
                    channel_state->image_views.erase(pair);
                    table.bound_ids[index] = NULL_IMAGE_VIEW_ID;
                    return NULL_IMAGE_VIEW_ID;
                }
                if (pair->second != NULL_IMAGE_VIEW_ID) {
                    image_view_descriptors[pair->second].emplace_back(current_channel_id,
                                                                      descriptor);
                }
            }
            PrepareImageView(pair->second, false, false);
            table.bound_ids[index] = pair->second;
            return pair->second;
        }
        table.bound_ids[index] = NULL_IMAGE_VIEW_ID;
        return NULL_IMAGE_VIEW_ID;
    }
    const auto id = table.bound_ids[index];
    if (id != NULL_IMAGE_VIEW_ID)
        PrepareImageView(id, false, false);
    return id;
}

template <class P>
FramebufferId TextureCache<P>::GetFramebufferId(const RenderTargets& key) {
    const auto [pair, is_new] = framebuffers.try_emplace(key);
    FramebufferId& framebuffer_id = pair->second;
    if (!is_new) {
        return framebuffer_id;
    }
    std::array<ImageView*, NUM_RT> color_buffers;
    std::ranges::transform(key.color_buffer_ids, color_buffers.begin(), [this](ImageViewId id) {
        return id ? &slot_image_views[id] : nullptr;
    });
    ImageView* const depth_buffer = key.depth_buffer_id ? &slot_image_views[key.depth_buffer_id] : nullptr;
    runtime.FlushDeferredClear();
    framebuffer_id = slot_framebuffers.insert(runtime, color_buffers, depth_buffer, key);
    return framebuffer_id;
}

template <class P>
void TextureCache<P>::WriteMemory(DAddr cpu_addr, size_t size, const char* origin) {
    write_origin = origin;
    ClearStale(cpu_addr, size);
    if (MapChurn()) [[unlikely]] {
        ++map_churn[2].calls;
        map_churn[2].bytes += size;
    }
    if (!parked_images.empty()) [[unlikely]] {
        InvalidateParked(cpu_addr, size, 3);
    }
    ForEachImageInRegion(cpu_addr, size, [this, cpu_addr, size, origin](ImageId image_id, Image& image) {
        image.mark_origin = origin;
        image.cpu_mark_frame = frame_tick;
        if (image.written_back_frame != 0 && frame_tick <= image.written_back_frame + 2)
            [[unlikely]] {
            // The guest store behind this mark may be older than the write-back that just went
            // over the same bytes (marks are applied late).
            ++settle_marks_after;
            if (SettledLog()) {
                NoteSettleHit(image_id, image, cpu_addr, size, origin);
            }
        }
        if (image.gpu_write_frame != 0 &&
            MarkContentFormat() == static_cast<u32>(image.info.format)) [[unlikely]] {
            MarkContent(image_id, cpu_addr, size, origin);
        }
        if constexpr (requires(Runtime & rt, const ImageBase & base, DAddr addr, size_t write_size) {
                          rt.ImageWatchCpuWrite(base, addr, write_size);
                      }) {
            runtime.ImageWatchCpuWrite(image, cpu_addr, size, image_id);
        }
        VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::Invalidation);
        ++image.write_marks;
        if (True(image.flags & ImageFlagBits::UnwrittenSparse)) {
            // Written at last: a backed image replaces it where it is used next.
            image.flags |= ImageFlagBits::CpuModified | ImageFlagBits::Remapped;
            return;
        }
        if (True(image.flags & ImageFlagBits::SparseTiles)) {
            MarkRangeWritten(image, cpu_addr, size);
            return;
        }
        if (UploadsByLayer(image)) {
            MarkLayersWritten(image, cpu_addr, size);
            return;
        }
        if (True(image.flags & ImageFlagBits::CpuModified)) {
            return;
        }
        if (Traced(image)) [[unlikely]] {
            Trace(image, "CPU write mark",
                  fmt::format("by {}: write {:#x}+{:#x}, image at device {:#x}+{:#x}",
                              write_origin, cpu_addr, size, image.cpu_addr,
                              image.cpu_addr_end - image.cpu_addr));
        }
        static const bool lost_log_marks = [] {
            const char* const value = std::getenv("DUFOLIUM_GPU_WRITE_LOST_LOG");
            return value != nullptr && value[0] == '1';
        }();
        const bool classify_marks = lost_log_marks || SharedPageKeep();
        if (classify_marks && True(image.flags & ImageFlagBits::GpuModified)) [[unlikely]] {
            // Where the write meets the image: only in the partial 4 KiB pages at its ends
            // (pages it shares with whatever lies next to it), in pages it owns, or all of it.
            constexpr DAddr PageMask = 0xFFF;
            const DAddr begin = (std::max<DAddr>)(cpu_addr, image.cpu_addr);
            const DAddr end = (std::min<DAddr>)(cpu_addr + size, image.cpu_addr_end);
            const DAddr owned_begin = (image.cpu_addr + PageMask) & ~PageMask;
            const DAddr owned_end = image.cpu_addr_end & ~PageMask;
            const bool whole = cpu_addr <= image.cpu_addr && cpu_addr + size >= image.cpu_addr_end;
            const bool shared_only =
                !whole && (owned_begin >= owned_end || end <= owned_begin || begin >= owned_end);
            image.lost_mark_kind = whole ? 3 : shared_only ? 1 : 2;
            // The test: writes reported by whole pages (guest stores) that reach the image only
            // in shared pages leave it alone. It stays tracked, so the pages trap again and a
            // later write in a page it owns still marks it. A store into the image's own bytes
            // on a shared page is missed: that is the risk of this arm.
            if (shared_only && SharedPageKeep() && (cpu_addr & PageMask) == 0 &&
                (size & PageMask) == 0) [[unlikely]] {
                ++shared_page_kept;
                shared_page_kept_bytes += image.guest_size_bytes;
                image.lost_mark_kind = 0;
                image.shared_mark_left_out = true;
                return;
            }
        }
        // DUFOLIUM_GPU_WRITE_LOST_LOG=1 (log only): a CPU write that covers only part of an image
        // the GPU drew into marks all of it CPU-modified, so its next use uploads guest memory,
        // which never received what the GPU drew. NCE reports writes by whole 4 KiB pages, so a
        // store next to the image is enough. Counts those per 10 s and names the first few.
        static const bool lost_log = [] {
            const char* const value = std::getenv("DUFOLIUM_GPU_WRITE_LOST_LOG");
            return value != nullptr && value[0] == '1';
        }();
        if (lost_log && True(image.flags & ImageFlagBits::GpuModified)) [[unlikely]] {
            static u64 partial{}, whole{}, named{};
            static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
            const bool covers = cpu_addr <= image.cpu_addr && cpu_addr + size >= image.cpu_addr_end;
            ++(covers ? whole : partial);
            if (!covers && image.gpu_inherited) {
                ++inherited_partial_hits;
            }
            // The first 4 of each 10 s window, so play is itemized as well as the load.
            if (!covers && named < 4) {
                ++named;
                LOG_INFO(HW_GPU,
                         "GPU-drawn image marked CPU-modified by a partial write: image {:#x} "
                         "{} bytes {}x{} format {} downloadable {}, write {:#x} {} bytes",
                         image.cpu_addr, image.cpu_addr_end - image.cpu_addr, image.info.size.width,
                         image.info.size.height, static_cast<u32>(image.info.format),
                         IsDownloadable(image), cpu_addr, size);
            }
            if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
                LOG_INFO(HW_GPU,
                         "GPU-drawn images marked CPU-modified in 10 s: {} by a partial write "
                         "(GPU contents lost at the next upload), {} by a write covering the image",
                         partial, whole);
                partial = whole = named = 0;
                next_log = now + std::chrono::seconds{10};
            }
        }
        if (MapChurn()) [[unlikely]] {
            ++(True(image.flags & ImageFlagBits::GpuModified) ? map_churn[2].images_gpu
                                                              : map_churn[2].images_other);
        }
        image.flags |= ImageFlagBits::CpuModified;
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, image_id);
        }
    });
}

template <class P>
bool TextureCache<P>::RoomResidentDownloadAllowed(ImageId image_id, bool out_of_memory) {
    const u64 cap = RoomDownloadResidentBytes();
    if (cap == 0 || out_of_memory || create_sweep) {
        return false;
    }
    const bool at_load = !host_emergency && scene_load && LoadDownloadResident();
    if (!host_emergency && !at_load) {
        return false;
    }
    auto& image = slot_images[image_id];
    if (image.guest_size_bytes == 0 || image.guest_size_bytes > (u64{64} << 20) ||
        image.unswizzled_size_bytes > (u64{64} << 20)) {
        ++room_resident_too_large;
        return false;
    }
    if (room_resident_frame != frame_tick) {
        room_resident_frame = frame_tick;
        room_resident_frame_bytes = 0;
    }
    if (room_resident_frame_bytes != 0 &&
        room_resident_frame_bytes + image.unswizzled_size_bytes > cap) {
        ++room_resident_deferred;
        return false;
    }
    if (image.resident_check_tick != frame_tick) {
        image.resident_check_tick = frame_tick;
        image.resident_check_ok = GuestRangeResident(image.cpu_addr, image.guest_size_bytes);
        ++room_resident_checks;
    }
    if (!image.resident_check_ok) {
        ++room_resident_not_resident;
        return false;
    }
    room_resident_pending = image_id;
    room_resident_pending_load = at_load;
    return true;
}

template <class P>
bool TextureCache<P>::GuestRangeResident(DAddr addr, u64 size) {
#if defined(__linux__) || defined(__ANDROID__)
    static const u64 host_page = [] {
        const long value = sysconf(_SC_PAGESIZE);
        return value > 0 ? static_cast<u64>(value) : u64{4096};
    }();
    constexpr u64 Page = Core::DEVICE_PAGESIZE;
    const auto run_resident = [this](const u8* begin, u64 bytes) {
        const uintptr_t start = reinterpret_cast<uintptr_t>(begin) & ~(host_page - 1);
        const uintptr_t stop =
            (reinterpret_cast<uintptr_t>(begin) + bytes + host_page - 1) & ~(host_page - 1);
        resident_pages.assign((stop - start) / host_page, 0);
        if (mincore(reinterpret_cast<void*>(start), stop - start, resident_pages.data()) != 0) {
            return false;
        }
        return std::all_of(resident_pages.begin(), resident_pages.end(),
                           [](unsigned char v) { return (v & 1) != 0; });
    };
    const u64 begin = addr & ~(Page - 1);
    const u64 end = Common::AlignUp(addr + size, Page);
    const u8* run_begin = nullptr;
    u64 run_bytes = 0;
    for (u64 address = begin; address < end; address += Page) {
        const u8* const host = device_memory.GetPointer<u8>(address);
        if (host == nullptr) {
            return false;
        }
        if (run_bytes != 0 && host == run_begin + run_bytes) {
            run_bytes += Page;
            continue;
        }
        if (run_bytes != 0 && !run_resident(run_begin, run_bytes)) {
            return false;
        }
        run_begin = host;
        run_bytes = Page;
    }
    return run_bytes != 0 && run_resident(run_begin, run_bytes);
#else
    (void)addr;
    (void)size;
    return false;
#endif
}

template <class P>
bool TextureCache<P>::IsDownloadable(const ImageBase& image) const noexcept {
    if (!image.IsSafeGpuCopy() || True(image.flags & (ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels))) {
        return false;
    }
    if (image.info.num_samples == 1) {
        return true;
    }
    if constexpr (P::HAS_MSAA_DOWNLOADS) {
        return runtime.CanDownloadMsaa(image.info);
    } else {
        return false;
    }
}

template <class P>
void TextureCache<P>::DownloadMemory(DAddr cpu_addr, size_t size) {
    boost::container::small_vector<ImageId, 16> images;
    ForEachImageInRegion(cpu_addr, size, [this, &images](ImageId image_id, ImageBase& image) {
        if (!IsDownloadable(image)) {
            return;
        }
        image.flags &= ~ImageFlagBits::GpuModified;
        images.push_back(image_id);
    });
    if (images.empty()) {
        return;
    }
    std::ranges::sort(images, [this](ImageId lhs, ImageId rhs) {
        return slot_images[lhs].modification_tick < slot_images[rhs].modification_tick;
    });
    // Record the copies of a batch, wait for the GPU once, then swizzle in modification order
    // (the copies only read, so they do not depend on each other). A batch is capped so the
    // staging memory held at once stays bounded.
    constexpr size_t MaxBatchBytes = 64_MiB;
    using Map = decltype(runtime.DownloadStagingBuffer(size_t{}));
    using Copies = decltype(FullDownloadCopies(std::declval<const ImageInfo&>()));
    struct Pending {
        ImageId image_id;
        Map map;
        Copies copies;
    };
    boost::container::small_vector<Pending, 16> pending;
    size_t pending_bytes = 0;
    const auto flush_pending = [&] {
        if (pending.empty()) {
            return;
        }
        runtime.Finish();
        for (Pending& entry : pending) {
            Image& image = slot_images[entry.image_id];
            Common::Nx2OurWrites::Scope writer{WriterTag("download for a guest read", image)};
            SwizzleOwnedPages(image, [&] {
                SwizzleImage(*gpu_memory, image.gpu_addr, image.info, entry.copies,
                             entry.map.mapped_span, swizzle_data_buffer);
            });
            ClearStaleImage(image);
        }
        pending.clear();
        pending_bytes = 0;
    };
    for (const ImageId image_id : images) {
        Image& image = slot_images[image_id];
        if (!pending.empty() && pending_bytes + image.unswizzled_size_bytes > MaxBatchBytes) {
            flush_pending();
        }
        auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes);
        auto copies = FullDownloadCopies(image.info);
        image.DownloadMemory(map, copies);
        if constexpr (requires(Runtime & rt, const ImageBase & base, u64 bytes) {
                          rt.ImageWatchDownload(base, bytes);
                      }) {
            runtime.ImageWatchDownload(image, image.unswizzled_size_bytes, image_id);
        }
        pending_bytes += image.unswizzled_size_bytes;
        pending.push_back(Pending{image_id, map, std::move(copies)});
    }
    flush_pending();
}

template <class P>
std::optional<VideoCore::RasterizerDownloadArea> TextureCache<P>::GetFlushArea(DAddr cpu_addr,
                                                                               u64 size) {
    std::optional<VideoCore::RasterizerDownloadArea> area{};
    ForEachImageInRegion(cpu_addr, size, [&](ImageId, ImageBase& image) {
        if (False(image.flags & ImageFlagBits::GpuModified)) {
            return;
        }
        if (!area) {
            area.emplace();
            area->start_address = cpu_addr;
            area->end_address = cpu_addr + size;
            area->preemtive = true;
        }
        area->start_address = (std::min)(area->start_address, image.cpu_addr);
        area->end_address = (std::max)(area->end_address, image.cpu_addr_end);
        for (auto image_view_id : image.image_view_ids) {
            auto& image_view = slot_image_views[image_view_id];
            image_view.flags |= ImageViewFlagBits::PreemtiveDownload;
        }
        area->preemtive &= image.info.forced_flushed;
        image.info.forced_flushed = true;
    });
    return area;
}

template <class P>
void TextureCache<P>::UnmapMemory(DAddr cpu_addr, size_t size) {
    boost::container::small_vector<ImageId, 16> deleted_images;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
    const bool churn = MapChurn();
    if (churn) [[unlikely]] {
        ++map_churn[1].calls;
        map_churn[1].bytes += size;
    }
    for (const ImageId id : deleted_images) {
        Image& image = slot_images[id];
        if (churn) [[unlikely]] {
            ++(True(image.flags & ImageFlagBits::GpuModified) ? map_churn[1].images_gpu
                                                              : map_churn[1].images_other);
        }
        if constexpr (requires { &Image::ResetTiles; }) {
            // DUFOLIUM_TEST_SPARSE_UNMAP_KEEP: re-creating a sparse image that shares a zeroed
            // block binds every block to it and waits. The image stays; its tiles are brought up
            // to date before its next use.
            if (True(image.flags & ImageFlagBits::SparseTiles) &&
                image.SparseTilesShareZeroBlock() && SparseUnmapKeep()) [[unlikely]] {
                image.flags |= ImageFlagBits::SparseTilesUnmapped;
                continue;
            }
        }
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, id);
        }
        UnregisterImage(id);
        Nx2DeleteReasons::Note(Nx2DeleteReasons::Unmap); // TC_LOG
        DeleteImage(id);
    }
    ClearStale(cpu_addr, size);
    if (!parked_images.empty()) [[unlikely]] {
        InvalidateParked(cpu_addr, size, 7);
    }
}

template <class P>
void TextureCache<P>::UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size) {
    boost::container::small_vector<ImageId, 16> deleted_images;
    ForEachImageInRegionGPU(as_id, gpu_addr, size,
                            [&](ImageId id, Image&) { deleted_images.push_back(id); });
    if (!deleted_images.empty()) {
        VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::Map);
    }
    const bool churn = MapChurn();
    if (churn) [[unlikely]] {
        ++map_churn[0].calls;
        map_churn[0].bytes += size;
    }
    for (const ImageId id : deleted_images) {
        Image& image = slot_images[id];
        if (churn) [[unlikely]] {
            ++(True(image.flags & ImageFlagBits::GpuModified) ? map_churn[0].images_gpu
                                                              : map_churn[0].images_other);
        }
        if (SampleWatch() && sample_watch_keys.contains(image.gpu_addr) &&
            sample_watch_logged < 128) [[unlikely]] {
            ++sample_watch_logged;
            LOG_INFO(HW_GPU, "Watched texture hit by a GPU unmap of {:#x}+{:#x}: {}", gpu_addr,
                     size, WatchDescribe(image));
        }
        if (Traced(image)) [[unlikely]] {
            Trace(image, "GPU map change mark",
                  fmt::format("GPU range {:#x}+{:#x} mapped again or unmapped", gpu_addr, size));
        }
        if (False(image.flags & ImageFlagBits::CpuModified)) {
            image.flags |= ImageFlagBits::CpuModified;
            image.lost_mark_kind = 4;
            if (True(image.flags & ImageFlagBits::Tracked)) {
                UntrackImage(image, id);
            }
        }
        image.dirty_layers.clear(); // all of it
        if (True(image.flags & ImageFlagBits::Remapped)) {
            continue;
        }
        image.flags |= ImageFlagBits::Remapped;
    }
}

template <class P>
bool TextureCache<P>::BlitImage(const Tegra::Engines::Fermi2D::Surface& dst,
                                const Tegra::Engines::Fermi2D::Surface& src,
                                const Tegra::Engines::Fermi2D::Config& copy) {
    // A deferred clear parked before this copy has to land before it: realizing it afterwards
    // starts its clear pass after the copy and wipes what the copy wrote. That is what made
    // a game draw its terrain layer over the scene (#101): the game clears the
    // occlusion depth, blits the scene depth over it, and reads it back during the layer draw.
    // GetFramebufferId only flushes when it creates a framebuffer, so the bug starts on the
    // second frame. Texture cache copies bypass render passes and keep stream order here.
    // Only when the copy proceeds: a rejected blit writes nothing and must not realize the
    // clear ahead of the next draw that consumes it as its load-op. GetBlitImages cannot
    // invalidate the parked clear: framebuffer removal flushes first (RemoveFramebuffers).
    const auto result = GetBlitImages(dst, src, copy);
    if (!result) {
        return false;
    }
    runtime.FlushDeferredClear();
    const BlitImages images = *result;
    const ImageId dst_id = images.dst_id;
    const ImageId src_id = images.src_id;

    PrepareImage(src_id, false, false);
    gpu_write_origin = "blit";
    PrepareImage(dst_id, true, false);
    gpu_write_origin = "copy, storage image or other";

    Image& dst_image = slot_images[dst_id];
    Image& src_image = slot_images[src_id];
    if (True(dst_image.flags & ImageFlagBits::Unbacked)) {
        static u32 logged{};
        if (logged++ < 64) {
            LOG_INFO(HW_GPU, "2D blit into unbacked image {:#x}: dst {:#x} {}x{} from {:#x} {}x{}",
                     dst_image.gpu_addr, dst.Address(), dst.width, dst.height, src.Address(),
                     src.width, src.height);
        }
    }
    bool is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
    bool is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);

    const bool is_resolve = src_image.info.num_samples != 1 && dst_image.info.num_samples == 1;
    if (is_src_rescaled != is_dst_rescaled) {
        if (ImageCanRescale(src_image)) {
            ScaleUp(src_image);
            is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
            if (is_resolve) {
                dst_image.info.rescaleable = true;
                for (const auto& alias : dst_image.aliased_images) {
                    Image& other_image = slot_images[alias.id];
                    other_image.info.rescaleable = true;
                }
            }
        }
        if (ImageCanRescale(dst_image)) {
            ScaleUp(dst_image);
            is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);
        }
    }
    if (is_resolve && (is_src_rescaled != is_dst_rescaled)) {
        // A resolve requires both images to be the same dimensions. Resize down if needed.
        ScaleDown(src_image);
        ScaleDown(dst_image);
        is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
        is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);
    }
    const auto& resolution = Settings::values.resolution_info;
    const auto scale_region = [&](Region2D& region) {
        region.start.x = resolution.ScaleUp(region.start.x);
        region.start.y = resolution.ScaleUp(region.start.y);
        region.end.x = resolution.ScaleUp(region.end.x);
        region.end.y = resolution.ScaleUp(region.end.y);
    };

    // TODO: Deduplicate
    const std::optional src_base = src_image.TryFindBase(src.Address());
    const SubresourceRange src_range{.base = src_base.value(), .extent = {1, 1}};
    const ImageViewInfo src_view_info(ImageViewType::e2D, images.src_format, src_range);
    const auto [src_framebuffer_id, src_view_id] = RenderTargetFromImage(src_id, src_view_info);
    const auto [src_samples_x, src_samples_y] = SamplesLog2(src_image.info.num_samples);
    Region2D src_region{
        Offset2D{.x = copy.src_x0 >> src_samples_x, .y = copy.src_y0 >> src_samples_y},
        Offset2D{.x = copy.src_x1 >> src_samples_x, .y = copy.src_y1 >> src_samples_y},
    };
    if (is_src_rescaled) {
        scale_region(src_region);
    }

    const std::optional dst_base = dst_image.TryFindBase(dst.Address());
    const SubresourceRange dst_range{.base = dst_base.value(), .extent = {1, 1}};
    const ImageViewInfo dst_view_info(ImageViewType::e2D, images.dst_format, dst_range);
    const auto [dst_framebuffer_id, dst_view_id] = RenderTargetFromImage(dst_id, dst_view_info);
    const auto [dst_samples_x, dst_samples_y] = SamplesLog2(dst_image.info.num_samples);
    Region2D dst_region{
        Offset2D{.x = copy.dst_x0 >> dst_samples_x, .y = copy.dst_y0 >> dst_samples_y},
        Offset2D{.x = copy.dst_x1 >> dst_samples_x, .y = copy.dst_y1 >> dst_samples_y},
    };
    if (is_dst_rescaled) {
        scale_region(dst_region);
    }

    // Always call this after src_framebuffer_id was queried, as the address might be invalidated.
    Framebuffer* const dst_framebuffer = &slot_framebuffers[dst_framebuffer_id];
    if constexpr (FRAMEBUFFER_BLITS) {
        // OpenGL blits from framebuffers, not images
        Framebuffer* const src_framebuffer = &slot_framebuffers[src_framebuffer_id];
        runtime.BlitFramebuffer(dst_framebuffer, src_framebuffer, dst_region, src_region,
                                copy.filter, copy.operation);
    } else {
        // Vulkan can blit images, but it lacks format reinterpretations
        // Provide a framebuffer in case it's necessary
        ImageView& dst_view = slot_image_views[dst_view_id];
        ImageView& src_view = slot_image_views[src_view_id];
        runtime.BlitImage(dst_framebuffer, dst_view, src_view, dst_region, src_region, copy.filter,
                          copy.operation);
    }
    return true;
}

template <class P>
std::optional<VideoCore::GameDlssProbe> TextureCache<P>::ProbeGameDlssOutput(
    const Tegra::Engines::Fermi2D::Surface& dst, const Tegra::Engines::Fermi2D::Surface& src) {
    if constexpr (FRAMEBUFFER_BLITS) {
        return std::nullopt;
    } else {
        const Tegra::Engines::Fermi2D::Config copy{
            .operation = Tegra::Engines::Fermi2D::Operation::SrcCopy,
            .filter = Tegra::Engines::Fermi2D::Filter::Point,
            .must_accelerate = true,
            .dst_x0 = 0,
            .dst_y0 = 0,
            .dst_x1 = static_cast<s32>(dst.width),
            .dst_y1 = static_cast<s32>(dst.height),
            .src_x0 = 0,
            .src_y0 = 0,
            .src_x1 = static_cast<s32>(src.width),
            .src_y1 = static_cast<s32>(src.height),
        };
        const auto result = GetBlitImages(dst, src, copy);
        if (!result) {
            return std::nullopt;
        }
        const ImageId dst_id = result->dst_id;
        const ImageId src_id = result->src_id;
        PrepareImage(src_id, false, false);
        PrepareImage(dst_id, false, false);
        for (const ImageId id : {src_id, dst_id}) {
            // The network runs only at the game's own resolution.
            if (slot_images[id].info.num_samples != 1 ||
                True(slot_images[id].flags & ImageFlagBits::Rescaled)) {
                return std::nullopt;
            }
        }
        const auto view = [&](ImageId id, const Tegra::Engines::Fermi2D::Surface& surface,
                              PixelFormat format) -> std::optional<ImageViewId> {
            const std::optional base = slot_images[id].TryFindBase(surface.Address());
            if (!base) {
                return std::nullopt;
            }
            const SubresourceRange range{.base = *base, .extent = {1, 1}};
            return FindOrEmplaceImageView(id, ImageViewInfo(ImageViewType::e2D, format, range));
        };
        const auto src_view = view(src_id, src, result->src_format);
        const auto dst_view = view(dst_id, dst, result->dst_format);
        if (!src_view || !dst_view) {
            return std::nullopt;
        }
        return runtime.ProbeGameDlssOutput(slot_image_views[*src_view],
                                           slot_image_views[*dst_view]);
    }
}

template <class P>
bool TextureCache<P>::TemporalUpscale(const Tegra::Engines::Fermi2D::Surface& dst,
                                      const Tegra::Engines::Fermi2D::Surface& src,
                                      const Tegra::Engines::Fermi2D::Surface& motion_vectors,
                                      const Tegra::Texture::TICEntry* depth,
                                      std::array<f32, 2> jitter, std::array<f32, 2> motion_scale,
                                      bool use_history) {
    if constexpr (FRAMEBUFFER_BLITS) {
        return false;
    } else {
        const Tegra::Engines::Fermi2D::Config copy{
            .operation = Tegra::Engines::Fermi2D::Operation::SrcCopy,
            .filter = Tegra::Engines::Fermi2D::Filter::Bilinear,
            .must_accelerate = true,
            .dst_x0 = 0,
            .dst_y0 = 0,
            .dst_x1 = static_cast<s32>(dst.width),
            .dst_y1 = static_cast<s32>(dst.height),
            .src_x0 = 0,
            .src_y0 = 0,
            .src_x1 = static_cast<s32>(src.width),
            .src_y1 = static_cast<s32>(src.height),
        };
        const auto result = GetBlitImages(dst, src, copy);
        if (!result) {
            return false;
        }
        const auto& motion_surface = use_history ? motion_vectors : src;
        const ImageInfo motion_info(motion_surface);
        has_deleted_images = false;
        const ImageId motion_id =
            FindOrInsertImage(motion_info, motion_surface.Address(), RelaxedOptions{});
        // The depth only feeds NVIDIA DLSS and FSR 3.1 (looked up only when they can run); without
        // it the stand-in runs.
        ImageId depth_id{};
        if (use_history && depth && motion_id && runtime.WantsTemporalUpscaleDepth()) {
            depth_id = FindOrInsertImage(ImageInfo(*depth), depth->Address(), RelaxedOptions{});
            if (!depth_id) {
                return false;
            }
        }
        if (has_deleted_images || !motion_id) {
            return false;
        }
        const ImageId dst_id = result->dst_id;
        const ImageId src_id = result->src_id;
        PrepareImage(src_id, false, false);
        PrepareImage(motion_id, false, false);
        PrepareImage(dst_id, true, false);
        if (depth_id) {
            PrepareImage(depth_id, false, false);
            if (slot_images[depth_id].info.num_samples != 1 ||
                slot_images[depth_id].info.format != PixelFormat::D32_FLOAT) {
                return false;
            }
        }
        for (const ImageId id : {src_id, motion_id, dst_id}) {
            if (slot_images[id].info.num_samples != 1) {
                return false;
            }
        }
        // With resolution scaling, bring the images that can follow to the same scale, as BlitImage
        // does; the stand-in reads each image at its own size, so any left behind still work.
        const auto rescaled = [&](ImageId id) {
            return True(slot_images[id].flags & ImageFlagBits::Rescaled);
        };
        if (rescaled(src_id) || rescaled(motion_id) || rescaled(dst_id) ||
            (depth_id && rescaled(depth_id))) {
            for (const ImageId id : {src_id, motion_id, dst_id, depth_id}) {
                if (id && !rescaled(id) && ImageCanRescale(slot_images[id])) {
                    ScaleUp(slot_images[id]);
                }
            }
        }
        // FSR 3.1 reads colour, motion and depth texel for texel: all at the colour's scale.
        if (depth_id && (rescaled(depth_id) != rescaled(src_id) ||
                         rescaled(motion_id) != rescaled(src_id))) {
            return false;
        }
        const Extent3D src_size = slot_images[src_id].info.size;
        if (src_size.width != src.width || src_size.height != src.height) {
            return false;
        }
        const std::array<u32, 2> render_size =
            rescaled(src_id)
                ? std::array{Settings::values.resolution_info.ScaleUp(src_size.width),
                             Settings::values.resolution_info.ScaleUp(src_size.height)}
                : std::array{src_size.width, src_size.height};
        // The jitter is in the input's guest pixels.
        if (rescaled(src_id)) {
            const f32 factor = Settings::values.resolution_info.up_factor;
            jitter = {jitter[0] * factor, jitter[1] * factor};
        }
        const auto view = [&](ImageId id, const Tegra::Engines::Fermi2D::Surface& surface,
                              PixelFormat format) -> std::optional<std::pair<FramebufferId, ImageViewId>> {
            const std::optional base = slot_images[id].TryFindBase(surface.Address());
            if (!base) {
                return std::nullopt;
            }
            const SubresourceRange range{.base = *base, .extent = {1, 1}};
            return RenderTargetFromImage(id, ImageViewInfo(ImageViewType::e2D, format, range));
        };
        const auto src_view = view(src_id, src, result->src_format);
        const auto motion_view = view(motion_id, motion_surface, motion_info.format);
        const auto dst_view = view(dst_id, dst, result->dst_format);
        if (!src_view || !motion_view || !dst_view) {
            return false;
        }
        ImageViewId depth_view{};
        if (depth_id) {
            if (const std::optional base = slot_images[depth_id].TryFindBase(depth->Address())) {
                const SubresourceRange range{.base = *base, .extent = {1, 1}};
                depth_view = FindOrEmplaceImageView(
                    depth_id, ImageViewInfo(ImageViewType::e2D, PixelFormat::D32_FLOAT, range));
            }
            if (!depth_view) {
                return false;
            }
        }
        // After the views: creating them may reallocate the framebuffer slots.
        Framebuffer* const dst_framebuffer = &slot_framebuffers[dst_view->first];
        return runtime.TemporalUpscale(
            dst_framebuffer, slot_image_views[dst_view->second], slot_image_views[src_view->second],
            slot_image_views[motion_view->second],
            depth_view ? &slot_image_views[depth_view] : nullptr, render_size, jitter,
            motion_scale, use_history);
    }
}

template <class P>
std::pair<typename P::ImageView*, bool> TextureCache<P>::TryFindFramebufferImageView(
    const Tegra::FramebufferConfig& config, DAddr cpu_addr) {
    // TODO: Properly implement this
    const auto it = page_table.find(cpu_addr >> DUFOLIUM_PAGEBITS);
    if (it == page_table.end()) {
        return {};
    }
    const auto view_format = [&]() {
        switch (config.pixel_format) {
        case Service::android::PixelFormat::Rgb565:
            return PixelFormat::R5G6B5_UNORM;
        case Service::android::PixelFormat::Bgra8888:
            return PixelFormat::B8G8R8A8_UNORM;
        default:
            return PixelFormat::A8B8G8R8_UNORM;
        }
    }();

    const auto& image_map_ids = it->second;
    boost::container::small_vector<ImageId, 4> valid_image_ids;
    for (const ImageMapId map_id : image_map_ids) {
        const ImageMapView& map = slot_map_views[map_id];
        const ImageBase& image = slot_images[map.image_id];
        if (image.cpu_addr != cpu_addr) {
            continue;
        }
        if (image.image_view_ids.empty()) {
            continue;
        }
        if (!VideoCore::Surface::IsViewCompatible(image.info.format, view_format, false, true)) {
            static u32 rejected_alias_count{};
            if (NativeDrawDiagnostics() && rejected_alias_count++ < 8) {
                LOG_WARNING(HW_GPU, "Ignoring incompatible framebuffer alias: address={:#x}, image={}, view={}",
                            cpu_addr, image.info.format, view_format);
            }
            continue;
        }
        valid_image_ids.push_back(map.image_id);
    }

    const auto GetImageViewForFramebuffer = [&](ImageId image_id) {
        ImageViewInfo info{ImageViewType::e2D, view_format};
        if (config.blending == Tegra::BlendMode::Opaque) {
            info.x_source = static_cast<u8>(SwizzleSource::R);
            info.y_source = static_cast<u8>(SwizzleSource::G);
            info.z_source = static_cast<u8>(SwizzleSource::B);
            info.w_source = static_cast<u8>(SwizzleSource::OneFloat);
        }
        return std::make_pair(&slot_image_views[FindOrEmplaceImageView(image_id, info)],
                              slot_images[image_id].IsRescaled());
    };

    if (valid_image_ids.size() == 1) [[likely]] {
        return GetImageViewForFramebuffer(valid_image_ids.front());
    }

    if (valid_image_ids.size() > 0) [[unlikely]] {
        auto most_recent = std::ranges::max_element(valid_image_ids, [&](auto a, auto b) {
            return slot_images[a].modification_tick < slot_images[b].modification_tick;
        });
        return GetImageViewForFramebuffer(*most_recent);
    }

    return {};
}

template <class P>
bool TextureCache<P>::HasUncommittedFlushes() const noexcept {
    return !uncommitted_downloads.empty();
}

template <class P>
bool TextureCache<P>::HasAsyncFlushWork() const noexcept {
    return !uncommitted_downloads.empty() || !uncommitted_async_buffers.empty();
}

template <class P>
bool TextureCache<P>::ShouldWaitAsyncFlushes() const noexcept {
    return !committed_downloads.empty() && !committed_downloads.front().empty();
}

template <class P>
void TextureCache<P>::CommitAsyncFlushes() {
    // This is intentionally passing the value by copy
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        auto& download_ids = uncommitted_downloads;
        const size_t redundant_images = DeduplicatePendingImageDownloads(download_ids, slot_images);
        if (download_ids.empty()) {
            committed_downloads.emplace_back(std::move(uncommitted_downloads));
            uncommitted_downloads.clear();
            async_buffers.emplace_back(std::move(uncommitted_async_buffers));
            uncommitted_async_buffers.clear();
            return;
        }
        size_t total_size_bytes = 0;
        size_t last_async_buffer_id = uncommitted_async_buffers.size();
        bool any_none_dma = false;
        for (PendingDownload& download_info : download_ids) {
            if (download_info.is_swizzle) {
                total_size_bytes +=
                    Common::AlignUp(download_info.GetImage(slot_images).unswizzled_size_bytes, 64);
                any_none_dma = true;
                download_info.async_buffer_id = last_async_buffer_id;
            }
        }

        if (any_none_dma) {
            if (NativeDrawDiagnostics() && total_size_bytes >= 64_MiB) {
                LOG_WARNING(HW_GPU, "Large image readback batch: bytes={}, entries={}, duplicates_removed={}, submitted_batches={}, retained_buffers={}",
                            total_size_bytes, download_ids.size(), redundant_images,
                            committed_downloads.size(), async_buffers_death_ring.size());
                size_t traced_images = 0;
                for (const auto& download : download_ids) {
                    if (!download.is_swizzle || traced_images++ >= 8) continue;
                    const auto& image = download.GetImage(slot_images);
                    LOG_WARNING(HW_GPU, "Readback image: gpu={:#x}, cpu={:#x}, format={}, size={}x{}x{}, levels={}, layers={}, layer_stride={}, guest_bytes={}, download_bytes={}",
                                image.gpu_addr, image.cpu_addr, image.info.format,
                                image.info.size.width, image.info.size.height, image.info.size.depth,
                                image.info.resources.levels, image.info.resources.layers,
                                image.info.layer_stride, image.guest_size_bytes, image.unswizzled_size_bytes);
                }
            }
            auto download_map = runtime.DownloadStagingBuffer(total_size_bytes, true);
            for (const PendingDownload& download_info : download_ids) {
                if (download_info.is_swizzle) {
                    Image& image = download_info.GetImage(slot_images);
                    const auto copies = FullDownloadCopies(image.info);
                    image.DownloadMemory(download_map, copies);
                    download_map.offset += Common::AlignUp(image.unswizzled_size_bytes, 64);
                }
            }
            uncommitted_async_buffers.emplace_back(download_map);
        }

        async_buffers.emplace_back(std::move(uncommitted_async_buffers));
        uncommitted_async_buffers.clear();
    }
    committed_downloads.emplace_back(std::move(uncommitted_downloads));
    uncommitted_downloads.clear();
}

template <class P>
void TextureCache<P>::PopAsyncFlushes() {
    if (committed_downloads.empty()) {
        return;
    }
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        const auto& download_ids = committed_downloads.front();
        if (download_ids.empty()) {
            committed_downloads.pop_front();
            async_buffers.pop_front();
            return;
        }
        auto download_map = std::move(async_buffers.front());
        for (size_t i = download_ids.size(); i > 0; i--) {
            auto& download_info = download_ids[i - 1];
            auto& download_buffer = download_map[download_info.async_buffer_id];
            if (download_info.is_swizzle) {
                const ImageBase& image = download_info.GetImage(slot_images);
                const auto copies = FullDownloadCopies(image.info);
                download_buffer.offset -= Common::AlignUp(image.unswizzled_size_bytes, 64);
                std::span<u8> download_span =
                    download_buffer.mapped_span.subspan(download_buffer.offset);
                Common::Nx2OurWrites::Scope writer{WriterTag("async download", image)};
                SwizzleOwnedPages(image, [&] {
                    SwizzleImage(*gpu_memory, image.gpu_addr, image.info, copies, download_span,
                                 swizzle_data_buffer);
                });
                ClearStaleImage(image);
            } else {
                const BufferDownload& buffer_info = slot_buffer_downloads[download_info.object_id];
                std::span<u8> download_span =
                    download_buffer.mapped_span.subspan(download_buffer.offset);
                Common::Nx2OurWrites::Scope writer{Common::Nx2OurWrites::Tag{
                    .kind = "texture cache buffer download", .gpu_addr = buffer_info.address}};
                gpu_memory->WriteBlockUnsafe(buffer_info.address, download_span.data(),
                                             buffer_info.size);
                ClearStaleGpu(buffer_info.address, buffer_info.size);
                slot_buffer_downloads.erase(download_info.object_id);
            }
        }
        for (auto& download_buffer : download_map) {
            async_buffers_death_ring.emplace_back(download_buffer);
        }
        committed_downloads.pop_front();
        async_buffers.pop_front();
    } else {
        const auto& download_ids = committed_downloads.front();
        if (download_ids.empty()) {
            committed_downloads.pop_front();
            return;
        }
        size_t total_size_bytes = 0;
        for (const PendingDownload& download_info : download_ids) {
            if (download_info.is_swizzle) {
                total_size_bytes += download_info.GetImage(slot_images).unswizzled_size_bytes;
            }
        }
        auto download_map = runtime.DownloadStagingBuffer(total_size_bytes);
        const size_t original_offset = download_map.offset;
        for (const PendingDownload& download_info : download_ids) {
            if (!download_info.is_swizzle) {
                continue;
            }
            Image& image = download_info.GetImage(slot_images);
            const auto copies = FullDownloadCopies(image.info);
            image.DownloadMemory(download_map, copies);
            download_map.offset += image.unswizzled_size_bytes;
        }
        // Wait for downloads to finish
        runtime.Finish();
        download_map.offset = original_offset;
        std::span<u8> download_span = download_map.mapped_span;
        for (const PendingDownload& download_info : download_ids) {
            if (!download_info.is_swizzle) {
                continue;
            }
            const ImageBase& image = download_info.GetImage(slot_images);
            const auto copies = FullDownloadCopies(image.info);
            Common::Nx2OurWrites::Scope writer{WriterTag("async download", image)};
            SwizzleOwnedPages(image, [&] {
                SwizzleImage(*gpu_memory, image.gpu_addr, image.info, copies, download_span,
                             swizzle_data_buffer);
            });
            ClearStaleImage(image);
            download_map.offset += image.unswizzled_size_bytes;
            download_span = download_span.subspan(image.unswizzled_size_bytes);
        }
        committed_downloads.pop_front();
    }
}

template <class P>
ImageId TextureCache<P>::DmaImageId(const Tegra::DMA::ImageOperand& operand, bool is_upload) {
    const ImageInfo dst_info(operand);
    const ImageId dst_id = FindDMAImage(dst_info, operand.address);
    const bool churn = MapChurn() || SampleWatch() || TraceFormat() != 0;
    const size_t side = is_upload ? 0 : 4;
    const auto note = [&](size_t kind, const char* text) {
        if (!churn) [[likely]] {
            return;
        }
        ++dma_counts[side + kind];
        if (dst_id && Traced(slot_images[dst_id])) {
            Trace(slot_images[dst_id], is_upload ? "DMA buffer->image" : "DMA image->buffer",
                  fmt::format("at {:#x}: {}", operand.address, text));
        }
        if (dst_id && SampleWatch() && sample_watch_logged < 128 &&
            sample_watch_keys.contains(slot_images[dst_id].gpu_addr)) {
            ++sample_watch_logged;
            LOG_INFO(HW_GPU, "Watched texture {} by a DMA copy at {:#x} ({}): {}",
                     is_upload ? "written" : "read", operand.address, text,
                     WatchDescribe(slot_images[dst_id]));
        }
    };
    if (!dst_id) {
        note(0, "no image");
        return NULL_IMAGE_ID;
    }
    auto& image = slot_images[dst_id];
    if (False(image.flags & ImageFlagBits::GpuModified)) {
        // No need to waste time on an image that's synced with guest
        note(1, "through guest memory");
        return NULL_IMAGE_ID;
    }
    if (image.info.type == ImageType::e3D) {
        // Don't accelerate 3D images.
        note(2, "through guest memory, 3D");
        return NULL_IMAGE_ID;
    }
    if (!is_upload && !image.info.dma_downloaded) {
        // Force a full sync.
        image.info.dma_downloaded = true;
        note(2, "through guest memory, first download");
        return NULL_IMAGE_ID;
    }
    const auto base = image.TryFindBase(operand.address);
    if (!base) {
        note(2, "through guest memory, no base");
        return NULL_IMAGE_ID;
    }
    note(3, "on the host image only, guest memory not written");
    return dst_id;
}

template <class P>
bool TextureCache<P>::IsRescaling() const noexcept {
    return is_rescaling;
}

template <class P>
bool TextureCache<P>::IsRescaling(const ImageViewBase& image_view) const noexcept {
    if (image_view.type == ImageViewType::Buffer) {
        return false;
    }
    const ImageBase& image = slot_images[image_view.image_id];
    return True(image.flags & ImageFlagBits::Rescaled);
}

template <class P>
bool TextureCache<P>::IsRegionGpuModified(DAddr addr, size_t size) {
    bool is_modified = false;
    ForEachImageInRegion(addr, size, [&is_modified](ImageId, ImageBase& image) {
        if (False(image.flags & ImageFlagBits::GpuModified)) {
            return false;
        }
        is_modified = true;
        return true;
    });
    return is_modified;
}

template <class P>
std::pair<typename TextureCache<P>::Image*, BufferImageCopy> TextureCache<P>::DmaBufferImageCopy(
    const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::BufferOperand& buffer_operand,
    const Tegra::DMA::ImageOperand& image_operand, ImageId image_id, bool modifies_image) {
    const auto [level, base] = PrepareDmaImage(image_id, image_operand.address, modifies_image);
    auto* image = &slot_images[image_id];
    const u32 buffer_size = static_cast<u32>(buffer_operand.pitch * buffer_operand.height);
    const u32 bpp = VideoCore::Surface::BytesPerBlock(image->info.format);
    const auto convert = [old_bpp = image_operand.bytes_per_pixel, bpp](u32 value) {
        return (old_bpp * value) / bpp;
    };
    const u32 base_x = convert(image_operand.params.origin.x.Value());
    const u32 base_y = image_operand.params.origin.y.Value();
    const u32 length_x = convert(copy_info.length_x);
    const u32 length_y = copy_info.length_y;

    const BufferImageCopy copy{
        .buffer_offset = 0,
        .buffer_size = buffer_size,
        .buffer_row_length = convert(buffer_operand.pitch),
        .buffer_image_height = buffer_operand.height,
        .image_subresource =
            {
                .base_level = static_cast<s32>(level),
                .base_layer = static_cast<s32>(base),
                .num_layers = 1,
            },
        .image_offset =
            {
                .x = static_cast<s32>(base_x),
                .y = static_cast<s32>(base_y),
                .z = 0,
            },
        .image_extent =
            {
                .width = length_x,
                .height = length_y,
                .depth = 1,
            },
    };
    return {image, copy};
}

template <class P>
void TextureCache<P>::DownloadImageIntoBuffer(typename TextureCache<P>::Image* image,
                                              typename TextureCache<P>::BufferType buffer,
                                              size_t buffer_offset,
                                              std::span<const VideoCommon::BufferImageCopy> copies,
                                              GPUVAddr address, size_t size) {
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        const BufferDownload new_buffer_download{address, size};
        auto slot = slot_buffer_downloads.insert(new_buffer_download);
        const PendingDownload new_download{false, uncommitted_async_buffers.size(), slot};
        uncommitted_downloads.emplace_back(new_download);
        auto download_map = runtime.DownloadStagingBuffer(size, true);
        uncommitted_async_buffers.emplace_back(download_map);
        std::array buffers{
            buffer,
            download_map.buffer,
        };
        std::array<size_t, 2> buffer_offsets{
            buffer_offset,
            download_map.offset,
        };
        image->DownloadMemory(buffers, buffer_offsets, copies);
    } else {
        image->DownloadMemory(buffer, buffer_offset, copies);
    }
}

template <class P>
void TextureCache<P>::RefreshContents(Image& image, ImageId image_id) {
    if (False(image.flags & ImageFlagBits::CpuModified)) {
        // Only upload modified images
        return;
    }
    const Common::HitchMeter::ScopedSpan span{Common::HitchMeter::Span::TextureUpload};
    Nx2Crumbs::Scope crumb{Nx2Crumbs::Phase::TextureRefresh};
    VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::TextureUpload};
    ++image.upload_count;
    image.upload_frame = frame_tick;
    VideoTraceImage("refreshed from guest memory", image, nullptr);
    if (LostLog()) [[unlikely]] {
        // Log only: this upload reads pages whose last contents were a GPU-written image the
        // collector dropped without a download (the pages still carry that mark).
        static u64 uploads{}, named{};
        static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
        const u64 marked = stale_pages.CountMarked(image.cpu_addr, image.guest_size_bytes);
        if (marked != 0) {
            ++uploads;
            if (named < 8) {
                ++named;
                const DroppedRecord* found = nullptr;
                const u64 kept = (std::min<u64>)(dropped_ring_count, dropped_ring.size());
                for (u64 n = 0; n < kept && found == nullptr; ++n) {
                    const DroppedRecord& record =
                        dropped_ring[(dropped_ring_count - 1 - n) % dropped_ring.size()];
                    if (record.cpu_addr < image.cpu_addr + image.guest_size_bytes &&
                        image.cpu_addr < record.cpu_addr + record.size) {
                        found = &record;
                    }
                }
                LOG_INFO(HW_GPU,
                         "Upload from guest memory over pages of a dropped GPU-written image: "
                         "{:#x}+{:#x} device {:#x} format {} {}x{} levels {}, for {}, {} of {} "
                         "pages carry the mark (all: {}); {}",
                         image.gpu_addr, image.guest_size_bytes, image.cpu_addr,
                         static_cast<u32>(image.info.format), image.info.size.width,
                         image.info.size.height, image.info.resources.levels,
                         refresh_use == 0   ? "a read"
                         : refresh_use == 1 ? "a GPU write"
                         : refresh_use == 2 ? "a new image"
                                            : "other",
                         marked, (image.guest_size_bytes + 4095) >> 12,
                         stale_pages.IsAll(image.cpu_addr, image.guest_size_bytes)
                             ? "yes, left undefined unless contents are kept"
                             : "no, uploaded",
                         found != nullptr
                             ? fmt::format("newest dropped image there: {:#x}+{:#x} format {} "
                                           "{}x{}, {}, pass {}, written {} frames before the "
                                           "drop, read since {}, dropped {} frames ago",
                                           found->gpu_addr, found->size, found->format,
                                           found->width, found->height, found->reason,
                                           found->pass, found->written_before,
                                           found->read_since ? "yes" : "no",
                                           frame_tick - found->frame)
                             : std::string{"dropped image not among the last 4,096"});
            }
        }
        if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
            LOG_INFO(HW_GPU,
                     "Images made or refreshed from guest memory over pages of a GPU-written "
                     "image dropped without a download in 10 s: {} (must be 0)",
                     uploads);
            uploads = named = 0;
            next_log = now + std::chrono::seconds{10};
        }
    }
    if (Traced(image)) [[unlikely]] {
        static constexpr std::array uses{"a read", "a GPU write", "a new image", "other"};
        Trace(image, "upload from guest memory",
              fmt::format("for {}; last GPU write: {}, {} frames ago; samples {}",
                          uses[(std::min<size_t>)(refresh_use, 3)],
                          image.last_gpu_write_origin != nullptr ? image.last_gpu_write_origin
                                                                 : "none recorded",
                          frame_tick - (std::min)(frame_tick, image.gpu_write_frame),
                          image.info.num_samples));
    }
    // DUFOLIUM_TEST_UPLOAD_HOLES=1 (log only, off when unset or 0): of uploads of 64 KiB and up,
    // how many bytes are read from guest pages the host holds no page for (never written or
    // punched). They read as zero, and the read commits a fresh page of game RAM for each.
    static const bool upload_holes = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_UPLOAD_HOLES");
        const bool on = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(HW_GPU, "Upload hole meter: {} (DUFOLIUM_TEST_UPLOAD_HOLES={})",
                 on ? "on" : "off", value != nullptr ? value : "unset");
        return on;
    }();
    if (upload_holes && image.guest_size_bytes >= (u64{64} << 10)) [[unlikely]] {
        struct HoleMeter {
            u64 uploads{}, bytes{}, hole_bytes{}, hole_uploads{}, all_hole{}, ns{}, not_checked{};
            std::chrono::steady_clock::time_point next_log{};
        };
        static HoleMeter meter;
        const auto start = std::chrono::steady_clock::now();
        // Only a GPU range that is one device run starting at cpu_addr matches what the upload
        // reads; others are counted apart (not checked).
        const bool same_range =
            False(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::Remapped)) &&
            gpu_memory->IsContinuousRange(image.gpu_addr, image.guest_size_bytes) &&
            gpu_memory->GpuToCpuAddress(image.gpu_addr) == std::optional<DAddr>{image.cpu_addr};
        const u64 holes =
            same_range ? device_memory.BackingHoleBytes(image.cpu_addr, image.guest_size_bytes)
                       : 0;
        const auto stop = std::chrono::steady_clock::now();
        meter.not_checked += same_range ? 0 : 1;
        ++meter.uploads;
        meter.bytes += image.guest_size_bytes;
        meter.hole_bytes += holes;
        meter.hole_uploads += holes != 0 ? 1 : 0;
        meter.all_hole += holes >= image.guest_size_bytes ? 1 : 0;
        meter.ns += static_cast<u64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count());
        if (meter.next_log == std::chrono::steady_clock::time_point{}) {
            meter.next_log = stop + std::chrono::seconds{10};
        } else if (stop >= meter.next_log) {
            LOG_INFO(HW_GPU,
                     "Upload holes in 10 s (DUFOLIUM_TEST_UPLOAD_HOLES): {} uploads of 64 KiB and "
                     "up, {} MiB; {} read never-held pages, {} MiB of them ({} entirely); "
                     "{} not checked (GPU range not one device run at the image's address); "
                     "checked in {} ms",
                     meter.uploads, meter.bytes >> 20, meter.hole_uploads, meter.hole_bytes >> 20,
                     meter.all_hole, meter.not_checked, meter.ns / 1'000'000);
            meter = HoleMeter{};
            meter.next_log = stop + std::chrono::seconds{10};
        }
    }
    if (BackingCheck()) [[unlikely]] {
        ++backing_checked;
        DAddr first = 0;
        const u64 stale = device_memory.StaleBackingPages(image.cpu_addr, image.guest_size_bytes,
                                                          &first);
        if (stale != 0) {
            ++backing_stale_uploads;
            backing_stale_pages += stale;
            if (backing_logged < 64) {
                ++backing_logged;
                LOG_WARNING(HW_GPU,
                            "Image uploaded from OLD memory: {} of {} device pages no longer "
                            "point at what the game maps there (first at device {:#x}): {}",
                            stale, (image.guest_size_bytes + 4095) / 4096, first,
                            WatchDescribe(image));
            }
        }
    }
    if (SampleWatch() && sample_watch_keys.contains(image.gpu_addr) &&
        sample_watch_logged < 128) [[unlikely]] {
        ++sample_watch_logged;
        LOG_INFO(HW_GPU, "Watched texture uploaded from guest memory{}: {}",
                 True(image.flags & ImageFlagBits::GpuModified) ? " OVER GPU-WRITTEN CONTENTS"
                                                                : "",
                 WatchDescribe(image));
    }

    // DUFOLIUM_GPU_WRITE_LOST_LOG=1 (log only): the loss itself. An image still GPU-modified
    // (drawn into and never copied back) is about to be uploaded from guest memory, so what the
    // GPU drew is replaced by guest bytes. The marks counted in WriteMemory only matter when the
    // image is used again and reaches this point. Must be 0 for a clean picture.
    static const bool upload_lost_log = [] {
        const char* const value = std::getenv("DUFOLIUM_GPU_WRITE_LOST_LOG");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "GPU-drawn images uploaded from guest memory are logged: {} "
                         "(DUFOLIUM_GPU_WRITE_LOST_LOG)",
                 enabled ? "on" : "off (default)");
        return enabled;
    }();
    if (upload_lost_log && True(image.flags & ImageFlagBits::GpuModified)) [[unlikely]] {
        static u64 lost{}, named{};
        static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
        ++lost;
        // By class (format, size, layers, levels): count, bytes, the shortest time since the GPU
        // last drew into one, and how many had been read since that draw.
        struct LostClass {
            u64 count{};
            u64 bytes{};
            u64 min_since_draw{~u64{0}};
            u64 read_since{};
            std::array<u64, 5> marks{}; ///< by ImageBase::lost_mark_kind
            std::array<u64, 4> uses{};  ///< by refresh_use
        };
        static std::map<std::array<u32, 6>, LostClass> classes;
        {
            LostClass& entry = classes[{static_cast<u32>(image.info.format), image.info.size.width,
                                        image.info.size.height, image.info.size.depth,
                                        static_cast<u32>(image.info.resources.layers),
                                        static_cast<u32>(image.info.resources.levels)}];
            ++entry.count;
            entry.bytes += image.guest_size_bytes;
            entry.min_since_draw =
                (std::min)(entry.min_since_draw,
                           frame_tick - (std::min)(frame_tick, image.gpu_write_frame));
            entry.read_since += image.read_since_gpu_write ? 1 : 0;
            ++entry.marks[(std::min<size_t>)(image.lost_mark_kind, 4)];
            ++entry.uses[(std::min<size_t>)(refresh_use, 3)];
        }
        if (named < 4) {
            ++named;
            LOG_INFO(HW_GPU,
                     "GPU-drawn image uploaded from guest memory: {} bytes {}x{} format {} "
                     "downloadable {}, last drawn {} frames ago",
                     image.cpu_addr_end - image.cpu_addr, image.info.size.width,
                     image.info.size.height, static_cast<u32>(image.info.format),
                     IsDownloadable(image), frame_tick - image.gpu_write_frame);
        }
        if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
            LOG_INFO(HW_GPU, "GPU-drawn images uploaded from guest memory in 10 s: {} (must be 0)",
                     lost);
            std::vector<std::pair<std::array<u32, 6>, LostClass>> order(classes.begin(),
                                                                         classes.end());
            std::ranges::sort(order, [](const auto& left, const auto& right) {
                return left.second.bytes > right.second.bytes;
            });
            for (size_t n = 0; n < order.size() && n < 8; ++n) {
                const auto& [key, entry] = order[n];
                LOG_INFO(HW_GPU,
                         "GPU-drawn uploads by class {} of {}: format {} {}x{}x{} layers {} levels "
                         "{}: {} uploads, {} KiB, {} read since their last draw, shortest time "
                         "since a draw {} frames; marked by: a write only in shared end pages {}, "
                         "a write in its own pages {}, a write covering it {}, a GPU unmap {}, "
                         "no write {}; uploaded for: a read {}, a GPU write {}, a new image {}, "
                         "other {}",
                         n + 1, order.size(), key[0], key[1], key[2], key[3], key[4], key[5],
                         entry.count, entry.bytes >> 10, entry.read_since, entry.min_since_draw,
                         entry.marks[1], entry.marks[2], entry.marks[3], entry.marks[4],
                         entry.marks[0], entry.uses[0], entry.uses[1], entry.uses[2],
                         entry.uses[3]);
            }
            if (SharedPageKeep()) {
                LOG_INFO(HW_GPU,
                         "Shared page keep: {} marks left out since boot ({} MiB of images)",
                         shared_page_kept, shared_page_kept_bytes >> 20);
            }
            classes.clear();
            lost = named = 0;
            next_log = now + std::chrono::seconds{10};
        }
    }

    image.flags &= ~ImageFlagBits::CpuModified;
    image.upload_mark_kind = image.lost_mark_kind;
    image.lost_mark_kind = 0;
    image.storage_written_levels = 0; // guest bytes are not shader results

    // Images uploaded by layer stay tracked while some of their layers are dirty.
    if (False(image.flags & ImageFlagBits::Tracked)) {
        TrackImage(image, image_id);
    }

    // DUFOLIUM_TEST_IMAGE_SHARE_CONTENT: a shared image whose guest bytes changed gets its own
    // VkImage before the upload (nothing to copy); an unshared one may use a group's instead.
    if (ShareContent()) [[unlikely]] {
        if (image.share_role != 0) {
            ShareRelease(image, false, true);
        } else if (ShareTryAttach(image, image_id)) {
            return;
        }
    }

    // DUFOLIUM_TEST_TEXEL_READ_CENSUS=1 (meter, test only): counts which guest code reads this
    // image's guest copy after the upload, and how long after (core/memory.cpp logs once a
    // minute). Off: one static load.
    static const bool texel_read_census = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_TEXEL_READ_CENSUS");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Texel read census (DUFOLIUM_TEST_TEXEL_READ_CENSUS): {}",
                 on ? "requested" : "off");
        return on;
    }();
    if (texel_read_census && image.cpu_addr < (1ULL << 40) &&
        False(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::SparseLayers |
                             ImageFlagBits::SparseTiles | ImageFlagBits::Unbacked))) [[unlikely]] {
        device_memory.ArmTexelReadCensus(image.cpu_addr, image.guest_size_bytes);
    }

    // Made where a dropped GPU-written image left stale bytes (MarkStale): nothing to upload.
    // Pages the buffer cache wrote on the GPU may hold data written back since: upload those.
    if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed) && image.dirty_layers.empty() &&
        False(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::SparseLayers |
                             ImageFlagBits::SparseTiles | ImageFlagBits::Unbacked)) &&
        stale_pages.IsAll(image.cpu_addr, image.guest_size_bytes)) {
        if (!Tegra::Nx2MayBeGpuWritten(image.cpu_addr, image.guest_size_bytes)) {
            if (!park_upload_guest) {
                image.undefined_frame = (std::max)(frame_tick, u64{1});
                ++tc_stale_skips;
                VideoTraceImage("left undefined", image, "upload skipped");
                tc_stale_skip_bytes += image.guest_size_bytes;
                // DUFOLIUM_TEST_UNDEFINED_FILL=1 (test only): what such an image shows is
                // whatever its memory held. Fill it with the bytes FF 00 FF FF (magenta in
                // 8-bit RGBA) so a read of lost contents shows on any device.
                // =2 fills zeros (what a new memory block holds), =3 fills FF bytes.
                static const int fill = [] {
                    const char* const value = std::getenv("DUFOLIUM_TEST_UNDEFINED_FILL");
                    const int mode =
                        value != nullptr && value[0] >= '1' && value[0] <= '3' ? value[0] - '0' : 0;
                    LOG_INFO(HW_GPU,
                             "Fill images left undefined over dropped contents: {} "
                             "(DUFOLIUM_TEST_UNDEFINED_FILL=0/1/2/3)",
                             mode == 0   ? "off (default)"
                             : mode == 1 ? "bytes FF 00 FF FF"
                             : mode == 2 ? "zeros"
                                         : "FF bytes");
                    return mode;
                }();
                if (fill != 0) [[unlikely]] {
                    constexpr ImageFlagBits Unfit =
                        ImageFlagBits::Converted | ImageFlagBits::AcceleratedUpload |
                        ImageFlagBits::Rescaled | ImageFlagBits::AsynchronousDecode |
                        ImageFlagBits::IsDecoding;
                    if (False(image.flags & Unfit) && image.info.num_samples == 1 &&
                        image.unswizzled_size_bytes != 0) {
                        auto staging = runtime.UploadStagingBuffer(image.unswizzled_size_bytes);
                        const std::span<u8> bytes =
                            staging.mapped_span.first((std::min<size_t>)(
                                staging.mapped_span.size(), image.unswizzled_size_bytes));
                        if (fill == 1) {
                            for (size_t index = 0; index < bytes.size(); ++index) {
                                bytes[index] = (index & 3) == 1 ? u8{0x00} : u8{0xFF};
                            }
                        } else {
                            std::memset(bytes.data(), fill == 2 ? 0x00 : 0xFF, bytes.size());
                        }
                        const auto copies = FullDownloadCopies(image.info);
                        image.UploadMemory(staging, copies);
                        runtime.InsertUploadMemoryBarrier();
                        ++tc_undefined_filled;
                        return;
                    }
                    ++tc_undefined_not_filled;
                }
                runtime.TransitionImageLayout(image);
                return;
            }
            // Parked uploads read guest memory (park_upload_guest). Unmapped pages read as zeros,
            // so such an upload clears to transparent black.
            crumb.Set(Nx2Crumbs::Phase::TextureKeep, static_cast<u32>(image.guest_size_bytes >> 12));
            static u32 keep_logged = 0;
            if (keep_logged < 64) {
                ++keep_logged;
                LOG_INFO(HW_GPU, "Keep image contents: image {} at {:#x}, {} bytes, format {}, {}x{}x{}",
                         keep_logged, image.gpu_addr, image.guest_size_bytes,
                         static_cast<u32>(image.info.format), image.info.size.width,
                         image.info.size.height, image.info.size.depth);
            }
            if (gpu_memory->IsFullyMappedRange(image.gpu_addr, image.guest_size_bytes)) {
                ++tc_keep_uploaded;
            } else {
                ++tc_keep_cleared;
            }
        } else {
            ++tc_stale_gpu_written;
        }
    }

    if (True(image.flags & ImageFlagBits::SparseLayers)) {
        RefreshSparseLayers(image);
        return;
    }
    if (True(image.flags & ImageFlagBits::SparseTiles)) {
        RefreshSparseTiles(image);
        return;
    }
    if (!image.dirty_layers.empty() && UploadWrittenLayers(image)) {
        runtime.InsertUploadMemoryBarrier();
        return;
    }
    image.dirty_layers.clear();

    if (True(image.flags & ImageFlagBits::Unbacked)) {
        // Nothing to upload into (and staging it could take tens of GB).
        runtime.TransitionImageLayout(image);
        return;
    }

    if (image.info.num_samples > 1 && !runtime.CanUploadMSAA()) {
        LOG_WARNING(HW_GPU, "MSAA image uploads are not implemented");
        runtime.TransitionImageLayout(image);
        return;
    }
    if (True(image.flags & ImageFlagBits::AsynchronousDecode)) {
        QueueAsyncDecode(image, image_id);
        return;
    }

    const bool gpu_unswizzle_enabled = Settings::values.gpu_unswizzle_enabled.GetValue();

    if (gpu_unswizzle_enabled &&
        IsPixelFormatBCn(image.info.format) &&
        image.info.type == ImageType::e3D &&
        image.info.resources.levels == 1 &&
        image.info.resources.layers == 1 &&
        MapSizeBytes(image) >= gpu_unswizzle_maxsize &&
        False(image.flags & ImageFlagBits::GpuModified)) {

        load_window_bytes[load_window_index] += image.guest_size_bytes;
        QueueAsyncUnswizzle(image, image_id);
        return;
    }
    ++images_uploaded;
    uploaded_bytes += image.guest_size_bytes;
    load_window_bytes[load_window_index] += image.guest_size_bytes;
    largest_upload = (std::max<u64>)(largest_upload, image.guest_size_bytes);
    if (!UploadInChunks(image)) {
        auto staging = runtime.UploadStagingBuffer(MapSizeBytes(image));
        UploadImageContents(image, staging);
        runtime.InsertUploadMemoryBarrier();
    }
}

template <class P>
bool TextureCache<P>::UploadInChunks(Image& image) {
    // A whole upload of a very large image needs a staging buffer of its full size (rounded up to
    // a power of two: 1 GiB for 600 MiB of data), which can fail when memory is tight.
    // DUFOLIUM_TEST_IMAGE_CHUNK_MIN_MIB=<n> (default off = 64): images of n MiB or more (n from
    // 1 to 63) take this path too, so their staging is one 32 MiB piece at a time instead of a
    // buffer of the whole image (a 40 MiB image rounds up to a 64 MiB staging block).
    static const u64 min_size = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_IMAGE_CHUNK_MIN_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        if (mib >= 1 && mib < 64) {
            LOG_INFO(HW_GPU, "Image chunked uploads from {} MiB: on "
                             "(DUFOLIUM_TEST_IMAGE_CHUNK_MIN_MIB={})", mib, value);
            return mib << 20;
        }
        LOG_INFO(HW_GPU, "Image chunked uploads from 64 MiB: off "
                         "(DUFOLIUM_TEST_IMAGE_CHUNK_MIN_MIB unset, 0 or 64+)");
        return u64{64_MiB};
    }();
    constexpr u64 chunk_size = 32_MiB;
    constexpr ImageFlagBits excluded = ImageFlagBits::Sparse | ImageFlagBits::Converted |
                                       ImageFlagBits::AcceleratedUpload | ImageFlagBits::Unbacked |
                                       ImageFlagBits::TrimmedLevels;
    if (True(image.flags & excluded) || image.info.type != ImageType::e2D ||
        MapSizeBytes(image) < min_size) {
        return false;
    }
    u64 largest_piece = 0;
    u64 skipped_pieces = 0;
    for (u64 offset = 0; offset < image.guest_size_bytes; offset += chunk_size) {
        const std::array range{
            std::pair<u64, u64>{offset, std::min<u64>(offset + chunk_size, image.guest_size_bytes)}};
        const auto plan = PlanUnswizzleImageRows(image.gpu_addr, image.info, range);
        if (!plan.layout_valid) {
            if (offset == 0) {
                return false; // layout not handled: one staging buffer after all
            }
            ++skipped_pieces; // this piece is not uploaded
            continue;
        }
        if (plan.copies.empty()) {
            continue; // padding between levels or layers
        }
        auto staging = runtime.UploadStagingBuffer(plan.total_host_bytes);
        ExecuteUnswizzlePlan(*gpu_memory, plan, staging.mapped_span);
        image.UploadMemory(staging, plan.copies);
        largest_piece = (std::max<u64>)(largest_piece, plan.total_host_bytes);
    }
    runtime.InsertUploadMemoryBarrier();
    if (min_size < 64_MiB && MapSizeBytes(image) < 64_MiB) [[unlikely]] {
        NoteSmallChunkedUpload(image, largest_piece, skipped_pieces);
    }
    return true;
}

template <class P>
void TextureCache<P>::NoteSmallChunkedUpload(const Image& image, u64 largest_piece,
                                              u64 skipped_pieces) {
    // DUFOLIUM_TEST_IMAGE_CHUNK_MIN_MIB: uploads under 64 MiB that the switch sent through the
    // chunk path, with the largest staging piece instead of the whole size, every 10 s.
    ++small_chunk_uploads;
    small_chunk_skipped += skipped_pieces;
    small_chunk_whole_bytes += MapSizeBytes(image);
    small_chunk_largest_piece = (std::max<u64>)(small_chunk_largest_piece, largest_piece);
    const auto now = std::chrono::steady_clock::now();
    if (now - small_chunk_log_time >= std::chrono::seconds{10}) {
        small_chunk_log_time = now;
        LOG_INFO(HW_GPU,
                 "Image chunked uploads under 64 MiB last 10 s: {} uploads, {} MiB whole, "
                 "largest piece {} KiB, pieces skipped (layout not handled) {}",
                 small_chunk_uploads, small_chunk_whole_bytes >> 20,
                 small_chunk_largest_piece >> 10, small_chunk_skipped);
        small_chunk_uploads = small_chunk_whole_bytes = small_chunk_largest_piece = 0;
        small_chunk_skipped = 0;
    }
}

template <class P>
bool TextureCache<P>::UploadsByLayer(const ImageBase& image) const noexcept {
    // Title 1's terrain arrays (8192x8192x68 ASTC, 1.45 GB each) get a few layers streamed in at a
    // time; re-decoding all of them for each took a 2 GiB staging buffer and stalled the GPU.
    if constexpr (requires { &Runtime::AccelerateImageUploadLayers; }) {
        if (True(image.flags & ImageFlagBits::SparseLayers)) {
            return true;
        }
        // DUFOLIUM_TEST_NO_LAYER_UPLOADS=1 (a test): written arrays upload whole again.
        static const bool whole = [] {
            const char* const value = std::getenv("DUFOLIUM_TEST_NO_LAYER_UPLOADS");
            const bool enabled = value != nullptr && value[0] == '1';
            LOG_INFO(HW_GPU, "Uploads of only the written layers of large arrays: {} "
                             "(DUFOLIUM_TEST_NO_LAYER_UPLOADS)",
                     enabled ? "off (a test)" : "on (default)");
            return enabled;
        }();
        if (whole) [[unlikely]] {
            return false;
        }
        if (image.info.type != ImageType::e2D || image.info.resources.layers <= 1 ||
            True(image.flags & (ImageFlagBits::Unbacked | ImageFlagBits::Sparse |
                                ImageFlagBits::Remapped))) {
            return false;
        }
        if (True(image.flags & ImageFlagBits::AcceleratedUpload)) {
            return image.guest_size_bytes >= LayerUploadMinSize;
        }
        // DUFOLIUM_TEST_PLAIN_ARRAY_LAYER_UPLOADS=1: plain 2D colour arrays of 32 MiB or more
        // whose layers are separate guest ranges also upload only their written layers (the
        // plain-format branch of UploadLayers) instead of the whole array.
        static const bool plain = [] {
            const char* const value = std::getenv("DUFOLIUM_TEST_PLAIN_ARRAY_LAYER_UPLOADS");
            const bool enabled = value != nullptr && value[0] == '1';
            LOG_INFO(HW_GPU, "Written-layer uploads of plain colour arrays >= 32 MiB: {}",
                     enabled ? "on (DUFOLIUM_TEST_PLAIN_ARRAY_LAYER_UPLOADS=1)"
                             : "off (default)");
            return enabled;
        }();
        if (!plain) {
            return false;
        }
        constexpr ImageFlagBits excluded = ImageFlagBits::Converted |
                                           ImageFlagBits::TrimmedLevels |
                                           ImageFlagBits::AsynchronousDecode |
                                           ImageFlagBits::Rescaled;
        return image.guest_size_bytes >= (u64{32} << 20) && False(image.flags & excluded) &&
               !image.info.is_sparse && image.info.num_samples == 1 &&
               image.info.size.depth == 1 && image.host_level_offset == 0 &&
               VideoCore::Surface::GetFormatType(image.info.format) ==
                   VideoCore::Surface::SurfaceType::ColorTexture &&
               image.info.layer_stride == CalculateLayerStride(image.info);
    } else {
        return false;
    }
}

template <class P>
void TextureCache<P>::MarkLayersWritten(Image& image, DAddr cpu_addr, size_t size) {
    if (True(image.flags & ImageFlagBits::CpuModified) && image.dirty_layers.empty()) {
        return; // all of it is dirty already
    }
    const u32 layers = static_cast<u32>(image.info.resources.layers);
    if (False(image.flags & ImageFlagBits::CpuModified)) {
        image.flags |= ImageFlagBits::CpuModified;
        image.dirty_layers.assign(Common::DivCeil(layers, 64U), 0);
    }
    const DAddr begin = (std::max<DAddr>)(cpu_addr, image.cpu_addr) - image.cpu_addr;
    const DAddr end = (std::min<DAddr>)(cpu_addr + size, image.cpu_addr + image.guest_size_bytes) -
                      image.cpu_addr;
    const u32 stride = image.info.layer_stride;
    if (end <= begin || stride == 0) {
        return;
    }
    const u32 last = (std::min)(static_cast<u32>((end - 1) / stride), layers - 1);
    for (u32 layer = static_cast<u32>(begin / stride); layer <= last; ++layer) {
        image.dirty_layers[layer / 64] |= u64{1} << (layer % 64);
    }
}

template <class P>
void TextureCache<P>::MarkRangeWritten(Image& image, DAddr cpu_addr, size_t size) {
    if (True(image.flags & ImageFlagBits::CpuModified) && image.dirty_ranges.empty()) {
        return; // all of it is dirty already
    }
    const DAddr begin = (std::max<DAddr>)(cpu_addr, image.cpu_addr);
    const DAddr end = (std::min<DAddr>)(cpu_addr + size, image.cpu_addr + image.guest_size_bytes);
    if (end <= begin) {
        return;
    }
    image.flags |= ImageFlagBits::CpuModified;
    image.dirty_ranges.emplace_back(begin - image.cpu_addr, end - begin);
}

template <class P>
bool TextureCache<P>::SparseUnmapKeep() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_SPARSE_UNMAP_KEEP");
        const bool enabled = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(HW_GPU,
                 "Sparse unmap keep: {} (DUFOLIUM_TEST_SPARSE_UNMAP_KEEP={})",
                 enabled ? "on, zeroed-block sparse tiled images stay across guest unmaps"
                         : "off",
                 value != nullptr ? value : "unset");
        return enabled;
    }();
    return on;
}

template <class P>
void TextureCache<P>::RefreshUnmappedSparseTiles(Image& image, ImageId image_id) {
    image.flags &= ~ImageFlagBits::SparseTilesUnmapped;
    if constexpr (requires { &Image::ResetTiles; }) {
        // Its views of guest memory are made again from the mappings now, its blocks go back to
        // the zeroed one, and every tile mapped now is loaded: what a new image would get.
        const bool tracked = True(image.flags & ImageFlagBits::Tracked);
        if (tracked) {
            UntrackImage(image, image_id);
        }
        UnregisterImage(image_id);
        total_used_memory -= (std::min)(total_used_memory, ImageMemoryBytes(image));
        if (!image.ResetTiles()) {
            LOG_WARNING(HW_GPU, "Sparse tiled image {:#x}: could not reset its blocks",
                        image.gpu_addr);
        }
        RegisterImage(image_id);
        if (tracked) {
            TrackImage(image, image_id);
        }
        image.dirty_ranges.clear();
        image.flags |= ImageFlagBits::CpuModified;
        ++sparse_tiles_refreshed;
        if (sparse_tiles_refreshed <= 16 || (sparse_tiles_refreshed & 63) == 0) {
            LOG_INFO(HW_GPU,
                     "Sparse unmap keep: image {:#x} tiles unmapped, reloaded in place ({} so far; "
                     "DUFOLIUM_TEST_SPARSE_UNMAP_KEEP)",
                     image.gpu_addr, sparse_tiles_refreshed);
        }
    }
}

template <class P>
void TextureCache<P>::RefreshSparseTiles(Image& image) {
    if constexpr (requires { &Image::BindTiles; }) {
        const u32 block_width = VideoCore::Surface::DefaultBlockWidth(image.info.format);
        const u32 block_height = VideoCore::Surface::DefaultBlockHeight(image.info.format);
        if (image.info.resources.layers > 1 || block_width != 1 || block_height != 1) {
            // DUFOLIUM_SPARSE_ARRAY_TILES images: arrays and block-compressed formats, worked out
            // layer by layer on an image of texel blocks of the same size (same block-linear
            // layout), then scaled back to texels for the host.
            const ImageInfo& info = image.info;
            const u32 layers = static_cast<u32>((std::max)(info.resources.layers, 1));
            const u64 stride = layers > 1 ? u64{info.layer_stride} : u64{image.guest_size_bytes};
            ImageInfo block_info = info;
            block_info.resources.layers = 1;
            block_info.size.width = Common::DivCeil(info.size.width, block_width);
            block_info.size.height = Common::DivCeil(info.size.height, block_height);
            switch (VideoCore::Surface::BytesPerBlock(info.format)) {
            case 16:
                block_info.format = PixelFormat::R32G32B32A32_UINT;
                break;
            case 8:
                block_info.format = PixelFormat::R32G32_UINT;
                break;
            case 4:
                block_info.format = PixelFormat::R32_UINT;
                break;
            case 2:
                block_info.format = PixelFormat::R16_UINT;
                break;
            default:
                block_info.format = PixelFormat::R8_UINT;
                break;
            }
            const u32 tile_width = image.SparseTileWidth() / block_width;
            const u32 tile_height = image.SparseTileHeight() / block_height;
            std::vector<std::pair<u64, u64>> ranges = std::move(image.dirty_ranges);
            image.dirty_ranges.clear();
            const bool whole = ranges.empty();
            u32 layers_uploaded = 0;
            u32 layers_failed = 0;
            u64 bytes_uploaded = 0;
            for (u32 layer = 0; layer < layers; ++layer) {
                const u64 layer_begin = u64{layer} * stride;
                std::vector<std::pair<u64, u64>> layer_ranges;
                if (whole) {
                    layer_ranges = Tegra::Nx2SparseDataRanges(image.gpu_addr + layer_begin, stride);
                } else {
                    for (const auto& [offset, size] : ranges) {
                        const u64 begin = (std::max)(offset, layer_begin);
                        const u64 end = (std::min)(offset + size, layer_begin + stride);
                        if (begin < end) {
                            layer_ranges.emplace_back(begin - layer_begin, end - begin);
                        }
                    }
                }
                if (layer_ranges.empty()) {
                    continue;
                }
                const std::vector<LevelRect> block_rects = SparseTileRects(
                    block_info, layer_ranges, tile_width, tile_height, image.SparseTailLevel());
                if (block_rects.empty()) {
                    continue;
                }
                const auto level_width = [&](s32 level) {
                    return (std::max)(info.size.width >> level, 1U);
                };
                const auto level_height = [&](s32 level) {
                    return (std::max)(info.size.height >> level, 1U);
                };
                std::vector<LevelRect> texel_rects;
                texel_rects.reserve(block_rects.size());
                for (const LevelRect& rect : block_rects) {
                    const u32 x = rect.x * block_width;
                    const u32 y = rect.y * block_height;
                    const u32 width = level_width(rect.level);
                    const u32 height = level_height(rect.level);
                    if (x >= width || y >= height) {
                        continue;
                    }
                    texel_rects.push_back({
                        .level = rect.level,
                        .x = x,
                        .y = y,
                        .width = (std::min)((rect.x + rect.width) * block_width, width) - x,
                        .height = (std::min)((rect.y + rect.height) * block_height, height) - y,
                    });
                }
                if (texel_rects.empty() || !BindSparseTiles(image, texel_rects, layer)) {
                    ++layers_failed;
                    continue;
                }
                const size_t bytes = UnswizzledRectsBytes(block_info, block_rects);
                auto staging = runtime.UploadStagingBuffer(bytes);
                std::vector<BufferImageCopy> copies =
                    UnswizzleImageRects(*gpu_memory, image.gpu_addr + layer_begin, block_info,
                                        block_rects, staging.mapped_span);
                std::vector<BufferImageCopy> host_copies;
                host_copies.reserve(copies.size());
                for (BufferImageCopy copy : copies) {
                    const s32 level = copy.image_subresource.base_level;
                    const u32 x = static_cast<u32>(copy.image_offset.x) * block_width;
                    const u32 y = static_cast<u32>(copy.image_offset.y) * block_height;
                    if (x >= level_width(level) || y >= level_height(level)) {
                        continue;
                    }
                    copy.buffer_row_length *= block_width;
                    copy.buffer_image_height *= block_height;
                    copy.image_offset = {static_cast<s32>(x), static_cast<s32>(y), 0};
                    copy.image_extent.width =
                        (std::min)(copy.image_extent.width * block_width, level_width(level) - x);
                    copy.image_extent.height = (std::min)(copy.image_extent.height * block_height,
                                                          level_height(level) - y);
                    copy.image_subresource.base_layer = static_cast<s32>(layer);
                    host_copies.push_back(copy);
                }
                if (!host_copies.empty()) {
                    image.UploadMemory(staging, host_copies);
                    ++layers_uploaded;
                    bytes_uploaded += bytes;
                }
            }
            if (whole) {
                LOG_INFO(HW_GPU,
                         "Sparse array tiles {:#x}: format {} {} layers, {} uploaded ({} MiB), {} "
                         "not bound, {} MiB of device memory",
                         image.gpu_addr, static_cast<u32>(info.format), layers, layers_uploaded,
                         bytes_uploaded >> 20, layers_failed, ImageMemoryBytes(image) >> 20);
            }
            if (layers_uploaded == 0) {
                runtime.TransitionImageLayout(image);
                return;
            }
            runtime.InsertUploadMemoryBarrier();
            ++images_uploaded;
            uploaded_bytes += bytes_uploaded;
            return;
        }
        // The ranges written since the last upload, or, for a new image, all of it that can hold
        // data (the tiles the game maps there, or the blocks written).
        std::vector<std::pair<u64, u64>> ranges = std::move(image.dirty_ranges);
        image.dirty_ranges.clear();
        if (ranges.empty()) {
            ranges = Tegra::Nx2SparseDataRanges(image.gpu_addr, image.guest_size_bytes);
        }
        const std::vector<LevelRect> rects =
            SparseTileRects(image.info, ranges, image.SparseTileWidth(), image.SparseTileHeight(),
                            image.SparseTailLevel());
        if (rects.empty() || !BindSparseTiles(image, rects)) {
            runtime.TransitionImageLayout(image);
            return;
        }
        const size_t bytes = UnswizzledRectsBytes(image.info, rects);
        auto staging = runtime.UploadStagingBuffer(bytes);
        const std::vector<BufferImageCopy> copies =
            UnswizzleImageRects(*gpu_memory, image.gpu_addr, image.info, rects, staging.mapped_span);
        image.UploadMemory(staging, copies);
        runtime.InsertUploadMemoryBarrier();
        ++images_uploaded;
        uploaded_bytes += bytes;
    }
}

template <class P>
bool TextureCache<P>::BindSparseTiles(Image& image, std::span<const LevelRect> rects, u32 layer) {
    if constexpr (requires { &Image::BindTiles; }) {
        const u64 bound_bytes = ImageMemoryBytes(image);
        const bool bound = image.BindTiles(rects, layer);
        // RegisterImage counts what an image has bound by then; later binds are added here.
        if (True(image.flags & ImageFlagBits::Registered)) {
            total_used_memory += ImageMemoryBytes(image) - bound_bytes;
        }
        return bound;
    } else {
        return false;
    }
}

template <class P>
bool TextureCache<P>::BackSparseTilesWhole(Image& image) {
    if constexpr (requires { &Image::BackTilesWhole; }) {
        const u64 bound_bytes = ImageMemoryBytes(image);
        const bool backed = image.BackTilesWhole();
        if (True(image.flags & ImageFlagBits::Registered)) {
            total_used_memory += ImageMemoryBytes(image) - bound_bytes;
        }
        return backed;
    } else {
        return false;
    }
}

template <class P>
bool TextureCache<P>::UploadWrittenLayers(Image& image) {
    if constexpr (requires { &Runtime::AccelerateImageUploadLayers; }) {
        // An image that no longer qualifies since its layers were marked (it became Rescaled,
        // say) uploads whole: the per-layer paths copy at guest size.
        if (!UploadsByLayer(image)) [[unlikely]] {
            image.dirty_layers.clear();
            return false;
        }
        const u32 num_layers = static_cast<u32>(image.info.resources.layers);
        std::vector<u32> layers;
        for (u32 layer = 0; layer < num_layers; ++layer) {
            if ((image.dirty_layers[layer / 64] >> (layer % 64)) & 1) {
                layers.push_back(layer);
            }
        }
        image.dirty_layers.clear();
        if (layers.empty() || layers.size() == num_layers) {
            return false;
        }
        UploadLayers(image, layers);
        return true;
    } else {
        return false;
    }
}

template <class P>
void TextureCache<P>::RefreshSparseLayers(Image& image) {
    if constexpr (requires { &Image::BindLayers; }) {
        // The layers written since the last upload, or, for a new image, every layer any of whose
        // blocks has been written.
        const u32 num_layers = static_cast<u32>(image.info.resources.layers);
        const u64 stride = image.info.layer_stride;
        std::vector<u32> layers;
        for (u32 layer = 0; layer < num_layers; ++layer) {
            const bool written =
                image.dirty_layers.empty()
                    ? !Tegra::Nx2SparseUnwritten(image.gpu_addr + layer * stride, stride)
                    : ((image.dirty_layers[layer / 64] >> (layer % 64)) & 1) != 0;
            if (written) {
                layers.push_back(layer);
            }
        }
        image.dirty_layers.clear();
        const std::vector<u32> bound =
            layers.empty() ? std::vector<u32>{} : BindSparseLayers(image, layers);
        if (bound.empty()) {
            runtime.TransitionImageLayout(image);
            return;
        }
        UploadLayers(image, bound);
        runtime.InsertUploadMemoryBarrier();
    }
}

template <class P>
std::vector<u32> TextureCache<P>::BindSparseLayers(Image& image, std::span<const u32> layers) {
    if constexpr (requires { &Image::BindLayers; }) {
        const u64 bound_bytes = ImageMemoryBytes(image);
        std::vector<u32> bound = image.BindLayers(layers);
        // RegisterImage counts what an image has bound by then; later binds are added here.
        if (True(image.flags & ImageFlagBits::Registered)) {
            total_used_memory += ImageMemoryBytes(image) - bound_bytes;
        }
        return bound;
    } else {
        return {};
    }
}

template <class P>
void TextureCache<P>::NotePlainLayerUpload(const Image& image, size_t layers) {
    // DUFOLIUM_TEST_PLAIN_ARRAY_LAYER_UPLOADS: what the written-layer path took instead of
    // whole-array uploads, every 10 s.
    ++plain_layer_uploads;
    plain_layer_bytes += u64{image.info.layer_stride} * layers;
    plain_layer_whole_bytes += image.guest_size_bytes;
    const auto now = std::chrono::steady_clock::now();
    if (now - plain_layer_log_time >= std::chrono::seconds{10}) {
        plain_layer_log_time = now;
        LOG_INFO(HW_GPU,
                 "Plain array layer uploads last 10 s: {} uploads, {} MiB of written layers "
                 "instead of {} MiB whole",
                 plain_layer_uploads, plain_layer_bytes >> 20, plain_layer_whole_bytes >> 20);
        plain_layer_uploads = plain_layer_bytes = plain_layer_whole_bytes = 0;
    }
}

template <class P>
void TextureCache<P>::UploadLayers(Image& image, std::span<const u32> layers) {
    if constexpr (requires { &Runtime::AccelerateImageUploadLayers; }) {
        if (False(image.flags & ImageFlagBits::AcceleratedUpload)) {
            // Plain formats: each layer unswizzled on its own into its layer of the image.
            ImageInfo layer_info = image.info;
            layer_info.resources.layers = 1;
            const size_t layer_size = CalculateUnswizzledSizeBytes(layer_info);
            auto staging = runtime.UploadStagingBuffer(layer_size * layers.size());
            std::vector<BufferImageCopy> copies;
            for (size_t i = 0; i < layers.size(); ++i) {
                const GPUVAddr layer_addr = image.gpu_addr + u64{layers[i]} * image.info.layer_stride;
                Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead>
                    swizzle_data(*gpu_memory, layer_addr, image.info.layer_stride,
                                 &swizzle_data_buffer);
                auto layer_copies =
                    UnswizzleImage(*gpu_memory, layer_addr, layer_info, swizzle_data,
                                   staging.mapped_span.subspan(i * layer_size, layer_size));
                for (BufferImageCopy copy : layer_copies) {
                    copy.buffer_offset += i * layer_size;
                    copy.image_subresource.base_layer = static_cast<s32>(layers[i]);
                    copies.push_back(copy);
                }
            }
            image.UploadMemory(staging, copies);
            ++images_uploaded;
            uploaded_bytes += u64{image.info.layer_stride} * layers.size();
            ++layer_uploads;
            if (False(image.flags & ImageFlagBits::SparseLayers)) {
                NotePlainLayerUpload(image, layers.size());
            }
            return;
        }
        // Each layer's mip chain from the first level the host keeps on (as UploadImageContents).
        auto uploads = FullUploadSwizzles(image.info);
        const size_t level_offset = uploads[image.host_level_offset].buffer_offset;
        const size_t tail = image.info.layer_stride - level_offset;
        auto staging = runtime.UploadStagingBuffer(tail * layers.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            gpu_memory->ReadBlock(image.gpu_addr + u64{layers[i]} * image.info.layer_stride +
                                      level_offset,
                                  staging.mapped_span.data() + i * tail, tail,
                                  VideoCommon::CacheType::NoTextureCache);
        }
        uploads.erase(uploads.begin(), uploads.begin() + image.host_level_offset);
        for (auto& upload : uploads) {
            upload.buffer_offset -= level_offset;
        }
        runtime.AccelerateImageUploadLayers(image, staging, uploads, layers);
        if constexpr (requires(Runtime & rt, const ImageBase & base, u64 upload_bytes,
                               std::string_view upload_reason) {
                          rt.ImageWatchUpload(base, upload_bytes, upload_reason);
                      }) {
            runtime.ImageWatchUpload(image, tail * layers.size(), "layer_upload");
        }
        ++images_uploaded;
        uploaded_bytes += tail * layers.size();
        ++layer_uploads;
    }
}

template <class P>
template <typename StagingBuffer>
void TextureCache<P>::UploadImageContents(Image& image, StagingBuffer& staging) {
    const std::span<u8> mapped_span = staging.mapped_span;
    const GPUVAddr gpu_addr = image.gpu_addr;
    const auto watch_upload = [this](const Image& target, u64 bytes, std::string_view reason) {
        if constexpr (requires(Runtime & rt, const ImageBase & base, u64 upload_bytes,
                               std::string_view upload_reason) {
                          rt.ImageWatchUpload(base, upload_bytes, upload_reason);
                      }) {
            runtime.ImageWatchUpload(target, bytes, reason);
        }
    };

    if (True(image.flags & ImageFlagBits::AcceleratedUpload) && image.host_level_offset != 0) {
        // Only levels >= host_level_offset exist on the host: read each layer's tail of the mip
        // chain into a compact buffer (layer stride = that tail's size) and decode those levels.
        auto uploads = FullUploadSwizzles(image.info);
        const size_t level_offset = uploads[image.host_level_offset].buffer_offset;
        const size_t tail = image.info.layer_stride - level_offset;
        for (s32 layer = 0; layer < image.info.resources.layers; ++layer) {
            gpu_memory->ReadBlock(gpu_addr + layer * image.info.layer_stride + level_offset,
                                  mapped_span.data() + layer * tail, tail,
                                  VideoCommon::CacheType::NoTextureCache);
        }
        if (DupCensus()) [[unlikely]] {
            DupCensusAdd(image, mapped_span.first(
                                    static_cast<size_t>(image.info.resources.layers) * tail));
        }
        uploads.erase(uploads.begin(), uploads.begin() + image.host_level_offset);
        for (auto& upload : uploads) {
            upload.buffer_offset -= level_offset;
        }
        runtime.AccelerateImageUpload(image, staging, uploads, 0, 0);
        watch_upload(image, mapped_span.size_bytes(), "accelerated");
        return;
    }
    if (True(image.flags & ImageFlagBits::AcceleratedUpload)) {
        gpu_memory->ReadBlock(gpu_addr, mapped_span.data(), mapped_span.size_bytes(),
                              VideoCommon::CacheType::NoTextureCache);
        if (DupCensus()) [[unlikely]] {
            DupCensusAdd(image, mapped_span);
        }
        const auto uploads = FullUploadSwizzles(image.info);
        runtime.AccelerateImageUpload(image, staging, uploads, 0, 0);
        watch_upload(image, mapped_span.size_bytes(), "accelerated");
        return;
    }

    // DUFOLIUM_TEST_UPLOAD_HOLE_SKIP=1 (off when unset or 0): a block-linear image of 64 KiB and up
    // whose guest pages the host holds none of (never written or punched) reads as zero; it is
    // unswizzled from a zero buffer instead, so the read does not commit a fresh zero page of
    // game RAM for each. Same bytes, so the picture is the same. Linear images read guest memory
    // inside UnswizzleImage and are left alone.
    static const bool hole_skip = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_UPLOAD_HOLE_SKIP");
        const bool on = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(HW_GPU, "Upload hole skip: {} (DUFOLIUM_TEST_UPLOAD_HOLE_SKIP={})",
                 on ? "on" : "off", value != nullptr ? value : "unset");
        return on;
    }();
    bool from_zero = false;
    if (hole_skip && image.info.type != ImageType::Linear &&
        image.guest_size_bytes >= (u64{64} << 10)) [[unlikely]] {
        struct SkipMeter {
            u64 checked{}, skipped{}, skipped_bytes{}, ns{};
            std::chrono::steady_clock::time_point next_log{};
        };
        static SkipMeter meter;
        const auto start = std::chrono::steady_clock::now();
        // The hole check reads device pages from cpu_addr; the upload reads the GPU range. Only
        // a GPU range that is one device run starting at cpu_addr is checked, else the normal read.
        const bool same_range =
            False(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::Remapped)) &&
            gpu_memory->IsContinuousRange(gpu_addr, image.guest_size_bytes) &&
            gpu_memory->GpuToCpuAddress(gpu_addr) == std::optional<DAddr>{image.cpu_addr};
        from_zero = same_range &&
                    device_memory.BackingAllHoles(image.cpu_addr, image.guest_size_bytes);
        const auto stop = std::chrono::steady_clock::now();
        ++meter.checked;
        meter.skipped += from_zero ? 1 : 0;
        meter.skipped_bytes += from_zero ? image.guest_size_bytes : 0;
        meter.ns += static_cast<u64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count());
        if (meter.next_log == std::chrono::steady_clock::time_point{}) {
            meter.next_log = stop + std::chrono::seconds{10};
        } else if (stop >= meter.next_log) {
            LOG_INFO(HW_GPU,
                     "Upload hole skip in 10 s (DUFOLIUM_TEST_UPLOAD_HOLE_SKIP): {} uploads "
                     "checked, {} made from zeros, {} MiB of guest reads skipped; checked in {} ms",
                     meter.checked, meter.skipped, meter.skipped_bytes >> 20, meter.ns / 1'000'000);
            meter = SkipMeter{};
            meter.next_log = stop + std::chrono::seconds{10};
        }
    }
    std::optional<Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead>>
        guest_data;
    std::span<const u8> swizzle_data;
    // DUFOLIUM_TEST_HOLE_RUNS_AS_ZERO=1: the same block-linear images of 64 KiB and up, on one
    // device run from cpu_addr, are read page run by page run; never-held pages are zero-filled
    // without a read, so an image the game filled only in part commits no zero pages either.
    const bool hole_runs = !from_zero && Common::HoleRunsAsZero() &&
                           image.info.type != ImageType::Linear &&
                           image.guest_size_bytes >= (u64{64} << 10) &&
                           False(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::Remapped)) &&
                           gpu_memory->IsContinuousRange(gpu_addr, image.guest_size_bytes) &&
                           gpu_memory->GpuToCpuAddress(gpu_addr) ==
                               std::optional<DAddr>{image.cpu_addr};
    if (from_zero) {
        swizzle_data_buffer.resize_destructive(image.guest_size_bytes);
        std::memset(swizzle_data_buffer.data(), 0, image.guest_size_bytes);
        swizzle_data = std::span<const u8>(swizzle_data_buffer.data(), image.guest_size_bytes);
    } else if (hole_runs) [[unlikely]] {
        const auto start = std::chrono::steady_clock::now();
        swizzle_data_buffer.resize_destructive(image.guest_size_bytes);
        const u64 zeroed = device_memory.ReadBlockHolesAsZero(
            image.cpu_addr, swizzle_data_buffer.data(), image.guest_size_bytes);
        swizzle_data = std::span<const u8>(swizzle_data_buffer.data(), image.guest_size_bytes);
        Common::NoteHoleRunsRead(
            true, image.guest_size_bytes, zeroed,
            static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now() - start)
                                 .count()));
    } else {
        guest_data.emplace(*gpu_memory, gpu_addr, image.guest_size_bytes, &swizzle_data_buffer);
        swizzle_data = std::span<const u8>(guest_data->data(), guest_data->size());
    }
    if (DupCensus()) [[unlikely]] {
        DupCensusAdd(image, swizzle_data);
    }
    if (True(image.flags & ImageFlagBits::Converted)) {
        unswizzle_data_buffer.resize_destructive(image.unswizzled_size_bytes);
        auto copies = UnswizzleImage(*gpu_memory, gpu_addr, image.info, swizzle_data,
                                    unswizzle_data_buffer, &unswizzle_worker);
        ConvertImage(unswizzle_data_buffer, image.info, mapped_span, copies);
        image.UploadMemory(staging, copies);
        watch_upload(image, mapped_span.size_bytes(), "converted");
    } else {
        const auto copies = UnswizzleImage(*gpu_memory, gpu_addr, image.info, swizzle_data,
                                          mapped_span, &unswizzle_worker);
        image.UploadMemory(staging, copies);
        watch_upload(image, mapped_span.size_bytes(), "direct");
    }
}

template <class P>
ImageViewId TextureCache<P>::CreateImageView(const TICEntry& raw_config) {
    insert_creator = "sampled texture";
    const bool native = gpu_memory->UsesNativeTiling();
    if (native && raw_config.format.Value() == Tegra::Texture::TextureFormat{} &&
        RenderTrace::Enabled()) {
        static u32 traces{};
        if (traces++ < 64) {
            LOG_WARNING(HW_GPU,
                        "Zero-format image TIC: image={:#x} size={}x{}x{} header={} type={} "
                        "raw={:016x}/{:016x}/{:016x}/{:016x}",
                        raw_config.Address(), raw_config.Width(), raw_config.Height(),
                        raw_config.Depth(), static_cast<u32>(raw_config.header_version.Value()),
                        static_cast<u32>(raw_config.texture_type.Value()), raw_config.raw[0],
                        raw_config.raw[1], raw_config.raw[2], raw_config.raw[3]);
        }
    }
    if (native && raw_config.BaseLayer() && NativeDrawDiagnostics()) {
        static u32 texture_view_traces{};
        if (texture_view_traces++ < 8) {
            LOG_WARNING(HW_GPU, "Native texture view header: address={:#x}, dimensions={}x{}x{}, type={}, legacy_layer={}, raw={:016x}/{:016x}/{:016x}/{:016x}",
                        raw_config.Address(), raw_config.Width(), raw_config.Height(), raw_config.Depth(),
                        static_cast<u32>(raw_config.texture_type.Value()), raw_config.BaseLayer(),
                        raw_config.raw[0], raw_config.raw[1], raw_config.raw[2], raw_config.raw[3]);
        }
    }
    const TICEntry config = TextureViewHeader(raw_config, native);
    const ImageInfo info(config);
    if (info.type == ImageType::Buffer) {
        const ImageViewInfo view_info(config, 0);
        return slot_image_views.insert(runtime, info, view_info, config.Address());
    }
    const u32 layer_offset = config.BaseLayer() * info.layer_stride;
    const GPUVAddr image_gpu_addr = config.Address() - layer_offset;
    // T-163: a game samples a 12,288x12,288 D16 texture (288 MiB) made 3.7 s after its 4,096x4,096
    // D32 shadow map, at the same address by the look of it. Past 8192 on a side the TIC is
    // logged (first 64); with DUFOLIUM_OVERSIZE_ALIAS=1 a depth texture with normalized
    // coordinates over a smaller depth image at the same address samples that image instead.
    if (info.type == ImageType::e2D &&
        (info.size.width > OversizeSide || info.size.height > OversizeSide)) {
        if (const ImageViewId alias = OversizeTexture(config, info, image_gpu_addr); alias) {
            return alias;
        }
    }
    const ImageId image_id = FindOrInsertImage(info, image_gpu_addr);
    if (!image_id) {
        return NULL_IMAGE_VIEW_ID;
    }
    ImageBase& image = slot_images[image_id];
    const SubresourceBase base = image.TryFindBase(config.Address()).value();
    ASSERT(base.level == 0);
    const ImageViewInfo view_info(config, base.layer);
    const ImageViewId image_view_id = FindOrEmplaceImageView(image_id, view_info);
    ImageViewBase& image_view = slot_image_views[image_view_id];
    image_view.flags |= ImageViewFlagBits::Strong;
    image.flags |= ImageFlagBits::Strong;
    return image_view_id;
}

template <class P>
ImageViewId TextureCache<P>::OversizeTexture(const TICEntry& config, const ImageInfo& info,
                                             GPUVAddr gpu_addr) {
    struct Match {
        ImageId id;
        PixelFormat format;
        u32 width;
        u32 height;
        u64 modification_tick;
    };
    boost::container::small_vector<Match, 4> matches;
    if (const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr)) {
        ForEachImageInRegion(*cpu_addr, 1, [&](ImageId id, ImageBase& existing) {
            if (existing.gpu_addr == gpu_addr && existing.info.type == ImageType::e2D &&
                False(existing.flags & ImageFlagBits::Remapped)) {
                matches.push_back({id, existing.info.format, existing.info.size.width,
                                   existing.info.size.height, existing.modification_tick});
            }
            return false;
        });
    }
    const bool depth = GetFormatType(info.format) != VideoCore::Surface::SurfaceType::ColorTexture;
    const bool normalized = config.normalized_coords != 0;
    static u32 logged{};
    if (logged < 64) {
        ++logged;
        std::string at_address;
        for (const Match& match : matches) {
            at_address += fmt::format(" [{} {}x{}]", static_cast<u32>(match.format), match.width,
                                      match.height);
        }
        LOG_WARNING(HW_GPU,
                    "Oversized texture TIC: address={:#x} {}x{}x{} format {} (TIC format {:#x} "
                    "types {}/{}/{}/{}) header={} type={} block {}x{}x{} tile_spacing={} "
                    "max_mip={} normalized={} depth_texture={} guest {} MiB; images at this "
                    "address:{} raw={:016x}/{:016x}/{:016x}/{:016x}",
                    gpu_addr, info.size.width, info.size.height, info.size.depth,
                    static_cast<u32>(info.format), static_cast<u32>(config.format.Value()),
                    static_cast<u32>(config.r_type.Value()), static_cast<u32>(config.g_type.Value()),
                    static_cast<u32>(config.b_type.Value()), static_cast<u32>(config.a_type.Value()),
                    static_cast<u32>(config.header_version.Value()),
                    static_cast<u32>(config.texture_type.Value()), config.block_width.Value(),
                    config.block_height.Value(), config.block_depth.Value(),
                    config.tile_width_spacing.Value(), config.max_mip_level.Value(),
                    normalized ? 1 : 0, config.depth_texture.Value(),
                    CalculateGuestSizeInBytes(info) >> 20,
                    at_address.empty() ? std::string{" none"} : at_address, config.raw[0],
                    config.raw[1], config.raw[2], config.raw[3]);
    }
    if (!OversizeAliasEnabled() || !depth || !normalized) {
        return ImageViewId{};
    }
    const Match* best = nullptr;
    for (const Match& match : matches) {
        if (GetFormatType(match.format) == VideoCore::Surface::SurfaceType::ColorTexture ||
            match.width >= info.size.width || match.height >= info.size.height) {
            continue;
        }
        if (best == nullptr || match.modification_tick > best->modification_tick) {
            best = &match;
        }
    }
    if (best == nullptr) {
        return ImageViewId{};
    }
    ++oversize_aliases;
    if (oversize_aliases <= 16 || oversize_aliases % 1000 == 0) {
        LOG_INFO(HW_GPU,
                 "Oversized texture {}x{} format {} at {:#x} samples the {}x{} format {} image "
                 "there instead (DUFOLIUM_OVERSIZE_ALIAS; {} so far)",
                 info.size.width, info.size.height, static_cast<u32>(info.format), gpu_addr,
                 best->width, best->height, static_cast<u32>(best->format), oversize_aliases);
    }
    const ImageId image_id = best->id;
    ImageBase& image = slot_images[image_id];
    const ImageViewInfo view_info(ImageViewType::e2D, image.info.format);
    const ImageViewId image_view_id = FindOrEmplaceImageView(image_id, view_info);
    slot_image_views[image_view_id].flags |= ImageViewFlagBits::Strong;
    image.flags |= ImageFlagBits::Strong;
    return image_view_id;
}

template <class P>
std::string TextureCache<P>::DescribeViewForWatch(ImageViewId id, bool& fresh) const {
    const ImageViewBase& view = slot_image_views[id];
    if (!view.image_id) {
        fresh = false;
        return fmt::format("view {} at {:#x} (no image)", id.index, view.gpu_addr);
    }
    const ImageBase& image = slot_images[view.image_id];
    const u64 age = frame_tick - (std::min)(frame_tick, image.created_frame);
    const bool cpu = True(image.flags & ImageFlagBits::CpuModified);
    const bool gpu = True(image.flags & ImageFlagBits::GpuModified);
    const bool decoding = True(image.flags & ImageFlagBits::IsDecoding);
    // DUF-170 B: when it was last written on the GPU, and whether it was made left undefined
    // over a dropped GPU-written image and not written since.
    const bool undefined_unwritten =
        image.undefined_frame != 0 && image.gpu_write_frame < image.undefined_frame;
    fresh = age <= 1 || cpu || decoding || undefined_unwritten;
    const std::string written =
        gpu ? fmt::format(" written {} frames ago",
                          frame_tick - (std::min)(frame_tick, image.gpu_write_frame))
            : std::string{};
    const std::string undefined =
        image.undefined_frame != 0
            ? fmt::format(" left undefined {} frames ago{}",
                          frame_tick - (std::min)(frame_tick, image.undefined_frame),
                          undefined_unwritten ? " UNWRITTEN SINCE" : "")
            : std::string{};
    return fmt::format("image {} at {:#x} {}x{} fmt {} made {} frames ago{}{}{}{}{}{}{}",
                       view.image_id.index, image.gpu_addr, image.info.size.width,
                       image.info.size.height, static_cast<u32>(image.info.format), age,
                       cpu ? " upload-pending" : "", gpu ? " gpu-written" : "",
                       decoding ? " decoding" : "",
                       True(image.flags & ImageFlagBits::ZeroFilled) ? " zero-filled" : "",
                       True(image.flags & ImageFlagBits::Rescaled) ? " rescaled" : "", written,
                       undefined);
}

template <class P>
std::string TextureCache<P>::DescribeUndefinedRead(ImageViewId id) const {
    const ImageViewBase& view = slot_image_views[id];
    if (!view.image_id) {
        return {};
    }
    const ImageBase& image = slot_images[view.image_id];
    if (image.undefined_frame == 0 || image.gpu_write_frame >= image.undefined_frame) {
        return {};
    }
    return fmt::format("image at {:#x} {}x{} fmt {} left undefined {} frames ago, not written since",
                       image.gpu_addr, image.info.size.width, image.info.size.height,
                       static_cast<u32>(image.info.format),
                       frame_tick - (std::min)(frame_tick, image.undefined_frame));
}

template <class P>
ImageId TextureCache<P>::FindOrInsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                           RelaxedOptions options) {
    if (const ImageId image_id = FindImage(info, gpu_addr, options); image_id) {
        return image_id;
    }
    return InsertImage(info, gpu_addr, options);
}

template <class P>
ImageId TextureCache<P>::FindImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                   RelaxedOptions options) {
    const std::optional<DAddr> cpu_addr = ImageCpuAddress(gpu_addr, CalculateGuestSizeInBytes(info));
    if (!cpu_addr) {
        return ImageId{};
    }
    const bool broken_views =
        runtime.HasBrokenTextureViewFormats() || True(options & RelaxedOptions::ForceBrokenViews);
    const bool native_bgr = runtime.HasNativeBgr();
    const bool flexible_formats = True(options & RelaxedOptions::Format);
    ImageId image_id{};
    boost::container::small_vector<ImageId, 8> image_ids;
    const auto lambda = [&](ImageId existing_image_id, ImageBase& existing_image) {
        if (True(existing_image.flags & ImageFlagBits::Remapped)) {
            return false;
        }
        if (info.type == ImageType::Linear || existing_image.info.type == ImageType::Linear)
            [[unlikely]] {
            const bool strict_size = False(options & RelaxedOptions::Size) &&
                                     True(existing_image.flags & ImageFlagBits::Strong);
            const ImageInfo& existing = existing_image.info;
            if (existing_image.gpu_addr == gpu_addr && existing.type == info.type &&
                existing.pitch == info.pitch &&
                IsPitchLinearSameSize(existing, info, strict_size) &&
                IsViewCompatible(existing.format, info.format,
                                 broken_views ||
                                     runtime.ExactFormatPair(existing.format, info.format),
                                 native_bgr)) {
                image_id = existing_image_id;
                image_ids.push_back(existing_image_id);
                return !flexible_formats && existing.format == info.format;
            }
        } else if (IsSubresource(info, existing_image, gpu_addr, options,
                                 broken_views || runtime.ExactFormatPair(existing_image.info.format,
                                                                         info.format),
                                 native_bgr)) {
            image_id = existing_image_id;
            image_ids.push_back(existing_image_id);
            return !flexible_formats && existing_image.info.format == info.format;
        }
        return false;
    };
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), lambda);
    if (image_ids.size() <= 1) [[likely]] {
        return image_id;
    }
    auto image_ids_compare = [this](ImageId a, ImageId b) {
        auto& image_a = slot_images[a];
        auto& image_b = slot_images[b];
        return image_a.modification_tick < image_b.modification_tick;
    };
    return *std::ranges::max_element(image_ids, image_ids_compare);
}

template <class P>
bool TextureCache<P>::ImageCanRescale(ImageBase& image) {
    if (!image.info.rescaleable) {
        return false;
    }
    if (Settings::values.resolution_info.downscale && !image.info.downscaleable) {
        return false;
    }
    if (Settings::values.resolution_info.downscale) {
        const auto& info = image.info;
        const auto& resolution = Settings::values.resolution_info;
        const u32 levels = HostMipLevelCount(info.size.width, info.size.height, info.size.depth,
                                             static_cast<u32>(info.resources.levels));
        const u32 width = resolution.ScaleUp(info.size.width);
        const u32 height =
            info.type == ImageType::e2D ? resolution.ScaleUp(info.size.height) : info.size.height;
        if (HostMipLevelCount(width, height, info.size.depth, levels) < levels)
            return false;
    }
    if (True(image.flags & (ImageFlagBits::Rescaled | ImageFlagBits::CheckingRescalable))) {
        return true;
    }
    if (True(image.flags & ImageFlagBits::IsRescalable)) {
        return true;
    }
    image.flags |= ImageFlagBits::CheckingRescalable;
    for (const auto& alias : image.aliased_images) {
        Image& other_image = slot_images[alias.id];
        if (!ImageCanRescale(other_image)) {
            image.flags &= ~ImageFlagBits::CheckingRescalable;
            return false;
        }
    }
    image.flags &= ~ImageFlagBits::CheckingRescalable;
    image.flags |= ImageFlagBits::IsRescalable;
    return true;
}

template <class P>
void TextureCache<P>::InvalidateScale(Image& image) {
    // Its views are deleted: a fast draw delta draw keeping one must not follow.
    VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::Invalidation);
    if (image.scale_tick <= frame_tick) {
        image.scale_tick = frame_tick + 1;
    }
    const std::span<const ImageViewId> image_view_ids = image.image_view_ids;
    auto& dirty = maxwell3d->dirty.flags;
    dirty[Dirty::RenderTargets] = true;
    dirty[Dirty::ZetaBuffer] = true;
    for (size_t rt = 0; rt < NUM_RT; ++rt) {
        dirty[Dirty::ColorBuffer0 + rt] = true;
    }
    for (const ImageViewId image_view_id : image_view_ids) {
        std::ranges::replace(render_targets.color_buffer_ids, image_view_id, ImageViewId{});
        if (render_targets.depth_buffer_id == image_view_id) {
            render_targets.depth_buffer_id = ImageViewId{};
        }
    }
    RemoveImageViewReferences(image_view_ids);
    RemoveFramebuffers(image_view_ids);
    for (const ImageViewId image_view_id : image_view_ids) {
        sentenced_image_view.Push(std::move(slot_image_views[image_view_id]));
        slot_image_views.erase(image_view_id);
    }
    image.image_view_ids.clear();
    image.image_view_infos.clear();
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];

#ifndef NDEBUG
        if constexpr (ENABLE_VALIDATION) {
            std::ranges::fill(channel_info.graphics_image_table.LiveBoundIds(), CORRUPT_ID);
            std::ranges::fill(channel_info.compute_image_table.LiveBoundIds(), CORRUPT_ID);
        }
#endif
        channel_info.graphics_image_table.Invalidate();
        channel_info.compute_image_table.Invalidate();
    }
    has_deleted_images = true;
    ++binding_generation;
}

template <class P>
u64 TextureCache<P>::GetScaledImageSizeBytes(const ImageBase& image) const {
    const u64 scale_up = static_cast<u64>(Settings::values.resolution_info.up_scale *
                                          Settings::values.resolution_info.up_scale);
    const u64 down_shift = static_cast<u64>(Settings::values.resolution_info.down_shift +
                                            Settings::values.resolution_info.down_shift);
    const u64 image_size_bytes =
        static_cast<u64>((std::max)(image.guest_size_bytes, image.unswizzled_size_bytes));
    const u64 tentative_size = (image_size_bytes * scale_up) >> down_shift;
    const u64 fitted_size = Common::AlignUp(tentative_size, 1024);
    return fitted_size;
}

template <class P>
u64 TextureCache<P>::ImageMemoryBytes(const Image& image) const {
    if (image.share_role == 2) [[unlikely]] {
        return 0; // DUFOLIUM_TEST_IMAGE_SHARE_CONTENT: uses its group owner's VkImage
    }
    if (True(image.flags & ImageFlagBits::Unbacked)) {
        // No device memory but what BindLayers gave a SparseLayers image: at its full size (GBs
        // for title 1's sparse terrain images), deleting it would look to the collector like
        // freeing that much.
        if constexpr (requires { image.SparseBoundBytes(); }) {
            return image.SparseBoundBytes();
        }
        return 0;
    }
    u64 tentative_size = (std::max)(image.guest_size_bytes, image.unswizzled_size_bytes);
    if ((IsPixelFormatASTC(image.info.format) &&
         True(image.flags & ImageFlagBits::AcceleratedUpload)) ||
        True(image.flags & ImageFlagBits::Converted)) {
        tentative_size = TranscodedAstcSize(tentative_size, image.info.format);
    }
    return Common::AlignUp(tentative_size, 1024);
}

template <class P>
void TextureCache<P>::QueueAsyncDecode(Image& image, ImageId image_id) {
    UNIMPLEMENTED_IF(False(image.flags & ImageFlagBits::Converted));
    LOG_DEBUG(HW_GPU, "Queuing async texture decode {:#x}", image.gpu_addr);

    image.flags |= ImageFlagBits::IsDecoding;
    ++async_decodes_queued;
    auto decode = std::make_unique<AsyncDecodeContext>();
    auto* decode_ptr = decode.get();
    decode->image_id = image_id;
    async_decodes.push_back(std::move(decode));

    std::vector<u8> local_unswizzle_data_buffer(image.unswizzled_size_bytes, 0);
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead> swizzle_data(*gpu_memory, image.gpu_addr, image.guest_size_bytes, &swizzle_data_buffer);
    auto copies = UnswizzleImage(*gpu_memory, image.gpu_addr, image.info, swizzle_data, local_unswizzle_data_buffer);
    const size_t out_size = MapSizeBytes(image);
    if (False(image.flags & ImageFlagBits::ZeroFilled)) {
        // Until the decode lands (a second or more while title 1 streams ~40 textures a second)
        // a new image showed whatever its memory last held, often other textures. Zero blocks
        // read as opaque black (BC1) or transparent (BC3) instead.
        image.flags |= ImageFlagBits::ZeroFilled;
        auto zero_copies = copies;
        ConvertedLayout(image.info, zero_copies);
        auto staging = runtime.UploadStagingBuffer(out_size);
        std::memset(staging.mapped_span.data(), 0, out_size);
        image.UploadMemory(staging, zero_copies);
        runtime.InsertUploadMemoryBarrier();
    }

    auto func = [out_size, copies, info = image.info,
                 input = std::move(local_unswizzle_data_buffer),
                 async_decode = decode_ptr]() mutable {
        async_decode->decoded_data.resize_destructive(out_size);
        std::span copies_span{copies.data(), copies.size()};
        ConvertImage(input, info, async_decode->decoded_data, copies_span);

        // TODO: Do we need this lock?
        std::unique_lock lock{async_decode->mutex};
        async_decode->copies = std::move(copies);
        async_decode->complete = true;
    };
    texture_decode_worker.QueueWork(std::move(func));
}

template <class P>
void TextureCache<P>::QueueAsyncUnswizzle(Image& image, ImageId image_id) {
    if (True(image.flags & ImageFlagBits::IsDecoding)) {
        return;
    }

    image.flags |= ImageFlagBits::IsDecoding;

    unswizzle_queue.push_back({
        .image_id = image_id,
        .info = image.info
    });
}

template <class P>
void TextureCache<P>::TickAsyncDecode() {
    bool has_uploads{};
    auto i = async_decodes.begin();
    while (i != async_decodes.end()) {
        auto* async_decode = i->get();
        {
            // Release the lock before the context is erased below: unlocking it afterwards wrote
            // into freed memory (heap corruption, crashes minutes into title 1).
            std::unique_lock lock{async_decode->mutex};
            if (!async_decode->complete) {
                ++i;
                continue;
            }
        }
        if (async_decode->cancelled) {
            i = async_decodes.erase(i);
            continue;
        }
        Image& image = slot_images[async_decode->image_id];
        if (async_decode->decoded_data.size() > MapSizeBytes(image)) {
            LOG_ERROR(HW_GPU, "Async decode of {} bytes for a {}-byte image at {:#x}, dropped",
                      async_decode->decoded_data.size(), MapSizeBytes(image), image.gpu_addr);
            i = async_decodes.erase(i);
            continue;
        }
        auto staging = runtime.UploadStagingBuffer(MapSizeBytes(image));
        std::memcpy(staging.mapped_span.data(), async_decode->decoded_data.data(),
                    async_decode->decoded_data.size());
        image.UploadMemory(staging, async_decode->copies);
        image.flags &= ~ImageFlagBits::IsDecoding;
        has_uploads = true;
        i = async_decodes.erase(i);
    }
    if (has_uploads) {
        runtime.InsertUploadMemoryBarrier();
    }
}

template <class P>
void TextureCache<P>::TickAsyncUnswizzle() {
    if (unswizzle_queue.empty()) {
        return;
    }

    if(current_unswizzle_frame > 0) {
        current_unswizzle_frame--;
        return;
    }

    PendingUnswizzle& task = unswizzle_queue.front();
    Image& image = slot_images[task.image_id];

    if (!task.initialized) {
        task.total_size = MapSizeBytes(image);
        task.staging_buffer = runtime.UploadStagingBuffer(task.total_size, true);

        const auto& info = image.info;
        const u32 bytes_per_block = BytesPerBlock(info.format);
        const u32 width_blocks = Common::DivCeil(info.size.width, 4u);
        const u32 height_blocks = Common::DivCeil(info.size.height, 4u);

        const u32 stride = width_blocks * bytes_per_block;
        const u32 aligned_height = height_blocks;
        task.bytes_per_slice = static_cast<size_t>(stride) * aligned_height;
        task.last_submitted_offset = 0;
        task.initialized = true;
    }

    // Read data
    if (task.current_offset < task.total_size) {
        const size_t remaining = task.total_size - task.current_offset;

        size_t copy_amount = (std::min)(swizzle_chunk_size, remaining);

        if (remaining > swizzle_chunk_size) {
            copy_amount = (copy_amount / task.bytes_per_slice) * task.bytes_per_slice;
            if (copy_amount == 0) copy_amount = task.bytes_per_slice;
        }

        gpu_memory->ReadBlock(image.gpu_addr + task.current_offset,
                              task.staging_buffer.mapped_span.data() + task.current_offset,
                              copy_amount);
        task.current_offset += copy_amount;
    }

    const bool is_final_batch = task.current_offset >= task.total_size;
    const size_t bytes_ready = task.current_offset - task.last_submitted_offset;
    const u32 complete_slices = static_cast<u32>(bytes_ready / task.bytes_per_slice);

    if (complete_slices >= swizzle_slices_per_batch || (is_final_batch && complete_slices > 0)) {
        const u32 z_start = static_cast<u32>(task.last_submitted_offset / task.bytes_per_slice);
        const u32 slices_to_process = (std::min)(complete_slices, swizzle_slices_per_batch);
        const u32 z_count = (std::min)(slices_to_process, image.info.size.depth - z_start);

        if (z_count > 0) {
            const auto uploads = FullUploadSwizzles(task.info);
            runtime.AccelerateImageUpload(image, task.staging_buffer, uploads, z_start, z_count);
            task.last_submitted_offset += (static_cast<size_t>(z_count) * task.bytes_per_slice);
        }
    }

    // Check if complete
    const u32 slices_submitted = static_cast<u32>(task.last_submitted_offset / task.bytes_per_slice);
    const bool all_slices_submitted = slices_submitted >= image.info.size.depth;

    if (is_final_batch && all_slices_submitted) {
        runtime.FreeDeferredStagingBuffer(task.staging_buffer);
        image.flags &= ~ImageFlagBits::IsDecoding;
        unswizzle_queue.pop_front();

        // Wait 4 frames to process the next entry
        current_unswizzle_frame = 4u;
    }
}

template <class P>
bool TextureCache<P>::ScaleUp(Image& image) {
    const bool has_copy = image.HasScaled();
    const bool rescaled = image.ScaleUp();
    if (!has_copy && image.HasScaled()) {
        total_used_memory += GetScaledImageSizeBytes(image);
    }
    if (!rescaled) {
        return false;
    }
    InvalidateScale(image);
    return true;
}

template <class P>
bool TextureCache<P>::ScaleDown(Image& image) {
    const bool rescaled = image.ScaleDown();
    if (!rescaled) {
        return false;
    }
    InvalidateScale(image);
    return true;
}

template <class P>
std::optional<DAddr> TextureCache<P>::ImageCpuAddress(GPUVAddr gpu_addr, size_t size) const {
    if (const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr)) {
        return cpu_addr;
    }
    if (const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr, size)) {
        return cpu_addr;
    }
    // No CPU backing (title 1 renders a bloom chain at GPU 0xf0000-0x15b600): a stand-in address
    // fixed by the GPU address, at or above ~(1 << 40) so TrackImage skips it. A fresh address per
    // lookup made every use create another image (thousands a minute, never found again).
    constexpr GPUVAddr StandInRange = 1ULL << 40;
    if (gpu_addr >= StandInRange || size > StandInRange - gpu_addr - 1) {
        return std::nullopt;
    }
    return ~(1ULL << 40ULL) + gpu_addr;
}

template <class P>
ImageId TextureCache<P>::InsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                     RelaxedOptions options) {
    // The guest size stands in for the host size of the image about to be made.
    const u32 guest_size = CalculateGuestSizeInBytes(info);
    SweepAtCreate(guest_size);
    std::optional<DAddr> cpu_addr = ImageCpuAddress(gpu_addr, guest_size);
    if (!cpu_addr) {
        const DAddr fake_addr = ~(1ULL << 40ULL) + virtual_invalid_space;
        virtual_invalid_space += Common::AlignUp(CalculateGuestSizeInBytes(info), 32);
        cpu_addr = std::optional<DAddr>(fake_addr);
    }
    ASSERT_MSG(cpu_addr, "Tried to insert an image to an invalid gpu_addr={:#x}", gpu_addr);
    ImageInfo storage_info = info;
    storage_info.native_tiling = gpu_memory->UsesNativeTiling();
    if (storage_info.native_tiling && info.type == ImageType::e3D) {
        // Switch 2 3D images (lighting/fog volumes) are rare: log each one's shape.
        LOG_DEBUG(HW_GPU, "3D image at {:#x}: {}x{}x{} levels {} format {} block {}x{}x{}",
                 gpu_addr, info.size.width, info.size.height, info.size.depth, info.resources.levels,
                 static_cast<u32>(info.format), info.block.width, info.block.height, info.block.depth);
    }
    const ImageId image_id = JoinImages(storage_info, gpu_addr, *cpu_addr);
    if (!image_id) {
        return image_id;
    }
    const Image& image = slot_images[image_id];
    // DUF-163 C: an image larger than any render target so far (T-162: a 12,288-square format-106
    // image of 288 MiB in the last burst before the kill). The first 64 are logged.
    {
        const u64 floor_area = (std::max<u64>)(largest_render_target_area, 1920ULL * 1080ULL);
        const u64 area = static_cast<u64>(image.info.size.width) * image.info.size.height;
        if (area > floor_area && oversized_logged < 64) {
            ++oversized_logged;
            const bool rescaled = True(image.flags & ImageFlagBits::Rescaled);
            LOG_WARNING(HW_GPU,
                        "Oversized image at {:#x}: format {} {}x{}x{} levels {} layers {}, guest {} "
                        "MiB, host {} MiB, rescaled {}, made by {}; largest render target so far "
                        "{} pixels ({} of 64 logged)",
                        image.gpu_addr, static_cast<u32>(image.info.format), image.info.size.width,
                        image.info.size.height, image.info.size.depth, image.info.resources.levels,
                        image.info.resources.layers, image.guest_size_bytes >> 20,
                        ImageMemoryBytes(image) >> 20, rescaled ? "yes" : "no", insert_creator,
                        largest_render_target_area, oversized_logged);
        }
        // Log only: every image of 64 MiB or more by the cache's own estimate, with the cache's
        // total (this image counted), so a memory peak has its owners in the log.
        constexpr u64 LargeImageBytes = 64ULL << 20;
        if (const u64 host_bytes = ImageMemoryBytes(image);
            host_bytes >= LargeImageBytes && large_images_logged < 512) [[unlikely]] {
            ++large_images_logged;
            LOG_INFO(HW_GPU,
                     "Large image made at {:#x}: {} MiB by the cache's estimate (guest {} MiB), "
                     "format {} {}x{}x{} levels {} layers {}, made by {}; texture cache total now "
                     "{} MiB by the same estimate ({} of 512 logged)",
                     image.gpu_addr, host_bytes >> 20, image.guest_size_bytes >> 20,
                     static_cast<u32>(image.info.format), image.info.size.width,
                     image.info.size.height, image.info.size.depth, image.info.resources.levels,
                     image.info.resources.layers, insert_creator, total_used_memory >> 20,
                     large_images_logged);
        }
        insert_creator = "other";
    }
    // Using "image.gpu_addr" instead of "gpu_addr" is important because it might be different
    const auto [it, is_new] = image_allocs_table.try_emplace(image.gpu_addr);
    if (is_new) {
        it->second = slot_image_allocs.insert();
    }
    slot_image_allocs[it->second].images.push_back(image_id);
    return image_id;
}

template <class P>
ImageId TextureCache<P>::JoinImages(const ImageInfo& info, GPUVAddr gpu_addr, DAddr cpu_addr) {
    ImageInfo new_info = info;
    const size_t size_bytes = CalculateGuestSizeInBytes(new_info);
    const bool broken_views = runtime.HasBrokenTextureViewFormats();
    const bool native_bgr = runtime.HasNativeBgr();
    if (!parked_images.empty() && !park_restoring) [[unlikely]] {
        RestoreParkedOver(new_info, gpu_addr, cpu_addr, size_bytes);
    }
    SCOPE_EXIT {
        if (!park_restoring) {
            park_upload_guest = false;
        }
        if (park_busy != 0 && !park_restoring) [[unlikely]] {
            ReleasePutBack();
        }
    };
    join_overlap_ids.clear();
    join_overlaps_found.clear();
    join_left_aliased_ids.clear();
    join_right_aliased_ids.clear();
    join_ignore_textures.clear();
    join_bad_overlap_ids.clear();
    join_copies_to_do.clear();
    join_alias_indices.clear();
    const bool this_is_linear = info.type == ImageType::Linear;
    const auto region_check = [&](ImageId overlap_id, ImageBase& overlap) {
        if (True(overlap.flags & ImageFlagBits::Remapped)) {
            join_ignore_textures.insert(overlap_id);
            return;
        }
        const bool overlap_is_linear = overlap.info.type == ImageType::Linear;
        if (this_is_linear != overlap_is_linear) {
            return;
        }
        if (this_is_linear && overlap_is_linear) {
            if (info.pitch == overlap.info.pitch && gpu_addr == overlap.gpu_addr) {
                // Alias linear images with the same pitch
                join_left_aliased_ids.push_back(overlap_id);
            }
            return;
        }
        join_overlaps_found.insert(overlap_id);
        constexpr bool strict_size = true;
        // Exact view formats: a pair with an exact colour image on either side takes the
        // broken-views path (copies); other pairs (depth, ASTC) keep their views.
        const bool pair_broken =
            broken_views || runtime.ExactFormatPair(new_info.format, overlap.info.format);
        const std::optional<OverlapResult> solution = ResolveOverlap(
            new_info, gpu_addr, cpu_addr, overlap, strict_size, pair_broken, native_bgr);
        if (solution) {
            gpu_addr = solution->gpu_addr;
            cpu_addr = solution->cpu_addr;
            new_info.resources = solution->resources;
            join_overlap_ids.push_back(overlap_id);
            join_copies_to_do.emplace_back(JoinCopy{false, overlap_id});
            return;
        }
        constexpr auto options = RelaxedOptions::Size | RelaxedOptions::Format;
        const ImageBase new_image_base(new_info, gpu_addr, cpu_addr);
        if (IsSubresource(new_info, overlap, gpu_addr, options, pair_broken, native_bgr)) {
            join_left_aliased_ids.push_back(overlap_id);
            overlap.flags |= ImageFlagBits::Alias;
            join_copies_to_do.emplace_back(JoinCopy{true, overlap_id});
        } else if (IsSubresource(overlap.info, new_image_base, overlap.gpu_addr, options,
                                 pair_broken, native_bgr)) {
            join_right_aliased_ids.push_back(overlap_id);
            overlap.flags |= ImageFlagBits::Alias;
            join_copies_to_do.emplace_back(JoinCopy{true, overlap_id});
        } else {
            join_bad_overlap_ids.push_back(overlap_id);
        }
    };
    ForEachImageInRegion(cpu_addr, size_bytes, region_check);
    const auto region_check_gpu = [&](ImageId overlap_id, ImageBase& overlap) {
        if (!join_overlaps_found.contains(overlap_id)) {
            if (True(overlap.flags & ImageFlagBits::Remapped)) {
                join_ignore_textures.insert(overlap_id);
            }
            if (overlap.gpu_addr == gpu_addr && overlap.guest_size_bytes == size_bytes) {
                join_ignore_textures.insert(overlap_id);
            }
        }
    };
    ForEachSparseImageInRegion(channel_state->gpu_memory.GetID(), gpu_addr, size_bytes,
                               region_check_gpu);

    bool can_rescale = info.rescaleable;
    bool any_rescaled = false;
    for (const auto& copy : join_copies_to_do) {
        if (!can_rescale) {
            break;
        }
        Image& sibling = slot_images[copy.id];
        can_rescale &= ImageCanRescale(sibling);
        any_rescaled |= True(sibling.flags & ImageFlagBits::Rescaled);
    }

    can_rescale &= any_rescaled;

    if (can_rescale) {
        for (const auto& copy : join_copies_to_do) {
            Image& sibling = slot_images[copy.id];
            ScaleUp(sibling);
        }
    } else {
        for (const auto& copy : join_copies_to_do) {
            Image& sibling = slot_images[copy.id];
            ScaleDown(sibling);
        }
    }

    if constexpr (requires { runtime.UseOpaqueAstcFormat(); }) {
        // Opaque ASTC goes to BC1 rather than BC3 when it is re-compressed (the Vulkan runtime
        // decides). The guest data is already there when an image is first used.
        constexpr size_t MaxScanBytes = 64_MiB;
        if (IsPixelFormatASTC(new_info.format) && runtime.UseOpaqueAstcFormat()) {
            const size_t scan_bytes = CalculateGuestSizeInBytes(new_info);
            if (scan_bytes <= MaxScanBytes) {
                // Scanned where it is when it is in one piece; only copied (into the scratch
                // buffer) when the range is split.
                Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead>
                    scan_data(*gpu_memory, gpu_addr, scan_bytes, &astc_scan_buffer);
                new_info.astc_opaque =
                    AstcDataLooksOpaque(std::span<const u8>{scan_data.data(), scan_data.size()});
                ++(new_info.astc_opaque ? astc_opaque_images : astc_alpha_images);
            }
        }
    }
    const ImageId new_image_id = [&] {
        const Common::HitchMeter::ScopedSpan span{Common::HitchMeter::Span::ImageCreate};
        return slot_images.insert(runtime, new_info, gpu_addr, cpu_addr);
    }();
    slot_images[new_image_id].created_frame = frame_tick;
    if (LostLog() && !gauge_deleted.empty()) [[unlikely]] {
        ImageBase& made = slot_images[new_image_id];
        const auto it =
            gauge_deleted.find({made.gpu_addr, static_cast<u64>(made.info.format),
                                u64{made.info.size.width} << 32 | made.info.size.height,
                                static_cast<u64>(made.info.resources.levels)});
        if (it != gauge_deleted.end()) {
            made.remade_after_draw = true;
            made.remade_reason = it->second.reason;
            made.remade_pass = it->second.pass;
            made.remade_prior_write = it->second.gpu_write_frame;
            made.remade_delete_frame = it->second.frame;
            made.remade_downloaded = it->second.downloaded;
            gauge_deleted.erase(it);
        }
    }
    if constexpr (requires(const Image& image) { image.OutOfMemory(); }) {
        if (slot_images[new_image_id].OutOfMemory()) {
            // Left out of the cache: lookups see no image (a null view) and make it again once
            // the collector has freed memory.
            slot_images.erase(new_image_id);
            static u32 logged{};
            if (logged++ < 32) {
                LOG_ERROR(HW_GPU, "No memory for the {}x{}x{} image at {:#x} (format {}); skipping it",
                          new_info.size.width, new_info.size.height, new_info.size.depth, gpu_addr,
                          static_cast<u32>(new_info.format));
            }
            return ImageId{};
        }
    }
    Image& new_image = slot_images[new_image_id];
    if constexpr (requires(Runtime & rt, const ImageBase & base) { rt.ImageWatchCreate(base); }) {
        runtime.ImageWatchCreate(new_image, new_image_id);
    }
    if (const auto it = recent_deletions.find(gpu_addr); it != recent_deletions.end()) {
        if (std::chrono::steady_clock::now() - it->second.at <= RecentDeletionTime) {
            if (it->second.shape != DeletionShape(new_image)) {
                ++images_made_over_recent_address;
                images_made_over_collected_address += it->second.collected ? 1 : 0;
            } else if (it->second.collected) {
                ++images_remade_after_collect;
                const u64 gap = frame_tick - (std::min)(frame_tick, it->second.last_use);
                // Back after more than 600 frames is a scene coming back, not a loop.
                if (const u64 cap = ThrashGuardCap();
                    cap != 0 && it->second.last_use != 0 && gap <= ThrashGuardMaxFrames) {
                    const u64 keep = (std::max)(
                        it->second.thrash_keep,
                        std::clamp<u64>(gap + gap / 4 + 2, 2, ThrashGuardMaxFrames));
                    const u64 bytes = ImageMemoryBytes(new_image);
                    if (thrash_guarded_bytes + bytes <= cap) {
                        new_image.thrash_keep_frames = keep;
                        thrash_guarded_bytes += bytes;
                        ++thrash_marked;
                        thrash_keep_sum += keep;
                    } else {
                        ++thrash_marked_full;
                    }
                }
            }
        }
        recent_deletions.erase(it);
    }

    new_image.allocation_tick = frame_tick;
    if (new_info.resources.layers > 1 && VideoCore::Surface::GetFormatType(new_info.format) ==
                                             VideoCore::Surface::SurfaceType::Depth) {
        depth_layers_absorbed += join_overlap_ids.size(); // older images that become its layers
    }
    if (VideoCore::Surface::GetFormatType(new_info.format) ==
            VideoCore::Surface::SurfaceType::Depth &&
        new_info.size.width >= 512) {
        // Which depth images are made, and by whom (a target drawn into a layer of a sampled
        // array shows as a one-layer image inside the array's range).
        static u32 logged = 0;
        if (logged < 48) {
            ++logged;
            LOG_INFO(HW_GPU,
                     "Depth image made by {}: {:#x}, guest {} bytes, format {}, type {}, "
                     "{}x{}x{}, levels {}, layers {}, layer stride {}, block {}/{}/{}, bad "
                     "overlaps {}, aliases {}, absorbed {} ({} of 48 logged)",
                     insert_creator, gpu_addr, new_image.guest_size_bytes,
                     static_cast<u32>(new_info.format), static_cast<u32>(new_info.type),
                     new_info.size.width, new_info.size.height, new_info.size.depth,
                     new_info.resources.levels, new_info.resources.layers, new_info.layer_stride,
                     new_info.block.width, new_info.block.height, new_info.block.depth,
                     join_bad_overlap_ids.size(),
                     join_left_aliased_ids.size() + join_right_aliased_ids.size(),
                     join_overlap_ids.size(), logged);
        }
    }
    {
        // Which shapes are being created (periodic log): format, type, levels, layers, size.
        const u64 key = (u64{static_cast<u32>(new_info.format)} << 56) |
                        (u64{static_cast<u32>(new_info.type)} << 52) |
                        (u64{static_cast<u32>(new_info.resources.levels) & 0xF} << 48) |
                        (u64{static_cast<u32>(new_info.resources.layers) & 0xFFF} << 36) |
                        (u64{new_info.size.width & 0x3FFFF} << 18) | (new_info.size.height & 0x3FFFF);
        if (debug_stats) {
            auto& shape = created_shapes[key];
            ++shape.first;
            shape.second = gpu_addr;
        }
        ++images_created;
        ++emergency_window_created;
        if (!join_overlap_ids.empty()) {
            ++Nx2DeleteReasons::g_created_joining;
        }
    }

    if (!gpu_memory->IsContinuousRange(new_image.gpu_addr, new_image.guest_size_bytes) &&
        new_info.is_sparse) {
        new_image.flags |= ImageFlagBits::Sparse;
    }

    for (const ImageId overlap_id : join_ignore_textures) {
        Image& overlap = slot_images[overlap_id];
        // Remapped images no longer describe the current guest memory. Discard their GPU
        // contents rather than downloading them through the replacement mapping.
        if (True(overlap.flags & ImageFlagBits::GpuModified) &&
            False(overlap.flags & ImageFlagBits::Remapped)) {
            UNIMPLEMENTED();
        }
        if (True(overlap.flags & ImageFlagBits::Tracked)) {
            UntrackImage(overlap, overlap_id);
        }
        UnregisterImage(overlap_id);
        Nx2DeleteReasons::Note(Nx2DeleteReasons::JoinRemapped); // TC_LOG
        DeleteImage(overlap_id);
    }

    // A new render target that the clear binding it overwrites whole (every channel, the whole
    // image) needs no upload from guest memory first: a game creates ~4 such targets a
    // frame outdoors, and uploading them was ~15% of the GPU back thread.
    const auto overwritten_by_clear = [&] {
        if (!clearing_render_targets || !join_copies_to_do.empty() ||
            new_info.type != ImageType::e2D || new_info.resources.levels != 1 ||
            new_info.resources.layers != 1 || new_info.num_samples != 1) {
            return false;
        }
        const auto& regs = maxwell3d->regs;
        const auto& surface = regs.clear_surface;
        if (surface.layer != 0) {
            return false;
        }
        const u32 width = new_info.size.width;
        const u32 height = new_info.size.height;
        if (!ClearCovers(width, height)) {
            return false;
        }
        // The clear covers the framebuffer's render area, the smallest bound target.
        for (u32 index = 0; index < regs.rt_control.count && index < NUM_RT; ++index) {
            const auto& rt = regs.rt[index];
            if (rt.Address() != 0 && rt.format != Tegra::RenderTargetFormat::NONE &&
                (rt.width < width || rt.height < height)) {
                return false;
            }
        }
        if (regs.zeta_enable && regs.zeta.Address() != 0 &&
            (regs.zeta_size.width < width || regs.zeta_size.height < height)) {
            return false;
        }
        const bool is_depth_target = regs.zeta_enable && regs.zeta.Address() == gpu_addr;
        const bool full_stencil = surface.S && regs.stencil_front_mask == 0xFF;
        switch (VideoCore::Surface::GetFormatType(new_info.format)) {
        case VideoCore::Surface::SurfaceType::ColorTexture: {
            // OpenGL clears draw buffer RT, which writes target rt_control.Map(RT).
            const u32 index = surface.RT;
            return surface.R && surface.G && surface.B && surface.A && index < NUM_RT &&
                   index < regs.rt_control.count && regs.rt_control.Map(index) == index &&
                   regs.rt[index].Address() == gpu_addr;
        }
        case VideoCore::Surface::SurfaceType::Depth:
            return is_depth_target && surface.Z;
        case VideoCore::Surface::SurfaceType::Stencil:
            return is_depth_target && full_stencil;
        case VideoCore::Surface::SurfaceType::DepthStencil:
            return is_depth_target && surface.Z && full_stencil;
        default:
            return false;
        }
    };
    std::ranges::sort(join_copies_to_do, [this](const JoinCopy& lhs, const JoinCopy& rhs) {
        const ImageBase& lhs_image = slot_images[lhs.id];
        const ImageBase& rhs_image = slot_images[rhs.id];
        return lhs_image.modification_tick < rhs_image.modification_tick;
    });

    ImageBase& new_image_base = new_image;
    for (const ImageId aliased_id : join_right_aliased_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        size_t alias_index = new_image_base.aliased_images.size();
        if (!AddImageAlias(new_image_base, aliased, new_image_id, aliased_id)) {
            continue;
        }
        join_alias_indices.emplace(aliased_id, alias_index);
        new_image.flags |= ImageFlagBits::Alias;
    }
    for (const ImageId aliased_id : join_left_aliased_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        size_t alias_index = new_image_base.aliased_images.size();
        if (!AddImageAlias(aliased, new_image_base, aliased_id, new_image_id)) {
            continue;
        }
        join_alias_indices.emplace(aliased_id, alias_index);
        new_image.flags |= ImageFlagBits::Alias;
    }
    for (const ImageId aliased_id : join_bad_overlap_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        aliased.overlapping_images.push_back(new_image_id);
        new_image.overlapping_images.push_back(aliased_id);
        if (aliased.info.resources.levels == 1 && aliased.info.block.depth == 0 &&
            aliased.overlapping_images.size() > 1) {
            aliased.flags |= ImageFlagBits::BadOverlap;
            ++tc_bad_overlap_set;
            tc_bad_overlap_set_depth += VideoCore::Surface::GetFormatType(aliased.info.format) ==
                                                VideoCore::Surface::SurfaceType::Depth
                                            ? 1
                                            : 0;
        }
        if (new_image.info.resources.levels == 1 && new_image.info.block.depth == 0 &&
            new_image.overlapping_images.size() > 1) {
            new_image.flags |= ImageFlagBits::BadOverlap;
            ++tc_bad_overlap_set;
            tc_bad_overlap_set_depth += VideoCore::Surface::GetFormatType(new_info.format) ==
                                                VideoCore::Surface::SurfaceType::Depth
                                            ? 1
                                            : 0;
        }
    }

    // DUFOLIUM_FREE_SUPERSEDED: the images the new one overlaps and keeps (aliases and bad
    // overlaps) are checked at the frame's end: once newer GPU writes hold all their bytes,
    // they are dead copies (T-153: 2,487 of 2,612 MiB made in 10 s sat over live images).
    if (FreeSupersededEnabled()) {
        for (const auto* ids : {&join_left_aliased_ids, &join_right_aliased_ids,
                                &join_bad_overlap_ids}) {
            for (const ImageId overlap_id : *ids) {
                supersede_candidates.insert_or_assign(overlap_id.index, frame_tick);
            }
        }
    }

    // The copy from an alias into the new image, or null when the loop below skips it.
    const auto alias_copy = [&](const JoinCopy& copy) -> const AliasedImage* {
        if (!copy.is_alias) {
            return nullptr;
        }
        const Image& overlap = slot_images[copy.id];
        if (!overlap.IsSafeGpuCopy() || overlap.info.num_samples != new_image.info.num_samples) {
            return nullptr;
        }
        const auto alias_pointer = join_alias_indices.find(copy.id);
        if (alias_pointer == join_alias_indices.end()) {
            return nullptr;
        }
        return &new_image.aliased_images[alias_pointer->second];
    };
    // Copies run oldest first. When one of them writes the whole image, the upload from guest
    // memory and the alias copies before it would be overwritten whole: neither is made. A game
    // resizes a shadow map every frame in parts of a forest area, at the same address:
    // each size is a new depth target and a new texture, both copied from older sizes, and their
    // uploads took up to 17% of the GPU back thread there. Only at 1x: a rescaled copy's extent is
    // the scaled guest mip size, which can fall short of the host mip (a 5 px wide image at 2x:
    // host mip 1 is 5 px, the copy 4).
    size_t first_copy = 0;
    bool copied_whole = false;
    for (size_t index = join_copies_to_do.size(); !can_rescale && index-- > 0;) {
        const AliasedImage* const aliased = alias_copy(join_copies_to_do[index]);
        if (aliased != nullptr &&
            CopiesWriteWholeImage(new_image, slot_images[aliased->id], aliased->copies)) {
            first_copy = index;
            copied_whole = true;
            break;
        }
    }
    const bool cleared_whole = overwritten_by_clear();
    if (cleared_whole && FreeSupersededAtCreateEnabled()) {
        // A load makes targets faster than the frame-end check frees them (T-160: images +509 MiB
        // in the 10 s of the town load, frames seconds apart). The clear binding this image
        // overwrites every byte of it, so an older image wholly inside its range holds only
        // bytes the clear replaces: nothing to download. It never copies from them here
        // (overwritten_by_clear needs no copies), and one used this frame stays.
        const u64 begin = new_image.gpu_addr;
        const u64 end = new_image.gpu_addr + new_image.guest_size_bytes;
        constexpr ImageFlagBits SkipFlags =
            ImageFlagBits::Sparse | ImageFlagBits::Remapped | ImageFlagBits::IsDecoding |
            ImageFlagBits::Unbacked | ImageFlagBits::UnwrittenSparse |
            ImageFlagBits::SparseLayers | ImageFlagBits::SparseTiles;
        boost::container::small_vector<ImageId, 8> covered;
        for (const auto* ids : {&join_left_aliased_ids, &join_right_aliased_ids,
                                &join_bad_overlap_ids}) {
            for (const ImageId old_id : *ids) {
                const ImageBase& old = slot_images[old_id];
                if (old.gpu_addr < begin || old.gpu_addr + old.guest_size_bytes > end ||
                    True(old.flags & SkipFlags) || False(old.flags & ImageFlagBits::Registered) ||
                    old.lru_index == SIZE_MAX || lru_cache.GetTick(old.lru_index) >= frame_tick ||
                    std::ranges::find(covered, old_id) != covered.end()) {
                    continue;
                }
                covered.push_back(old_id);
            }
        }
        for (const ImageId old_id : covered) {
            Image& old = slot_images[old_id];
            ++superseded_at_create;
            superseded_at_create_bytes += ImageMemoryBytes(old);
            if (True(old.flags & ImageFlagBits::Tracked)) {
                UntrackImage(old, old_id);
            }
            UnregisterImage(old_id);
            Nx2DeleteReasons::Note(Nx2DeleteReasons::SupersededAtCreate); // TC_LOG
            DeleteImage(old_id);
        }
    }
    if (cleared_whole) {
        // Stays CpuModified: UpdateRenderTargets' PrepareImage drops the upload only when
        // ClearInvalidates agrees the clear covers the whole image, and uploads it otherwise.
        runtime.TransitionImageLayout(new_image);
    } else if (copied_whole) {
        // What RefreshContents does, without the upload.
        new_image.flags &= ~ImageFlagBits::CpuModified;
        if (False(new_image.flags & ImageFlagBits::Tracked)) {
            TrackImage(new_image, new_image_id);
        }
        runtime.TransitionImageLayout(new_image);
    } else {
        // TODO: Only upload what we need
        refresh_use = 2;
        RefreshContents(new_image, new_image_id);
        refresh_use = 3;
        if (VerifyUploads()) [[unlikely]] {
            // Log only: the new image's base came from guest bytes that a collector download
            // of old GPU contents was the last of our writes to touch.
            static u64 made{}, named{};
            static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
            Common::Nx2OurWrites::Record writer;
            if (Common::Nx2OurWrites::Find(new_image.cpu_addr, new_image.guest_size_bytes,
                                           writer) &&
                writer.tag.kind != nullptr &&
                std::string_view{writer.tag.kind} == "collector download" &&
                writer.frame > writer.tag.gpu_write_frame + 600) {
                ++made;
                if (named < 8) {
                    ++named;
                    LOG_INFO(HW_GPU,
                             "Image made whose base upload read pages last written by an old "
                             "collector download: {:#x}+{:#x} device {:#x} format {} {}x{} "
                             "levels {}; the download: device {:#x}+{:#x} of format {} {}x{} at "
                             "{:#x}, {} frames ago, its GPU write {} frames before it, pass {}",
                             new_image.gpu_addr, new_image.guest_size_bytes, new_image.cpu_addr,
                             static_cast<u32>(new_image.info.format), new_image.info.size.width,
                             new_image.info.size.height, new_image.info.resources.levels,
                             writer.addr, writer.size, writer.tag.format, writer.tag.width,
                             writer.tag.height, writer.tag.gpu_addr,
                             frame_tick - (std::min)(frame_tick, writer.frame),
                             writer.frame - writer.tag.gpu_write_frame, writer.tag.pass);
                }
            }
            if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
                LOG_INFO(HW_GPU,
                         "Images made whose base upload read pages last written by an old "
                         "collector download in 10 s: {}",
                         made);
                made = named = 0;
                next_log = now + std::chrono::seconds{10};
            }
        }
    }
    if (Traced(new_image)) [[unlikely]] {
        std::string sources;
        for (size_t n = 0; n < join_copies_to_do.size() && n < 6; ++n) {
            const ImageBase& source = slot_images[join_copies_to_do[n].id];
            sources += fmt::format(" [{:#x} f{} {}x{} L{} M{} {}{}{}]", source.gpu_addr,
                                   static_cast<u32>(source.info.format), source.info.size.width,
                                   source.info.size.height, source.info.resources.layers,
                                   source.info.resources.levels,
                                   join_copies_to_do[n].is_alias ? "alias " : "joined ",
                                   True(source.flags & ImageFlagBits::GpuModified) ? "G" : "-",
                                   True(source.flags & ImageFlagBits::CpuModified) ? "C" : "-");
        }
        std::string bad;
        for (size_t n = 0; n < join_bad_overlap_ids.size() && n < 6; ++n) {
            const ImageBase& other = slot_images[join_bad_overlap_ids[n]];
            bad += fmt::format(" [{:#x} f{} {}x{} L{} M{} {}{}]", other.gpu_addr,
                               static_cast<u32>(other.info.format), other.info.size.width,
                               other.info.size.height, other.info.resources.layers,
                               other.info.resources.levels,
                               True(other.flags & ImageFlagBits::GpuModified) ? "G" : "-",
                               True(other.flags & ImageFlagBits::CpuModified) ? "C" : "-");
        }
        Trace(new_image, "created",
              fmt::format("by {}; copy sources {}:{}; bad overlaps (no copy) {}:{}",
                          insert_creator, join_copies_to_do.size(), sources,
                          join_bad_overlap_ids.size(), bad));
    }
    if (EvictLog() && !park_restoring) [[unlikely]] {
        const DAddr begin = new_image.cpu_addr;
        const DAddr end = new_image.cpu_addr + new_image.guest_size_bytes;
        for (const RecentEvict& evict : recent_evicts) {
            if (evict.frame == 0 || evict.begin >= end || begin >= evict.end) {
                continue;
            }
            if (frame_tick - evict_log_window >= 600) {
                evict_log_window = frame_tick;
                evict_logged = remake_logged = other_delete_logged = 0;
            }
            if (remake_logged < 96) {
                ++remake_logged;
                std::string sources;
                for (size_t n = 0; n < join_copies_to_do.size() && n < 4; ++n) {
                    const ImageBase& source = slot_images[join_copies_to_do[n].id];
                    sources += fmt::format(
                        " [{:#x} {}x{} layers {} format {}{}{}{}]", source.gpu_addr,
                        source.info.size.width, source.info.size.height,
                        source.info.resources.layers, static_cast<u32>(source.info.format),
                        join_copies_to_do[n].is_alias ? " alias" : "",
                        True(source.flags & ImageFlagBits::GpuModified) ? " GPU-written"
                                                                        : " NOT GPU-written: no copy",
                        source.park_back_frame == (std::max)(frame_tick, u64{1})
                            ? " put back from park now"
                            : "");
                }
                LOG_INFO(HW_GPU,
                         "Made over an image evicted in use {} frames ago ({:#x}+{:#x}): {:#x} "
                         "(cpu {:#x}), guest {} bytes, format {}, {}x{}x{}, levels {}, layers {}, "
                         "by {}; base before copies: {}; then copies from {} older images:{}; aliases "
                         "{}, bad overlaps {}; park this join: put back {}, guest upload forced {}",
                         frame_tick - evict.frame, evict.begin, evict.end - evict.begin,
                         new_image.gpu_addr, new_image.cpu_addr, new_image.guest_size_bytes,
                         static_cast<u32>(new_info.format), new_info.size.width,
                         new_info.size.height, new_info.size.depth, new_info.resources.levels,
                         new_info.resources.layers, insert_creator,
                         cleared_whole  ? "nothing (the clear being drawn covers it)"
                         : copied_whole ? "a copy from an older image"
                         : new_image.undefined_frame == (std::max)(frame_tick, u64{1})
                             ? "UNDEFINED contents"
                             : "an upload from guest memory",
                         join_copies_to_do.size(), sources,
                         join_left_aliased_ids.size() + join_right_aliased_ids.size(),
                         join_bad_overlap_ids.size(), park_busy != 0 ? "yes" : "see park line",
                         park_upload_guest ? "yes" : "no");
            }
            break;
        }
    }

    if (can_rescale) {
        ScaleUp(new_image);
    } else {
        ScaleDown(new_image);
    }

    for (size_t index = 0; index < join_copies_to_do.size(); ++index) {
        const JoinCopy& copy_object = join_copies_to_do[index];
        Image& overlap = slot_images[copy_object.id];
        if (copy_object.is_alias) {
            const AliasedImage* const aliased =
                index >= first_copy ? alias_copy(copy_object) : nullptr;
            if (aliased == nullptr) {
                if constexpr (requires(Runtime & rt, const ImageBase & base, GPUVAddr other_addr,
                                       bool copied) {
                                  rt.ImageWatchJoin(base, other_addr, copied);
                              }) {
                    runtime.ImageWatchJoin(new_image, overlap.gpu_addr, false, new_image_id);
                }
                continue;
            }
            CopyImage(new_image_id, aliased->id, aliased->copies);
            if constexpr (requires(Runtime & rt, const ImageBase & base, GPUVAddr other_addr,
                                   bool copied) {
                              rt.ImageWatchJoin(base, other_addr, copied);
                          }) {
                runtime.ImageWatchJoin(new_image, overlap.gpu_addr, true, new_image_id);
            }
            SetModificationTick(slot_images, new_image, overlap.modification_tick);
            continue;
        }
        const bool stale_source =
            True(overlap.flags & ImageFlagBits::GpuModified) &&
            True(overlap.flags & ImageFlagBits::CpuModified);
        if (True(overlap.flags & ImageFlagBits::GpuModified) && LostLog()) [[unlikely]] {
            // Log only: joins that copy from a GPU-written image a CPU write has marked since
            // (the copy puts older GPU contents over the new image's guest upload), and images
            // that become GPU-written only by such a join copy.
            using Key = std::array<u32, 6>;
            static std::map<Key, u64> stale_classes;
            static std::map<std::array<u32, 3>, u64> inherited_classes;
            static u64 stale{}, inherited{}, named{};
            static auto next_log = std::chrono::steady_clock::now() + std::chrono::seconds{10};
            if (stale_source) {
                ++stale;
                ++stale_classes[{static_cast<u32>(overlap.info.format), overlap.info.size.width,
                                 overlap.info.size.height, static_cast<u32>(new_info.format),
                                 new_info.size.width, new_info.size.height}];
                if (named < 4) {
                    ++named;
                    LOG_INFO(HW_GPU,
                             "Join copies a CPU-marked GPU-written image over a new image{}: "
                             "source {:#x} format {} {}x{} written {} frames ago -> new {:#x} "
                             "format {} {}x{} layers {} levels {}",
                             JoinSafeCopy() ? " (left out)" : "", overlap.gpu_addr,
                             static_cast<u32>(overlap.info.format), overlap.info.size.width,
                             overlap.info.size.height,
                             frame_tick - (std::min)(frame_tick, overlap.gpu_write_frame),
                             new_image.gpu_addr, static_cast<u32>(new_info.format),
                             new_info.size.width, new_info.size.height,
                             new_info.resources.layers, new_info.resources.levels);
                }
            }
            if (!(stale_source && JoinSafeCopy()) &&
                False(new_image.flags & ImageFlagBits::GpuModified)) {
                ++inherited;
                ++inherited_classes[{static_cast<u32>(new_info.format), new_info.size.width,
                                     new_info.size.height}];
            }
            if (const auto now = std::chrono::steady_clock::now(); now >= next_log) {
                LOG_INFO(HW_GPU,
                         "Join copies from CPU-marked GPU-written images in 10 s: {} (must be 0); "
                         "images made GPU-written only by a join copy: {}; partial writes that "
                         "hit such images: {}; join safe copy: {} stale copies left out since "
                         "boot",
                         stale, inherited, inherited_partial_hits, join_safe_left_out);
                const auto top = [](const auto& classes, const char* what) {
                    std::vector<std::pair<typename std::decay_t<decltype(classes)>::key_type, u64>>
                        order(classes.begin(), classes.end());
                    std::ranges::sort(order, [](const auto& left, const auto& right) {
                        return left.second > right.second;
                    });
                    for (size_t n = 0; n < order.size() && n < 8; ++n) {
                        std::string text;
                        for (const u32 value : order[n].first) {
                            text += fmt::format(" {}", value);
                        }
                        LOG_INFO(HW_GPU, "{} class {} of {}:{}: {}", what, n + 1, order.size(),
                                 text, order[n].second);
                    }
                };
                top(stale_classes, "Stale join copy (source format W H, new format W H)");
                top(inherited_classes, "Inherited GPU-written (format W H)");
                stale_classes.clear();
                inherited_classes.clear();
                stale = inherited = named = 0;
                inherited_partial_hits = 0;
                next_log = now + std::chrono::seconds{10};
            }
        }
        if (stale_source && JoinSafeCopy()) [[unlikely]] {
            // The guest bytes the new image just uploaded are newer than this image's contents.
            ++join_safe_left_out;
        } else if (True(overlap.flags & ImageFlagBits::GpuModified)) {
            if (False(new_image.flags & ImageFlagBits::GpuModified)) {
                new_image.gpu_inherited = true;
            }
            new_image.flags |= ImageFlagBits::GpuModified;
            const auto& resolution = Settings::values.resolution_info;
            const SubresourceBase base = new_image.TryFindBase(overlap.gpu_addr).value();
            const u32 up_scale = can_rescale ? resolution.up_scale : 1;
            const u32 down_shift = can_rescale ? resolution.down_shift : 0;
            auto copies = MakeShrinkImageCopies(new_info, overlap.info, base, up_scale, down_shift);
            if (overlap.info.num_samples != new_image.info.num_samples) {
                runtime.CopyImageMSAA(new_image, overlap, copies);
            } else {
                runtime.CopyImage(new_image, overlap, copies);
            }
            if (CrossCopy::On() && new_image.info.format != overlap.info.format) [[unlikely]] {
                new_image.cross_format_copy = true;
                ++CrossCopy::GetStats().copies;
            }
            if constexpr (requires(Runtime & rt, const ImageBase & base, GPUVAddr other_addr,
                                   bool copied) {
                              rt.ImageWatchJoin(base, other_addr, copied);
                          }) {
                runtime.ImageWatchJoin(new_image, overlap.gpu_addr, true, new_image_id);
            }
            SetModificationTick(slot_images, new_image, overlap.modification_tick);
        } else if constexpr (requires(Runtime & rt, const ImageBase & base, GPUVAddr other_addr,
                                      bool copied) {
                                 rt.ImageWatchJoin(base, other_addr, copied);
                             }) {
            runtime.ImageWatchJoin(new_image, overlap.gpu_addr, false, new_image_id);
        }
        if (True(overlap.flags & ImageFlagBits::Tracked)) {
            UntrackImage(overlap, copy_object.id);
        }
        UnregisterImage(copy_object.id);
        Nx2DeleteReasons::Note(Nx2DeleteReasons::Joined); // TC_LOG
        DeleteImage(copy_object.id);
    }

    RegisterImage(new_image_id);
    return new_image_id;
}

template <class P>
std::optional<typename TextureCache<P>::BlitImages> TextureCache<P>::GetBlitImages(
    const Tegra::Engines::Fermi2D::Surface& dst, const Tegra::Engines::Fermi2D::Surface& src,
    const Tegra::Engines::Fermi2D::Config& copy) {

    constexpr auto FIND_OPTIONS = RelaxedOptions::Samples;
    const GPUVAddr dst_addr = dst.Address();
    const GPUVAddr src_addr = src.Address();
    ImageInfo dst_info(dst);
    ImageInfo src_info(src);
    const bool can_be_depth_blit =
        dst_info.format == src_info.format && copy.filter == Tegra::Engines::Fermi2D::Filter::Point;
    ImageId dst_id;
    ImageId src_id;
    RelaxedOptions try_options = FIND_OPTIONS;
    if (can_be_depth_blit) {
        try_options |= RelaxedOptions::Format;
    }
    do {
        has_deleted_images = false;
        src_id = FindImage(src_info, src_addr, try_options);
        dst_id = FindImage(dst_info, dst_addr, try_options);
        if (!copy.must_accelerate) {
            do {
                if (!src_id && !dst_id) {
                    return std::nullopt;
                }
                if (src_id && True(slot_images[src_id].flags & ImageFlagBits::GpuModified)) {
                    break;
                }
                if (dst_id && True(slot_images[dst_id].flags & ImageFlagBits::GpuModified)) {
                    break;
                }
                return std::nullopt;
            } while (false);
        }
        const ImageBase* const src_image = src_id ? &slot_images[src_id] : nullptr;
        if (src_image && src_image->info.num_samples > 1) {
            RelaxedOptions find_options{FIND_OPTIONS | RelaxedOptions::ForceBrokenViews};
            src_id = FindOrInsertImage(src_info, src_addr, find_options);
            dst_id = FindOrInsertImage(dst_info, dst_addr, find_options);
            if (has_deleted_images) {
                continue;
            }
            break;
        }
        if (can_be_depth_blit) {
            const ImageBase* const dst_image = dst_id ? &slot_images[dst_id] : nullptr;
            DeduceBlitImages(dst_info, src_info, dst_image, src_image);
            if (GetFormatType(dst_info.format) != GetFormatType(src_info.format)) {
                continue;
            }
        }
        if (!src_id) {
            src_id = InsertImage(src_info, src_addr, RelaxedOptions{});
        }
        if (!dst_id) {
            dst_id = InsertImage(dst_info, dst_addr, RelaxedOptions{});
        }
    } while (has_deleted_images);
    if (!src_id || !dst_id) {
        if (g_trace_blit) [[unlikely]] {
            LOG_INFO(HW_GPU, "Blit refused: no image (src {} format {}, dst {} format {})",
                     static_cast<bool>(src_id), static_cast<u32>(src_info.format), static_cast<bool>(dst_id),
                     static_cast<u32>(dst_info.format));
        }
        return std::nullopt;
    }
    const ImageBase& src_image = slot_images[src_id];
    const ImageBase& dst_image = slot_images[dst_id];
    const bool native_bgr = runtime.HasNativeBgr();
    if (GetFormatType(dst_info.format) != GetFormatType(dst_image.info.format) ||
        GetFormatType(src_info.format) != GetFormatType(src_image.info.format) ||
        !VideoCore::Surface::IsViewCompatible(dst_info.format, dst_image.info.format, false,
                                              native_bgr) ||
        !VideoCore::Surface::IsViewCompatible(src_info.format, src_image.info.format, false,
                                              native_bgr)) {
        // Make sure the images match the expected format.
        do {
            has_deleted_images = false;
            src_id = FindOrInsertImage(src_info, src_addr, RelaxedOptions{});
            dst_id = FindOrInsertImage(dst_info, dst_addr, RelaxedOptions{});
        } while (has_deleted_images);
        if (!src_id || !dst_id) {
            if (g_trace_blit) [[unlikely]] {
                LOG_INFO(HW_GPU,
                         "Blit refused after format match: src {} format {}, dst {} format {}",
                         static_cast<bool>(src_id), static_cast<u32>(src_info.format), static_cast<bool>(dst_id),
                         static_cast<u32>(dst_info.format));
            }
            return std::nullopt;
        }
    }
    return {BlitImages{
        .dst_id = dst_id,
        .src_id = src_id,
        .dst_format = dst_info.format,
        .src_format = src_info.format,
    }};
}

template <class P>
ImageId TextureCache<P>::FindDMAImage(const ImageInfo& info, GPUVAddr gpu_addr) {
    const std::optional<DAddr> cpu_addr = ImageCpuAddress(gpu_addr, CalculateGuestSizeInBytes(info));
    if (!cpu_addr) {
        return ImageId{};
    }
    ImageId image_id{};
    boost::container::small_vector<ImageId, 8> image_ids;
    const auto lambda = [&](ImageId existing_image_id, ImageBase& existing_image) {
        if (True(existing_image.flags & ImageFlagBits::Remapped)) {
            return false;
        }
        if (info.type == ImageType::Linear || existing_image.info.type == ImageType::Linear)
            [[unlikely]] {
            const bool strict_size = True(existing_image.flags & ImageFlagBits::Strong);
            const ImageInfo& existing = existing_image.info;
            if (existing_image.gpu_addr == gpu_addr && existing.type == info.type &&
                existing.pitch == info.pitch &&
                IsPitchLinearSameSize(existing, info, strict_size) &&
                IsViewCompatible(existing.format, info.format, false, true)) {
                image_id = existing_image_id;
                image_ids.push_back(existing_image_id);
                return true;
            }
        } else if (IsSubCopy(info, existing_image, gpu_addr)) {
            if (True(existing_image.flags & ImageFlagBits::Unbacked)) {
                static u32 logged{};
                if (logged++ < 64) {
                    LOG_INFO(HW_GPU, "DMA copy at {:#x} ({}x{}) into unbacked image {:#x}", gpu_addr,
                             info.size.width, info.size.height, existing_image.gpu_addr);
                }
            }
            image_id = existing_image_id;
            image_ids.push_back(existing_image_id);
            return true;
        }
        return false;
    };
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), lambda);
    if (image_ids.size() <= 1) [[likely]] {
        return image_id;
    }
    auto image_ids_compare = [this](ImageId a, ImageId b) {
        auto& image_a = slot_images[a];
        auto& image_b = slot_images[b];
        return image_a.modification_tick < image_b.modification_tick;
    };
    return *std::ranges::max_element(image_ids, image_ids_compare);
}

template <class P>
std::pair<u32, u32> TextureCache<P>::PrepareDmaImage(ImageId dst_id, GPUVAddr base_addr,
                                                     bool mark_as_modified) {
    // As in BlitImage: land a parked deferred clear before the DMA write, but only when the
    // write happens (mark_as_modified); a read-only access writes nothing.
    if (mark_as_modified) {
        runtime.FlushDeferredClear();
    }
    const auto& image = slot_images[dst_id];
    const auto base = image.TryFindBase(base_addr);
    gpu_write_origin = "DMA copy";
    PrepareImage(dst_id, mark_as_modified, false);
    gpu_write_origin = "copy, storage image or other";
    const auto& new_image = slot_images[dst_id];
    lru_cache.Touch(new_image.lru_index, frame_tick);
    return std::make_pair(base->level, base->layer);
}

template <class P>
SamplerId TextureCache<P>::FindSampler(const TSCEntry& config, bool compute) {
    if (std::ranges::all_of(config.raw, [](u64 value) { return value == 0; })) {
        return NULL_SAMPLER_ID;
    }
    const auto [pair, is_new] = channel_state->samplers.try_emplace(config);
    if (is_new) {
        pair->second = slot_samplers.insert(runtime, config);
    }
    return pair->second;
}

template <class P>
ImageViewId TextureCache<P>::FindColorBuffer(size_t index) {
    const auto& regs = maxwell3d->regs;
    if (index >= regs.rt_control.count) {
        return ImageViewId{};
    }
    const auto& rt = regs.rt[index];
    const GPUVAddr gpu_addr = rt.Address();
    if (gpu_addr == 0) {
        return ImageViewId{};
    }
    if (rt.format == Tegra::RenderTargetFormat::NONE) {
        return ImageViewId{};
    }
    const ImageInfo info(regs.rt[index], regs.anti_alias_samples_mode);
    return FindRenderTargetView(info, gpu_addr);
}

template <class P>
ImageViewId TextureCache<P>::FindDepthBuffer() {
    const auto& regs = maxwell3d->regs;
    if (!regs.zeta_enable) {
        return ImageViewId{};
    }
    const GPUVAddr gpu_addr = regs.zeta.Address();
    if (gpu_addr == 0) {
        return ImageViewId{};
    }
    ImageInfo info(regs.zeta, regs.zeta_size, regs.anti_alias_samples_mode);
    // DUFOLIUM_TEST_DEPTH_SQUARE=1: a depth target whose width is the square size padded to
    // whole GOBs (drawn 1024 wide, sampled 1000x1000 at the same address) is looked up at the
    // square size when the surface clip lies inside it, so drawing and sampling share one image
    // instead of two that overlap and copy. The guest layout of both sizes must be the same.
    static const bool depth_square = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_DEPTH_SQUARE");
        const bool enabled = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Depth targets looked up at the square size inside the clip: {}",
                 enabled ? "on (DUFOLIUM_TEST_DEPTH_SQUARE=1)" : "off (default)");
        return enabled;
    }();
    if (depth_square && info.type == ImageType::e2D && info.num_samples == 1 &&
        info.resources.levels == 1 && info.size.width > info.size.height) [[unlikely]] {
        ImageInfo square = info;
        square.size.width = info.size.height;
        const auto& clip = regs.surface_clip;
        if (clip.x + clip.width <= square.size.width &&
            clip.y + clip.height <= square.size.height &&
            IsBlockLinearSizeCompatibleBPPRelaxed(info, square, 0, 0) &&
            CalculateGuestSizeInBytes(square) == CalculateGuestSizeInBytes(info)) {
            ++depth_square_resolved;
            info = square;
        } else {
            ++depth_square_refused;
        }
    }
    return FindRenderTargetView(info, gpu_addr);
}

template <class P>
ImageViewId TextureCache<P>::FindRenderTargetView(const ImageInfo& info, GPUVAddr gpu_addr) {
    static constexpr u32 MaxRenderTargetSize = 32768;
    static constexpr s32 MaxRenderTargetLayers = 2048;
    if (info.size.width == 0 || info.size.height == 0 || info.size.width > MaxRenderTargetSize ||
        info.size.height > MaxRenderTargetSize || info.resources.layers > MaxRenderTargetLayers) {
        LOG_ERROR(HW_GPU, "Ignoring {}x{} render target with {} layers at {:#x}", info.size.width,
                  info.size.height, info.resources.layers, gpu_addr);
        return ImageViewId{};
    }
    ImageId image_id{};
    bool delete_state = has_deleted_images;
    do {
        has_deleted_images = false;
        insert_creator = "render target";
        image_id = FindOrInsertImage(info, gpu_addr);
        delete_state |= has_deleted_images;
    } while (has_deleted_images);
    has_deleted_images = delete_state;
    insert_creator = "other";
    largest_render_target_area = (std::max<u64>)(
        largest_render_target_area, static_cast<u64>(info.size.width) * info.size.height);
    if (!image_id) {
        return NULL_IMAGE_VIEW_ID;
    }
    Image& image = slot_images[image_id];
    const ImageViewType view_type = RenderTargetImageViewType(info);
    SubresourceBase base;
    if (image.info.type == ImageType::Linear) {
        base = SubresourceBase{.level = 0, .layer = 0};
    } else {
        base = image.TryFindBase(gpu_addr).value();
    }
    const s32 layers = image.info.type == ImageType::e3D ? info.size.depth : info.resources.layers;
    if (RenderTrace::SampleFrame(frame_tick)) {
        LOG_DEBUG(HW_GPU,
                  "Render trace target match: docked={} requested={:#x} {}x{} layers={} format={} "
                  "stride={} block={}/{}/{} selected={:#x} {}x{} layers={} format={} stride={} "
                  "block={}/{}/{} base_level={} base_layer={} aliases={} overlaps={}",
                  Settings::IsDockedMode(), gpu_addr, info.size.width, info.size.height, layers,
                  info.format, info.layer_stride, info.block.width, info.block.height,
                  info.block.depth, image.gpu_addr, image.info.size.width, image.info.size.height,
                  image.info.resources.layers, image.info.format, image.info.layer_stride,
                  image.info.block.width, image.info.block.height, image.info.block.depth,
                  base.level, base.layer, image.aliased_images.size(), image.overlapping_images.size());
    }
    if (True(image.flags & ImageFlagBits::Unbacked)) {
        static u32 logged{};
        if (logged++ < 64) {
            LOG_INFO(HW_GPU, "Render target in unbacked image {:#x} at {:#x}: {}x{} level {} layer {}",
                     image.gpu_addr, gpu_addr, info.size.width, info.size.height, base.level, base.layer);
        }
    }
    const SubresourceRange range{
        .base = base,
        .extent = {.levels = 1, .layers = layers},
    };
    return FindOrEmplaceImageView(image_id, ImageViewInfo(view_type, info.format, range));
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachImageInRegion(DAddr cpu_addr, size_t size, Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 32> images;
    boost::container::small_vector<ImageMapId, 32> maps;
    ForEachCPUPage(cpu_addr, size, [this, &images, &maps, cpu_addr, size, func](u64 page) {
        const auto it = page_table.find(page);
        if (it == page_table.end()) {
            if constexpr (BOOL_BREAK) {
                return false;
            } else {
                return;
            }
        }
        for (const ImageMapId map_id : it->second) {
            ImageMapView& map = slot_map_views[map_id];
            if (map.picked) {
                continue;
            }
            if (!map.Overlaps(cpu_addr, size)) {
                continue;
            }
            map.picked = true;
            maps.push_back(map_id);
            Image& image = slot_images[map.image_id];
            if (True(image.flags & ImageFlagBits::Picked)) {
                continue;
            }
            image.flags |= ImageFlagBits::Picked;
            images.push_back(map.image_id);
            if constexpr (BOOL_BREAK) {
                if (func(map.image_id, image)) {
                    return true;
                }
            } else {
                func(map.image_id, image);
            }
        }
        if constexpr (BOOL_BREAK) {
            return false;
        }
    });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
    for (const ImageMapId map_id : maps) {
        slot_map_views[map_id].picked = false;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachImageInRegionGPU(size_t as_id, GPUVAddr gpu_addr, size_t size,
                                              Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 8> images;
    auto storage_id = getStorageID(as_id);
    if (!storage_id) {
        return;
    }
    auto& gpu_page_table = gpu_page_table_storage[*storage_id * 2];
    ForEachGPUPage(gpu_addr, size,
                   [this, &gpu_page_table, &images, gpu_addr, size, func](u64 page) {
                       const auto it = gpu_page_table.find(page);
                       if (it == gpu_page_table.end()) {
                           if constexpr (BOOL_BREAK) {
                               return false;
                           } else {
                               return;
                           }
                       }
                       for (const ImageId image_id : it->second) {
                           Image& image = slot_images[image_id];
                           if (True(image.flags & ImageFlagBits::Picked)) {
                               continue;
                           }
                           if (!image.OverlapsGPU(gpu_addr, size)) {
                               continue;
                           }
                           image.flags |= ImageFlagBits::Picked;
                           images.push_back(image_id);
                           if constexpr (BOOL_BREAK) {
                               if (func(image_id, image)) {
                                   return true;
                               }
                           } else {
                               func(image_id, image);
                           }
                       }
                       if constexpr (BOOL_BREAK) {
                           return false;
                       }
                   });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachSparseImageInRegion(size_t as_id, GPUVAddr gpu_addr, size_t size,
                                                 Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 8> images;
    auto storage_id = getStorageID(as_id);
    if (!storage_id) {
        return;
    }
    auto& sparse_page_table = gpu_page_table_storage[*storage_id * 2 + 1];
    ForEachGPUPage(gpu_addr, size,
                   [this, &sparse_page_table, &images, gpu_addr, size, func](u64 page) {
                       const auto it = sparse_page_table.find(page);
                       if (it == sparse_page_table.end()) {
                           if constexpr (BOOL_BREAK) {
                               return false;
                           } else {
                               return;
                           }
                       }
                       for (const ImageId image_id : it->second) {
                           Image& image = slot_images[image_id];
                           if (True(image.flags & ImageFlagBits::Picked)) {
                               continue;
                           }
                           if (!image.OverlapsGPU(gpu_addr, size)) {
                               continue;
                           }
                           image.flags |= ImageFlagBits::Picked;
                           images.push_back(image_id);
                           if constexpr (BOOL_BREAK) {
                               if (func(image_id, image)) {
                                   return true;
                               }
                           } else {
                               func(image_id, image);
                           }
                       }
                       if constexpr (BOOL_BREAK) {
                           return false;
                       }
                   });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachSparseSegment(ImageBase& image, Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, GPUVAddr, DAddr, size_t>::type;
    constexpr bool RETURNS_BOOL = std::is_same_v<FuncReturn, bool>;
    const auto segments = gpu_memory->GetSubmappedRange(image.gpu_addr, image.guest_size_bytes);
    for (const auto& [gpu_addr, size] : segments) {
        std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        ASSERT(cpu_addr);
        if constexpr (RETURNS_BOOL) {
            if (func(gpu_addr, *cpu_addr, size)) {
                break;
            }
        } else {
            func(gpu_addr, *cpu_addr, size);
        }
    }
}

template <class P>
ImageViewId TextureCache<P>::FindOrEmplaceImageView(ImageId image_id, const ImageViewInfo& info) {
    Image& image = slot_images[image_id];
    if (const ImageViewId image_view_id = image.FindView(info); image_view_id) {
        return image_view_id;
    }
    if (True(image.flags & ImageFlagBits::Unbacked) &&
        False(image.flags & ImageFlagBits::SparseLayers)) {
        // How the game uses an image too large to back (e.g. a sparse virtual texture).
        LOG_INFO(HW_GPU, "View of unbacked image {:#x}: type {} format {} levels {}+{} layers {}+{}",
                 image.gpu_addr, static_cast<u32>(info.type), static_cast<u32>(info.format),
                 info.range.base.level, info.range.extent.levels, info.range.base.layer,
                 info.range.extent.layers);
    }
    const ImageViewId image_view_id = slot_image_views.insert(runtime, info, image_id, image, slot_images);
    image.InsertView(info, image_view_id);
    return image_view_id;
}

template <class P>
void TextureCache<P>::FreeSupersededImages() {
    // An image is superseded when images the GPU wrote after its last use (draw, sample or copy:
    // PrepareImage touches the LRU for each) hold every byte of its guest range, and it has been
    // unused for two frames. A game draws each frame's targets at an address that moves a few
    // MiB a frame, so earlier frames' targets stay registered under newer ones (T-153). Its
    // contents are then older than what the guest memory under it holds on the console, so it
    // is freed without a download: downloading would write its older bytes over the newer ones.
    // Candidates are checked for up to SupersedeWindow frames after a new image overlapped them.
    constexpr u64 SupersedeWindow = 120;
    constexpr u64 IdleFrames = 2;
    constexpr ImageFlagBits SkipFlags =
        ImageFlagBits::Sparse | ImageFlagBits::Remapped | ImageFlagBits::IsDecoding |
        ImageFlagBits::Unbacked | ImageFlagBits::UnwrittenSparse | ImageFlagBits::SparseLayers |
        ImageFlagBits::SparseTiles;
    std::vector<std::pair<u64, u64>> ranges;
    std::vector<ImageId> to_free;
    for (auto it = supersede_candidates.begin(); it != supersede_candidates.end();) {
        const ImageId image_id{it->first};
        const bool expired = frame_tick - it->second > SupersedeWindow;
        if (!slot_images.contains(image_id)) {
            it = supersede_candidates.erase(it);
            continue;
        }
        const ImageBase& image = slot_images[image_id];
        if (False(image.flags & ImageFlagBits::Registered) || True(image.flags & SkipFlags) ||
            image.lru_index == SIZE_MAX) {
            it = supersede_candidates.erase(it);
            continue;
        }
        const u64 last_use = lru_cache.GetTick(image.lru_index);
        if (frame_tick < last_use + IdleFrames) {
            if (expired) {
                it = supersede_candidates.erase(it);
            } else {
                ++it;
            }
            continue;
        }
        const u64 begin = image.gpu_addr;
        const u64 end = image.gpu_addr + image.guest_size_bytes;
        ranges.clear();
        bool used_since = false;
        const auto add = [&](ImageId other_id) {
            if (!slot_images.contains(other_id)) {
                return;
            }
            const ImageBase& other = slot_images[other_id];
            if (False(other.flags & ImageFlagBits::Registered) ||
                False(other.flags & ImageFlagBits::GpuModified) ||
                True(other.flags & SkipFlags) ||
                other.modification_tick <= image.modification_tick) {
                return;
            }
            if (other.gpu_write_frame <= last_use) {
                // Written no later than the image's last use (a same-frame partner, or a write
                // the image was read after): it doesn't count as newer data over it.
                used_since = true;
                return;
            }
            const u64 other_begin = (std::max<u64>)(other.gpu_addr, begin);
            const u64 other_end = (std::min<u64>)(other.gpu_addr + other.guest_size_bytes, end);
            if (other_begin < other_end) {
                ranges.emplace_back(other_begin, other_end);
            }
        };
        for (const ImageId other_id : image.overlapping_images) {
            add(other_id);
        }
        for (const AliasedImage& alias : image.aliased_images) {
            add(alias.id);
        }
        std::ranges::sort(ranges);
        u64 covered_to = begin;
        for (const auto& [range_begin, range_end] : ranges) {
            if (range_begin > covered_to) {
                break;
            }
            covered_to = (std::max)(covered_to, range_end);
        }
        if (covered_to >= end) {
            superseded_idle_frames += frame_tick - last_use;
            to_free.push_back(image_id);
            it = supersede_candidates.erase(it);
            continue;
        }
        if (expired) {
            ++superseded_partial;
            superseded_partial_bytes += ImageMemoryBytes(slot_images[image_id]);
            superseded_partial_idle_frames += frame_tick - last_use;
            superseded_used_since += used_since ? 1 : 0;
            it = supersede_candidates.erase(it);
        } else {
            ++it;
        }
    }
    for (const ImageId image_id : to_free) {
        Image& image = slot_images[image_id];
        ++superseded_freed;
        superseded_freed_bytes += ImageMemoryBytes(image);
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, image_id);
        }
        UnregisterImage(image_id);
        Nx2DeleteReasons::Note(Nx2DeleteReasons::Superseded); // TC_LOG
        DeleteImage(image_id);
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - superseded_log_time >= std::chrono::seconds{10}) {
        superseded_log_time = now;
        if (superseded_freed != 0 || superseded_partial != 0 || superseded_used_since != 0 ||
            superseded_at_create != 0) {
            LOG_INFO(HW_GPU,
                     "Superseded images in 10 s: freed {} ({} MiB) at creation under a whole "
                     "clear; freed {} ({} MiB, unused {} frames on average); "
                     "left after {} frames: {} not wholly covered by newer writes ({} MiB, unused "
                     "{} frames on average, {} with a write no later than their last use); {} "
                     "still queued",
                     superseded_at_create, superseded_at_create_bytes >> 20, superseded_freed,
                     superseded_freed_bytes >> 20, superseded_freed != 0 ? superseded_idle_frames / superseded_freed : 0,
                     SupersedeWindow, superseded_partial, superseded_partial_bytes >> 20,
                     superseded_partial != 0
                         ? superseded_partial_idle_frames / superseded_partial
                         : 0,
                     superseded_used_since, supersede_candidates.size());
        }
        superseded_freed = superseded_freed_bytes = superseded_idle_frames = 0;
        superseded_at_create = superseded_at_create_bytes = 0;
        superseded_partial = superseded_partial_bytes = superseded_partial_idle_frames = 0;
        superseded_used_since = 0;
    }
}

template <class P>
void TextureCache<P>::NoteBurstImage(const ImageBase& image, u64 bytes, bool covered) {
    const auto now = std::chrono::steady_clock::now();
    if (now - burst_window > std::chrono::seconds{10}) {
        if (burst_bytes >= (u64{512} << 20)) {
            std::vector<std::pair<std::string, BurstShape>> top(burst_shapes.begin(),
                                                                burst_shapes.end());
            std::ranges::sort(top, [](const auto& a, const auto& b) {
                return a.second.bytes > b.second.bytes;
            });
            std::string shapes;
            for (size_t index = 0; index < std::min<size_t>(top.size(), 8); ++index) {
                shapes += fmt::format("{}{} {} {} MiB", index == 0 ? "" : ", ", top[index].first,
                                      top[index].second.count, top[index].second.bytes >> 20);
            }
            LOG_INFO(HW_GPU,
                     "Images made in 10 s: {} MiB; top 8 by bytes: {}; {} MiB at an address "
                     "another live image covers",
                     burst_bytes >> 20, shapes, burst_covered_bytes >> 20);
        }
        burst_window = now;
        burst_bytes = 0;
        burst_covered_bytes = 0;
        burst_shapes.clear();
    }
    burst_bytes += bytes;
    if (covered) {
        burst_covered_bytes += bytes;
    }
    BurstShape& shape = burst_shapes[fmt::format(
        "format {} {}x{}x{}", static_cast<u32>(image.info.format), image.info.size.width,
        image.info.size.height,
        image.info.type == ImageType::e3D ? image.info.size.depth : image.info.resources.layers)];
    ++shape.count;
    shape.bytes += bytes;
}

template <class P>
void TextureCache<P>::RegisterImage(ImageId image_id) {
    ImageBase& image = slot_images[image_id];
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered),
               "Trying to register an already registered image");
    image.flags |= ImageFlagBits::Registered;
    image.channel = current_channel_id;
    image.address_space = current_address_space;
    total_used_memory += ImageMemoryBytes(slot_images[image_id]);
    image.lru_index = lru_cache.Insert(image_id, frame_tick);
    // DUFOLIUM_GPU_PROFILE: the cache's growth within a frame, which collection (once a frame)
    // cannot bound.
    if (const u64 bytes = ImageMemoryBytes(slot_images[image_id]);
        Nx2Profile::Enabled() && bytes >= (u64{8} << 20)) {
        static u32 logged_images{};
        if (logged_images++ < 96) {
            LOG_INFO(HW_GPU,
                     "Texture cache: image {}x{}x{} levels {} layers {} format {} type {} "
                     "flags {:#x}: {} MiB",
                     image.info.size.width, image.info.size.height, image.info.size.depth,
                     image.info.resources.levels, image.info.resources.layers,
                     static_cast<u32>(image.info.format), static_cast<u32>(image.info.type),
                     static_cast<u32>(image.flags), bytes >> 20);
        }
    }
    if (Nx2Profile::Enabled()) {
        // Read-only: the page table before this image joins it, no Picked flags touched.
        bool covered = false;
        const auto& page_table = *channel_state->gpu_page_table;
        ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [&](u64 page) {
            if (covered) {
                return;
            }
            const auto it = page_table.find(page);
            if (it == page_table.end()) {
                return;
            }
            for (const ImageId other : it->second) {
                if (other != image_id &&
                    slot_images[other].OverlapsGPU(image.gpu_addr, image.guest_size_bytes)) {
                    covered = true;
                    return;
                }
            }
        });
        NoteBurstImage(image, ImageMemoryBytes(slot_images[image_id]), covered);
    }
    if (Nx2Profile::Enabled() && (total_used_memory >> 28) > (logged_memory_step >> 28)) {
        logged_memory_step = total_used_memory;
        u64 device_usage{};
        if constexpr (requires { runtime.GetDeviceMemoryUsage(); }) {
            device_usage = runtime.GetDeviceMemoryUsage();
        }
        LOG_INFO(HW_GPU,
                 "Texture cache: {} MiB in use (critical {} MiB) at frame {}; device memory {} MiB",
                 total_used_memory >> 20, critical_memory >> 20, frame_tick, device_usage >> 20);
    } else if (total_used_memory < logged_memory_step) {
        logged_memory_step = total_used_memory;
    }

    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, image_id](u64 page) {
        (*channel_state->gpu_page_table)[page].push_back(image_id);
    });
    if (False(image.flags & ImageFlagBits::Sparse)) {
        auto map_id =
            slot_map_views.insert(image.gpu_addr, image.cpu_addr, image.guest_size_bytes, image_id);
        page_filter.Mark(image.cpu_addr, image.guest_size_bytes);
        ForEachCPUPage(image.cpu_addr, image.guest_size_bytes,
                       [this, map_id](u64 page) { page_table[page].push_back(map_id); });
        image.map_view_id = map_id;
        return;
    }
    boost::container::small_vector<ImageViewId, 16> sparse_maps;
    ForEachSparseSegment(
        image, [this, image_id, &sparse_maps](GPUVAddr gpu_addr, DAddr cpu_addr, size_t size) {
            auto map_id = slot_map_views.insert(gpu_addr, cpu_addr, size, image_id);
            page_filter.Mark(cpu_addr, size);
            ForEachCPUPage(cpu_addr, size,
                           [this, map_id](u64 page) { page_table[page].push_back(map_id); });
            sparse_maps.push_back(map_id);
        });
    sparse_views.emplace(image_id, std::move(sparse_maps));
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, image_id](u64 page) {
        (*channel_state->sparse_page_table)[page].push_back(image_id);
    });
}

template <class P>
void TextureCache<P>::ReportMissingImagePage(ImageId image_id, const Image& image, u64 page) {
    std::string spaces;
    for (const auto& [id, ref] : address_spaces) {
        spaces += fmt::format(" {}->{}", id, ref.storage_id);
    }
    std::string holders;
    for (size_t index = 0; index < gpu_page_table_storage.size(); ++index) {
        const auto& table = gpu_page_table_storage[index];
        const auto it = table.find(page);
        if (it == table.end()) {
            continue;
        }
        const bool has_image = std::ranges::find(it->second, image_id) != it->second.end();
        holders += fmt::format(" {}{}{}", index / 2, index % 2 == 0 ? "" : "s",
                               has_image ? "+image" : "");
    }
    const ImageInfo& info = image.info;
    LOG_CRITICAL(HW_GPU,
                 "Unregistering image {} at {:#x}+{:#x} (type {} format {} {}x{}x{} levels {} "
                 "layers {} flags {:#x}): page {:#x} is missing; registered on channel {} address "
                 "space {}, now channel {} address space {}; address space->storage:{}; tables "
                 "holding the page:{}",
                 image_id.index, image.gpu_addr, image.guest_size_bytes,
                 static_cast<u32>(info.type), static_cast<u32>(info.format), info.size.width,
                 info.size.height, info.size.depth, info.resources.levels, info.resources.layers,
                 static_cast<u32>(image.flags), page << DUFOLIUM_PAGEBITS, image.channel,
                 image.address_space, current_channel_id, current_address_space, spaces,
                 holders.empty() ? " none" : holders);
}

template <class P>
void TextureCache<P>::UnregisterImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(True(image.flags & ImageFlagBits::Registered),
               "Trying to unregister an already registered image");
    image.flags &= ~ImageFlagBits::Registered;
    image.flags &= ~ImageFlagBits::BadOverlap;
    image.last_use_tick = lru_cache.GetTick(image.lru_index);
    lru_cache.Free(image.lru_index);
    bool reported_missing_page = false;
    const auto& clear_page_table =
        [this, image_id, &image, &reported_missing_page](u64 page, ::Common::unordered_map<u64, std::vector<ImageId>, Common::IdentityHash<u64>>& selected_page_table) {
            const auto page_it = selected_page_table.find(page);
            if (page_it == selected_page_table.end()) {
                if (!std::exchange(reported_missing_page, true)) {
                    ReportMissingImagePage(image_id, image, page);
                }
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << DUFOLIUM_PAGEBITS);
                return;
            }
            std::vector<ImageId>& image_ids = page_it->second;
            const auto vector_it = std::ranges::find(image_ids, image_id);
            if (vector_it == image_ids.end()) {
                ASSERT_MSG(false, "Unregistering unregistered image in page={:#x}",
                           page << DUFOLIUM_PAGEBITS);
                return;
            }
            image_ids.erase(vector_it);
        };
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, &clear_page_table](u64 page) {
        clear_page_table(page, (*channel_state->gpu_page_table));
    });
    if (False(image.flags & ImageFlagBits::Sparse)) {
        const auto map_id = image.map_view_id;
        ForEachCPUPage(image.cpu_addr, image.guest_size_bytes, [this, map_id](u64 page) {
            const auto page_it = page_table.find(page);
            if (page_it == page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << DUFOLIUM_PAGEBITS);
                return;
            }
            std::vector<ImageMapId>& image_map_ids = page_it->second;
            const auto vector_it = std::ranges::find(image_map_ids, map_id);
            if (vector_it == image_map_ids.end()) {
                ASSERT_MSG(false, "Unregistering unregistered image in page={:#x}",
                           page << DUFOLIUM_PAGEBITS);
                return;
            }
            image_map_ids.erase(vector_it);
        });
        slot_map_views.erase(map_id);
        return;
    }
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, &clear_page_table](u64 page) {
        clear_page_table(page, (*channel_state->sparse_page_table));
    });
    auto it = sparse_views.find(image_id);
    ASSERT(it != sparse_views.end());
    auto& sparse_maps = it->second;
    for (auto& map_view_id : sparse_maps) {
        const auto& map_range = slot_map_views[map_view_id];
        const DAddr cpu_addr = map_range.cpu_addr;
        const std::size_t size = map_range.size;
        ForEachCPUPage(cpu_addr, size, [this, image_id](u64 page) {
            const auto page_it = page_table.find(page);
            if (page_it == page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << DUFOLIUM_PAGEBITS);
                return;
            }
            std::vector<ImageMapId>& image_map_ids = page_it->second;
            auto vector_it = image_map_ids.begin();
            while (vector_it != image_map_ids.end()) {
                ImageMapView& map = slot_map_views[*vector_it];
                if (map.image_id != image_id) {
                    vector_it++;
                    continue;
                }
                if (!map.picked) {
                    map.picked = true;
                }
                vector_it = image_map_ids.erase(vector_it);
            }
        });
        slot_map_views.erase(map_view_id);
    }
    sparse_views.erase(it);
}

template <class P>
void TextureCache<P>::TrackImage(ImageBase& image, ImageId image_id) {
    ASSERT(False(image.flags & ImageFlagBits::Tracked));
    image.flags |= ImageFlagBits::Tracked;
    const Core::Nx2ProtectStats::OwnerScope owner{Core::Nx2ProtectStats::Owner::ImageTrack};
    if (False(image.flags & ImageFlagBits::Sparse)) {
        if (image.cpu_addr < ~(1ULL << 40)) {
            device_memory.UpdatePagesCachedCount(image.cpu_addr, image.guest_size_bytes, 1);
        }
        return;
    }
    if (True(image.flags & ImageFlagBits::Registered)) {
        auto it = sparse_views.find(image_id);
        ASSERT(it != sparse_views.end());
        auto& sparse_maps = it->second;
        for (auto& map_view_id : sparse_maps) {
            const auto& map = slot_map_views[map_view_id];
            const DAddr cpu_addr = map.cpu_addr;
            const std::size_t size = map.size;
            device_memory.UpdatePagesCachedCount(cpu_addr, size, 1);
        }
        return;
    }
    ForEachSparseSegment(image,
                         [this]([[maybe_unused]] GPUVAddr gpu_addr, DAddr cpu_addr, size_t size) {
                             device_memory.UpdatePagesCachedCount(cpu_addr, size, 1);
                         });
}

template <class P>
void TextureCache<P>::UntrackImage(ImageBase& image, ImageId image_id) {
    ASSERT(True(image.flags & ImageFlagBits::Tracked));
    image.flags &= ~ImageFlagBits::Tracked;
    const Core::Nx2ProtectStats::OwnerScope owner{Core::Nx2ProtectStats::Owner::ImageUntrack};
    if (False(image.flags & ImageFlagBits::Sparse)) {
        if (image.cpu_addr < ~(1ULL << 40)) {
            device_memory.UpdatePagesCachedCount(image.cpu_addr, image.guest_size_bytes, -1);
        }
        return;
    }
    ASSERT(True(image.flags & ImageFlagBits::Registered));
    auto it = sparse_views.find(image_id);
    ASSERT(it != sparse_views.end());
    auto& sparse_maps = it->second;
    for (auto& map_view_id : sparse_maps) {
        const auto& map = slot_map_views[map_view_id];
        const DAddr cpu_addr = map.cpu_addr;
        const std::size_t size = map.size;
        device_memory.UpdatePagesCachedCount(cpu_addr, size, -1);
    }
}

template <class P>
void TextureCache<P>::DeleteImage(ImageId image_id, bool immediate_delete) {
    ImageBase& image = slot_images[image_id];
    if (image.share_role != 0) [[unlikely]] {
        ShareForget(slot_images[image_id]); // DUFOLIUM_TEST_IMAGE_SHARE_CONTENT
    }
    if (image.dup_key != 0) [[unlikely]] {
        DupCensusDrop(image);
    }
    if (image.gpu_write_frame != 0 && LostLog()) [[unlikely]] {
        // Gauge: a GPU-drawn image goes; one made later with the same shape starts from guest
        // bytes (plus what its joins copy).
        static constexpr std::array names{"collector",           "GPU unmap", "join after a remap",
                                          "superseded at creation", "joined",  "superseded",
                                          "other"};
        if (gauge_deleted.size() > 65536) {
            gauge_deleted.clear();
        }
        const bool by_collector = Nx2DeleteReasons::g_last == Nx2DeleteReasons::Collector;
        gauge_deleted[{image.gpu_addr, static_cast<u64>(image.info.format),
                       u64{image.info.size.width} << 32 | image.info.size.height,
                       static_cast<u64>(image.info.resources.levels)}] = GaugeDeleted{
            .reason = names[(std::min<size_t>)(Nx2DeleteReasons::g_last, names.size() - 1)],
            .pass = !by_collector                  ? ""
                    : evict_pass_failed_allocation ? "failed allocation"
                    : scene_load                   ? "scene load"
                    : host_emergency               ? "room line"
                                                   : "age",
            .gpu_write_frame = image.gpu_write_frame,
            .frame = frame_tick,
            .downloaded =
                last_download_addr == image.gpu_addr && last_download_frame == frame_tick,
        };
    }
    if constexpr (requires(Runtime & rt, const ImageBase & base) { rt.ImageWatchDelete(base); }) {
        runtime.ImageWatchDelete(image, image_id);
    }
    if constexpr (requires(Runtime & rt, const ImageBase & base, ImageId queued_id, ImageId replacement_id) {
                      rt.ImageWatchClearDropped(base, queued_id, replacement_id);
                  }) {
        runtime.ImageWatchClearDropped(image, image_id, ImageId{});
    }
    if (SampleWatch() && sample_watch_keys.contains(image.gpu_addr) &&
        sample_watch_logged < 128) [[unlikely]] {
        ++sample_watch_logged;
        static constexpr std::array<const char*, Nx2DeleteReasons::Count + 1> reasons{
            "collector", "unmapped", "joined (remapped)", "superseded by a clear at create",
            "joined into a new image", "superseded by newer GPU writes", "other"};
        LOG_INFO(HW_GPU, "Watched texture deleted ({}), last used {} frames ago: {}",
                 reasons[(std::min<size_t>)(Nx2DeleteReasons::g_last, Nx2DeleteReasons::Count)],
                 frame_tick - (std::min)(frame_tick, image.last_use_tick), WatchDescribe(image));
    }
    if (Traced(image)) [[unlikely]] {
        static constexpr std::array<const char*, Nx2DeleteReasons::Count + 1> reasons{
            "collector", "unmapped", "joined (remapped)", "superseded by a clear at create",
            "joined into a new image", "superseded by newer GPU writes", "other"};
        Trace(image, "deleted",
              reasons[(std::min<size_t>)(Nx2DeleteReasons::g_last, Nx2DeleteReasons::Count)]);
    }
    if (EvictLog()) [[unlikely]] {
        // The paths that delete without EvictImage: none of them writes the image back to guest
        // memory, parks it or marks its range stale.
        static constexpr std::array<const char*, Nx2DeleteReasons::Count + 1> names{
            "collector",          "unmapped",
            "joined (remapped)",  "superseded by a clear at create",
            "joined into a new image", "superseded by newer GPU writes",
            "park put-back released"};
        const size_t reason = std::exchange(Nx2DeleteReasons::g_last, Nx2DeleteReasons::Count);
        const u64 idle = frame_tick - (std::min)(frame_tick, image.last_use_tick);
        if (reason != Nx2DeleteReasons::Collector && idle < 120 &&
            (std::max<u64>)(image.guest_size_bytes, ImageMemoryBytes(slot_images[image_id])) >=
                EvictLogFloor(image)) {
            recent_evicts[recent_evicts_next] =
                RecentEvict{image.cpu_addr, image.cpu_addr + image.guest_size_bytes,
                            (std::max)(frame_tick, u64{1})};
            recent_evicts_next = (recent_evicts_next + 1) % recent_evicts.size();
            if (frame_tick - evict_log_window >= 600) {
                evict_log_window = frame_tick;
                evict_logged = remake_logged = other_delete_logged = 0;
            }
            if (other_delete_logged < 96) {
                ++other_delete_logged;
                LOG_INFO(HW_GPU,
                         "Deleted in use, not by the collector: {:#x} (cpu {:#x}), guest {} "
                         "bytes, format {}, {}x{}x{}, levels {}, layers {}, flags {:#x}, used {} "
                         "frames ago, GPU-written {} ({} frames ago), reason: {}",
                         image.gpu_addr, image.cpu_addr, image.guest_size_bytes,
                         static_cast<u32>(image.info.format), image.info.size.width,
                         image.info.size.height, image.info.size.depth,
                         image.info.resources.levels, image.info.resources.layers,
                         static_cast<u32>(image.flags), idle,
                         True(image.flags & ImageFlagBits::GpuModified) ? "yes" : "no",
                         frame_tick - (std::min)(frame_tick, image.gpu_write_frame),
                         names[reason]);
            }
        }
    }
    ++images_deleted;
    recent_deletions.insert_or_assign(image.gpu_addr,
                                      RecentDeletion{.at = std::chrono::steady_clock::now(),
                                                     .shape = DeletionShape(image),
                                                     .collected = collecting_image,
                                                     .last_use = image.last_use_tick,
                                                     .thrash_keep = image.thrash_keep_frames});
    if (image.thrash_keep_frames != 0) {
        thrash_guarded_bytes -=
            (std::min)(thrash_guarded_bytes, ImageMemoryBytes(slot_images[image_id]));
        image.thrash_keep_frames = 0;
    }
    VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::Invalidation);
    // Drop every decode still queued for it, whatever IsDecoding says: an image re-decoded while
    // a decode was in flight has two, and the first to finish clears the flag. A decode left
    // behind was uploaded into the next image to take this slot (another texture's data: garbage
    // textures, and a staging overrun when that image was smaller).
    for (auto& async_decode : async_decodes) {
        if (async_decode->image_id == image_id) {
            async_decode->cancelled = true;
        }
    }
    if (image.HasScaled()) {
        total_used_memory -= GetScaledImageSizeBytes(image);
    }
    // TickFrame sets the total from the driver, which can be under the sum of these estimates.
    total_used_memory -= (std::min)(total_used_memory, ImageMemoryBytes(slot_images[image_id]));
    const u64 freed_bytes = (image.HasScaled() ? GetScaledImageSizeBytes(image) : 0) +
                            ImageMemoryBytes(slot_images[image_id]);
    const GPUVAddr gpu_addr = image.gpu_addr;
    const auto alloc_it = image_allocs_table.find(gpu_addr);
    if (alloc_it == image_allocs_table.end()) {
        ASSERT_MSG(false, "Trying to delete an image alloc that does not exist in address {:#x}",
                   gpu_addr);
        return;
    }
    const ImageAllocId alloc_id = alloc_it->second;
    std::vector<ImageId>& alloc_images = slot_image_allocs[alloc_id].images;
    const auto alloc_image_it = std::ranges::find(alloc_images, image_id);
    if (alloc_image_it == alloc_images.end()) {
        ASSERT_MSG(false, "Trying to delete an image that does not exist");
        return;
    }
    ASSERT_MSG(False(image.flags & ImageFlagBits::Tracked), "Image was not untracked");
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered), "Image was not unregistered");

    // Mark render targets as dirty
    auto& dirty = maxwell3d->dirty.flags;
    dirty[Dirty::RenderTargets] = true;
    dirty[Dirty::ZetaBuffer] = true;
    for (size_t rt = 0; rt < NUM_RT; ++rt) {
        dirty[Dirty::ColorBuffer0 + rt] = true;
    }
    const std::span<const ImageViewId> image_view_ids = image.image_view_ids;
    for (const ImageViewId image_view_id : image_view_ids) {
        std::ranges::replace(render_targets.color_buffer_ids, image_view_id, ImageViewId{});
        if (render_targets.depth_buffer_id == image_view_id) {
            render_targets.depth_buffer_id = ImageViewId{};
        }
    }
    RemoveImageViewReferences(image_view_ids);
    RemoveFramebuffers(image_view_ids);

    for (const AliasedImage& alias : image.aliased_images) {
        ImageBase& other_image = slot_images[alias.id];
        [[maybe_unused]] const size_t num_removed_aliases =
            std::erase_if(other_image.aliased_images, [image_id](const AliasedImage& other_alias) {
                return other_alias.id == image_id;
            });
        other_image.CheckAliasState();
        ASSERT_MSG(num_removed_aliases == 1, "Invalid number of removed aliases: {}",
                   num_removed_aliases);
    }
    for (const ImageId overlap_id : image.overlapping_images) {
        ImageBase& other_image = slot_images[overlap_id];
        [[maybe_unused]] const size_t num_removed_overlaps = std::erase_if(
            other_image.overlapping_images,
            [image_id](const ImageId other_overlap_id) { return other_overlap_id == image_id; });
        other_image.CheckBadOverlapState();
        ASSERT_MSG(num_removed_overlaps == 1, "Invalid number of removed overlapps: {}",
                   num_removed_overlaps);
    }
    for (const ImageViewId image_view_id : image_view_ids) {
        if (!immediate_delete) {
            sentenced_image_view.Push(std::move(slot_image_views[image_view_id]));
        }
        slot_image_views.erase(image_view_id);
    }
    const bool retained = RetainPendingImageDownloads(image_id, slot_images[image_id],
                                                       uncommitted_downloads, committed_downloads);
    if (retained) {
        LOG_INFO(Render_Vulkan, "Retained image for queued download: id={}", image_id.Value());
    } else if (!immediate_delete) {
        if constexpr (requires { runtime.CurrentTick(); }) {
            gpu_sentenced_images.push_back(
                {runtime.CurrentTick(), freed_bytes, std::move(slot_images[image_id])});
            gpu_sentenced_bytes += freed_bytes;
        } else {
            sentenced_images.Push(std::move(slot_images[image_id]));
            sentenced_image_bytes[sentenced_image_index] += freed_bytes;
        }
    }
    slot_images.erase(image_id);

    alloc_images.erase(alloc_image_it);
    if (alloc_images.empty()) {
        image_allocs_table.erase(alloc_it);
        slot_image_allocs.erase(alloc_id);
    }
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];
#ifndef NDEBUG
        if constexpr (ENABLE_VALIDATION) {
            std::ranges::fill(channel_info.graphics_image_table.LiveBoundIds(), CORRUPT_ID);
            std::ranges::fill(channel_info.compute_image_table.LiveBoundIds(), CORRUPT_ID);
        }
#endif
        channel_info.graphics_image_table.Invalidate();
        channel_info.compute_image_table.Invalidate();
    }
    has_deleted_images = true;
    ++binding_generation;
}

template <class P>
void TextureCache<P>::RemoveImageViewReferences(std::span<const ImageViewId> removed_views) {
    for (const ImageViewId removed : removed_views) {
        const auto refs = image_view_descriptors.find(removed);
        if (refs == image_view_descriptors.end()) {
            continue;
        }
        for (const auto& [channel, descriptor] : refs->second) {
            // The channel may be gone, or its entry point to another view since.
            if (std::ranges::find(active_channel_ids, channel) == active_channel_ids.end()) {
                continue;
            }
            auto& image_views = channel_storage[channel].image_views;
            if (const auto it = image_views.find(descriptor);
                it != image_views.end() && it->second == removed) {
                image_views.erase(it);
                ++binding_generation;
            }
        }
        image_view_descriptors.erase(refs);
    }
}

template <class P>
void TextureCache<P>::RemoveFramebuffers(std::span<const ImageViewId> removed_views) {
    runtime.FlushDeferredClear();
    auto it = framebuffers.begin();
    while (it != framebuffers.end()) {
        if (it->first.Contains(removed_views)) {
            auto framebuffer_id = it->second;
            ASSERT(framebuffer_id);
            if (framebuffer_id == last_framebuffer_id) {
                last_framebuffer_id = {};
                last_framebuffer_serial = 0;
            }
            sentenced_framebuffers.Push(std::move(slot_framebuffers[framebuffer_id]));
            slot_framebuffers.erase(framebuffer_id);
            it = framebuffers.erase(it);
        } else {
            ++it;
        }
    }
}

template <class P>
void TextureCache<P>::MarkModification(ImageBase& image) noexcept {
    if (image.share_role != 0) [[unlikely]] {
        // DUFOLIUM_TEST_IMAGE_SHARE_CONTENT: the GPU write goes into a VkImage of its own.
        ShareRelease(static_cast<Image&>(image), true, false);
    }
    if (image.dup_key != 0) [[unlikely]] {
        ++dup_census.dropped_written;
        DupCensusDrop(image);
    }
    image.flags |= ImageFlagBits::GpuModified;
    image.gpu_inherited = false;
    image.remade_after_draw = false;
    if (image.gpu_write_frame != frame_tick && OwnedPages()) [[unlikely]] {
        StampOwnedPages(image);
    }
    image.gpu_write_frame = frame_tick;
    image.read_since_gpu_write = false;
    image.shared_mark_left_out = false;
    SetModificationTick(slot_images, image, ++modification_tick);
}

template <class P>
void TextureCache<P>::SynchronizeAliases(ImageId image_id) {
    boost::container::small_vector<const AliasedImage*, 8> aliased_images;
    Image& image = slot_images[image_id];
    // Nothing aliased was modified after this image: skip walking its (possibly long) alias list
    // for every draw that samples it (~7% of the GPU back thread in another game's open areas).
    if (image.newest_alias_tick <= image.modification_tick) {
        DEBUG_ASSERT(std::ranges::none_of(image.aliased_images, [&](const AliasedImage& alias) {
            return slot_images[alias.id].modification_tick > image.modification_tick;
        }));
        return;
    }
    bool any_rescaled = True(image.flags & ImageFlagBits::Rescaled);
    bool any_modified = True(image.flags & ImageFlagBits::GpuModified);
    u64 most_recent_tick = image.modification_tick;
    for (const AliasedImage& aliased : image.aliased_images) {
        ImageBase& aliased_image = slot_images[aliased.id];
        if (image.modification_tick < aliased_image.modification_tick) {
            most_recent_tick = (std::max)(most_recent_tick, aliased_image.modification_tick);
            aliased_images.push_back(&aliased);
            any_rescaled |= True(aliased_image.flags & ImageFlagBits::Rescaled);
            any_modified |= True(aliased_image.flags & ImageFlagBits::GpuModified);
        }
    }
    if (aliased_images.empty()) {
        // Newer aliases were deleted since: skip the walk until one is modified again.
        image.newest_alias_tick = image.modification_tick;
        return;
    }
    const bool can_rescale = ImageCanRescale(image);
    if (any_rescaled) {
        if (can_rescale) {
            ScaleUp(image);
        } else {
            ScaleDown(image);
        }
    }
    SetModificationTick(slot_images, image, most_recent_tick);
    image.newest_alias_tick = most_recent_tick;
    if (any_modified) {
        image.flags |= ImageFlagBits::GpuModified;
    }
    std::ranges::sort(aliased_images, [this](const AliasedImage* lhs, const AliasedImage* rhs) {
        const ImageBase& lhs_image = slot_images[lhs->id];
        const ImageBase& rhs_image = slot_images[rhs->id];
        return lhs_image.modification_tick < rhs_image.modification_tick;
    });
    const auto& resolution = Settings::values.resolution_info;
    for (const AliasedImage* const aliased : aliased_images) {
        if (Traced(image) || Traced(slot_images[aliased->id])) [[unlikely]] {
            const ImageBase& source = slot_images[aliased->id];
            Trace(image, "alias sync copy INTO this image",
                  fmt::format("from {:#x} format {} {}x{} L{} M{} [{}{}] tick {}", source.gpu_addr,
                              static_cast<u32>(source.info.format), source.info.size.width,
                              source.info.size.height, source.info.resources.layers,
                              source.info.resources.levels,
                              True(source.flags & ImageFlagBits::GpuModified) ? "G" : "-",
                              True(source.flags & ImageFlagBits::CpuModified) ? "C" : "-",
                              source.modification_tick));
        }
        {
            const ImageBase& source = slot_images[aliased->id];
            const bool marked = True(source.flags & ImageFlagBits::CpuModified);
            if (marked || source.cpu_mark_frame > source.gpu_write_frame) [[unlikely]] {
                const bool left_out = marked && AliasSafeCopy();
                if (LostLog()) [[unlikely]] {
                    NoteAliasCopy(image, source, left_out);
                }
                if (left_out) {
                    continue;
                }
            }
        }
        if (!resolution.active || !any_rescaled) {
            CopyImage(image_id, aliased->id, aliased->copies);
            continue;
        }
        Image& aliased_image = slot_images[aliased->id];
        if (!can_rescale) {
            ScaleDown(aliased_image);
            CopyImage(image_id, aliased->id, aliased->copies);
            continue;
        }
        ScaleUp(aliased_image);
        CopyImage(image_id, aliased->id, aliased->copies);
    }
}

template <class P>
void TextureCache<P>::CheckCrossCopyRead(ImageId image_id) {
    Image& image = slot_images[image_id];
    auto& st = CrossCopy::GetStats();
    ++st.reads;
    bool stale = false;
    ForEachImageInRegion(image.cpu_addr, image.guest_size_bytes,
                         [&](ImageId other_id, ImageBase& other) {
                             if (other_id != image_id && other.info.format != image.info.format &&
                                 True(other.flags & ImageFlagBits::GpuModified) &&
                                 other.modification_tick > image.modification_tick) {
                                 stale = true;
                             }
                         });
    if (stale) {
        ++st.stale_reads;
        if (++st.stale_total <= 8) {
            LOG_WARNING(HW_GPU,
                        "Cross-format copy read stale: image {:#x} format {} {}x{} read after "
                        "an overlapping image of another format was GPU-written ({} so far)",
                        image.gpu_addr, static_cast<u32>(image.info.format),
                        image.info.size.width, image.info.size.height, st.stale_total);
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (st.since == std::chrono::steady_clock::time_point{}) {
        st.since = now;
        return;
    }
    if (now - st.since < std::chrono::seconds{10}) {
        return;
    }
    const double secs = std::chrono::duration<double>(now - st.since).count();
    LOG_INFO(HW_GPU,
             "Cross-format copies 10 s: {:.0f}/s made, {:.0f}/s reads of them, stale reads "
             "{:.1f}/s (near 0 expected; {} since boot)",
             st.copies / secs, st.reads / secs, st.stale_reads / secs, st.stale_total);
    const u64 total = st.stale_total;
    st = {};
    st.stale_total = total;
    st.since = now;
}

template <class P>
void TextureCache<P>::PrepareImage(ImageId image_id, bool is_modification, bool invalidate) {
    if (prepare_log != nullptr) {
        prepare_log->push_back(image_id);
        if (prepare_log_dry) {
            return;
        }
    }
    Image& image = slot_images[image_id];
    if (True(image.flags & ImageFlagBits::SparseTilesUnmapped)) [[unlikely]] {
        RefreshUnmappedSparseTiles(image, image_id);
    }
    if (invalidate) {
        if (Traced(image)) [[unlikely]] {
            image.last_gpu_write_origin = gpu_write_origin;
            Trace(image, "GPU write that replaces all (flags cleared, no upload)",
                  gpu_write_origin);
        }
        image.flags &= ~(ImageFlagBits::CpuModified | ImageFlagBits::GpuModified);
        if (False(image.flags & ImageFlagBits::Tracked)) {
            TrackImage(image, image_id);
        }
    } else {
        if (is_modification && Traced(image)) [[unlikely]] {
            image.last_gpu_write_origin = gpu_write_origin;
            if (image.gpu_write_frame != frame_tick) {
                Trace(image, "GPU write (first this frame)", gpu_write_origin);
            }
        }
        refresh_use = is_modification ? 1 : 0;
        const bool uploads = True(image.flags & ImageFlagBits::CpuModified);
        RefreshContents(image, image_id);
        refresh_use = 3;
        if (uploads && !image.aliased_images.empty()) {
            if (LostLog() || ResyncUpload()) [[unlikely]] {
                ResyncAfterUpload(image_id);
            }
        }
        if (!image.aliased_images.empty()) {
            SynchronizeAliases(image_id);
        }
        // After the alias sync: a newer alias of another format was just copied in, so only
        // a newer overlapping image the sync does not cover counts as stale.
        if (CrossCopy::On() && !is_modification && image.cross_format_copy) [[unlikely]] {
            CheckCrossCopyRead(image_id);
        }
    }
    if (is_modification) {
        if constexpr (requires { &Image::BackTilesWhole; }) {
            if (True(image.flags & ImageFlagBits::SparseTiles) && image.SparseTilesShareZeroBlock()) {
                // The render would write the zeroed block all empty blocks share: each gets memory
                // of its own first, and the parts that hold data are loaded again.
                LOG_INFO(HW_GPU, "GPU write into sparse tiled image {:#x}; backing it whole",
                         image.gpu_addr);
                if (BackSparseTilesWhole(image)) {
                    image.dirty_ranges.clear();
                    RefreshSparseTiles(image);
                } else {
                    LOG_ERROR(HW_GPU,
                              "Sparse tiled image {:#x}: out of memory backing it whole, the GPU "
                              "write lands in the shared zeroed block",
                              image.gpu_addr);
                }
            }
        }
        if constexpr (requires { &Image::BindLayers; }) {
            if (True(image.flags & ImageFlagBits::SparseLayers)) {
                std::vector<u32> layers(static_cast<size_t>(image.info.resources.layers));
                std::iota(layers.begin(), layers.end(), 0U);
                // Layers over the image's memory cap stay unbacked (logged once).
                BindSparseLayers(image, layers);
            }
        }
        if (True(image.flags & ImageFlagBits::UnwrittenSparse) &&
            False(image.flags & ImageFlagBits::Remapped)) {
            // The GPU renders into it: these writes are lost, later uses get a backed image.
            LOG_WARNING(HW_GPU, "GPU write into unwritten sparse image {:#x}; replacing it",
                        image.gpu_addr);
            Tegra::Nx2SparseMarkWritten(image.gpu_addr, image.guest_size_bytes);
            image.flags |= ImageFlagBits::CpuModified | ImageFlagBits::Remapped;
            VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::Invalidation);
        }
        MarkModification(image);
        QueueSettle(image_id);
    } else {
        image.read_since_gpu_write = true;
        if (VerifyUploads() && !image.verify_queued) [[unlikely]] {
            image.verify_queued = true;
            if (image.verify_serial == 0) {
                image.verify_serial = ++verify_next_serial;
            }
            verify_queue.push_back(image_id.index);
        }
        if (LostLog() && !image.overlapping_images.empty()) [[unlikely]] {
            CheckSiblingRead(image);
        }
        if (((image.upload_frame > image.gpu_write_frame && image.gpu_write_frame != 0) ||
             image.remade_after_draw) &&
            LostLog()) [[unlikely]] {
            GaugeGuestBytes(image_id, false);
        }
        if (image.upload_frame > image.gpu_write_frame && image.gpu_write_frame != 0 &&
            image.stale_noted_upload != image.upload_frame &&
            frame_tick >= image.upload_frame + 60) [[unlikely]] {
            // Drawn by the GPU once, then replaced by guest bytes and not drawn again.
            image.stale_noted_upload = image.upload_frame;
            if (LostLog()) {
                NoteStale(0, image, nullptr);
            }
        }
        if (SampleWatch() && image.guest_size_bytes >= 1_MiB) [[unlikely]] {
            if (image.watch_uses++ == 0) {
                sample_watch_ids.push_back(image_id.index);
            }
        }
        if (KeepReadLostTracking()) [[unlikely]] {
            if (image.undefined_frame != 0 && image.gpu_write_frame < image.undefined_frame &&
                !image.lost_sample_noted) {
                NoteLostSample(image);
            }
        }
    }
    lru_cache.Touch(image.lru_index, frame_tick);
}

template <class P>
void TextureCache<P>::PrepareImageView(ImageViewId image_view_id, bool is_modification,
                                       bool invalidate) {
    if (!PreparesImage(slot_image_views, image_view_id)) {
        return;
    }
    PrepareImage(slot_image_views[image_view_id].image_id, is_modification, invalidate);
}

template <class P>
void TextureCache<P>::CopyImage(ImageId dst_id, ImageId src_id, std::vector<ImageCopy> copies) {
    Image& dst = slot_images[dst_id];
    Image& src = slot_images[src_id];
    if (Traced(dst) || Traced(src)) [[unlikely]] {
        Trace(dst, "copy INTO this image",
              fmt::format("from {:#x} format {} {}x{} L{} M{}, {} regions", src.gpu_addr,
                          static_cast<u32>(src.info.format), src.info.size.width,
                          src.info.size.height, src.info.resources.layers,
                          src.info.resources.levels, copies.size()));
    }
    if (CrossCopy::On() && dst.info.format != src.info.format) [[unlikely]] {
        dst.cross_format_copy = true;
        ++CrossCopy::GetStats().copies;
    }
    if (True(dst.flags & ImageFlagBits::UnwrittenSparse) ||
        True(src.flags & ImageFlagBits::UnwrittenSparse)) {
        return;
    }
    if (dst.share_role != 0) [[unlikely]] {
        // DUFOLIUM_TEST_IMAGE_SHARE_CONTENT: the copy goes into a VkImage of its own, which
        // keeps the shared contents outside the copied regions.
        ShareRelease(dst, true, false);
    }
    if (dst.info.astc_opaque != src.info.astc_opaque) {
        // BC1 and BC3 blocks differ in size, so the host can't copy between them; both hold the
        // same guest data, which is uploaded from guest memory instead.
        return;
    }
    // As in BlitImage: land a parked deferred clear before the copy overwrites the image.
    runtime.FlushDeferredClear();
    const bool is_rescaled = True(src.flags & ImageFlagBits::Rescaled);
    if (is_rescaled) {
        ASSERT(True(dst.flags & ImageFlagBits::Rescaled));
        const bool both_2d{src.info.type == ImageType::e2D && dst.info.type == ImageType::e2D};
        const auto& resolution = Settings::values.resolution_info;
        for (auto& copy : copies) {
            copy.src_offset.x = resolution.ScaleUp(copy.src_offset.x);
            copy.dst_offset.x = resolution.ScaleUp(copy.dst_offset.x);
            copy.extent.width = resolution.ScaleUp(copy.extent.width);
            if (both_2d) {
                copy.src_offset.y = resolution.ScaleUp(copy.src_offset.y);
                copy.dst_offset.y = resolution.ScaleUp(copy.dst_offset.y);
                copy.extent.height = resolution.ScaleUp(copy.extent.height);
            }
        }
    }
    const auto dst_format_type = GetFormatType(dst.info.format);
    const auto src_format_type = GetFormatType(src.info.format);
    if (src_format_type == dst_format_type) {
        if constexpr (HAS_EMULATED_COPIES) {
            if (!runtime.CanImageBeCopied(dst, src)) {
                return runtime.EmulateCopyImage(dst, src, copies);
            }
        }
        return runtime.CopyImage(dst, src, copies);
    }
    UNIMPLEMENTED_IF(dst.info.type != ImageType::e2D);
    UNIMPLEMENTED_IF(src.info.type != ImageType::e2D);
    if (runtime.ShouldReinterpret(dst, src)) {
        return runtime.ReinterpretImage(dst, src, copies);
    }
    for (const ImageCopy& copy : MakeImageCopyLayers(copies)) {
        UNIMPLEMENTED_IF(copy.dst_subresource.num_layers != 1);
        UNIMPLEMENTED_IF(copy.src_subresource.num_layers != 1);
        UNIMPLEMENTED_IF(copy.src_offset != Offset3D{});
        UNIMPLEMENTED_IF(copy.dst_offset != Offset3D{});

        const SubresourceBase dst_base{
            .level = copy.dst_subresource.base_level,
            .layer = copy.dst_subresource.base_layer,
        };
        const SubresourceBase src_base{
            .level = copy.src_subresource.base_level,
            .layer = copy.src_subresource.base_layer,
        };
        const SubresourceExtent dst_extent{.levels = 1, .layers = 1};
        const SubresourceExtent src_extent{.levels = 1, .layers = 1};
        const SubresourceRange dst_range{.base = dst_base, .extent = dst_extent};
        const SubresourceRange src_range{.base = src_base, .extent = src_extent};
        PixelFormat dst_format = GetAliasConversionFormat(dst.info.format, src.info.format);
        const PixelFormat src_format = GetAliasConversionFormat(src.info.format, dst.info.format);
        if (GetFormatType(src.info.format) == SurfaceType::DepthStencil &&
            GetFormatType(dst_format) == SurfaceType::ColorTexture &&
            BytesPerBlock(dst_format) == 4) {
            dst_format = PixelFormat::A8B8G8R8_UNORM;
        }
        const ImageViewInfo dst_view_info(ImageViewType::e2D, dst_format, dst_range);
        const ImageViewInfo src_view_info(ImageViewType::e2D, src_format, src_range);
        const auto [dst_framebuffer_id, dst_view_id] = RenderTargetFromImage(dst_id, dst_view_info);
        Framebuffer* const dst_framebuffer = &slot_framebuffers[dst_framebuffer_id];
        const ImageViewId src_view_id = FindOrEmplaceImageView(src_id, src_view_info);
        ImageView& dst_view = slot_image_views[dst_view_id];
        ImageView& src_view = slot_image_views[src_view_id];
        [[maybe_unused]] const Extent3D expected_size{
            .width = (std::min)(dst_view.size.width, src_view.size.width),
            .height = (std::min)(dst_view.size.height, src_view.size.height),
            .depth = (std::min)(dst_view.size.depth, src_view.size.depth),
        };
        const Extent3D scaled_extent = [is_rescaled, expected_size]() {
            if (!is_rescaled) {
                return expected_size;
            }
            const auto& resolution = Settings::values.resolution_info;
            return Extent3D{
                .width = resolution.ScaleUp(expected_size.width),
                .height = resolution.ScaleUp(expected_size.height),
                .depth = expected_size.depth,
            };
        }();
        UNIMPLEMENTED_IF(copy.extent != scaled_extent);

        runtime.ConvertImage(dst_framebuffer, dst_view, src_view);
    }
}

template <class P>
void TextureCache<P>::BindRenderTarget(ImageViewId* old_id, ImageViewId new_id) {
    if (*old_id == new_id) {
        return;
    }
    if (new_id) {
        const ImageViewBase& old_view = slot_image_views[new_id];
        if (True(old_view.flags & ImageViewFlagBits::PreemtiveDownload) &&
            False(slot_images[old_view.image_id].flags & (ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels))) {
            const PendingDownload new_download{true, 0, old_view.image_id};
            uncommitted_downloads.emplace_back(new_download);
        }
    }
    *old_id = new_id;
}

template <class P>
std::pair<FramebufferId, ImageViewId> TextureCache<P>::RenderTargetFromImage(
    ImageId image_id, const ImageViewInfo& view_info) {
    const ImageViewId view_id = FindOrEmplaceImageView(image_id, view_info);
    const ImageBase& image = slot_images[image_id];
    const bool is_rescaled = True(image.flags & ImageFlagBits::Rescaled);
    const bool is_color = GetFormatType(image.info.format) == SurfaceType::ColorTexture;
    const ImageViewId color_view_id = is_color ? view_id : ImageViewId{};
    const ImageViewId depth_view_id = is_color ? ImageViewId{} : view_id;
    Extent3D extent = MipSize(image.info.size, view_info.range.base.level);
    if (is_rescaled) {
        const auto& resolution = Settings::values.resolution_info;
        extent.width = resolution.ScaleUp(extent.width);
        if (image.info.type == ImageType::e2D) {
            extent.height = resolution.ScaleUp(extent.height);
        }
    }
    const u32 num_samples = image.info.num_samples;
    const auto [samples_x, samples_y] = SamplesLog2(num_samples);
    const FramebufferId framebuffer_id = GetFramebufferId(RenderTargets{
        .color_buffer_ids = {color_view_id},
        .depth_buffer_id = depth_view_id,
        .size = {extent.width >> samples_x, extent.height >> samples_y},
        .is_rescaled = is_rescaled,
    });
    return {framebuffer_id, view_id};
}

template <class P>
bool TextureCache<P>::ClearWritesColor(size_t index) const {
    // A clear writes one colour target (clear_surface.RT), the channels it enables, at
    // clear_surface.layer; the bound images here have one layer (IsFullClear), so layer 0.
    const auto& clear = maxwell3d->regs.clear_surface;
    return clear.RT == index && clear.R && clear.G && clear.B && clear.A && clear.layer == 0;
}

template <class P>
bool TextureCache<P>::ClearWritesDepth(ImageViewId id) const {
    const auto& clear = maxwell3d->regs.clear_surface;
    if (!id || !clear.Z || clear.layer != 0) {
        return false;
    }
    // A depth-only clear leaves the stencil of a depth-stencil target as it was.
    const bool has_stencil = VideoCore::Surface::GetFormatType(slot_image_views[id].format) ==
                             VideoCore::Surface::SurfaceType::DepthStencil;
    return clear.S || !has_stencil;
}

template <class P>
bool TextureCache<P>::ClearInvalidates(ImageViewId id, bool clear_writes) {
    // A full clear drops the target's pending upload, alias sync and write-back landing (its old
    // contents are about to be overwritten). IsFullClear checks only the area, so before
    // DUFOLIUM_TEST_CLEAR_WRITES_TARGET=1 a clear of colour target 0 also dropped them for the
    // other bound targets, for partial-channel and depth-only clears, and other layers.
    // The count of such drops runs either way (must be 0 with the switch on).
    static const bool writes_target = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_CLEAR_WRITES_TARGET");
        const bool on = value != nullptr && value[0] == '1';
        LOG_INFO(HW_GPU, "Clears drop the upload only of targets they write: {}",
                 on ? "on (DUFOLIUM_TEST_CLEAR_WRITES_TARGET=1)" : "off (default)");
        return on;
    }();
    if (!id || !IsFullClear(id)) {
        return false;
    }
    if (clear_writes) {
        return true;
    }
    if (!writes_target) {
        // The old rule: dropped although the clear does not write it.
        ++tc_clear_unwritten_dropped;
        const ImageBase& image = slot_images[slot_image_views[id].image_id];
        tc_clear_unwritten_pending += True(image.flags & ImageFlagBits::CpuModified) ? 1 : 0;
        return true;
    }
    ++tc_clear_unwritten_kept;
    return false;
}

template <class P>
bool TextureCache<P>::IsFullClear(ImageViewId id) {
    if (!id) {
        return true;
    }
    const ImageViewBase& image_view = slot_image_views[id];
    const ImageBase& image = slot_images[image_view.image_id];
    const Extent3D size = image_view.size;
    if (image.info.resources.levels > 1 || image.info.resources.layers > 1) {
        // Images with multiple resources can't be cleared in a single call
        return false;
    }
    // Make sure the clear covers all texels in the subresource
    return ClearCovers(size.width, size.height);
}

template <class P>
bool TextureCache<P>::ClearCovers(u32 width, u32 height) const {
    const auto& regs = maxwell3d->regs;
    // The render area is the surface clip's size.
    if (regs.surface_clip.width < width || regs.surface_clip.height < height) {
        return false;
    }
    if (regs.clear_control.use_scissor == 0) {
        return true;
    }
    // With a lower-left window origin, the clear's scissor is flipped around the surface clip's
    // height (GetScissorState).
    const auto& scissor = regs.scissor_test[0];
    const bool lower_left =
        regs.window_origin.mode != Tegra::Engines::Maxwell3D::Regs::WindowOrigin::Mode::UpperLeft;
    const s32 clip_height = static_cast<s32>(regs.surface_clip.height.Value());
    const s32 min_y = static_cast<s32>(scissor.min_y.Value());
    const s32 max_y = static_cast<s32>(scissor.max_y.Value());
    const s32 top = lower_left ? clip_height - max_y : min_y;
    const s32 bottom = lower_left ? clip_height - min_y : max_y;
    return scissor.min_x == 0 && top <= 0 && scissor.max_x >= width &&
           bottom >= static_cast<s32>(height);
}

template <class P>
void TextureCache<P>::CreateChannel(struct Tegra::Control::ChannelState& channel) {
    VideoCommon::ChannelSetupCaches<TextureCacheChannelInfo>::CreateChannel(channel);
    const auto it = channel_map.find(channel.bind_id);
    auto* this_state = &channel_storage[it->second];
    const auto& this_as_ref = address_spaces[channel.memory_manager->GetID()];
    this_state->gpu_page_table = &gpu_page_table_storage[this_as_ref.storage_id * 2];
    this_state->sparse_page_table = &gpu_page_table_storage[this_as_ref.storage_id * 2 + 1];
    LOG_INFO(HW_GPU, "Texture cache channel {} (slot {}): address space {}, storage {} of {}",
             channel.bind_id, it->second, channel.memory_manager->GetID(), this_as_ref.storage_id,
             address_spaces.size());
}

/// Bind a channel for execution.
template <class P>
void TextureCache<P>::OnGPUASRegister([[maybe_unused]] size_t map_id) {
    gpu_page_table_storage.emplace_back();
    gpu_page_table_storage.emplace_back();
}

} // namespace VideoCommon
