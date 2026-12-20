// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <deque>
#include <memory>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
// TODO: find out which don't require stable iters
#include <unordered_map>
#include "video_core/page_filter.h"
#include "common/fs/file.h"
#include "common/fs/path_util.h"
#include "common/container/unordered_map.h"
#include "common/container/unordered_set.h"
#include <string_view>
#include <vector>
#include <boost/container/small_vector.hpp>
#include <boost/container/static_vector.hpp>
#include <queue>

#include "common/common_types.h"
#include "common/nx2_our_writes.h"
#include "common/spin_recursive_mutex.h"
#include "common/thread_worker.h"
#include "common/hash.h"
#include "common/literals.h"
#include "common/lru_cache.h"
#include <ranges>
#include "common/scratch_buffer.h"
#include "common/slot_vector.h"
#include "video_core/texture_cache/pending_download.h"
#include "common/thread_worker.h"
#include "video_core/compatible_formats.h"
#include "video_core/control/channel_state_cache.h"
#include "video_core/delayed_destruction_ring.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/game_dlss_status.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/descriptor_table.h"
#include "video_core/texture_cache/image_base.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/image_view_base.h"
#include "video_core/texture_cache/render_targets.h"
#include "video_core/texture_cache/sampled_views.h"
#include "video_core/texture_cache/stale_pages.h"
#include "video_core/texture_cache/types.h"
#include "video_core/textures/texture.h"
#include "video_core/textures/unswizzle_worker.h"

namespace Tegra {
namespace Control {
struct ChannelState;
}
} // namespace Tegra

namespace VideoCommon {

using Tegra::Texture::TICEntry;
using Tegra::Texture::TSCEntry;
using VideoCore::Surface::PixelFormat;
using namespace Common::Literals;

/// DUFOLIUM_PERF_SIZE_COUNTERS=1 (log only): reads of an image copied from another format
/// (exact view formats / broken views) while an overlapping image of another format was
/// GPU-written after it: the copy is stale (ghosting risk). Should stay near 0.
namespace CrossCopy {
inline bool On() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_SIZE_COUNTERS");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}
struct Stats {
    u64 copies{};
    u64 reads{};
    u64 stale_reads{};
    u64 stale_total{};
    std::chrono::steady_clock::time_point since{};
};
inline Stats& GetStats() {
    static Stats stats;
    return stats;
}
} // namespace CrossCopy

struct ImageViewInOut {
    u32 index{};
    bool blacklist{};
    ImageViewId id{};
};

enum class MemoryCensusSampledStorage : u8 {
    Unknown = 0,
    NativeCompressed,
    AstcToBcn,
    AstcToRgba8,
    Uncompressed,
};

struct TextureCensusImage {
    u64 host_bytes{};
    u64 guest_bytes{};
    u32 guest_format{};
    u32 host_format{};
    u32 width{};
    u32 height{};
    u32 layers{};
    u32 levels{};
    bool sampled{};
    bool depth_target{};
    bool gpu_written{};
    /// 0: a draw used it in the last 2 s, 1: in the 8 s before, 2: not in the last 10 s.
    u8 last_use{};
    MemoryCensusSampledStorage sampled_storage{MemoryCensusSampledStorage::Unknown};
    u64 cpu_addr{}; ///< Device address of the guest copy, guest_bytes long
    /// Device memory the image's own allocations hold (original + scaled copy), read only with
    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER; 0 for memory bound by sparse block.
    u64 alloc_bytes{};
    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q8: uploads from guest memory so far, whether a CPU
    /// write is pending (CpuModified), and the age of the last upload: 0 under 10 s, 1 10-60 s,
    /// 2 over 60 s, 3 never uploaded.
    u32 upload_count{};
    bool cpu_write_pending{};
    u8 upload_age{};
    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q14c, GPU-written images only: 1 downloadable (the
    /// collector takes it only with downloads allowed), 2 not downloadable and kept as read, 3
    /// not downloadable (no safe GPU copy), 4 not downloadable (unbacked or trimmed levels), 5 not
    /// downloadable (multisampled), 6 not downloadable (bad overlap); 0 otherwise.
    u8 gpu_hold{};
    bool costly{};    ///< Q14c: CostlyLoad (the collector keeps it outside aggressive passes)
    bool park_keep{}; ///< Q14c: kept by the park rule
};

/// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q9: live entries of the cache's bookkeeping containers
/// (host heap), each with sizeof() of one entry. Heap held inside an entry is not counted.
struct TextureBookkeepingCensus {
    size_t images{};
    size_t image_bytes{};
    size_t image_views{};
    size_t image_view_bytes{};
    size_t image_allocs{};
    size_t image_alloc_bytes{};
    size_t map_views{};
    size_t map_view_bytes{};
    size_t samplers{};
    size_t sampler_bytes{};
    size_t framebuffers{};
    size_t framebuffer_bytes{};
    size_t page_table_entries{};     ///< page_table: pages with images
    size_t page_table_bytes{};       ///< entries times sizeof(value_type), vectors' heap not
    size_t gpu_page_table_entries{}; ///< every channel's GPU page map
    size_t gpu_page_table_bytes{};
    size_t parked{};                ///< parked copies (the park test switches), dead ones included
    size_t parked_heap_bytes{};     ///< capacity of every parked copy's byte vector (heap held)
    size_t parked_in_memory_bytes{}; ///< size of the copies held in memory (not in the file)
};

/// A texture handle word a draw read, and where.
struct TextureHandleRead {
    GPUVAddr address{};
    u32 raw{};
};

/// What a draw's sampled textures were resolved from, kept by the pipeline that drew them. The
/// next draw with the same pipeline resolves its textures from it (ResolveMemoizedTextures) while
/// every byte they came from is the same: the handle words, the texture and sampler descriptors
/// and the tables, mappings and views behind them.
struct SampledTextureMemo {
    struct Entry {
        GPUVAddr handle_address{};
        const u8* handle_host{}; ///< The handle word in host memory
        const u8* tic_host{};
        const u8* tsc_host{};
        TICEntry tic{};
        TSCEntry tsc{};
        u32 raw{};        ///< The handle word
        u32 view_index{}; ///< The texture header index the handle gives
        ImageViewId view{};
        SamplerId sampler{};
    };
    std::vector<Entry> entries;
    const void* memory{};      ///< The address space the pointers belong to
    const void* image_table{}; ///< The channel's table the views were read from
    u64 host_serial{};         ///< MemoryManager::HostPointerSerial
    u64 image_changes{};       ///< DescriptorTable::changes of both tables
    u64 sampler_changes{};
    bool via_header_index{}; ///< The sampler binding the handles were split with
    bool valid{};
    u32 misses{}; ///< Draws in a row that did not find the memo good
};

struct AsyncDecodeContext {
    ImageId image_id;
    Common::ScratchBuffer<u8> decoded_data;
    boost::container::small_vector<BufferImageCopy, 16> copies;
    std::mutex mutex;
    std::atomic_bool complete;
    bool cancelled{}; ///< The image was deleted meanwhile: drop the result (GPU thread only).
};

using TextureCacheGPUMap = ::Common::unordered_map<u64, std::vector<ImageId>, Common::IdentityHash<u64>>;

class TextureCacheChannelInfo : public ChannelInfo {
public:
    TextureCacheChannelInfo() = delete;
    TextureCacheChannelInfo(Tegra::Control::ChannelState& state) noexcept;
    TextureCacheChannelInfo(const TextureCacheChannelInfo& state) = delete;
    TextureCacheChannelInfo& operator=(const TextureCacheChannelInfo&) = delete;

    DescriptorTable<TICEntry, ImageViewId> graphics_image_table;
    DescriptorTable<TSCEntry, SamplerId> graphics_sampler_table;
    DescriptorTable<TICEntry, ImageViewId> compute_image_table;
    DescriptorTable<TSCEntry, SamplerId> compute_sampler_table;

    // TODO: still relies on bad iterators :(
    std::unordered_map<TICEntry, ImageViewId> image_views;
    std::unordered_map<TSCEntry, SamplerId> samplers;

    TextureCacheGPUMap* gpu_page_table = nullptr;
    TextureCacheGPUMap* sparse_page_table = nullptr;
};

template <class P>
class TextureCache : public VideoCommon::ChannelSetupCaches<TextureCacheChannelInfo> {
    /// Address shift for caching images into a hash table
    static constexpr u64 DUFOLIUM_PAGEBITS = 20;

    /// Enables debugging features to the texture cache
    static constexpr bool ENABLE_VALIDATION = P::ENABLE_VALIDATION;
    /// Implement blits as copies between framebuffers
    static constexpr bool FRAMEBUFFER_BLITS = P::FRAMEBUFFER_BLITS;
    /// True when some copies have to be emulated
    static constexpr bool HAS_EMULATED_COPIES = P::HAS_EMULATED_COPIES;
    /// True when the API can provide info about the memory of the device.
    static constexpr bool HAS_DEVICE_MEMORY_INFO = P::HAS_DEVICE_MEMORY_INFO;
    /// True when the API can do asynchronous texture downloads.
    static constexpr bool IMPLEMENTS_ASYNC_DOWNLOADS = P::IMPLEMENTS_ASYNC_DOWNLOADS;

    static constexpr size_t UNSET_CHANNEL{(std::numeric_limits<size_t>::max)()};

#ifdef DUFOLIUM_LEGACY
    static constexpr s64 TARGET_THRESHOLD = 3_GiB;
#else
    static constexpr s64 TARGET_THRESHOLD = 4_GiB;
#endif

    // Periodic statistics (TickFrame).
    u64 gc_deletes{};
    u64 gc_costly_deletes{};
    u64 gc_download_deletes{}; ///< Evictions that downloaded the image first (a full GPU wait)
    /// Since boot: GPU-written images downloaded and evicted over the critical threshold.
    u64 critical_download_evictions{};
    u64 critical_download_bytes{};
    u64 async_decodes_queued{};
    u64 images_created{};
    u64 images_uploaded{};   ///< Image contents uploaded from guest memory (last 600 frames)
    u64 uploaded_bytes{};    ///< Guest bytes those uploads read
    u64 largest_upload{};    ///< Largest of them
    u64 layer_uploads{};     ///< Of them, uploads of only the written layers
    bool native_thresholds_applied{};
    u64 native_critical_memory{};
    u64 native_expected_memory{};
    u64 budget_check_frames{};
    u64 retention_limit{};
    u64 logged_critical_memory{};
    u32 seen_pressure_events{};   ///< Allocator pressure events already answered
    u32 seen_failed_images{};     ///< Images the allocator could not make, already collected for
    u64 pressure_margin{};        ///< Extra room under the budget after images did not fit
    u64 pressure_quiet_frames{};  ///< Frames since the last such image
    u64 slack_margin{};           ///< Extra room for allocator block space the driver counts as used
    u64 spill_margin{};
    u64 spill_window_bytes{};
    u64 spill_window_start{};
    u64 spill_quiet_frames{};
    u64 spill_collect_tick{};
    u32 spill_forced_collects{};
    u64 spill_last_collect{};
    u64 spill_log_bytes{};
    u32 spill_log_collects{};
    std::chrono::steady_clock::time_point spill_log_time{};
    u64 room_recent_collects{};   ///< Collects under the room line with DUFOLIUM_ROOM_RECENT_MS
    /// DUF-163 C: what is inserting an image now (for the oversized-image line), the largest
    /// render target asked for so far (guest pixels), and how many oversized lines were written.
    const char* insert_creator = "other";
    u64 largest_render_target_area = 0;
    u32 oversized_logged = 0;
    u32 large_images_logged = 0;
    /// DUFOLIUM_LOAD_DETECT_MIB: guest uploads per 250 ms window, and the sweep they start.
    std::array<u64, 4> load_window_bytes{};
    size_t load_window_index{};
    std::chrono::steady_clock::time_point load_window_time{};
    std::chrono::steady_clock::time_point load_sweep_until{};
    bool scene_load{};
    u64 load_detects{};
    u64 load_sweep_passes{};
    u64 load_sweep_images{};
    u64 load_sweep_bytes{};
    /// DUFOLIUM_LOW_ROOM_SWEEP_AT_CREATE (default on): a frame that has not presented for 250 ms
    /// gets no TickFrame, so nothing above can act in it. At image creation, with MemAvailable
    /// under the room line, the load sweep runs there instead (SweepAtCreate).
    /// new_bytes: the size of the image about to be made. For 16 MiB or more, free memory is read
    /// at once and, where the image would take it under the floor (DUFOLIUM_FREE_ROOM_FLOOR),
    /// the sweep runs whatever the time since the last present or the last check.
    /// for_buffer: the allocation is a buffer (FlushWork decides on the wait). Returns whether
    /// images were swept.
    bool SweepAtCreate(u64 new_bytes = 0, bool for_buffer = false);
    /// DUFOLIUM_FREE_ROOM_FLOOR: the last sweep before a large allocation (one per 250 ms unless
    /// urgent), and the large allocations that limit sent to the rule above.
    std::chrono::steady_clock::time_point large_sweep_time{};
    u64 large_alloc_rate_limited{};
    bool create_sweep{};          ///< Inside that sweep: images the GPU wrote stay
    std::chrono::steady_clock::time_point create_sweep_check{};
    u64 create_sweeps{};
    u64 large_alloc_sweeps{};     ///< DUFOLIUM_FREE_ROOM_FLOOR: sweeps before a large allocation
    u64 create_sweep_gpu_kept{};  ///< Per refusal, this sweep
    u64 create_sweep_pending_bytes{}; ///< Dropped by such sweeps, not yet released
    std::atomic<bool> low_room_release_wanted{};
    u64 last_room{};       ///< MemAvailable at the last 250 ms check (DUFOLIUM_ROOM_DROP_MIB)
    u64 room_drop_sweeps{};
    bool host_emergency{};        ///< The system is near Android's low-memory kill
    u64 host_room{~0ULL};         ///< MemAvailable at the last 250 ms check (~0: unknown)
    /// DUFOLIUM_THRASH_GUARD: bytes of live guarded images, and the 10 s tallies.
    u64 thrash_guarded_bytes{};
    u64 thrash_marked{};
    u64 thrash_marked_full{};
    u64 thrash_kept{};
    // DUFOLIUM_TEST_EMERGENCY_PROTECT_FRAMES: images the room-line collect left for recent use,
    // images it deleted, and images made (all since the last 10 s line).
    u64 emergency_protected{};
    u64 emergency_evicted{};
    u64 emergency_window_created{};
    u64 emergency_window_collects{};
    u64 emergency_collect_ns{};   ///< collector time on frames under the line
    u64 emergency_walk_capped{};  ///< passes stopped at the protected-image walk cap
    u64 emergency_pass_protected{}; ///< protected images seen in this pass
    // DUFOLIUM_TEST_ROOM_FEEDBACK_MIB: room and kgsl bytes at the last check, whether the cache
    // collected under the line since, the back-off end, and the 10 s echo's counts.
    u64 feedback_room{};
    u64 feedback_kgsl{};
    bool feedback_collected{};
    std::chrono::steady_clock::time_point feedback_backoff_until{};
    u64 feedback_checks{};
    u64 feedback_backoffs{};
    u64 feedback_backoff_checks{};
    s64 feedback_room_delta_sum{};
    s64 feedback_kgsl_delta_sum{};
    std::chrono::steady_clock::time_point emergency_log_time{};
    u64 thrash_kept_bytes{};
    u64 thrash_deep_passes{};
    u64 thrash_keep_sum{};
    std::chrono::steady_clock::time_point thrash_log_time{};
    u64 host_emergency_collects{};
    std::chrono::steady_clock::time_point host_check_time{};
    std::chrono::steady_clock::time_point host_emergency_log_time{};
    /// Frame collects run as at critical, for a host spill or under the room floor.
    u64 spill_runs{};
    u64 spill_runs_room{}; ///< Of them, under the room floor with no spill
    u64 spill_run_images{};
    u64 spill_run_bytes{};
    u64 spill_logged_runs{};
    u64 logged_remade_after_collect{};
    std::chrono::steady_clock::time_point allocation_log_time{};
    /// Frame ticks with their times, back to the newest one at least CriticalKeepTime old.
    std::deque<std::pair<u64, std::chrono::steady_clock::time_point>> recent_frames;
    static constexpr std::chrono::seconds CriticalKeepTime{10};
    /// Images deleted in the last RecentDeletionTime, by GPU address: a new image there with the
    /// same shape after a collect was made again; one with another shape took a recent image's
    /// address (T-144's wrong ground texture, DUF-143).
    static constexpr std::chrono::seconds RecentDeletionTime{10};
    static constexpr u64 ThrashGuardMaxFrames = 600;
    struct RecentDeletion {
        std::chrono::steady_clock::time_point at;
        u64 shape{};
        bool collected{};
        u64 last_use{};     ///< Frame of the deleted image's last use
        u64 thrash_keep{};  ///< Its thrash guard keep (frames), carried to the image made again
    };
    std::unordered_map<GPUVAddr, RecentDeletion> recent_deletions;
    std::chrono::steady_clock::time_point recent_deletions_pruned{};
    bool collecting_image{};
    u64 images_remade_after_collect{};
    u64 images_made_over_recent_address{};
    u64 images_made_over_collected_address{}; ///< Of them, the image there was collected
    u64 logged_made_over_recent_address{};
    [[nodiscard]] static u64 DeletionShape(const ImageBase& image) noexcept {
        return (u64{static_cast<u32>(image.info.format)} << 56) ^ image.guest_size_bytes;
    }
    u64 astc_opaque_images{};
    u64 astc_alpha_images{};
    Common::ScratchBuffer<u8> astc_scan_buffer;
    u64 images_deleted{};
    std::map<u64, std::pair<u32, GPUVAddr>> created_shapes;
    bool debug_stats{}; ///< Collect what only the debug statistics lines use

    static constexpr s64 DEFAULT_EXPECTED_MEMORY = 1_GiB + 125_MiB;
    static constexpr s64 DEFAULT_CRITICAL_MEMORY = 1_GiB + 625_MiB;
    /// The most device memory the collector lets the cache fill before it collects in earnest on
    /// cards up to 8 GiB; larger ones 5/8 of the driver's budget (ApplyThresholdOverrides).
    static constexpr u64 MaxCriticalMemory = 5_GiB;
    static constexpr u64 MaxImageMemory = 2_GiB;
    static constexpr size_t GC_EMERGENCY_COUNTS = 2;

    using Runtime = typename P::Runtime;
    using Image = typename P::Image;
    using ImageAlloc = typename P::ImageAlloc;
    using ImageView = typename P::ImageView;
    using Sampler = typename P::Sampler;
    using Framebuffer = typename P::Framebuffer;
    using AsyncBuffer = typename P::AsyncBuffer;
    using BufferType = typename P::BufferType;

    static constexpr u32 LayerUploadMinSize = 64U << 20;
    static constexpr size_t LargeScratchCapacity = 64U << 20;

    /// Splits large 2D image uploads into smaller chunks, avoiding multi-hundred MiB staging buffers.
    bool UploadInChunks(Image& image);
    void NoteSmallChunkedUpload(const Image& image, u64 largest_piece, u64 skipped_pieces);

    /// Large layered images whose refresh can decode only the layers written since the last one.
    [[nodiscard]] bool UploadsByLayer(const ImageBase& image) const noexcept;

    /// Records the layers a write of [cpu_addr, +size) touches.
    void MarkLayersWritten(Image& image, DAddr cpu_addr, size_t size);

    /// SparseTiles images: notes a written range, uploaded with the next refresh.
    void MarkRangeWritten(Image& image, DAddr cpu_addr, size_t size);

    /// SparseTiles images: binds and uploads the parts written since the last upload.
    void RefreshSparseTiles(Image& image);

    /// Brings a SparseTilesUnmapped image up to date with the tiles mapped now (see the flag).
    void RefreshUnmappedSparseTiles(Image& image, ImageId image_id);

    /// DUFOLIUM_TEST_SPARSE_UNMAP_KEEP=1: keep zeroed-block sparse tiled images across unmaps.
    [[nodiscard]] static bool SparseUnmapKeep();
    u64 sparse_tiles_refreshed = 0; ///< SparseTilesUnmapped images brought up to date

    /// Image::BindTiles, counting what it binds in total_used_memory.
    bool BindSparseTiles(Image& image, std::span<const LevelRect> rects, u32 layer = 0);

    /// Image::BackTilesWhole, counting what it binds in total_used_memory.
    bool BackSparseTilesWhole(Image& image);

    /// Uploads the image's dirty layers. False when it needs a full upload instead.
    bool UploadWrittenLayers(Image& image);

    /// Gives the written layers of a SparseLayers image memory and uploads them.
    void RefreshSparseLayers(Image& image);

    /// Image::BindLayers, with the memory it binds counted in total_used_memory.
    std::vector<u32> BindSparseLayers(Image& image, std::span<const u32> layers);

    /// Uploads `layers` of the image from guest memory.
    void UploadLayers(Image& image, std::span<const u32> layers);

    struct PendingUnswizzle {
        ImageId image_id;
        VideoCommon::ImageInfo info;
        size_t current_offset = 0;
        size_t total_size = 0;
        AsyncBuffer staging_buffer;
        size_t last_submitted_offset = 0;
        size_t bytes_per_slice;
        bool initialized = false;
    };

    struct BlitImages {
        ImageId dst_id;
        ImageId src_id;
        PixelFormat dst_format;
        PixelFormat src_format;
    };

public:
    /// Device pages this cache ever registered objects on (InnerInvalidation skips the rest).
    VideoCommon::PageFilter page_filter;

    explicit TextureCache(Runtime&, Tegra::MaxwellDeviceMemoryManager&);

    /// Notify the cache that a new frame has been queued
    void TickFrame();

    /// Where the settled write-back asks which CPU writes are collected but not applied yet.
    void SetPendingCpuWrites(std::function<void(const std::function<void(DAddr, size_t)>&)> source) {
        settle_pending_source = std::move(source);
    }

    /// MemAvailable at the last 250 ms room check (~0 when unknown or not read yet).
    [[nodiscard]] u64 HostRoom() const noexcept {
        return host_room;
    }

    [[nodiscard]] std::vector<TextureCensusImage> GetMemoryCensusImages();
    [[nodiscard]] u64 GetTotalUsedMemory() const noexcept {
        return total_used_memory;
    }
    /// Deleted images whose device memory is not given back yet (they wait for the GPU).
    [[nodiscard]] u64 GetSentencedImageBytes() const noexcept {
        u64 bytes = gpu_sentenced_bytes;
        for (const u64 slot : sentenced_image_bytes) {
            bytes += slot;
        }
        return bytes;
    }
    [[nodiscard]] u64 GetCriticalMemory() const noexcept {
        return critical_memory;
    }
    [[nodiscard]] std::pair<u64, u64> GetCriticalDownloadEvictions() const noexcept {
        return {critical_download_evictions, critical_download_bytes};
    }
    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q9: the bookkeeping containers' live entries. Call
    /// with `mutex` held.
    [[nodiscard]] TextureBookkeepingCensus GetBookkeepingCensus() const {
        TextureBookkeepingCensus census{
            .images = slot_images.size(),
            .image_bytes = slot_images.size() * sizeof(Image),
            .image_views = slot_image_views.size(),
            .image_view_bytes = slot_image_views.size() * sizeof(ImageView),
            .image_allocs = slot_image_allocs.size(),
            .image_alloc_bytes = slot_image_allocs.size() * sizeof(ImageAlloc),
            .map_views = slot_map_views.size(),
            .map_view_bytes = slot_map_views.size() * sizeof(ImageMapView),
            .samplers = slot_samplers.size(),
            .sampler_bytes = slot_samplers.size() * sizeof(Sampler),
            .framebuffers = slot_framebuffers.size(),
            .framebuffer_bytes = slot_framebuffers.size() * sizeof(Framebuffer),
            .page_table_entries = page_table.size(),
            .page_table_bytes =
                page_table.size() * sizeof(typename decltype(page_table)::value_type),
        };
        for (const TextureCacheGPUMap& map : gpu_page_table_storage) {
            census.gpu_page_table_entries += map.size();
        }
        census.gpu_page_table_bytes =
            census.gpu_page_table_entries * sizeof(TextureCacheGPUMap::value_type);
        census.parked = parked_images.size();
        for (const auto& entry : parked_images) {
            census.parked_heap_bytes += entry.bytes.capacity();
            census.parked_in_memory_bytes += entry.bytes.empty() ? 0 : entry.size;
            if (entry.pack) {
                std::scoped_lock pack_lock{entry.pack->mutex};
                census.parked_heap_bytes +=
                    entry.pack->raw.capacity() + entry.pack->packed.capacity();
                census.parked_in_memory_bytes += entry.size;
            }
        }
        return census;
    }

    /// Return a constant reference to the given image view id
    [[nodiscard]] const ImageView& GetImageView(ImageViewId id) const noexcept;

    /// Return a reference to the given image view id
    [[nodiscard]] ImageView& GetImageView(ImageViewId id) noexcept;

    /// Get the imageview from the graphics descriptor table in the specified index
    [[nodiscard]] ImageView& GetImageView(u32 index) noexcept;

    /// DUFOLIUM_WATCH_PIPELINE (DUF-166 C): one view's image as "image <id> <w>x<h> fmt <f>
    /// made <frames> ago flags <...>"; sets fresh when the image was made this frame or the last,
    /// or still waits for its upload or decode.
    [[nodiscard]] std::string DescribeViewForWatch(ImageViewId id, bool& fresh) const;
    /// DUFOLIUM_UNDEFINED_READS (DUF-170 C): the view's image when it was made left undefined
    /// over a dropped GPU-written image and not written since; empty otherwise.
    [[nodiscard]] std::string DescribeUndefinedRead(ImageViewId id) const;
    [[nodiscard]] u64 CurrentFrameTick() const noexcept {
        return frame_tick;
    }

    // Publish the CPU-readable collision image. Caller holds the cache mutex.
    bool PublishComputeCollisionImage(u32 index);

    /// Mark an image as modified from the GPU
    void MarkModification(ImageId id) noexcept;

    /// Mark the image behind a view a shader writes through as a storage image:
    /// MarkModification, and the levels the view covers over every layer.
    void MarkStorageWrite(ImageViewId id) noexcept;

    /// Whether a view's image is absent or holds a shader's storage writes over every level it
    /// covers, with nothing newer (no clear, render pass, copy, alias copy or CPU write since).
    [[nodiscard]] bool StorageViewHoldsShaderWrites(ImageViewId id) const noexcept;

    /// Fill image_view_ids with the graphics/compute images in indices
    void FillImageViews(std::span<ImageViewInOut> views, bool compute, bool blacklist = true);

    /// Fills views and samplers of a draw from the pipeline's memo when nothing they were
    /// resolved from has changed since (true), prepares the images as FillImageViews does.
    /// handle_addresses are where the draw reads its texture handles from, in binding order.
    [[nodiscard]] bool ResolveMemoizedTextures(SampledTextureMemo& memo,
                                               std::span<const GPUVAddr> handle_addresses,
                                               std::span<ImageViewInOut> views,
                                               std::span<SamplerId> samplers);

    /// Keeps what FillImageViews and GetSamplerId resolved the draw's textures from.
    void MemoizeTextures(SampledTextureMemo& memo, std::span<const TextureHandleRead> reads,
                         std::span<const ImageViewInOut> views, std::span<const SamplerId> samplers);

    /// Handle feedback loops during draws.
    void CheckFeedbackLoop(std::span<const ImageViewInOut> views);

    [[nodiscard]] bool SamplesRenderTarget(std::span<const ImageViewInOut> views);

    /// Whether sampling the views now needs PrepareImageView: an image with an upload pending or
    /// a newer alias to copy in (fast draw delta draws keep their views and prepare none).
    [[nodiscard]] bool SampledViewsChange(std::span<const ImageViewInOut> views) const noexcept {
        return VideoCommon::SampledViewsChange(views, slot_image_views, slot_images);
    }

    /// DUFOLIUM_TEXTURE_MEMO_VERIFY: PrepareImage adds the images it is asked to prepare to `log`
    /// (nullptr stops it) and, with `dry`, does nothing else.
    void LogPrepares(std::vector<ImageId>* log, bool dry) noexcept {
        prepare_log = log;
        prepare_log_dry = dry;
    }

    /// Get the sampler from the graphics/compute descriptor table in the specified index
    Sampler* GetSampler(u32 index, bool compute);

    /// Get the sampler id from the graphics/compute descriptor table in the specified index
    SamplerId GetSamplerId(u32 index, bool compute);

    /// Return a constant reference to the given sampler id
    [[nodiscard]] const Sampler& GetSampler(SamplerId id) const noexcept;

    /// Return a reference to the given sampler id
    [[nodiscard]] Sampler& GetSampler(SamplerId id) noexcept;

    /// Refresh the state for graphics/compute image view and sampler descriptors
    void SynchronizeDescriptors(bool compute);

    /// True once per frame: the GPU-written descriptor pool check runs on the first draw.
    bool TakeDescriptorPoolCheck() {
        if (descriptor_pool_check_tick == frame_tick) {
            return false;
        }
        descriptor_pool_check_tick = frame_tick;
        return true;
    }
    /// After the pools' guest memory changed under the tables: re-read every descriptor.
    void InvalidateGraphicsDescriptorTables() {
        channel_state->graphics_image_table.Invalidate();
        channel_state->graphics_sampler_table.Invalidate();
        ++binding_generation;
    }

    /// Changes whenever a texture binding resolved earlier may resolve differently now: image
    /// or view deletion, descriptor pool address/limit change or invalidation, channel switch,
    /// and every frame. Equal handles under an equal generation resolve to the same views and
    /// samplers.
    [[nodiscard]] u64 BindingGeneration() const noexcept {
        return binding_generation;
    }
    [[nodiscard]] const void* BindingChannel() const noexcept {
        return channel_state;
    }

    /// Runs PrepareImageView for views resolved earlier (uploads and modification tracking as
    /// FillImageViews would). Returns false if that deleted images: resolve them again then.
    bool PrepareBoundImageViews(std::span<const ImageViewInOut> views) {
        has_deleted_images = false;
        for (const ImageViewInOut& view : views) {
            if (view.id != NULL_IMAGE_VIEW_ID) {
                PrepareImageView(view.id, false, false);
            }
        }
        return !has_deleted_images;
    }
    u64 binding_generation{};
    u64 descriptor_pool_check_tick{~u64{0}};

    /// Updates the Render Targets if they can be rescaled
    /// @retval True if the Render Targets have been rescaled.
    bool RescaleRenderTargets();

    /// Update bound render targets and upload memory if necessary
    /// @param is_clear True when the render targets are being used for clears
    void UpdateRenderTargets(bool is_clear);

    /// CrossCopy (log only): a read of an image made by a cross-format copy.
    void CheckCrossCopyRead(ImageId image_id);

    /// Find a framebuffer with the currently bound render targets
    /// UpdateRenderTargets should be called before this
    Framebuffer* GetFramebuffer();

    [[nodiscard]] const RenderTargets& GetRenderTargets() const noexcept {
        return render_targets;
    }

    /// Mark images in a range as modified from the CPU
    /// `origin` names the caller for DUFOLIUM_TEST_TRACE_FORMAT (a string literal).
    void WriteMemory(DAddr cpu_addr, size_t size, const char* origin = "unnamed caller");

    /// Download contents of host images to guest memory in a region
    void DownloadMemory(DAddr cpu_addr, size_t size);

    std::optional<VideoCore::RasterizerDownloadArea> GetFlushArea(DAddr cpu_addr, u64 size);

    /// Remove images in a region
    void UnmapMemory(DAddr cpu_addr, size_t size);

    /// Remove images in a region
    void UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size);

    /// Blit an image with the given parameters
    bool BlitImage(const Tegra::Engines::Fermi2D::Surface& dst,
                   const Tegra::Engines::Fermi2D::Surface& src,
                   const Tegra::Engines::Fermi2D::Config& copy);

    /// Stand-in for a DLSS evaluation: temporal upscale of src into dst (see the runtime's
    /// TemporalUpscale). False when unsupported; the caller retains its native dispatch.
    bool TemporalUpscale(const Tegra::Engines::Fermi2D::Surface& dst,
                         const Tegra::Engines::Fermi2D::Surface& src,
                         const Tegra::Engines::Fermi2D::Surface& motion_vectors,
                         const Tegra::Texture::TICEntry* depth, std::array<f32, 2> jitter,
                         std::array<f32, 2> motion_scale, bool use_history);

    /// Health check of a game's DLSS network output (dst) against its input (src); see the
    /// runtime's ProbeGameDlssOutput. Returns an earlier check's result when one is ready.
    std::optional<VideoCore::GameDlssProbe> ProbeGameDlssOutput(
        const Tegra::Engines::Fermi2D::Surface& dst, const Tegra::Engines::Fermi2D::Surface& src);

    /// Try to find a cached image view in the given CPU address
    [[nodiscard]] std::pair<ImageView*, bool> TryFindFramebufferImageView(
        const Tegra::FramebufferConfig& config, DAddr cpu_addr);

    /// Return true when there are uncommitted images to be downloaded
    [[nodiscard]] bool HasUncommittedFlushes() const noexcept;

    /// Whether CommitAsyncFlushes would commit anything (downloads or their buffers).
    [[nodiscard]] bool HasAsyncFlushWork() const noexcept;

    /// DUFOLIUM_LOW_ROOM_SWEEP_AT_CREATE: true once a sweep at image creation dropped images whose
    /// memory waits for the GPU. Read by the rasterizer where it submits work between draws.
    [[nodiscard]] bool LowRoomReleaseWanted() const noexcept {
        return low_room_release_wanted.load(std::memory_order_relaxed);
    }

    /// Releases the dropped images the GPU is done with, after the rasterizer waited for it
    /// (waited_ms, for the log line). Caller holds the cache mutex.
    void ReleaseAfterLowRoomSweep(u64 waited_ms);

    /// DUFOLIUM_FREE_ROOM_FLOOR: the same sweep for a device allocation of bytes made outside
    /// this cache (a buffer). Caller holds the cache mutex, between draws.
    /// Returns whether images were swept.
    bool SweepForLargeAllocation(u64 bytes) {
        return SweepAtCreate(bytes, true);
    }

    /// Return true when the caller should wait for async downloads
    [[nodiscard]] bool ShouldWaitAsyncFlushes() const noexcept;

    /// Commit asynchronous downloads
    void CommitAsyncFlushes();

    /// Pop asynchronous downloads
    void PopAsyncFlushes();

    [[nodiscard]] ImageId DmaImageId(const Tegra::DMA::ImageOperand& operand, bool is_upload);

    [[nodiscard]] std::pair<Image*, BufferImageCopy> DmaBufferImageCopy(
        const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::BufferOperand& buffer_operand,
        const Tegra::DMA::ImageOperand& image_operand, ImageId image_id, bool modifies_image);

    void DownloadImageIntoBuffer(Image* image, BufferType buffer, size_t buffer_offset,
                                 std::span<const VideoCommon::BufferImageCopy> copies,
                                 GPUVAddr address = 0, size_t size = 0);

    /// Return true when a CPU region is modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(DAddr addr, size_t size);

    [[nodiscard]] bool IsRescaling() const noexcept;

    [[nodiscard]] bool IsRescaling(const ImageViewBase& image_view) const noexcept;

    /// Create channel state.
    void CreateChannel(Tegra::Control::ChannelState& channel) final override;

    /// Prepare an image to be used
    void PrepareImage(ImageId image_id, bool is_modification, bool invalidate);

    Common::SpinRecursiveMutex mutex;

private:
    /// Iterate over all page indices in a range
    template <typename Func>
    static void ForEachCPUPage(DAddr addr, size_t size, Func&& func) {
        static constexpr bool RETURNS_BOOL = std::is_same_v<std::invoke_result<Func, u64>, bool>;
        const u64 page_end = (addr + size - 1) >> DUFOLIUM_PAGEBITS;
        for (u64 page = addr >> DUFOLIUM_PAGEBITS; page <= page_end; ++page) {
            if constexpr (RETURNS_BOOL) {
                if (func(page)) {
                    break;
                }
            } else {
                func(page);
            }
        }
    }

    template <typename Func>
    static void ForEachGPUPage(GPUVAddr addr, size_t size, Func&& func) {
        static constexpr bool RETURNS_BOOL = std::is_same_v<std::invoke_result<Func, u64>, bool>;
        const u64 page_end = (addr + size - 1) >> DUFOLIUM_PAGEBITS;
        for (u64 page = addr >> DUFOLIUM_PAGEBITS; page <= page_end; ++page) {
            if constexpr (RETURNS_BOOL) {
                if (func(page)) {
                    break;
                }
            } else {
                func(page);
            }
        }
    }

    void OnGPUASRegister(size_t map_id) final override;

    /// Runs the Garbage Collector; at_critical collects as if usage were at the critical threshold.
    void RunGarbageCollector(bool out_of_memory, bool at_critical);

    /// Frames back to the newest frame at least RecentUseTime old (0 off Android).
    [[nodiscard]] u64 RecentUseAge() const;
    /// Frames back to the newest frame at least `time` old (up to CriticalKeepTime; the oldest
    /// frame kept when none is that old). 0 when no frame is kept.
    [[nodiscard]] u64 FramesBackFor(std::chrono::steady_clock::duration time) const;
    /// Deletes one image the collector chose (downloading it first when `must_download`).
    void EvictImage(ImageId image_id, bool must_download);

    /// Find or create an image view in the guest descriptor table
    ImageViewId VisitImageView(u32 index, bool compute);

    /// Find or create a framebuffer with the given render target parameters
    FramebufferId GetFramebufferId(const RenderTargets& key);

    /// Refresh the contents (pixel data) of an image
    [[nodiscard]] bool IsDownloadable(const ImageBase& image) const noexcept;

    /// DUFOLIUM_TEST_ROOM_DOWNLOAD_RESIDENT: under the room line, lets the collector write back
    /// and free an idle GPU-written image whose whole guest range is in RAM (frame cap applies).
    [[nodiscard]] bool RoomResidentDownloadAllowed(ImageId image_id, bool out_of_memory);
    /// Every page of [addr, addr + size) is mapped and in RAM now (mincore on the host backing).
    [[nodiscard]] bool GuestRangeResident(DAddr addr, u64 size);

    void RefreshContents(Image& image, ImageId image_id);

    /// Upload data from guest to an image
    template <typename StagingBuffer>
    void UploadImageContents(Image& image, StagingBuffer& staging_buffer);

    /// Create a new image view from a guest descriptor
    [[nodiscard]] ImageViewId CreateImageView(const TICEntry& config);

    /// Find or create an image from the given parameters
    [[nodiscard]] ImageId FindOrInsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                            RelaxedOptions options = RelaxedOptions{});

    /// Find an image from the given parameters
    [[nodiscard]] ImageId FindImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                    RelaxedOptions options);

    /// Create an image from the given parameters
    [[nodiscard]] ImageId InsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                      RelaxedOptions options);

    /// Create a new image and join perfectly matching existing images
    /// Remove joined images from the cache
    [[nodiscard]] ImageId JoinImages(const ImageInfo& info, GPUVAddr gpu_addr, DAddr cpu_addr);

    [[nodiscard]] ImageId FindDMAImage(const ImageInfo& info, GPUVAddr gpu_addr);

    /// Return a blit image pair from the given guest blit parameters
    [[nodiscard]] std::optional<BlitImages> GetBlitImages(
        const Tegra::Engines::Fermi2D::Surface& dst, const Tegra::Engines::Fermi2D::Surface& src,
        const Tegra::Engines::Fermi2D::Config& copy);

    /// Find or create a sampler from a guest descriptor sampler
    [[nodiscard]] SamplerId FindSampler(const TSCEntry& config, bool compute);

    /// Find or create an image view for the given color buffer index
    [[nodiscard]] ImageViewId FindColorBuffer(size_t index);

    /// Find or create an image view for the depth buffer
    [[nodiscard]] ImageViewId FindDepthBuffer();

    /// True when the current draw state can write the depth or stencil buffer
    [[nodiscard]] bool WritesDepthStencil() const;

    /// Find or create a view for a render target with the given image parameters
    [[nodiscard]] ImageViewId FindRenderTargetView(const ImageInfo& info, GPUVAddr gpu_addr);

    /// Iterates over all the images in a region calling func
    template <typename Func>
    void ForEachImageInRegion(DAddr cpu_addr, size_t size, Func&& func);

    template <typename Func>
    void ForEachImageInRegionGPU(size_t as_id, GPUVAddr gpu_addr, size_t size, Func&& func);

    template <typename Func>
    void ForEachSparseImageInRegion(size_t as_id, GPUVAddr gpu_addr, size_t size, Func&& func);

    /// Iterates over all the images in a region calling func
    template <typename Func>
    void ForEachSparseSegment(ImageBase& image, Func&& func);

    /// Find or create an image view in the given image with the passed parameters
    [[nodiscard]] ImageViewId FindOrEmplaceImageView(ImageId image_id, const ImageViewInfo& info);

    /// Register image in the page table
    void RegisterImage(ImageId image);

    /// Unregister image from the page table
    void UnregisterImage(ImageId image);

    /// Logs where UnregisterImage's image was registered when one of its pages is missing.
    void ReportMissingImagePage(ImageId image_id, const Image& image, u64 page);

    /// Track CPU reads and writes for image
    void TrackImage(ImageBase& image, ImageId image_id);

    /// Stop tracking CPU reads and writes for image
    void UntrackImage(ImageBase& image, ImageId image_id);

    /// Delete image from the cache
    void DeleteImage(ImageId image, bool immediate_delete = false);

    /// Remove image views references from the cache
    void RemoveImageViewReferences(std::span<const ImageViewId> removed_views);

    /// Per image view, the (channel, descriptor) entries of the channels' image_views maps that
    /// point to it. Deleting an image erased them by scanning every map (title 1: ~5,000 entries,
    /// 50-130 us for each deleted image, dozens a frame while the collector runs).
    std::unordered_map<ImageViewId, boost::container::small_vector<std::pair<size_t, TICEntry>, 2>>
        image_view_descriptors;

    /// Remove framebuffers using the given image views from the cache
    void RemoveFramebuffers(std::span<const ImageViewId> removed_views);

    /// Mark an image as modified from the GPU
    void MarkModification(ImageBase& image) noexcept;

    /// Synchronize image aliases, copying data if needed
    void SynchronizeAliases(ImageId image_id);

    /// Prepare an image view to be used
    void PrepareImageView(ImageViewId image_view_id, bool is_modification, bool invalidate);

    /// Execute copies from one image to the other, even if they are incompatible
    void CopyImage(ImageId dst_id, ImageId src_id, std::vector<ImageCopy> copies);

    /// Bind an image view as render target, downloading resources preemtively if needed
    void BindRenderTarget(ImageViewId* old_id, ImageViewId new_id);

    /// Create a render target from a given image and image view parameters
    [[nodiscard]] std::pair<FramebufferId, ImageViewId> RenderTargetFromImage(
        ImageId, const ImageViewInfo& view_info);

    /// Returns true if the current clear parameters clear the whole image of a given image view
    [[nodiscard]] bool IsFullClear(ImageViewId id);
    /// DUFOLIUM_TEST_CLEAR_WRITES_TARGET: whether the clear being prepared
    /// writes colour target `index` / the depth target in full, and whether it may drop the
    /// target's upload (with the drops of unwritten targets counted every 600 frames).
    [[nodiscard]] bool ClearWritesColor(size_t index) const;
    [[nodiscard]] bool ClearWritesDepth(ImageViewId id) const;
    [[nodiscard]] bool ClearInvalidates(ImageViewId id, bool clear_writes);
    u64 tc_clear_unwritten_dropped{};
    u64 tc_clear_unwritten_pending{};
    u64 tc_clear_unwritten_kept{};

    /// Returns true if the current clear's render area and scissor cover a width x height image
    [[nodiscard]] bool ClearCovers(u32 width, u32 height) const;

    [[nodiscard]] std::pair<u32, u32> PrepareDmaImage(ImageId dst_id, GPUVAddr base_addr,
                                                      bool mark_as_modified);

    bool ImageCanRescale(ImageBase& image);
    void InvalidateScale(Image& image);
    bool ScaleUp(Image& image);
    bool ScaleDown(Image& image);
    u64 GetScaledImageSizeBytes(const ImageBase& image) const;

    /// The device memory an image counts for in total_used_memory between two driver readings:
    /// none for an unbacked image (too large to back, or over unwritten sparse blocks), what is
    /// bound to its layers for a SparseLayers one.
    u64 ImageMemoryBytes(const Image& image) const;

    void QueueAsyncDecode(Image& image, ImageId image_id);
    void TickAsyncDecode();

    void QueueAsyncUnswizzle(Image& image, ImageId image_id);
    void TickAsyncUnswizzle();

    Runtime& runtime;

    Tegra::MaxwellDeviceMemoryManager& device_memory;
    std::deque<TextureCacheGPUMap> gpu_page_table_storage;

    RenderTargets render_targets;
    u64 render_targets_serial = 0;
    u32 rt_active_mask = 0;
    std::array<ImageId, 8> rt_image_id{};
    ImageId rt_depth_image_id{};
    u64 texture_bindings_serial = 0;
    u64 last_feedback_loop_serial = 0;
    u64 last_feedback_texture_serial = 0;
    bool last_feedback_loop_result = false;
    bool feedback_depth_dirty = true;
    FramebufferId last_framebuffer_id{};
    u64 last_framebuffer_serial = 0;

    ::Common::unordered_map<RenderTargets, FramebufferId> framebuffers;
    ::Common::unordered_map<u64, std::vector<ImageMapId>, Common::IdentityHash<u64>> page_table;
    ::Common::unordered_map<ImageId, boost::container::small_vector<ImageViewId, 16>> sparse_views;

    DAddr virtual_invalid_space{};

    /// Applies DUFOLIUM_TC_EXPECTED_MIB / DUFOLIUM_TC_CRITICAL_MIB and logs the thresholds.
    void ApplyThresholdOverrides(bool log = true);

    /// A GPU-written image dropped without being written back leaves its
    /// guest memory stale (the GPU's data is gone). Its whole pages are marked here and kept
    /// tracked, so CPU writes, unmaps and write-backs clear them. An image made entirely on marked
    /// pages starts without an upload: the upload would only copy stale bytes the GPU overwrites.
    /// Switch 2 titles only: the buffer cache feeds Nx2MayBeGpuWritten for them alone.
    void MarkStale(const ImageBase& image);
    /// DUFOLIUM_VDEC_TRACE (log only): names an image of 1 MiB or more by its device range.
    void VideoTraceImage(const char* what, const ImageBase& image, const char* detail);
    void ClearStale(DAddr addr, size_t size);
    void ClearStaleImage(const ImageBase& image);
    /// Clears every device range [gpu_addr, gpu_addr + size) maps to.
    void ClearStaleGpu(GPUVAddr gpu_addr, size_t size);
    StalePages stale_pages;
    u64 tc_stale_skips{};        ///< Uploads skipped (last 600 frames)
    u64 tc_stale_skip_bytes{};
    u64 tc_stale_gpu_written{};  ///< Stale but buffer-written pages: uploaded after all
    /// Images made over a dropped GPU-written image uploaded from guest memory on the park path,
    /// and those whose range isn't fully mapped (read as zeros).
    u64 tc_keep_uploaded{};
    u64 tc_keep_cleared{};
    /// Undownloadable GPU-written images read since their last write: dropped, and kept by
    /// DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN (last 600 frames); live bytes' peak over the logs.
    u64 tc_dropped_read{};
    u64 tc_dropped_read_bytes{};
    u64 tc_dropped_read_logged{};
    u64 tc_kept_read{};
    u64 tc_kept_read_bytes{};
    u64 tc_read_live_peak_bytes{};
    /// DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN_MIB=<n> (default: by device, 512-1024 MiB): the cap
    /// on what the switch keeps; images released over it (last 600 frames), the image the collector was last
    /// allowed to drop, and drops it did not allow (must be 0 with the switch on).
    [[nodiscard]] static bool KeepReadGpuWritten();
    [[nodiscard]] u64 KeepReadCapBytes() const;
    [[nodiscard]] bool IsKeptRead(const Image& image) const;
    void EnforceKeepReadCap();
    u64 tc_capped_read{};
    u64 tc_capped_read_bytes{};
    u64 tc_dropped_read_unallowed{};
    u64 tc_dropped_read_unallowed_total{};
    ImageId keep_read_released{};
    /// DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN=2: only images at an (address, shape) key seen sampled
    /// while its contents were lost are kept. Learned keys (at most 1024), lost-contents reads
    /// (last 600 frames, once per image) and keys refused for the size limit.
    [[nodiscard]] static u32 KeepReadMode();
    [[nodiscard]] static bool KeepReadLostTracking();
    [[nodiscard]] static u64 KeepReadKey(const ImageBase& image) noexcept;
    void NoteLostSample(ImageBase& image);
    std::unordered_set<u64> keep_read_learned;
    u64 tc_lost_sampled{};
    u64 tc_lost_sampled_total{};
    u64 tc_learn_refused{};
    /// The last 256 read GPU-written images dropped without a download (address range and
    /// key), so a lost-contents read on the image made over one can name the dropped image's
    /// key: the shapes often differ, and the dropped image's key is the one =2 has to keep.
    /// Every GPU-written image dropped without a download is recorded, read since its last GPU
    /// write or not (the last 1024), with its drop reason and when.
    struct KeepReadDrop {
        GPUVAddr begin{};
        GPUVAddr end{};
        u64 key{};
        u64 sequence{}; ///< drops recorded before it, plus one (newest wins)
        u8 reason{};    ///< 0 bad overlap, 1 trimmed levels, 2 msaa, 3 unbacked, 4 other
        bool read{};    ///< read since its last GPU write when dropped
        u64 frame{};    ///< frame_tick at the drop
        u32 width{}, height{}, format{}; ///< the dropped image, for the lost-read line
        u64 bytes{};
        bool shared_kept{}; ///< a shared-page write mark was left out since its last draw
    };
    /// DUFOLIUM_TEST_PARK_PACK=1: a parked copy in memory is packed (LZ4) on a worker thread and
    /// unpacked when it is put back. Only the worker changes `raw`/`packed`, under `mutex`; the
    /// cache reads them under `mutex`. `raw` holds the copy until the packed form replaces it.
    struct ParkPack {
        std::mutex mutex;
        std::vector<u8> raw;
        std::vector<u8> packed;
        bool done{}; ///< `packed` holds the copy, `raw` is freed
        bool zstd{}; ///< `packed` is a Zstandard frame (DUFOLIUM_TEST_PARK_PACK_ZSTD), else LZ4
    };
    struct ParkPackStats {
        std::atomic<u64> packed{};      ///< copies whose packed form replaced the raw bytes
        std::atomic<u64> kept_raw{};    ///< packed form not 1/8 smaller: raw bytes kept
        std::atomic<u64> in_bytes{};    ///< raw bytes of the copies packed (both kinds)
        std::atomic<u64> out_bytes{};   ///< packed bytes kept (replaced copies only)
        std::atomic<u64> saved_bytes{}; ///< raw minus packed of the replaced copies
        std::atomic<u64> pack_us{};
        std::atomic<u64> pack_us_max{};
        std::atomic<u64> skipped{};     ///< freed before the worker got to them
        std::atomic<u64> zstd{};        ///< of `packed`, packed as Zstandard frames
    };
    [[nodiscard]] static bool ParkPackOn();
    [[nodiscard]] static int ParkPackZstdLevel();
    std::shared_ptr<ParkPackStats> park_pack_stats;
    std::unique_ptr<Common::ThreadWorker> park_pack_worker;
    u64 park_unpacked{};
    u64 park_unpack_us{};
    u64 park_unpack_us_max{};
    u64 park_unpack_failed{};
    std::vector<u8> park_unpack_scratch; ///< cached heap the unpack writes before the copy out
    /// DUFOLIUM_TEST_PARK_BAD_OVERLAP: bytes of dropped bad-overlap GPU-written images, oldest
    /// first, put back into a re-made image when a new image is made over their range.
    struct ParkedImage {
        ImageInfo info;
        GPUVAddr gpu_addr{};
        DAddr cpu_addr{};
        u64 guest_size{};
        u64 modification_tick{};
        u64 gpu_write_frame{};
        bool read{};
        bool dead{}; ///< guest bytes of its range changed since (or it went over the cap)
        bool busy{}; ///< put back for the join running now (PARK_RELEASE)
        bool guest_touched{}; ///< something wrote guest bytes of its range since (a download)
        bool baked{}; ///< read, and not GPU-written in the 600 frames before it was parked
        std::vector<u8> bytes;      ///< empty while the copy is pending or packed
        u64 size{};                 ///< bytes of the copy
        /// DUFOLIUM_TEST_PARK_DEFER_WAIT: the GPU copy is recorded but not waited for; `bytes`
        /// is sized and filled from `pending_map` once `pending_tick` is free (or on a wait).
        bool pending{};
        u64 pending_tick{};
        u64 pending_frame{};
        AsyncBuffer pending_map{};
        /// DUFOLIUM_TEST_PARK_PACK: the copy, moved out of `bytes`, packed on a worker thread.
        std::shared_ptr<ParkPack> pack;
    };
    void FreeParked(ParkedImage& entry) {
        if (entry.pending) {
            // The staging pool has no lock and this can run on a CPU thread (memory writes,
            // unmaps): hand the buffer to the GPU thread, which frees it at its next TickFrame.
            park_maps_to_free.push_back(std::move(entry.pending_map));
            entry.pending_map = {};
            entry.pending = false;
            park_pending_bytes -= (std::min)(park_pending_bytes, entry.size);
            --park_pending_count;
            ++park_defer_discarded;
        }
        entry.bytes = std::vector<u8>{}; // frees the copy (= {} keeps its capacity)
        entry.pack.reset(); // the worker frees it if it still holds it
    }
    [[nodiscard]] bool LoadParked(const ParkedImage& entry, std::span<u8> out);
    /// Moves an in-memory parked copy to the pack worker (no-op when off).
    void PackParked(ParkedImage& entry);
    /// DUFOLIUM_TEST_PARK_DEFER_WAIT=1 (64 MiB of copies in flight) or =<MiB>; 0 = off.
    [[nodiscard]] static u64 ParkDeferBytes();
    /// Moves a pending parked copy into its bytes. With `wait`, waits for
    /// the GPU when its tick is not free yet; without, leaves it pending. True when done.
    bool CompleteParkCopy(ParkedImage& entry, bool wait);
    /// Completes every pending parked copy whose GPU tick is free (all of them with `wait`).
    void CompleteParkCopies(bool wait);
    /// Pending maps of entries freed off the GPU thread, freed on it (under `mutex` both ways).
    std::vector<AsyncBuffer> park_maps_to_free;
    u64 park_pending_count{};
    u64 park_pending_bytes{};
    u64 park_defer_queued{};
    u64 park_defer_completed{};
    u64 park_defer_forced_restore{};
    u64 park_defer_forced_cap{};
    u64 park_defer_discarded{};
    u64 park_defer_longest_frames{};
    u64 park_defer_wait_us{};
    [[nodiscard]] static int ParkMode();
    [[nodiscard]] static u64 ParkCapBytes();
    [[nodiscard]] static u64 ParkFrameCapBytes();
    [[nodiscard]] static u64 ParkKeepBytes();
    [[nodiscard]] static bool ParkRelease();
    u64 tc_undefined_filled{};
    u64 depth_square_resolved{};
    u64 depth_square_refused{};
    u64 tc_bad_overlap_set{};
    u64 tc_bad_overlap_set_depth{};
    u64 depth_layers_absorbed{};
    u64 tc_undefined_not_filled{};
    void ReleasePutBack();
    u32 park_busy{};
    u64 park_released{};
    u64 park_consumed{};
    u64 park_pair_alias{};
    u64 park_pair_bad{};
    u64 park_pair_none{};
    void EnforceParkKeepCap();
    u64 park_keep_checked{};
    u64 park_kept{};
    u64 park_kept_bytes{};
    u64 park_keep_live{};
    u64 park_keep_live_bytes{};
    u64 park_keep_released{};
    u64 park_again{};
    [[nodiscard]] bool IsParkable(const ImageBase& image) const;
    void ParkImage(Image& image);
    void RestoreParkedOver(const ImageInfo& new_info, GPUVAddr gpu_addr, DAddr cpu_addr,
                           size_t size);
    [[nodiscard]] static bool ParkReadersOnly();
    /// DUFOLIUM_TEST_TC_KEEP_SAMPLED_FRAMES / DUFOLIUM_TEST_TC_HOLDS_OUTSIDE (collector tests).
    [[nodiscard]] static u64 KeepSampledFrames();
    [[nodiscard]] static u64 KeepSampledMaxSeconds();
    [[nodiscard]] static bool HoldsOutside();
    [[nodiscard]] u64 ExpectedLine() const {
        return HoldsOutside() ? (std::min)(expected_memory + keep_read_held_bytes +
                                               park_keep_live_bytes,
                                           (std::max)(critical_memory, expected_memory))
                              : expected_memory;
    }
    u64 keep_read_held_bytes{}; ///< kept-read images live, as of EnforceKeepReadCap
    /// DUFOLIUM_TEST_SAMPLE_WATCH=1 (log only): the largest textures sampled each 600 frames,
    /// and every delete or guest upload of one of them.
    [[nodiscard]] static bool SampleWatch();
    /// DUFOLIUM_TEST_BACKING_CHECK=1 (log only): at each upload from guest memory, do the device
    /// pages read still point at the memory the game maps at that CPU address? Must be 0.
    [[nodiscard]] static bool BackingCheck();
    u64 backing_checked{};
    u64 backing_stale_uploads{};
    u64 backing_stale_pages{};
    u32 backing_logged{};
    /// DUFOLIUM_TEST_SHARED_PAGE_KEEP=1 (a test): a page-granular write that reaches a GPU-written
    /// image only in 4 KiB pages it shares with other data at its ends does not mark it.
    [[nodiscard]] static bool SharedPageKeep();
    u64 shared_page_kept{};
    u64 shared_page_kept_bytes{};
    u8 refresh_use{3}; ///< RefreshContents caller: 0 read, 1 GPU write, 2 made new, 3 other
    /// DUFOLIUM_TEST_TRACE_FORMAT=<pixel format number> (log only): every cache event on images
    /// of that format, in order, 20,000 lines at most. 0: off.
    [[nodiscard]] static u32 TraceFormat();
    [[nodiscard]] static bool Traced(const ImageBase& image) {
        const u32 format = TraceFormat();
        return format != 0 && static_cast<u32>(image.info.format) == format;
    }
    void Trace(const ImageBase& image, std::string_view event, std::string_view detail = {});
    u32 trace_lines{};
    /// DUFOLIUM_GPU_WRITE_LOST_LOG: a read of an image while a bad-overlap sibling holds newer
    /// GPU-written contents that nothing carries over (must be 0).
    void CheckSiblingRead(const ImageBase& image);
    /// DUFOLIUM_TEST_SETTLED_WRITE_BACK=1 (a test): small GPU-written images not drawn for a few
    /// frames are written to guest memory once per draw, pages a later GPU write owns left alone.
    /// 0: off, ~0: every format, else one format (DUFOLIUM_TEST_SETTLED_WRITE_BACK_FORMAT).
    static u32 SettledWriteBack();
    void SettledWriteBackTick();
    /// DUFOLIUM_TEST_SETTLED_WRITE_BACK_COUNT=1 (log only): what the write-back would take.
    static bool SettledCount();
    /// DUFOLIUM_TEST_SETTLED_WRITE_BACK_LOG=1 (or the lost-contents log): the write-back lines.
    static bool SettledLog();
    u64 settle_failed{};
    void QueueSettle(ImageId image_id) noexcept;
    std::deque<u32> settle_queue;
    /// Copies recorded and not yet landed. Members: they hold staging buffers of this runtime.
    struct SettleFlying {
        ImageId image_id;
        GPUVAddr gpu_addr;
        u64 created_frame;
        u64 gpu_write_frame;
        u64 frame;
        u64 tick;
        u64 bytes;
        AsyncBuffer map;
        boost::container::small_vector<BufferImageCopy, 16> copies;
        u64 guest_hash{}; ///< The guest bytes under the image as this cache last left them
        DAddr cpu_addr{};
        u64 guest_bytes{};
        bool foreign{}; ///< Something other than this cache changed the bytes: do not land
    };
    /// A download of this cache writes guest memory in [addr, addr + size): the copies in flight
    /// over those bytes are checked before it (a change by anyone else drops them) and take the
    /// new bytes after it.
    void SettleOwnWrite(DAddr addr, u64 size, bool before);
    u64 SettleRangeHash(DAddr addr, u64 size);
    /// CPU writes a guest core has collected and no cache has been told of yet.
    using SettlePendingWrites = std::function<void(const std::function<void(DAddr, size_t)>&)>;
    SettlePendingWrites settle_pending_source;
    std::vector<std::pair<DAddr, u64>> settle_pending;
    bool SettlePendingOverlaps(DAddr addr, u64 size) const;
    const SettleFlying* settle_landing{};
    u64 settle_own_changes{};
    std::deque<SettleFlying> settle_flying;
    u64 settle_flying_bytes{};
    u64 settle_drop_clean{};
    u64 settle_marks_after{};
    /// Log only: a CPU write mark that came within 2 frames after a landing, followed for 60
    /// frames to tell a refill of the memory from a guest store the landing went over.
    struct SettleHit {
        u32 index;
        u32 serial;
        u32 upload_count;
        u64 created_frame;
        u64 mark_frame;
        u64 gpu_write_frame;
    };
    std::vector<SettleHit> settle_hits;
    u32 settle_hit_lines{};
    u32 settle_hit_serial{};
    /// Log only: image slot -> {frame made, hash of its guest bytes right after its landing}.
    std::unordered_map<u32, std::array<u64, 2>> settle_landed_hash;
    u64 SettleGuestHash(const ImageBase& image);
    void NoteSettleHit(ImageId image_id, const ImageBase& image, DAddr addr, size_t size,
                       const char* origin);
    void FollowSettleHits();
    /// DUFOLIUM_TEST_ALIAS_SAFE_COPY=1 (a test): the alias sync leaves out CPU-marked sources.
    static bool AliasSafeCopy();
    /// DUFOLIUM_GPU_WRITE_LOST_LOG: an alias sync copy from a source a CPU write has marked.
    void NoteAliasCopy(const ImageBase& image, const ImageBase& source, bool left_out);
    /// DUFOLIUM_TEST_MARK_CONTENT_FORMAT=<format> (log only): what the bytes of a CPU write over
    /// a once GPU-drawn image of that format are.
    static u32 MarkContentFormat();
    void MarkContent(ImageId image_id, DAddr write_addr, size_t write_size, const char* origin);
    /// DUFOLIUM_GPU_WRITE_LOST_LOG: once GPU-drawn images that are read while holding guest bytes.
    void GaugeGuestBytes(ImageId image_id, bool tick);
    struct GaugeDeleted {
        const char* reason;
        const char* pass;
        u64 gpu_write_frame;
        u64 frame;
        bool downloaded;
    };
    std::map<std::array<u64, 4>, GaugeDeleted> gauge_deleted;
    struct DroppedRecord {
        DAddr cpu_addr;
        u64 size;
        u64 frame;
        u64 written_before;
        GPUVAddr gpu_addr;
        u32 format, width, height;
        const char* pass;
        const char* reason;
        bool read_since;
    };
    std::vector<DroppedRecord> dropped_ring;
    u64 dropped_ring_count{};
    GPUVAddr last_download_addr{};
    u64 last_download_frame{};
    const char* last_evict_pass = "";
    /// DUFOLIUM_TEST_VERIFY_UPLOADS=1 (log only): re-hashes the guest bytes of clean images that
    /// are read, about 8 MiB a frame, and counts those that changed with no CPU write mark.
    static bool VerifyUploads();
    /// DUFOLIUM_TEST_TEXTURE_DUP_CENSUS=1 (log only): how many live guest-filled images hold the
    /// same guest bytes and shape as another live one (what sharing by content could save).
    static bool DupCensus();
    void DupCensusAdd(ImageBase& image, std::span<const u8> guest_bytes);
    void DupCensusDrop(ImageBase& image);
    void DupCensusLog();
    /// DUFOLIUM_TEST_IMAGE_SHARE_CONTENT=1 (a test, restart): a block-compressed image whose guest
    /// bytes and shape equal a live clean image's at another address uses that image's VkImage
    /// instead of uploading into its own; any write into a shared image first gives the writer
    /// an image of its own (copy on write).
    static bool ShareContent();
    /// At an upload: attaches `image` to a group with the same bytes (true: nothing to upload)
    /// or makes it a new group's owner (false).
    bool ShareTryAttach(Image& image, ImageId image_id);
    /// Before a write into a shared image: it leaves its group with a VkImage of its own,
    /// holding the shared contents when `keep_contents`.
    void ShareRelease(Image& image, bool keep_contents, bool upload);
    /// At deletion: an owner hands its VkImage to a borrower; a borrower leaves the group.
    void ShareForget(Image& image);
    void ShareSetRole(Image& image, u8 role);
    void ShareLog();
    struct ShareGroup {
        ImageId owner{};
        std::vector<ImageId> borrowers;
    };
    std::unordered_map<u64, ShareGroup> share_groups;
    struct ShareStats {
        u64 hashed{}, hashed_bytes{}, hash_ns{}, attached{}, no_match{}, mismatch{},
            owner_dirty{}, released_upload{}, released_write{}, copied_bytes{}, handed{},
            detach_failed{}, in_use{}, stand_in{};
        std::chrono::steady_clock::time_point next_log{};
    } share_stats;
    std::vector<u8> share_scratch;
    std::vector<u8> share_scratch_owner;
    void VerifyTick();
    /// DUFOLIUM_TEST_DOWNLOAD_OWNED_PAGES=1 (a test): each device page remembers the frame of the
    /// last GPU write by any image; a download leaves alone the pages a later write owns.
    static bool OwnedPages();
    void StampOwnedPages(const ImageBase& image);
    template <typename Func>
    void SwizzleOwnedPages(const ImageBase& image, Func&& swizzle) {
        const bool flying = !settle_flying.empty();
        if (flying) [[unlikely]] {
            SettleOwnWrite(image.cpu_addr, image.guest_size_bytes, true);
        }
        if (!OwnedPages()) {
            swizzle();
        } else {
            OwnedPagesSave(image);
            swizzle();
            OwnedPagesPutBack(image);
        }
        if (flying) [[unlikely]] {
            SettleOwnWrite(image.cpu_addr, image.guest_size_bytes, false);
        }
    }
    void OwnedPagesSave(const ImageBase& image);
    void OwnedPagesPutBack(const ImageBase& image);
    std::vector<std::pair<u64, u64>> owned_runs;
    std::vector<u8> owned_saved;
    u64 owned_run_pages{};
    bool owned_unchecked{};
    std::unordered_map<u64, std::unique_ptr<std::array<u32, 1024>>> page_stamps;
    /// Tags this thread's unmarked guest writes with the image they come from.
    static Common::Nx2OurWrites::Tag WriterTag(const char* kind, const ImageBase& image,
                                               const char* pass = "");
    std::deque<u32> verify_queue;
    u64 verify_next_serial{};
    /// DUFOLIUM_GPU_WRITE_LOST_LOG: 0 = read of a once GPU-drawn image that has held guest bytes
    /// for 60 frames; 1 = a collector download written over a newer GPU-written image's bytes.
    void NoteStale(u32 kind, const ImageBase& image, const ImageBase* other);
    /// DUFOLIUM_GPU_WRITE_LOST_LOG counts, DUFOLIUM_TEST_RESYNC_AFTER_UPLOAD=1 copies back: an image
    /// just uploaded from guest memory whose aliases still hold GPU-written contents.
    void ResyncAfterUpload(ImageId image_id);
    static bool ResyncUpload();
    const char* write_origin{"unnamed caller"};
    const char* gpu_write_origin{"copy, storage image or other"};
    /// DUFOLIUM_GPU_WRITE_LOST_LOG=1, read once.
    [[nodiscard]] static bool LostLog();
    /// DUFOLIUM_TEST_JOIN_SAFE_COPY (default on; =0 turns it off): a join does not copy from a GPU-written image
    /// that a CPU write has marked since (its guest bytes are newer), as alias copies already
    /// do not.
    [[nodiscard]] static bool JoinSafeCopy();
    /// The smallest image the eviction log lines cover: 2 MiB, or 64 KiB for GPU-written images
    /// with DUFOLIUM_TEST_SMALL_IMAGE_LOG=1.
    [[nodiscard]] static u64 EvictLogFloor(const ImageBase& image);
    u64 join_safe_left_out{};
    u64 inherited_partial_hits{};
    /// DUFOLIUM_TEST_MAP_CHURN=1 (log only): unmap and CPU-write calls and the images they mark.
    [[nodiscard]] static bool MapChurn();
    void SampleWatchTick();
    [[nodiscard]] std::string WatchDescribe(const ImageBase& image) const;
    std::vector<u32> sample_watch_ids;
    std::unordered_map<u64, u64> sample_watch_keys; ///< gpu_addr -> shape key, last window's set
    u32 sample_watch_logged{};
    u64 sample_watch_frames{};
    struct MapChurnCounts {
        u64 calls{};
        u64 bytes{};
        u64 images_gpu{};
        u64 images_other{};
    };
    std::array<MapChurnCounts, 3> map_churn{}; ///< UnmapGPUMemory, UnmapMemory, WriteMemory
    /// DMA copies to or from an image range: no image there, image not GPU-written (the copy goes
    /// through guest memory), 3D or no base (same), done on the host image.
    std::array<u64, 8> dma_counts{};
    /// DUFOLIUM_TEST_EVICT_LOG=1: evictions of large images still in use, and what an image
    /// made over one starts with.
    [[nodiscard]] static bool EvictLog();
    struct RecentEvict {
        DAddr begin{};
        DAddr end{};
        u64 frame{};
    };
    std::array<RecentEvict, 256> recent_evicts{};
    size_t recent_evicts_next{};
    u32 evict_logged{};
    u32 remake_logged{};
    u32 other_delete_logged{};
    u64 evict_log_window{};
    bool evict_pass_failed_allocation{};
    u64 tc_recent_skipped{};
    u64 keep_cap_passed{};       ///< DUFOLIUM_TEST_KEEP_SAMPLED_MAX_S: kept images let go, 10 s
    u64 keep_cap_passed_bytes{};
    u64 keep_cap_held_written{}; ///< ...still kept: GPU-written and not downloadable
    u64 keep_cap_evicted{};       ///< ...evicted only because the cap let them go, 10 s
    u64 keep_cap_evicted_bytes{};
    bool keep_cap_last{};         ///< the last CanEvict passed an image through the cap
    u64 tc_recent_emergency{};
    std::chrono::steady_clock::time_point tc_recent_log_time{};
    /// What happened to parked images, newest last (printed at a lost-contents read).
    struct ParkEvent {
        DAddr begin{};
        DAddr end{};
        u64 frame{};
        u8 kind{}; ///< index into ParkEventNames
    };
    static constexpr std::array<const char*, 9> ParkEventNames{
        "parked", "put back", "left parked (guest bytes uploaded)", "voided by a CPU write",
        "dropped at the cap", "let go over the keep cap", "dropped unparked", "unmapped",
        "written to guest memory"};
    [[nodiscard]] static bool ParkWriteBack();
    u64 park_written_back{};
    u64 park_written_back_bytes{};
    u64 park_write_back_refused{};
    std::vector<u8> park_scratch;
    void NotePark(u8 kind, DAddr begin, u64 size) {
        park_events[park_events_next] = ParkEvent{begin, begin + size, frame_tick, kind};
        park_events_next = (park_events_next + 1) % park_events.size();
    }
    std::array<ParkEvent, 2048> park_events{};
    size_t park_events_next{};
    bool park_upload_guest{}; ///< the image being made uploads guest bytes though all stale
    u64 park_left_parked{};
    u64 park_cap_dropped_read{};
    void InvalidateParked(DAddr cpu_addr, size_t size, u8 kind);
    std::deque<ParkedImage> parked_images;
    u64 parked_bytes{};
    bool park_restoring{};
    bool park_own_clear{};
    ImageId park_skip{}; ///< dropped in a failed-allocation pass: not parked
    u64 park_frame{};
    u64 park_frame_bytes{};
    u64 park_parked{};
    u64 park_parked_bytes{};
    u64 park_restored{};
    u64 park_restore_failed{};
    u64 park_cap_dropped{};
    u64 park_invalidated{};
    u64 park_deferred{};
    u64 park_not_parked{};
    u64 park_total_parked{};
    u64 park_total_restored{};
    [[nodiscard]] static bool KeepReadLearnDropped();
    [[nodiscard]] static bool KeepReadUnread();
    std::array<KeepReadDrop, 1024> keep_read_drops{};
    size_t keep_read_drops_next{};
    u64 keep_read_drop_sequence{};
    /// Lost-contents reads (last 600 frames) by the newest recorded drop they overlap: read since
    /// written or not, and its reason (as KeepReadDrop::reason).
    u64 tc_lost_by_read_drop{};
    u64 tc_lost_by_unread_drop{};
    std::array<u64, 5> tc_lost_by_reason{};
    /// DUFOLIUM_TEST_KEEP_READ_UNREAD: images at learned keys kept though not read since their
    /// last GPU write (last 600 frames, per refusal).
    u64 tc_kept_unread{};
    /// Lost-contents reads (last 600 frames) whose image overlaps a recorded drop at the same
    /// key, overlaps drops only at other keys, or overlaps no recorded drop; keys learned from
    /// drop records (DUFOLIUM_TEST_KEEP_READ_LEARN_DROPPED=1).
    u64 tc_lost_same_key{};
    u64 tc_lost_other_key{};
    u64 tc_lost_no_record{};
    u64 tc_learned_from_drop{};
    /// DUF-157 B: GPU-written images dropped without a download, by reason (last 600 frames).
    u64 tc_dropped_bad_overlap{};
    u64 tc_dropped_trimmed{};
    u64 tc_dropped_msaa{};
    u64 tc_dropped_unbacked{};
    u64 tc_dropped_other{};
    u32 tc_dropped_logged{};
    /// DUFOLIUM_FREE_SUPERSEDED=1: images a newer image overlaps, checked at each frame's end
    /// (index -> frame they were last queued), and what the check freed (10 s line).
    std::unordered_map<u32, u64> supersede_candidates;
    u64 superseded_freed{};
    u64 superseded_freed_bytes{};
    u64 superseded_partial{};
    u64 superseded_partial_bytes{};
    u64 superseded_used_since{};
    u64 superseded_idle_frames{};
    /// DUFOLIUM_FREE_SUPERSEDED_AT_CREATE: images freed in JoinImages under a whole clear.
    u64 superseded_at_create{};
    u64 superseded_at_create_bytes{};
    u64 superseded_partial_idle_frames{};
    std::chrono::steady_clock::time_point superseded_log_time{};
    /// DUFOLIUM_TEST_SCRATCH_KEEP_MIB use counter (10 s line): frees, bytes, frees the 64 MiB
    /// rule would have kept.
    u64 scratch_keep_frees{};
    u64 scratch_keep_freed_bytes{};
    u64 scratch_keep_extra_frees{};
    std::chrono::steady_clock::time_point scratch_keep_log_time{};
    /// DUFOLIUM_IMAGE_THRESHOLDS=1 use counter (10 s line): budget checks, checks where the image
    /// line differs from the budget line, the last budget line, and collector passes by mode.
    u64 image_thresholds_checks{};
    u64 image_thresholds_changed{};
    u64 image_thresholds_budget_line{};
    u64 image_thresholds_aggressive{};
    u64 image_thresholds_high{};
    std::chrono::steady_clock::time_point image_thresholds_log_time{};
    /// DUFOLIUM_DOWNLOAD_CAP_MIB: GPU-written bytes the collector downloaded in frame_tick, and
    /// downloads put off to a later frame by the cap (10 s line).
    u64 download_cap_frame{~0ULL};
    u64 download_cap_bytes{};
    u64 download_cap_deferred{};
    u64 download_cap_deferred_bytes{};
    std::chrono::steady_clock::time_point download_cap_log_time{};
    /// DUFOLIUM_TEST_ROOM_DOWNLOAD_RESIDENT: the image the last allowed check let through, bytes
    /// written back in room_resident_frame, and the 10 s counters.
    ImageId room_resident_pending{};
    u64 room_resident_frame{~0ULL};
    u64 room_resident_frame_bytes{};
    u64 room_resident_images{};
    u64 room_resident_device_bytes{};
    u64 room_resident_guest_bytes{};
    u64 room_resident_not_resident{};
    u64 room_resident_checks{};
    u64 room_resident_deferred{};
    u64 room_resident_too_large{};
    u64 room_resident_load_images{};
    /// DUFOLIUM_TEST_PLAIN_ARRAY_LAYER_UPLOADS: written-layer uploads of plain arrays (10 s line).
    void NotePlainLayerUpload(const Image& image, size_t layers);
    u64 plain_layer_uploads{};
    u64 plain_layer_bytes{};
    u64 plain_layer_whole_bytes{};
    std::chrono::steady_clock::time_point plain_layer_log_time{};
    u64 small_chunk_uploads{};
    u64 small_chunk_whole_bytes{};
    u64 small_chunk_largest_piece{};
    u64 small_chunk_skipped{};
    std::chrono::steady_clock::time_point small_chunk_log_time{};
    bool room_resident_pending_load{};
    std::chrono::steady_clock::duration room_resident_time{};
    std::chrono::steady_clock::time_point room_resident_log_time{};
    std::vector<unsigned char> resident_pages;
    /// Frees images whose whole guest range newer GPU writes now hold (DUFOLIUM_FREE_SUPERSEDED).
    void FreeSupersededImages();
    /// Logs a texture over OversizeSide; with DUFOLIUM_OVERSIZE_ALIAS, returns a view of a
    /// smaller depth image at its address (null otherwise).
    ImageViewId OversizeTexture(const TICEntry& config, const ImageInfo& info, GPUVAddr gpu_addr);
    u64 oversize_aliases{};

    /// The CPU address an image at gpu_addr is keyed by: its backing, or a fixed stand-in.
    [[nodiscard]] std::optional<DAddr> ImageCpuAddress(GPUVAddr gpu_addr, size_t size) const;

    bool has_deleted_images = false;
    std::vector<ImageId>* prepare_log{}; ///< LogPrepares
    bool prepare_log_dry{};
    /// True while a clear binds its render targets (UpdateRenderTargets(true)), so JoinImages can
    /// skip the upload of a new target the clear overwrites whole.
    bool clearing_render_targets = false;
    bool is_rescaling = false;
    u64 total_used_memory = 0;
    u64 logged_memory_step = 0;
    /// DUF-153 D: images registered in the current 10 s window, for the burst line.
    struct BurstShape {
        u32 count{};
        u64 bytes{};
    };
    std::chrono::steady_clock::time_point burst_window{};
    u64 burst_bytes = 0;
    u64 burst_covered_bytes = 0;
    std::unordered_map<std::string, BurstShape> burst_shapes;
    /// Notes one registered image; logs the window when it made 512 MiB or more.
    void NoteBurstImage(const ImageBase& image, u64 bytes, bool covered);
    u64 minimum_memory;
    u64 expected_memory;
    u64 critical_memory;
    size_t gpu_unswizzle_maxsize = 0;
    size_t swizzle_chunk_size = 0;
    u32 swizzle_slices_per_batch = 0;

    struct BufferDownload {
        GPUVAddr address;
        size_t size;
    };

    using PendingDownload = PendingImageDownload<Image>;

    Common::SlotVector<Image> slot_images;
    Common::SlotVector<ImageMapView> slot_map_views;
    Common::SlotVector<ImageView> slot_image_views;
    Common::SlotVector<ImageAlloc> slot_image_allocs;
    Common::SlotVector<Sampler> slot_samplers;
    Common::SlotVector<Framebuffer> slot_framebuffers;
    Common::SlotVector<BufferDownload> slot_buffer_downloads;

    // TODO: This data structure is not optimal and it should be reworked

    std::vector<PendingDownload> uncommitted_downloads;
    std::deque<std::vector<PendingDownload>> committed_downloads;
    std::vector<AsyncBuffer> uncommitted_async_buffers;
    std::deque<std::vector<AsyncBuffer>> async_buffers;
    std::deque<AsyncBuffer> async_buffers_death_ring;

    struct LRUItemParams {
        using ObjectType = ImageId;
        using TickType = u64;
    };
    Common::LeastRecentlyUsedCache<LRUItemParams> lru_cache;

 #ifdef DUFOLIUM_LEGACY
    static constexpr size_t TICKS_TO_DESTROY = 6;
 #else
    static constexpr size_t TICKS_TO_DESTROY = 8;
#endif
    DelayedDestructionRing<Image, TICKS_TO_DESTROY> sentenced_images;
    /// Device memory of the images in each slot of sentenced_images (same index): deleted, but
    /// counted in the driver's usage until the ring destroys them.
    std::array<u64, TICKS_TO_DESTROY> sentenced_image_bytes{};
    size_t sentenced_image_index = 0;
    /// Deleted images on runtimes that report GPU progress (CurrentTick, IsFree): destroyed, with
    /// their device memory, as soon as the GPU is past them rather than TICKS_TO_DESTROY frames
    /// later. While the collector deletes dozens a frame, eight frames of them held 1-1.5 GB of
    /// VRAM above its threshold (title 1 on an 8 GB card: 6.6-7.0 GB in use against 5 GiB).
    struct GpuSentencedImage {
        u64 tick;
        u64 bytes;
        Image image;
    };
    std::deque<GpuSentencedImage> gpu_sentenced_images;
    u64 gpu_sentenced_bytes{};

    /// Bytes of images per device memory block, for the collector (refreshed every 60 frames).
    std::unordered_map<u64, u64> block_image_bytes;
    u64 block_image_bytes_frame{~0ULL};
    DelayedDestructionRing<ImageView, TICKS_TO_DESTROY> sentenced_image_view;
    DelayedDestructionRing<Framebuffer, TICKS_TO_DESTROY> sentenced_framebuffers;

    ::Common::unordered_map<GPUVAddr, ImageAllocId> image_allocs_table;

    Common::ScratchBuffer<u8> swizzle_data_buffer;
    struct DupGroup {
        u32 count{};
        u64 bytes{};      ///< host bytes of one copy
        u32 format{};
        u32 width{}, height{};
        GPUVAddr first_gpu_addr{}; ///< the GPU address of the group's first image
        u32 same_address{};        ///< extra copies at that same GPU address
        /// The guest bytes are one 16-byte pattern repeated (a blank or constant texture: one
        /// compressed block, or 16 bytes of texels), and its first 8 bytes.
        bool uniform{};
        u64 first_word{};
    };
    struct DupCensusState {
        std::unordered_map<u64, DupGroup> groups;
        u64 live_images{}, live_bytes{};
        u64 extra_images{}, extra_bytes{}, peak_extra_bytes{};
        /// Extra copies at their group's first GPU address (one guest texture held twice by
        /// the cache) as against at another address (the same bytes loaded twice by the game).
        u64 same_address_images{}, same_address_bytes{};
        u64 hashed{}, hashed_bytes{}, hash_ns{};
        u64 dropped_written{};
        std::chrono::steady_clock::time_point next_log{};
    } dup_census;
    Common::ScratchBuffer<u8> unswizzle_data_buffer;
    Tegra::Texture::UnswizzleWorker unswizzle_worker;

    u64 modification_tick = 0;
    u64 frame_tick = 0;

    Common::ThreadWorker texture_decode_worker{1, "TextureDecoder", {},
                                               Common::ThreadPlacement::Efficiency};
    std::vector<std::unique_ptr<AsyncDecodeContext>> async_decodes;

    std::deque<PendingUnswizzle> unswizzle_queue;
    u8 current_unswizzle_frame;

    // Join caching
    boost::container::small_vector<ImageId, 4> join_overlap_ids;
    ::Common::unordered_set<ImageId> join_overlaps_found;
    boost::container::small_vector<ImageId, 4> join_left_aliased_ids;
    boost::container::small_vector<ImageId, 4> join_right_aliased_ids;
    ::Common::unordered_set<ImageId> join_ignore_textures;
    boost::container::small_vector<ImageId, 4> join_bad_overlap_ids;
    struct JoinCopy {
        bool is_alias;
        ImageId id;
    };
    boost::container::small_vector<JoinCopy, 4> join_copies_to_do;
    ::Common::unordered_map<ImageId, size_t> join_alias_indices;
};

} // namespace VideoCommon
