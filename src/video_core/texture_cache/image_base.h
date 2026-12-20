// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <vector>
#include <boost/container/small_vector.hpp>

#include "common/common_funcs.h"
#include "common/common_types.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/image_view_info.h"
#include "video_core/texture_cache/types.h"

namespace VideoCommon {

enum class ImageFlagBits : u32 {
    AcceleratedUpload = 1 << 0, ///< Upload can be accelerated in the GPU
    Converted = 1 << 1,   ///< Guest format is not supported natively and it has to be converted
    CpuModified = 1 << 2, ///< Contents have been modified from the CPU
    GpuModified = 1 << 3, ///< Contents have been modified from the GPU
    Tracked = 1 << 4,     ///< Writes and reads are being hooked from the CPU JIT
    Strong = 1 << 5,      ///< Exists in the image table, the dimensions are can be trusted
    Registered = 1 << 6,  ///< True when the image is registered
    Picked = 1 << 7,      ///< Temporary flag to mark the image as picked
    Remapped = 1 << 8,    ///< Image has been remapped.
    Sparse = 1 << 9,      ///< Image has non continuous submemory.

    // Garbage Collection Flags
    BadOverlap = 1 << 10, ///< This image overlaps other but doesn't fit, has higher
                          ///< garbage collection priority
    Alias = 1 << 11,      ///< This image has aliases and has priority on garbage
                          ///< collection
    CostlyLoad = 1 << 12, ///< Protected from low-tier GC as it is costly to load back.

    // Rescaler
    Rescaled = 1 << 13,
    CheckingRescalable = 1 << 14,
    IsRescalable = 1 << 15,

    AsynchronousDecode = 1 << 16,
    IsDecoding = 1 << 17, ///< Is currently being decoded asynchronously.
    Unbacked = 1 << 18,   ///< Host image has no memory (too big to back); never upload/download.
    /// The host image keeps only mip levels >= host_level_offset (its decoded copy would not fit
    /// in VRAM); uploads skip the rest, downloads are never done.
    TrimmedLevels = 1 << 19,
    ZeroFilled = 1 << 20, ///< Cleared to zero blocks before its first asynchronous decode.
    /// Over Switch 2 sparse blocks nobody wrote: all zeros, so the host image has no memory
    /// (Unbacked) until the first write, which makes a backed image replace it.
    UnwrittenSparse = 1 << 21,
    /// A large array over Switch 2 sparse blocks: unbacked, each layer gets device memory when
    /// something is written to it (Image::BindLayers) and only those layers are uploaded.
    SparseLayers = 1 << 22,
    /// A large single image over Switch 2 sparse blocks: unbacked, each host sparse block gets
    /// device memory when the guest memory under it can hold data (Image::BindTiles), and only
    /// the parts written are uploaded.
    SparseTiles = 1 << 23,
    /// DUFOLIUM_TEST_SPARSE_UNMAP_KEEP: a SparseTiles image sharing a zeroed block whose guest
    /// tiles were unmapped. Before its next use its blocks go back to the zeroed one and the
    /// tiles mapped then are loaded again (TextureCache::RefreshUnmappedSparseTiles), instead of
    /// deleting and re-creating the image.
    SparseTilesUnmapped = 1 << 25,
};
DECLARE_ENUM_FLAG_OPERATORS(ImageFlagBits)

struct ImageViewInfo;

struct AliasedImage {
    std::vector<ImageCopy> copies;
    ImageId id;
};

struct NullImageParams {};

struct ImageBase {
    explicit ImageBase(const ImageInfo& info, GPUVAddr gpu_addr, VAddr cpu_addr);
    explicit ImageBase(const NullImageParams&);

    [[nodiscard]] std::optional<SubresourceBase> TryFindBase(GPUVAddr other_addr) const noexcept;

    [[nodiscard]] ImageViewId FindView(const ImageViewInfo& view_info) const noexcept;

    void InsertView(const ImageViewInfo& view_info, ImageViewId image_view_id);

    [[nodiscard]] bool IsSafeGpuCopy() const noexcept;

    [[nodiscard]] bool Overlaps(VAddr overlap_cpu_addr, size_t overlap_size) const noexcept {
        const VAddr overlap_end = overlap_cpu_addr + overlap_size;
        return cpu_addr < overlap_end && overlap_cpu_addr < cpu_addr_end;
    }

    [[nodiscard]] bool OverlapsGPU(GPUVAddr overlap_gpu_addr, size_t overlap_size) const noexcept {
        const VAddr overlap_end = overlap_gpu_addr + overlap_size;
        const GPUVAddr gpu_addr_end = gpu_addr + guest_size_bytes;
        return gpu_addr < overlap_end && overlap_gpu_addr < gpu_addr_end;
    }

    void CheckBadOverlapState();
    void CheckAliasState();

    bool HasScaled() const {
        return has_scaled;
    }

    ImageInfo info;

    u32 guest_size_bytes = 0;
    u32 unswizzled_size_bytes = 0;
    u32 converted_size_bytes = 0;
    u32 scale_rating = 0;
    u32 host_level_offset = 0; ///< Guest mip level held by host mip 0 (see TrimmedLevels).
    /// Large layered images uploaded by layer: one bit per layer written since the last upload
    /// while CpuModified. Empty while CpuModified means the whole image.
    std::vector<u64> dirty_layers;
    /// SparseTiles images: the guest byte ranges (offset, size) written since the last upload while
    /// CpuModified. Empty while CpuModified means all of it that can hold data.
    std::vector<std::pair<u64, u64>> dirty_ranges;
    u64 scale_tick = 0;
    bool has_scaled = false;

    /// The channel and GPU address space whose page table RegisterImage put the image in.
    size_t channel = 0;
    size_t address_space = 0;

    ImageFlagBits flags = ImageFlagBits::CpuModified;

    GPUVAddr gpu_addr = 0;
    VAddr cpu_addr = 0;
    VAddr cpu_addr_end = 0;

    /// Set through SetModificationTick.
    u64 modification_tick = 0;
    /// DUFOLIUM_PERF_SIZE_COUNTERS (log only): made or written by a copy from an image of another
    /// format (the broken-views path). Its reads check for a newer write to that source.
    bool cross_format_copy = false;
    /// At least the newest modification_tick among aliased_images (raised when an alias's tick is
    /// set or an alias is added): SynchronizeAliases has nothing to do while it is not newer.
    u64 newest_alias_tick = 0;
    /// DUFOLIUM_ASYNC_COMPUTE_SKIP: levels whose every layer a shader last wrote through a
    /// storage view, valid while modification_tick still equals storage_write_tick (any later
    /// GPU write, alias copy or upload makes them stale).
    u32 storage_written_levels = 0;
    u64 storage_write_tick = 0;
    size_t lru_index = SIZE_MAX;
    /// The texture cache's frame tick at the last GPU write (MarkModification; DUF-157).
    u64 gpu_write_frame = 0;
    /// Read (sampled, copied from: PrepareImage without a modification) since its last GPU
    /// write: its contents are in use, not a target the GPU left behind.
    bool read_since_gpu_write = false;
    /// The texture cache's frame tick when this image was made (DUFOLIUM_WATCH_PIPELINE).
    u64 created_frame = 0;
    /// The frame tick when it was made over a dropped GPU-written image and left undefined
    /// (0: never; DUF-170 B).
    u64 undefined_frame = 0;
    /// DUFOLIUM_TEST_PARK_BAD_OVERLAP: the frame it was put back from park (0: never), and
    /// whether the normal collector passes still leave it for that.
    /// DUFOLIUM_TEST_SAMPLE_WATCH: uploads from guest memory since made, reads this window.
    u32 upload_count = 0;
    u64 upload_frame = 0; ///< Frame of its last upload from guest memory
    u32 write_marks = 0; ///< CPU write marks it has taken (DUFOLIUM_TEST_VERIFY_UPLOADS)
    bool verify_queued = false;
    u64 verify_serial = 0; ///< Tells a new image in a reused slot from the one hashed before
    /// DUFOLIUM_GPU_WRITE_LOST_LOG gauge: how its last guest upload came about, and whether it
    /// was made where a GPU-drawn image of the same shape was deleted.
    const char* mark_origin = nullptr;
    u64 written_back_frame = 0; ///< DUFOLIUM_TEST_SETTLED_WRITE_BACK: frame of its last write-back
    bool settle_queued = false;
    u64 settle_since = 0; ///< Frame it was queued to settle
    u64 cpu_mark_frame = 0; ///< Frame of the last CPU write mark over its pages
    bool shared_mark_left_out = false; ///< By the shared-page keep, since its last draw
    const char* remade_reason = nullptr;
    const char* remade_pass = "";
    u64 remade_prior_write = 0;
    u64 remade_delete_frame = 0;
    u8 upload_mark_kind = 0;
    bool remade_after_draw = false;
    bool remade_downloaded = false;
    u64 stale_noted_upload = 0; ///< upload_frame the kept-guest-bytes read was counted for
    /// DUFOLIUM_GPU_WRITE_LOST_LOG: how a GPU-written image got its CPU-modified mark (0: not by
    /// a write; 1: a write only in 4 KiB pages it shares at its ends; 2: a write in pages it
    /// owns; 3: a write covering it; 4: a GPU unmap).
    u8 lost_mark_kind = 0;
    /// GpuModified only because a join copied a GPU-written image into it (not drawn into since).
    bool gpu_inherited = false;
    /// DUFOLIUM_TEST_TRACE_FORMAT: what last wrote it on the GPU (a string literal, or null).
    const char* last_gpu_write_origin = nullptr;
    u32 watch_uses = 0;
    u64 park_back_frame = 0;
    bool park_keep = false;
    bool park_temp = false; ///< put back only for the join that needed it (PARK_RELEASE)
    /// Sampled while still undefined (lost contents read), counted once (keep-read learning).
    bool lost_sample_noted = false;
    /// The frame of its last use, kept when it leaves the LRU (UnregisterImage), and how long the
    /// thrash guard keeps it after a use (frames, 0 = not guarded; DUFOLIUM_THRASH_GUARD).
    u64 last_use_tick = 0;
    u64 thrash_keep_frames = 0;
    /// DUFOLIUM_TEST_ROOM_DOWNLOAD_RESIDENT: the frame its guest range was last checked as
    /// wholly in RAM, and the answer.
    u64 resident_check_tick = ~0ULL;
    bool resident_check_ok = false;
    /// DUFOLIUM_TEST_TEXTURE_DUP_CENSUS: guest bytes + shape hash while it is counted (0: not
    /// counted; dropped at its first GPU write or deletion), and the host bytes counted for it.
    u64 dup_key = 0;
    u64 dup_bytes = 0;
    /// Counted as an extra copy at the same GPU address as its group's first image.
    bool dup_same_address = false;
    /// DUFOLIUM_TEST_IMAGE_SHARE_CONTENT: its share group's key (guest bytes + shape hash) and
    /// its role there: 0 not shared, 1 owns the VkImage, 2 borrows the owner's.
    u64 share_key = 0;
    u8 share_role = 0;

    std::array<u32, MAX_MIP_LEVELS> mip_level_offsets{};

    std::vector<ImageViewInfo> image_view_infos;
    std::vector<ImageViewId> image_view_ids;

    boost::container::small_vector<u32, 16> slice_offsets;
    boost::container::small_vector<SubresourceBase, 16> slice_subresources;

    std::vector<AliasedImage> aliased_images;
    std::vector<ImageId> overlapping_images;
    ImageMapId map_view_id{};
};

struct ImageMapView {
    explicit ImageMapView(GPUVAddr gpu_addr, VAddr cpu_addr, size_t size, ImageId image_id);

    [[nodiscard]] bool Overlaps(VAddr overlap_cpu_addr, size_t overlap_size) const noexcept {
        const VAddr overlap_end = overlap_cpu_addr + overlap_size;
        const VAddr cpu_addr_end = cpu_addr + size;
        return cpu_addr < overlap_end && overlap_cpu_addr < cpu_addr_end;
    }

    [[nodiscard]] bool OverlapsGPU(GPUVAddr overlap_gpu_addr, size_t overlap_size) const noexcept {
        const GPUVAddr overlap_end = overlap_gpu_addr + overlap_size;
        const GPUVAddr gpu_addr_end = gpu_addr + size;
        return gpu_addr < overlap_end && overlap_gpu_addr < gpu_addr_end;
    }

    GPUVAddr gpu_addr;
    VAddr cpu_addr;
    size_t size;
    ImageId image_id;
    bool picked{};
};

struct ImageAllocBase {
    std::vector<ImageId> images;
};

bool AddImageAlias(ImageBase& lhs, ImageBase& rhs, ImageId lhs_id, ImageId rhs_id);

/// Sets an image's modification tick and raises its aliases' newest_alias_tick to it.
template <typename Images>
void SetModificationTick(Images& images, ImageBase& image, u64 tick) {
    image.modification_tick = tick;
    for (const AliasedImage& alias : image.aliased_images) {
        u64& newest = images[alias.id].newest_alias_tick;
        newest = (std::max)(newest, tick);
    }
}

} // namespace VideoCommon
