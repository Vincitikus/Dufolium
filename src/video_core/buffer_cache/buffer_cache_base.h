// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <map>
#include <cstdlib>
#include <array>
#include <bit>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <source_location>
#include <vector>

#include "common/container/unordered_map.h"
#include <boost/container/static_vector.hpp>
#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "common/title_key.h"
#include "common/spin_recursive_mutex.h"
#include "common/div_ceil.h"
#include "common/literals.h"
#include "common/logging.h"
#include "common/lru_cache.h"
#include "common/range_sets.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/slot_vector.h"
#include "common/title_path_log.h"
#include "video_core/switch_use_counter.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/buffer_cache/buffer_base.h"
#include "video_core/nx2_draw_keep.h"
#include "video_core/buffer_cache/read_trap_tracker.h"
#include "video_core/buffer_cache/virtual_range_cache.h"
#include "video_core/control/channel_state_cache.h"
#include "video_core/delayed_destruction_ring.h"
#include "video_core/dirty_flags.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_download_trace.h"
#include "video_core/nx2_async_readback.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/rasterizer_download_area.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/types.h"

namespace VideoCommon {

/// Turnip from Mesa 25.3 and older crashes on the optimized vertex buffer binds; the Vulkan
/// renderer clears this on such a driver, whatever the setting says.
inline std::atomic<bool> g_optimized_vertex_buffers_supported{true};
[[nodiscard]] inline bool UseOptimizedVertexBuffers() {
    return Settings::values.use_optimized_vertex_buffers.GetValue() &&
           g_optimized_vertex_buffers_supported.load(std::memory_order_relaxed);
}

/// DUFOLIUM_BIND_MEMO use counts (only while its bit is on): memo hits per bind.
inline SwitchUseCounter g_uniform_bind_memo_uses{"Bind memo (DUFOLIUM_BIND_MEMO & 1)",
                                                 "uniform binds kept"};
inline SwitchUseCounter g_storage_bind_memo_uses{"Bind memo (DUFOLIUM_BIND_MEMO & 2)",
                                                 "storage resolves kept"};

using BufferId = Common::SlotId;

using VideoCore::Surface::PixelFormat;
using namespace Common::Literals;

constexpr u32 NUM_VERTEX_BUFFERS = 32;
constexpr u32 NUM_TRANSFORM_FEEDBACK_BUFFERS = 4;
constexpr u32 NUM_GRAPHICS_UNIFORM_BUFFERS = 18;
constexpr u32 NUM_COMPUTE_UNIFORM_BUFFERS = 8;
// Native shaders can reference more than 16 storage buffers. Dropping a binding
// shifts all following descriptor payloads into the wrong descriptor types.
constexpr u32 NUM_STORAGE_BUFFERS = Shader::Info::MAX_SSBOS;
static_assert(NUM_STORAGE_BUFFERS <= 64, "storage binding masks must fit u64");
constexpr u32 NUM_TEXTURE_BUFFERS = 32;
constexpr u32 NUM_STAGES = 5;

static_assert(NUM_GRAPHICS_UNIFORM_BUFFERS <= 32, "fast bitmask must fit u32");

using UniformBufferSizes = std::array<std::array<u32, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES>;
using ComputeUniformBufferSizes = std::array<u32, NUM_COMPUTE_UNIFORM_BUFFERS>;

enum class ObtainBufferSynchronize : u32 {
    NoSynchronize = 0,
    FullSynchronize = 1,
    SynchronizeNoDirty = 2,
};

enum class ObtainBufferOperation : u32 {
    DoNothing = 0,
    MarkAsWritten = 1,
    DiscardWrite = 2,
    MarkQuery = 3,
};

static constexpr BufferId NULL_BUFFER_ID{0};
static constexpr u32 DEFAULT_SKIP_CACHE_SIZE = static_cast<u32>(4_KiB);

struct Binding {
    DAddr device_addr{};
    GPUVAddr gpu_addr{};
    u32 size{};
    BufferId buffer_id;
    u32 segment_first{};
    u32 segment_count{};
    /// PERF-55: a read-only table pool's GPU range when it runs past the device range it was
    /// clipped to (bound through the multi-range path), else 0.
    u32 span_size{};
};

struct MultiRangeSegment {
    BufferId buffer_id;
    DAddr device_addr{};
    u32 size{};
};

struct TextureBufferBinding : Binding {
    PixelFormat format;
};

/// A buffer of 16 MiB or more for the memory holders meter (Q11): how much of its guest range
/// the game has mapped now, and when a draw last used it.
struct LargeBufferFact {
    u64 device_addr{};
    u64 bytes{};
    u64 mapped_bytes{};
    u64 idle_frames{};     ///< Frames since its last use (lower bound: 0, 120 or 600)
    bool gpu_written{};    ///< Holds GPU-written data
};

struct BufferCensusStats {
    u64 total_bytes{};
    u64 largest_bytes{};
    size_t count{};
    u64 deleted_bytes{};
    size_t deleted_count{};
};

static constexpr Binding NULL_BINDING{
    .device_addr = 0,
    .size = 0,
    .buffer_id = NULL_BUFFER_ID,
};

template <typename Buffer>
struct HostBindings {
    boost::container::static_vector<Buffer*, NUM_VERTEX_BUFFERS> buffers;
    boost::container::static_vector<u64, NUM_VERTEX_BUFFERS> offsets;
    boost::container::static_vector<u64, NUM_VERTEX_BUFFERS> sizes;
    boost::container::static_vector<u64, NUM_VERTEX_BUFFERS> strides;
    u32 min_index{NUM_VERTEX_BUFFERS};
    u32 max_index{0};
};

/// The cache's GPU-modified ranges, plus a bit per device page that may hold any of them (never
/// fewer pages than the ranges cover). Guest CPU fault handlers ask the bits without the cache's
/// mutex, which the GPU thread holds through each draw: a game stores ~80,000 times a second
/// to GPU-written pages, and every one of them waited for the draw in progress.
class GpuModifiedRanges {
public:
    GpuModifiedRanges() : page_bits{std::make_unique<std::atomic<u64>[]>(NumWords)} {}

    void Add(DAddr addr, size_t size) {
        if (size == 0) {
            return;
        }
        // Bits first: a reader never finds a range without its page bit.
        ForEachPageWord(addr >> Core::DEVICE_PAGEBITS, (addr + size - 1) >> Core::DEVICE_PAGEBITS,
                        [this](size_t word, u64 mask) {
                            page_bits[word].fetch_or(mask, std::memory_order_release);
                        });
        ranges.Add(addr, size);
    }

    void Subtract(DAddr addr, size_t size) {
        if (size == 0) {
            return;
        }
        ranges.Subtract(addr, size);
        u64 first = addr >> Core::DEVICE_PAGEBITS;
        u64 last = (addr + size - 1) >> Core::DEVICE_PAGEBITS;
        // The pages at either end may keep ranges outside the subtracted one.
        const auto still_held = [this](u64 page) {
            return ranges.Intersects(page << Core::DEVICE_PAGEBITS, Core::DEVICE_PAGESIZE);
        };
        if (still_held(first)) {
            if (first == last) {
                return;
            }
            ++first;
        }
        if (still_held(last)) {
            if (last == first) {
                return;
            }
            --last;
        }
        ForEachPageWord(first, last, [this](size_t word, u64 mask) {
            page_bits[word].fetch_and(~mask, std::memory_order_relaxed);
        });
    }

    void Clear() {
        ranges.Clear();
        for (size_t word = 0; word < NumWords; ++word) {
            page_bits[word].store(0, std::memory_order_relaxed);
        }
    }

    [[nodiscard]] bool Empty() const {
        return ranges.Empty();
    }

    [[nodiscard]] bool Intersects(DAddr addr, size_t size) const {
        return ranges.Intersects(addr, size);
    }

    template <typename Func>
    void ForEach(Func&& func) const {
        ranges.ForEach(std::forward<Func>(func));
    }

    template <typename Func>
    void ForEachInRange(DAddr addr, size_t size, Func&& func) const {
        ranges.ForEachInRange(addr, size, std::forward<Func>(func));
    }

    /// Whether a page of [addr, addr + size) may hold GPU-modified data. Lock-free; may answer
    /// true for pages whose ranges are gone, never false for pages that hold one.
    [[nodiscard]] bool PagesMayHold(DAddr addr, size_t size) const {
        if (size == 0) {
            return false;
        }
        bool found = false;
        ForEachPageWord(addr >> Core::DEVICE_PAGEBITS, (addr + size - 1) >> Core::DEVICE_PAGEBITS,
                        [this, &found](size_t word, u64 mask) {
                            found = found ||
                                    (page_bits[word].load(std::memory_order_acquire) & mask) != 0;
                        });
        return found;
    }

private:
    static constexpr size_t NumPages = size_t{1} << (36 - Core::DEVICE_PAGEBITS);
    static constexpr size_t NumWords = NumPages / 64;

    template <typename Func>
    static void ForEachPageWord(u64 first, u64 last, Func&& func) {
        // Device addresses are 36 bits (MaxwellDeviceMethods): anything above has no bits.
        if (first >= NumPages) {
            return;
        }
        last = (std::min<u64>)(last, NumPages - 1);
        while (first <= last) {
            const size_t word = static_cast<size_t>(first / 64);
            const u64 begin_bit = first % 64;
            const u64 end_bit = (std::min<u64>)(last - word * 64, 63);
            const u64 width = end_bit - begin_bit + 1;
            const u64 mask = (width == 64 ? ~u64{0} : ((u64{1} << width) - 1)) << begin_bit;
            func(word, mask);
            first = word * 64 + 64;
        }
    }

    Common::RangeSet<DAddr> ranges;
    std::unique_ptr<std::atomic<u64>[]> page_bits;
};

class BufferCacheChannelInfo : public ChannelInfo {
public:
    BufferCacheChannelInfo() = delete;
    BufferCacheChannelInfo(Tegra::Control::ChannelState& state) noexcept : ChannelInfo(state) {}
    BufferCacheChannelInfo(const BufferCacheChannelInfo& state) = delete;
    BufferCacheChannelInfo& operator=(const BufferCacheChannelInfo&) = delete;

    Binding index_buffer;
    std::array<Binding, NUM_VERTEX_BUFFERS> vertex_buffers;
    std::array<std::array<Binding, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES> uniform_buffers;
    std::array<std::array<Binding, NUM_STORAGE_BUFFERS>, NUM_STAGES> storage_buffers;
    std::array<std::array<TextureBufferBinding, NUM_TEXTURE_BUFFERS>, NUM_STAGES> texture_buffers;
    std::array<Binding, NUM_TRANSFORM_FEEDBACK_BUFFERS> transform_feedback_buffers;
    Binding count_buffer_binding;
    Binding indirect_buffer_binding;

    std::array<Binding, NUM_COMPUTE_UNIFORM_BUFFERS> compute_uniform_buffers;
    std::array<Binding, NUM_STORAGE_BUFFERS> compute_storage_buffers;
    std::array<TextureBufferBinding, NUM_TEXTURE_BUFFERS> compute_texture_buffers;

    std::array<u32, NUM_STAGES> enabled_uniform_buffer_masks{};
    u32 enabled_compute_uniform_buffer_mask = 0;

    const UniformBufferSizes* uniform_buffer_sizes{};
    const ComputeUniformBufferSizes* compute_uniform_buffer_sizes{};

    std::array<u64, NUM_STAGES> enabled_storage_buffers{};
    std::array<u64, NUM_STAGES> written_storage_buffers{};
    u64 enabled_compute_storage_buffers = 0;
    u64 written_compute_storage_buffers = 0;
    // Bound by a native (Switch 2) compute program, whose pointers carry no size.
    u64 native_compute_storage_buffers = 0;
    // Bytes from each compute storage binding's start that a dispatch marks GPU-written.
    std::array<u32, NUM_STORAGE_BUFFERS> compute_storage_write_marks{};

    u32 total_graphics_storage_buffers = 0;
    u32 total_compute_storage_buffers = 0;

    std::array<u32, NUM_STAGES> enabled_texture_buffers{};
    std::array<u32, NUM_STAGES> written_texture_buffers{};
    std::array<u32, NUM_STAGES> image_texture_buffers{};
    u32 enabled_compute_texture_buffers = 0;
    u32 written_compute_texture_buffers = 0;
    u32 image_compute_texture_buffers = 0;

    std::array<u32, NUM_GRAPHICS_UNIFORM_BUFFERS> uniform_cache_hits{};
    std::array<u32, NUM_GRAPHICS_UNIFORM_BUFFERS> uniform_cache_shots{};

    u32 uniform_buffer_skip_cache_size = DEFAULT_SKIP_CACHE_SIZE;

    bool has_deleted_buffers = false;

    std::array<u32, NUM_STAGES> dirty_uniform_buffers{};
    std::array<u32, NUM_STAGES> fast_bound_uniform_buffers{};
    std::array<std::array<u32, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES>
        uniform_buffer_binding_sizes{};
};

template <class P>
class BufferCache : public VideoCommon::ChannelSetupCaches<BufferCacheChannelInfo> {
    friend struct BufferCacheTestAccess;
    // Page size for caching purposes.
    // This is unrelated to the CPU page size and it can be changed as it seems optimal.
#ifdef DUFOLIUM_LEGACY
    static constexpr u32 CACHING_PAGEBITS = 12;
#else
    static constexpr u32 CACHING_PAGEBITS = 16;
#endif
    static constexpr u64 CACHING_PAGESIZE = u64{1} << CACHING_PAGEBITS;

    static constexpr bool IS_OPENGL = P::IS_OPENGL;
    static constexpr bool HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS =
        P::HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS;
    static constexpr bool HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT =
        P::HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT;
    static constexpr bool NEEDS_BIND_UNIFORM_INDEX = P::NEEDS_BIND_UNIFORM_INDEX;
    static constexpr bool NEEDS_BIND_STORAGE_INDEX = P::NEEDS_BIND_STORAGE_INDEX;
    static constexpr bool USE_MEMORY_MAPS = P::USE_MEMORY_MAPS;
    static constexpr bool SEPARATE_IMAGE_BUFFERS_BINDINGS = P::SEPARATE_IMAGE_BUFFER_BINDINGS;
    static constexpr bool USE_MEMORY_MAPS_FOR_UPLOADS = P::USE_MEMORY_MAPS_FOR_UPLOADS;

#ifdef DUFOLIUM_LEGACY
    static constexpr s64 TARGET_THRESHOLD = 3_GiB;
#else
    static constexpr s64 TARGET_THRESHOLD = 4_GiB;
#endif

    void ApplyMemoryTargetOverride();

    static constexpr s64 DEFAULT_EXPECTED_MEMORY = 512_MiB;
    static constexpr s64 DEFAULT_CRITICAL_MEMORY = 1_GiB;

    // Debug Flags.

    static constexpr bool DISABLE_DOWNLOADS = true;

    using Maxwell = Tegra::Engines::Maxwell3D::Regs;

    using Runtime = typename P::Runtime;
    using Buffer = typename P::Buffer;
    using Async_Buffer = typename P::Async_Buffer;
    using MemoryTracker = typename P::MemoryTracker;

    struct OverlapResult {
        boost::container::small_vector<BufferId, 16> ids;
        boost::container::small_vector<BufferId, 2> cut;
        DAddr begin;
        DAddr end;
        bool has_stream_leap = false;
    };

public:
    explicit BufferCache(Tegra::MaxwellDeviceMemoryManager& device_memory_, Runtime& runtime_);

    ~BufferCache();

    void TickFrame();

    [[nodiscard]] BufferCensusStats GetMemoryCensusStats();
    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER: each live buffer's guest range (device address, bytes).
    void CollectCensusRanges(std::vector<std::pair<u64, u64>>& out);
    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q9: live buffers, sizeof(Buffer), and sizeof the page
    /// table array (virtual; only the pages written are resident). Call with `mutex` held.
    [[nodiscard]] std::array<u64, 3> GetBookkeepingCensus() const noexcept {
        return {slot_buffers.size(), sizeof(Buffer), sizeof(page_table)};
    }
    /// Buffers of 16 MiB or more, for the memory holders meter (Q11).
    void CollectLargeBufferFacts(std::vector<LargeBufferFact>& out);
    /// Bytes of [device_addr, +size) the game has mapped now (4 KiB pages with a host pointer).
    [[nodiscard]] u64 MappedBytesOf(DAddr device_addr, u64 size);
    /// DUFOLIUM_TEST_DROP_UNMAPPED_BUFFERS: deletes idle large buffers much of whose guest range
    /// is no longer mapped; later uses make buffers over the ranges they need.
    void DropUnmappedBuffers();
    u64 unmapped_drops{};
    u64 unmapped_drop_bytes{};
    u64 unmapped_drop_unmapped_bytes{};
    /// DROP_UNMAPPED_BUFFERS back-off: buffers dropped before, by guest start address. A buffer
    /// found again at a dropped start address was remade after its drop and is left for good.
    struct UnmappedDropRecord {
        u64 last_drop_frame{};
        u32 remakes{}; ///< 1 once a buffer was found again at the address after its drop
    };
    std::unordered_map<u64, UnmappedDropRecord> unmapped_drop_records; ///< key: start address
    u64 unmapped_drop_remakes{};
    u64 unmapped_drop_left{};

    /// DUFOLIUM_LOW_ROOM_BUFFER_RELEASE: destroys the deleted buffers the GPU is done with, as
    /// TickFrame does once per present. For the rasterizer, right after it waited for the GPU
    /// between draws. Returns {bytes destroyed, buffers destroyed, bytes still waiting}. Caller holds
    /// the cache mutex.
    [[nodiscard]] std::array<u64, 3> ReleaseFinishedDeletedBuffers();

    /// DUFOLIUM_FREE_ROOM_FLOOR: a buffer of 16 MiB or more was created while free memory was
    /// under the floor for it (CreateBuffer). The rasterizer sweeps and waits for the GPU between
    /// draws. Take returns the size of the last such buffer and clears the mark.
    [[nodiscard]] bool LargeCreateLowRoomWanted() const noexcept {
        return large_create_low_room.load(std::memory_order_relaxed);
    }
    [[nodiscard]] u64 TakeLargeCreateLowRoom() noexcept {
        large_create_low_room.store(false, std::memory_order_relaxed);
        return large_create_bytes.load(std::memory_order_relaxed);
    }
    std::atomic<bool> large_create_low_room{};
    std::atomic<u64> large_create_bytes{};
    /// Bytes of deleted buffers that wait for the GPU. Caller holds the cache mutex.
    [[nodiscard]] u64 SentencedBufferBytes() const noexcept {
        return gpu_sentenced_buffer_bytes;
    }

    bool BindMultiRangeStorage(const Binding& binding, bool is_written,
                               std::span<const MultiRangeSegment> pool,
                               u64 write_mark_limit = ~u64{0});

    void ResolveMultiRangeStorage(Binding& binding, bool is_written,
                                  std::vector<MultiRangeSegment>& pool);

    /// FindBuffer plus ResolveMultiRangeStorage for one storage binding, through the
    /// DUFOLIUM_BIND_MEMO & 2 memo. memo_stage NUM_STAGES is compute.
    void ResolveStorageBinding(size_t memo_stage, u32 index, Binding& binding, bool is_written,
                               std::vector<MultiRangeSegment>& pool);

    /// DUFOLIUM_BIND_MEMO=<mask> (bind memos):
    /// 1 keeps a uniform binding bound again to the same range, 2 reuses a storage binding's
    /// last FindBuffer. Both are off with accurate GPU fences, where FindBuffer waits.
    static u32 BindMemoMask();

    void RefreshMultiRangeSegments(std::vector<MultiRangeSegment>& pool);

    void UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size);

    /// `keep_page_gpu_data`: download GPU-written bytes sharing the written pages first (false
    /// when the memory is going away).
    void WriteMemory(DAddr device_addr, u64 size, bool keep_page_gpu_data = true);

    /// Cancels pending downloads over the range (fences' and reads'), so none writes them over
    /// newer bytes. Those bytes reach guest memory later if at all (a GPU copy, a clear, an
    /// inline or a discarded write), so read downloads already taken land first: their reads get
    /// what a synchronous flush would have written.
    void ClearDownload(DAddr base_addr, u64 size);

    /// ClearDownload where guest memory gets the newer bytes before a read can find the range: a
    /// guest CPU write, a synchronous download landing under `mutex`, or a GPU-side write whose
    /// read downloads MemoryManager landed first. Read downloads leave the range rather than land,
    /// so this never waits for the host GPU.
    void ClearReplacedDownload(DAddr device_addr, u64 size);

    /// CPU writes collected but not yet applied (SetPendingCpuWrites).
    [[nodiscard]] Common::RangeSet<DAddr> PendingCpuWriteRanges();

    /// Writes downloaded bytes to guest memory, except over `cpu_written`. Callers take
    /// `cpu_written` inside a VideoCore::DownloadLanding over the bytes and write in it: the CPU
    /// writes collected after it store their bytes once the landing has ended.
    void WriteDownloadedMemory(const Common::RangeSet<DAddr>& cpu_written, DAddr device_addr,
                               const u8* data, u64 size);

    bool OnCPUWrite(DAddr device_addr, u64 size);

    void DownloadMemory(DAddr device_addr, u64 size);

    /// DownloadMemory for a guest CPU read: submits the copies without waiting for the host GPU,
    /// for FinishReadDownloads to write to guest memory. Their ranges stay GPU-modified until
    /// then, and another read of them waits for these copies (GetFlushArea: in_flight).
    void DownloadMemoryForRead(DAddr device_addr, u64 size);

    void SetReadRunPageFilter(std::function<bool(DAddr, u64)> filter) {
        read_run_page_allowed = std::move(filter);
    }

    /// Writes the DownloadMemoryForRead copies over [device_addr, device_addr + size), and those
    /// submitted before them, to guest memory, waiting for the host GPU if it must. Any thread:
    /// the reading one before it reads, the GPU's side before it writes guest memory there. Takes
    /// `mutex` itself (a caller holding it keeps it held while the host GPU finishes). Returns how
    /// long it waited for the host GPU (at least 1 ns if it did), or nothing when no download was
    /// over the range.
    std::optional<u64> FinishReadDownloads(DAddr device_addr, u64 size);
    /// Waits for matching read downloads only if they are not already complete.
    bool TryDownloadIdle(DAddr device_addr, u64 size);

    /// A GPU write into the buffers over [device_addr, device_addr + size), after the read
    /// downloads taken so far: they still write their older bytes to guest memory, as synchronous
    /// ones would have, but a later read takes the range again. MarkWrittenBuffer does this for
    /// the writes it records; the query cache's copies of its results call it themselves.
    void OutdateReadDownloads(DAddr device_addr, u64 size);

    /// A query result over [device_addr, device_addr + size) that the query cache writes to guest
    /// memory later, at a fence or sync point (QueryCacheBase::CounterReport). On a page that gets
    /// early downloads, a GPU write over it after the report stays GPU-modified when a download
    /// lands it: the older result lands over it, and a later read downloads it again. True when
    /// it keeps the result, which FinishReport then ends.
    [[nodiscard]] bool NoteReportPending(DAddr device_addr, u64 size);

    /// Without `mutex`: false when the page under device_addr can't be one the guest reads back
    /// (NoteReportPending would return false). Seeing the bounds before a page joins them is
    /// the same as looking before that read took the lock.
    [[nodiscard]] bool MayBeReadBackPage(DAddr device_addr) const noexcept {
        const DAddr page = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
        return page >= read_back_first.load(std::memory_order_acquire) &&
               page <= read_back_last.load(std::memory_order_acquire);
    }

    /// The query cache wrote a result NoteReportPending kept to guest memory, or dropped it.
    void FinishReport(DAddr device_addr, u64 size);

    /// The GPU thread recorded a draw or dispatch (`mutex` held). After a dispatch, the downloads
    /// of the pages written since that the guest reads after each write go right behind it
    /// (RecordEarlyDownloads). Those the host GPU has run land in guest memory.
    void NoteWorkRecorded(bool dispatch);

    std::optional<VideoCore::RasterizerDownloadArea> GetFlushArea(DAddr device_addr, u64 size);

    /// The core consumed the read traps of these pages for a read the texture cache answered:
    /// the next GPU write here must arm them again (GetFlushArea forgets them otherwise).
    void ForgetReadTraps(DAddr device_addr, u64 size) {
        read_trapped_ranges.Subtract(
            Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE),
            Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE) -
                Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE));
    }

    /// Without downloads at every fence, a guest CPU read is the only way GPU-written buffer
    /// data reaches guest memory, so reads must ask the buffer cache (GetFlushArea).
    bool FlushesOnCpuRead() const {
        return !AsyncBufferDownloads();
    }

    bool InlineMemory(DAddr dest_address, size_t copy_size, std::span<const u8> inlined_buffer);

    void BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr, u32 size);

    void DisableGraphicsUniformBuffer(size_t stage, u32 index);

    void UpdateGraphicsBuffers(bool is_indexed);

    /// DUFOLIUM_DEFER_WFI_QUERY_SYNC: whether any graphics binding of the current channel
    /// (index, vertex, uniform, storage, texture, transform feedback, indirect, count; enabled or
    /// not) overlaps one of the [begin, end) device ranges.
    [[nodiscard]] bool GraphicsBindingsOverlap(std::span<const std::pair<u64, u64>> ranges) const;

    void UpdateComputeBuffers();

    void BindHostGeometryBuffers(bool is_indexed);

    void BindHostStageBuffers(size_t stage);

    void BindHostComputeBuffers();

    void SetUniformBuffersState(const std::array<u32, NUM_STAGES>& mask,
                                const UniformBufferSizes* sizes);

    void SetComputeUniformBufferState(u32 mask, const ComputeUniformBufferSizes* sizes);

    void UnbindGraphicsStorageBuffers(size_t stage);

    bool BindGraphicsStorageBuffer(size_t stage, size_t ssbo_index, u32 cbuf_index, u32 cbuf_offset,
                                   bool is_written, u32 indirect_offset = ~0U);

    void UnbindGraphicsTextureBuffers(size_t stage);

    void BindGraphicsTextureBuffer(size_t stage, size_t tbo_index, GPUVAddr gpu_addr, u32 size,
                                   PixelFormat format, bool is_written, bool is_image);

    void UnbindComputeStorageBuffers();

    /// write_extent: how far the program's stores reach past the pointer (native programs).
    void BindComputeStorageBuffer(size_t ssbo_index, u32 cbuf_index, u32 cbuf_offset,
                                  bool is_written, u32 indirect_offset = ~0U,
                                  const Shader::StorageWriteExtent& write_extent = {});

    void UnbindComputeTextureBuffers();

    void BindComputeTextureBuffer(size_t tbo_index, GPUVAddr gpu_addr, u32 size, PixelFormat format,
                                  bool is_written, bool is_image);

    [[nodiscard]] std::pair<Buffer*, u32> ObtainBuffer(GPUVAddr gpu_addr, u32 size,
                                                       ObtainBufferSynchronize sync_info,
                                                       ObtainBufferOperation post_op);

    [[nodiscard]] std::pair<Buffer*, u32> ObtainCPUBuffer(DAddr gpu_addr, u32 size,
                                                          ObtainBufferSynchronize sync_info,
                                                          ObtainBufferOperation post_op);
    void FlushCachedWrites();

    /// Guest pages written every frame are not write-protected (sticky): mark them CPU modified
    /// before commands the CPU may have written their data for.
    void RedirtyStickyPages();

    /// The descriptor a native program reports its storage write extents into (Shader::Info::
    /// write_extent_mask): bound to a slot of the runtime's extents ring for each draw.
    void BindGraphicsWriteExtents(size_t stage, size_t ssbo_index, u32 tracked_mask);
    void BindComputeWriteExtents(size_t ssbo_index, u32 tracked_mask);

    /// Where the CPU writes into GPU-written memory that were collected but not applied yet
    /// (WriteMemory) come from: downloads must not write the GPU's older copy over them.
    using PendingCpuWrites = std::function<void(const std::function<void(DAddr, size_t)>&)>;
    void SetPendingCpuWrites(PendingCpuWrites source) {
        pending_cpu_writes = std::move(source);
    }

    /// Takes CPU writes about to be applied one by one out of the GPU-written ranges first, so
    /// applying one doesn't download the GPU's copy over another (WriteMemory keeps the GPU data
    /// on the pages it writes).
    void ClaimCpuWrites(std::span<const std::pair<DAddr, u64>> ranges);

    /// Return true when there are uncommitted buffers to be downloaded
    [[nodiscard]] bool HasUncommittedFlushes() const noexcept;

    void AccumulateFlushes();

    /// Return true when the caller should wait for async downloads
    [[nodiscard]] bool ShouldWaitAsyncFlushes() const noexcept;

    /// Commit asynchronous downloads
    void CommitAsyncFlushes();
    void CommitAsyncFlushesHigh();

    /// Pop asynchronous downloads
    void PopAsyncFlushes();
    void PopAsyncBuffers();

    bool DMACopy(GPUVAddr src_address, GPUVAddr dest_address, u64 amount);

    bool DMAClear(GPUVAddr src_address, u64 amount, u32 value);

    /// Switch 2 GPU-written command lists (nx2.h, g_nx2_command_list_pages). While collecting (a
    /// compute dispatch or a DMA copy being recorded), writes to command list pages are noted;
    /// Nx2CopyListPages then records copies of those pages into host memory after the work.
    void Nx2CollectListCopies(bool collect) {
        nx2_collect_list_copies = collect;
        if (!collect) {
            nx2_list_copy_requests.clear();
        }
    }
    /// Whether the work collected so far wrote a command list page (Nx2CopyListPages has copies
    /// to record after it).
    [[nodiscard]] bool Nx2HasListCopyRequests() const noexcept {
        return !nx2_list_copy_requests.empty();
    }
    /// True when it recorded copies, which the GPU completes at `tick` (the caller submits).
    bool Nx2CopyListPages(u64 tick);
    enum class Nx2ListRead { Unknown, Copied, Synced, NeedsSync, Pending };
    /// Front thread: Synced when guest memory holds the page `device_addr` lies in (flushed and
    /// written by no GPU work since), else Copied with `out` filled from the copy of its last
    /// write once the GPU is done with it. Unknown otherwise: the caller drains and flushes.
    /// Pages draws write are only Synced or Unknown, and NeedsSync until `past_sync`: the
    /// split's back ran the work before the last host-level wait (GpuSplit::WaitForSync).
    /// With `pending_tick`, a copy the GPU has not finished returns Pending and sets the tick
    /// instead of waiting for it.
    Nx2ListRead Nx2ReadListCopy(DAddr device_addr, std::span<u8> out, bool past_sync,
                                u64* pending_tick = nullptr);
    /// Front thread, the split drained: the command list page was flushed to guest memory.
    void Nx2NoteListSynced(DAddr page);

    void Nx2FlushListPages(std::span<const DAddr> pages);
    /// CPU and inline writes: they reach guest memory, so a synced page stays synced, but its copy
    /// no longer holds the page.
    void Nx2NoteListHostWrite(DAddr device_addr, u64 size);

    /// Return true when a CPU region is modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(DAddr addr, size_t size);

    /// Whether every byte of the range holds GPU writes.
    [[nodiscard]] bool IsRegionFullyGpuModified(DAddr addr, size_t size);

    /// Whether every byte the bound compute storage and texture buffers would mark GPU-written
    /// for this dispatch already holds GPU writes. Call before the bindings are made (and mark).
    [[nodiscard]] bool ComputeWritesHoldGpuData();

    /// Whether the pages of a region may hold GPU-modified data: without the mutex, a superset.
    [[nodiscard]] bool PagesMayHoldGpuWrites(DAddr addr, size_t size) const {
        return gpu_modified_ranges.PagesMayHold(addr, size);
    }

    /// Visits the uniform and storage buffers bound for the last draw or dispatch with the cached
    /// host buffer holding each range, if one does, for diagnostics. Nothing is
    /// created or synchronized. Stage 5 is compute.
    template <typename Func>
    void ForEachBoundBuffer(bool compute, Func&& func) {
        const auto visit = [&](u32 stage, bool storage, u32 index, bool written,
                               const Binding& binding, u32 size) {
            if (binding.device_addr == 0 || size == 0) {
                return;
            }
            const Buffer* host = nullptr;
            u32 offset = 0;
            if (const BufferId id = page_table[binding.device_addr >> CACHING_PAGEBITS]) {
                const Buffer& buffer = slot_buffers[id];
                if (buffer.IsInBounds(binding.device_addr, size)) {
                    host = &buffer;
                    offset = buffer.Offset(binding.device_addr);
                }
            }
            func(stage, storage, index, written, binding, size, host, offset);
        };
        if (compute) {
            const auto* const sizes = channel_state->compute_uniform_buffer_sizes;
            ForEachEnabledBit(channel_state->enabled_compute_uniform_buffer_mask, [&](u32 index) {
                const Binding& binding = channel_state->compute_uniform_buffers[index];
                visit(5, false, index, false, binding,
                      sizes ? std::min(binding.size, (*sizes)[index]) : binding.size);
            });
            ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
                const Binding& binding = channel_state->compute_storage_buffers[index];
                visit(5, true, index, ((channel_state->written_compute_storage_buffers >> index) & 1) != 0,
                      binding, binding.size);
            });
            return;
        }
        const auto* const sizes = channel_state->uniform_buffer_sizes;
        for (u32 stage = 0; stage < NUM_STAGES; ++stage) {
            ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[stage], [&](u32 index) {
                const Binding& binding = channel_state->uniform_buffers[stage][index];
                visit(stage, false, index, false, binding,
                      sizes ? std::min(binding.size, (*sizes)[stage][index]) : binding.size);
            });
            ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
                const Binding& binding = channel_state->storage_buffers[stage][index];
                visit(stage, true, index,
                      ((channel_state->written_storage_buffers[stage] >> index) & 1) != 0, binding,
                      binding.size);
            });
        }
    }

    /// Return true when a region is registered on the cache
    [[nodiscard]] bool IsRegionRegistered(DAddr addr, size_t size);

    /// Return true when a CPU region is modified from the CPU
    [[nodiscard]] bool IsRegionCpuModified(DAddr addr, size_t size);

    void SetDrawIndirect(
        const Tegra::Engines::Maxwell3D::DrawManager::IndirectParams* current_draw_indirect_) {
        current_draw_indirect = current_draw_indirect_;
    }

    [[nodiscard]] std::pair<Buffer*, u32> GetDrawIndirectCount();

    [[nodiscard]] std::pair<Buffer*, u32> GetDrawIndirectBuffer();

    /// Fast draw verify (nx2_fast_draw.h): a hash of the bindings a delta draw keeps.
    [[nodiscard]] u64 KeptGraphicsBindingsHash(bool vertex, bool storage, bool texture) const;

    template <typename Func>
    void BufferOperations(Func&& func) {
        do {
            channel_state->has_deleted_buffers = false;
            func();
        } while (channel_state->has_deleted_buffers);
    }

    Common::SpinRecursiveMutex mutex;
    Runtime& runtime;
    bool any_buffer_uploaded = false;
    /// Tick at which each vertex slot last recorded its GPU use (MarkUsage). A slot that stays
    /// bound across draws is re-marked once per tick so its range never looks idle while draws
    /// recorded later still read it.
    std::array<u64, NUM_VERTEX_BUFFERS> vertex_usage_tick{};
    [[nodiscard]] u64 UsageTick() {
        if constexpr (requires { runtime.CurrentTick(); }) {
            return runtime.CurrentTick();
        } else {
            return 0; // backends without ticks do not track range usage
        }
    }
    /// Indirectly read banks of native programs already uploaded this frame.
    std::unordered_set<DAddr> native_indirect_uniforms_this_frame;
    /// DUFOLIUM_PERF_UBO_BANK_MEMO: per uniform slot, the bank address last found in the set
    /// above and the frame it was found in, so a repeat skips the hash lookup.
    struct NativeBankMemo {
        DAddr device_addr{};
        u64 frame{};
    };
    std::array<std::array<NativeBankMemo, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES> native_bank_memos{};
    u64 native_bank_frame{1};
    /// DUFOLIUM_BIND_TIMING=1 (log only): each native bank's hash at its last upload.
    std::unordered_map<DAddr, u64> native_bank_hashes;
    /// The disjoint device ranges (begin -> end) the bank uploads covered this frame.
    std::map<DAddr, DAddr> native_bank_ranges;
    /// Each 4 KiB page's hash when a bank upload first carried it this frame.
    std::unordered_map<DAddr, u64> native_bank_page_hashes;
    std::vector<u8> native_bank_scratch;

    /// DUFOLIUM_BIND_TIMING=1 (log only): time of each part of a draw's buffer update and bind,
    /// in counter ticks, logged every 10 s per draw (TickFrame).
    enum class BindPart : u32 {
        UpdateIndex, UpdateVertex, UpdateFeedback, UpdateUniform, UpdateStorage, UpdateTexture,
        UpdateIndirect, UpdateSegments, BindIndex, BindVertex, BindFeedback, BindIndirect,
        BindUniform, BindStorage, BindTexture,
        // Inside the parts above (logged as "of which"): vertex buffer synchronization, and
        // uniform binds through the cached path.
        VertexSync, UniformCached, UniformChecks,
        // Inside the uniform checks: the buffer touch, the native 64 KiB bank test, and the
        // GPU-modified test that picks the path.
        UniformCheckTouch, UniformCheckBank, UniformCheckGpuModified,
        // Inside the native bank test: the once-a-frame bank uploads.
        UniformBankUpload,
        // Inside bind storage: write extents, multi-range binds, touch + sync + usage, the
        // written marks, and the runtime bind.
        StorageExtents, StorageMultiRange, StorageSync, StorageMarkWritten, StorageRuntimeBind,
        // Inside the storage touch + sync: the LRU touch, and the uploads the sync made.
        StorageTouch, StorageSyncUpload, Count,
    };
    static constexpr size_t BindPartsTotal = static_cast<size_t>(BindPart::VertexSync);
    struct BindTiming {
        std::array<u64, static_cast<size_t>(BindPart::Count)> ticks{};
        u64 updates{};
        u64 geometry_syncs{};
        u64 geometry_skipped{};
        u64 bank_uploads{};
        u64 bank_upload_bytes{};
        u64 bank_uploads_same{}; ///< the same bytes as that bank's previous upload
        u64 bank_uploads_covered{}; ///< wholly inside ranges already uploaded this frame
        u64 bank_upload_bytes_covered{};
        u64 bank_uploads_covered_same{}; ///< covered, and every page as this frame first saw it
        u64 storage_binds{};       ///< storage binds through touch + sync
        u64 storage_bytes_bound{}; ///< their sizes (the length the dirty walk covers)
        u64 storage_uploads{};     ///< syncs that uploaded
        u64 storage_upload_bytes{};
        u64 sync_upload_ticks{};   ///< every SynchronizeBuffer upload (any caller)
        u64 sync_upload_bytes{};
        std::chrono::steady_clock::time_point next_log{};
    } bind_timing;
    [[nodiscard]] static bool BindTimingOn() {
        static const bool on = [] {
            const char* const value = std::getenv("DUFOLIUM_BIND_TIMING");
            return value != nullptr && value[0] == '1';
        }();
        return on;
    }
    [[nodiscard]] static u64 BindTicks() {
#if defined(__aarch64__)
        u64 value;
        asm volatile("mrs %0, cntvct_el0" : "=r"(value));
        return value;
#else
        return static_cast<u64>(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
    }
    [[nodiscard]] static double BindTickNs() {
#if defined(__aarch64__)
        u64 frequency;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(frequency));
        return 1e9 / static_cast<double>(frequency);
#else
        return 1e9 * std::chrono::steady_clock::period::num / std::chrono::steady_clock::period::den;
#endif
    }
    /// Runs `func`, adding its time to `part` when timing is on.
    template <typename Func>
    void TimeBindPart(BindPart part, Func&& func) {
        if (!BindTimingOn()) [[likely]] {
            func();
            return;
        }
        const u64 start = BindTicks();
        func();
        bind_timing.ticks[static_cast<size_t>(part)] += BindTicks() - start;
    }

    /// Graphics uniform buffer binds by path, logged every 10 s with DUFOLIUM_UBO_STATS=1.
    struct UniformStats {
        u64 streamed_copied{};
        u64 streamed_copied_bytes{};
        u64 streamed_reused{};
        u64 cached_clean{};
        u64 cached_uploaded{};
        u64 cached_uploaded_bytes{};
        u64 bind_skipped{};
        u64 skip_frames{};  ///< Frames whose skip cache size was not 0 (small buffers streamed)
        u64 frames{};
        u64 hits{};
        u64 shots{};
        std::chrono::steady_clock::time_point next_log{};
    } ubo_stats;

private:
    template <typename Mask, typename Func>
    static void ForEachEnabledBit(Mask enabled_mask, Func&& func) {
        for (u32 index = 0; enabled_mask != 0; ++index, enabled_mask >>= 1) {
            const int disabled_bits = std::countr_zero(enabled_mask);
            index += disabled_bits;
            enabled_mask >>= disabled_bits;
            func(index);
        }
    }

    template <typename Func>
    void ForEachBufferInRange(DAddr device_addr, u64 size, Func&& func) {
        const u64 page_end = Common::DivCeil(device_addr + size, CACHING_PAGESIZE);
        for (u64 page = device_addr >> CACHING_PAGEBITS; page < page_end;) {
            const BufferId buffer_id = page_table[page];
            if (!buffer_id) {
                ++page;
                continue;
            }
            Buffer& buffer = slot_buffers[buffer_id];
            func(buffer_id, buffer);

            const DAddr end_addr = buffer.CpuAddr() + buffer.SizeBytes();
            page = Common::DivCeil(end_addr, CACHING_PAGESIZE);
        }
    }

    static bool IsRangeGranular(DAddr device_addr, size_t size) {
        return (device_addr & ~Core::DEVICE_PAGEMASK) ==
               ((device_addr + size) & ~Core::DEVICE_PAGEMASK);
    }

    void RunGarbageCollector(bool aggressive_gc, u64 idle_frames = 0);

    void BindHostIndexBuffer();

    void BindHostVertexBuffers();

    void BindHostDrawIndirectBuffers();

    void BindHostGraphicsUniformBuffers(size_t stage);

    void BindHostGraphicsUniformBuffer(size_t stage, u32 index, u32 binding_index, bool needs_bind);

    void BindHostGraphicsStorageBuffers(size_t stage);

    void BindHostGraphicsTextureBuffers(size_t stage);

    void BindHostTransformFeedbackBuffers();

    void BindHostVertexBuffer(u32 index, Buffer& buffer, u32 offset, u32 size, u32 stride);

    void BindHostComputeUniformBuffers();

    void BindHostComputeStorageBuffers();

    void BindHostComputeTextureBuffers();

    void DoUpdateGraphicsBuffers(bool is_indexed);

    void DoUpdateComputeBuffers();

    void UpdateIndexBuffer();

    void UpdateVertexBuffers();

    void UpdateVertexBuffer(u32 index);

    void UpdateDrawIndirect();

    void UpdateUniformBuffers(size_t stage);

    void UpdateStorageBuffers(size_t stage);

    void UpdateTextureBuffers(size_t stage);

    void UpdateTransformFeedbackBuffers();

    void UpdateTransformFeedbackBuffer(u32 index);

    void UpdateComputeUniformBuffers();

    void UpdateComputeStorageBuffers();

    void UpdateComputeTextureBuffers();

    /// PERF-27: true when this compute storage buffer mark repeats one of this submission.
    bool MarkedOnce(BufferId buffer_id, DAddr device_addr, u32 size);

    void MarkWrittenBuffer(BufferId buffer_id, DAddr device_addr, u32 size, bool needs_sync = false,
                           std::source_location location = std::source_location::current());

    struct WriteExtentBinding {
        u32 index = ~0U; ///< Storage buffer descriptor index of the extents slot
        u32 mask = 0;    ///< Descriptors whose writes it reports
        u32 slot = 0;    ///< Byte offset of this draw's slot in the extents ring
    };
    struct PendingWriteExtent {
        u64 tick;
        u32 slot;
        u32 index;
        DAddr device_addr;
        u32 full_size;
        u32 marked_size;
    };
    static constexpr bool HAS_WRITE_EXTENTS =
        requires(Runtime& r) { r.AllocateWriteExtents(u32{}); };
    /// Bytes to mark GPU-written for a tracked written binding: what the last draws through
    /// this pointer wrote, with margin, or all of it until one has reported.
    [[nodiscard]] u32 WriteExtentMarkSize(DAddr device_addr, u32 full_size) const;
    void NoteWriteExtent(const WriteExtentBinding& extents, u32 index, DAddr device_addr,
                         u32 full_size, u32 marked_size);
    /// Takes in the extents of finished draws; marks late what a draw wrote past its marking.
    void ProcessWriteExtents();
    std::array<WriteExtentBinding, NUM_STAGES> graphics_write_extents{};
    WriteExtentBinding compute_write_extents{};
    std::deque<PendingWriteExtent> pending_write_extents;
    std::unordered_map<DAddr, u32> learned_write_extents;

    /// Counts a GPU write to the command list pages in the range (invalidating their copies) and,
    /// while collecting, asks for new copies.
    void Nx2NoteListWrite(BufferId buffer_id, DAddr device_addr, u64 size);

    [[nodiscard]] BufferId FindBuffer(DAddr device_addr, u32 size, bool sparse_compatible);

    void SynchronizeBufferWrites(Buffer& buffer);

    [[nodiscard]] OverlapResult ResolveOverlaps(DAddr device_addr, u32 wanted_size);

    void JoinOverlap(BufferId new_buffer_id, BufferId overlap_id, bool accumulate_stream_score);

    [[nodiscard]] BufferId CreateBuffer(DAddr device_addr, u32 wanted_size,
                                        bool sparse_compatible);

    void Register(BufferId buffer_id);

    void Unregister(BufferId buffer_id);

    template <bool insert>
    void ChangeRegister(BufferId buffer_id);

    void TouchBuffer(Buffer& buffer, BufferId buffer_id) noexcept;

    bool SynchronizeBuffer(Buffer& buffer, DAddr device_addr, u32 size);

    /// SynchronizeBuffer for vertex buffer slots 0-31 and the index buffer (slot 32).
    void SynchronizeGeometryBuffer(u32 slot, BufferId buffer_id, DAddr device_addr, u32 size);

    void UploadMemory(Buffer& buffer, u64 total_size_bytes, u64 largest_copy,
                      std::span<BufferCopy> copies);

    void ImmediateUploadMemory(Buffer& buffer, u64 largest_copy,
                               std::span<const BufferCopy> copies);

    void MappedUploadMemory(Buffer& buffer, u64 total_size_bytes, std::span<BufferCopy> copies);

    /// Reads an upload's guest bytes into dest. With DUFOLIUM_TEST_BUFFER_HOLE_SKIP=1, a copy of
    /// 64 KiB and up whose guest pages the host holds none of is written as zeros instead, so the
    /// read does not commit fresh zero pages of game RAM.
    void ReadUploadSource(DAddr device_addr, u8* dest, size_t size);

    void ChunkedUploadMemory(Buffer& buffer, u64 total_size_bytes, u64 chunk_bytes,
                             std::span<BufferCopy> copies);

    void DownloadBufferMemory(Buffer& buffer_id);

    void DownloadBufferMemory(Buffer& buffer_id, DAddr device_addr, u64 size);

    /// Downloads the GPU-written data of several buffers with one wait for the GPU.
    void DownloadBuffersMemory(std::span<const BufferId> buffer_ids);

    void DownloadRangesMemory(std::span<const std::pair<DAddr, u64>> ranges);

    /// ClearDownload, for the downloads taken at fences only.
    void ClearFenceDownloads(DAddr device_addr, u64 size);

    /// Whether every GPU-modified byte in the range is in a read download's clean_ranges.
    [[nodiscard]] bool ReadDownloadsCover(DAddr device_addr, u64 size) const;

    /// Writes the read downloads up to `tick` to guest memory, oldest first (`mutex` held, the
    /// host GPU past `tick`). `landed_by`: who does, for the read check's lines.
    void WriteReadDownloads(
        u64 tick,
        VideoCore::AsyncReadback::Landing landed_by = VideoCore::AsyncReadback::Landing::Completed);

    /// WriteReadDownloads for those the host GPU has completed: nothing waits.
    void WriteCompletedReadDownloads();

    /// WriteReadDownloads up to the newest read download over the range, if the host GPU ran it.
    /// Returns whether it did.
    bool WriteFinishedReadDownloads(DAddr device_addr, u64 size);

    /// Records a read download of the GPU-modified bytes over `ranges` that no read download
    /// brings yet. `own`: the bytes the read itself asked for (the read check compares them).
    /// A read's download is submitted at once; an early one goes with the GPU thread's next
    /// submission.
    void RecordReadDownload(std::span<const std::pair<DAddr, u64>> ranges,
                            std::span<const std::pair<DAddr, u64>> own, bool early,
                            std::span<const std::pair<DAddr, u64>> extra = {});

    std::array<std::pair<DAddr, u64>, 2> AdjacentReadRanges(DAddr addr, u64 size);

    /// A guest read of the pages [begin, end): learns which pages the guest reads after the GPU
    /// writes them. `gpu_modified`: the read found GPU writes not yet in guest memory.
    void NoteReadBack(DAddr begin, DAddr end, bool gpu_modified);

    /// A GPU write: the pages under it that the guest reads after each write get an early
    /// download once the writing work is recorded.
    void NoteReadBackWrite(DAddr device_addr, u64 size);

    /// Records the early downloads of the pages written since their last one (`mutex` held).
    void RecordEarlyDownloads();

    void DeleteBuffer(BufferId buffer_id, bool do_not_mark = false);

    /// DUFOLIUM_ALL_CHANNEL_SCRUB: DeleteBuffer scrubs every channel and the inline index buffer
    [[nodiscard]] static bool AllChannelScrub();

    [[nodiscard]] Binding StorageBufferBinding(GPUVAddr ssbo_addr, u32 cbuf_index, bool is_written,
                                               bool native_pointer = false,
                                               bool table_pointer = false) const;

    void TraceTablePointer(bool compute, size_t stage, size_t ssbo_index, u32 cbuf_index,
                           u32 cbuf_offset, u32 indirect_offset, GPUVAddr holder,
                           const Binding& binding);

    [[nodiscard]] TextureBufferBinding GetTextureBufferBinding(GPUVAddr gpu_addr, u32 size,
                                                               PixelFormat format);

    [[nodiscard]] std::span<const u8> ImmediateBufferWithData(DAddr device_addr, size_t size);

    [[nodiscard]] std::span<u8> ImmediateBuffer(size_t wanted_capacity);

    [[nodiscard]] bool HasFastUniformBufferBound(size_t stage, u32 binding_index) const noexcept;

    [[nodiscard]] Binding& VertexBufferSlot(u32 index);

    [[nodiscard]] const Binding& VertexBufferSlot(u32 index) const;

    void UpdateVertexBufferSlot(u32 index, const Binding& binding);

    /// Flags the vertex buffers overlapping a written range so host copies derived from them are
    /// rebuilt.
    void MarkVertexBuffersStale(DAddr device_addr, u64 size);

    /// Re-dirties repacked vertex buffers whose source data was written since they were bound.
    void RefreshRepackedVertexBuffers();

    void InlineMemoryImplementation(DAddr dest_address, size_t copy_size,
                                    std::span<const u8> inlined_buffer);

    Tegra::MaxwellDeviceMemoryManager& device_memory;

    Common::SlotVector<Buffer> slot_buffers;
#ifdef DUFOLIUM_LEGACY
    static constexpr size_t TICKS_TO_DESTROY = 6;
#else
    static constexpr size_t TICKS_TO_DESTROY = 8;
#endif
    DelayedDestructionRing<Buffer, TICKS_TO_DESTROY> delayed_destruction_ring;
    struct GpuSentencedBuffer {
        u64 tick{};
        u64 bytes{};
        Buffer buffer{};
    };
    std::deque<GpuSentencedBuffer> gpu_sentenced_buffers;
    u64 gpu_sentenced_buffer_bytes{};

    const Tegra::Engines::Maxwell3D::DrawManager::IndirectParams* current_draw_indirect{};

    u32 last_index_count = 0;

    u32 enabled_vertex_buffers_mask = 0;
    u32 stale_vertex_buffers_mask = 0;
    u64 vertex_buffers_serial = 0;
    std::array<Binding, 32> v_buffer{};

    /// The range each geometry slot last scanned for uploads (SynchronizeGeometryBuffer).
    struct GeometrySync {
        BufferId buffer_id{};
        DAddr device_addr{};
        u32 size{};
        u64 deletions{};
    };
    std::array<GeometrySync, NUM_VERTEX_BUFFERS + 1> geometry_syncs{};
    /// DUFOLIUM_PERF_STORAGE_SYNC_MEMO: the same for graphics storage bindings, in the tracker's
    /// remaining watch slots (shared by hash; the stored key keeps a collision from passing).
    static constexpr u32 FirstStorageSyncSlot = NUM_VERTEX_BUFFERS + 1;
    static constexpr u32 NumStorageSyncSlots = 64 - FirstStorageSyncSlot;
    std::array<GeometrySync, NumStorageSyncSlots> storage_syncs{};
    struct StorageSyncStats {
        u64 syncs{};
        u64 skipped{};
        u64 verify_mismatches{};
    } storage_sync_stats;
    /// Returns whether it skipped the scan.
    bool SynchronizeStorageBuffer(size_t stage, u32 index, BufferId buffer_id, DAddr device_addr,
                                  u32 size);
    /// DUFOLIUM_PERF_DRAW_KEEP: the buffer a binding slot last touched in the LRU, and in which
    /// frame (TouchBufferOnce).
    struct TouchMemo {
        u64 frame{~u64{0}};
        BufferId buffer_id{};
        u64 deletions{}; ///< buffer_deletions then: the id may be another buffer's since
    };
    std::array<TouchMemo, NUM_VERTEX_BUFFERS> vertex_touches{};
    std::array<std::array<TouchMemo, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES> uniform_touches{};
    void TouchBufferOnce(TouchMemo& memo, Buffer& buffer, BufferId buffer_id) noexcept;
    /// DUFOLIUM_PERF_DRAW_KEEP: FindBuffer's recent results by caching page.
    struct FindMemo {
        u64 page{~u64{0}};
        u64 deletions{}; ///< buffer_deletions then
        DAddr begin{};
        DAddr end{};
        BufferId buffer_id{};
        bool sparse_compatible{};
    };
    std::array<FindMemo, 256> find_memos{};
    /// DUFOLIUM_PERF_DRAW_KEEP: storage ranges VirtualRangeCache found in one segment
    /// (ResolveMultiRangeStorage).
    struct SingleRangeMemo {
        const Tegra::MemoryManager* memory{};
        u64 map_serial{};
        GPUVAddr gpu_addr{};
        u32 size{};
    };
    std::array<SingleRangeMemo, 64> single_ranges{};
    /// Counts DeleteBuffer calls: a buffer id older than this count may have been freed or reused.
    u64 buffer_deletions = 0;
    /// For the 10 s "Buffers created" line.
    struct CreateStats {
        u64 creates{};
        u64 bytes{};
        u64 without_overlap{};
        u64 overlaps_joined{};
        u64 cut{};
        u64 same_begin_again{}; ///< Created at a start address a buffer was created at before
        u64 deletions_logged{};
        std::array<u64, 4096> seen_begin{}; ///< Direct-mapped by page: start addresses seen
    };
    CreateStats create_stats;
    /// PERF-27 (DUFOLIUM_PERF_MARK_ONCE): bumped by every path that changes what a GPU-written
    /// mark set up (downloads taken, committed or written back, CPU writes, inline data, buffer
    /// deletion). A compute storage buffer mark is skipped only when the same (buffer, range) was
    /// marked in the same submission with no bump since.
    mutable u64 mark_once_generation = 0;
    struct MarkOnce {
        BufferId buffer_id{};
        DAddr device_addr{};
        u32 size{};
        u64 tick{};
        u64 generation{};
    };
    std::array<MarkOnce, 32> mark_once_recent{};
    size_t mark_once_next = 0;
    struct GeometryStats {
        u64 syncs{};
        u64 syncs_skipped{};
        u64 verify_mismatches{};
    } geometry_stats;

    boost::container::small_vector<BufferCopy, 4> upload_copies;

    MemoryTracker memory_tracker;
    Common::RangeSet<DAddr> uncommitted_gpu_modified_ranges;

    /// Whether GPU-written buffer ranges are copied back to guest memory at the next fence;
    /// otherwise only when something flushes them (as below High GPU accuracy).
    /// Not for Switch 2 titles: title 1 had 250-330 MB/s copied back (a fence per compute
    /// dispatch, the fencing thread holding the buffer cache while it wrote them), while its CPU
    /// read GPU-written memory at most 64 times in 200 s (counted with reactive flushing) and
    /// the native MME's DMA reads never touched those pages. Without them a fence costs ~1 us
    /// instead of ~5 and draw setup ~7% less. Titles whose guest side reads GPU-written buffer
    /// data through a path the buffer cache does not see still need them: another game's sky is black without, and on Android each of its writes
    /// next to that data downloaded a page and waited for the GPU (750 times a second).
    /// DUFOLIUM_BUFFER_DOWNLOADS=0/1 forces it.
    bool AsyncBufferDownloads() const {
        static const int forced = [] {
            const char* value = std::getenv("DUFOLIUM_BUFFER_DOWNLOADS");
            return value == nullptr ? -1 : (value[0] == '0' ? 0 : 1);
        }();
        if (forced >= 0) {
            return forced == 1;
        }
        static constexpr Common::TitleKey BufferTitleA{0xb8e0847b63e43e94ULL};
        static constexpr Common::TitleKey BufferTitleB{0x6b6076249a14a133ULL};
        const u64 program_id = Settings::GetCurrentProgramID();
        if (gpu_memory == nullptr || !gpu_memory->UsesNativeTiling()) {
            return true;
        }
        if (program_id == BufferTitleA || program_id == BufferTitleB) {
            DUFOLIUM_TITLE_PATH_ENGAGED("buffer downloads at fences");
            return true;
        }
        return false;
    }

    /// Whether a GPU write to this range is copied back at the next fence. Ranges the guest CPU
    /// has read (Preflushable, set by the first reactive flush) always are: later reads skip the
    /// flush and rely on these downloads, e.g. collision meshes skinned by compute shaders.
    bool DownloadsAtFence(DAddr device_addr, u64 size) noexcept {
        return AsyncBufferDownloads() || memory_tracker.IsRegionPreflushable(device_addr, size);
    }

    /// Queues a GPU write for download at the next fence where DownloadsAtFence holds. With only
    /// Preflushable marks, just the marked pages are queued: a write that covers one marked page
    /// of a large buffer would otherwise copy the whole buffer back at every fence.
    void QueueFenceDownload(DAddr device_addr, u64 size) {
        static const bool exact = [] {
            const char* value = std::getenv("DUFOLIUM_EXACT_PREFLUSH");
            return value == nullptr || value[0] != '0';
        }();
        if (AsyncBufferDownloads()) {
            uncommitted_gpu_modified_ranges.Add(device_addr, size);
            return;
        }
        if (!exact) {
            if (memory_tracker.IsRegionPreflushable(device_addr, size)) {
                uncommitted_gpu_modified_ranges.Add(device_addr, size);
            } else {
                ArmReadTraps(device_addr, size);
            }
            return;
        }
        const DAddr end = device_addr + size;
        u64 queued = 0;
        memory_tracker.ForEachPreflushableRange(device_addr, size, [&](DAddr begin, u64 length) {
            const DAddr lower = (std::max)(begin, device_addr);
            const DAddr upper = (std::min)(begin + length, end);
            if (lower < upper) {
                uncommitted_gpu_modified_ranges.Add(lower, upper - lower);
                queued += upper - lower;
            }
        });
        if (queued < size) {
            ArmReadTraps(device_addr, size);
        }
        if (Nx2DownloadTrace::g_enabled && queued != 0) [[unlikely]] {
            Nx2DownloadTrace::Queued(device_addr, size, queued);
        }
    }

    /// GPU writes that are not downloaded at fences: trap the guest CPU's next read of their
    /// pages, which flushes them on demand (or marks them Preflushable with preflushing enabled).
    void ArmReadTraps(DAddr device_addr, u64 size) {
        const DAddr begin = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
        const DAddr end = Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE);
        // Only the parts not armed yet: the core visits each page it is given, and a buffer the
        // GPU rewrites every frame is mostly still armed (the guest read a few of its pages).
        read_trapped_ranges.Arm(begin, end - begin, [this](DAddr part, u64 part_size) {
            device_memory.ArmReadTraps(part, part_size);
        });
    }

    ReadTrapTracker read_trapped_ranges;
    /// Ranges the guest CPU read after GPU writes. A read that must flush downloads the GPU
    /// writes in all of them, so the reads that usually follow it find nothing left to flush.
    Common::RangeSet<DAddr> cpu_read_ranges;
    bool download_cpu_read_ranges{};
    GpuModifiedRanges gpu_modified_ranges;
    std::deque<Common::RangeSet<DAddr>> committed_gpu_modified_ranges;

    // Async Buffers
    std::deque<std::optional<Async_Buffer>> async_buffers;
    std::deque<boost::container::small_vector<BufferCopy, 4>> pending_downloads;
    /// For each entry of pending_downloads: the ranges it still writes to guest memory when its
    /// fence pops. A write to a range after a download was taken removes it from that download
    /// (and every other pending one): its bytes are older than the write.
    std::deque<Common::RangeSet<DAddr>> pending_download_ranges;
    PendingCpuWrites pending_cpu_writes;
    std::optional<Async_Buffer> current_buffer;

    /// DUFOLIUM_READ_CHECK (1 in n read downloads): what a synchronous flush of
    /// the read would have copied, copied again in the same submission, to compare guest memory
    /// with once the download is written.
    struct ReadCheck {
        /// The bytes the read asked for, or the pages of an early download
        DAddr read_begin{};
        DAddr read_end{};
        bool early{};
        Async_Buffer staging{};
        /// src_offset: the device address copied; dst_offset: where it is in `staging`.
        boost::container::small_vector<BufferCopy, 4> copies;
        /// Replaced in guest memory since (ClearDownload): not compared.
        Common::RangeSet<DAddr> changed;
        /// Not in this download: an earlier one brings them, as the synchronous flush of its own
        /// read did. Guest memory may get newer bytes there after it lands, which the
        /// synchronous flushes would have kept too.
        Common::RangeSet<DAddr> kept;
        /// What guest memory held over `kept` right after those downloads landed (`landed`), at
        /// the offsets the copies have in `staging`.
        std::vector<u8> landed_bytes;
        Common::RangeSet<DAddr> landed;
        /// A check alone, its read's bytes all brought by other downloads: the bytes it compares,
        /// which its read waits for as for a download of its own.
        Common::RangeSet<DAddr> own;
    };
    struct ReadCheckTotals {
        u64 every{};      ///< Tests: check 1 in `every` read downloads, over DUFOLIUM_READ_CHECK
        u64 next{};       ///< Read downloads seen, for the sampling
        u64 checked{};    ///< Read downloads compared
        u64 compared{};   ///< Bytes compared
        u64 mismatched{}; ///< Bytes that differ from the synchronous copy
        /// Of mismatched, by who wrote the download to guest memory
        std::array<u64, static_cast<size_t>(VideoCore::AsyncReadback::Landing::Count)>
            mismatched_by_landing{};
        u64 uncovered{};  ///< Bytes a synchronous flush copies that no download brings
        u64 rewritten{};  ///< Kept bytes guest memory got anew after their download landed
        u64 logged{};     ///< Error lines so far (at most 16)
        u64 logged_rewrites{}; ///< Lines about rewritten bytes so far (at most 16)
        u64 reads_recorded{};  ///< Checks recorded with a read's download
        u64 alone_recorded{};  ///< Checks recorded alone (other downloads bring the read's bytes)
        u64 early_recorded{};  ///< Checks recorded with an early download
        u64 last_log{};
    };
    ReadCheckTotals read_check{};
    static u64 ReadCheckEvery() {
        return VideoCore::AsyncReadback::ReadCheckEvery();
    }
    void CheckReadDownload(const ReadCheck& check, const Common::RangeSet<DAddr>& cpu_written,
                           VideoCore::AsyncReadback::Landing landing);
    [[nodiscard]] bool ReadChecks() const {
        return read_check.every != 0 || ReadCheckEvery() != 0;
    }
    /// A download landed `written`, but for the guest CPU writes collected then (`cpu_written`):
    /// what guest memory holds now over a later check's `kept`.
    void NoteLandedBytes(ReadCheck& check, const Common::RangeSet<DAddr>& written,
                         const Common::RangeSet<DAddr>& cpu_written);

    /// A DownloadMemoryForRead: its copies, and what is left of them to do once the host GPU has
    /// run them.
    struct ReadDownload {
        u64 tick{}; ///< The submission with the copies
        Async_Buffer staging{};
        /// src_offset: the device address copied; dst_offset: where it is in `staging`.
        boost::container::small_vector<BufferCopy, 4> copies;
        /// Still to write to guest memory: a newer value there (ClearDownload) takes its bytes
        /// out. A newer GPU write doesn't: until a download of its own lands, guest memory is to
        /// hold what a synchronous flush would have left.
        Common::RangeSet<DAddr> write_ranges;
        /// No longer GPU-modified once written: a newer GPU write (MarkWrittenBuffer) or value in
        /// guest memory takes its bytes out.
        Common::RangeSet<DAddr> clean_ranges;
        /// DUFOLIUM_READ_RUN: the adjacent pages a read run copied speculatively. Never counted as
        /// coverage (read_download_ranges): they may be dropped at landing.
        std::optional<Common::RangeSet<DAddr>> speculative_clean_ranges;
        std::unique_ptr<ReadCheck> check; ///< DUFOLIUM_READ_CHECK
        size_t first_extra_copy{}; ///< DUFOLIUM_READ_RUN: copies from here on are speculative
        /// Recorded right after a GPU write, before any read (RecordEarlyDownloads)
        bool early{};
    };
    /// Oldest first, and written to guest memory in that order: none lands over newer bytes.
    std::deque<ReadDownload> read_downloads;
    /// DUFOLIUM_READ_RUN: pages a read run may add (set only with the switch on)
    std::function<bool(DAddr, u64)> read_run_page_allowed;
    /// All the read downloads' clean_ranges (they don't overlap): GPU-modified bytes already on
    /// their way, which later reads wait for rather than download again.
    Common::RangeSet<DAddr> read_download_ranges;

    /// DUFOLIUM_READ_CHECK: the bytes early downloads brought to a page's guest memory, and
    /// what guest memory held there as they landed, until newer downloaded bytes or values replace
    /// them. The read they serve compares them with the GPU's bytes then: a GPU write in between
    /// that took nothing out of them shows.
    struct EarlyLanded {
        Common::RangeSet<DAddr> bytes;
        std::vector<u8> as_landed; ///< The page, DEVICE_PAGESIZE bytes
    };
    std::unordered_map<DAddr, EarlyLanded> early_landed;
    /// DUFOLIUM_READ_CHECK: an upload sends guest memory's bytes to the buffer. Where they
    /// are no longer what an early download landed, the guest wrote there since, and landed bytes
    /// are no longer GPU-modified, so that write may never have reached WriteMemory. The buffer
    /// then holds it while guest memory may hold the landed value again: no read compares those
    /// bytes, as a synchronous flush would not download them.
    void ForgetUploadedEarlyLanded(DAddr device_addr, u64 size) {
        if (!early_landed.empty()) {
            ForgetRewrittenEarlyLanded(device_addr, size);
        }
    }
    void ForgetRewrittenEarlyLanded(DAddr device_addr, u64 size);
    /// Whether an early download serves this read: in check mode it flushes (and is compared).
    [[nodiscard]] bool EarlyDownloadServes(DAddr device_addr, u64 size) const;
    void NoteEarlyLanded(const ReadDownload& download, const Common::RangeSet<DAddr>& cpu_written);
    /// Calls func(begin, end, the bytes as they landed) for what early downloads brought to
    /// [device_addr, device_addr + size) that no GPU write changed since, which a read takes:
    /// a later read compares only what lands after it.
    template <typename Func>
    void TakeEarlyLanded(DAddr device_addr, u64 size, Func&& func);
    void ForgetEarlyLanded(DAddr device_addr, u64 size);

    /// A page the guest CPU read GPU writes from. Switch 2 titles read compute results back every
    /// frame, milliseconds after the dispatch that wrote them: a download recorded at the read
    /// waits for all the GPU work recorded in between. Pages read after each of their writes get
    /// their download recorded right behind the write instead (RecordEarlyDownloads), which the
    /// read finds landed or on its way (GetFlushArea: in_flight).
    struct ReadBackPage {
        DAddr page{};
        u64 last_read{};     ///< read_back_reads at its last read of a write (eviction)
        u16 reads{};         ///< Writes in a row the guest read, up to EarlyAfterReads
        u16 unread_writes{}; ///< GPU writes since its last read
        bool written{};      ///< A GPU write since its last read
    };
    /// Reads of a page's writes in a row before its writes get early downloads.
    static constexpr u16 EarlyAfterReads = 2;
    /// Writes in a row without a read that stop them.
    static constexpr u16 MaxUnreadWrites = 4;
    static constexpr size_t MaxReadBackPages = 64;
    /// Early download bytes a frame, and early downloads not yet in guest memory: past them, reads
    /// flush on demand.
    static constexpr u64 EarlyBytesPerFrame = 1_MiB;
    static constexpr u32 MaxPendingEarlyDownloads = 32;
    std::vector<ReadBackPage> read_back_pages; ///< Sorted by page
    /// The first and last page read_back_pages ever spanned since its last growth
    /// (MayBeReadBackPage), set under `mutex`: never narrower than the pages it holds.
    std::atomic<DAddr> read_back_first{~DAddr{0}};
    std::atomic<DAddr> read_back_last{0};
    /// NoteReportPending's results not yet written, oldest first.
    struct PendingReport {
        DAddr addr;
        u64 size;
        bool rewritten; ///< A GPU write over it since the report
    };
    std::vector<PendingReport> pending_reports;
    /// Pages to download once the work writing them is recorded.
    boost::container::small_vector<DAddr, 8> early_pages;
    u64 read_back_reads{};
    u64 early_bytes_this_frame{};
    u32 pending_early_downloads{};
    u32 early_landing_checks{};

    std::deque<Async_Buffer> async_buffers_death_ring;
    /// Staging memory held by async_buffers, whose fences have not popped yet.
    u64 async_download_bytes = 0;

    size_t immediate_buffer_capacity = 0;
    Common::ScratchBuffer<u8> immediate_buffer_alloc;
    std::vector<u8> guest_uint8_indices;

    struct LRUItemParams {
        using ObjectType = BufferId;
        using TickType = u64;
    };
    Common::LeastRecentlyUsedCache<LRUItemParams> lru_cache;
    VirtualRangeCache virtual_ranges;
    std::vector<MultiRangeSegment> graphics_segments;
    std::vector<MultiRangeSegment> compute_segments;

    /// Bind memos (DUFOLIUM_BIND_MEMO): a memo is good while its epoch equals binding_epoch,
    /// which changes whenever a buffer is created, joined or deleted, or the inline index
    /// buffer is replaced. 0 never matches.
    u64 binding_epoch = 1;
    struct UniformBindMemo {
        u64 epoch{};
        u64 map_serial{};
        size_t as_id{};
        const void* channel{};
        GPUVAddr gpu_addr{};
        DAddr device_addr{};
        u32 size{};
    };
    std::array<std::array<UniformBindMemo, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES>
        uniform_bind_memo{};
    struct StorageBindingMemo {
        u64 epoch{};
        u64 map_serial{};
        size_t as_id{};
        const void* channel{};
        DAddr device_addr{};
        GPUVAddr gpu_addr{};
        u32 size{};
        bool is_written{};
        BufferId buffer_id{};
    };
    std::array<std::array<StorageBindingMemo, NUM_STORAGE_BUFFERS>, NUM_STAGES + 1>
        storage_binding_memo{};
    u64 frame_tick = 0;
    std::vector<BufferId> frame_created_buffers;
    /// DUFOLIUM_TABLE_POINTER_TRACE: last table entry and size bound per table pointer slot.
    std::unordered_map<u64, std::pair<GPUVAddr, u32>> traced_table_pointers;
    u64 total_used_memory = 0;
    u64 buffer_bytes = 0; ///< The buffers' own size (total_used_memory may be the device's)
    u64 minimum_memory = 0;
    u64 critical_memory = 0;
    /// Buffer bytes at which titles with native tiling collect, and collect aggressively
    /// (DUFOLIUM_TEST_BUFFER_CACHE_MIB).
    u64 native_collect_bytes = 512_MiB;
    u64 native_aggressive_bytes = 1_GiB;
    BufferId inline_buffer_id;
#ifdef DUFOLIUM_LEGACY
    bool immediately_free = false;
#endif

    // Covers the device address space (MaxwellDeviceTraits::device_virtual_bits).
    std::array<BufferId, ((1ULL << 36) >> CACHING_PAGEBITS)> page_table;
    Common::ScratchBuffer<u8> tmp_buffer;

    /// A command list page (Nx2CopyListPages): the GPU writes noted to it and the last copy.
    using Nx2Staging = decltype(std::declval<Runtime&>().DownloadStagingBuffer(size_t{}, true));
    struct Nx2ListPage {
        u64 writes{};      ///< GPU writes noted to the page
        u64 copy_writes{}; ///< `writes` when the copy was made: the copy is current while equal
        u64 copy_tick{};   ///< GPU tick that completes the copy
        /// `writes` when the front last flushed the page: guest memory holds it while equal
        u64 synced_writes{~u64{0}};
        u32 copy_begin{};  ///< Bytes of the page the copy holds (a buffer can end inside it)
        u32 copy_end{};
        /// Written outside a compute dispatch or a DMA copy (a draw's storage writes) at least
        /// once: the front can't tell from what it sent which draws write the page, so it reads
        /// no copy. A draw's writes reach a pushbuffer fetch only after a host-level wait, so
        /// the page's lists read guest memory once the back ran the work before the last such
        /// wait and no write came since the front flushed the page (Nx2ReadListCopy).
        bool draw_written{};
        std::optional<Nx2Staging> copy;
    };
    std::mutex nx2_list_mutex; ///< nx2_list_pages: the split's front reads the copies
    std::unordered_map<DAddr, Nx2ListPage> nx2_list_pages;
    /// Copies replaced while the GPU may still write them: freed once it is past their tick.
    std::vector<std::pair<u64, Nx2Staging>> nx2_retired_list_copies;
    boost::container::small_vector<std::pair<BufferId, DAddr>, 8> nx2_list_copy_requests;
    bool nx2_collect_list_copies{};
};

} // namespace VideoCommon
