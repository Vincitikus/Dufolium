// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include "common/common_types.h"
#include "common/scratch_buffer.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Tegra {
class MemoryManager;
}

namespace Vulkan {

[[nodiscard]] bool ZetaTraceActive() noexcept;
[[nodiscard]] bool ZetaTraceShouldLog(u32 width, u32 height) noexcept;
[[nodiscard]] u64 ZetaTraceFrame() noexcept;
void ZetaTraceLog(GPUVAddr zeta, u32 width, u32 height, u32 format, u32 samples,
                  std::string_view op, std::string_view extra = {});

class Device;
class ImageView;
class MemoryAllocator;
class Sampler;
class Scheduler;

/// When FrameDump captures, and whether it reads the sampled textures back. Kept apart from the
/// Vulkan side so it can be tested on its own.
class FrameDumpSchedule {
public:
    enum class Step { None, Start, Finish };

    /// DUFOLIUM_FRAME_DUMP_AT: seconds after boot ("45"), a frame number ("2700f"), or "file" to
    /// capture each time `trigger_file` appears; the file is removed after each capture.
    /// DUFOLIUM_FRAME_DUMP_SAMPLED reads back both the sampled textures and the bound buffers.
    void Configure(std::string_view at, std::filesystem::path trigger_file, bool sampled);
    /// Captures the next frame for the debug server, which is told `id`. False while a capture
    /// runs.
    bool Arm(bool sampled, bool buffers, u64 id);
    /// Once per presented frame: whether a capture starts with the next frame or has ended.
    Step Tick(double elapsed_seconds);
    /// The capture Tick started could not begin.
    void Abort();

    [[nodiscard]] bool Capturing() const noexcept {
        return capturing;
    }
    [[nodiscard]] bool Sampled() const noexcept {
        return sampled;
    }
    /// Whether the uniform and storage buffers and dispatch group counts are recorded.
    [[nodiscard]] bool Buffers() const noexcept {
        return buffers;
    }
    [[nodiscard]] u64 Frame() const noexcept {
        return frame;
    }
    /// The debug server request being captured, 0 for DUFOLIUM_FRAME_DUMP's own capture.
    [[nodiscard]] u64 CaptureId() const noexcept {
        return capture_id;
    }
    /// Whether the running capture was started by `trigger_file` rather than Arm.
    [[nodiscard]] bool FileTriggered() const noexcept {
        return file_capture;
    }

private:
    void SetCapturing(bool value);

    bool enabled{};
    bool sampled{};
    bool buffers{};
    bool capturing{};
    bool done{};
    bool file_trigger_mode{};
    bool file_capture{};
    std::filesystem::path trigger_file;
    u64 trigger_frame{~0ULL};
    double trigger_seconds{std::numeric_limits<double>::infinity()};
    u64 frame{};
    u64 capture_id{};
};

/// Whether pipelines keep the textures each draw and dispatch samples: only while a capture that
/// reads them back runs, so other frames skip the copies.
[[nodiscard]] bool RecordingSampledTextures() noexcept;
/// DUFOLIUM_WATCH_PIPELINE=<pipeline hash> (DUF-166 C): that graphics pipeline records its sampled
/// textures on every draw (and skips the texture memo); 0 when unset.
[[nodiscard]] u64 WatchedPipelineHash() noexcept;
/// DUFOLIUM_WATCH_PIPELINE may list up to 8 comma-separated hashes (DUF-170 B).
[[nodiscard]] bool IsWatchedPipeline(u64 hash) noexcept;
/// DUFOLIUM_UNDEFINED_READS=1 (DUF-170 C): draws log the pipelines that sample an image left
/// undefined and not written since.
[[nodiscard]] bool UndefinedReadsWatch() noexcept;

/// DUFOLIUM_FRAME_DUMP=<dir> reads back one whole frame: the color targets of every pass, the
/// images written by every compute dispatch and the presented image. DUFOLIUM_FRAME_DUMP_AT picks
/// the frame, in seconds after boot ("45") or as a frame number ("2700f").
/// DUFOLIUM_FRAME_DUMP_SAMPLED=1 also reads back every texture a pass samples (3D and depth
/// included), once per pass, at the pass's end after its color targets, and the textures each compute
/// shader samples, once per shader, before its first dispatch, with each texture's sampler state,
/// and the uniform and storage buffers of every draw and dispatch, once per shader and binding, with
/// each dispatch's group counts. Readbacks are encoded and written on a worker thread so the
/// capture does not stall the game.
class FrameDump {
public:
    struct Sampled {
        u32 stage;
        u32 tic;
        ImageView* view;
        const Sampler* sampler;
    };

    /// A uniform or storage buffer binding. Its bytes come from guest memory, or from the host
    /// buffer when the GPU wrote the range and guest memory may be stale.
    struct BoundBuffer {
        u32 stage;
        bool storage;
        u32 index;
        bool written;
        GPUVAddr gpu_addr;
        u64 device_addr;
        u32 bound_size;
        u32 size;
        bool gpu_modified;
        VkBuffer host;
        u32 host_offset;
        std::vector<u8> guest;
    };

    explicit FrameDump(const Device& device, MemoryAllocator& memory_allocator,
                       Scheduler& scheduler);
    ~FrameDump();

    [[nodiscard]] bool Capturing() const noexcept {
        return schedule.Capturing();
    }

    [[nodiscard]] bool CapturingSampled() const noexcept {
        return schedule.Capturing() && schedule.Sampled();
    }

    [[nodiscard]] bool CapturingBuffers() const noexcept {
        return schedule.Capturing() && schedule.Buffers();
    }

    /// Reads back the textures of the current draw not yet seen in this pass. Returns true when
    /// copies were recorded, which ends the current render pass.
    bool NoteSampled(std::span<const Sampled> textures);
    /// Reads back the textures of the dispatch about to run not yet seen for this shader.
    void NoteDispatchSampled(u64 shader_hash, std::span<const Sampled> textures);
    /// Records the buffers of the current draw (shader hashes by program) or of the dispatch about
    /// to run not yet seen for their shader. Returns true when copies were recorded.
    bool NoteBuffers(bool compute, std::span<const u64> shader_hashes,
                     std::span<BoundBuffer> buffers);
    /// Records the group counts of the dispatch about to run.
    void NoteLaunch(u64 shader_hash, const std::array<u32, 3>& grid,
                    const std::array<u32, 3>& block, std::optional<GPUVAddr> indirect,
                    std::optional<std::array<u32, 3>> indirect_grid);

    /// Starts a pass when the framebuffer changes and captures the previous one.
    /// Returns true when copies were recorded, which ends the current render pass.
    bool BeginPass(const void* framebuffer, std::span<ImageView* const> colors,
                   ImageView* depth = nullptr);
    /// DUFOLIUM_DUMP_PASS_DRAWS (DUF-159 D): reads the current pass's targets back after a draw
    /// when the pass is the chosen one; true when it ended the render pass to do so.
    bool RecordStep();
    void NoteDraw(std::span<const u64> shader_hashes);
    /// A manifest line for the draw NoteDraw just counted: `fields` (JSON members: pipeline,
    /// path, stages, textures with their image IDs and addresses) with its pass and draw index.
    void NoteDrawDetail(std::string_view fields);
    /// Captures the current pass; returns true when copies were recorded.
    bool EndPass();
    void CaptureDispatch(u64 shader_hash, std::span<ImageView* const> written);
    void CapturePresent(ImageView& view);
    /// Waits for pending readbacks and writes them once they pass the staging budget.
    void DrainIfFull();
    void TickFrame();
    /// Captures the next frame into `directory` for the debug server, which is told `id` once
    /// the manifest is complete. Works without DUFOLIUM_FRAME_DUMP.
    void Arm(std::filesystem::path directory, bool sampled, bool buffers, u64 id);

    /// The address space the textures noted next live in, for the guest memory comparison.
    void SetGpuMemory(Tegra::MemoryManager* memory) noexcept {
        gpu_memory = memory;
    }

private:
    enum class DepthEncoding { None, Unorm16, Unorm24, Float32 };

    /// One level and layer of a sampled texture's guest memory, in the host's linear layout,
    /// compared with its readback (DUF-152 B).
    struct GuestCompare {
        Tegra::MemoryManager* memory;
        VideoCommon::ImageInfo info;
        GPUVAddr gpu_addr;
        u32 guest_size;
        s32 level;
        std::vector<u8> bytes;
        bool read{};
    };

    struct Target {
        u32 slot;
        VkImage image;
        VideoCore::Surface::PixelFormat format;
        u32 width;
        u32 height;
        u32 depth;
        s32 level;
        s32 layer;
        GPUVAddr gpu_addr;
        bool rescaled;
        bool msaa;
        DepthEncoding depth_encoding;
        /// Compressed formats: read back as stored, with no preview.
        u32 block_width{1};
        u32 block_height{1};
    };

    /// An image readback, or a buffer one (`raw`) of `bytes` bytes.
    struct Readback {
        vk::Buffer buffer;
        Target target;
        std::string name;
        std::string tags;
        bool raw{};
        size_t bytes{};
        u32 source_width{};
        u32 source_height{};
        u32 step{1};
        std::optional<GuestCompare> compare;
    };

    /// Work for the writer thread: an image readback (`name` set), buffer bytes (`raw`), a
    /// finished manifest line, or the summary.
    struct Job {
        Target target{};
        std::string name;
        std::string tags;
        std::vector<u8> data;
        bool raw{};
        bool summary{};
        bool truncated{};
        u32 skipped_images{};
        u32 skipped_buffers{};
        u32 capped_sampled{};
        u32 sampled_compared{};
        u32 sampled_differ{};
    };

    /// Compares a sampled texture's readback with its guest memory and adds the result to `tags`.
    void CompareGuest(Readback& readback, std::span<const u8> data);

    /// A texture a draw sampled, read back when its pass ends, after the pass's render targets.
    struct PendingSampled {
        Target target;
        std::string name;
        std::string tags;
        std::optional<GuestCompare> compare;
    };

    /// `blocks`: compressed formats too, read back raw.
    std::optional<Target> MakeTarget(ImageView& view, u32 slot, bool blocks = false) const;
    /// The guest memory to compare a sampled texture with, or none with the reason in `tags`.
    std::optional<GuestCompare> MakeCompare(const ImageView& view, std::string& tags) const;
    /// Reads and unswizzles the compared level; false when the layout doesn't hold it.
    bool ReadGuest(GuestCompare& compare);
    static u32 TexelBytes(const Target& target);
    static int Decode(const Target& target, const u8* pixel, std::array<float, 4>& out);
    [[nodiscard]] bool ShouldRecordTarget(const Target& target) const;
    bool Record(const Target& target, std::string name, std::string tags, bool sampled = false,
                std::optional<GuestCompare> compare = std::nullopt);
    bool RecordSampled(const Sampled& texture, u32 index, std::string name, std::string tags);
    bool RecordBuffer(VkBuffer source, u32 offset, u32 size, std::string tags);
    void Drain();
    /// The host has less than the capture's floor available: the next readback is skipped.
    bool UnderFloor();
    void Enqueue(Job job);
    void WriterLoop();
    void Write(const Job& job);
    void WriteBuffer(const Job& job);
    void WriteFile(const std::string& name, std::span<const u8> data);
    void StopWriter();
    /// Joins the previous capture's writer and clears its per-capture state.
    void ResetCapture();

    const Device& device;
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;

    FrameDumpSchedule schedule;
    bool truncated{};
    /// Readbacks skipped under the floor this capture.
    u32 skipped_images{};
    u32 skipped_buffers{};
    /// Sampled textures and buffers left out past SAMPLED_CAP this capture.
    u32 capped_sampled{};
    /// Sampled textures compared with guest memory, and those that differ, this capture.
    u32 sampled_compared{};
    u32 sampled_differ{};
    Tegra::MemoryManager* gpu_memory{};
    Common::ScratchBuffer<u8> swizzle_scratch;
    std::vector<u8> unswizzle_scratch;
    std::filesystem::path directory;
    /// DUFOLIUM_FRAME_DUMP: holds the trigger file and one `frame-<N>` folder per file capture.
    std::filesystem::path root_directory;
    /// The debug server request the writer reports to, fixed when the capture starts.
    u64 report_id{};
    std::chrono::steady_clock::time_point start;

    std::ofstream manifest;
    std::vector<Readback> readbacks;
    size_t pending_bytes{};
    size_t recorded_bytes{};
    size_t written_bytes{};
    u32 sequence{};
    u32 images{};

    const void* pass_framebuffer{};
    std::vector<Target> pass_targets;
    std::vector<u64> pass_hashes;
    std::vector<std::pair<GPUVAddr, u32>> pass_sampled;
    std::vector<PendingSampled> pass_pending_sampled;
    /// (image address, format/level/layer) sampled depth images already read back this frame.
    std::vector<std::pair<GPUVAddr, u32>> sampled_depth_once;
    /// (compute shader hash, image address, format/level/layer) already read back this frame.
    std::vector<std::tuple<u64, GPUVAddr, u32>> dispatch_sampled;
    /// (shader hash, storage, binding index, device address, size) already recorded this frame.
    std::vector<std::tuple<u64, bool, u32, u64, u32>> seen_buffers;
    /// Content hashes of the buffer files written; writer thread only.
    std::vector<u64> written_buffers;
    u32 pass_index{};
    u32 pass_first_draw{};
    /// DUFOLIUM_DUMP_PASS_DRAWS=<pass index> or =0x<target address>: the pass read back after
    /// each of its draws (at most StepDrawsCap draws a capture).
    u32 step_pass_index{UINT32_MAX};
    u64 step_target_addr{};
    bool step_this_pass{};
    u32 step_draws{};
    u32 draws{};
    u32 dispatches{};

    std::thread writer;
    std::mutex queue_mutex;
    std::condition_variable queue_ready;
    std::condition_variable queue_room;
    std::deque<Job> queue;
    /// Bytes of readback data in `queue` and in the job the writer holds.
    size_t queued_bytes{};
    bool stop_writer{};
    u32 min_depth_side{};
    u32 capture_step{1};
};

} // namespace Vulkan
