// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <iterator>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

#include "common/thread_worker.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/evicted_pointer_slots.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/pipeline_build.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/vk_buffer_cache.h"
#include "video_core/renderer_vulkan/vk_descriptor_buffer.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_pipeline_library.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCore {
class ShaderNotify;
}

namespace Vulkan {

struct GraphicsPipelineCacheKey {
    std::array<u64, 6> unique_hashes;
    FixedPipelineState state;

    size_t Hash() const noexcept;

    bool operator==(const GraphicsPipelineCacheKey& rhs) const noexcept;

    bool operator!=(const GraphicsPipelineCacheKey& rhs) const noexcept {
        return !operator==(rhs);
    }

    size_t Size() const noexcept {
        return sizeof(unique_hashes) + state.Size();
    }
};
static_assert(std::has_unique_object_representations_v<GraphicsPipelineCacheKey>);
static_assert(std::is_trivially_copyable_v<GraphicsPipelineCacheKey>);
static_assert(std::is_trivially_constructible_v<GraphicsPipelineCacheKey>);

/// PERF-60 (a test), DUFOLIUM_PERF_A2C_1X: alpha-to-coverage on single-sample targets.
/// 0 keeps Vulkan's (a hard 0.5 cut on Adreno), 1 turns it off, 2 turns it off and dithers alpha
/// in the fragment shader as Maxwell does. Read once.
[[nodiscard]] int AlphaToCoverageSingleSampleMode();

/// Whether this key's alpha-to-coverage is replaced under PERF-60.
[[nodiscard]] inline bool ReplacesAlphaToCoverage(const GraphicsPipelineCacheKey& key) {
    return key.state.alpha_to_coverage_enabled != 0 &&
           key.state.msaa_mode.Value() == Tegra::Texture::MsaaMode::Msaa1x1 &&
           AlphaToCoverageSingleSampleMode() != 0;
}

} // namespace Vulkan

namespace std {
template <>
struct hash<Vulkan::GraphicsPipelineCacheKey> {
    size_t operator()(const Vulkan::GraphicsPipelineCacheKey& k) const noexcept {
        return k.Hash();
    }
};
} // namespace std

namespace Vulkan {

class Device;
class PipelineStatistics;
class RenderPassCache;
class RescalingPushConstant;
class RenderAreaPushConstant;
class Scheduler;

/// Mesh emulation on a device without VK_EXT_mesh_shader: the mesh program (stage 0) is built as
/// a compute shader that writes its output to a storage buffer, and this vertex shader draws it
/// (see Shader::Backend::SPIRV::EmitMeshEmulationVertex).
struct MeshEmulationSetup {
    std::vector<u32> vertex_spirv;
    u32 output_binding{};
    u32 block_words{};          ///< output words per mesh workgroup
    u32 max_primitives{};       ///< primitives per mesh workgroup
    u32 primitive_vertices{3};  ///< vertices per primitive: 1 points, 2 lines, 3 triangles
    // With a task program (stage 0, the mesh program at mesh_stage): its payload buffer and the
    // distribution pass's offsets and arguments (Shader::RuntimeInfo), and that pass's shader.
    bool has_task{};
    u32 mesh_stage{};
    u32 payload_stride{};
    u32 payload_binding{};
    u32 offsets_binding{};
    u32 args_binding{};
    std::vector<u32> distribution_spirv;
    // Output layout, for the readback diagnostics.
    u32 max_vertices{};
    u32 vertex_lines{};
    std::array<u32, 4> position_lines{~0U, ~0U, ~0U, ~0U}; ///< line of PositionX..W
};

/// What an evicted graphics pipeline needs to be built again without retranslating shaders.
struct KeptGraphicsStages {
    static constexpr size_t NUM_STAGES = Tegra::Engines::Maxwell3D::Regs::MaxShaderStage;

    std::array<std::vector<u8>, NUM_STAGES> spirv; ///< zstd, empty for absent stages
    std::array<std::unique_ptr<Shader::Info>, NUM_STAGES> infos;
    std::optional<MeshEmulationSetup> mesh_emulation;
    VideoCommon::EvictedPointerSlots::Slots mapped_pointers;
    bool split_stages{};

    [[nodiscard]] u64 Bytes() const noexcept;
};

/// The task draws' distribution pass: the same code and layout for every pipeline, built once.
struct MeshDistribution;

/// A graphics pipeline's Shader::Info per stage; an absent stage reads an empty one, as before.
/// DUFOLIUM_TEST_SHARED_STAGE_INFO (on by default): equal infos of present stages are one shared
/// immutable object (compared member by member), and absent stages share one empty object. "0":
/// the pipeline owns its five copies, as before.
class StageInfos {
public:
    static constexpr size_t NUM_STAGES = Tegra::Engines::Maxwell3D::Regs::MaxShaderStage;

    class Iterator {
    public:
        using iterator_concept = std::forward_iterator_tag;
        using iterator_category = std::forward_iterator_tag;
        using value_type = Shader::Info;
        using difference_type = std::ptrdiff_t;
        using reference = const Shader::Info&;
        using pointer = const Shader::Info*;

        Iterator() = default;
        explicit Iterator(const Shader::Info* const* slot_) noexcept : slot{slot_} {}
        reference operator*() const noexcept {
            return **slot;
        }
        pointer operator->() const noexcept {
            return *slot;
        }
        Iterator& operator++() noexcept {
            ++slot;
            return *this;
        }
        Iterator operator++(int) noexcept {
            Iterator before = *this;
            ++slot;
            return before;
        }
        bool operator==(const Iterator&) const = default;

    private:
        const Shader::Info* const* slot{};
    };

    StageInfos();

    /// Takes the stages' infos (null: absent). `hashes`: the key's program hashes.
    void Assign(const std::array<const Shader::Info*, NUM_STAGES>& infos,
                const std::array<u64, 6>& hashes);

    [[nodiscard]] const Shader::Info& operator[](size_t stage) const noexcept {
        return *slots[stage];
    }
    [[nodiscard]] Iterator begin() const noexcept {
        return Iterator{slots.data()};
    }
    [[nodiscard]] Iterator end() const noexcept {
        return Iterator{slots.data() + NUM_STAGES};
    }
    /// A copy of all five, for code that takes them as one contiguous list (build time only).
    [[nodiscard]] std::unique_ptr<std::array<Shader::Info, NUM_STAGES>> Full() const;

    /// Owned copies (none when shared).
    [[nodiscard]] const std::array<Shader::Info, NUM_STAGES>* Owned() const noexcept {
        return owned.get();
    }

    /// DUFOLIUM_TEST_SHARED_STAGE_INFO: one line on the shared infos every 10 s. GPU thread.
    static void TickShared();

private:
    std::array<const Shader::Info*, NUM_STAGES> slots{};
    std::unique_ptr<std::array<Shader::Info, NUM_STAGES>> owned;
    std::array<std::shared_ptr<const Shader::Info>, NUM_STAGES> shared;
};

/// DUFOLIUM_TEST_PIPELINE_HEAP_METER: bytes of live graphics pipelines, by part (summed).
struct PipelineHeapParts {
    u64 pipelines{};
    u64 building{};          ///< Not built yet: SPIR-V lists not read
    u64 stage_infos_inline{}; ///< The Shader::Info objects themselves
    u64 stage_infos_heap{};  ///< Their descriptor lists spilled to the heap, handle programs
    u64 present_stages{};
    u64 info_map_entries{};  ///< Entries of the infos' maps (their nodes are heap, not counted)
    u64 descriptor_vectors{}; ///< sampled_images, delta lists, last descriptor payload
    u64 binding_memos{};
    u64 texture_memo{};
    u64 transitions{};
    u64 allocators{};        ///< The pipeline's own descriptor allocators (chunks, ticks)
    u64 spirv{};             ///< SPIR-V kept until build, and compressed after it
    u64 pointer_slots{};
    u64 fast_twins{};        ///< Built with a fast-linked pipeline still alive beside it
};

class GraphicsPipeline {
    static constexpr size_t NUM_STAGES = Tegra::Engines::Maxwell3D::Regs::MaxShaderStage;

public:
    /// Record: a draw's split pipeline, added to pipelines.bin once its SPIR-V exists with the
    /// answers variants its stages used. Boot: a recorded one built before the game starts, on
    /// the calling thread, its libraries first, then the optimized pipeline (DUF-115).
    enum class SplitBuild : u8 { Draw, Record, Boot };

    explicit GraphicsPipeline(
        Scheduler& scheduler, BufferCache& buffer_cache, TextureCache& texture_cache,
        vk::PipelineCache& pipeline_cache, VideoCore::ShaderNotify* shader_notify,
        const Device& device, DescriptorPool& descriptor_pool,
        GuestDescriptorQueue& guest_descriptor_queue,
        DescriptorBufferRing& descriptor_buffer_ring, Common::ThreadWorker* worker_thread,
        PipelineStatistics* pipeline_statistics, RenderPassCache& render_pass_cache,
        const GraphicsPipelineCacheKey& key, std::array<std::vector<u32>, NUM_STAGES> stages,
        const std::array<const Shader::Info*, NUM_STAGES>& infos,
        std::function<std::array<std::vector<u32>, NUM_STAGES>()> emit_stages = {},
        std::optional<MeshEmulationSetup> mesh_emulation = std::nullopt,
        bool prioritize_build = false, PipelineLibraries* libraries = nullptr,
        u64 vertex_native_key = 0, u64 fragment_native_key = 0, bool split_stages = false,
        SplitBuild split_build = SplitBuild::Draw, std::array<u64, 2> record_variants = {});
    ~GraphicsPipeline();

    static std::chrono::nanoseconds TakeHoldTime() noexcept;
    /// Draws held for unbuilt pipelines this session (never reset).
    static std::chrono::nanoseconds HoldTimeTotal() noexcept;

    bool HasDynamicVertexInput() const noexcept { return key.state.dynamic_vertex_input; }
    /// DUFOLIUM_BINDLESS_FALLBACK_METER: bit per stage whose shader binds bindless samples
    /// through the legacy handle fallback, and that stage's shader info.
    [[nodiscard]] u32 BindlessFallbackStages() const noexcept { return bindless_fallback_stages; }
    /// DUFOLIUM_TEST_PIPELINE_HEAP_METER: adds this pipeline's bytes by part. GPU thread.
    void AddHeapParts(PipelineHeapParts& parts);

    [[nodiscard]] const Shader::Info& StageInfo(size_t stage) const noexcept {
        return stage_infos[stage];
    }
    const std::array<u64, 6>& ShaderHashes() const noexcept {
        return key.unique_hashes;
    }
    const GraphicsPipelineCacheKey& Key() const noexcept {
        return key;
    }
    u64 CensusHash() const noexcept {
        return census_hash;
    }

    struct SampledImage {
        u32 stage;
        u32 tic;
        VideoCommon::ImageViewId id;
        VideoCommon::SamplerId sampler;
    };

    /// The sampled textures of the last configured draw, kept while a sampled frame dump runs.
    std::span<const SampledImage> SampledImages() const noexcept {
        return sampled_images;
    }

    bool SupportsAlphaToCoverage() const noexcept {
        return fragment_has_color0_output;
    }

    bool SupportsAlphaToOne() const noexcept {
        return fragment_has_color0_output;
    }

    /// Color components of a render target the fragment shader writes, as VkColorComponentFlags
    VkColorComponentFlags ColorOutputMask(size_t render_target) const noexcept {
        return (color_output_mask >> (render_target * 4)) & 0xF;
    }

    /// Color components the fragment shader writes, 4 bits per render target
    u32 ColorOutputMask() const noexcept {
        return color_output_mask;
    }

    bool UsesExtendedDynamicState() const noexcept {
        return key.state.extended_dynamic_state != 0;
    }

    /// Switch 2 task/mesh pipeline: drawn with vkCmdDrawMeshTasksEXT.
    [[nodiscard]] bool IsMeshPipeline() const noexcept {
        return stage_infos[0].is_task || stage_infos[0].is_mesh;
    }

    /// Mesh pipeline drawn through the compute emulation (MeshEmulationSetup).
    [[nodiscard]] bool IsEmulatedMesh() const noexcept {
        return mesh_emulation.has_value();
    }

    /// Output bytes the emulation needs for one mesh workgroup.
    [[nodiscard]] u64 MeshEmulationBlockBytes() const noexcept {
        return mesh_emulation ? u64{mesh_emulation->block_words} * 4 : 0;
    }

    /// Vertices of the emulation's point, line or triangle list for one mesh workgroup.
    [[nodiscard]] u32 MeshEmulationVerticesPerGroup() const noexcept {
        return mesh_emulation ? mesh_emulation->max_primitives * mesh_emulation->primitive_vertices
                              : 0;
    }

    /// The emulation's setup (output layout), or null.
    [[nodiscard]] const MeshEmulationSetup* MeshEmulation() const noexcept {
        return mesh_emulation ? &*mesh_emulation : nullptr;
    }

    /// The emulation's output buffer and workgroup count for the next Configure.
    void SetMeshEmulationOutput(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
                                u32 groups) noexcept {
        mesh_output_buffer = buffer;
        mesh_output_offset = offset;
        mesh_output_size = size;
        mesh_groups = groups;
    }

    struct MeshEmulationBuffer {
        VkBuffer buffer{};
        VkDeviceSize offset{};
        VkDeviceSize size{};
    };
    /// With a task program: the task payload, offset and argument buffers, the arena counter,
    /// and the words of the output arena (the draw's group count is the task's).
    void SetMeshEmulationTaskBuffers(const MeshEmulationBuffer& payload,
                                     const MeshEmulationBuffer& offsets,
                                     const MeshEmulationBuffer& args,
                                     const MeshEmulationBuffer& counter,
                                     u32 capacity_words) noexcept {
        mesh_task_buffers = {payload, offsets, args, counter};
        mesh_capacity = capacity_words;
    }

    [[nodiscard]] bool MeshEmulationHasTask() const noexcept {
        return mesh_emulation && mesh_emulation->has_task;
    }

    [[nodiscard]] u32 MeshEmulationPayloadStride() const noexcept {
        return mesh_emulation ? mesh_emulation->payload_stride : 0;
    }
    GraphicsPipeline& operator=(GraphicsPipeline&&) noexcept = delete;
    GraphicsPipeline(GraphicsPipeline&&) noexcept = delete;

    GraphicsPipeline& operator=(const GraphicsPipeline&) = delete;
    GraphicsPipeline(const GraphicsPipeline&) = delete;

    void AddTransition(GraphicsPipeline* transition);

    bool Configure(bool is_indexed) {
        return configure_funcs.whole(this, is_indexed);
    }

    /// DUFOLIUM_NULL_RENDER (test): Configure's buffer side only (uniform state, storage and
    /// geometry buffers, stage buffers, the descriptor slots and texture handle words); no image
    /// views, render targets or recording.
    void ConfigureNullRender(bool is_indexed) {
        null_render_next = true;
        configure_funcs.whole(this, is_indexed);
    }

    [[nodiscard]] GraphicsPipeline* Next(const GraphicsPipelineCacheKey& current_key) noexcept {
        if (key == current_key) {
            return this;
        }
        const auto it{std::find(transition_keys.begin(), transition_keys.end(), current_key)};
        return it != transition_keys.end() ? transitions[std::distance(transition_keys.begin(), it)]
                                           : nullptr;
    }

    /// The frame the pipeline cache last handed this pipeline out (evicts long unused ones).
    void MarkUsed(u64 frame) noexcept {
        last_use_frame = frame;
        used = true;
    }

    [[nodiscard]] u64 LastUse() const noexcept {
        return last_use_frame;
    }

    /// Whether the cache has handed this pipeline out at all (frame 0 included), as opposed to a
    /// pipeline prebuilt from the disk cache that no draw has used yet.
    [[nodiscard]] bool WasUsed() const noexcept {
        return used;
    }

    [[nodiscard]] const VideoCommon::EvictedPointerSlots::Slots& MappedPointers() const noexcept {
        return mapped_pointers;
    }

    void SetMappedPointers(VideoCommon::EvictedPointerSlots::Slots slots) noexcept {
        mapped_pointers = std::move(slots);
    }

    /// Moves compressed stage SPIR-V and metadata for rebuild-after-eviction.
    [[nodiscard]] KeptGraphicsStages TakeKeptStages();

    /// Forgets the transitions, which may point to pipelines the cache evicted.
    void ClearTransitions() noexcept {
        transition_keys.clear();
        transitions.clear();
    }

    [[nodiscard]] bool WritesStorage() const noexcept {
        return writes_storage;
    }

    /// Writes storage images or image buffers (their images are marked modified when resolved).
    [[nodiscard]] bool WritesImages() const noexcept {
        return writes_images;
    }

    [[nodiscard]] bool IsBuilt() const noexcept {
        return build->IsBuilt();
    }

    /// Waits up to `timeout` for the build; true when built.
    [[nodiscard]] bool WaitBuilt(std::chrono::microseconds timeout) const {
        return build->WaitFor(timeout);
    }
    /// Waits for the build with no limit; if `may_build_now` and no worker has started it, it
    /// runs on this thread.
    void WaitBuilt(bool may_build_now) const {
        build->Wait(may_build_now);
    }

    [[nodiscard]] bool Failed() const noexcept {
        return build->Failed();
    }

    /// Moves a skipped draw's build to the front of the queue and marks it urgent for the driver
    /// gate (PipelineBuild::Prioritize).
    void PrioritizeBuild() const {
        if (libraries != nullptr && fast_build && !build->Started()) {
            // DUF-142: the full-path build waits for the library job; that job goes first.
            fast_build->Prioritize();
            return;
        }
        build->Prioritize();
    }

    /// Pipeline libraries (PipelineLibraries): whether draws may use a pipeline fast-linked from
    /// them until the optimized build is done. Mesh, mesh emulation, tessellation and geometry
    /// pipelines stay on the full path.
    [[nodiscard]] bool UsesLibraries() const noexcept {
        return libraries != nullptr;
    }

    [[nodiscard]] u64 VertexNativeKey() const noexcept {
        return vertex_native_key;
    }

    [[nodiscard]] u64 FragmentNativeKey() const noexcept {
        return fragment_native_key;
    }

    /// Whether the vertex and fragment stages have their own descriptor sets (SplitStages).
    [[nodiscard]] bool SplitStages() const noexcept {
        return split_stages;
    }

    /// The answers variants of the vertex and fragment stages a records build used; 0 otherwise.
    [[nodiscard]] const std::array<u64, 2>& RecordVariants() const noexcept {
        return record_variants;
    }

    [[nodiscard]] PipelineLibraries::LinkStages LinkStages() const noexcept {
        return {
            .native_keys = {vertex_native_key, fragment_native_key},
            .variants = record_variants,
            .layout_hashes = stage_layout_hashes,
        };
    }

    [[nodiscard]] bool FastLinked() const noexcept {
        return fast_ready.load(std::memory_order_acquire);
    }

    /// DUFOLIUM_TEST_FREE_FAST_LINK=1 (a test): once the optimized pipeline has drawn and the GPU
    /// finished the submission before it, the fast-linked pipeline is destroyed. GPU thread.
    /// True when it freed one.
    bool ReleaseFastLink();
    [[nodiscard]] static bool FreeFastLink();

    /// DUFOLIUM_TEST_DESCRIPTOR_IDLE_TRIM_S, on the scheduler's worker (recorded by the pipeline
    /// cache): gives the descriptor sets back and keeps the pipeline. Mesh-emulated pipelines and
    /// split layouts shared with other pipelines keep theirs.
    void TrimDescriptorSets() noexcept;

    void MarkBootKept() noexcept {
        boot_kept = true;
    }

    /// PERF-4 verify: 1 the boot build's SPIR-V matched the draw's, 2 it didn't.
    void SetBootVerify(u8 result) noexcept {
        boot_verify.store(result, std::memory_order_relaxed);
    }
    [[nodiscard]] u8 BootVerify() const noexcept {
        return boot_verify.load(std::memory_order_relaxed);
    }

    /// Where the pipeline a draw takes came from: "boot-kept" (a boot full-path build kept for
    /// play), "boot-link" or "stage-map" (linked from hashes a boot build kept), or "play".
    [[nodiscard]] const char* Origin() const noexcept {
        // DUFOLIUM_BOOT_PIPELINES_FOR_PLAY=2: a boot pipeline the draw's SPIR-V was checked against.
        switch (boot_verify.load(std::memory_order_relaxed)) {
        case 1:
            return "boot-verified";
        case 2:
            return "boot-mismatch";
        default:
            break;
        }
        if (boot_kept) {
            return "boot-kept";
        }
        if (!IsBuilt() && FastLinked()) {
            switch (link_origin.load(std::memory_order_relaxed)) {
            case 1:
                return "boot-link";
            case 2:
                return "stage-map";
            default:
                break;
            }
        }
        return "play";
    }

    /// GPU thread, at a draw whose pipeline isn't built: links it now when its stages' SPIR-V (or
    /// the hashes a boot build kept) is at hand and every library is kept, else queues the
    /// library job at the front (or moves it
    /// there). True when the fast-linked pipeline is ready.
    bool LinkForDraw();
    /// DUFOLIUM_TEST_IDLE_PIPELINES_S=<n> (a test, restart; 0 or unset: off).
    [[nodiscard]] static u64 IdlePipelineSeconds();
    /// DUFOLIUM_TEST_KEEP_EVICTED_SPIRV: bytes of SPIR-V kept for idle-evicted pipelines, which
    /// a draw builds again from it without translating; 0 = off. Also keeps it after each build.
    [[nodiscard]] static u64 KeepEvictedSpirvBytes();
    /// Bytes of zstd SPIR-V live pipelines keep now (DUFOLIUM_KEEP_SPIRV or the switch above).
    [[nodiscard]] static u64 KeptLiveBytes() noexcept;
    /// DUFOLIUM_TEST_IDLE_PIPELINES_COUNT_ONLY=1: the passes count and evict nothing.
    [[nodiscard]] static bool IdlePipelineCountOnly();

    /// DUFOLIUM_TEST_PVTMEM_REMAKE=<n> (off when unset or 0): the driver grows its private-memory
    /// buffer to the next power of two whenever a program needs more, and a grown-out size stays
    /// while any program made before the growth lives. With the switch on, the idle pass also
    /// evicts (once idle, drawn or not, boot-built or not) the pipelines whose mesh programs were
    /// made between the first and the last growth seen, at most n of them, so the older size can
    /// go. Needs DUFOLIUM_TEST_IDLE_PIPELINES_S and DUFOLIUM_TEST_PIPELINE_CACHE_REBASE.
    [[nodiscard]] static u32 PvtmemRemakeCap();
    /// Mesh program creates between the first and the last private-memory growth seen, as
    /// [first, end) of the create sequence; first == end when fewer than two growths were seen.
    struct PvtmemWindow {
        u64 first{};
        u64 end{};
        u32 growths{};
        u64 grown_bytes{};
    };
    [[nodiscard]] static PvtmemWindow ReadPvtmemWindow() noexcept;
    /// Called after the main pipeline cache object was replaced: from then on the driver's cache
    /// no longer holds the programs made before, so evicting their pipelines can free them.
    static void NotePvtmemCacheRebased() noexcept;
    [[nodiscard]] static bool PvtmemCacheRebased() noexcept;
    /// Create sequence of this pipeline's first mesh program (~0 when it has none or the switch
    /// is off). Read on the GPU thread only once IsBuilt().
    [[nodiscard]] u64 PvtmemSeq() const noexcept {
        return pvtmem_seq;
    }


    /// Waits for the fast-linked pipeline, running the library job on this thread when no worker
    /// has started it, and for the optimized build when the libraries can't serve it.
    void WaitUsable();

    /// Waits up to `timeout` for the fast-linked or the optimized pipeline; true when one is ready.
    [[nodiscard]] bool WaitUsableFor(std::chrono::microseconds timeout);

    /// Fast draw (nx2_fast_draw.h): whether draws can keep the image views and samplers the last
    /// captured Configure resolved. Handles computed at draw time are resolved on every draw.
    [[nodiscard]] bool TakesDeltaDraws() const noexcept {
        return delta_blocker == DeltaBlocker::None && delta_views_valid;
    }

    /// Why TakesDeltaDraws is false (diagnostics).
    enum class DeltaBlocker : u8 {
        None,
        WritesImages,
        Mesh,
        ComputedHandles,
        NotConfigured,
        Count,
    };
    [[nodiscard]] DeltaBlocker DeltaDrawBlocker() const noexcept {
        return delta_blocker != DeltaBlocker::None ? delta_blocker
               : delta_views_valid                 ? DeltaBlocker::None
                                                   : DeltaBlocker::NotConfigured;
    }

    /// Constant buffer slots per stage the pipeline reads texture and image handles from.
    [[nodiscard]] const std::array<u32, NUM_STAGES>& HandleConstantBuffers() const noexcept {
        return handle_constant_buffers;
    }

    /// Resolves and binds every buffer as Configure does (storage buffer addresses are read from
    /// the constant buffers again) and records the draw's descriptors with the image views,
    /// samplers and texture buffers the last captured Configure resolved. False when the draw
    /// can't be recorded, as for Configure.
    bool ConfigureDelta(bool is_indexed);

    /// The next Configure keeps the views and samplers it resolves for delta draws. With
    /// `verify`, it first compares them with the ones kept before; DeltaMismatch reports it.
    void CaptureNextDelta(bool verify) noexcept {
        capture_delta = true;
        verify_delta = verify;
    }
    [[nodiscard]] bool DeltaMismatch() const noexcept {
        return delta_mismatch;
    }

    /// Whether an image the kept views sample has an upload pending or a newer alias to copy in:
    /// ConfigureDelta prepares none, Configure does.
    [[nodiscard]] bool DeltaImagesChange() const noexcept;

    struct ConfigureFuncs {
        bool (*whole)(GraphicsPipeline*, bool){};
    };

    template <typename Spec>
    static ConfigureFuncs MakeConfigureSpecFunc() {
        return {
            .whole = [](GraphicsPipeline* pl, bool is_indexed) {
                return pl->ConfigureImpl<Spec>(is_indexed);
            },
        };
    }

    void SetEngine(Tegra::Engines::Maxwell3D* maxwell3d_, Tegra::MemoryManager* gpu_memory_) {
        maxwell3d = maxwell3d_;
        gpu_memory = gpu_memory_;
    }

private:
    template <typename Spec>
    bool ConfigureImpl(bool is_indexed);

    template <typename Spec>
    bool FlushDescriptorSources(const Tegra::Engines::Maxwell3D& engine,
                                Tegra::MemoryManager& memory);

    bool FlushIfGpuWritten(Tegra::MemoryManager& memory, GPUVAddr gpu_addr, u64 size);

    template <typename Spec>
    bool ConfigureNullRenderImpl(bool is_indexed);

    bool ConfigureDraw(const RescalingPushConstant& rescaling,
                       const RenderAreaPushConstant& render_are,
                       const Maxwell& regs);

    struct LibraryInputs;

    /// Builds the optimized pipeline from `modules`. With `libraries_in`, builds the libraries
    /// it lacks instead and fast-links fast_pipeline from them.
    void MakePipeline(VkRenderPass render_pass,
                      const std::array<vk::ShaderModule, NUM_STAGES>& modules,
                      LibraryInputs* libraries_in = nullptr);

    void Validate();

    /// Emits the deferred stages once, for whichever of the library job and the build needs them
    /// first. spirv_mutex must be held.
    void EmitSpirvLocked();

    /// Split stages: the two sets, their templates and allocators, and the pipeline layout.
    void CreateSplitLayouts(DescriptorPool& descriptor_pool);

    /// Split stages: the library layout of the vertex (set 0) or fragment (set 1) stage.
    VkPipelineLayout StageLibraryLayout(size_t set);

    /// The library job (`link_only`: the GPU thread's attempt at a draw, which neither emits
    /// SPIR-V nor builds libraries). True when fast_pipeline is ready. `in_build`: called from
    /// the optimized build itself (SplitBuild::Boot).
    bool BuildFromLibraries(bool link_only, bool in_build = false);
    bool VerifyBootLink(std::unique_lock<std::mutex>& spirv_lock,
                        const std::array<u64, 2>& boot_hashes, bool composed);

    /// SplitBuild::Record: adds the pipeline to pipelines.bin. Needs the SPIR-V.
    void RecordSplit();

    void RequestLibraryJob();

    /// Scheduler thread: the optimized pipeline once built, else the fast-linked one, else null.
    VkPipeline BoundHandle();

    const GraphicsPipelineCacheKey key;
    const u64 census_hash;
    Tegra::Engines::Maxwell3D* maxwell3d;
    Tegra::MemoryManager* gpu_memory;
    const Device& device;
    TextureCache& texture_cache;
    BufferCache& buffer_cache;
    vk::PipelineCache& pipeline_cache;
    Scheduler& scheduler;
    GuestDescriptorQueue& guest_descriptor_queue;
    DescriptorBufferRing& descriptor_buffer_ring;

    ConfigureFuncs configure_funcs{};

    std::vector<GraphicsPipelineCacheKey> transition_keys;
    std::vector<GraphicsPipeline*> transitions;
    VideoCommon::EvictedPointerSlots::Slots mapped_pointers;
    u64 last_use_frame{};
    bool used{};
    u64 pvtmem_seq{~u64{0}}; ///< DUFOLIUM_TEST_PVTMEM_REMAKE, see PvtmemSeq()

    std::array<std::vector<u32>, NUM_STAGES> spirv; ///< Until build turns them into modules
    std::array<vk::ShaderModule, NUM_STAGES> spv_modules;
    std::array<std::vector<u8>, NUM_STAGES> kept_spirv; ///< zstd, after successful build
    /// kept_spirv's bytes in the live total; leaves it after `build` (declared later) is gone.
    struct KeptBytes {
        u64 bytes{};
        ~KeptBytes();
    };
    KeptBytes kept_bytes;

    StageInfos stage_infos;
    u32 bindless_fallback_stages{};
    std::array<u32, 5> enabled_uniform_buffer_masks{};
    VideoCommon::UniformBufferSizes uniform_buffer_sizes{};
    u32 num_descriptor_entries{};
    size_t num_image_elements{};
    std::vector<SampledImage> sampled_images;
    u32 num_textures{};

    /// Texture bindings resolved by recent draws of this pipeline. A draw whose raw handles
    /// match one under the same texture cache generation reuses its views and samplers instead
    /// of reading and comparing every TIC/TSC entry again.
    struct BindingMemo {
        u64 generation{~u64{0}};
        const void* channel{};
        std::vector<u32> view_indices;
        std::vector<VideoCommon::ImageViewId> view_ids;
        std::vector<u32> sampler_indices;
        std::vector<VideoCommon::SamplerId> samplers;
    };
    std::array<BindingMemo, 4> binding_memos;
    u32 binding_memo_next{};
    bool fragment_has_color0_output{};
    u32 color_output_mask{};
    bool writes_storage{};
    /// Every texture is sampled with a handle read from a constant buffer: ConfigureImpl can
    /// resolve them from texture_memo.
    bool texture_memo_eligible{};
    VideoCommon::SampledTextureMemo texture_memo;
    bool writes_images{};

    DeltaBlocker delta_blocker{};
    bool delta_views_valid{};
    bool capture_delta{};
    bool verify_delta{};
    bool delta_mismatch{};
    std::array<bool, NUM_STAGES> configured_stages{};
    bool null_render_next{}; ///< ConfigureNullRender's call of ConfigureImpl
    u32 null_render_handles{}; ///< Texture handle words read by it, kept so the reads stay
    std::array<u32, NUM_STAGES> handle_constant_buffers{};
    std::vector<VideoCommon::ImageViewInOut> delta_views;
    std::vector<VideoCommon::SamplerId> delta_samplers;

    /// DUFOLIUM_TEST_SHARED_PIPELINE_LAYOUTS: the shared set layout, pipeline layout and update
    /// template; the three owned handles below stay empty then.
    std::shared_ptr<const PipelineLayouts> shared_layouts;
    vk::DescriptorSetLayout descriptor_set_layout;
    DescriptorAllocator descriptor_allocator;
    vk::PipelineLayout pipeline_layout;
    VkPipelineLayout layout_handle{}; ///< pipeline_layout, or the shared split one
    vk::DescriptorUpdateTemplate descriptor_update_template;
    VkDescriptorSetLayout set_layout_handle{}; ///< descriptor_set_layout or the shared one
    VkDescriptorUpdateTemplate template_handle{}; ///< descriptor_update_template or the shared one
    vk::Pipeline pipeline;

    DescriptorBufferLayout descriptor_buffer_layout;
    std::vector<DescriptorUpdateEntry> last_descriptor_payload;
    VkDeviceSize last_descriptor_buffer_offset{};
    u32 last_descriptor_buffer_chunk{};
    u64 last_descriptor_buffer_generation{};

    /// DUFOLIUM_TEST_REBIND_AFTER_SUBMIT: the tick this draw's vertex and index buffers were
    /// bound in, noted by Configure and checked by ConfigureDraw. Unset with the switch off.
    void NoteGeometryBind(bool is_indexed);
    void CheckGeometryBind();
    u64 geometry_bound_tick{};
    bool geometry_bound{};
    bool geometry_bound_indexed{};

    const bool worker_only_build;
    bool uses_push_descriptor{false};
    /// True when any stage reads the texture/image rescaling words.
    bool uses_rescaling_uniform{false};
    bool uses_descriptor_buffer{false};

    // Mesh emulation (MeshEmulationSetup).
    std::optional<MeshEmulationSetup> mesh_emulation;
    vk::ShaderModule mesh_vertex_module;
    vk::Pipeline mesh_compute_pipeline;
    VkDescriptorSet mesh_descriptor_set{}; ///< shared by the dispatch and the draw it feeds
    /// The set the emulation's dispatch committed for the draw being recorded (the draw binds it;
    /// a dispatch hoisted ahead of a pass may run between another draw's dispatch and draw).
    std::shared_ptr<VkDescriptorSet> mesh_set_slot;
    VkBuffer mesh_output_buffer{};
    VkDeviceSize mesh_output_offset{};
    VkDeviceSize mesh_output_size{};
    u32 mesh_groups{};
    // With a task program: its compute pipeline, the distribution pass between it and the mesh
    // dispatch, and the per-draw buffers (payload, offsets, arguments, arena counter).
    vk::Pipeline task_compute_pipeline;
    std::shared_ptr<MeshDistribution> distribution;
    DescriptorAllocator distribution_allocator;
    std::array<MeshEmulationBuffer, 4> mesh_task_buffers{};
    u32 mesh_capacity{};

    // Pipeline libraries, all unused when `libraries` is null.
    PipelineLibraries* libraries{};
    u64 vertex_native_key{};
    u64 fragment_native_key{};
    // Split stages: set 0 holds the vertex stage's descriptors and set 1 the fragment stage's.
    bool split_stages{};
    SplitBuild split_build{};
    std::array<u64, 2> record_variants{};
    /// The Vulkan objects of a split pipeline's two descriptor sets, one per pipeline.
    struct SplitLayouts {
        std::array<vk::DescriptorSetLayout, 2> set_layouts;
        vk::PipelineLayout pipeline_layout;
        std::array<vk::DescriptorUpdateTemplate, 2> update_templates;
        std::array<DescriptorAllocator, 2> allocators;
    };
    std::shared_ptr<SplitLayouts> split_layouts;
    std::array<u64, 2> stage_layout_hashes{};
    size_t fragment_update_offset{}; ///< bytes of the vertex stage's descriptor update data
    RenderPassCache* library_render_pass_cache{};
    u64 layout_hash{};
    std::mutex spirv_mutex; ///< spirv, library_emit and the flags below, shared with the build
    std::function<std::array<std::vector<u32>, NUM_STAGES>()> library_emit;
    std::exception_ptr emit_error;
    bool spirv_emitted{};
    bool spirv_released{};
    std::atomic_bool split_recorded{}; ///< RecordSplit ran (library job or full build)
    std::mutex fast_mutex; ///< One library job or draw-time link at a time
    bool fast_failed{};
    bool draw_link_tried{}; ///< GPU thread only
    vk::Pipeline fast_pipeline;
    std::atomic_bool fast_ready{};
    bool boot_kept{};
    /// 1: the fast pipeline linked from a boot build's hashes; 2: from the stage map.
    std::atomic<u8> link_origin{};
    /// PERF-4: see SetBootVerify. A mismatched boot link is never taken again (under fast_mutex).
    std::atomic<u8> boot_verify{};
    bool boot_link_rejected{};
    std::atomic_bool fast_bound{};
    std::atomic_bool fast_cancel{};
    bool fast_released{};      ///< GPU thread only
    std::array<u64, 4> library_pin_keys{}; ///< under fast_mutex; read by the destructor
    u32 library_pins{};                    ///< bit per pinned key
    u64 optimized_bound_tick{}; ///< The submission the optimized pipeline first drew in; 0: none

    std::optional<PipelineBuild> build;
    /// After `build`, so it is destroyed (and its job finished) first.
    std::optional<PipelineBuild> fast_build;
};

} // namespace Vulkan
