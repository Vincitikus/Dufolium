// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/thread_worker.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class FileStages;

/// DUFOLIUM_BOOT_PIPELINES_FOR_PLAY=0 (DUF-152): play takes no boot-kept full-path pipeline, no
/// boot link and no stage-map link; it builds its own, as before DUF-123. Default off (DUF-153);
/// DUFOLIUM_BOOT_PIPELINES_FOR_PLAY=1 turns DUF-123's reuse back on.
[[nodiscard]] bool BootPipelinesForPlay();
/// DUFOLIUM_BOOT_PIPELINES_FOR_PLAY as read once: 0 (unset, 0 or any other value) off, 1 DUF-123's
/// reuse, 2 the reuse with each boot pipeline's SPIR-V checked against the draw's first (PERF-4).
[[nodiscard]] u32 BootPipelinesMode();

/// PERF-4: what the verify mode found, logged every 10 s (BootVerifyStats::Report). Log only.
struct BootVerifyStats {
    enum Origin : size_t { Keep, Link, StageMap, OriginCount };
    static constexpr size_t Stages = 6; ///< 5 shader stages, then a mesh emulation's vertex shader

    std::array<std::atomic<u64>, OriginCount> verified{};
    std::array<std::atomic<u64>, OriginCount> mismatched{};
    std::array<std::atomic<u64>, Stages> stage_matched{};
    std::array<std::atomic<u64>, Stages> stage_mismatched{};
    std::atomic<u64> verify_ns{};
    std::atomic<u64> verify_failed{};  ///< The draw's translation failed: the pipeline is rebuilt
    std::atomic<u64> reused_draws{};   ///< First draws that took a verified boot pipeline
    /// Every mode: first draws taking a boot-kept pipeline whose key had more than one record,
    /// and (mode 2, known from the draw's answers) those whose variant was not the kept one.
    std::atomic<u64> multi_record_taken{};
    std::atomic<u64> multi_record_other_variant{};
    std::atomic<u32> dumped{};

    static BootVerifyStats& Get() {
        static BootVerifyStats stats;
        return stats;
    }
    [[nodiscard]] static const char* OriginName(size_t origin) {
        return origin == Keep ? "boot-keep" : origin == Link ? "boot-link" : "stage-map";
    }
    void Report();
};

/// VK_EXT_graphics_pipeline_library (DUF-095). Each distinct vertex-input, pre-rasterization,
/// fragment-shader and fragment-output library is built once and kept for the session, so a
/// pipeline still in its optimized build can be fast-linked from them and drawn meanwhile.
class PipelineLibraries {
public:
    explicit PipelineLibraries(const Device& device, Common::ThreadWorker* workers);

    [[nodiscard]] bool Enabled() const noexcept {
        return enabled;
    }

    /// Builds missing libraries and links pipelines, outside the driver build gate.
    [[nodiscard]] Common::ThreadWorker& Workers() const noexcept {
        return *workers;
    }

    /// The library kept for `key`, or null.
    [[nodiscard]] VkPipeline Find(u64 key);

    /// Keeps `library` for `key`. Returns the one already kept when another build got there first.
    VkPipeline Insert(u64 key, vk::Pipeline library);

    /// A pipeline cache for library builds, made again every 64 builds on each thread: the
    /// driver keeps every shader a cache holds, so with the session's cache a dropped library
    /// freed nothing.
    [[nodiscard]] static VkPipelineCache ShortLivedCache(const Device& device);

    [[nodiscard]] size_t Count() const;

    /// DUFOLIUM_TEST_IDLE_PIPELINES_S: the renderer's frame, stamped on every library a
    /// lookup or a build touches.
    void SetFrame(u64 frame_) noexcept {
        frame.store(frame_, std::memory_order_relaxed);
    }
    /// A pipeline linked from `keys`: those libraries stay until it unpins them. Returns a bit
    /// per key that was pinned.
    [[nodiscard]] u32 Pin(const std::array<u64, 4>& keys);
    void Unpin(const std::array<u64, 4>& keys, u32 mask);
    struct IdleDrop {
        size_t dropped{};
        size_t pinned{}; ///< kept: a live pipeline linked from them
        size_t recent{}; ///< kept: touched at `cutoff_frame` or later
    };
    /// Destroys the libraries no live pipeline linked from and nothing touched since before
    /// `cutoff_frame`.
    /// `count_only`: nothing is destroyed, `dropped` counts what would be.
    IdleDrop DropIdle(u64 cutoff_frame, bool count_only = false);

    /// A pipeline layout made by `make` for `layout_hash`, kept for the session: libraries are
    /// built with it, and every pipeline with the same hash has an identically defined layout.
    VkPipelineLayout Layout(
        u64 layout_hash,
        const std::function<std::pair<vk::DescriptorSetLayout, vk::PipelineLayout>()>& make);

    void CountFastLink(std::chrono::nanoseconds duration) noexcept;
    void CountLibraryBuilt() noexcept;
    void CountSwap() noexcept;
    /// A draw found no pipeline ready, optimized or fast-linked, and took the full path. True
    /// the first time `pipeline_hash` falls back this session.
    bool CountFallback(bool eligible, u64 pipeline_hash);
    /// Why a recorded pipeline fell back the first time (DUF-127).
    enum class RecordedFallback : size_t {
        FullPathBuiltAtBoot, ///< no libraries for it; the boot built it and did not keep it
        FullPathNotBuilt,    ///< no libraries for it; the boot did not build it
        WithBootHashes,      ///< the hashes of both its stages were known; the link failed
        OtherVariants,       ///< the boot kept hashes for it, and a stage's variant has none
        WithoutBootHashes,   ///< the boot linked nothing for it, and a stage's variant has none
        Count,
    };
    /// A pipeline falling back for the first time is on the records list.
    void CountRecordedFallback(RecordedFallback cause) noexcept;
    /// A recorded pipeline's first draw found a stage missing and fast-linked once the library
    /// job built it, instead of falling back (DUF-140).
    void CountStageBuiltForDraw() noexcept {
        stages_built_for_draw.fetch_add(1, std::memory_order_relaxed);
    }
    /// A split pipeline's library job failed, so its deferred full-path build started (DUF-142).
    void CountLibraryJobFailed() noexcept {
        library_jobs_failed_full.fetch_add(1, std::memory_order_relaxed);
    }

    /// A split pipeline's stages: native keys, answers variants, and set layout hashes.
    struct LinkStages {
        std::array<u64, 2> native_keys{};
        std::array<u64, 2> variants{};
        std::array<u64, 2> layout_hashes{};
    };
    /// The cause for a recorded pipeline using libraries, from the kept boot hashes and the
    /// stage map.
    [[nodiscard]] RecordedFallback BootLinkCause(u64 key_hash, const LinkStages& stages) const;

    /// The vertex and fragment SPIR-V hashes a pipeline linked from (DUF-123): kept for
    /// `key_hash` when a boot build linked it, and in the stage map for each stage's variant
    /// (DUF-129).
    void KeepLinkHashes(u64 key_hash, bool boot, const LinkStages& stages,
                        const std::array<u64, 2>& spirv_hashes);
    /// The hashes a draw links from before its SPIR-V is emitted: the boot's for `key_hash`
    /// when its variants match, else each stage's from the stage map. `composed` is set for
    /// the stage map's.
    [[nodiscard]] bool BootLink(u64 key_hash, const LinkStages& stages,
                                std::array<u64, 2>& spirv_hashes, bool& composed) const;
    void CountBootLinked(bool composed) noexcept {
        boot_linked.fetch_add(1, std::memory_order_relaxed);
        if (composed) {
            composed_linked.fetch_add(1, std::memory_order_relaxed);
        }
    }
    [[nodiscard]] u64 BootLinked() const noexcept {
        return boot_linked.load(std::memory_order_relaxed);
    }
    [[nodiscard]] u64 ComposedLinked() const noexcept {
        return composed_linked.load(std::memory_order_relaxed);
    }

    /// Logs the last second's counts, at most once a second and only when one is not zero.
    void Report();

    /// The game files' stages (DUFOLIUM_GRAPHICS_PRECACHE), null when off.
    void SetFileStages(FileStages* file_stages_) noexcept {
        file_stages = file_stages_;
    }
    [[nodiscard]] FileStages* GetFileStages() const noexcept {
        return file_stages;
    }

private:
    FileStages* file_stages{};
    struct KeptLayout {
        vk::DescriptorSetLayout set_layout;
        vk::PipelineLayout layout;
    };

    bool enabled{};
    Common::ThreadWorker* workers{};

    struct KeptLibrary {
        vk::Pipeline pipeline;
        u32 pins{};       ///< Live pipelines linked from it (DUFOLIUM_TEST_IDLE_PIPELINES_S)
        u64 touched_frame{}; ///< Frame of the last lookup or build that returned it
    };
    std::atomic<u64> frame{};

    mutable std::mutex mutex;
    std::unordered_map<u64, KeptLibrary> libraries;
    std::unordered_map<u64, KeptLayout> layouts;

    std::atomic<u64> fast_links{};
    std::atomic<u64> longest_link_ns{};
    std::atomic<u64> libraries_built{};
    std::atomic<u64> swaps{};
    std::atomic<u64> fallbacks{};
    std::atomic<u64> fallbacks_not_eligible{};
    std::unordered_set<u64> fallback_pipelines; ///< under `mutex`
    std::atomic<u64> new_fallback_pipelines{};
    std::atomic<u64> recorded_fallback_pipelines{};
    std::array<std::atomic<u64>, static_cast<size_t>(RecordedFallback::Count)> recorded_fallbacks{};
    std::atomic<u64> stages_built_for_draw{};
    mutable std::atomic<u64> alias_links{}; ///< Stage map lookups answered by a stage alias
    std::atomic<u64> library_jobs_failed_full{}; ///< Full-path builds started by a failed job
    std::atomic<s64> window_start_ms{};

    struct BootLinkHashes {
        std::array<u64, 2> variants;
        std::array<u64, 2> spirv_hashes;
    };
    /// The stage's composed hash in the stage map; 0 when absent (DUF-129).
    [[nodiscard]] u64 StageHash(size_t set, const LinkStages& stages) const;
    /// Both stages' hashes from the stage map, false when one has none.
    [[nodiscard]] bool ComposeLink(const LinkStages& stages,
                                   std::array<u64, 2>& spirv_hashes) const;

    mutable std::mutex boot_links_mutex;
    std::unordered_map<u64, BootLinkHashes> boot_links;
    /// SPIR-V hash of each stage built, by set, native key, answers variant and set layout hash.
    std::unordered_map<u64, u64> stage_hashes;
    /// The same stages without the set layout hash, to name a draw's layout mismatch.
    std::unordered_set<u64> stage_variants;
    std::atomic<u64> boot_linked{};
    std::atomic<u64> composed_linked{};
};

} // namespace Vulkan
