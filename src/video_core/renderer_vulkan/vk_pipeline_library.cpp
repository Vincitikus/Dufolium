// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdlib>
#include <string>

#include "common/logging.h"
#include "common/memory_detect.h"
#include "video_core/renderer_vulkan/vk_file_stages.h"
#include "video_core/renderer_vulkan/vk_pipeline_library.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {
namespace {
s64 NowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
} // Anonymous namespace

PipelineLibraries::PipelineLibraries(const Device& device, Common::ThreadWorker* workers_)
    : enabled{device.IsExtGraphicsPipelineLibraryEnabled()}, workers{workers_},
      window_start_ms{NowMs()} {}

VkPipeline PipelineLibraries::Find(u64 key) {
    std::scoped_lock lock{mutex};
    const auto it = libraries.find(key);
    if (it == libraries.end()) {
        return VK_NULL_HANDLE;
    }
    it->second.touched_frame = frame.load(std::memory_order_relaxed);
    return *it->second.pipeline;
}

u32 PipelineLibraries::Pin(const std::array<u64, 4>& keys) {
    u32 mask = 0;
    std::scoped_lock lock{mutex};
    for (size_t index = 0; index < keys.size(); ++index) {
        if (const auto it = libraries.find(keys[index]); it != libraries.end()) {
            ++it->second.pins;
            mask |= 1U << index;
        }
    }
    return mask;
}

void PipelineLibraries::Unpin(const std::array<u64, 4>& keys, u32 mask) {
    std::scoped_lock lock{mutex};
    for (size_t index = 0; index < keys.size(); ++index) {
        if (((mask >> index) & 1) == 0) {
            continue;
        }
        if (const auto it = libraries.find(keys[index]);
            it != libraries.end() && it->second.pins != 0) {
            --it->second.pins;
        }
    }
}

PipelineLibraries::IdleDrop PipelineLibraries::DropIdle(u64 cutoff_frame, bool count_only) {
    IdleDrop result;
    // Destroyed outside the lock: a link waiting on it would wait for the driver too.
    std::vector<vk::Pipeline> dropped;
    {
        std::scoped_lock lock{mutex};
        for (auto it = libraries.begin(); it != libraries.end();) {
            if (it->second.pins != 0) {
                ++result.pinned;
                ++it;
            } else if (it->second.touched_frame >= cutoff_frame) {
                ++result.recent;
                ++it;
            } else if (count_only) {
                ++result.dropped;
                ++it;
            } else {
                dropped.push_back(std::move(it->second.pipeline));
                it = libraries.erase(it);
            }
        }
    }
    result.dropped += dropped.size();
    return result;
}

VkPipeline PipelineLibraries::Insert(u64 key, vk::Pipeline library) {
    std::scoped_lock lock{mutex};
    const auto [it, inserted] = libraries.try_emplace(key, KeptLibrary{std::move(library)});
    it->second.touched_frame = frame.load(std::memory_order_relaxed);
    return *it->second.pipeline;
}

VkPipelineCache PipelineLibraries::ShortLivedCache(const Device& device) {
    thread_local vk::PipelineCache cache;
    thread_local u32 cache_builds{};
    if (!cache || ++cache_builds >= 64) {
        cache = {};
        cache = device.GetLogical().CreatePipelineCache({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .initialDataSize = 0,
            .pInitialData = nullptr,
        });
        cache_builds = 0;
    }
    return *cache;
}

size_t PipelineLibraries::Count() const {
    std::scoped_lock lock{mutex};
    return libraries.size();
}

VkPipelineLayout PipelineLibraries::Layout(
    u64 layout_hash,
    const std::function<std::pair<vk::DescriptorSetLayout, vk::PipelineLayout>()>& make) {
    std::scoped_lock lock{mutex};
    auto it = layouts.find(layout_hash);
    if (it == layouts.end()) {
        auto [set_layout, layout] = make();
        it = layouts.emplace(layout_hash, KeptLayout{std::move(set_layout), std::move(layout)})
                 .first;
    }
    return *it->second.layout;
}

void PipelineLibraries::CountFastLink(std::chrono::nanoseconds duration) noexcept {
    fast_links.fetch_add(1, std::memory_order_relaxed);
    const u64 ns = static_cast<u64>(duration.count());
    u64 longest = longest_link_ns.load(std::memory_order_relaxed);
    while (ns > longest &&
           !longest_link_ns.compare_exchange_weak(longest, ns, std::memory_order_relaxed)) {
    }
    Report();
}

void PipelineLibraries::CountLibraryBuilt() noexcept {
    libraries_built.fetch_add(1, std::memory_order_relaxed);
}

void PipelineLibraries::CountSwap() noexcept {
    swaps.fetch_add(1, std::memory_order_relaxed);
}

bool PipelineLibraries::CountFallback(bool eligible, u64 pipeline_hash) {
    fallbacks.fetch_add(1, std::memory_order_relaxed);
    if (!eligible) {
        fallbacks_not_eligible.fetch_add(1, std::memory_order_relaxed);
    }
    {
        std::scoped_lock lock{mutex};
        if (!fallback_pipelines.insert(pipeline_hash).second) {
            return false;
        }
    }
    new_fallback_pipelines.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void PipelineLibraries::CountRecordedFallback(RecordedFallback cause) noexcept {
    recorded_fallback_pipelines.fetch_add(1, std::memory_order_relaxed);
    recorded_fallbacks[static_cast<size_t>(cause)].fetch_add(1, std::memory_order_relaxed);
}

namespace {
u64 StageMapKey(size_t set, u64 native_key, u64 variant, u64 layout_hash) {
    u64 hash = native_key * 0x9E37'79B9'7F4A'7C15ULL;
    hash ^= variant + 0x632B'E59B'D9B4'E019ULL + (hash << 6) + (hash >> 2);
    hash ^= layout_hash + 0x85EB'CA77'C2B2'AE63ULL + (hash << 6) + (hash >> 2);
    return hash ^ ((set + 1) * 0xC2B2'AE3D'27D4'EB4FULL);
}
} // Anonymous namespace

u64 PipelineLibraries::StageHash(size_t set, const LinkStages& stages) const {
    if (stages.variants[set] == 0) {
        return 0;
    }
    const auto it = stage_hashes.find(StageMapKey(set, stages.native_keys[set],
                                                  stages.variants[set], stages.layout_hashes[set]));
    if (it != stage_hashes.end()) {
        return it->second;
    }
    // DUF-142: a variant whose stage code matches a built stage's links to that stage.
    if (file_stages == nullptr) {
        return 0;
    }
    const auto canonical =
        file_stages->StageAlias(set, stages.native_keys[set], stages.variants[set]);
    if (!canonical) {
        return 0;
    }
    const auto aliased = stage_hashes.find(
        StageMapKey(set, stages.native_keys[set], *canonical, stages.layout_hashes[set]));
    if (aliased == stage_hashes.end()) {
        return 0;
    }
    alias_links.fetch_add(1, std::memory_order_relaxed);
    return aliased->second;
}

bool PipelineLibraries::ComposeLink(const LinkStages& stages,
                                    std::array<u64, 2>& spirv_hashes) const {
    if (stages.native_keys[0] == 0) {
        return false;
    }
    std::array<u64, 2> hashes{};
    for (size_t set = 0; set < 2; ++set) {
        if (stages.native_keys[set] == 0) {
            continue;
        }
        hashes[set] = StageHash(set, stages);
        if (hashes[set] == 0) {
            return false;
        }
    }
    spirv_hashes = hashes;
    return true;
}

PipelineLibraries::RecordedFallback PipelineLibraries::BootLinkCause(
    u64 key_hash, const LinkStages& stages) const {
    std::scoped_lock lock{boot_links_mutex};
    const auto it = boot_links.find(key_hash);
    std::array<u64, 2> hashes{};
    if ((it != boot_links.end() && it->second.variants == stages.variants) ||
        ComposeLink(stages, hashes)) {
        return RecordedFallback::WithBootHashes;
    }
    // Each stage: the draw's variant, whether the stage map holds it (and under another set
    // layout only), and the boot's variant for this key.
    const auto describe = [&](const std::array<u64, 2>* boot_variants) {
        std::string text;
        for (size_t set = 0; set < 2; ++set) {
            if (stages.native_keys[set] == 0) {
                continue;
            }
            const bool in_map = StageHash(set, stages) != 0;
            const bool other_layout =
                !in_map && stage_variants.contains(
                               StageMapKey(set, stages.native_keys[set], stages.variants[set], 0));
            text += fmt::format(" {} {:016x} variant {:016x}{} {}", set == 0 ? "vertex" : "fragment",
                                stages.native_keys[set], stages.variants[set],
                                boot_variants ? fmt::format(" (boot {:016x})", (*boot_variants)[set])
                                              : std::string{},
                                in_map         ? "in the stage map"
                                : other_layout ? "in the stage map under another set layout"
                                               : "not in the stage map");
        }
        return text;
    };
    if (it == boot_links.end()) {
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            LOG_INFO(Render_Vulkan, "Recorded fallback without boot hashes: key {:016x}:{}",
                     key_hash, describe(nullptr));
        }
        return RecordedFallback::WithoutBootHashes;
    }
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
        LOG_INFO(Render_Vulkan, "Recorded fallback, boot hashes for other variants: key {:016x}:{}",
                 key_hash, describe(&it->second.variants));
    }
    return RecordedFallback::OtherVariants;
}

void PipelineLibraries::KeepLinkHashes(u64 key_hash, bool boot, const LinkStages& stages,
                                       const std::array<u64, 2>& spirv_hashes) {
    std::scoped_lock lock{boot_links_mutex};
    if (boot) {
        boot_links.insert_or_assign(key_hash, BootLinkHashes{stages.variants, spirv_hashes});
    }
    for (size_t set = 0; set < 2; ++set) {
        if (stages.native_keys[set] != 0 && stages.variants[set] != 0 && spirv_hashes[set] != 0) {
            stage_hashes.insert_or_assign(StageMapKey(set, stages.native_keys[set],
                                                      stages.variants[set],
                                                      stages.layout_hashes[set]),
                                          spirv_hashes[set]);
            stage_variants.insert(
                StageMapKey(set, stages.native_keys[set], stages.variants[set], 0));
        }
    }
}

u32 BootPipelinesMode() {
    static const u32 mode = [] {
        const char* const value = std::getenv("DUFOLIUM_BOOT_PIPELINES_FOR_PLAY");
        // DUF-153: off by default; boot-built pipelines drew T-151's ground and leaves wrong.
        // "1..." on as before, "2..." verify; anything else is off.
        const u32 chosen = value != nullptr && (value[0] == '1' || value[0] == '2')
                               ? static_cast<u32>(value[0] - '0')
                               : 0U;
        LOG_INFO(Render_Vulkan, "Boot pipelines for play: {}",
                 chosen == 1   ? "on (DUFOLIUM_BOOT_PIPELINES_FOR_PLAY=1)"
                 : chosen == 2 ? "verify (DUFOLIUM_BOOT_PIPELINES_FOR_PLAY=2)"
                 : value == nullptr ? "off (default)"
                                    : "off (DUFOLIUM_BOOT_PIPELINES_FOR_PLAY not 1 or 2)");
        return chosen;
    }();
    return mode;
}

bool BootPipelinesForPlay() {
    return BootPipelinesMode() != 0;
}

void BootVerifyStats::Report() {
    static std::atomic<s64> last_ms{};
    const s64 now = NowMs();
    s64 last = last_ms.load(std::memory_order_relaxed);
    if (now - last < 10000 || !last_ms.compare_exchange_strong(last, now)) {
        return;
    }
    const auto take = [](std::atomic<u64>& counter) {
        return counter.exchange(0, std::memory_order_relaxed);
    };
    std::array<u64, OriginCount> ok{};
    std::array<u64, OriginCount> bad{};
    u64 any{};
    for (size_t origin = 0; origin < OriginCount; ++origin) {
        ok[origin] = take(verified[origin]);
        bad[origin] = take(mismatched[origin]);
        any += ok[origin] + bad[origin];
    }
    std::string stages;
    for (size_t stage = 0; stage < Stages; ++stage) {
        const u64 matched = take(stage_matched[stage]);
        const u64 differs = take(stage_mismatched[stage]);
        if (matched + differs != 0) {
            stages += fmt::format(" {}:{}/{}", stage, matched, differs);
        }
    }
    const u64 ns = take(verify_ns);
    const u64 failed = take(verify_failed);
    const u64 reused = take(reused_draws);
    const u64 multi = take(multi_record_taken);
    const u64 other = take(multi_record_other_variant);
    if (any == 0 && failed == 0 && reused == 0 && multi == 0) {
        return;
    }
    LOG_INFO(Render_Vulkan,
             "Boot pipeline verify in 10 s: verified {} boot-keep, {} boot-link, {} stage-map; "
             "mismatched {} boot-keep, {} boot-link, {} stage-map; translation failed {}; {:.1f} "
             "ms verifying; {} draws reused a verified pipeline; by stage (matched/mismatched):{}; "
             "boot-kept taken with other records for the key {} ({} with another variant than "
             "the draw's)",
             ok[Keep], ok[Link], ok[StageMap], bad[Keep], bad[Link], bad[StageMap], failed,
             static_cast<double>(ns) / 1e6, reused, stages.empty() ? " none" : stages, multi,
             other);
}

bool PipelineLibraries::BootLink(u64 key_hash, const LinkStages& stages,
                                 std::array<u64, 2>& spirv_hashes, bool& composed) const {
    if (!BootPipelinesForPlay()) {
        return false;
    }
    std::scoped_lock lock{boot_links_mutex};
    if (const auto it = boot_links.find(key_hash);
        it != boot_links.end() && it->second.variants == stages.variants) {
        spirv_hashes = it->second.spirv_hashes;
        composed = false;
        return true;
    }
    composed = ComposeLink(stages, spirv_hashes);
    return composed;
}

void PipelineLibraries::Report() {
    const s64 now = NowMs();
    s64 start = window_start_ms.load(std::memory_order_relaxed);
    if (now - start < 1000 ||
        !window_start_ms.compare_exchange_strong(start, now, std::memory_order_relaxed)) {
        return;
    }
    const u64 links = fast_links.exchange(0, std::memory_order_relaxed);
    const u64 longest = longest_link_ns.exchange(0, std::memory_order_relaxed);
    const u64 built = libraries_built.exchange(0, std::memory_order_relaxed);
    const u64 swapped = swaps.exchange(0, std::memory_order_relaxed);
    const u64 fell_back = fallbacks.exchange(0, std::memory_order_relaxed);
    const u64 not_eligible = fallbacks_not_eligible.exchange(0, std::memory_order_relaxed);
    const u64 fallback_new = new_fallback_pipelines.exchange(0, std::memory_order_relaxed);
    const u64 fallback_recorded = recorded_fallback_pipelines.exchange(0, std::memory_order_relaxed);
    std::array<u64, static_cast<size_t>(RecordedFallback::Count)> causes{};
    for (size_t index = 0; index < causes.size(); ++index) {
        causes[index] = recorded_fallbacks[index].exchange(0, std::memory_order_relaxed);
    }
    const u64 built_for_draw = stages_built_for_draw.exchange(0, std::memory_order_relaxed);
    const u64 aliased = alias_links.exchange(0, std::memory_order_relaxed);
    const u64 jobs_failed = library_jobs_failed_full.exchange(0, std::memory_order_relaxed);
    if (links == 0 && built == 0 && swapped == 0 && fell_back == 0 && built_for_draw == 0 &&
        aliased == 0 && jobs_failed == 0) {
        return;
    }
    size_t kept{};
    {
        std::scoped_lock lock{mutex};
        kept = libraries.size();
    }
    LOG_INFO(Render_Vulkan,
             "Pipeline libraries: {} fast links (longest {:.1f} ms), {} libraries built ({} "
             "kept), {} optimized swaps, {} full-path fallbacks ({} not eligible; {} pipelines "
             "new to the fallbacks, {} of them recorded: {} with boot hashes (link failed), {} "
             "without boot hashes, {} boot hashes for other variants, {} full-path ({} built at "
             "boot, not kept; {} not built at boot)); {} linked from a stage built for the draw; "
             "{} stage lookups through an alias, {} full-path builds after a failed library job",
             links, static_cast<double>(longest) / 1e6, built, kept, swapped, fell_back,
             not_eligible, fallback_new, fallback_recorded,
             causes[static_cast<size_t>(RecordedFallback::WithBootHashes)],
             causes[static_cast<size_t>(RecordedFallback::WithoutBootHashes)],
             causes[static_cast<size_t>(RecordedFallback::OtherVariants)],
             causes[static_cast<size_t>(RecordedFallback::FullPathBuiltAtBoot)] +
                 causes[static_cast<size_t>(RecordedFallback::FullPathNotBuilt)],
             causes[static_cast<size_t>(RecordedFallback::FullPathBuiltAtBoot)],
             causes[static_cast<size_t>(RecordedFallback::FullPathNotBuilt)], built_for_draw,
             aliased, jobs_failed);
}

} // namespace Vulkan
