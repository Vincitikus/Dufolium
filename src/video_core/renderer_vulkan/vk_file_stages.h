// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/flat_index.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/stage.h"
#include "shader_recompiler/varying_state.h"
#include "video_core/renderer_vulkan/pipeline_records.h"
#include "video_core/renderer_vulkan/translation_answers.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Shader {
struct Info;
}

namespace Vulkan {

class DescriptorLayoutBuilder;
class Device;
class PipelineLibraries;

enum class GraphicsPrecacheMode { Off, On, All, Answers };

/// DUFOLIUM_GRAPHICS_PRECACHE (DUF-099): 1 builds the game files' vertex and fragment stages as
/// pipeline libraries behind play, `all` builds them before the game starts, guessing the state
/// of programs the translation answers lack, and `answers` builds only the programs with answers
/// before the game starts (DUF-119). Unset or 0 leaves pipelines as they were.
[[nodiscard]] GraphicsPrecacheMode GetGraphicsPrecacheMode();

/// Whether the mode builds the files' stages before the game starts.
/// DUFOLIUM_GUESS_AUDIT=1 (log only, off by default): each program built from its answers is
/// also translated, without a driver build, from the guess a program without answers gets, from
/// its answers' runtime info with guessed reads, and from the guessed runtime info with its
/// answers' reads; the stage report counts which of these give one of its answers' SPIR-V.
[[nodiscard]] bool GuessAuditEnabled();

/// DUFOLIUM_GUESS_AUDIT=2 also takes the answers' reads apart: where the guessed runtime info
/// with the answers' reads gives the answers' SPIR-V, each read kind is dropped in turn (and, for
/// a fragment program whose constant buffer values matter, each constant buffer word), and the
/// report counts which ones change the SPIR-V.
[[nodiscard]] bool GuessAuditReads();

[[nodiscard]] constexpr bool BuildsBeforeStart(GraphicsPrecacheMode mode) noexcept {
    return mode == GraphicsPrecacheMode::All || mode == GraphicsPrecacheMode::Answers;
}

/// Split stages: a pipeline's vertex stage binds its descriptors in set 0 and its fragment stage
/// in set 1, and neither is emitted from what the other reads or writes. A stage library then
/// serves every pipeline using the stage, and one built from the game files matches the one a
/// draw builds, so the driver's disk cache answers the draw's build.
namespace SplitStages {
constexpr u32 FRAGMENT_TEXTURE_SCALING_INDEX = 64;
constexpr u32 FRAGMENT_IMAGE_SCALING_INDEX = 32;

/// Whether a vertex or fragment program can be emitted on its own.
[[nodiscard]] bool StageFits(const Shader::Info& info, Shader::Stage stage);

/// The limit a stage fails for split stages, null when it fits.
[[nodiscard]] const char* Misfit(const Shader::Info& info, Shader::Stage stage);
[[nodiscard]] Shader::Backend::Bindings StageBindings(Shader::Stage stage);
/// Clears what the stage's runtime info takes from its partner.
void Normalize(Shader::RuntimeInfo& info, Shader::Stage stage);
[[nodiscard]] VkShaderStageFlagBits StageFlag(size_t set);
[[nodiscard]] u64 SetLayoutHash(const DescriptorLayoutBuilder& builder, size_t set);
/// Same for a draw's stage library and a file-built one when the driver builds them alike.
[[nodiscard]] u64 StandaloneHash(std::span<const u32> spirv, u64 set_layout_hash, size_t set);
/// The layout a stage library is built with: the stage's set, the other one null.
[[nodiscard]] VkPipelineLayout LibraryLayout(PipelineLibraries& libraries, const Device& device,
                                             const Shader::Info& info, size_t set,
                                             u64 set_layout_hash);
} // namespace SplitStages

/// The runtime info fields of a stage that come from the draw's state, which a stage built from
/// the game files has to guess.
struct StageFields {
    bool operator==(const StageFields&) const noexcept = default;

    std::array<Shader::AttributeType, 32> attribute_types{}; ///< loaded generics only
    Shader::CompareFunction alpha_test{Shader::CompareFunction::Always};
    float alpha_reference{};
    /// Unused: only geometry stages read it. Kept so the built list's entries keep their size.
    Shader::InputTopology input_topology{Shader::InputTopology::Triangles};
    bool convert_depth_mode{};
    bool y_negate{};
    bool point_size{};
    bool xfb{};
    bool dual_source_blend{};
    bool force_early_z{};

    [[nodiscard]] static StageFields From(const Shader::RuntimeInfo& info, size_t set,
                                          const Shader::VaryingState& loads);
    /// The first part `other` differs in, or "program" when none does.
    [[nodiscard]] const char* DiffersAt(const StageFields& other) const;
};

/// What a stage's program info and runtime info hold beyond StageFields, hashed by part: what
/// the environment a stage is translated with decides (texture types, constant buffers) and the
/// runtime info StageFields leaves out. Compared when a draw's stage misses the file-built one.
struct StageDigest {
    bool operator==(const StageDigest&) const noexcept = default;

    u64 textures{};
    u64 images{};
    u64 buffers{};
    u64 constant_buffers{};
    u64 varyings{};
    u64 color_outputs{};
    u64 runtime{};
    std::array<u16, 8> texture_kinds{}; ///< the first textures' type, depth, multisample, integer
    u32 texture_count{};
    u32 texture_bound{};

    [[nodiscard]] static StageDigest From(const Shader::Info& info,
                                          const Shader::RuntimeInfo& runtime_info,
                                          u32 texture_bound);
    /// The parts `other` differs in, with the first texture that does, or "nothing".
    [[nodiscard]] std::string DiffersAt(const StageDigest& other) const;
};

/// The game files' vertex and fragment programs (graphics-stages.bin, written by the warm
/// file's walk), the ones built as stage libraries, and what draws found.
class FileStages {
public:
    struct Entry {
        u64 native_key{};
        u64 offset{}; ///< of the packed program in the stage file
        u32 packed_size{};
        u32 raw_size{};
        u32 archive{};
        u8 set{}; ///< 0 vertex, 1 fragment; in other_entries 2 to 6 (GraphicsStageWriter)
        u8 flags{}; ///< 1: the program's constant words end it (DUFOLIUM_FILE_CBUF1)
    };

    struct BuildInput {
        const Entry* entry{};
        std::span<const u8> program; ///< header, then the native instructions
        const Shader::RuntimeInfo* runtime_info{};
        u32 texture_bound{};
        /// Whether a library with this standalone hash was built already (nothing to compile).
        std::function<bool(u64)> known;
        /// Count the reads the game files can't answer (BuildResult::guessed).
        bool audit{};
        /// A translation answers variant's reads, answered before the guess.
        std::span<const VideoCommon::EnvRead> reads;
        /// Return the SPIR-V and program info: a recorded pipeline uses the stage.
        bool keep{};
    };

    struct BuildResult {
        u64 standalone_hash{};
        StageFields fields;
        StageDigest digest;
        bool compiled{};
        std::string guessed; ///< with BuildInput::audit: the guessed reads by kind
        u32 guessed_reads{}; ///< with BuildInput::audit
        std::array<u32, 6> guessed_kinds{}; ///< with BuildInput::audit, by GuessReadKind
        Shader::VaryingState loads;
        std::vector<u32> spirv;                   ///< with BuildInput::keep
        std::shared_ptr<const Shader::Info> info; ///< with BuildInput::keep
        u64 set_layout_hash{};
    };

    /// A stage a recorded pipeline uses, as the files' build emitted it.
    struct KeptStage {
        std::vector<u8> spirv; ///< zstd
        std::shared_ptr<const Shader::Info> info;
        u64 standalone_hash{};
        u64 set_layout_hash{};
    };

    /// A recorded pipeline whose stages the files' build emitted, built at boot.
    struct RecordedBuild {
        PipelineRecord record;
        std::array<std::shared_ptr<const KeptStage>, 2> stages;
    };

    /// A full pipeline's stage for a boot build (DUF-120): the program's native key in the files
    /// and its recorded answers variant.
    struct FullStage {
        Shader::Stage stage{};
        u64 native_key{};
        u32 texture_bank{};
        std::vector<VideoCommon::EnvRead> reads;
    };

    /// A recorded full pipeline whose programs are all in the game files, per program slot.
    struct FullBuild {
        PipelineRecord record;
        std::array<std::optional<FullStage>, 6> stages;
    };

    /// Builds one stage, or nullopt with `reason` set.
    using BuildFunc =
        std::function<std::optional<BuildResult>(const BuildInput&, std::string& reason)>;

    explicit FileStages(GraphicsPrecacheMode mode);
    ~FileStages();

    FileStages(const FileStages&) = delete;
    FileStages& operator=(const FileStages&) = delete;

    [[nodiscard]] GraphicsPrecacheMode Mode() const noexcept {
        return mode;
    }

    /// Loads the stage file, the built list, and the translation answers, then builds behind
    /// play (or, with `all`, until every stage is built or `stop_loading`). `progress` gets done
    /// and total. `answers_header` names the build, GPU, driver, and mode for the answers export.
    /// PipelineRecords::SetNeutral (neutral records only), to call before Start.
    void SetRecordNeutral(const DynamicFeatures& features) {
        records.SetNeutral(features);
    }
    /// PipelineRecords::NoteNeutral.
    void NoteRecordNeutral(u64 pipeline_key, const FixedPipelineState& neutral) {
        records.NoteNeutral(pipeline_key, neutral);
    }

    /// `key_features` stamps the pipeline records this device writes; others load but don't build.
    void Start(u64 title_id, u32 driver_version, u32 device_id, u64 key_features, size_t threads,
               BuildFunc build, std::stop_token stop_loading,
               const std::function<void(size_t, size_t)>& progress, std::string answers_header);
    /// DUFOLIUM_GRAPHICS_RECORDS_OVERLAP: waits for the programs Start left building, after the
    /// recorded pipelines linked. Does nothing when Start waited for all of them.
    void FinishBeforeStart(std::stop_token stop_loading,
                           const std::function<void(size_t, size_t)>& progress);
    void Stop();

    /// After Start built the files' stages before the game started: the recorded pipelines whose
    /// stages it emitted. Logs the others by cause and drops the kept stages.
    [[nodiscard]] std::vector<RecordedBuild> TakeRecordedBuilds();
    /// The recorded full pipelines (mesh, task, and stages that don't split) whose programs and
    /// answers variants are all present. Logs the others by cause.
    [[nodiscard]] std::vector<FullBuild> TakeFullBuilds();
    /// A program of the stage file (header, then the native instructions), any stage.
    [[nodiscard]] std::optional<std::vector<u8>> ReadProgram(u64 native_key) const;
    /// Whether the records list held this pipeline (hashes and state) when Start loaded it.
    [[nodiscard]] bool IsRecordedPipeline(const std::array<u64, 6>& unique_hashes,
                                          const FixedPipelineState& state);
    /// A record's key as the boot built it, when that differs from the stored one.
    void AddRecordedPipeline(const std::array<u64, 6>& unique_hashes,
                             const FixedPipelineState& state);
    /// The variant with the same stage code as `variant` (PipelineRecords::AliasOf).
    [[nodiscard]] std::optional<u64> StageAlias(size_t set, u64 native_key, u64 variant) const {
        return records.AliasOf(set, native_key, variant);
    }
    /// A full pipeline's stage at draw time: records its answers in the stage's full-path set.
    /// Returns the variant's hash, 0 when it wasn't stored.
    u64 ObserveFull(Shader::Stage stage, u64 native_key, u32 texture_bank,
                    std::span<const VideoCommon::EnvRead> reads);
    /// PERF-4: `record`'s stages as TakeFullBuilds gives them, nullopt when one is missing.
    [[nodiscard]] std::optional<FullBuild> FullBuildFor(const PipelineRecord& record) const;
    /// PERF-4: the variant hash ObserveFull would record for these answers, recording nothing.
    [[nodiscard]] static u64 FullVariantHash(Shader::Stage stage, u32 texture_bank,
                                             std::span<const VideoCommon::EnvRead> reads);

    /// A draw-time split pipeline's stage, normalized: teaches the guess, keeps the fields, and
    /// records its translation answers (`reads`). `texture_bound` is the engine's bank (none when
    /// the program carries its own) and `texture_bank` the bank the stage reads. Returns the
    /// answers variant's hash, 0 when it wasn't stored.
    u64 Observe(size_t set, u64 native_key, const Shader::RuntimeInfo& info,
                const Shader::Info& program, std::optional<u32> texture_bound,
                u32 texture_bank, std::span<const VideoCommon::EnvRead> reads);
    /// A draw's split pipeline, once its SPIR-V exists (pipelines.bin).
    void RecordPipeline(const PipelineRecord& record);
    /// A draw that could have used split stages but whose fragment stage reads generics the
    /// vertex stage doesn't write: a split pipeline leaves them undefined (T-126's water).
    void NoteUncoveredSplit() noexcept {
        ++split_uncovered;
    }
    /// A program the runtime lowered: its archive's stages go first.
    void NoteRuntimeKey(u64 native_key);
    /// A pipeline built at draw time: the builders stay out of its way for a moment.
    void NoteDemand() noexcept;
    /// A stage library a draw built.
    void RecordDrawLibrary(size_t set, u64 native_key, u64 standalone_hash,
                           std::chrono::steady_clock::duration elapsed);

    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q9: approximate host heap of what the files' stages
    /// keep, from sizes and capacities (sizeof() times counts; node and bucket overhead not
    /// counted). Takes `mutex`, then the answers' and the records' own mutexes one at a time.
    struct HeapCensus {
        u64 kept_spirv_bytes{}; ///< zstd SPIR-V of kept stages (capacity), plus sizeof(Info) each
        size_t kept_stages{};
        u64 tables_bytes{}; ///< stage index, built list, draw fields, learned configurations
        size_t built{};
        u64 answers_bytes{};
        size_t answer_programs{};
        size_t answer_variants{};
        u64 records_bytes{};
        size_t records{};
    };
    [[nodiscard]] HeapCensus ApproxHeapCensus();

private:
    struct Built {
        std::vector<u64> hashes; ///< one per translation answers variant, else one
        std::vector<u64> variants; ///< the answers variants built, in `hashes`' order
        StageFields fields;
        bool from_files{};
        bool from_answers{};

        [[nodiscard]] bool Matches(u64 standalone_hash) const;
    };

    struct Learned {
        std::map<std::array<u8, 16>, std::pair<u64, Shader::RuntimeInfo>> configurations;
        std::array<std::array<u64, 6>, 32> attribute_counts{};
        std::map<u32, u64> texture_bounds;
        u64 observed{};
    };

    /// A draw's stage that missed the file-built one, rebuilt by the reporter to see why.
    struct Differ {
        u8 set{};
        u64 native_key{};
        u64 built_hash{};
        u64 draw_hash{};
        const char* fields_part{};
    };

    struct DrawInfo {
        Shader::RuntimeInfo info;
        std::optional<u32> texture_bound;
    };

    static u64 SetKey(size_t set, u64 native_key) noexcept;
    /// Whether the answers table lacks a variant the record names.
    [[nodiscard]] bool MissesVariant(const PipelineRecord& record) const;
    /// Drops the records MissesVariant names, then saves the list.
    void SaveRecords();
    static u64 StageKey(size_t set, u64 native_key, u64 variant) noexcept {
        return (SetKey(set, native_key) * 0x9E37'79B9'7F4A'7C15ULL) ^ variant;
    }
    void ExplainDiffers(std::stop_token stop);
    bool LoadIndex(const std::filesystem::path& path);
    void LoadBuilt();
    void SaveBuilt();
    std::optional<u32> NextEntry(bool& from_first);
    void WaitBeforeStart(std::stop_token stop_loading,
                         const std::function<void(size_t, size_t)>& progress, bool until_answered);
    void FinishStart(std::stop_token stop_loading);
    bool GuessFor(size_t set, Shader::RuntimeInfo& info, u32& texture_bound);
    /// DUFOLIUM_GUESS_AUDIT: translates `program` three more ways and counts which give one of
    /// `answer_hashes` (the SPIR-V its answers variants gave; `top` is the first variant's).
    void AuditGuess(const Entry& entry, std::span<const u8> program,
                    const TranslationAnswers::Variant& first, const BuildResult& top,
                    std::span<const u64> answer_hashes);
    void ReportGuessAudit(bool at_exit);
    bool KnownHash(u64 standalone_hash);
    void Worker(std::stop_token stop, size_t index);
    void Reporter(std::stop_token stop);
    void LoadUsed();
    void SaveUsed();
    void Report(bool at_exit);
    void CompareDefaults();
    bool Pace(std::stop_token stop);

    const GraphicsPrecacheMode mode;
    BuildFunc build;
    std::filesystem::path stage_path;
    std::filesystem::path built_path;
    std::filesystem::path used_path;          ///< graphics-used.bin: programs draws used
    FlatIndexSet used_keys;                   ///< SetKey of each
    std::vector<u64> used_order;              ///< in the order draws first used them
    bool used_dirty{};
    u32 driver_version{};
    u32 device_id{};
    u64 stamp_extra{};

    std::mutex mutex;
    std::vector<Entry> entries;
    std::vector<u8> entry_state; ///< 0 pending, 1 queued first, 2 taken
    std::unordered_map<u64, u32> entry_by_key;
    /// The stage file's tessellation, geometry, task, and mesh programs: full pipelines only.
    std::vector<Entry> other_entries;
    std::unordered_map<u64, u32> other_by_key;
    std::vector<std::vector<u32>> archive_entries;
    std::vector<bool> archive_touched;
    std::deque<u32> first;
    size_t next_rest{};
    std::unordered_map<u64, Built> built;
    FlatIndexSet built_hashes;
    std::unordered_map<u64, StageFields> draw_fields;
    std::unordered_map<u64, StageDigest> draw_digests;
    std::unordered_map<u64, DrawInfo> draw_infos; ///< file-built stages' draws, the first seen
    std::deque<Differ> differs;
    std::map<std::string, u64> differ_causes;
    u32 differs_queued{};
    u64 differs_explained{};
    std::array<Learned, 2> learned;
    std::array<bool, 2> defaults_compared{};
    bool built_dirty{};
    TranslationAnswers answers;
    std::unordered_map<u64, u64> draw_variants; ///< the last answers variant a draw recorded
    PipelineRecords records;
    FlatIndexSet recorded_pipelines; ///< PipelineRecord::PipelineKey after the load
    FlatIndexSet wanted_stages; ///< StageKey of the stages recorded pipelines use
    FlatIndexSet wanted_programs; ///< SetKey of their programs
    std::unordered_map<u64, std::shared_ptr<const KeptStage>> kept_stages; ///< by StageKey
    std::atomic<u64> records_unrecordable{};
    /// DUF-118: answers variants first seen in play (StageKey) until their pipeline records, and
    /// the standalone hashes of every stage built from the files or recorded so far.
    std::unordered_set<u64> new_variant_stages;
    std::unordered_set<u64> known_stage_hashes;
    bool known_stage_hashes_seeded{};
    std::atomic<u64> variants_new{};
    std::atomic<u64> variants_matched{};
    std::atomic<u64> variants_compiled{};
    u64 last_variants_sum{};

    std::atomic<s64> demand_ticks{};
    std::atomic<bool> started{};
    std::atomic<bool> stopping{};
    std::atomic<bool> before_start{};
    std::atomic<size_t> first_inflight{}; ///< answered programs being built
    std::atomic<bool> overlapping{};      ///< Start returned before the rest was built
    size_t start_pending{};
    std::chrono::steady_clock::time_point start_begin{};
    std::chrono::steady_clock::time_point start_time{};
    std::vector<std::jthread> workers;
    std::jthread reporter;
    std::atomic<size_t> active_workers{};
    /// Workers held in Pace by the thermal status or by free memory, when the hold began
    /// (NowTicks()) and how long holds lasted in all (logged).
    std::atomic<bool> start_gave_up{}; ///< The start wait ended on held workers
    std::atomic<s32> paced_workers{};
    std::atomic<s64> pace_hold_begin{};
    std::atomic<u64> pace_hold_total_ms{};

    // Counters (all sessions' work in the built list, this session's below).
    std::atomic<u64> files_built{};
    std::atomic<u64> files_skipped{};
    std::atomic<u64> files_present{};
    std::atomic<u64> files_ns{};
    std::atomic<u64> files_longest_ns{};
    std::atomic<u64> files_from_answers{};
    std::atomic<u64> files_variants{};
    std::atomic<u64> files_guessed{};
    std::atomic<u64> draw_from_files{};
    std::atomic<u64> draw_from_guessed{};
    std::atomic<u64> draw_from_files_ns{};
    std::atomic<u64> draw_not_built{};
    std::atomic<u64> draw_not_built_ns{};
    std::atomic<u64> draw_again{};
    std::atomic<u64> draw_differs{};
    std::atomic<u64> draw_not_in_files{};
    std::atomic<u64> draw_other_ns{};
    std::atomic<u64> split_uncovered{};
    std::atomic<u32> differs_logged{};
    std::atomic<u32> skips_logged{};
    u64 last_report_sum{};

    /// DUFOLIUM_GUESS_AUDIT, per set (vertex, fragment).
    struct GuessAudit {
        std::array<std::atomic<u64>, 2> programs{};
        std::array<std::atomic<u64>, 2> learned{};      ///< guessed from draws seen, not defaults
        std::array<std::atomic<u64>, 2> guess_same{};   ///< guessed runtime info and reads
        std::array<std::atomic<u64>, 2> runtime_same{}; ///< answers' runtime info, guessed reads
        std::array<std::atomic<u64>, 2> reads_same{};   ///< guessed runtime info, answers' reads
        std::array<std::atomic<u64>, 2> variants_one{}; ///< every answers variant gave one SPIR-V
        std::array<std::atomic<u64>, 2> failed{};       ///< a probe didn't translate
        std::atomic<u32> logged{};
        u64 last_programs{};
        /// DUFOLIUM_GUESS_AUDIT=2, per set and EnvReadKind: programs reading the kind, and
        /// programs whose SPIR-V changes without it.
        std::array<std::array<std::atomic<u64>, 8>, 2> kind_read{};
        std::array<std::array<std::atomic<u64>, 8>, 2> kind_needed{};
        std::atomic<u64> cbuf_probed{};  ///< fragment programs whose words were dropped one by one
        std::atomic<u64> cbuf_words{};   ///< words dropped one by one
        std::atomic<u64> cbuf_needed{};  ///< of those, words whose drop changes the SPIR-V
        std::atomic<u64> cbuf_none_alone{}; ///< programs where no single word changes it
    } guess_audit;
    /// DUFOLIUM_GUESS_AUDIT=2: constant buffer words a fragment program's SPIR-V needs, by
    /// bank and offset (under `mutex`).
    std::map<u64, u64> guess_audit_words;
    /// What a guess's stage differs in from the first variant's, by part (under `mutex`).
    std::map<std::string, u64> guess_audit_parts;
};

/// Counts a translated program's FMZ multiplies (logged once per program hash) for the stage
/// report.
void NoteFmzMultiplies(u64 program_hash, u32 count);

} // namespace Vulkan
