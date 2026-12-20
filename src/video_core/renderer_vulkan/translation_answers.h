// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/runtime_info.h"
#include "shader_recompiler/stage.h"
#include "shader_recompiler/varying_state.h"
#include "video_core/shader_environment.h"

namespace Vulkan {

/// The guest-side runtime info of one draw's split stage: what MakeRuntimeInfo takes from the
/// draw's state and SplitStages::Normalize keeps. Host parts are recomputed when it is applied.
struct StoredRuntime {
    bool operator==(const StoredRuntime&) const noexcept = default;

    std::array<u8, 32> attribute_types{}; ///< loaded generics only, the rest Float
    std::array<u8, 8> color_output_types{};
    u32 alpha_reference{};
    u32 point_size{};
    u8 alpha_test{0xFF}; ///< CompareFunction, 0xFF none
    u8 flags{};          ///< 1 depth mode, 2 y negate, 4 point size, 8 early depth, 16 dual source

    /// Nullopt for a stage with transform feedback (its varyings aren't stored).
    [[nodiscard]] static std::optional<StoredRuntime> From(const Shader::RuntimeInfo& info,
                                                           size_t set,
                                                           const Shader::VaryingState& loads);
    [[nodiscard]] Shader::RuntimeInfo Apply(size_t set) const;
    [[nodiscard]] bool Valid() const noexcept;
};

/// Translation answers (D-038): per set and native program key, whole variants of what one draw
/// gave the translator (its reads, runtime info, and texture bank), up to MaxVariants, most draws
/// first. Variants a pipeline uses (drawn this session or recorded in pipelines.bin) are never
/// evicted, up to MaxKeptVariants. The built-in table ships in the APK; the device table holds it
/// plus what this install learned, and only numbers the translator reads are stored.
class TranslationAnswers {
public:
    static constexpr size_t MaxVariants = 8;
    /// The files store a u16 count (a u8 before table version 2). T-141 cut 249 pinned variants
    /// at 128.
    static constexpr size_t MaxKeptVariants = 1024;
    static constexpr size_t MaxReads = 256;
    /// Sets 0 and 1 hold split vertex and fragment stages. A full pipeline's stages (DUF-120)
    /// take a set per stage kind, 2 to 8, holding reads and the texture bank only.
    static constexpr size_t SetCount = 9;

    /// The set of a full pipeline's stage, 0 for a stage a full pipeline doesn't record.
    [[nodiscard]] static constexpr size_t FullPathSet(Shader::Stage stage) noexcept {
        switch (stage) {
        case Shader::Stage::VertexB:
            return 2;
        case Shader::Stage::TessellationControl:
            return 3;
        case Shader::Stage::TessellationEval:
            return 4;
        case Shader::Stage::Geometry:
            return 5;
        case Shader::Stage::Fragment:
            return 6;
        case Shader::Stage::Task:
            return 7;
        case Shader::Stage::Mesh:
            return 8;
        default:
            return 0;
        }
    }

    /// Whether the table held the variant when Load finished.
    enum class Origin : u8 { NewProgram, NewVariant, Known };

    struct Variant {
        Shader::RuntimeInfo info;
        u32 texture_bank{};
        std::vector<VideoCommon::EnvRead> reads;
        u64 hash{};
        Origin origin{};
    };

    /// Loads `dir`/builtin.bin (the APK's table), then `dir`/answers.bin on top, then the last
    /// complete export block of `dir`/import.txt. `header` names the build, GPU, driver, and mode
    /// for the export.
    void Load(const std::filesystem::path& dir, std::string header);

    /// Before Load: the variants recorded pipelines use (set, native key, variant hash).
    void Pin(size_t set, u64 native_key, u64 variant);

    [[nodiscard]] bool Has(size_t set, u64 native_key) const;
    [[nodiscard]] bool HasVariant(size_t set, u64 native_key, u64 variant) const;
    /// The entry's variants, most draws first.
    [[nodiscard]] std::vector<Variant> VariantsFor(size_t set, u64 native_key) const;

    /// A draw's stage: adds its variant or counts its draw. Returns the variant's hash, 0 when
    /// it can't be stored; `added` is set when the variant is new to the table.
    u64 Record(size_t set, u64 native_key, const Shader::RuntimeInfo& info,
               const Shader::VaryingState& loads, u32 texture_bank,
               std::span<const VideoCommon::EnvRead> reads, bool* added = nullptr);
    /// The hash Record would give these answers, recording nothing (PERF-4); 0 when Record
    /// would refuse them.
    [[nodiscard]] static u64 HashOf(size_t set, const Shader::RuntimeInfo& info,
                                    const Shader::VaryingState& loads, u32 texture_bank,
                                    std::span<const VideoCommon::EnvRead> reads);

    /// A stage built from a guess missed at draw time and the draw's answers are recorded.
    void NoteGuessCorrected(size_t set, u64 native_key);
    /// A stage built from the table missed at draw time: logs what the draw's variant differs in.
    void NoteTableMiss(size_t set, u64 native_key, std::span<const u64> built_variants,
                       u64 draw_variant);
    /// A boot build of the variant guessed reads the table lacked, counted by GuessReadKind. A
    /// draw that records a variant holding them with the same runtime info replaces it.
    void NoteMissingReads(size_t set, u64 native_key, u64 variant, Origin origin,
                          std::span<const u32, 6> kinds);

    /// Saves the device table and the export when the table changed (`at_exit`: always export).
    void Save(bool at_exit);
    [[nodiscard]] std::string Summary() const;

    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q9: approximate host heap of the table, sizeof() times
    /// the capacity of each vector and the size of each map and set (node and bucket overhead
    /// not counted). Takes `mutex`.
    [[nodiscard]] u64 ApproxHeapBytes(size_t& programs, size_t& variants) const {
        std::scoped_lock lock{mutex};
        u64 bytes = entries.size() * sizeof(std::pair<const u64, Entry>);
        programs = entries.size();
        variants = 0;
        for (const auto& [key, entry] : entries) {
            bytes += entry.variants.capacity() * sizeof(StoredVariant);
            variants += entry.variants.size();
            for (const StoredVariant& variant : entry.variants) {
                bytes += variant.reads.capacity() * sizeof(VideoCommon::EnvRead);
            }
        }
        bytes += entry_keys.size() * sizeof(std::pair<const u64, std::pair<u8, u64>>);
        bytes += (pinned.size() + evicted_variants.size()) * sizeof(u64);
        return bytes;
    }

private:
    struct StoredVariant {
        StoredRuntime runtime;
        u32 texture_bank{};
        std::vector<VideoCommon::EnvRead> reads;
        u64 draws{};
        u64 hash{};
        bool builtin{};
        bool loaded{};
        /// DUFOLIUM_TEST_ANSWERS_PACKED_READS: after Load, `reads` moves here as kind runs of
        /// delta-coded varints and `reads` is left empty. Null for every variant otherwise.
        u16 packed_count{};
        u32 packed_size{};
        std::unique_ptr<u8[]> packed;
    };
    struct Entry {
        std::vector<StoredVariant> variants;
        u32 corrected{};
        bool builtin{};
        bool loaded{};
    };
    struct LoadCount {
        size_t programs{};
        size_t variants{};
        size_t reads{};
        size_t dropped{};
    };

    static u64 Key(size_t set, u64 native_key) noexcept {
        return native_key ^ (0xA45E'0000'0000'0001ULL * set);
    }
    static u64 VariantHash(const StoredRuntime& runtime, u32 texture_bank,
                           std::span<const VideoCommon::EnvRead> reads);
    static u64 PinKey(u64 key, u64 variant) noexcept {
        return (key * 0x9E37'79B9'7F4A'7C15ULL) ^ variant;
    }
    static void Sort(Entry& entry);
    [[nodiscard]] static size_t ReadCount(const StoredVariant& variant) noexcept {
        return variant.packed ? variant.packed_count : variant.reads.size();
    }
    /// The variant's reads, unpacked when they are packed (counted in `unpacked`).
    [[nodiscard]] std::vector<VideoCommon::EnvRead> ReadsOf(const StoredVariant& variant) const;
    /// Packs every loaded variant's reads (DUFOLIUM_TEST_ANSWERS_PACKED_READS=1).
    void PackLoadedReads();
    /// Past MaxVariants, drops the least-drawn variants no pipeline uses; false when the entry
    /// still holds more than MaxKeptVariants and the least drawn were dropped too.
    bool Trim(u64 key, Entry& entry);
    /// Merges a variant into the table, false when the entry is full.
    bool Merge(size_t set, u64 native_key, StoredVariant variant, bool builtin);
    bool LoadFile(const std::filesystem::path& path, bool builtin, LoadCount& count,
                  std::string& error);
    bool Import(const std::filesystem::path& path, LoadCount& count, std::string& error);
    [[nodiscard]] std::vector<u8> Serialize() const;
    [[nodiscard]] std::vector<std::string> ExportLines() const;

    mutable std::mutex mutex;
    std::filesystem::path dir;
    std::string header;
    std::unordered_map<u64, Entry> entries;
    std::unordered_map<u64, std::pair<u8, u64>> entry_keys; ///< set and native key
    std::unordered_set<u64> pinned; ///< PinKey of the variants pipelines use
    std::unordered_set<u64> evicted_variants; ///< PinKey of the variants Trim evicted
    bool loaded{};
    bool dirty{};
    std::chrono::steady_clock::time_point last_log_export{};
    bool logged_export{};

    size_t loaded_programs{};
    size_t loaded_variants{};
    size_t loaded_reads{};
    u64 new_programs{};
    u64 new_variants{};
    u64 new_reads{};
    u64 corrected{};
    u64 full{};
    u64 evicted{};
    u64 evicted_needed{}; ///< evicted variants a draw recorded again
    u64 cut{};
    u64 refused{};
    u64 misses_table{};
    u64 misses_guess{};
    std::array<u64, 3> missing_reads{};       ///< by Origin
    std::array<u64, 6> missing_read_kinds{};  ///< by GuessReadKind
    std::unordered_map<u64, u64> lacking;     ///< PinKey of variants with reads lacked, to count
    u64 lacked_replaced{}; ///< reads lacked by variants a draw's variant replaced
    u64 lacked_drawn{};    ///< reads lacked by variants a draw recorded with the same reads
    u64 replaced{};        ///< variants replaced
    std::atomic<u32> misses_logged{};
    bool packed_reads{};         ///< DUFOLIUM_TEST_ANSWERS_PACKED_READS=1 at Load
    u64 packed_variants{};       ///< variants whose reads were packed at Load
    mutable u64 unpacked{};      ///< packed reads unpacked since Load (guarded by mutex)
};

} // namespace Vulkan
