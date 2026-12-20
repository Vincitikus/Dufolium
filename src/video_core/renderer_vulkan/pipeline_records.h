// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/flat_index.h"

namespace Vulkan {

/// A pipeline a draw used (DUF-115): the draw's state, and per stage the program key, the
/// translation answers variant it was translated with, and its standalone SPIR-V hash. Hashes and
/// state only, no shader code.
struct PipelineRecord {
    std::array<u64, 6> unique_hashes{};
    FixedPipelineState state{};
    std::array<u64, 2> native_keys{}; ///< vertex, fragment; 0 without a fragment stage
    std::array<u64, 2> variants{};
    std::array<u64, 2> standalone_hashes{};
    u64 layout_hash{};
    /// DUF-120: a full pipeline (mesh, task, or stages that don't split). Per program slot, the
    /// stage (Shader::Stage), native key, and answers variant; the split fields above stay 0.
    bool full_path{};
    std::array<u8, 6> full_stages{};
    std::array<u64, 6> full_keys{};
    std::array<u64, 6> full_variants{};
    /// In a file: NeutralStamp (a device-neutral key), the only kind that loads. In memory: this
    /// device's KeyFeaturesStamp once the neutral key is derived (SetNeutral), else NeutralStamp.
    u64 key_features{};

    [[nodiscard]] u64 Id() const noexcept;
    /// The pipeline's hashes and state only, as a draw's cache key holds them.
    [[nodiscard]] static u64 PipelineKey(const std::array<u64, 6>& unique_hashes,
                                         const FixedPipelineState& state) noexcept;
};

/// The pipelines draws used (answers/<title ID>/pipelines.bin), built at boot from the game files'
/// stages.
/// The APK's list ships as builtin-pipelines.bin and the device list holds it plus what this
/// install recorded.
class PipelineRecords {
public:
    static constexpr size_t MaxRecords = size_t{1} << 16;
    /// DUFOLIUM_RECORDS_MAX=<n> (restart; unset: MaxRecords): the list's cap, 65536 to 262144.
    /// A load accepts up to 256 MiB of raw list whatever the cap (neutral records are ~620 B raw
    /// each); a list over ~105k records does not load on builds before this one (64 MiB).
    /// Neutral copies of records sit beside each stamp's own, so a list that keeps every GPU's
    /// records outgrows 65536 (12-14: 61734 records with 13022 neutral on one device; the merge
    /// of all inputs reached 71884).
    [[nodiscard]] static size_t RecordsCap();

    /// Records with this stamp hold a device-neutral key (FixedPipelineState::RefreshNeutral):
    /// no driver fields and every dynamic state filled from the registers.
    static constexpr u64 NeutralStamp = 0x314C'4152'5455'454EULL;
    /// To call before Load: neutral records load as this device's (`features` derive their key in
    /// memory, the file keeps the neutral key). Records of any other stamp (recorded on other
    /// hardware, or before neutral keys) are not loaded, and a pipeline whose neutral key was not
    /// noted is not recorded: every saved record is neutral. Without this call (host tools)
    /// neutral records stay as they are in the file.
    void SetNeutral(const DynamicFeatures& features);
    /// The neutral key of a draw's pipeline key (PipelineRecord::PipelineKey), noted when the key
    /// this device derives from it equals the draw's. The record Add makes for it saves neutral.
    void NoteNeutral(u64 pipeline_key, const FixedPipelineState& neutral);

    /// Loads `dir`/builtin-pipelines.bin, then `dir`/pipelines.bin on top. `key_features` is this
    /// device's KeyFeaturesStamp.
    void Load(const std::filesystem::path& dir, u64 key_features);

    /// A draw's pipeline, stamped with this device's features: false when it is recorded already,
    /// the list is full, or no neutral key was noted for it (NoteNeutral).
    bool Add(PipelineRecord record);

    [[nodiscard]] std::vector<PipelineRecord> Entries() const;

    /// The variant whose stage has the same SPIR-V as `variant`'s (DUF-142): a record with the
    /// same pipeline and stage code under other constant values is kept as this alias.
    [[nodiscard]] std::optional<u64> AliasOf(size_t set, u64 native_key, u64 variant) const;

    /// Drops the records `missing` names (their answers variant is gone), so draws record them
    /// again. Returns how many went.
    size_t Prune(const std::function<bool(const PipelineRecord&)>& missing);
    /// After the first Prune: the load line's drops by cause.
    void LogLoadDrops(size_t variant_missing) const;

    /// Saves the device list when it changed.
    void Save();
    /// DUFOLIUM_TEST_RECORDS_PACK_S=<n> (a test, restart; off unless set): n s after Load, the
    /// loaded records move into zstd chunks of 1024 records in memory and their
    /// vectors are freed. Readers (Entries, Prune, Save, the summary) unpack one
    /// chunk at a time; records added later stay unpacked. Call on the save thread.
    void PackIfDue();
    [[nodiscard]] std::string Summary() const;
    /// The list as Save writes it (host tools; the app saves through Save).
    [[nodiscard]] std::vector<u8> Bytes() const;

    /// DUFOLIUM_TEST_MEMORY_HOLDERS_METER Q9: approximate host heap of the list, sizeof() times
    /// the capacity of each vector and the size of each map and set (node and bucket overhead
    /// not counted). Takes `mutex`.
    [[nodiscard]] u64 ApproxHeapBytes(size_t& records) const {
        std::scoped_lock lock{mutex};
        records = entries.size() - entries_cursor + packed_entries.count;
        return entries.capacity() * sizeof(PipelineRecord) + packed_entries.bytes +
               ids.size() * sizeof(u64) + folds.size() * sizeof(std::pair<const u64, size_t>) +
               stage_canonical.size() * sizeof(std::pair<const u64, u64>) +
               aliases.size() * sizeof(std::pair<const u64, StageAlias>) +
               sealed_aliases.capacity() * sizeof(SealedAlias) + neutral_states.ApproxBytes() +
               neutral_pending.ApproxBytes();
    }

private:
    struct LoadDrops {
        size_t no_first_stage{};
        size_t state_too_large{};
        size_t duplicates{};
        size_t list_full{};
        size_t stamped{}; ///< not neutral: recorded on other hardware or before neutral keys
    };

    struct StageAlias {
        u8 set{};
        u64 native_key{};
        u64 variant{};
        u64 canonical{}; ///< The variant whose stage is built
    };

    bool LoadFile(const std::filesystem::path& path, size_t& count, std::string& error);
    [[nodiscard]] std::vector<u8> Serialize() const;
    /// DUFOLIUM_TEST_RECORDS_PACK_S: Serialize once the list is packed. Takes `mutex` per chunk.
    [[nodiscard]] std::vector<u8> SerializePacked();
    /// Indexes `record` for folding; false when a record with its pipeline key, features, and
    /// stage code is kept already (its variants then become aliases). Called with `mutex` held.
    bool IndexOrFold(const PipelineRecord& record);
    void AddAlias(size_t set, u64 native_key, u64 variant, u64 canonical);
    struct SealedAlias;
    [[nodiscard]] const SealedAlias* FindSealedAlias(u64 key) const;
    [[nodiscard]] size_t AliasCount() const;
    /// Sealed aliases first, then the map's; values only.
    void ForEachAlias(const std::function<void(u8, u64, u64, u64)>& func) const;
    void SealAliases();

    /// DUFOLIUM_TEST_RECORDS_PACK_S: records held as zstd chunks of PipelineRecord arrays.
    struct PackedChunk {
        std::vector<u8> data;
        u32 count{};
    };
    struct PackedList {
        std::vector<PackedChunk> chunks;
        size_t count{};
        u64 bytes{};
        size_t full_path{};
    };
    /// Calls `func` on each packed record of `list` in order, one chunk unpacked at a time.
    void ForEachPacked(const PackedList& list,
                       const std::function<void(const PipelineRecord&)>& func) const;
    /// Erases the packed records `missing` names; returns how many went. `ids_too`: entries.
    /// Takes `mutex` one chunk at a time; call on the save thread without it.
    size_t PrunePacked(PackedList& list,
                       const std::function<bool(const PipelineRecord&)>& missing, bool ids_too);
    /// Packs `vec` from its front, one chunk per lock hold. Takes `mutex`.
    void PackVector(std::vector<PipelineRecord>& vec, size_t& cursor, PackedList& list);
    [[nodiscard]] size_t EntryCount() const noexcept {
        return packed_entries.count + entries.size() - entries_cursor;
    }
    PackedList packed_entries;
    /// Records at the front of `entries` already in the packed list (while packing).
    size_t entries_cursor{};
    bool packed{};
    std::chrono::steady_clock::time_point loaded_at{};
    mutable u64 packed_passes{}; ///< reader passes over packed records
    mutable u64 packed_pass_us{};

    mutable std::mutex mutex;
    std::filesystem::path dir;
    u64 key_features{};
    bool neutral_on{}; ///< SetNeutral was called: neutral records derive to this device at load
    DynamicFeatures neutral_features{};
    /// Neutral keys by id. A save writes only the first Size() bytes of a key, so with
    /// DUFOLIUM_TEST_RECORDS_NEUTRAL_COMPACT (default on; =0 off) only those bytes are kept,
    /// packed in 1 MiB chunks, instead of one whole FixedPipelineState per map node. Find gives the
    /// key back with the bytes past Size() zero, as a load reads it.
    class NeutralStates {
    public:
        /// Only while empty: the mode never changes under stored keys.
        void SetCompact(bool on);
        [[nodiscard]] bool Compact() const noexcept {
            return compact;
        }
        [[nodiscard]] bool Contains(u64 id) const;
        [[nodiscard]] std::optional<FixedPipelineState> Find(u64 id) const;
        bool TryEmplace(u64 id, const FixedPipelineState& state);
        void InsertOrAssign(u64 id, const FixedPipelineState& state);
        void Erase(u64 id);
        void Clear();
        [[nodiscard]] size_t Size() const noexcept {
            return compact ? slots.size() : full.size();
        }
        [[nodiscard]] bool Empty() const noexcept {
            return Size() == 0;
        }
        /// Key bytes held in chunks (compact) and bytes the whole-key nodes' values would hold.
        [[nodiscard]] size_t ChunkBytes() const noexcept {
            return chunks.size() * ChunkSize;
        }
        [[nodiscard]] size_t LiveBytes() const noexcept {
            return live_bytes;
        }
        /// Values plus keys, without node and bucket overhead (as ApproxHeapBytes counts maps).
        [[nodiscard]] size_t ApproxBytes() const noexcept {
            return compact ? ChunkBytes() + slots.size() * sizeof(std::pair<const u64, Slot>)
                           : full.size() * sizeof(std::pair<const u64, FixedPipelineState>);
        }

    private:
        static constexpr size_t ChunkSize = size_t{1} << 20;
        struct Slot {
            u32 chunk{};
            u32 offset : 20 {};
            u32 size : 12 {}; ///< bytes kept: Size(), at most 1008 < 4096
        };
        void Store(Slot& slot, const FixedPipelineState& state, bool reuse);
        void Repack();

        bool compact{};
        std::unordered_map<u64, FixedPipelineState> full;
        std::unordered_map<u64, Slot> slots;
        std::vector<std::unique_ptr<u8[]>> chunks;
        size_t chunk_used{ChunkSize}; ///< bytes used in the last chunk
        size_t live_bytes{};
        size_t dead_bytes{};
    };
    /// The compact store's sizes (log only). Called with `mutex` held.
    [[nodiscard]] std::string NeutralStoreLine() const;
    /// Neutral keys noted for pipeline keys not recorded yet (bounded).
    NeutralStates neutral_pending;
    /// The neutral key of each record that saves neutral, by the record's Id.
    NeutralStates neutral_states;
    size_t neutral_loaded{};    ///< neutral records loaded and derived to this device
    size_t neutral_recorded{};  ///< records added this session with a neutral key
    size_t neutral_unnoted{};   ///< pipelines not recorded: no neutral key noted for them
    std::vector<PipelineRecord> entries;
    FlatIndexSet ids;
    /// Pipeline key, features, and both stages' SPIR-V hashes -> index into `entries`.
    FlatIndexMap<size_t> folds;
    /// Set, native key, and SPIR-V hash -> the first variant seen with that code.
    FlatIndexMap<u64> stage_canonical;
    std::unordered_map<u64, StageAlias> aliases; ///< by set, native key, and variant
    /// DUFOLIUM_TEST_RECORDS_ALIAS_FLAT (default on; =0 off): the aliases loaded at boot, moved
    /// out of `aliases` at the end of the load and sorted by AliasKey; `aliases` then holds only
    /// new ones.
#pragma pack(push, 1)
    struct SealedAlias {
        u8 set;
        u64 native_key;
        u64 variant;
        u64 canonical;
    };
#pragma pack(pop)
    static_assert(sizeof(SealedAlias) == 25);
    std::vector<SealedAlias> sealed_aliases;
    bool alias_flat{};
    bool canonical_kept{}; ///< DUFOLIUM_TEST_RECORDS_CANONICAL_KEPT
    size_t fold_canonicals{}; ///< folded records with a stage code not yet canonical
    size_t folded_at_load{};
    u64 new_aliases{};
    size_t loaded_entries{};
    LoadDrops drops;
    u64 new_entries{};
    u64 full{}; ///< Add calls refused, list full (a pipeline built again counts again)
    std::unordered_set<u64> full_ids; ///< distinct ids of those, bounded by the cap
    u64 pruned{};
    bool loaded{};
    bool dirty{};
};

} // namespace Vulkan
