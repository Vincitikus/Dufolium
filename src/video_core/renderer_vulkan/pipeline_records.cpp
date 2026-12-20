// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <optional>
#include <span>
#include <type_traits>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/cityhash.h"
#include "common/logging.h"
#include "common/profile_dir.h"
#include "common/table_fsync.h"
#include "common/zstd_compression.h"
#include "video_core/renderer_vulkan/pipeline_records.h"

namespace Vulkan {
namespace {

constexpr u32 RecordsMagic = 0x31525045; // "EPR1"
/// 2 adds full-path records (DUF-120); 3 stamps each record with its key features (DUF-126);
/// 4 adds the stage aliases after the records (DUF-142).
/// Lists of version 1 and 2 hold no neutral records: nothing in them loads.
constexpr u32 RecordsVersion = 4;

u64 Mix(u64 hash, u64 value) {
    return hash ^ (value + 0x9E37'79B9'7F4A'7C15ULL + (hash << 6) + (hash >> 2));
}

u64 StageCodeKey(size_t set, u64 native_key, u64 code_hash) {
    return Mix(Mix(native_key * 0xC2B2'AE3D'27D4'EB4FULL, code_hash), set + 1);
}

u64 AliasKey(size_t set, u64 native_key, u64 variant) {
    return Mix(Mix(native_key * 0x85EB'CA77'C2B2'AE63ULL, variant), set + 1);
}
constexpr size_t HeaderSize = 32;
/// DUFOLIUM_RECORDS_MAX: the largest cap.
constexpr size_t MaxRecordsCeiling = size_t{1} << 18;
/// The largest raw (decompressed) list a load accepts, whatever the cap (1 KiB per record of the
/// largest cap; was 64 MiB): a list saved under a larger DUFOLIUM_RECORDS_MAX still loads,
/// truncated to the cap, after the switch is removed.
constexpr size_t MaxRecordsBytes = MaxRecordsCeiling * 1024;

/// DUFOLIUM_TEST_RECORDS_PACK_S: records per packed chunk (~1.3 MiB unpacked).
constexpr size_t PackChunkRecords = 1024;
static_assert(std::is_trivially_copyable_v<PipelineRecord>);

/// DUFOLIUM_TEST_RECORDS_PACK_S: one chunk's records as zstd. CompressDataZSTD sizes its vector
/// for the worst case (ZSTD_compressBound, ~1.26 MiB a chunk, zero-filled) and only resizes it
/// down, so without the copy each chunk kept ~1.26 MiB (MBS-1: 79 MiB in 64 blocks).
std::vector<u8> PackRecords(const PipelineRecord* records, size_t count) {
    std::vector<u8> packed = Common::Compression::CompressDataZSTDDefault(
        reinterpret_cast<const u8*>(records), count * sizeof(PipelineRecord));
    packed.shrink_to_fit();
    return packed;
}

/// DUFOLIUM_TEST_RECORDS_PACK_S=<n>: seconds after the load, or -1 when off. Echoed once.
long PackSeconds() {
    static const long seconds = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_RECORDS_PACK_S");
        const long parsed = value != nullptr && value[0] >= '0' && value[0] <= '9'
                                ? std::strtol(value, nullptr, 10)
                                : -1;
        if (parsed >= 0) {
            LOG_INFO(Render_Vulkan,
                     "Pipeline records pack: on, {} s after the load (DUFOLIUM_TEST_RECORDS_PACK_S={})",
                     parsed, value);
        } else {
            LOG_INFO(Render_Vulkan, "Pipeline records pack: off (DUFOLIUM_TEST_RECORDS_PACK_S={})",
                     value != nullptr ? value : "unset");
        }
        return parsed;
    }();
    return seconds;
}
} // namespace

size_t PipelineRecords::RecordsCap() {
    static const size_t cap = [] {
        const char* const value = std::getenv("DUFOLIUM_RECORDS_MAX");
        const unsigned long long parsed =
            value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        const size_t result =
            parsed == 0 ? MaxRecords
                        : static_cast<size_t>(std::clamp<unsigned long long>(
                              parsed, MaxRecords, MaxRecordsCeiling));
        // Upper bound: a list must decompress within MaxRecordsBytes (256 MiB here; builds
        // before this read 64 MiB). Neutral records take ~620 B raw each (neutral r07: 61754
        // records, 38.3 MB raw), so a list over ~105k records does not load on older builds.
        LOG_INFO(Render_Vulkan, "Pipeline records: list cap {} ({})", result,
                 value != nullptr ? "DUFOLIUM_RECORDS_MAX" : "default");
        return result;
    }();
    return cap;
}

namespace {

class Writer {
public:
    template <typename T>
    void Put(const T& value) {
        const auto* bytes = reinterpret_cast<const u8*>(&value);
        data.insert(data.end(), bytes, bytes + sizeof(T));
    }
    void PutBytes(std::span<const u8> bytes) {
        data.insert(data.end(), bytes.begin(), bytes.end());
    }
    std::vector<u8> data;
};

class Reader {
public:
    explicit Reader(std::span<const u8> data_) : data{data_} {}
    template <typename T>
    bool Get(T& value) {
        return GetBytes({reinterpret_cast<u8*>(&value), sizeof(T)});
    }
    bool GetBytes(std::span<u8> bytes) {
        if (data.size() - position < bytes.size()) {
            return false;
        }
        std::memcpy(bytes.data(), data.data() + position, bytes.size());
        position += bytes.size();
        return true;
    }

private:
    std::span<const u8> data;
    size_t position{};
};

std::span<const u8> StateBytes(const FixedPipelineState& state) {
    return {reinterpret_cast<const u8*>(&state), state.Size()};
}

void PutRecord(Writer& out, const PipelineRecord& record) {
    out.Put(record.unique_hashes);
    const auto state = StateBytes(record.state);
    out.Put(static_cast<u16>(state.size()));
    out.PutBytes(state);
    out.Put(record.native_keys);
    out.Put(record.variants);
    out.Put(record.standalone_hashes);
    out.Put(record.layout_hash);
    out.Put(static_cast<u8>(record.full_path ? 1 : 0));
    if (record.full_path) {
        out.Put(record.full_stages);
        out.Put(record.full_keys);
        out.Put(record.full_variants);
    }
    out.Put(record.key_features);
}

bool GetRecord(Reader& in, PipelineRecord& record, u32 version) {
    u16 state_size{};
    if (!in.Get(record.unique_hashes) || !in.Get(state_size) ||
        state_size > sizeof(FixedPipelineState) ||
        !in.GetBytes({reinterpret_cast<u8*>(&record.state), state_size}) ||
        !in.Get(record.native_keys) || !in.Get(record.variants) ||
        !in.Get(record.standalone_hashes) || !in.Get(record.layout_hash)) {
        return false;
    }
    if (version < 2) {
        return true;
    }
    u8 flags{};
    if (!in.Get(flags)) {
        return false;
    }
    record.full_path = (flags & 1) != 0;
    if (record.full_path && !(in.Get(record.full_stages) && in.Get(record.full_keys) &&
                              in.Get(record.full_variants))) {
        return false;
    }
    return version < 3 || in.Get(record.key_features);
}

bool HasFirstStage(const PipelineRecord& record) {
    if (!record.full_path) {
        return record.native_keys[0] != 0;
    }
    return std::ranges::any_of(record.full_keys, [](u64 key) { return key != 0; });
}

bool WriteFile(const std::filesystem::path& path, std::span<const u8> bytes) {
    auto tmp = path;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        if (!out) {
            return false;
        }
    }
    static_cast<void>(Common::TableFsync::SyncBeforeRename(tmp));
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    return !ec;
}

} // Anonymous namespace

u64 PipelineRecord::Id() const noexcept {
    Writer out;
    out.Put(unique_hashes);
    out.PutBytes(StateBytes(state));
    out.Put(native_keys);
    out.Put(variants);
    if (full_path) {
        out.Put(full_stages);
        out.Put(full_keys);
        out.Put(full_variants);
    }
    return Common::CityHash64(reinterpret_cast<const char*>(out.data.data()), out.data.size());
}

u64 PipelineRecord::PipelineKey(const std::array<u64, 6>& unique_hashes,
                                const FixedPipelineState& state) noexcept {
    Writer out;
    out.Put(unique_hashes);
    out.PutBytes(StateBytes(state));
    return Common::CityHash64(reinterpret_cast<const char*>(out.data.data()), out.data.size());
}

bool PipelineRecords::LoadFile(const std::filesystem::path& path, size_t& count,
                               std::string& error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return false;
    }
    const auto size = static_cast<size_t>(in.tellg());
    if (size < HeaderSize || size > MaxRecordsBytes) {
        error = "bad size";
        return false;
    }
    std::vector<u8> file(size);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(file.data()), static_cast<std::streamsize>(size));
    Reader header{file};
    u32 magic{};
    u32 version{};
    u32 state_size{};
    u32 reserved{};
    u64 raw_size{};
    u64 checksum{};
    if (!in || !header.Get(magic) || !header.Get(version) || !header.Get(state_size) ||
        !header.Get(reserved) || !header.Get(raw_size) || !header.Get(checksum) ||
        magic != RecordsMagic) {
        error = "not a pipeline list";
        return false;
    }
    if (version == 0 || version > RecordsVersion || state_size != sizeof(FixedPipelineState)) {
        error = fmt::format("version {}/state {} bytes, this build reads {}/{}", version,
                            state_size, RecordsVersion, sizeof(FixedPipelineState));
        return false;
    }
    const auto raw = Common::Compression::TryDecompressDataZSTD(
        std::span{file}.subspan(HeaderSize), MaxRecordsBytes);
    if (!raw || raw->size() != raw_size ||
        Common::CityHash64(reinterpret_cast<const char*>(raw->data()), raw->size()) != checksum) {
        error = "bad checksum";
        return false;
    }
    Reader body{*raw};
    u32 entry_count{};
    if (!body.Get(entry_count)) {
        error = "cut short";
        return false;
    }
    std::unordered_set<u64> file_ids;
    for (u32 index = 0; index < entry_count; ++index) {
        PipelineRecord record;
        if (!GetRecord(body, record, version)) {
            error = "cut short";
            return false;
        }
        if (version < 3 || record.key_features != NeutralStamp) {
            // Recorded on other hardware or before neutral keys: never loaded, and the next save
            // of this device's list leaves it out.
            ++drops.stamped;
            dirty = true;
            continue;
        }
        std::optional<FixedPipelineState> neutral;
        if (neutral_on) {
            neutral = record.state;
            record.state = FixedPipelineState::FromNeutral(record.state, neutral_features);
            record.key_features = key_features;
        }
        if (!HasFirstStage(record)) {
            ++drops.no_first_stage;
            continue;
        }
        if (record.state.Size() > sizeof(FixedPipelineState)) {
            ++drops.state_too_large;
            continue;
        }
        const u64 id = record.Id();
        if (!file_ids.insert(id).second) {
            ++drops.duplicates;
            continue;
        }
        if (ids.contains(id)) {
            continue;
        }
        if (entries.size() >= RecordsCap()) {
            ++drops.list_full;
            continue;
        }
        ids.insert(id);
        entries.push_back(record);
        if (neutral) {
            neutral_states.InsertOrAssign(id, *neutral);
            ++neutral_loaded;
        }
        ++count;
    }
    if (version < 4) {
        return true;
    }
    u32 alias_count{};
    if (!body.Get(alias_count)) {
        error = "cut short";
        return false;
    }
    for (u32 index = 0; index < alias_count; ++index) {
        StageAlias alias;
        if (!body.Get(alias.set) || !body.Get(alias.native_key) || !body.Get(alias.variant) ||
            !body.Get(alias.canonical)) {
            error = "cut short";
            return false;
        }
        AddAlias(alias.set, alias.native_key, alias.variant, alias.canonical);
    }
    return true;
}

void PipelineRecords::AddAlias(size_t set, u64 native_key, u64 variant, u64 canonical) {
    if (set > 1 || variant == canonical || variant == 0 || canonical == 0) {
        return;
    }
    const u64 key = AliasKey(set, native_key, variant);
    if (!sealed_aliases.empty() && FindSealedAlias(key) != nullptr) {
        return;
    }
    const bool inserted =
        aliases.try_emplace(key, StageAlias{static_cast<u8>(set), native_key, variant, canonical})
            .second;
    if (inserted && loaded) {
        ++new_aliases;
        dirty = true;
    }
}

bool PipelineRecords::IndexOrFold(const PipelineRecord& record) {
    if (record.full_path || record.standalone_hashes[0] == 0) {
        return true;
    }
    u64 fold = Mix(PipelineRecord::PipelineKey(record.unique_hashes, record.state),
                   record.key_features);
    fold = Mix(Mix(fold, record.standalone_hashes[0]), record.standalone_hashes[1]);
    const bool kept = folds.try_emplace(fold, entries.size()).second;
    bool canonical_from_fold = false;
    for (size_t set = 0; set < 2; ++set) {
        const u64 native_key = record.native_keys[set];
        const u64 code = record.standalone_hashes[set];
        if (native_key == 0 || code == 0 || record.variants[set] == 0) {
            continue;
        }
        const u64 stage_key = StageCodeKey(set, native_key, code);
        if (!kept && canonical_kept && !stage_canonical.contains(stage_key)) {
            // A folded record is never built, so its variant must not become the stage's
            // canonical; the next kept record with this stage code sets it.
            canonical_from_fold = true;
            continue;
        }
        const auto [canonical, inserted] =
            stage_canonical.try_emplace(stage_key, record.variants[set]);
        if (!inserted) {
            AddAlias(set, native_key, record.variants[set], canonical);
        } else if (!kept) {
            canonical_from_fold = true;
        }
    }
    if (canonical_from_fold) {
        ++fold_canonicals;
    }
    return kept;
}

std::optional<u64> PipelineRecords::AliasOf(size_t set, u64 native_key, u64 variant) const {
    std::scoped_lock lock{mutex};
    const u64 key = AliasKey(set, native_key, variant);
    const auto it = aliases.find(key);
    if (it == aliases.end()) {
        if (!sealed_aliases.empty()) {
            if (const SealedAlias* const sealed = FindSealedAlias(key)) {
                return sealed->canonical;
            }
        }
        return std::nullopt;
    }
    return it->second.canonical;
}

const PipelineRecords::SealedAlias* PipelineRecords::FindSealedAlias(u64 key) const {
    // Sorted by AliasKey, which is computed from the entry: no stored key.
    const auto it = std::lower_bound(
        sealed_aliases.begin(), sealed_aliases.end(), key,
        [](const SealedAlias& alias, u64 value) {
            return AliasKey(alias.set, alias.native_key, alias.variant) < value;
        });
    if (it == sealed_aliases.end() || AliasKey(it->set, it->native_key, it->variant) != key) {
        return nullptr;
    }
    return &*it;
}

size_t PipelineRecords::AliasCount() const {
    return aliases.size() + sealed_aliases.size();
}

void PipelineRecords::ForEachAlias(
    const std::function<void(u8, u64, u64, u64)>& func) const {
    for (const SealedAlias& alias : sealed_aliases) {
        func(alias.set, alias.native_key, alias.variant, alias.canonical);
    }
    for (const auto& [key, alias] : aliases) {
        func(alias.set, alias.native_key, alias.variant, alias.canonical);
    }
}

void PipelineRecords::SealAliases() {
    // After the load the aliases only grow by a few thousand a session: the loaded ones move into
    // one sorted array of 25-byte entries (no map node, bucket, or stored key each).
    const size_t map_count = aliases.size();
    sealed_aliases.reserve(sealed_aliases.size() + map_count);
    for (const auto& [key, alias] : aliases) {
        sealed_aliases.push_back(
            SealedAlias{alias.set, alias.native_key, alias.variant, alias.canonical});
    }
    std::sort(sealed_aliases.begin(), sealed_aliases.end(),
              [](const SealedAlias& a, const SealedAlias& b) {
                  return AliasKey(a.set, a.native_key, a.variant) <
                         AliasKey(b.set, b.native_key, b.variant);
              });
    sealed_aliases.shrink_to_fit();
    std::unordered_map<u64, StageAlias>{}.swap(aliases);
    LOG_INFO(Render_Vulkan,
             "Pipeline records: {} loaded aliases sealed into a sorted array of {:.1f} MiB "
             "(DUFOLIUM_TEST_RECORDS_ALIAS_FLAT); the map held them in about {:.1f} MiB",
             sealed_aliases.size(),
             static_cast<double>(sealed_aliases.capacity() * sizeof(SealedAlias)) / 1048576.0,
             static_cast<double>(map_count * (sizeof(std::pair<const u64, StageAlias>) + 24)) /
                 1048576.0);
}

void PipelineRecords::SetNeutral(const DynamicFeatures& features) {
    std::scoped_lock lock{mutex};
    neutral_on = true;
    neutral_features = features;
    const char* const compact = std::getenv("DUFOLIUM_TEST_RECORDS_NEUTRAL_COMPACT");
    // Default on (measured: neutral key store 46.7 -> 20.0 MiB, ledger 12-20 01:45); =0 turns
    // it off.
    const bool compact_on = compact == nullptr || compact[0] != '0';
    neutral_states.SetCompact(compact_on);
    neutral_pending.SetCompact(compact_on);
    LOG_INFO(Render_Vulkan,
             "Pipeline records: neutral keys kept as their saved bytes only: {}",
             neutral_states.Compact() ? "on (default; DUFOLIUM_TEST_RECORDS_NEUTRAL_COMPACT=0 "
                                        "turns it off)"
             : compact_on             ? "off (keys were stored before the switch was read)"
                                      : "off (DUFOLIUM_TEST_RECORDS_NEUTRAL_COMPACT=0)");
    LOG_INFO(Render_Vulkan,
             "Pipeline records: neutral only: neutral records (no device data) load as this "
             "device's, records of any other stamp are not loaded, and only pipelines with a "
             "noted neutral key are recorded");
}

void PipelineRecords::NoteNeutral(u64 pipeline_key, const FixedPipelineState& neutral) {
    std::scoped_lock lock{mutex};
    if (!neutral_on) {
        return;
    }
    if (neutral_pending.Size() >= 16384) {
        neutral_pending.Clear();
    }
    neutral_pending.InsertOrAssign(pipeline_key, neutral);
}

void PipelineRecords::Load(const std::filesystem::path& dir_, u64 key_features_) {
    std::scoped_lock lock{mutex};
    const char* const alias_flat_value = std::getenv("DUFOLIUM_TEST_RECORDS_ALIAS_FLAT");
    // Default on (measured: alias store 9.7 -> 3.8 MiB, ledger 12-20 01:45); =0 turns it off.
    alias_flat = alias_flat_value == nullptr || alias_flat_value[0] != '0';
    LOG_INFO(Render_Vulkan, "Pipeline records: loaded aliases kept in a sorted array: {}",
             alias_flat ? "on (default; DUFOLIUM_TEST_RECORDS_ALIAS_FLAT=0 turns it off)"
                        : "off (DUFOLIUM_TEST_RECORDS_ALIAS_FLAT=0)");
    const char* const canonical_kept_value =
        std::getenv("DUFOLIUM_TEST_RECORDS_CANONICAL_KEPT");
    // Default on (ledger RCK-PLAY 12-20 15:26: flat, no regression in an 85 min play session);
    // =0 turns it off.
    canonical_kept = canonical_kept_value == nullptr || canonical_kept_value[0] != '0';
    LOG_INFO(Render_Vulkan,
             "Pipeline records: stage canonicals set by kept records only: {}",
             canonical_kept ? "on (default; DUFOLIUM_TEST_RECORDS_CANONICAL_KEPT=0 turns it off)"
                            : "off (DUFOLIUM_TEST_RECORDS_CANONICAL_KEPT=0)");
    ids.SetFlat(FlatIndexesOn());
    folds.SetFlat(FlatIndexesOn());
    stage_canonical.SetFlat(FlatIndexesOn());
    LOG_INFO(Render_Vulkan, "Pipeline lists: lookup sets and maps kept flat: {}",
             ids.Flat() ? "on (default)"
             : FlatIndexesOn() ? "off (the records were indexed before the switch was read)"
                               : "off (DUFOLIUM_TEST_FLAT_INDEXES=0)");
    dir = dir_;
    key_features = key_features_;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::string notes;
    using Common::Profiles::FileName;
    using Common::Profiles::Table;
    for (const std::string& name :
         {FileName(dir, Table::Pipelines, true), FileName(dir, Table::Pipelines, false)}) {
        const auto path = dir / name;
        if (!std::filesystem::exists(path, ec)) {
            notes += fmt::format(", {} none", name);
            continue;
        }
        size_t count{};
        std::string error;
        LoadFile(path, count, error);
        notes += fmt::format(", {} {} new", name, count);
        if (!error.empty()) {
            notes += fmt::format(" (ignored: {})", error);
        }
    }
    // DUF-142: records of one pipeline whose stages have the same SPIR-V under other constant
    // values fold into the first; their variants become aliases of its stages (T-146: all 3,587
    // new variants matched a stage built before, +3,565 records a run).
    std::vector<PipelineRecord> unfolded = std::move(entries);
    entries.clear();
    entries.reserve(unfolded.size());
    for (PipelineRecord& record : unfolded) {
        if (IndexOrFold(record)) {
            entries.push_back(std::move(record));
        } else {
            ids.erase(record.Id());
            ++folded_at_load;
        }
    }
    loaded_entries = entries.size();
    loaded = true;
    if (folded_at_load != 0) {
        dirty = true;
    }
    LOG_INFO(Render_Vulkan,
             "Pipeline records: {} loaded from {}{}; {} not neutral left out (features {:016x} "
             "here); {} duplicates folded into aliases, {} aliases",
             loaded_entries, dir.filename().string(), notes, drops.stamped, key_features,
             folded_at_load, aliases.size());
    // Both states: off counts folded records whose variant became a stage's canonical (a
    // variant no kept record builds); on counts folded records kept out of the canonicals.
    LOG_INFO(Render_Vulkan,
             "Pipeline records: {} folded records {} (DUFOLIUM_TEST_RECORDS_CANONICAL_KEPT={})",
             fold_canonicals,
             canonical_kept ? "left a stage canonical to a kept record"
                            : "set a stage canonical no kept record builds",
             canonical_kept ? "on" : "0");
    if (alias_flat) {
        SealAliases();
    }
    if (ids.Flat()) {
        LOG_INFO(Render_Vulkan,
                 "Pipeline records: flat lookups (DUFOLIUM_TEST_FLAT_INDEXES): {} ids, {} folds, "
                 "{} stage codes",
                 ids.size(), folds.size(), stage_canonical.size());
    }
    // Both states, so a control lap reads the node kind's bytes for the same lists.
    LOG_INFO(Render_Vulkan,
             "Flat index memory, pipeline records (DUFOLIUM_TEST_FLAT_INDEXES={}): {} entries "
             "hold {} KiB (ids {}, folds {}, stage codes {} KiB)",
             ids.Flat() ? "1" : "off", ids.size() + folds.size() + stage_canonical.size(),
             (ids.HeldBytes() + folds.HeldBytes() + stage_canonical.HeldBytes()) / 1024,
             ids.HeldBytes() / 1024, folds.HeldBytes() / 1024, stage_canonical.HeldBytes() / 1024);
    if (neutral_states.Compact()) {
        LOG_INFO(Render_Vulkan, "{}", NeutralStoreLine());
    }
    LOG_INFO(Render_Vulkan,
             "Pipeline records: {} neutral records derived to this device's key at load",
             neutral_loaded);
    loaded_at = std::chrono::steady_clock::now();
    static_cast<void>(PackSeconds()); // echo at load
}

bool PipelineRecords::Add(PipelineRecord record) {
    record.key_features = key_features;
    std::scoped_lock lock{mutex};
    if (!loaded || !HasFirstStage(record)) {
        return false;
    }
    if (ids.contains(record.Id())) {
        return false; // recorded already: not a refusal, even with the list full
    }
    // Only neutral records are saved: a pipeline whose neutral key was not noted (its key does
    // not derive back from one, or SetNeutral was not called) is not recorded.
    const auto noted =
        neutral_on ? neutral_pending.Find(PipelineRecord::PipelineKey(record.unique_hashes,
                                                                      record.state))
                   : std::nullopt;
    if (!noted) {
        ++neutral_unnoted;
        return false;
    }
    if (EntryCount() >= RecordsCap()) {
        ++full;
        // Distinct pipelines refused (bounded): a pipeline evicted and built again counts once.
        if (full_ids.size() < RecordsCap()) {
            full_ids.insert(record.Id());
        }
        return false;
    }
    if (!IndexOrFold(record)) {
        return false;
    }
    ids.insert(record.Id());
    neutral_states.InsertOrAssign(record.Id(), *noted);
    ++neutral_recorded;
    entries.push_back(record);
    ++new_entries;
    dirty = true;
    return true;
}

std::vector<PipelineRecord> PipelineRecords::Entries() const {
    std::scoped_lock lock{mutex};
    if (packed_entries.count == 0) {
        return entries;
    }
    std::vector<PipelineRecord> all;
    all.reserve(EntryCount());
    const auto push = [&all](const PipelineRecord& record) { all.push_back(record); };
    ForEachPacked(packed_entries, push);
    all.insert(all.end(), entries.begin() + static_cast<std::ptrdiff_t>(entries_cursor),
               entries.end());
    return all;
}

size_t PipelineRecords::Prune(const std::function<bool(const PipelineRecord&)>& missing) {
    size_t dropped{};
    {
        std::scoped_lock lock{mutex};
        const size_t before = entries.size();
        std::erase_if(entries, [&](const PipelineRecord& record) {
            if (!missing(record)) {
                return false;
            }
            ids.erase(record.Id());
            return true;
        });
        dropped = before - entries.size();
    }
    // Packing and Prune both run on the save thread after the load: the cursors are 0 here, and
    // only this thread changes the packed lists. PrunePacked takes the lock one chunk at a time.
    dropped += PrunePacked(packed_entries, missing, true);
    std::scoped_lock lock{mutex};
    if (dropped != 0) {
        pruned += dropped;
        dirty = true;
    }
    return dropped;
}

void PipelineRecords::LogLoadDrops(size_t variant_missing) const {
    std::scoped_lock lock{mutex};
    LOG_INFO(Render_Vulkan,
             "Pipeline records: {} dropped at load: {} without a first stage, {} state too large, "
             "{} duplicates in a file, {} list full, {} answers variant missing, {} not neutral",
             drops.no_first_stage + drops.state_too_large + drops.duplicates + drops.list_full +
                 variant_missing + drops.stamped,
             drops.no_first_stage, drops.state_too_large, drops.duplicates, drops.list_full,
             variant_missing, drops.stamped);
}

std::vector<u8> PipelineRecords::Serialize() const {
    Writer raw;
    raw.Put(u32{});
    u32 count{};
    // Only neutral records are written: a record with its neutral key, or one loaded as it is in
    // the file (no SetNeutral). Nothing in the list is of another stamp.
    const auto put = [&](const PipelineRecord& record) {
        if (const auto state = neutral_states.Find(record.Id())) {
            PipelineRecord neutral = record;
            neutral.state = *state;
            neutral.key_features = NeutralStamp;
            PutRecord(raw, neutral);
            ++count;
        } else if (record.key_features == NeutralStamp) {
            PutRecord(raw, record);
            ++count;
        }
    };
    ForEachPacked(packed_entries, put);
    for (size_t index = entries_cursor; index < entries.size(); ++index) {
        put(entries[index]);
    }
    raw.Put(static_cast<u32>(AliasCount()));
    ForEachAlias([&raw](u8 set, u64 native_key, u64 variant, u64 canonical) {
        raw.Put(set);
        raw.Put(native_key);
        raw.Put(variant);
        raw.Put(canonical);
    });
    std::memcpy(raw.data.data(), &count, sizeof(count));
    const std::vector<u8> packed =
        Common::Compression::CompressDataZSTDDefault(raw.data.data(), raw.data.size());
    Writer file;
    file.Put(RecordsMagic);
    file.Put(RecordsVersion);
    file.Put(static_cast<u32>(sizeof(FixedPipelineState)));
    file.Put(u32{});
    file.Put(static_cast<u64>(raw.data.size()));
    file.Put(Common::CityHash64(reinterpret_cast<const char*>(raw.data.data()), raw.data.size()));
    file.PutBytes(packed);
    return std::move(file.data);
}

std::vector<u8> PipelineRecords::SerializePacked() {
    // As Serialize, with the lock taken one packed chunk at a time (only this thread changes the
    // packed list) and the compression outside it. Records Add appends meanwhile are in the tail.
    Writer raw;
    raw.Put(u32{});
    u32 count{};
    // Only neutral records are written: a record with its neutral key, or one loaded as it is in
    // the file (no SetNeutral). Nothing in the list is of another stamp.
    const auto put = [&](const PipelineRecord& record) {
        if (const auto state = neutral_states.Find(record.Id())) {
            PipelineRecord neutral = record;
            neutral.state = *state;
            neutral.key_features = NeutralStamp;
            PutRecord(raw, neutral);
            ++count;
        } else if (record.key_features == NeutralStamp) {
            PutRecord(raw, record);
            ++count;
        }
    };
    const auto begin = std::chrono::steady_clock::now();
    std::vector<PipelineRecord> buffer;
    for (size_t index = 0;; ++index) {
        std::scoped_lock lock{mutex};
        if (index >= packed_entries.chunks.size()) {
            break;
        }
        const PackedChunk& chunk = packed_entries.chunks[index];
        buffer.resize(chunk.count);
        const std::span<u8> out{reinterpret_cast<u8*>(buffer.data()),
                                buffer.size() * sizeof(PipelineRecord)};
        if (Common::Compression::DecompressDataZSTD(chunk.data, out) != out.size()) {
            continue;
        }
        for (const PipelineRecord& record : buffer) {
            put(record);
        }
    }
    {
        std::scoped_lock lock{mutex};
        for (size_t index = entries_cursor; index < entries.size(); ++index) {
            put(entries[index]);
        }
        raw.Put(static_cast<u32>(AliasCount()));
        ForEachAlias([&raw](u8 set, u64 native_key, u64 variant, u64 canonical) {
            raw.Put(set);
            raw.Put(native_key);
            raw.Put(variant);
            raw.Put(canonical);
        });
        ++packed_passes;
        packed_pass_us += static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                               std::chrono::steady_clock::now() - begin)
                                               .count());
    }
    std::memcpy(raw.data.data(), &count, sizeof(count));
    const std::vector<u8> packed_raw =
        Common::Compression::CompressDataZSTDDefault(raw.data.data(), raw.data.size());
    Writer file;
    file.Put(RecordsMagic);
    file.Put(RecordsVersion);
    file.Put(static_cast<u32>(sizeof(FixedPipelineState)));
    file.Put(u32{});
    file.Put(static_cast<u64>(raw.data.size()));
    file.Put(Common::CityHash64(reinterpret_cast<const char*>(raw.data.data()), raw.data.size()));
    file.PutBytes(packed_raw);
    return std::move(file.data);
}

void PipelineRecords::Save() {
    std::vector<u8> file;
    {
        std::scoped_lock lock{mutex};
        if (!loaded) {
            return;
        }
        if (!dirty) {
            return;
        }
        dirty = false;
        if (packed_entries.count == 0) {
            file = Serialize();
        }
    }
    if (file.empty()) {
        file = SerializePacked();
    }
    const auto path = dir / Common::Profiles::FileName(dir, Common::Profiles::Table::Pipelines,
                                                       false);
    if (!WriteFile(path, file)) {
        LOG_WARNING(Render_Vulkan, "Pipeline records: saving {} failed", path.string());
    }
}

std::vector<u8> PipelineRecords::Bytes() const {
    std::scoped_lock lock{mutex};
    return Serialize();
}

std::string PipelineRecords::Summary() const {
    std::scoped_lock lock{mutex};
    const auto full_path =
        packed_entries.full_path +
        static_cast<size_t>(std::count_if(
            entries.begin() + static_cast<std::ptrdiff_t>(entries_cursor), entries.end(),
            [](const PipelineRecord& record) { return record.full_path; }));
    return fmt::format("Pipeline records: {} (+{} new, {} full-path, {} pruned for a missing "
                       "variant), list full {} ({} distinct pipelines), +{} aliases ({} in all, {} folded at load), "
                       "{} not neutral left out at load; neutral: {} loaded, {} recorded, {} not "
                       "recorded without a neutral key, {} saved neutral",
                       EntryCount(), new_entries, full_path, pruned, full, full_ids.size(),
                       new_aliases,
                       AliasCount(), folded_at_load, drops.stamped, neutral_loaded,
                       neutral_recorded, neutral_unnoted, neutral_states.Size()) +
           (packed ? fmt::format("; packed: {} records in {:.1f} MiB, {} reader "
                                 "passes {} ms (DUFOLIUM_TEST_RECORDS_PACK_S)",
                                 packed_entries.count,
                                 static_cast<double>(packed_entries.bytes) / 1048576.0,
                                 packed_passes, packed_pass_us / 1000)
                   : std::string{}) +
           (neutral_states.Compact() ? "; " + NeutralStoreLine() : std::string{});
}

std::string PipelineRecords::NeutralStoreLine() const {
    const auto mib = [](size_t bytes) { return static_cast<double>(bytes) / 1048576.0; };
    return fmt::format("neutral keys compact (DUFOLIUM_TEST_RECORDS_NEUTRAL_COMPACT): {} saved "
                       "keys {:.1f} MiB in {:.0f} MiB of chunks, {} noted keys {:.1f} MiB in "
                       "{:.0f} MiB; whole keys would hold {:.1f} MiB",
                       neutral_states.Size(), mib(neutral_states.LiveBytes()),
                       mib(neutral_states.ChunkBytes()), neutral_pending.Size(),
                       mib(neutral_pending.LiveBytes()), mib(neutral_pending.ChunkBytes()),
                       mib((neutral_states.Size() + neutral_pending.Size()) *
                           sizeof(FixedPipelineState)));
}

void PipelineRecords::NeutralStates::SetCompact(bool on) {
    if (Empty()) {
        compact = on;
    }
}

bool PipelineRecords::NeutralStates::Contains(u64 id) const {
    return compact ? slots.contains(id) : full.contains(id);
}

std::optional<FixedPipelineState> PipelineRecords::NeutralStates::Find(u64 id) const {
    if (!compact) {
        const auto it = full.find(id);
        if (it == full.end()) {
            return std::nullopt;
        }
        return it->second;
    }
    const auto it = slots.find(id);
    if (it == slots.end()) {
        return std::nullopt;
    }
    // The bytes past Size() are zero, as GetRecord leaves them: a save writes the same bytes.
    FixedPipelineState state{};
    std::memcpy(&state, chunks[it->second.chunk].get() + it->second.offset, it->second.size);
    return state;
}

bool PipelineRecords::NeutralStates::TryEmplace(u64 id, const FixedPipelineState& state) {
    if (!compact) {
        return full.try_emplace(id, state).second;
    }
    const auto [it, inserted] = slots.try_emplace(id);
    if (inserted) {
        Store(it->second, state, false);
    }
    return inserted;
}

void PipelineRecords::NeutralStates::InsertOrAssign(u64 id, const FixedPipelineState& state) {
    if (!compact) {
        full.insert_or_assign(id, state);
        return;
    }
    const auto [it, inserted] = slots.try_emplace(id);
    Store(it->second, state, !inserted);
    Repack();
}

void PipelineRecords::NeutralStates::Erase(u64 id) {
    if (!compact) {
        full.erase(id);
        return;
    }
    const auto it = slots.find(id);
    if (it == slots.end()) {
        return;
    }
    live_bytes -= it->second.size;
    dead_bytes += it->second.size;
    slots.erase(it);
    Repack();
}

void PipelineRecords::NeutralStates::Clear() {
    full.clear();
    slots.clear();
    chunks.clear();
    chunk_used = ChunkSize;
    live_bytes = 0;
    dead_bytes = 0;
}

void PipelineRecords::NeutralStates::Store(Slot& slot, const FixedPipelineState& state,
                                           bool reuse) {
    const size_t size = state.Size();
    if (reuse) {
        live_bytes -= slot.size;
        if (size <= slot.size) {
            dead_bytes += slot.size - size;
            std::memcpy(chunks[slot.chunk].get() + slot.offset, &state, size);
            slot.size = static_cast<u32>(size);
            live_bytes += size;
            return;
        }
        dead_bytes += slot.size;
    }
    if (chunk_used + size > ChunkSize) {
        chunks.push_back(std::unique_ptr<u8[]>(new u8[ChunkSize]));
        chunk_used = 0;
    }
    std::memcpy(chunks.back().get() + chunk_used, &state, size);
    slot.chunk = static_cast<u32>(chunks.size() - 1);
    slot.offset = static_cast<u32>(chunk_used);
    slot.size = static_cast<u32>(size);
    chunk_used += size;
    live_bytes += size;
}

void PipelineRecords::NeutralStates::Repack() {
    // Erased and replaced keys leave holes; copy the live keys into new chunks once the holes
    // outweigh them (noted keys churn, saved keys mostly only grow).
    if (dead_bytes < 4 * ChunkSize || dead_bytes < live_bytes) {
        return;
    }
    std::vector<std::unique_ptr<u8[]>> old_chunks = std::move(chunks);
    chunks.clear();
    chunk_used = ChunkSize;
    live_bytes = 0;
    dead_bytes = 0;
    for (auto& [id, slot] : slots) {
        const size_t size = slot.size;
        if (chunk_used + size > ChunkSize) {
            chunks.push_back(std::unique_ptr<u8[]>(new u8[ChunkSize]));
            chunk_used = 0;
        }
        std::memcpy(chunks.back().get() + chunk_used, old_chunks[slot.chunk].get() + slot.offset,
                    size);
        slot.chunk = static_cast<u32>(chunks.size() - 1);
        slot.offset = static_cast<u32>(chunk_used);
        chunk_used += size;
        live_bytes += size;
    }
}

void PipelineRecords::ForEachPacked(const PackedList& list,
                                    const std::function<void(const PipelineRecord&)>& func) const {
    if (list.chunks.empty()) {
        return;
    }
    const auto begin = std::chrono::steady_clock::now();
    std::vector<PipelineRecord> buffer;
    for (const PackedChunk& chunk : list.chunks) {
        buffer.resize(chunk.count);
        const std::span<u8> out{reinterpret_cast<u8*>(buffer.data()),
                                buffer.size() * sizeof(PipelineRecord)};
        if (Common::Compression::DecompressDataZSTD(chunk.data, out) != out.size()) {
            LOG_ERROR(Render_Vulkan, "Pipeline records: a packed chunk of {} did not unpack",
                      chunk.count);
            continue;
        }
        for (const PipelineRecord& record : buffer) {
            func(record);
        }
    }
    ++packed_passes;
    packed_pass_us += static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                           std::chrono::steady_clock::now() - begin)
                                           .count());
}

size_t PipelineRecords::PrunePacked(PackedList& list,
                                    const std::function<bool(const PipelineRecord&)>& missing,
                                    bool ids_too) {
    const auto begin = std::chrono::steady_clock::now();
    size_t dropped{};
    std::vector<PipelineRecord> buffer;
    for (size_t index = 0;;) {
        // One chunk per lock hold, so a draw's Add or AliasOf waits for one chunk at most.
        std::scoped_lock lock{mutex};
        if (index >= list.chunks.size()) {
            if (index != 0) {
                ++packed_passes;
                packed_pass_us +=
                    static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                         std::chrono::steady_clock::now() - begin)
                                         .count());
            }
            return dropped;
        }
        const auto it = list.chunks.begin() + static_cast<std::ptrdiff_t>(index);
        buffer.resize(it->count);
        const std::span<u8> out{reinterpret_cast<u8*>(buffer.data()),
                                buffer.size() * sizeof(PipelineRecord)};
        if (Common::Compression::DecompressDataZSTD(it->data, out) != out.size()) {
            ++index;
            continue;
        }
        size_t full_path_gone{};
        const size_t gone = std::erase_if(buffer, [&](const PipelineRecord& record) {
            if (!missing(record)) {
                return false;
            }
            if (ids_too) {
                ids.erase(record.Id());
            }
            full_path_gone += record.full_path ? 1 : 0;
            return true;
        });
        if (gone == 0) {
            ++index;
            continue;
        }
        dropped += gone;
        list.count -= gone;
        list.full_path -= full_path_gone;
        list.bytes -= it->data.capacity();
        if (buffer.empty()) {
            list.chunks.erase(it);
            continue;
        }
        it->data = PackRecords(buffer.data(), buffer.size());
        it->count = static_cast<u32>(buffer.size());
        list.bytes += it->data.capacity();
        ++index;
    }
}

void PipelineRecords::PackVector(std::vector<PipelineRecord>& vec, size_t& cursor,
                                 PackedList& list) {
    for (;;) {
        // One chunk per lock hold, so a draw's Add waits for one chunk at most.
        std::scoped_lock lock{mutex};
        const size_t count = (std::min)(PackChunkRecords, vec.size() - cursor);
        if (count == 0) {
            std::vector<PipelineRecord> rest(vec.begin() + static_cast<std::ptrdiff_t>(cursor),
                                             vec.end());
            vec.swap(rest); // frees the old block
            cursor = 0;
            return;
        }
        PackedChunk chunk;
        chunk.count = static_cast<u32>(count);
        chunk.data = PackRecords(vec.data() + cursor, count);
        for (size_t index = cursor; index < cursor + count; ++index) {
            list.full_path += vec[index].full_path ? 1 : 0;
        }
        list.bytes += chunk.data.capacity();
        list.count += count;
        list.chunks.push_back(std::move(chunk));
        cursor += count;
    }
}

void PipelineRecords::PackIfDue() {
    const long seconds = PackSeconds();
    if (seconds < 0) {
        return;
    }
    u64 before{};
    {
        std::scoped_lock lock{mutex};
        if (!loaded || packed ||
            std::chrono::steady_clock::now() - loaded_at < std::chrono::seconds{seconds}) {
            return;
        }
        packed = true;
        before = entries.capacity() * sizeof(PipelineRecord);
    }
    const auto begin = std::chrono::steady_clock::now();
    PackVector(entries, entries_cursor, packed_entries);
    std::scoped_lock lock{mutex};
    const u64 vectors = entries.capacity() * sizeof(PipelineRecord);
    const u64 packed_bytes = packed_entries.bytes;
    const auto mib = [](u64 bytes) { return static_cast<double>(bytes) / 1048576.0; };
    LOG_INFO(Render_Vulkan,
             "Pipeline records packed: {} records, {:.1f} MiB of vectors -> "
             "{:.1f} MiB packed + {:.1f} MiB left unpacked, {:.1f} MiB returned, {} ms "
             "(DUFOLIUM_TEST_RECORDS_PACK_S)",
             packed_entries.count, mib(before), mib(packed_bytes),
             mib(vectors), mib(before > vectors + packed_bytes ? before - vectors - packed_bytes : 0),
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - begin)
                 .count());
}

} // namespace Vulkan
