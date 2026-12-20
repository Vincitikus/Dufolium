// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// dufolium-table-merge: merges the learned tables of several installs into one pair of files.
//
//   dufolium-table-merge --answers SHIPPED --answers DEVICE1 [--answers DEVICE2 ...]
//                        --pipelines SHIPPED --pipelines DEVICE1 [--pipelines DEVICE2 ...]
//                        --out-answers FILE --out-pipelines FILE
//
// It has no table format of its own. Each step puts the files where the app looks for a game's
// tables (the result so far as the shipped file, the next input as the device file) and runs the
// app's own classes: PipelineRecords::Load, TranslationAnswers::Pin / Load / Save and
// PipelineRecords::Prune, in the order FileStages::Start runs them. PinAll and MissesVariant below
// repeat FileStages::Start and FileStages::MissesVariant (vk_file_stages.cpp); keep them the same.
//
// Neutral records only, as the app loads them: a record of any other stamp is left out by the
// load (counted in its line). Nothing is derived to a device and nothing is re-keyed: the tool
// never calls PipelineRecords::SetNeutral, so dedupe and fold compare the saved neutral bytes and
// two records that differ only in what one GPU sets dynamically both stay. There are no stamp,
// driver or feature options.
//
// Before it writes anything it checks, record by record from each input loaded alone:
//   - every record of the first (shipped) input is in the output unchanged (same Id, stage code,
//     layout and stamp; the file's bytes can still move, aliases are written sorted);
//   - every record of the other inputs is in the output, folded into one there by the app's own
//     rule (a kept record with the same hashes, state and stage code), or pruned for an answers
//     variant the merged answers lack (counted);
//   - the output reads back as written, every record neutral.
// Any other case fails and nothing is written.

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/profile_dir.h"
#include "video_core/renderer_vulkan/pipeline_records.h"
#include "video_core/renderer_vulkan/translation_answers.h"

namespace {

namespace fs = std::filesystem;
using Common::Profiles::FileName;
using Common::Profiles::Table;
using Vulkan::PipelineRecord;
using Vulkan::PipelineRecords;
using Vulkan::TranslationAnswers;

void Say(const std::string& text) {
    std::fputs(text.c_str(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

[[noreturn]] void Fail(const std::string& text) {
    std::fputs(("dufolium-table-merge: " + text + "\n").c_str(), stderr);
    std::exit(1);
}

std::vector<u8> ReadFile(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        Fail(fmt::format("cannot read {}", path.string()));
    }
    std::vector<u8> bytes(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in) {
        Fail(fmt::format("cannot read {}", path.string()));
    }
    return bytes;
}

void WriteFile(const fs::path& path, const std::vector<u8>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out) {
        Fail(fmt::format("cannot write {}", path.string()));
    }
}

/// A fresh folder for one load, as a game's table folder (legacy names).
fs::path StepDir(const fs::path& work, const char* what, size_t index) {
    const fs::path dir = work / fmt::format("{}{}", what, index);
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    if (ec) {
        Fail(fmt::format("cannot create {}", dir.string()));
    }
    return dir;
}

/// As FileStages::Start: the variants the recorded pipelines use are never evicted.
void PinAll(TranslationAnswers& answers, const std::vector<PipelineRecord>& records) {
    for (const PipelineRecord& record : records) {
        if (record.full_path) {
            for (size_t slot = 0; slot < record.full_keys.size(); ++slot) {
                const size_t set = TranslationAnswers::FullPathSet(
                    static_cast<Shader::Stage>(record.full_stages[slot]));
                if (record.full_keys[slot] != 0 && set != 0) {
                    answers.Pin(set, record.full_keys[slot], record.full_variants[slot]);
                }
            }
            continue;
        }
        for (size_t set = 0; set < 2; ++set) {
            if (record.native_keys[set] != 0) {
                answers.Pin(set, record.native_keys[set], record.variants[set]);
            }
        }
    }
}

/// As FileStages::MissesVariant: a record naming a variant the answers lack is never built.
bool MissesVariant(const TranslationAnswers& answers, const PipelineRecord& record) {
    if (record.full_path) {
        for (size_t slot = 0; slot < record.full_keys.size(); ++slot) {
            if (record.full_keys[slot] == 0) {
                continue;
            }
            const size_t set = TranslationAnswers::FullPathSet(
                static_cast<Shader::Stage>(record.full_stages[slot]));
            if (set == 0 ||
                !answers.HasVariant(set, record.full_keys[slot], record.full_variants[slot])) {
                return true;
            }
        }
        return false;
    }
    for (size_t set = 0; set < 2; ++set) {
        if (record.native_keys[set] != 0 &&
            !answers.HasVariant(set, record.native_keys[set], record.variants[set])) {
            return true;
        }
    }
    return false;
}


struct Options {
    std::vector<fs::path> answers;
    std::vector<fs::path> pipelines;
    fs::path out_answers;
    fs::path out_pipelines;
};

Options Parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string name = argv[index];
        if (index + 1 >= argc) {
            Fail(fmt::format("{} needs a value", name));
        }
        const char* const value = argv[++index];
        if (name == "--answers") {
            options.answers.emplace_back(value);
        } else if (name == "--pipelines") {
            options.pipelines.emplace_back(value);
        } else if (name == "--out-answers") {
            options.out_answers = value;
        } else if (name == "--out-pipelines") {
            options.out_pipelines = value;
        } else {
            Fail(fmt::format("unknown option {} (stamp, driver and neutral options were removed: "
                             "the tool merges neutral records as saved)",
                             name));
        }
    }
    if (options.answers.empty() || options.pipelines.empty() || options.out_answers.empty() ||
        options.out_pipelines.empty()) {
        Fail("usage: --answers FILE... --pipelines FILE... --out-answers FILE "
             "--out-pipelines FILE (the first of each kind is the shipped file)");
    }
    return options;
}

/// `path` loaded alone as a device list, as the app would load it (neutral records only).
std::vector<PipelineRecord> LoadAlone(const fs::path& work, const fs::path& path, size_t index) {
    const fs::path dir = StepDir(work, "alone", index);
    WriteFile(dir / FileName(dir, Table::Pipelines, false), ReadFile(path));
    PipelineRecords records;
    records.Load(dir, PipelineRecords::NeutralStamp);
    return records.Entries();
}

/// The saved bytes of a record that Id leaves out.
bool SameExtras(const PipelineRecord& a, const PipelineRecord& b) {
    return a.standalone_hashes == b.standalone_hashes && a.layout_hash == b.layout_hash &&
           a.key_features == b.key_features;
}

/// Same hashes, state and stage code: the load's fold (PipelineRecords::IndexOrFold).
u64 FoldKey(const PipelineRecord& record) {
    return PipelineRecord::PipelineKey(record.unique_hashes, record.state) ^
           (record.standalone_hashes[0] * 0x9E37'79B9'7F4A'7C15ULL) ^
           (record.standalone_hashes[1] * 0xC2B2'AE3D'27D4'EB4FULL);
}

/// A stage as the load keys its canonical variant (PipelineRecords::IndexOrFold's StageCodeKey):
/// set, native key and stage code, with the variant.
u64 StageVariantKey(size_t set, u64 native_key, u64 code, u64 variant) {
    u64 key = native_key * 0xC2B2'AE3D'27D4'EB4FULL;
    for (const u64 value : {code, static_cast<u64>(set + 1), variant}) {
        key ^= value + 0x9E37'79B9'7F4A'7C15ULL + (key << 6) + (key >> 2);
    }
    return key;
}

/// How `record` relates to `kept` under the load's fold (PipelineRecords::IndexOrFold).
enum class Fold {
    No,       ///< not the same fold key: not folded into `kept`
    Built,    ///< folded; each other stage variant aliases to one a kept record builds
    Unbuilt,  ///< folded by the app's own rule, but an alias (or a missing one) leads to a
              ///< variant no kept record builds: the load set it canonical from a record it
              ///< then folded too (checkpoints/table-merge-tool-check-1220-1150.md)
};

/// The app folds a record when a kept one has its fold key: same hashes, state and stage code
/// (IndexOrFold; the native keys and variants are not in it). That is the rule checked here; the
/// aliases only say whether the folded record's stages lead to a stage a kept record builds.
Fold FoldedInto(const PipelineRecords& out, const std::unordered_set<u64>& kept_stages,
                const PipelineRecord& record, const PipelineRecord& kept) {
    if (record.full_path || kept.full_path || record.unique_hashes != kept.unique_hashes ||
        PipelineRecord::PipelineKey(record.unique_hashes, record.state) !=
            PipelineRecord::PipelineKey(kept.unique_hashes, kept.state) ||
        record.standalone_hashes != kept.standalone_hashes) {
        return Fold::No;
    }
    for (size_t set = 0; set < 2; ++set) {
        const u64 native_key = record.native_keys[set];
        if (native_key == 0 ||
            (native_key == kept.native_keys[set] && record.variants[set] == kept.variants[set])) {
            continue;
        }
        const u64 code = record.standalone_hashes[set];
        const auto canonical = out.AliasOf(set, native_key, record.variants[set]);
        const u64 target = canonical ? *canonical : record.variants[set];
        if (!kept_stages.contains(StageVariantKey(set, native_key, code, target))) {
            return Fold::Unbuilt;
        }
    }
    return Fold::Built;
}

} // Anonymous namespace

int main(int argc, char** argv) {
    const Options options = Parse(argc, argv);
    // The app's own load lines (files ignored and why, drops by cause) go to the console.
    Common::Log::Initialize();
    Common::Log::SetColorConsoleBackendEnabled(true);
    Common::Log::Start();

    std::error_code ec;
    const fs::path work =
        fs::temp_directory_path() /
        fmt::format("dufolium-table-merge-{:08x}", std::random_device{}());
    fs::remove_all(work, ec);
    fs::create_directories(work, ec);
    if (ec) {
        Fail(fmt::format("cannot create {}", work.string()));
    }
    Say("neutral records merged as saved: nothing derived to a device, nothing re-keyed");

    // Pipeline records: the union so far as the shipped list, the next input as the device list.
    std::unique_ptr<PipelineRecords> records;
    std::vector<u8> records_bytes;
    size_t records_before{};
    for (size_t index = 0; index < options.pipelines.size(); ++index) {
        const fs::path dir = StepDir(work, "p", index);
        if (index != 0) {
            WriteFile(dir / FileName(dir, Table::Pipelines, true), records_bytes);
        }
        WriteFile(dir / FileName(dir, Table::Pipelines, false), ReadFile(options.pipelines[index]));
        records = std::make_unique<PipelineRecords>();
        records->Load(dir, PipelineRecords::NeutralStamp);
        const size_t now = records->Entries().size();
        Say(fmt::format("pipelines after input {} ({}): {} records ({:+} against the step before)",
                        index, options.pipelines[index].string(), now,
                        static_cast<long long>(now) - static_cast<long long>(records_before)));
        Say("  " + records->Summary());
        records_before = now;
        records_bytes = records->Bytes();
    }
    const std::vector<PipelineRecord> pins = records->Entries();

    // Answers, the same way; the variants the merged pipelines use are pinned first.
    std::unique_ptr<TranslationAnswers> answers;
    std::vector<u8> answers_bytes;
    for (size_t index = 0; index < options.answers.size(); ++index) {
        const fs::path dir = StepDir(work, "a", index);
        if (index != 0) {
            WriteFile(dir / FileName(dir, Table::Answers, true), answers_bytes);
        }
        WriteFile(dir / FileName(dir, Table::Answers, false), ReadFile(options.answers[index]));
        answers = std::make_unique<TranslationAnswers>();
        PinAll(*answers, pins);
        answers->Load(dir, "table merge");
        answers->Save(true);
        Say(fmt::format("answers after input {} ({}):", index, options.answers[index].string()));
        Say("  " + answers->Summary());
        answers_bytes = ReadFile(dir / FileName(dir, Table::Answers, false));
    }

    // As the app after its load: records naming a variant the answers lack go.
    std::unordered_set<u64> pruned_ids;
    const size_t pruned = records->Prune([&](const PipelineRecord& record) {
        if (!MissesVariant(*answers, record)) {
            return false;
        }
        pruned_ids.insert(record.Id());
        return true;
    });
    records_bytes = records->Bytes();
    Say(fmt::format("pipelines pruned for a variant the merged answers lack: {}; {} records left",
                    pruned, records->Entries().size()));

    // Nothing lost: every input record, loaded alone, is in the output, folded there, or pruned.
    {
        const std::vector<PipelineRecord> merged = records->Entries();
        std::unordered_map<u64, size_t> by_id;
        std::unordered_multimap<u64, size_t> by_fold;
        std::unordered_set<u64> kept_stages;
        for (size_t at = 0; at < merged.size(); ++at) {
            const PipelineRecord& kept = merged[at];
            by_id.emplace(kept.Id(), at);
            by_fold.emplace(FoldKey(kept), at);
            for (size_t set = 0; set < 2 && !kept.full_path; ++set) {
                if (kept.native_keys[set] != 0) {
                    kept_stages.insert(StageVariantKey(set, kept.native_keys[set],
                                                       kept.standalone_hashes[set],
                                                       kept.variants[set]));
                }
            }
        }
        size_t failures{};
        for (size_t index = 0; index < options.pipelines.size(); ++index) {
            size_t same{};
            size_t duplicate_ids{};
            size_t folded{};
            size_t folded_unbuilt{};
            size_t pruned_here{};
            size_t changed{};
            size_t lost{};
            for (const PipelineRecord& record :
                 LoadAlone(work, options.pipelines[index], index)) {
                const u64 id = record.Id();
                if (const auto it = by_id.find(id); it != by_id.end()) {
                    if (SameExtras(record, merged[it->second])) {
                        ++same;
                    } else if (index == 0) {
                        ++changed;
                    } else {
                        ++duplicate_ids; // same Id, other stage code: the first loaded is kept
                    }
                    continue;
                }
                if (pruned_ids.contains(id)) {
                    ++pruned_here;
                    if (index == 0) {
                        ++changed;
                    }
                    continue;
                }
                Fold fold = Fold::No;
                const auto [first, last] = by_fold.equal_range(FoldKey(record));
                for (auto it = first; it != last && fold != Fold::Built; ++it) {
                    const Fold here = FoldedInto(*records, kept_stages, record, merged[it->second]);
                    fold = here == Fold::No ? fold : here;
                }
                if (fold != Fold::No) {
                    ++folded;
                    folded_unbuilt += fold == Fold::Unbuilt ? 1 : 0;
                    if (index == 0) {
                        ++changed;
                    }
                    continue;
                }
                ++lost;
                if (lost <= 64) {
                    // What a fold would need, so a lost line says which part is missing.
                    const auto alias0 =
                        records->AliasOf(0, record.native_keys[0], record.variants[0]);
                    const auto alias1 =
                        records->AliasOf(1, record.native_keys[1], record.variants[1]);
                    size_t same_hashes{};
                    for (const PipelineRecord& kept : merged) {
                        same_hashes += kept.unique_hashes == record.unique_hashes ? 1 : 0;
                    }
                    Say(fmt::format("  lost from input {}: id {:016x}, native keys {:016x} "
                                    "{:016x}, variants {:016x} {:016x}, code {:016x} {:016x}; "
                                    "fold-key matches {}, kept with the same hashes {}, alias "
                                    "{} {}",
                                    index, id, record.native_keys[0], record.native_keys[1],
                                    record.variants[0], record.variants[1],
                                    record.standalone_hashes[0], record.standalone_hashes[1],
                                    std::distance(first, last), same_hashes,
                                    alias0 ? fmt::format("{:016x}", *alias0) : "none",
                                    alias1 ? fmt::format("{:016x}", *alias1) : "none"));
                }
            }
            Say(fmt::format("check input {}: {} records unchanged, {} duplicate Id (first "
                            "kept), {} folded into a kept record ({} of them to a stage variant "
                            "no kept record builds, as the app's own load folds them), {} "
                            "pruned, {} changed (first input only), {} lost",
                            index, same, duplicate_ids, folded, folded_unbuilt, pruned_here,
                            changed, lost));
            failures += lost + (index == 0 ? changed : 0);
        }
        if (failures != 0) {
            Fail(fmt::format("{} input records lost, or shipped records changed; nothing written",
                             failures));
        }
    }

    // The outputs loaded back alone, as an install with only them would.
    {
        const fs::path dir = StepDir(work, "check", 0);
        WriteFile(dir / FileName(dir, Table::Pipelines, true), records_bytes);
        WriteFile(dir / FileName(dir, Table::Answers, true), answers_bytes);
        PipelineRecords check_records;
        check_records.Load(dir, PipelineRecords::NeutralStamp);
        TranslationAnswers check_answers;
        PinAll(check_answers, check_records.Entries());
        check_answers.Load(dir, "table merge check");
        const size_t check_pruned = check_records.Prune(
            [&](const PipelineRecord& record) { return MissesVariant(check_answers, record); });
        const auto loaded_records = check_records.Entries();
        const size_t loaded = loaded_records.size();
        const size_t neutral = static_cast<size_t>(
            std::ranges::count(loaded_records, PipelineRecords::NeutralStamp,
                               &PipelineRecord::key_features));
        Say(fmt::format("check: the outputs load back as {} records ({} neutral, {} pruned) and:",
                        loaded, neutral, check_pruned));
        Say("  " + check_answers.Summary());
        if (loaded != records->Entries().size() || neutral != loaded || check_pruned != 0) {
            Fail("the outputs did not load back as written; nothing written");
        }
    }

    WriteFile(options.out_answers, answers_bytes);
    WriteFile(options.out_pipelines, records_bytes);
    Say(fmt::format("wrote {} ({} bytes) and {} ({} bytes)", options.out_answers.string(),
                    answers_bytes.size(), options.out_pipelines.string(), records_bytes.size()));
    Common::Log::Stop();
    fs::remove_all(work, ec);
    return 0;
}
