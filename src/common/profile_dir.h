// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#include "common/common_types.h"

/// Where a game's tables live (what each table holds: translation_answers.h, pipeline_records.h,
/// the compute table in vk_pipeline_cache.cpp, the frame rate table).
///
/// Default: <data dir>/answers/<title id>/ with the names below as "legacy".
/// DUFOLIUM_HASHED_PROFILES=1: <data dir>/profiles/<id>/, where <id> is the first 16 hex digits of
/// SHA-256("dufolium-v1:" + title id + ":" + build id) (both upper-case hex; the build id's first
/// 20 bytes), so neither the folder nor anything in it names the title. The first time a game
/// starts this way, the files of its legacy folder are copied in under the new names (the legacy
/// folder is left as it is), so learned tables carry over.
namespace Common::Profiles {

enum class Table {
    Answers,   ///< legacy builtin.bin / answers.bin
    Pipelines, ///< legacy builtin-pipelines.bin / pipelines.bin
    Compute,   ///< legacy builtin-compute.bin / compute.bin
    Used,      ///< legacy graphics-used.bin (device only)
    FrameRate, ///< legacy builtin-frame_rate.txt / frame_rate.txt
};

/// Whether DUFOLIUM_HASHED_PROFILES=1.
[[nodiscard]] bool HashedEnabled();

/// The running application's main module build id; the loader sets it (core.cpp).
void SetBuildId(u64 title_id, std::span<const u8> build_id);

/// The folder id for a title and build: 16 lower-case hex digits.
[[nodiscard]] std::string Id(u64 title_id, std::span<const u8> build_id);

/// The folder holding the title's tables: the hashed one when on and the build id is known (its
/// legacy files migrated in once), else the legacy one.
[[nodiscard]] std::filesystem::path Dir(u64 title_id);

/// A table's file name in `dir` (a Dir() result): the shipped copy (`builtin`) or the device's own.
[[nodiscard]] std::string FileName(const std::filesystem::path& dir, Table table, bool builtin);

/// What logs and exports name the title by: the folder id when hashed, else the title id.
[[nodiscard]] std::string LogName(u64 title_id);

/// The shipped tables' folder for a title, version-agnostic: the first 16 hex digits (lower case)
/// of SHA-256("dufolium-v1:" + title id in upper-case hex). The APK ships them as
/// assets/tables/<key>/a.bin, p.bin, c.bin, f.txt (answers, pipelines, compute, frame rate); the
/// frontend copies them to <data dir>/tables/<key>/, and Dir() or PlaceShipped() places them as
/// the title's shipped tables (builtin-*) in its legacy folder.
[[nodiscard]] std::string ShippedKey(u64 title_id);

/// Which list of titles that listen to the microphone names the title, by its ShippedKey: 0 none,
/// 1 the list in the code, 2 the device's own list (<data dir>/mic-titles.txt, one key a line).
/// The frontend asks for the recording permission when such a title is launched.
[[nodiscard]] int MicList(u64 title_id);

/// Adds the title to the device's own list unless a list names it already. Called when a title
/// opens a capture stream while capture is off; nothing is asked while it runs.
void NoteMicTitle(u64 title_id);

/// Places the title's shipped tables (once per title and run). Dir() does it too; a reader of the
/// legacy folder that doesn't go through Dir() calls this first.
void PlaceShipped(u64 title_id);

/// SHA-256 of `data` (used for the folder id).
[[nodiscard]] std::array<u8, 32> Sha256(std::span<const u8> data);

} // namespace Common::Profiles
