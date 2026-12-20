// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <unordered_set>

#include "common/common_types.h"
#include "common/settings_enums.h"

namespace Core {
class System;
}

namespace VideoCommon::ShaderWarm {

/// Where the shader precache file of a title lives: next to its pipeline cache
/// (<shader dir>/<title id>/warm-compute.bin). It holds the compute programs found in the game
/// files, in pipeline cache format with no recorded reads.
std::filesystem::path ComputeWarmPath(u64 title_id);

/// "Already precached" marker of a precache file (same folder, extension .done), written by the
/// emulator after the precache ran to the end. A matching marker skips the precache at boot.
std::filesystem::path WarmMarkerPath(const std::filesystem::path& warm_file);

/// Entry count of a precache file, written by the builder next to it (extension .count): the
/// entry count and the file's size. The file format has no count, so the loading screen shows
/// exact progress only with this.
std::filesystem::path WarmCountPath(const std::filesystem::path& warm_file);

/// The entry count recorded for `warm_file`, or 0 when there is none or it was written for a
/// file of another size.
u64 ReadWarmCount(const std::filesystem::path& warm_file);

/// What a marker records: the precache file's size and last-write time, its entry count, the GPU
/// driver version and device ID and the pipeline cache version.
struct WarmStamp {
    u64 size{};
    s64 write_time{};
    u64 entries{};
    u32 driver{};
    u32 device_id{};
    u32 cache_version{};
    u64 cache_token{}; ///< DriverCacheToken, mixed with what else the build used (shipped tables)

    /// True when `other` was written for the same file, driver, device and cache version (the
    /// entry count is informative).
    [[nodiscard]] bool Matches(const WarmStamp& other) const noexcept {
        return size == other.size && write_time == other.write_time && driver == other.driver &&
               device_id == other.device_id && cache_version == other.cache_version &&
               cache_token == other.cache_token;
    }
};

/// The stamp of `warm_file` as it is now, empty when its size or time cannot be read.
std::optional<WarmStamp> CurrentWarmStamp(const std::filesystem::path& warm_file, u64 entries,
                                          u32 driver, u32 device_id, u32 cache_version,
                                          u64 cache_token);

/// A random token kept in the title's shader folder and in Mesa's disk cache folder (when
/// MESA_SHADER_CACHE_DIR is set), the same in both. When either copy is gone or they differ (a
/// cleared app cache, a wiped or moved Mesa cache), a new token starts, so precache markers keyed
/// to it no longer match and the precache runs again instead of trusting builds the driver no
/// longer has. Read once per title per run. DUFOLIUM_WARM_MARKER_DRIVER_ONLY=1 returns 0 (markers
/// keyed to the driver only, as before).
u64 DriverCacheToken(u64 title_id);

/// The marker of `warm_file`, empty when there is none or it cannot be read.
std::optional<WarmStamp> ReadWarmMarker(const std::filesystem::path& warm_file);

/// Writes the marker of `warm_file`. Returns false when it cannot be written.
bool WriteWarmMarker(const std::filesystem::path& warm_file, const WarmStamp& stamp);

/// True when the title's precache has never finished: no precache file yet, or no marker next
/// to it. A marker that no longer matches (new driver) is not seen here: the emulator checks that
/// at boot.
bool WarmPending(u64 title_id);

/// Whether this boot precaches before the game starts: Always, or Ask when the frontend asked and
/// the user agreed (`asked`). Off never does.
[[nodiscard]] constexpr bool PrecacheBeforeStart(Settings::PrecacheShaders mode, bool asked) {
    return mode == Settings::PrecacheShaders::Always ||
           (mode == Settings::PrecacheShaders::Ask && asked);
}

/// The launch's answer to "precache shaders before the game starts" (precache_shaders = Ask):
/// set by the frontend before booting, taken (and cleared) by the renderer when it loads. Setting
/// it also clears an earlier skip request.
void RequestWarmBeforeStart(bool before_start);
bool TakeWarmBeforeStart();

/// Skip button of the loading screen: the running precache stops after its current builds and the
/// game starts. Taken (and cleared) by the renderer.
void RequestSkipWarm();
bool TakeSkipWarm();

/// The GPU driver, device and pipeline cache version pipelines were precached for.
struct DriverStamp {
    u32 driver{};
    u32 device_id{};
    u32 cache_version{};
    u64 cache_token{}; ///< DriverCacheToken: the driver's on-disk cache those builds went to

    bool operator==(const DriverStamp&) const = default;
};

/// The title's list of cached graphics pipelines an earlier precache built
/// (<shader dir>/<title id>/precache-graphics.bin).
std::filesystem::path PrecachedPipelinesPath(u64 title_id);

/// The game files' vertex and fragment programs the warm file's walk writes when
/// DUFOLIUM_GRAPHICS_PRECACHE is set, and the ones built as stage libraries (DUF-099).
std::filesystem::path GraphicsStagesPath(u64 title_id);

/// Size of a program's constant words the graphics stage file keeps after its instructions
/// (DUFOLIUM_FILE_CBUF1): the bytes that end the code in the game files, read as constant bank 1.
constexpr size_t FileConstantsSize = 256;

/// DUFOLIUM_FILE_CBUF1 (on by default, =0 off): the graphics stage file keeps each program's constant
/// words, and the stage builds read constant bank 1 from them when the answers lack a value.
[[nodiscard]] bool FileConstantsRequested();
std::filesystem::path GraphicsStagesBuiltPath(u64 title_id);

/// The pipeline key hashes in `file`, empty when there is none or it was written for another
/// driver, device or cache version.
std::unordered_set<u64> ReadPrecachedPipelines(const std::filesystem::path& file,
                                               const DriverStamp& stamp);

/// Writes `hashes` for `stamp` to `file`. Returns false when it cannot be written.
bool WritePrecachedPipelines(const std::filesystem::path& file, const DriverStamp& stamp,
                             const std::unordered_set<u64>& hashes);

/// True when `file` opens and starts with the warm-file header for WarmCacheVersion.
bool WarmFileCurrent(const std::filesystem::path& file);

/// Removes the title's precache file, its marker and count, the list of precached graphics
/// pipelines and a leftover temporary file (rebuild or delete from the UI). Returns false when a file exists but cannot be removed, with
/// the reason in `error` when given.
bool DeleteWarmFiles(u64 title_id, std::string* error = nullptr);

struct Progress {
    std::string stage;   ///< "Reading game files", "Extracting shaders", "Converting", "Writing"
    size_t done{};       ///< Items done in this stage
    size_t total{};      ///< Items in this stage, 0 when unknown
};

struct Result {
    bool ok{};
    std::string error;           ///< Empty when ok
    size_t archives{};           ///< Shader archives found in the game files
    size_t compute_programs{};   ///< Entries written to the precache file
    size_t skipped{};            ///< Programs that failed to extract or convert
};

/// Builds the precache file for the game at `game_path` (any format the loader opens, Switch 2
/// .nup first), from the user's own copy and keys, with no external tools. Runs on the calling
/// thread; `progress` is called from it; stops early when `stop` is requested.
Result BuildWarmFiles(Core::System& system, const std::filesystem::path& game_path, u64 title_id,
                      const std::function<void(const Progress&)>& progress,
                      std::stop_token stop);

/// Overrides for BuildWarmFilesWith (tests and tools).
struct BuildOptions {
    /// Folder for warm-compute.bin; empty: <shader dir>/<title id>.
    std::filesystem::path output_dir;
    /// Conversion threads, 0: a quarter of the CPU threads, 2 to 6.
    size_t threads{};
};

/// BuildWarmFiles with an explicit output folder.
Result BuildWarmFilesWith(Core::System& system, const std::filesystem::path& game_path,
                          u64 title_id, const BuildOptions& options,
                          const std::function<void(const Progress&)>& progress,
                          std::stop_token stop);

/// Reads shader archives and searches compute records for sequences in
/// `DUFOLIUM_PRECACHE_FIND` format (`hex,hex;hex,hex,...`), logging matches and a summary.
void SearchWarmSequences(Core::System& system, const std::filesystem::path& game_path,
                         u64 title_id, std::string_view sequences, std::stop_token stop);

} // namespace VideoCommon::ShaderWarm
