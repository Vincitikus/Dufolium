// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <filesystem>
#include <vector>

#include "common/fs/fs_util.h"

namespace Common::FS {

enum class DufoliumPath {
    DufoliumDir,        // Where Dufolium stores its data.
    AmiiboDir,      // Where Amiibo backups are stored.
    CacheDir,       // Where cached filesystem data is stored.
    ConfigDir,      // Where config files are stored.
    CrashDumpsDir,  // Where crash dumps are stored.
    DumpDir,        // Where dumped data is stored.
    KeysDir,        // Where key files are stored.
    LoadDir,        // Where cheat/mod files are stored.
    LogDir,         // Where log files are stored.
    LosslessDir,    // Where the user-supplied Lossless Scaling library is stored.
    NANDDir,        // Where the emulated NAND is stored.
    PlayTimeDir,    // Where play time data is stored.
    PostPresetDir,
    PostShaderDir,  // Where user post-processing shaders are stored.
    SaveDir,        // Where save data is stored.
    ScreenshotsDir, // Where Dufolium screenshots are stored.
    SDMCDir,        // Where the emulated SDMC is stored.
    ShaderDir,      // Where shaders are stored.
    TASDir,         // Where TAS scripts are stored.
    IconsDir,       // Where Icons for Windows shortcuts are stored.
    StreamlineDir,  // Where the user-supplied NVIDIA Streamline loader is stored.
};

// migration/compat dirs
enum EmuPath {
    CitronDir,
    CitronConfigDir,
    CitronCacheDir,

    SudachiDir,
    SudachiConfigDir,
    SudachiCacheDir,

    YuzuDir,
    YuzuConfigDir,
    YuzuCacheDir,

    SuyuDir,
    SuyuConfigDir,
    SuyuCacheDir,

    // used exclusively for save data linking
    RyujinxDir,
};

/**
 * Validates a given path.
 *
 * A given path is valid if it meets these conditions:
 * - The path is not empty
 * - The path is not too long
 *
 * @param path Filesystem path
 *
 * @returns True if the path is valid, false otherwise.
 */
[[nodiscard]] bool ValidatePath(const std::filesystem::path& path);

/**
 * Concatenates two filesystem paths together.
 *
 * This is needed since the following occurs when using std::filesystem::path's operator/:
 * first: "/first/path"
 * second: "/second/path" (Note that the second path has a directory separator in the front)
 * first / second yields "/second/path" when the desired result is first/path/second/path
 *
 * @param first First filesystem path
 * @param second Second filesystem path
 *
 * @returns A concatenated filesystem path.
 */
[[nodiscard]] std::filesystem::path ConcatPath(const std::filesystem::path& first,
                                               const std::filesystem::path& second);

/**
 * Safe variant of ConcatPath that takes in a base path and an offset path from the given base path.
 *
 * If ConcatPath(base, offset) resolves to a path that is sandboxed within the base path,
 * this will return the concatenated path. Otherwise this will return the base path.
 *
 * @param base Base filesystem path
 * @param offset Offset filesystem path
 *
 * @returns A concatenated filesystem path if it is within the base path,
 *          returns the base path otherwise.
 */
[[nodiscard]] std::filesystem::path ConcatPathSafe(const std::filesystem::path& base,
                                                   const std::filesystem::path& offset);

/**
 * Checks whether a given path is sandboxed within a given base path.
 *
 * @param base Base filesystem path
 * @param path Filesystem path
 *
 * @returns True if the given path is sandboxed within the given base path, false otherwise.
 */
[[nodiscard]] bool IsPathSandboxed(const std::filesystem::path& base,
                                   const std::filesystem::path& path);

/**
 * Checks if a character is a directory separator (either a forward slash or backslash).
 *
 * @param character Character
 *
 * @returns True if the character is a directory separator, false otherwise.
 */
[[nodiscard]] bool IsDirSeparator(char character);

/**
 * Checks if a character is a directory separator (either a forward slash or backslash).
 *
 * @param character Character
 *
 * @returns True if the character is a directory separator, false otherwise.
 */
[[nodiscard]] bool IsDirSeparator(char8_t character);

/**
 * Removes any trailing directory separators if they exist in the given path.
 *
 * @param path Filesystem path
 *
 * @returns The filesystem path without any trailing directory separators.
 */
[[nodiscard]] std::filesystem::path RemoveTrailingSeparators(const std::filesystem::path& path);

/**
 * Sets the directory used for application storage. Used on Android where we do not know internal
 * storage until informed by the frontend.
 *
 * @param app_directory Directory to use for application storage.
 */
void SetAppDirectory(const std::string& app_directory);

/**
 * Gets the filesystem path associated with the DufoliumPath enum.
 *
 * @param dufolium_path DufoliumPath enum
 *
 * @returns The filesystem path associated with the DufoliumPath enum.
 */
[[nodiscard]] const std::filesystem::path& GetDufoliumPath(DufoliumPath dufolium_path);

/**
 * Gets the filesystem path associated with the LegacyPath enum.
 *
 * @param legacy_path LegacyPath enum
 *
 * @returns The filesystem path associated with the LegacyPath enum.
 */
[[nodiscard]] const std::filesystem::path& GetLegacyPath(EmuPath legacy_path);

/**
 * Gets the filesystem path associated with the DufoliumPath enum as a UTF-8 encoded std::string.
 *
 * @param dufolium_path DufoliumPath enum
 *
 * @returns The filesystem path associated with the DufoliumPath enum as a UTF-8 encoded std::string.
 */
[[nodiscard]] std::string GetDufoliumPathString(DufoliumPath dufolium_path);

/**
 * Gets the filesystem path associated with the LegacyPath enum as a UTF-8 encoded std::string.
 *
 * @param legacy_path LegacyPath enum
 *
 * @returns The filesystem path associated with the LegacyPath enum as a UTF-8 encoded std::string.
 */
[[nodiscard]] std::string GetLegacyPathString(EmuPath legacy_path);

/**
 * Sets a new filesystem path associated with the DufoliumPath enum.
 * If the filesystem object at new_path is not a directory, this function will not do anything.
 *
 * @param dufolium_path DufoliumPath enum
 * @param new_path New filesystem path
 */
void SetDufoliumPath(DufoliumPath dufolium_path, const std::filesystem::path& new_path);

/**
 * Creates all necessary Dufolium paths in the filesystem.
 */
void CreateDufoliumPaths();

/**
 * Gets the path of the directory specified by the #HOME environment variable.
 * If $HOME is not defined, it will attempt to query the user database in passwd instead.
 *
 * @returns The path of the current user's home directory.
 */
[[nodiscard]] std::filesystem::path GetHomeDirectory();

/**
 * Gets the relevant paths for Dufolium to store its data based on the given XDG environment variable.
 * See https://specifications.freedesktop.org/basedir-spec/basedir-spec-latest.html
 * Defaults to $HOME/.local/share for main application data,
 * $HOME/.cache for cached data, and $HOME/.config for configuration files.
 *
 * @param env_name XDG environment variable name
 *
 * @returns The path where Dufolium should store its data.
 */
[[nodiscard]] std::filesystem::path GetDataDirectory(const std::string& env_name);

// vvvvvvvvvv Deprecated vvvvvvvvvv //

// Removes the final '/' or '\' if one exists
[[nodiscard]] std::string_view RemoveTrailingSlash(std::string_view path);

enum class DirectorySeparator {
    ForwardSlash,
    BackwardSlash,
    PlatformDefault,
};

// Splits the path on '/' or '\' and put the components into a vector
// i.e. "D:\Games\Saves\save.bin" becomes {"D:", "Games", "Saves", "save.bin" }
[[nodiscard]] std::vector<std::string_view> SplitPathComponents(std::string_view filename);

// Splits the path on '/' or '\' and put the components into a vector
// i.e. "D:\Games\Saves\save.bin" becomes {"D:", "Games", "Saves", "save.bin" }
[[nodiscard]] std::vector<std::string> SplitPathComponentsCopy(std::string_view filename);

// Normalizes directory separators, removes duplicate and non-root trailing separators, and resolves
// '.' and '..' components without traversing above the path root. Windows drive and UNC roots are
// preserved.
[[nodiscard]] std::string SanitizePath(
    std::string_view path,
    DirectorySeparator directory_separator = DirectorySeparator::ForwardSlash);

// Gets all of the text up to the last '/' or '\' in the path.
[[nodiscard]] std::string GetParentPath(std::string_view path);

// Gets all of the text after the first '/' or '\' in the path.
[[nodiscard]] std::string_view GetPathWithoutTop(std::string_view path);

// Gets the filename of the path
[[nodiscard]] inline std::string_view GetFilename(const std::string_view path) noexcept {
    if (auto const name_index = path.find_last_of("\\/"); name_index != std::string_view::npos)
        return path.substr(name_index + 1);
    return {};
}

// Gets the extension of the filename
[[nodiscard]] inline std::string_view GetExtensionFromFilename(const std::string_view name) noexcept {
    if (auto const index = name.rfind('.'); index != std::string_view::npos)
        return name.substr(index + 1);
    return {};
}

} // namespace Common::FS
