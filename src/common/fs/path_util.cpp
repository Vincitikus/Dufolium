// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cctype>
#include <iostream>
#include <sstream>
#include "common/container/unordered_map.h"

#include "common/assert.h"
#include "common/fs/fs.h"
#include "common/fs/fs_android.h"
#include "common/fs/fs_paths.h"
#include "common/fs/path_util.h"
#include "common/logging.h"

#include <cstdlib>     // Used in Get(Home/Data)Directory()
#include <pwd.h>       // Used in GetHomeDirectory()
#include <sys/types.h> // Used in GetHomeDirectory()
#include <unistd.h>    // Used in GetDataDirectory()

#ifndef MAX_PATH
// This is the maximum number of UTF-8 code units permissible in all other OSes' file paths
#define MAX_PATH 1024
#endif

namespace Common::FS {

namespace fs = std::filesystem;

/**
 * The PathManagerImpl is a singleton allowing to manage the mapping of
 * DufoliumPath enums to real filesystem paths.
 * This class provides 2 functions: GetDufoliumPathImpl and SetDufoliumPathImpl.
 * These are used by GetDufoliumPath and SetDufoliumPath respectively to get or modify
 * the path mapped by the DufoliumPath enum.
 */
class PathManagerImpl {
public:
    static PathManagerImpl& GetInstance() {
        static PathManagerImpl path_manager_impl;

        return path_manager_impl;
    }

    PathManagerImpl(const PathManagerImpl&) = delete;
    PathManagerImpl& operator=(const PathManagerImpl&) = delete;

    PathManagerImpl(PathManagerImpl&&) = delete;
    PathManagerImpl& operator=(PathManagerImpl&&) = delete;

    [[nodiscard]] const fs::path& GetDufoliumPathImpl(DufoliumPath dufolium_path) {
        return dufolium_paths.at(dufolium_path);
    }

    [[nodiscard]] const fs::path& GetLegacyPathImpl(EmuPath legacy_path) {
        return legacy_paths.at(legacy_path);
    }

    void CreateDufoliumPaths() {
        std::for_each(dufolium_paths.begin(), dufolium_paths.end(), [](auto &path) {
            void(FS::CreateDirs(path.second));
        });
    }

    void SetDufoliumPathImpl(DufoliumPath dufolium_path, const fs::path& new_path) {
        dufolium_paths.insert_or_assign(dufolium_path, new_path);
    }

    void SetLegacyPathImpl(EmuPath legacy_path, const fs::path& new_path) {
        legacy_paths.insert_or_assign(legacy_path, new_path);
    }

    /// In non-android devices, the current directory will first search for "user"
    /// if such directory (and it must be a directory) is found, that takes priority
    /// over the global configuration directory (in other words, portable directories
    /// take priority over the global ones, always)
    /// On Android, the behaviour is to look for the current directory only.
    void Reinitialize(fs::path dufolium_path = {}) {
        fs::path dufolium_path_cache;
        fs::path dufolium_path_config;
        ASSERT(!dufolium_path.empty());
        dufolium_path_cache = dufolium_path / CACHE_DIR;
        dufolium_path_config = dufolium_path / CONFIG_DIR;
        // data
        GenerateDufoliumPath(DufoliumPath::DufoliumDir, dufolium_path);
        GenerateDufoliumPath(DufoliumPath::AmiiboDir, dufolium_path / AMIIBO_DIR);
        GenerateDufoliumPath(DufoliumPath::CrashDumpsDir, dufolium_path / CRASH_DUMPS_DIR);
        GenerateDufoliumPath(DufoliumPath::DumpDir, dufolium_path / DUMP_DIR);
        GenerateDufoliumPath(DufoliumPath::KeysDir, dufolium_path / KEYS_DIR);
        GenerateDufoliumPath(DufoliumPath::LoadDir, dufolium_path / LOAD_DIR);
        GenerateDufoliumPath(DufoliumPath::LogDir, dufolium_path / LOG_DIR);
        GenerateDufoliumPath(DufoliumPath::LosslessDir, dufolium_path / LOSSLESS_DIR);
        GenerateDufoliumPath(DufoliumPath::NANDDir, dufolium_path / NAND_DIR);
        GenerateDufoliumPath(DufoliumPath::PlayTimeDir, dufolium_path / PLAY_TIME_DIR);
        GenerateDufoliumPath(DufoliumPath::PostPresetDir, dufolium_path / POST_PRESET_DIR);
        GenerateDufoliumPath(DufoliumPath::PostShaderDir, dufolium_path / POST_SHADER_DIR);
        GenerateDufoliumPath(DufoliumPath::SaveDir, dufolium_path / NAND_DIR);
        GenerateDufoliumPath(DufoliumPath::ScreenshotsDir, dufolium_path / SCREENSHOTS_DIR);
        GenerateDufoliumPath(DufoliumPath::SDMCDir, dufolium_path / SDMC_DIR);
        GenerateDufoliumPath(DufoliumPath::TASDir, dufolium_path / TAS_DIR);
        GenerateDufoliumPath(DufoliumPath::IconsDir, dufolium_path / ICONS_DIR);
        GenerateDufoliumPath(DufoliumPath::StreamlineDir, dufolium_path / STREAMLINE_DIR);
        // config
        GenerateDufoliumPath(DufoliumPath::ConfigDir, dufolium_path_config);
        // cache
        GenerateDufoliumPath(DufoliumPath::CacheDir, dufolium_path_cache);
        GenerateDufoliumPath(DufoliumPath::ShaderDir, dufolium_path_cache / SHADER_DIR);
        // In Ryujinx's infinite wisdom, it places EVERYTHING in the config directory on UNIX
        // This is incredibly stupid and violates a million XDG standards, but whatever
        GenerateLegacyPath(EmuPath::RyujinxDir, GetDataDirectory("XDG_CONFIG_HOME") / RYUJINX_DIR);

    }

private:
    PathManagerImpl() {
        Reinitialize();
    }

    ~PathManagerImpl() = default;

    void GenerateDufoliumPath(DufoliumPath dufolium_path, const fs::path& new_path) {
        // Defer path creation
        SetDufoliumPathImpl(dufolium_path, new_path);
    }

    void GenerateLegacyPath(EmuPath legacy_path, const fs::path& new_path) {
        SetLegacyPathImpl(legacy_path, new_path);
    }

    ::Common::unordered_map<DufoliumPath, fs::path> dufolium_paths;
    ::Common::unordered_map<EmuPath, fs::path> legacy_paths;
};

bool ValidatePath(const fs::path& path) {
    if (path.empty()) {
        LOG_ERROR(Common_Filesystem, "Input path is empty, path={}", PathToUTF8String(path));
        return false;
    }

    if (path.u8string().size() >= MAX_PATH) {
        LOG_ERROR(Common_Filesystem, "Input path is too long, path={}", PathToUTF8String(path));
        return false;
    }

    return true;
}

fs::path ConcatPath(const fs::path& first, const fs::path& second) {
    const bool second_has_dir_sep = IsDirSeparator(second.u8string().front());

    if (!second_has_dir_sep) {
        return (first / second).lexically_normal();
    }

    fs::path concat_path = first;
    concat_path += second;

    return concat_path.lexically_normal();
}

fs::path ConcatPathSafe(const fs::path& base, const fs::path& offset) {
    const auto concatenated_path = ConcatPath(base, offset);

    if (!IsPathSandboxed(base, concatenated_path)) {
        return base;
    }

    return concatenated_path;
}

bool IsPathSandboxed(const fs::path& base, const fs::path& path) {
    const auto base_string = RemoveTrailingSeparators(base.lexically_normal()).u8string();
    const auto path_string = RemoveTrailingSeparators(path.lexically_normal()).u8string();

    if (path_string.size() < base_string.size()) {
        return false;
    }

    return base_string.compare(0, base_string.size(), path_string, 0, base_string.size()) == 0;
}

bool IsDirSeparator(char character) {
    return character == '/' || character == '\\';
}

bool IsDirSeparator(char8_t character) {
    return character == u8'/' || character == u8'\\';
}

fs::path RemoveTrailingSeparators(const fs::path& path) {
    if (path.empty()) {
        return path;
    }

    auto string_path = path.u8string();

    while (IsDirSeparator(string_path.back())) {
        string_path.pop_back();
    }

    return fs::path{string_path};
}

void SetAppDirectory(const std::string& app_directory) {
    PathManagerImpl::GetInstance().Reinitialize(app_directory);
}

const fs::path& GetDufoliumPath(DufoliumPath dufolium_path) {
    return PathManagerImpl::GetInstance().GetDufoliumPathImpl(dufolium_path);
}

const std::filesystem::path& GetLegacyPath(EmuPath legacy_path) {
    return PathManagerImpl::GetInstance().GetLegacyPathImpl(legacy_path);
}

std::string GetDufoliumPathString(DufoliumPath dufolium_path) {
    return PathToUTF8String(GetDufoliumPath(dufolium_path));
}

std::string GetLegacyPathString(EmuPath legacy_path) {
    return PathToUTF8String(GetLegacyPath(legacy_path));
}

void SetDufoliumPath(DufoliumPath dufolium_path, const fs::path& new_path) {
    auto& instance = PathManagerImpl::GetInstance();
    if (FS::IsDir(new_path)) {
        instance.SetDufoliumPathImpl(dufolium_path, new_path);
    } else {
        LOG_ERROR(Common_Filesystem, "Filesystem object at new_path={} is not a directory", PathToUTF8String(new_path));
    }
}

void CreateDufoliumPaths() {
    PathManagerImpl::GetInstance().CreateDufoliumPaths();
}

fs::path GetHomeDirectory() {
    const char* home_env_var = getenv("HOME");

    if (home_env_var) {
        return fs::path{home_env_var};
    }

    LOG_INFO(Common_Filesystem,
             "$HOME is not defined in the environment variables, "
             "attempting to query passwd to get the home path of the current user");

    const auto* pw = getpwuid(getuid());

    if (!pw) {
        LOG_ERROR(Common_Filesystem, "Failed to get the home path of the current user");
        return {};
    }

    return fs::path{pw->pw_dir};
}

fs::path GetDataDirectory(const std::string& env_name) {
    const char* data_env_var = getenv(env_name.c_str());

    if (data_env_var) {
        return fs::path{data_env_var};
    }

    if (env_name == "XDG_DATA_HOME") {
        return GetHomeDirectory() / ".local/share";
    } else if (env_name == "XDG_CACHE_HOME") {
        return GetHomeDirectory() / ".cache";
    } else if (env_name == "XDG_CONFIG_HOME") {
        return GetHomeDirectory() / ".config";
    }

    return {};
}

// vvvvvvvvvv Deprecated vvvvvvvvvv //

std::string_view RemoveTrailingSlash(std::string_view path) {
    if (path.empty()) {
        return path;
    }

    if (path.back() == '\\' || path.back() == '/') {
        path.remove_suffix(1);
        return path;
    }

    return path;
}

template <typename F>
static void ForEachPathComponent(std::string_view filename, F&& cb) {
    const char* component_begin = filename.data();
    const char* const end = component_begin + filename.size();
    for (const char* it = component_begin; it != end; ++it) {
        const char c = *it;
        if (c == '\\' || c == '/') {
            if (component_begin != it) {
                cb(std::string_view{component_begin, it});
            }
            component_begin = it + 1;
        }
    }
    if (component_begin != end) {
        cb(std::string_view{component_begin, end});
    }
}

std::vector<std::string_view> SplitPathComponents(std::string_view filename) {
    std::vector<std::string_view> components;
    ForEachPathComponent(filename, [&](auto component) { components.emplace_back(component); });

    return components;
}

std::vector<std::string> SplitPathComponentsCopy(std::string_view filename) {
    std::vector<std::string> components;
    ForEachPathComponent(filename, [&](auto component) { components.emplace_back(component); });

    return components;
}

std::string SanitizePath(std::string_view path_, DirectorySeparator directory_separator) {
    std::string path(path_);
    if (Android::IsContentUri(path)) {
        return path;
    }

    char type1 = directory_separator == DirectorySeparator::BackwardSlash ? '/' : '\\';
    char type2 = directory_separator == DirectorySeparator::BackwardSlash ? '\\' : '/';

    if (directory_separator == DirectorySeparator::PlatformDefault) {
    }

    std::replace(path.begin(), path.end(), type1, type2);

    auto start = path.begin();
    path.erase(std::unique(start, path.end(),
                           [type2](char c1, char c2) { return c1 == type2 && c2 == type2; }),
               path.end());

    std::string root;
    std::string_view components{path};
    bool drive_relative = false;

    if (root.empty() && !components.empty() && components.front() == type2) {
        root += type2;
        components.remove_prefix(1);
    }

    const auto path_parts = SplitPathComponents(components);
    std::size_t root_component_count = 0;

    std::vector<std::string_view> parts;
    for (std::size_t i = 0; i < path_parts.size(); ++i) {
        const auto part = path_parts[i];
        if (i < root_component_count) {
            parts.push_back(part);
        } else if (part.empty() || part == ".") {
            continue;
        } else if (part == "..") {
            if (parts.size() > root_component_count) {
                parts.pop_back();
            }
        } else {
            parts.push_back(part);
        }
    }

    const std::size_t root_length = root.size();
    std::string resolved = std::move(root);
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i != 0 || (!resolved.empty() && resolved.back() != type2 && !drive_relative))
            resolved += type2;
        resolved.append(parts[i].data(), parts[i].size());
    }

    path = std::move(resolved);

    if (!path.empty() && path.size() == root_length) {
        return path;
    }
    return std::string(RemoveTrailingSlash(path));
}

std::string GetParentPath(std::string_view path) {
    if (path.empty()) {
        return std::string(path);
    }

    if (path[0] != '/') {
        std::string path_string{path};
        return FS::Android::GetParentDirectory(path_string);
    }
    const auto name_bck_index = path.rfind('\\');
    const auto name_fwd_index = path.rfind('/');
    std::size_t name_index;

    if (name_bck_index == std::string_view::npos || name_fwd_index == std::string_view::npos) {
        name_index = (std::min)(name_bck_index, name_fwd_index);
    } else {
        name_index = (std::max)(name_bck_index, name_fwd_index);
    }

    return std::string(path.substr(0, name_index));
}

std::string_view GetPathWithoutTop(std::string_view path) {
    if (path.empty()) {
        return path;
    }

    while (path[0] == '\\' || path[0] == '/') {
        path.remove_prefix(1);
        if (path.empty()) {
            return path;
        }
    }

    const auto name_bck_index = path.find('\\');
    const auto name_fwd_index = path.find('/');
    return path.substr((std::min)(name_bck_index, name_fwd_index) + 1);
}

} // namespace Common::FS
