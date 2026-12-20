// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/fs/path_util.h"
#include "common/hex_util.h"
#include "common/logging.h"
#include "common/profile_dir.h"

namespace Common::Profiles {
namespace {

struct NamePair {
    std::string_view builtin;
    std::string_view device;
};

constexpr std::array<NamePair, 5> LegacyNames{{
    {"builtin.bin", "answers.bin"},
    {"builtin-pipelines.bin", "pipelines.bin"},
    {"builtin-compute.bin", "compute.bin"},
    {"", "graphics-used.bin"},
    {"builtin-frame_rate.txt", "frame_rate.txt"},
}};

constexpr std::array<NamePair, 5> HashedNames{{
    {"b-p0.bin", "p0.bin"},
    {"b-p1.bin", "p1.bin"},
    {"b-c0.bin", "c0.bin"},
    {"", "u0.bin"},
    {"b-s.txt", "s.txt"},
}};

std::mutex mutex;
u64 known_title{};
std::string known_id;
bool migrated{};

std::filesystem::path DataDir() {
    return Common::FS::GetDufoliumPath(Common::FS::DufoliumPath::DufoliumDir);
}

std::filesystem::path LegacyDir(u64 title_id) {
    return DataDir() / "answers" / fmt::format("{:016X}", title_id);
}

/// The shipped tables (ShippedKey) and the legacy builtin names they are placed under.
constexpr std::array<std::pair<std::string_view, size_t>, 4> ShippedNames{{
    {"a.bin", 0}, // Table::Answers
    {"p.bin", 1}, // Table::Pipelines
    {"c.bin", 2}, // Table::Compute
    {"f.txt", 4}, // Table::FrameRate
}};

/// Copies `from` over `to` through `<to>.tmp` and a rename, so a target the app can't write (a
/// shell-owned file in an app folder) is still replaced and the table is never left missing.
/// Logs a failure; returns whether `to` now holds the copy.
bool PlaceCopy(const std::filesystem::path& from, const std::filesystem::path& to) {
    std::error_code ec;
    std::filesystem::copy_file(from, to, std::filesystem::copy_options::overwrite_existing, ec);
    if (!ec) {
        return true;
    }
    const std::string first = ec.message();
    auto tmp = to;
    tmp += ".tmp";
    ec.clear();
    std::filesystem::copy_file(from, tmp, std::filesystem::copy_options::overwrite_existing, ec);
    if (!ec) {
        std::filesystem::rename(tmp, to, ec);
    }
    LOG_WARNING(Common_Filesystem, "Profiles: copying {} failed ({}); through a temp file: {}",
                to.filename().string(), first, ec ? ec.message() : std::string{"ok"});
    if (ec) {
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
    }
    return !ec;
}

/// Places <data dir>/tables/<key>/ (what this APK ships for the title) as the legacy folder's
/// shipped tables: copied when missing, of another size or older; removed when the APK no longer
/// ships that table. Once per title and run. The device's own tables are never touched.
void SyncShippedOnce(u64 title_id) {
    static std::vector<u64> synced;
    {
        std::scoped_lock lock{mutex};
        if (std::find(synced.begin(), synced.end(), title_id) != synced.end()) {
            return;
        }
        synced.push_back(title_id);
    }
    std::error_code ec;
    const auto shipped = DataDir() / "tables" / ShippedKey(title_id);
    const auto legacy = LegacyDir(title_id);
    size_t placed{};
    size_t removed{};
    size_t failed{};
    for (const auto& [name, table] : ShippedNames) {
        const auto from = shipped / name;
        const auto to = legacy / LegacyNames[table].builtin;
        if (!std::filesystem::exists(from, ec)) {
            removed += std::filesystem::remove(to, ec) ? 1 : 0;
            continue;
        }
        if (std::filesystem::exists(to, ec) &&
            std::filesystem::file_size(from, ec) == std::filesystem::file_size(to, ec) &&
            std::filesystem::last_write_time(from, ec) <= std::filesystem::last_write_time(to, ec)) {
            continue;
        }
        std::filesystem::create_directories(legacy, ec);
        if (PlaceCopy(from, to)) {
            ++placed;
        } else {
            ++failed;
        }
    }
    if (placed != 0 || removed != 0 || failed != 0) {
        LOG_INFO(Common_Filesystem, "Profiles: {} shipped tables placed, {} removed, {} failed",
                 placed, removed, failed);
    }
}

/// The id of the running build when it is `title_id`'s, else empty.
std::string KnownId(u64 title_id) {
    std::scoped_lock lock{mutex};
    return title_id != 0 && title_id == known_title ? known_id : std::string{};
}

/// Copies the legacy folder's tables into `dir` under the hashed names, each only when `dir`
/// lacks it. Copies; the legacy folder stays for builds without the switch.
void Migrate(u64 title_id, const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const auto legacy = LegacyDir(title_id);
    if (!std::filesystem::is_directory(legacy, ec)) {
        return;
    }
    size_t copied{};
    for (size_t table = 0; table < LegacyNames.size(); ++table) {
        for (const bool builtin : {true, false}) {
            const auto from = builtin ? LegacyNames[table].builtin : LegacyNames[table].device;
            const auto to = builtin ? HashedNames[table].builtin : HashedNames[table].device;
            if (from.empty() || !std::filesystem::exists(legacy / from, ec)) {
                continue;
            }
            // The device's own tables carry over once. A shipped table from an APK that still
            // ships the old layout is refreshed whenever its copy there is newer.
            if (std::filesystem::exists(dir / to, ec) &&
                (!builtin || std::filesystem::last_write_time(legacy / from, ec) <=
                                 std::filesystem::last_write_time(dir / to, ec))) {
                continue;
            }
            copied += PlaceCopy(legacy / from, dir / to) ? 1 : 0;
        }
    }
    if (copied != 0) {
        LOG_INFO(Common_Filesystem, "Profiles: {} tables copied from the old layout", copied);
    }
}

} // Anonymous namespace

bool HashedEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_HASHED_PROFILES");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

void SetBuildId(u64 title_id, std::span<const u8> build_id) {
    std::string id = Id(title_id, build_id);
    std::scoped_lock lock{mutex};
    if (title_id != known_title || id != known_id) {
        migrated = false;
    }
    known_title = title_id;
    known_id = std::move(id);
}

std::string Id(u64 title_id, std::span<const u8> build_id) {
    const std::string text =
        fmt::format("dufolium-v1:{:016X}:{}", title_id,
                    Common::HexToString(build_id.first(std::min<size_t>(build_id.size(), 20)),
                                        true));
    const auto digest = Sha256(std::span{reinterpret_cast<const u8*>(text.data()), text.size()});
    return Common::HexToString(std::span{digest}.first(8), false);
}

std::filesystem::path Dir(u64 title_id) {
    if (title_id != 0) {
        SyncShippedOnce(title_id); // before Migrate, which copies them on in the hashed layout
    }
    if (!HashedEnabled()) {
        return LegacyDir(title_id);
    }
    const std::string id = KnownId(title_id);
    if (id.empty()) {
        LOG_WARNING(Common_Filesystem, "Profiles: build id unknown, using the old layout");
        return LegacyDir(title_id);
    }
    const auto dir = DataDir() / "profiles" / id;
    bool migrate{};
    {
        std::scoped_lock lock{mutex};
        migrate = !std::exchange(migrated, true);
    }
    if (migrate) {
        Migrate(title_id, dir);
    }
    return dir;
}

std::string FileName(const std::filesystem::path& dir, Table table, bool builtin) {
    const bool hashed = dir.parent_path().filename() == "profiles";
    const NamePair& names = (hashed ? HashedNames : LegacyNames)[static_cast<size_t>(table)];
    return std::string{builtin ? names.builtin : names.device};
}

std::string LogName(u64 title_id) {
    if (HashedEnabled()) {
        if (std::string id = KnownId(title_id); !id.empty()) {
            return id;
        }
    }
    return fmt::format("{:016X}", title_id);
}

void PlaceShipped(u64 title_id) {
    if (title_id != 0) {
        SyncShippedOnce(title_id);
    }
}

namespace {

/// Titles known to listen to the microphone (ShippedKey values).
constexpr std::array<std::string_view, 1> ShippedMicKeys{{
    "e86cc1a48cd2ef00",
}};

std::filesystem::path MicListPath() {
    return DataDir() / "mic-titles.txt";
}

} // Anonymous namespace

int MicList(u64 title_id) {
    if (title_id == 0) {
        return 0;
    }
    const std::string key = ShippedKey(title_id);
    if (std::find(ShippedMicKeys.begin(), ShippedMicKeys.end(), key) != ShippedMicKeys.end()) {
        return 1;
    }
    std::ifstream file{MicListPath()};
    std::string line;
    while (std::getline(file, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
            line.pop_back();
        }
        if (line == key) {
            return 2;
        }
    }
    return 0;
}

void NoteMicTitle(u64 title_id) {
    static std::mutex note_mutex;
    static std::vector<u64> noted;
    if (title_id == 0) {
        return;
    }
    std::scoped_lock lock{note_mutex};
    if (std::find(noted.begin(), noted.end(), title_id) != noted.end()) {
        return;
    }
    noted.push_back(title_id);
    if (MicList(title_id) != 0) {
        return;
    }
    const std::string key = ShippedKey(title_id);
    std::ofstream file{MicListPath(), std::ios::app};
    file << key << '\n';
    file.close();
    LOG_INFO(Common,
             "Microphone: this title opened a capture stream while capture is off; {} {} to the "
             "device's microphone list, the permission is asked at its next launch",
             key, file ? "added" : "could NOT be added");
}

std::string ShippedKey(u64 title_id) {
    const std::string text = fmt::format("dufolium-v1:{:016X}", title_id);
    const auto digest = Sha256(std::span{reinterpret_cast<const u8*>(text.data()), text.size()});
    return Common::HexToString(std::span{digest}.first(8), false);
}

std::array<u8, 32> Sha256(std::span<const u8> data) {
    static constexpr std::array<u32, 64> K{
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    std::array<u32, 8> h{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                         0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const auto rotr = [](u32 x, u32 n) { return (x >> n) | (x << (32 - n)); };
    std::vector<u8> message(data.begin(), data.end());
    const u64 bits = static_cast<u64>(data.size()) * 8;
    message.push_back(0x80);
    while (message.size() % 64 != 56) {
        message.push_back(0);
    }
    for (int i = 7; i >= 0; --i) {
        message.push_back(static_cast<u8>(bits >> (i * 8)));
    }
    for (size_t chunk = 0; chunk < message.size(); chunk += 64) {
        std::array<u32, 64> w{};
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (u32{message[chunk + i * 4]} << 24) | (u32{message[chunk + i * 4 + 1]} << 16) |
                   (u32{message[chunk + i * 4 + 2]} << 8) | u32{message[chunk + i * 4 + 3]};
        }
        for (size_t i = 16; i < 64; ++i) {
            const u32 s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const u32 s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto v = h;
        for (size_t i = 0; i < 64; ++i) {
            const u32 S1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
            const u32 ch = (v[4] & v[5]) ^ (~v[4] & v[6]);
            const u32 t1 = v[7] + S1 + ch + K[i] + w[i];
            const u32 S0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
            const u32 maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            const u32 t2 = S0 + maj;
            v = {t1 + t2, v[0], v[1], v[2], v[3] + t1, v[4], v[5], v[6]};
        }
        for (size_t i = 0; i < 8; ++i) {
            h[i] += v[i];
        }
    }
    std::array<u8, 32> digest{};
    for (size_t i = 0; i < 8; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            digest[i * 4 + j] = static_cast<u8>(h[i] >> (24 - j * 8));
        }
    }
    return digest;
}

} // namespace Common::Profiles
