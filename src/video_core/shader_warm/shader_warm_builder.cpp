// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <optional>
#include <random>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <fmt/format.h>

#include "common/cityhash.h"
#include "common/fs/fs_util.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/thread.h"
#include "core/core.h"
#include "core/file_sys/nup_container.h"
#include "core/file_sys/romfs.h"
#include "core/file_sys/vfs/vfs.h"
#include "core/file_sys/vfs/vfs_real.h"
#include "core/loader/loader.h"
#include "common/zstd_compression.h"
#include "shader_recompiler/frontend/ampere/program_capture.h"
#include "shader_recompiler/frontend/ampere/program_override.h"
#include "shader_recompiler/program_header.h"
#include "video_core/shader_warm/graphics_audit.h"
#include "video_core/shader_warm/shader_archives.h"
#include "video_core/shader_warm/shader_warm_builder.h"
#include "video_core/shader_warm/warm_records.h"

namespace VideoCommon::ShaderWarm {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view StageReading = "Reading game files";
constexpr std::string_view StageExtracting = "Extracting shaders";
constexpr std::string_view StageConverting = "Converting";
constexpr std::string_view StageWriting = "Writing";
/// Conversions in flight (each holds a copy of its program).
constexpr size_t MaxPendingJobs = 2048;
constexpr u32 PrecachedPipelinesMagic = 0x32504750; // "PGP2" (PGP1 had no cache token)

fs::path TitleDir(u64 title_id) {
    return Common::FS::GetDufoliumPath(Common::FS::DufoliumPath::ShaderDir) /
           fmt::format("{:016x}", title_id);
}

struct ArchiveFile {
    std::string path; ///< Inside the RomFS, '/' separated (the archive identity)
    FileSys::VirtualFile file;
};

/// Appends every file under `dir` to `out`, recursively, with its '/' separated path.
void ListFiles(const FileSys::VirtualDir& dir, const std::string& prefix,
               std::vector<ArchiveFile>& out) {
    for (const auto& file : dir->GetFiles()) {
        out.push_back({prefix + file->GetName(), file});
    }
    for (const auto& sub : dir->GetSubdirectories()) {
        ListFiles(sub, prefix + sub->GetName() + "/", out);
    }
}

/// The game's RomFS trees in the order the offline pipeline read them: a .nup gives its base
/// and newest update package (both are read, like the exported packages 0 and 1); other
/// formats give the loader's RomFS.
struct GameFiles {
    std::unique_ptr<FileSys::NupContainer> nup;
    std::unique_ptr<Loader::AppLoader> loader;
    std::vector<FileSys::VirtualDir> romfs;
};

/// Opens the game file and collects its RomFS trees into `game`. Returns the error text when the
/// file cannot be opened or has no RomFS.
std::optional<std::string> OpenGame(Core::System& system, const fs::path& game_path,
                                    GameFiles& game) {
    FileSys::VirtualFilesystem filesystem = system.GetFilesystem();
    if (filesystem == nullptr) {
        filesystem = std::make_shared<FileSys::RealVfsFilesystem>();
    }
    const auto file =
        filesystem->OpenFile(Common::FS::PathToUTF8String(game_path), FileSys::OpenMode::Read);
    if (file == nullptr) {
        return "Cannot open the game file";
    }
    if (FileSys::NupContainer::IsNupFile(file)) {
        // Small memory cache: every member is read once.
        game.nup = std::make_unique<FileSys::NupContainer>(file, 128 * 1024 * 1024);
        if (game.nup->GetStatus() != Loader::ResultStatus::Success) {
            return "The game file is not a valid package";
        }
        std::vector<size_t> packages;
        if (const auto base = game.nup->FindBasePackage()) {
            packages.push_back(*base);
        }
        if (const auto update = game.nup->FindBestUpdatePackage()) {
            packages.push_back(*update);
        }
        std::sort(packages.begin(), packages.end());
        for (const size_t package : packages) {
            if (auto dir = game.nup->GetRomFSDir(package)) {
                game.romfs.push_back(std::move(dir));
            }
        }
    } else {
        game.loader = Loader::GetLoader(system, file);
        if (game.loader == nullptr) {
            return "Unsupported game file format";
        }
        FileSys::VirtualFile romfs;
        if (game.loader->ReadRomFS(romfs) != Loader::ResultStatus::Success || romfs == nullptr) {
            return "Cannot read the game's RomFS (are the keys installed?)";
        }
        if (auto dir = FileSys::ExtractRomFS(romfs)) {
            game.romfs.push_back(std::move(dir));
        }
    }
    if (game.romfs.empty()) {
        return "The game has no RomFS";
    }
    return std::nullopt;
}

struct PairHash {
    u128 a{};
    u128 b{};
    bool operator==(const PairHash&) const = default;
};
struct PairHasher {
    size_t operator()(const PairHash& h) const noexcept {
        return static_cast<size_t>(h.a[0] ^ (h.b[0] * 0x9E3779B97F4A7C15ULL));
    }
};

u128 Hash128(std::span<const u8> bytes) {
    return Common::CityHash128(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

struct Job {
    size_t seq{};
    std::vector<u8> program;
    ComputeControl control{};
    std::vector<u8> bank1_block;
};

struct JobResult {
    bool ok{};
    bool had_bank1_block{};
    std::vector<u8> bytes; ///< The full compute entry
    ComputeKey compute_key{};
};

class Converter {
public:
    /// Starts `threads` workers that convert pushed jobs until `stop` is requested.
    Converter(size_t threads, std::stop_token stop_) : stop{std::move(stop_)} {
        for (size_t i = 0; i < threads; ++i) {
            workers.emplace_back([this] { Work(); });
        }
    }

    /// Lets the workers finish the queued jobs, then joins them.
    ~Converter() {
        {
            std::scoped_lock lock{mutex};
            closing = true;
        }
        jobs_cv.notify_all();
        for (auto& worker : workers) {
            worker.join();
        }
    }

    void Push(Job job) {
        {
            std::scoped_lock lock{mutex};
            jobs.push_back(std::move(job));
            ++pushed;
        }
        jobs_cv.notify_one();
    }

    /// Next result in submission order; waits when `wait` is set, else empty when not ready.
    std::optional<JobResult> Next(bool wait) {
        std::unique_lock lock{mutex};
        for (;;) {
            const auto it = results.find(next);
            if (it != results.end()) {
                JobResult result = std::move(it->second);
                results.erase(it);
                ++next;
                return result;
            }
            if (!wait || next == pushed || stop.stop_requested()) {
                return std::nullopt;
            }
            results_cv.wait_for(lock, std::chrono::milliseconds{100});
        }
    }

    size_t Pending() {
        std::scoped_lock lock{mutex};
        return pushed - next;
    }

private:
    /// Worker loop: takes jobs in order, converts each one (skipped once stopping) and files the
    /// result under its sequence number. Returns once closing with no job left.
    void Work() {
        Common::SetCurrentThreadName("ShaderWarmBuild");
        Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
        for (;;) {
            Job job;
            {
                std::unique_lock lock{mutex};
                jobs_cv.wait(lock, [this] { return closing || !jobs.empty(); });
                if (jobs.empty()) {
                    return;
                }
                job = std::move(jobs.front());
                jobs.pop_front();
            }
            JobResult result;
            if (!stop.stop_requested()) {
                result = Convert(job);
            }
            {
                std::scoped_lock lock{mutex};
                results.emplace(job.seq, std::move(result));
            }
            results_cv.notify_all();
        }
    }

    /// Lowers one program and makes its compute entry. The result is not ok when lowering or
    /// conversion failed.
    static JobResult Convert(const Job& job) {
        JobResult result;
        result.had_bank1_block = !job.bank1_block.empty();
        try {
            LoweredCode lowered;
            if (const auto error = LowerProgram(job.program, lowered)) {
                LOG_DEBUG(Render_Vulkan, "Shader precache: program not converted: {}", *error);
                return result;
            }
            result.bytes = ComputeEntry(lowered, job.control, job.bank1_block, result.compute_key);
            result.ok = true;
        } catch (const std::exception& e) {
            LOG_DEBUG(Render_Vulkan, "Shader precache: conversion failed: {}", e.what());
        }
        return result;
    }

    std::stop_token stop;
    std::mutex mutex;
    std::condition_variable jobs_cv;
    std::condition_variable results_cv;
    std::deque<Job> jobs;
    std::map<size_t, JobResult> results;
    size_t pushed{};
    size_t next{};
    bool closing{};
    std::vector<std::thread> workers;
};

template <typename T>
void Write(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

void WriteHeader(std::ofstream& out) {
    out.write("yuzucach", 8);
    Write(out, WarmCacheVersion);
}

std::atomic<bool> warm_before_start{false};
std::atomic<bool> skip_warm{false};

/// Records `entries` for the finished precache file at `warm_file` (see WarmCountPath).
void WriteWarmCount(const fs::path& warm_file, u64 entries) {
    std::error_code ec;
    const auto size = fs::file_size(warm_file, ec);
    if (ec) {
        return;
    }
    std::ofstream out(WarmCountPath(warm_file), std::ios::trunc);
    out << entries << ' ' << size << '\n';
}

std::optional<std::vector<std::vector<u32>>> ParseFindSequences(std::string_view text,
                                                                 std::string& error) {
    std::vector<std::vector<u32>> sequences;
    size_t sequence_start = 0;
    auto parse_token = [&](std::string_view token, u32& value) -> bool {
        while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) {
            token.remove_prefix(1);
        }
        while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) {
            token.remove_suffix(1);
        }
        if (token.empty()) {
            error = "empty sequence value";
            return false;
        }
        const auto begin = token.data();
        const auto end = token.data() + token.size();
        const auto parsed = std::from_chars(begin, end, value, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != end) {
            error = "invalid hex value in DUFOLIUM_PRECACHE_FIND";
            return false;
        }
        return true;
    };
    while (sequence_start <= text.size()) {
        const size_t sequence_end = text.find(';', sequence_start);
        const std::string_view sequence_text = text.substr(
            sequence_start,
            sequence_end == std::string_view::npos ? std::string_view::npos
                                                   : sequence_end - sequence_start);
        std::vector<u32> sequence;
        size_t value_start = 0;
        while (value_start <= sequence_text.size()) {
            const size_t value_end = sequence_text.find(',', value_start);
            const std::string_view token = sequence_text.substr(
                value_start, value_end == std::string_view::npos ? std::string_view::npos
                                                                 : value_end - value_start);
            u32 value{};
            if (!parse_token(token, value)) {
                return std::nullopt;
            }
            sequence.push_back(value);
            if (value_end == std::string_view::npos) {
                break;
            }
            value_start = value_end + 1;
        }
        if (sequence.empty()) {
            error = "empty sequence in DUFOLIUM_PRECACHE_FIND";
            return std::nullopt;
        }
        sequences.push_back(std::move(sequence));
        if (sequence_end == std::string_view::npos) {
            break;
        }
        sequence_start = sequence_end + 1;
    }
    if (sequences.empty()) {
        error = "no sequences in DUFOLIUM_PRECACHE_FIND";
        return std::nullopt;
    }
    return sequences;
}

} // Anonymous namespace

fs::path ComputeWarmPath(u64 title_id) {
    return TitleDir(title_id) / "warm-compute.bin";
}

fs::path WarmMarkerPath(const fs::path& warm_file) {
    fs::path marker = warm_file;
    marker.replace_extension(".done");
    return marker;
}

fs::path WarmCountPath(const fs::path& warm_file) {
    fs::path count = warm_file;
    count.replace_extension(".count");
    return count;
}

u64 ReadWarmCount(const fs::path& warm_file) {
    std::ifstream in(WarmCountPath(warm_file));
    u64 entries{};
    u64 size{};
    if (!(in >> entries >> size)) {
        return 0;
    }
    std::error_code ec;
    const auto actual = fs::file_size(warm_file, ec);
    return !ec && actual == size ? entries : 0;
}

std::optional<WarmStamp> CurrentWarmStamp(const fs::path& warm_file, u64 entries, u32 driver,
                                          u32 device_id, u32 cache_version, u64 cache_token) {
    std::error_code ec;
    const auto size = fs::file_size(warm_file, ec);
    if (ec) {
        return std::nullopt;
    }
    const auto time = fs::last_write_time(warm_file, ec);
    if (ec) {
        return std::nullopt;
    }
    return WarmStamp{size,      static_cast<s64>(time.time_since_epoch().count()),
                     entries,   driver,
                     device_id, cache_version,
                     cache_token};
}

u64 DriverCacheToken(u64 title_id) {
    static const bool driver_only = [] {
        const char* const value = std::getenv("DUFOLIUM_WARM_MARKER_DRIVER_ONLY");
        return value != nullptr && value[0] == '1';
    }();
    if (driver_only) {
        return 0;
    }
    static std::mutex mutex;
    static std::unordered_map<u64, u64> tokens;
    std::scoped_lock lock{mutex};
    if (const auto it = tokens.find(title_id); it != tokens.end()) {
        return it->second;
    }
    std::vector<fs::path> files{TitleDir(title_id) / "driver-cache.token"};
    if (const char* const mesa_dir = std::getenv("MESA_SHADER_CACHE_DIR");
        mesa_dir != nullptr && mesa_dir[0] != '\0') {
        files.push_back(fs::path{mesa_dir} / fmt::format("dufolium-warm-{:016x}.token", title_id));
    }
    u64 token = 0;
    bool consistent = true;
    for (const auto& file : files) {
        std::ifstream in(file, std::ios::binary);
        u64 value{};
        if (!in.read(reinterpret_cast<char*>(&value), sizeof(value)) || value == 0 ||
            (token != 0 && value != token)) {
            consistent = false;
            break;
        }
        token = value;
    }
    const bool fresh = !consistent || token == 0;
    if (fresh) {
        std::random_device device;
        token = 0;
        while (token == 0) {
            token = (u64{device()} << 32) | device();
        }
        for (const auto& file : files) {
            std::error_code ec;
            fs::create_directories(file.parent_path(), ec);
            std::ofstream out(file, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(&token), sizeof(token));
        }
    }
    LOG_INFO(Render_Vulkan, "Shader precache: driver cache token {:016x} ({})", token,
             fresh ? "new: a cleared or new driver cache, earlier precache runs no longer count"
                   : "kept");
    tokens.emplace(title_id, token);
    return token;
}

std::optional<WarmStamp> ReadWarmMarker(const fs::path& warm_file) {
    std::ifstream in(WarmMarkerPath(warm_file));
    WarmStamp stamp;
    if (!(in >> stamp.size >> stamp.write_time >> stamp.entries >> stamp.driver >>
          stamp.device_id >> stamp.cache_version >> stamp.cache_token)) {
        return std::nullopt;
    }
    return stamp;
}

bool WriteWarmMarker(const fs::path& warm_file, const WarmStamp& stamp) {
    std::ofstream out(WarmMarkerPath(warm_file), std::ios::trunc);
    out << stamp.size << ' ' << stamp.write_time << ' ' << stamp.entries << ' ' << stamp.driver
        << ' ' << stamp.device_id << ' ' << stamp.cache_version << ' ' << stamp.cache_token
        << '\n';
    out.close();
    return static_cast<bool>(out);
}

bool WarmPending(u64 title_id) {
    const auto file = ComputeWarmPath(title_id);
    std::error_code ec;
    return !fs::exists(file, ec) || !fs::exists(WarmMarkerPath(file), ec);
}

void RequestWarmBeforeStart(bool before_start) {
    skip_warm.store(false, std::memory_order_relaxed);
    warm_before_start.store(before_start, std::memory_order_relaxed);
}

bool TakeWarmBeforeStart() {
    return warm_before_start.exchange(false, std::memory_order_relaxed);
}

void RequestSkipWarm() {
    skip_warm.store(true, std::memory_order_relaxed);
}

bool TakeSkipWarm() {
    return skip_warm.exchange(false, std::memory_order_relaxed);
}

fs::path PrecachedPipelinesPath(u64 title_id) {
    return TitleDir(title_id) / "precache-graphics.bin";
}

fs::path GraphicsStagesPath(u64 title_id) {
    return TitleDir(title_id) / "graphics-stages.bin";
}

fs::path GraphicsStagesBuiltPath(u64 title_id) {
    return TitleDir(title_id) / "graphics-stages-built.bin";
}

bool FileConstantsRequested() {
    static const bool requested = [] {
        // On unless DUFOLIUM_FILE_CBUF1=0.
        const char* const value = std::getenv("DUFOLIUM_FILE_CBUF1");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return requested;
}

bool GraphicsStagesRequested() {
    // On unless DUFOLIUM_GRAPHICS_PRECACHE=0 (as GetGraphicsPrecacheMode).
    const char* const value = std::getenv("DUFOLIUM_GRAPHICS_PRECACHE");
    return value == nullptr || std::strcmp(value, "0") != 0;
}

std::unordered_set<u64> ReadPrecachedPipelines(const fs::path& file, const DriverStamp& stamp) {
    std::unordered_set<u64> hashes;
    std::ifstream in(file, std::ios::binary);
    u32 magic{};
    DriverStamp saved;
    u64 count{};
    if (!in.read(reinterpret_cast<char*>(&magic), sizeof(magic)) ||
        magic != PrecachedPipelinesMagic ||
        !in.read(reinterpret_cast<char*>(&saved.driver), sizeof(saved.driver)) ||
        !in.read(reinterpret_cast<char*>(&saved.device_id), sizeof(saved.device_id)) ||
        !in.read(reinterpret_cast<char*>(&saved.cache_version), sizeof(saved.cache_version)) ||
        !in.read(reinterpret_cast<char*>(&saved.cache_token), sizeof(saved.cache_token)) ||
        !in.read(reinterpret_cast<char*>(&count), sizeof(count)) || saved != stamp) {
        return hashes;
    }
    for (u64 i = 0; i < count; ++i) {
        u64 hash{};
        if (!in.read(reinterpret_cast<char*>(&hash), sizeof(hash))) {
            break;
        }
        hashes.insert(hash);
    }
    return hashes;
}

bool WritePrecachedPipelines(const fs::path& file, const DriverStamp& stamp,
                             const std::unordered_set<u64>& hashes) {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    Write(out, PrecachedPipelinesMagic);
    Write(out, stamp.driver);
    Write(out, stamp.device_id);
    Write(out, stamp.cache_version);
    Write(out, stamp.cache_token);
    Write(out, static_cast<u64>(hashes.size()));
    for (const u64 hash : hashes) {
        Write(out, hash);
    }
    out.close();
    return static_cast<bool>(out);
}

bool WarmFileCurrent(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) {
        return false;
    }
    std::array<char, 8> magic{};
    u32 version{};
    if (!in.read(magic.data(), magic.size()) ||
        !in.read(reinterpret_cast<char*>(&version), sizeof(version))) {
        return false;
    }
    return std::memcmp(magic.data(), "yuzucach", magic.size()) == 0 && version == WarmCacheVersion;
}

bool DeleteWarmFiles(u64 title_id, std::string* error) {
    const auto warm = ComputeWarmPath(title_id);
    fs::path tmp = warm;
    tmp += ".tmp";
    bool ok = true;
    for (const auto& path :
         {warm, WarmMarkerPath(warm), WarmCountPath(warm), tmp, PrecachedPipelinesPath(title_id),
          GraphicsStagesPath(title_id), GraphicsStagesBuiltPath(title_id)}) {
        std::error_code ec;
        fs::remove(path, ec);
        if (ec) {
            ok = false;
            if (error != nullptr) {
                *error = ec.message();
            }
        }
    }
    return ok;
}

namespace {

/// The game files' graphics programs for the Vulkan stage builder (DUF-099; every graphics stage
/// since DUF-120): one per native key, the 128-byte header and the instructions up to the end of
/// the capture. The stage byte: 0 vertex, 1 fragment, 2 tessellation control, 3 tessellation
/// evaluation, 4 geometry, 5 task, 6 mesh.
class GraphicsStageWriter {
public:
    static constexpr u32 Magic = 0x31534745; // "EGS1"
    static constexpr u32 Version = 2;
    static constexpr size_t HeaderSize = 128;
    static constexpr size_t StageCount = 7;

    explicit GraphicsStageWriter(fs::path path_) : path{std::move(path_)} {
        tmp = path;
        tmp += ".tmp";
        out.open(tmp, std::ios::binary | std::ios::trunc);
        Write(out, Magic);
        Write(out, Version);
        Write(out, u64{0});
    }

    void Add(const ShaderRecord& record, u32 archive) {
        using Shader::Ampere::Instruction;
        using Shader::Ampere::ProgramCaptureState;
        const std::optional<u8> stage = StageByte(record.stage);
        if (!stage || record.code.size() <= HeaderSize) {
            return;
        }
        Shader::ProgramHeader sph;
        std::memcpy(&sph, record.code.data(), sizeof(sph));
        if (!HeaderFits(*stage, sph)) {
            ++no_header;
            return;
        }
        const auto body = record.code.subspan(HeaderSize);
        const size_t available = std::min<size_t>(body.size() / sizeof(Instruction),
                                                  ProgramCaptureState::MaximumInstructions);
        std::vector<Instruction> native(available);
        std::memcpy(native.data(), body.data(), available * sizeof(Instruction));
        ProgramCaptureState capture;
        size_t end{};
        for (u32 index = 0; index < available; ++index) {
            const auto result = capture.Observe(native[index], index);
            if (result == ProgramCaptureState::Result::InvalidTarget) {
                break;
            }
            if (result == ProgramCaptureState::Result::Complete) {
                end = index + 1;
                break;
            }
        }
        if (end == 0) {
            ++not_captured;
            return;
        }
        const u64 key = Shader::Ampere::NativeProgramKey(std::span{native}.first(end));
        if (!keys.insert(key).second) {
            return;
        }
        size_t raw_size = HeaderSize + end * sizeof(Instruction);
        // DUFOLIUM_FILE_CBUF1: the 256 bytes that end the code (the program's constant bank 1:
        // jump tables and compiler constants) follow the instructions, flagged in byte 1.
        std::vector<u8> raw(record.code.begin(), record.code.begin() + raw_size);
        u8 flags{};
        if (FileConstantsRequested() && record.code.size() >= raw_size + FileConstantsSize) {
            const auto tail = record.code.last(FileConstantsSize);
            raw.insert(raw.end(), tail.begin(), tail.end());
            raw_size = raw.size();
            flags |= 1;
            ++with_constants;
        }
        const std::vector<u8> packed = Common::Compression::CompressDataZSTD(raw.data(), raw_size, 1);
        Write(out, key);
        Write(out, archive);
        Write(out, static_cast<u32>(raw_size));
        Write(out, static_cast<u32>(packed.size()));
        Write(out, std::array<u8, 4>{*stage, flags, 0, 0});
        out.write(reinterpret_cast<const char*>(packed.data()),
                  static_cast<std::streamsize>(packed.size()));
        ++programs[*stage];
        bytes += packed.size();
    }

    void Finish() {
        out.seekp(sizeof(Magic) + sizeof(Version));
        size_t total{};
        for (const size_t count : programs) {
            total += count;
        }
        Write(out, static_cast<u64>(total));
        out.close();
        std::error_code ec;
        if (out) {
            fs::rename(tmp, path, ec);
        }
        LOG_INFO(Render_Vulkan,
                 "Graphics stages: {} vertex and {} fragment programs written, {} tessellation, "
                 "{} geometry, {} task, {} mesh ({} MiB), {} without a header, {} not captured, {} "
                 "with their constant words{}",
                 programs[0], programs[1], programs[2] + programs[3], programs[4], programs[5],
                 programs[6], bytes >> 20, no_header, not_captured, with_constants,
                 !out || ec ? ", the file couldn't be written" : "");
    }

private:
    static std::optional<u8> StageByte(ProgramStage stage) {
        switch (stage) {
        case ProgramStage::Vertex:
            return 0;
        case ProgramStage::Fragment:
            return 1;
        case ProgramStage::TessControl:
            return 2;
        case ProgramStage::TessEval:
            return 3;
        case ProgramStage::Geometry:
            return 4;
        case ProgramStage::Task:
            return 5;
        case ProgramStage::Mesh:
            return 6;
        default:
            return std::nullopt;
        }
    }

    /// The header's type for the stage, as the archive readers check it (task and mesh headers
    /// are vertex-type, a mesh one may be tessellation-type).
    static bool HeaderFits(u8 stage, const Shader::ProgramHeader& sph) {
        const u32 type = sph.common0.shader_type;
        if (stage == 1) {
            return sph.common0.sph_type == 2U && type == 5U;
        }
        if (sph.common0.sph_type != 1U) {
            return false;
        }
        switch (stage) {
        case 0:
        case 5:
            return type == 1U;
        case 6:
            return type == 1U || type == 3U;
        default:
            return type == static_cast<u32>(stage);
        }
    }

    fs::path path;
    fs::path tmp;
    std::ofstream out;
    std::unordered_set<u64> keys;
    std::array<size_t, StageCount> programs{};
    size_t no_header{};
    size_t not_captured{};
    size_t with_constants{};
    u64 bytes{};
};

} // Anonymous namespace

Result BuildWarmFiles(Core::System& system, const fs::path& game_path, u64 title_id,
                      const std::function<void(const Progress&)>& progress,
                      std::stop_token stop) {
    return BuildWarmFilesWith(system, game_path, title_id, BuildOptions{}, progress,
                              std::move(stop));
}

void SearchWarmSequences(Core::System& system, const fs::path& game_path, u64 title_id,
                         std::string_view sequences_text, std::stop_token stop) {
    std::string parse_error;
    const auto parsed = ParseFindSequences(sequences_text, parse_error);
    if (!parsed) {
        LOG_WARNING(Render_Vulkan, "Shader precache find: {}", parse_error);
        return;
    }
    const auto& sequences = *parsed;

    const auto begin = std::chrono::steady_clock::now();
    GameFiles game;
    if (const auto error = OpenGame(system, game_path, game)) {
        LOG_WARNING(Render_Vulkan, "Shader precache find for {:016x} failed: {}", title_id, *error);
        return;
    }

    std::vector<ArchiveFile> archives;
    std::vector<ArchiveFile> effects;
    ZstdDictionaries dictionaries;
    FileSys::VirtualFile dictionary_pack;
    for (const auto& romfs : game.romfs) {
        std::vector<ArchiveFile> files;
        ListFiles(romfs, "", files);
        std::sort(files.begin(), files.end(),
                  [](const ArchiveFile& a, const ArchiveFile& b) { return a.path < b.path; });
        std::vector<ArchiveFile> package_effects;
        for (auto& file : files) {
            switch (ClassifyGameFile(file.path)) {
            case GameFileKind::ShaderArchive:
                archives.push_back(file);
                break;
            case GameFileKind::Effect:
                package_effects.push_back(file);
                break;
            case GameFileKind::ZstdDictionaries:
                dictionary_pack = file.file;
                break;
            case GameFileKind::Other:
                break;
            }
        }
        effects.insert(effects.end(), package_effects.begin(), package_effects.end());
    }
    archives.insert(archives.end(), effects.begin(), effects.end());
    if (dictionary_pack) {
        try {
            dictionaries.Load(dictionary_pack->ReadAllBytes());
        } catch (const ArchiveError& e) {
            LOG_WARNING(Render_Vulkan, "Shader precache find: zstd dictionary pack: {}", e.what());
        }
    }

    struct SequenceMatchCounts {
        size_t code{};
        size_t control{};
        size_t container{};
    };
    std::vector<SequenceMatchCounts> matches_per_sequence(sequences.size());
    // DUFOLIUM_PRECACHE_FIND_STAGES=all: every stage's records, not only compute ones (searching
    // for a fragment program's recorded constant buffer words in the game files).
    const bool all_stages = [] {
        const char* const value = std::getenv("DUFOLIUM_PRECACHE_FIND_STAGES");
        return value != nullptr && std::strcmp(value, "all") == 0;
    }();
    size_t records_searched{};
    size_t archives_read{};
    size_t containers_searched{};

    auto sequence_bytes = std::vector<std::vector<u8>>{};
    sequence_bytes.reserve(sequences.size());
    for (const auto& sequence : sequences) {
        std::vector<u8> bytes;
        bytes.reserve(sequence.size() * sizeof(u32));
        for (const u32 value : sequence) {
            bytes.push_back(static_cast<u8>(value));
            bytes.push_back(static_cast<u8>(value >> 8));
            bytes.push_back(static_cast<u8>(value >> 16));
            bytes.push_back(static_cast<u8>(value >> 24));
        }
        sequence_bytes.push_back(std::move(bytes));
    }

    struct ComputeRecordInfo {
        size_t record_index{};
        std::string code_offset_in_container{"outside"};
        std::string control_offset_in_container{"outside"};
        size_t code_size{};
        size_t control_size{};
        bool converted{};
        u64 key_hash{};
        u64 program_hash{};
        std::string conversion_error;
    };

    const auto find_matches = [&](std::span<const u8> bytes, std::span<const u8> sequence) {
        std::vector<size_t> offsets;
        if (sequence.empty() || bytes.size() < sequence.size()) {
            return offsets;
        }
        for (size_t offset = 0; offset + sequence.size() <= bytes.size(); ++offset) {
            if (std::memcmp(bytes.data() + offset, sequence.data(), sequence.size()) == 0) {
                offsets.push_back(offset);
            }
        }
        return offsets;
    };

    for (const auto& archive : archives) {
        if (stop.stop_requested()) {
            break;
        }
        ++archives_read;
        const auto data = archive.file->ReadAllBytes();
        const auto name = archive.path.substr(archive.path.rfind('/') + 1);
        std::span<const u8> current_container{};
        std::vector<std::pair<size_t, size_t>> current_container_matches;
        std::vector<ComputeRecordInfo> current_container_records;
        const auto flush_container_records = [&] {
            if (current_container.empty() || current_container_matches.empty()) {
                current_container_records.clear();
                return;
            }
            for (const auto& info : current_container_records) {
                if (info.converted) {
                    LOG_INFO(
                        Render_Vulkan,
                        "Shader precache find: container record archive={} record={} code_offset={} "
                        "control_offset={} code_size={} control_size={} key_hash={:016x} "
                        "program_hash={:016x}",
                        archive.path, info.record_index, info.code_offset_in_container,
                        info.control_offset_in_container, info.code_size, info.control_size,
                        info.key_hash, info.program_hash);
                } else {
                    LOG_INFO(
                        Render_Vulkan,
                        "Shader precache find: container record archive={} record={} code_offset={} "
                        "control_offset={} code_size={} control_size={} not converted: {}",
                        archive.path, info.record_index, info.code_offset_in_container,
                        info.control_offset_in_container, info.code_size, info.control_size,
                        info.conversion_error);
                }
            }
            current_container_records.clear();
        };
        size_t record_index{};
        const auto on_record = [&](const ShaderRecord& record) {
            if (record.stage != ProgramStage::Compute && !all_stages) {
                return;
            }
            ++records_searched;
            const bool container_changed = record.container.data() != current_container.data() ||
                                           record.container.size() != current_container.size();
            if (container_changed) {
                flush_container_records();
                current_container = record.container;
                current_container_matches.clear();
                if (!current_container.empty()) {
                    ++containers_searched;
                    for (size_t sequence_index = 0; sequence_index < sequence_bytes.size();
                         ++sequence_index) {
                        const auto& bytes = sequence_bytes[sequence_index];
                        if (bytes.empty() || current_container.size() < bytes.size()) {
                            continue;
                        }
                        for (size_t offset = 0; offset + bytes.size() <= current_container.size();
                             offset += 4) {
                            if (std::memcmp(current_container.data() + offset, bytes.data(),
                                            bytes.size()) == 0) {
                                ++matches_per_sequence[sequence_index].container;
                                current_container_matches.emplace_back(sequence_index, offset);
                                LOG_INFO(
                                    Render_Vulkan,
                                    "Shader precache find: seq={} archive={} location=container "
                                    "offset={:#x} container_size={}",
                                    sequence_index, archive.path, offset, current_container.size());
                            }
                        }
                    }
                }
            }

            for (size_t sequence_index = 0; sequence_index < sequence_bytes.size(); ++sequence_index) {
                const auto& bytes = sequence_bytes[sequence_index];
                for (const size_t offset : find_matches(record.code, bytes)) {
                    ++matches_per_sequence[sequence_index].code;
                    LOG_INFO(
                        Render_Vulkan,
                        "Shader precache find: seq={} archive={} record={} location=code "
                        "offset={:#x} code_size={} control_size={}",
                        sequence_index, archive.path, record_index, offset, record.code.size(),
                        record.control.size());
                }
                for (const size_t offset : find_matches(record.control, bytes)) {
                    ++matches_per_sequence[sequence_index].control;
                    LOG_INFO(
                        Render_Vulkan,
                        "Shader precache find: seq={} archive={} record={} location=control "
                        "offset={:#x} code_size={} control_size={}",
                        sequence_index, archive.path, record_index, offset, record.code.size(),
                        record.control.size());
                }
            }

            ComputeRecordInfo info{
                .record_index = record_index,
                .code_size = record.code.size(),
                .control_size = record.control.size(),
            };
            if (!record.container.empty()) {
                const u8* const container_begin = record.container.data();
                const u8* const container_end = container_begin + record.container.size();
                const u8* const code_begin = record.code.data();
                const u8* const code_end = code_begin + record.code.size();
                const u8* const control_begin = record.control.data();
                const u8* const control_end = control_begin + record.control.size();
                if (code_begin >= container_begin && code_end <= container_end &&
                    code_begin <= code_end) {
                    info.code_offset_in_container =
                        fmt::format("{:#x}", static_cast<size_t>(code_begin - container_begin));
                }
                if (control_begin >= container_begin && control_end <= container_end &&
                    control_begin <= control_end) {
                    info.control_offset_in_container = fmt::format(
                        "{:#x}", static_cast<size_t>(control_begin - container_begin));
                }
            }

            std::optional<ComputeControl> control = ReadComputeControl(record.control);
            LoweredCode lowered;
            ComputeKey key_bytes{};
            if (record.stage != ProgramStage::Compute) {
                info.conversion_error = fmt::format("stage {}", static_cast<int>(record.stage));
            } else if (!control) {
                info.conversion_error = "invalid compute control";
            } else if (const auto error = LowerProgram(record.code, lowered)) {
                info.conversion_error = *error;
            } else {
                std::vector<u8> entry = ComputeEntry(lowered, *control, {}, key_bytes);
                if (!entry.empty()) {
                    info.converted = true;
                    info.key_hash = Common::CityHash64(
                        reinterpret_cast<const char*>(key_bytes.data()), key_bytes.size());
                    info.program_hash = StageHash(lowered.code);
                } else {
                    info.conversion_error = "empty compute entry";
                }
            }

            current_container_records.push_back(std::move(info));
            ++record_index;
        };
        const auto on_member_error = [&](const std::string& error) {
            LOG_DEBUG(Render_Vulkan, "Shader precache find: {}: {}", archive.path, error);
        };
        try {
            WalkArchive(data, name, &dictionaries, on_record, on_member_error);
        } catch (const ArchiveError& e) {
            LOG_WARNING(Render_Vulkan, "Shader precache find: {}: {}", archive.path, e.what());
        }
        flush_container_records();
    }

    std::string per_sequence;
    for (size_t i = 0; i < matches_per_sequence.size(); ++i) {
        per_sequence += fmt::format("{}{}:(code={},control={},container={})", i == 0 ? "" : ", ",
                                    i, matches_per_sequence[i].code, matches_per_sequence[i].control,
                                    matches_per_sequence[i].container);
    }
    LOG_INFO(Render_Vulkan,
             "Shader precache find summary for {:016x}: archives={} compute_records={} "
             "containers={} "
             "matches_per_sequence=[{}] {:.1f} s",
             title_id, archives_read, records_searched, containers_searched, per_sequence,
             std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
}

Result BuildWarmFilesWith(Core::System& system, const fs::path& game_path, u64 title_id,
                          const BuildOptions& options,
                          const std::function<void(const Progress&)>& progress,
                          std::stop_token stop) {
    Result result;
    const auto report = [&](std::string_view stage, size_t done, size_t total) {
        if (progress) {
            progress(Progress{std::string(stage), done, total});
        }
    };
    const auto begin = std::chrono::steady_clock::now();
    report(StageReading, 0, 0);

    const fs::path output_dir = options.output_dir.empty() ? TitleDir(title_id) : options.output_dir;
    std::error_code ec;
    fs::create_directories(output_dir, ec);
    const fs::path compute_path = output_dir / "warm-compute.bin";
    fs::path compute_tmp = compute_path;
    compute_tmp += ".tmp";
    std::ofstream compute_out;
    const auto fail = [&](std::string error) {
        compute_out.close();
        std::error_code ignored;
        fs::remove(compute_tmp, ignored);
        result.ok = false;
        result.error = std::move(error);
        LOG_WARNING(Render_Vulkan, "Shader precache build for {:016x} failed: {}", title_id,
                    result.error);
        return result;
    };

    GameFiles game;
    if (const auto error = OpenGame(system, game_path, game)) {
        return fail(*error);
    }

    // Archive list, in the offline pipeline's order: every shader archive of each package, then
    // each package's effects, sorted by path inside a package (see ClassifyGameFile).
    std::vector<ArchiveFile> archives;
    std::vector<ArchiveFile> effects;
    ZstdDictionaries dictionaries;
    FileSys::VirtualFile dictionary_pack;
    for (const auto& romfs : game.romfs) {
        std::vector<ArchiveFile> files;
        ListFiles(romfs, "", files);
        std::sort(files.begin(), files.end(),
                  [](const ArchiveFile& a, const ArchiveFile& b) { return a.path < b.path; });
        std::vector<ArchiveFile> package_effects;
        for (auto& file : files) {
            switch (ClassifyGameFile(file.path)) {
            case GameFileKind::ShaderArchive:
                archives.push_back(file);
                break;
            case GameFileKind::Effect:
                package_effects.push_back(file);
                break;
            case GameFileKind::ZstdDictionaries:
                dictionary_pack = file.file; // the newest package wins
                break;
            case GameFileKind::Other:
                break;
            }
        }
        effects.insert(effects.end(), package_effects.begin(), package_effects.end());
    }
    archives.insert(archives.end(), effects.begin(), effects.end());
    if (dictionary_pack) {
        try {
            dictionaries.Load(dictionary_pack->ReadAllBytes());
        } catch (const ArchiveError& e) {
            LOG_WARNING(Render_Vulkan, "Shader precache: zstd dictionary pack: {}", e.what());
        }
    }
    // Without archives the file is written empty: the precache then has only the pipeline cache
    // of earlier sessions to build.
    result.archives = archives.size();
    LOG_INFO(Render_Vulkan, "Shader precache build: {} archives, {} zstd dictionaries",
             archives.size(), dictionaries.Count());

    compute_out.open(compute_tmp, std::ios::binary | std::ios::trunc);
    if (!compute_out) {
        return fail("Cannot write to " + Common::FS::PathToUTF8String(output_dir));
    }
    WriteHeader(compute_out);

    std::unordered_set<PairHash, PairHasher> compute_identities;
    std::unordered_set<std::string> compute_keys;
    size_t archive_errors = 0;
    size_t member_errors = 0;
    size_t with_bank1_block = 0;
    size_t without_bank1_block = 0;
    size_t seq = 0;

    const size_t threads =
        options.threads != 0
            ? options.threads
            : std::clamp<size_t>(std::thread::hardware_concurrency() / 4, 2, 6);
    auto converter = std::make_unique<Converter>(threads, stop);

    // Consumes finished conversions in submission order (first program wins on equal keys).
    size_t consumed = 0;
    const auto consume = [&](JobResult&& r) {
        ++consumed;
        if (!r.ok) {
            ++result.skipped;
            return;
        }
        const std::string key(reinterpret_cast<const char*>(r.compute_key.data()),
                              r.compute_key.size());
        if (compute_keys.insert(key).second) {
            compute_out.write(reinterpret_cast<const char*>(r.bytes.data()),
                              static_cast<std::streamsize>(r.bytes.size()));
            ++result.compute_programs;
            if (r.had_bank1_block) {
                ++with_bank1_block;
            } else {
                ++without_bank1_block;
            }
        }
    };
    const auto drain = [&] {
        while (auto r = converter->Next(false)) {
            consume(std::move(*r));
        }
    };

    const bool graphics_audit = GraphicsAudit::Enabled();
    std::optional<GraphicsStageWriter> stage_writer;
    if (GraphicsStagesRequested()) {
        stage_writer.emplace(GraphicsStagesPath(title_id));
    }
    for (size_t archive_index = 0; archive_index < archives.size(); ++archive_index) {
        if (stop.stop_requested()) {
            converter.reset();
            return fail("Stopped");
        }
        report(StageExtracting, archive_index, archives.size());
        const auto& archive = archives[archive_index];
        const auto data = archive.file->ReadAllBytes();
        const auto name = archive.path.substr(archive.path.rfind('/') + 1);
        const auto on_record = [&](const ShaderRecord& record) {
            if (graphics_audit) {
                GraphicsAudit::AddRecord(record, static_cast<u32>(archive_index));
            }
            if (stage_writer) {
                stage_writer->Add(record, static_cast<u32>(archive_index));
            }
            if (record.stage != ProgramStage::Compute) {
                return;
            }
            if (!compute_identities.insert(PairHash{Hash128(record.code), Hash128(record.control)})
                     .second) {
                return;
            }
            const auto values = ReadComputeControl(record.control);
            if (!values || !values->workgroup[0] || !values->workgroup[1] ||
                !values->workgroup[2]) {
                ++result.skipped;
                return;
            }
            Job job;
            job.control = *values;
            job.seq = seq++;
            job.program.assign(record.code.begin(), record.code.end());
            if (!record.container.empty()) {
                const u8* const container_begin = record.container.data();
                const u8* const container_end = container_begin + record.container.size();
                const u8* const code_begin = record.code.data();
                const u8* const code_end = code_begin + record.code.size();
                if (code_begin >= container_begin && code_end <= container_end &&
                    code_begin <= code_end) {
                    const size_t code_end_offset =
                        static_cast<size_t>(code_end - container_begin);
                    const size_t block_offset = (code_end_offset + 255) & ~size_t{255};
                    if (block_offset + 256 <= record.container.size()) {
                        job.bank1_block.assign(record.container.begin() + block_offset,
                                               record.container.begin() + block_offset + 256);
                    }
                }
            }
            converter->Push(std::move(job));
            while (converter->Pending() > MaxPendingJobs && !stop.stop_requested()) {
                if (auto r = converter->Next(true)) {
                    consume(std::move(*r));
                }
            }
        };
        const auto on_member_error = [&](const std::string& error) {
            ++member_errors;
            if (graphics_audit) {
                GraphicsAudit::AddMemberError(error);
            }
            LOG_DEBUG(Render_Vulkan, "Shader precache: {}: {}", archive.path, error);
        };
        try {
            WalkArchive(data, name, &dictionaries, on_record, on_member_error);
        } catch (const ArchiveError& e) {
            ++archive_errors;
            LOG_WARNING(Render_Vulkan, "Shader precache: {}: {}", archive.path, e.what());
        }
        drain();
    }
    report(StageExtracting, archives.size(), archives.size());
    if (graphics_audit) {
        GraphicsAudit::FinishWalk();
    }
    if (stage_writer) {
        stage_writer->Finish();
    }

    const size_t total_jobs = seq;
    while (consumed < total_jobs) {
        if (stop.stop_requested()) {
            converter.reset();
            return fail("Stopped");
        }
        report(StageConverting, consumed, total_jobs);
        if (auto r = converter->Next(true)) {
            consume(std::move(*r));
        }
    }
    report(StageConverting, total_jobs, total_jobs);
    converter.reset();

    report(StageWriting, 0, 1);
    compute_out.close();
    if (!compute_out) {
        return fail("Writing the precache file failed");
    }
    // A new file: the marker and count of the old one no longer apply.
    std::error_code ignored;
    fs::remove(WarmMarkerPath(compute_path), ignored);
    fs::remove(WarmCountPath(compute_path), ignored);
    fs::rename(compute_tmp, compute_path, ec);
    if (ec) {
        return fail("Cannot replace " + Common::FS::PathToUTF8String(compute_path));
    }
    WriteWarmCount(compute_path, result.compute_programs);
    report(StageWriting, 1, 1);
    result.ok = true;
    LOG_INFO(Render_Vulkan,
             "Shader precache build for {:016x}: {} compute entries, {} programs skipped, {} "
             "archive and {} member errors, with_block={} without_block={}, {:.1f} s",
             title_id, result.compute_programs, result.skipped, archive_errors, member_errors,
             with_bank1_block, without_bank1_block,
             std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    return result;
}

} // namespace VideoCommon::ShaderWarm
