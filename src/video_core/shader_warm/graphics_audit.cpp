// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#include "shader_recompiler/frontend/ampere/program_capture.h"
#include "shader_recompiler/frontend/ampere/program_override.h"
#include "video_core/shader_warm/graphics_audit.h"

namespace VideoCommon::ShaderWarm::GraphicsAudit {
namespace {

using Shader::Ampere::Instruction;
using Shader::Ampere::ProgramCaptureState;

/// Graphics programs start after a 128-byte header in GPU memory (InitializeNativeCode).
constexpr size_t GraphicsHeaderSize = 128;
constexpr size_t MaxMissesLogged = 16;
constexpr size_t MaxErrorReasons = 5;
constexpr auto ReportInterval = std::chrono::seconds{10};

/// ProgramStage
constexpr std::array<const char*, 9> ArchiveStageNames{
    "vertex", "tess control", "tess eval", "geometry", "fragment",
    "compute", "task", "mesh", "other",
};
/// Shader::Stage
constexpr std::array<const char*, 9> RuntimeStageNames{
    "vertex", "tess control", "tess eval", "geometry", "fragment",
    "compute", "vertex A", "task", "mesh",
};

struct State {
    std::mutex mutex;
    std::FILE* list{};
    bool list_tried{};
    // The game files: native key -> a bit per ProgramStage it was found as.
    std::unordered_map<u64, u32> archive_keys;
    std::array<u32, 9> distinct{};
    std::array<u32, 9> at_start{};
    std::array<u32, 9> after_header{};
    std::array<u32, 9> not_captured{};
    std::map<std::string, u32> member_errors;
    u32 archive{~0U};
    const void* container{};
    u32 container_index{};
    bool walk_done{};
    // The session: native key -> Shader::Stage and instruction count.
    std::unordered_map<u64, std::pair<u32, u32>> runtime;
    std::unordered_set<u64> misses_logged;
    std::chrono::steady_clock::time_point last_report{};
    size_t reported{};
};

State& GetState() {
    static State state;
    return state;
}

const char* Setting() {
    static const char* const value = std::getenv("DUFOLIUM_GRAPHICS_PRECACHE_AUDIT");
    return value;
}

/// The key the runtime gives a program: its instructions up to where the capture completes.
std::optional<u64> CaptureKey(std::span<const u8> code) {
    const size_t count = std::min<size_t>(code.size() / sizeof(Instruction),
                                          ProgramCaptureState::MaximumInstructions);
    if (count == 0) {
        return std::nullopt;
    }
    std::vector<Instruction> native(count);
    std::memcpy(native.data(), code.data(), count * sizeof(Instruction));
    ProgramCaptureState capture;
    for (u32 index = 0; index < count; ++index) {
        const auto result = capture.Observe(native[index], index);
        if (result == ProgramCaptureState::Result::InvalidTarget) {
            return std::nullopt;
        }
        if (result == ProgramCaptureState::Result::Complete) {
            return Shader::Ampere::NativeProgramKey(std::span{native}.first(index + 1));
        }
    }
    return std::nullopt;
}

void Report(State& state) {
    std::array<u32, 9> seen{};
    std::array<u32, 9> found{};
    size_t total_found = 0;
    for (const auto& [key, info] : state.runtime) {
        const size_t stage = std::min<size_t>(info.first, seen.size() - 1);
        ++seen[stage];
        if (state.archive_keys.contains(key)) {
            ++found[stage];
            ++total_found;
        }
    }
    std::string stages;
    for (size_t i = 0; i < seen.size(); ++i) {
        if (seen[i] != 0) {
            stages += fmt::format(", {} {} of {}", RuntimeStageNames[i], found[i], seen[i]);
        }
    }
    LOG_INFO(Render_Vulkan,
             "Graphics precache audit: the session lowered {} programs, {} of them in the game "
             "files{}{}",
             state.runtime.size(), total_found, stages,
             state.walk_done ? "" : " (the walk of the game files isn't done)");
    if (!state.walk_done) {
        return;
    }
    for (const auto& [key, info] : state.runtime) {
        if (state.misses_logged.size() >= MaxMissesLogged) {
            break;
        }
        if (state.archive_keys.contains(key) || !state.misses_logged.insert(key).second) {
            continue;
        }
        LOG_INFO(Render_Vulkan,
                 "Graphics precache audit: not in the game files: {} {:016x}, {} instructions",
                 RuntimeStageNames[std::min<size_t>(info.first, RuntimeStageNames.size() - 1)],
                 key, info.second);
    }
}

} // Anonymous namespace

bool Enabled() {
    const char* const value = Setting();
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

void AddRecord(const ShaderRecord& record, u32 archive) {
    const size_t stage = std::min<size_t>(static_cast<size_t>(record.stage),
                                          ArchiveStageNames.size() - 1);
    const bool compute = record.stage == ProgramStage::Compute;
    // Whether a graphics record keeps the header in front of its code isn't known; try both.
    const auto from_start = CaptureKey(record.code);
    const auto from_header = !compute && record.code.size() > GraphicsHeaderSize
                                 ? CaptureKey(record.code.subspan(GraphicsHeaderSize))
                                 : std::nullopt;
    auto& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (!state.list_tried) {
        state.list_tried = true;
        if (const char* const path = Setting(); path != nullptr && std::strcmp(path, "1") != 0) {
            state.list = std::fopen(path, "w");
            if (state.list) {
                fmt::print(state.list, "# archive container stage native_key code_offset\n");
            }
        }
    }
    if (archive != state.archive) {
        state.archive = archive;
        state.container = record.container.data();
        state.container_index = 0;
    } else if (record.container.data() != state.container) {
        state.container = record.container.data();
        ++state.container_index;
    }
    if (!from_start && !from_header) {
        ++state.not_captured[stage];
        return;
    }
    bool fresh = false;
    for (const auto& [key, offset] : {std::pair{from_start, size_t{0}},
                                      std::pair{from_header, GraphicsHeaderSize}}) {
        if (!key) {
            continue;
        }
        auto [it, inserted] = state.archive_keys.try_emplace(*key, 0U);
        it->second |= 1U << stage;
        if (!inserted) {
            continue;
        }
        fresh = true;
        if (state.list) {
            fmt::print(state.list, "{} {} {} {:016x} {}\n", archive, state.container_index,
                       ArchiveStageNames[stage], *key, offset);
        }
    }
    if (fresh) {
        ++state.distinct[stage];
        state.at_start[stage] += from_start ? 1 : 0;
        state.after_header[stage] += from_header ? 1 : 0;
    }
}

void AddMemberError(const std::string& error) {
    // Offsets and sizes would make every message its own reason.
    std::string reason = error.substr(0, 96);
    for (char& c : reason) {
        if (std::isdigit(static_cast<unsigned char>(c))) {
            c = '#';
        }
    }
    auto& state = GetState();
    std::scoped_lock lock{state.mutex};
    ++state.member_errors[reason];
}

void FinishWalk() {
    auto& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (state.list) {
        std::fclose(state.list);
        state.list = nullptr;
    }
    for (size_t i = 0; i < state.distinct.size(); ++i) {
        if (state.distinct[i] == 0 && state.not_captured[i] == 0) {
            continue;
        }
        LOG_INFO(Render_Vulkan,
                 "Graphics precache audit, game files: {} {} programs ({} captured from the "
                 "code's start, {} after a {}-byte header), {} records not captured",
                 state.distinct[i], ArchiveStageNames[i], state.at_start[i],
                 state.after_header[i], GraphicsHeaderSize, state.not_captured[i]);
    }
    std::vector<std::pair<u32, std::string>> reasons;
    for (const auto& [reason, count] : state.member_errors) {
        reasons.emplace_back(count, reason);
    }
    std::ranges::sort(reasons, std::greater{});
    for (size_t i = 0; i < std::min(reasons.size(), MaxErrorReasons); ++i) {
        LOG_INFO(Render_Vulkan, "Graphics precache audit: {} member errors: {}",
                 reasons[i].first, reasons[i].second);
    }
    state.walk_done = true;
    Report(state);
}

void NoteRuntimeProgram(u32 stage, u64 native_key, size_t instructions) {
    auto& state = GetState();
    std::scoped_lock lock{state.mutex};
    state.runtime.try_emplace(native_key, stage, static_cast<u32>(instructions));
    const auto now = std::chrono::steady_clock::now();
    if (state.runtime.size() == state.reported || now - state.last_report < ReportInterval) {
        return;
    }
    state.last_report = now;
    state.reported = state.runtime.size();
    Report(state);
}

} // namespace VideoCommon::ShaderWarm::GraphicsAudit
