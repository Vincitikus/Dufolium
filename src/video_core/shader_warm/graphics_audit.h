// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <string>

#include "common/common_types.h"
#include "video_core/shader_warm/shader_archives.h"

namespace VideoCommon::ShaderWarm::GraphicsAudit {

/// DUFOLIUM_GRAPHICS_PRECACHE_AUDIT=1 (or =<file>, which also gets one line per program):
/// counts the programs in the game's shader archives and how many of the programs the session
/// lowers are among them. Programs match by native program key, the hash of the instructions
/// as the runtime captures them, so the lowering and the header conversion don't enter into it.
bool Enabled();

/// The boot walk's records, its member errors, and the end of the walk.
void AddRecord(const ShaderRecord& record, u32 archive);
void AddMemberError(const std::string& error);
void FinishWalk();

/// A program the session lowered: its Shader::Stage, native program key and instruction count.
void NoteRuntimeProgram(u32 stage, u64 native_key, size_t instructions);

} // namespace VideoCommon::ShaderWarm::GraphicsAudit
