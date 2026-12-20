// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>

namespace Common::ADPF {

enum class Session {
    Render,
    Background,
};

bool IsSessionSupported(Session session);

bool AddCurrentThread(Session session);
void RemoveCurrentThread();

void SetTargetWorkDuration(std::chrono::nanoseconds target);

void ReportFrameInterval();

/// DUFOLIUM_TEST_PACED_FRAME_HINT=1: the Switch 2 present path reports each frame's interval to
/// the render hint session, and the session's target is the game's paced interval. Off (unset or
/// "0"): only the Switch 1 display path reports, against the vsync-period target. Echoed once.
bool PacedFrameHintEnabled();

/// The paced present interval of the running Switch 2 game, 0 when presents are not paced.
void SetPacedFrameInterval(std::chrono::nanoseconds interval);
std::chrono::nanoseconds PacedFrameInterval();
/// A present that came while no paced interval is set (pacing off): counted for the outcome line.
void NoteUnpacedPresent();

/// Reports one frame of `elapsed` measured against `target`. Dropped when the session's target is
/// not `target` yet or the frame is longer than the reported-target ceiling.
void ReportFrameInterval(std::chrono::nanoseconds elapsed, std::chrono::nanoseconds target);

void Shutdown();

} // namespace Common::ADPF
