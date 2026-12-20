// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstdlib>

#include "common/common_types.h"

/// PERF-41 (DUFOLIUM_PERF_PRE_ROTATE=1): Vulkan pre-rotation. When the surface reports a 90 or
/// 270 degree transform (a portrait panel showing a landscape window, like the AYN Odin), the
/// swapchain takes that transform as its preTransform and the identity (panel) size, and the
/// window adapt pass draws the frame already rotated. The compositor then has nothing to rotate,
/// so it can scan the layer out through the display hardware instead of compositing the whole
/// screen on the GPU at every refresh.
namespace Vulkan::PresentRotation {

[[nodiscard]] inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_PRE_ROTATE");
        return value != nullptr && (value[0] == '1' || value[0] == '2');
    }();
    return enabled;
}

/// Quarter turns the frame is drawn with: 0, 1 (ROTATE_90) or 3 (ROTATE_270). Set by the
/// swapchain when it is created, read when the frame is sized and drawn.
inline std::atomic<u32> g_quarter_turns{0};

/// Set while the window adapt pass draws into the presented frame (BlitScreen::DrawToFrame), so
/// screenshots and applet captures into unrotated frames stay unrotated.
inline thread_local bool t_drawing_frame{};

/// DUFOLIUM_PERF_PRE_ROTATE=2 turns the other way (if =1 shows the picture upside down).
[[nodiscard]] inline bool Inverted() {
    static const bool inverted = [] {
        const char* const value = std::getenv("DUFOLIUM_PERF_PRE_ROTATE");
        return value != nullptr && value[0] == '2';
    }();
    return inverted;
}

[[nodiscard]] inline u32 QuarterTurns() {
    return g_quarter_turns.load(std::memory_order_acquire);
}

/// The frame's size for a window of width x height.
[[nodiscard]] inline std::array<u32, 2> FrameSize(u32 width, u32 height) {
    return QuarterTurns() % 2 != 0 ? std::array<u32, 2>{height, width}
                                   : std::array<u32, 2>{width, height};
}

/// matrix (column-major 4x4) with the frame's rotation applied after it, in clip space: the
/// rotation Android's pre-rotation guide applies for ROTATE_90 (+90 degrees about z) and
/// ROTATE_270 (+270 degrees).
[[nodiscard]] inline std::array<f32, 16> Rotate(const std::array<f32, 16>& matrix) {
    const u32 turns = QuarterTurns();
    if (turns == 0 || !t_drawing_frame) {
        return matrix;
    }
    // x' = c*x - s*y, y' = s*x + c*y with (c, s) = (0, 1) for 90 degrees, (0, -1) for 270.
    const f32 s = (turns == 1) != Inverted() ? 1.f : -1.f;
    std::array<f32, 16> out = matrix;
    for (size_t column = 0; column < 4; ++column) {
        const f32 x = matrix[column * 4 + 0];
        const f32 y = matrix[column * 4 + 1];
        out[column * 4 + 0] = -s * y;
        out[column * 4 + 1] = s * x;
    }
    return out;
}

} // namespace Vulkan::PresentRotation
