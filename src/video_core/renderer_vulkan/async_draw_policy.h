// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>

#include "common/common_types.h"

namespace Vulkan {

/// Whether a draw whose graphics pipeline is still building may be skipped (asynchronous
/// shaders) instead of waiting for the build.
/// @param native         The draw comes from a Switch 2 (native Turing macro) program.
/// @param depth_enabled  The depth test is on for the draw.
/// @param depth_only     The draw only updates depth (no fragment color output).
/// @param index_count    Index count of the draw.
/// @param vertex_count   Vertex count of the draw.
/// @param discard_native Let native draws follow the heuristic too (DUFOLIUM_ASYNC_DISCARD=1).
/// @return True when the draw may be skipped.
constexpr bool CanDiscardPendingDraw(bool native, bool depth_enabled, bool depth_only,
                                     u32 index_count, u32 vertex_count,
                                     bool discard_native = false) {
    if (depth_only) {
        return false;
    }
    // Native draws can produce persistent resources, even with depth enabled. They are only
    // skipped when the user opts in (DUFOLIUM_ASYNC_DISCARD=1), trading a possible missing
    // effect for no stall while a new pipeline builds.
    if (native && !discard_native) {
        return false;
    }
    // Preserve the legacy async-shader heuristic.
    return depth_enabled || (index_count > 6 && vertex_count > 6);
}

/// How a native draw with an unbuilt pipeline is handled (the native_async_draws setting).
enum class NativePendingMode { Wait, Bounded, Skip };

/// What to do with a native draw whose pipeline is still building.
enum class NativeDrawAction {
    Wait,      ///< Use the pipeline; the draw waits for the build.
    WaitTimed, ///< Wait for the build up to the remaining budget, then skip if still unbuilt.
    Skip,      ///< Drop the draw.
};

/// @param mode           Wait, Bounded or Skip (DUFOLIUM_ASYNC_DISCARD=1 passes Skip).
/// @param can_discard    The legacy heuristic allows skipping this draw.
/// @param budget_left_us Microseconds left of this frame's wait budget.
/// @param depth_only     The draw only updates depth (no fragment color output).
constexpr NativeDrawAction DecideNativePending(NativePendingMode mode, bool can_discard,
                                               s64 budget_left_us, bool depth_only) {
    if (depth_only) {
        return NativeDrawAction::Wait;
    }
    // A draw the heuristic keeps must be waited for whatever the mode is.
    if (mode == NativePendingMode::Wait || !can_discard) {
        return NativeDrawAction::Wait;
    }
    if (mode == NativePendingMode::Skip || budget_left_us <= 0) {
        return NativeDrawAction::Skip;
    }
    return NativeDrawAction::WaitTimed;
}

/// Whether a draw's color target is under a quarter of the largest one seen and at least 2.2
/// times as wide as tall (or as tall as wide). Games draw menu buttons and panels into such
/// targets once and reuse them, so a skipped draw stays missing until the game redraws it.
/// Downsampled and shadow passes are 16:9 or square and are drawn every frame; waiting for
/// their pipelines holds the command recorder.
constexpr bool IsSmallTarget(u64 width, u64 height, u64 largest_area) {
    if (width * height * 4 >= largest_area) {
        return false;
    }
    const u64 long_side = width > height ? width : height;
    const u64 short_side = width > height ? height : width;
    return long_side * 5 >= short_side * 11;
}

/// Whether a native pipeline's SPIR-V emission is deferred to a worker: only while fewer than
/// `capacity` emissions are pending.
constexpr bool DefersShaderEmission(bool native, size_t pending, size_t capacity) {
    return native && pending < capacity;
}

static_assert(DecideNativePending(NativePendingMode::Bounded, true, 8000, true) ==
              NativeDrawAction::Wait);
static_assert(DecideNativePending(NativePendingMode::Bounded, true, 0, false) ==
              NativeDrawAction::Skip);
static_assert(CanDiscardPendingDraw(false, true, false, 1, 1));
static_assert(CanDiscardPendingDraw(false, false, false, 7, 7));
static_assert(!CanDiscardPendingDraw(false, false, false, 6, 6));
static_assert(CanDiscardPendingDraw(false, true, true, 7, 7) == false);
static_assert(IsSmallTarget(208, 40, 1920 * 1080));
static_assert(IsSmallTarget(240, 94, 1920 * 1080));
static_assert(IsSmallTarget(1472, 282, 1920 * 1080));
static_assert(!IsSmallTarget(960, 540, 1920 * 1080));
static_assert(!IsSmallTarget(480, 270, 1920 * 1080));
static_assert(!IsSmallTarget(512, 512, 1920 * 1080));
static_assert(!IsSmallTarget(1920, 1080, 1920 * 1080));

} // namespace Vulkan
