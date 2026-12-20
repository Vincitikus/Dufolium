// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <span>
#include <string>

#include "common/common_types.h"

namespace Loader {

/// Real-time step. A game moves its world by a step it computes each frame. A hook names the
/// instruction that computes it; the loader turns that instruction into a call to a short routine
/// of ours that runs it, then returns the step the emulator wrote (once there is one). The
/// emulator times the game's presents with the host's steady clock and writes the step each
/// present (nx2_gsv.h WriteRealtimeStep), so the game follows real time at any frame rate and no
/// CPU clock or speed setting can speed it up or slow it down.
///
/// A hook holds numbers only (the per-game answers content rule): no bytes of the game. The
/// instruction it names is checked by a hash and copied from the loaded module. Hooks come from
/// the game's frame rate table (core/file_sys/frame_rate_table.h, `realtime-step`).
struct RealtimeStepHook {
    u32 call_site{};        ///< module offset of the instruction that computes the step
    u64 instruction_hash{}; ///< RealtimeStepHash of that instruction word
    u32 step_register{};    ///< the s register it writes (a single-precision step)
    u32 routine{};          ///< module offset of free executable padding after .text (28 bytes)
    u32 state{};            ///< module offset of a free BSS word for the f32 step
    float units_per_second{}; ///< the game's step for one second of real time
};

/// FNV-1a over the instruction word's four bytes, salted with the call site.
[[nodiscard]] constexpr u64 RealtimeStepHash(u32 instruction, u32 call_site) {
    u64 hash = 0xcbf29ce484222325ULL ^ call_site;
    for (u32 i = 0; i < 4; ++i) {
        hash = (hash ^ ((instruction >> (i * 8)) & 0xFF)) * 0x100000001b3ULL;
    }
    return hash;
}

/// The module's layout the hook must fit (module offsets).
struct RealtimeStepBounds {
    u64 text_end{};       ///< end of .text
    u64 executable_end{}; ///< end of the executable padding after it (page end or rodata start)
    u64 bss_start{};
    u64 bss_end{};
};

/// The routine's size in bytes.
inline constexpr u32 RealtimeStepRoutineSize = 7 * 4;

/// Checks the hook against `module_image` (module offset 0 first) and, when it fits, writes the
/// routine and the call. Returns an empty string, or why it wasn't applied (nothing written).
std::string ApplyRealtimeStep(const RealtimeStepHook& hook, const RealtimeStepBounds& bounds,
                              std::span<u8> module_image);

} // namespace Loader
