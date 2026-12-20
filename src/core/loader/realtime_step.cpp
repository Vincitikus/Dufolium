// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstring>

#include "core/loader/realtime_step.h"

namespace Loader {
namespace {

u32 ReadWord(std::span<const u8> image, size_t offset) {
    u32 value;
    std::memcpy(&value, image.data() + offset, sizeof(value));
    return value;
}

void WriteWord(std::span<u8> image, size_t offset, u32 value) {
    std::memcpy(image.data() + offset, &value, sizeof(value));
}

/// Whether `instruction` writes a single-precision s register (FP data processing, type 00) and
/// that register is `rd`. The routine runs it unchanged, so it must not depend on its address.
bool IsSinglePrecisionOp(u32 instruction, u32 rd) {
    return (instruction & 0xFF200000U) == 0x1E200000U && (instruction & 0x1FU) == rd;
}

} // Anonymous namespace

std::string ApplyRealtimeStep(const RealtimeStepHook& hook, const RealtimeStepBounds& bounds,
                              std::span<u8> module_image) {
    const u64 routine_end = u64{hook.routine} + RealtimeStepRoutineSize;
    if (hook.call_site % 4 != 0 || u64{hook.call_site} + 4 > bounds.text_end ||
        u64{hook.call_site} + 4 > module_image.size() || hook.routine % 4 != 0 ||
        hook.routine < bounds.text_end || routine_end > bounds.executable_end ||
        routine_end > module_image.size() || hook.state % 4 != 0 ||
        hook.state < bounds.bss_start || u64{hook.state} + 4 > bounds.bss_end ||
        u64{hook.state} + 4 > module_image.size() || hook.step_register > 31) {
        return "hook outside the module's text, padding or BSS";
    }
    const u32 instruction = ReadWord(module_image, hook.call_site);
    if (RealtimeStepHash(instruction, hook.call_site) != hook.instruction_hash ||
        !IsSinglePrecisionOp(instruction, hook.step_register)) {
        return "the step instruction is not the expected one (a mod or another patch?)";
    }
    if (!std::all_of(module_image.begin() + hook.routine, module_image.begin() + routine_end,
                     [](u8 byte) { return byte == 0; })) {
        return "the routine's padding is in use";
    }
    if (!std::all_of(module_image.begin() + hook.state, module_image.begin() + hook.state + 4,
                     [](u8 byte) { return byte == 0; })) {
        return "the step's BSS word is in use";
    }
    // The game's instruction ; adrp x16, state page ; ldr s16, [x16, state] ; fcmp s16, #0.0 ;
    // b.le ret (none written yet) ; fmov s<step>, s16 ; ret. x16 and s16 are free across a call.
    const u32 adrp_from = hook.routine + 4;
    const u32 pages = ((hook.state & ~0xFFFU) - (adrp_from & ~0xFFFU)) >> 12;
    const std::array<u32, RealtimeStepRoutineSize / 4> routine{
        instruction,
        0x90000000U | ((pages & 3U) << 29) | (((pages >> 2) & 0x7FFFFU) << 5) | 16U,
        0xBD400000U | (((hook.state & 0xFFFU) >> 2) << 10) | (16U << 5) | 16U,
        0x1E202208U,
        0x5400004DU,
        0x1E204200U | hook.step_register,
        0xD65F03C0U,
    };
    for (size_t i = 0; i < routine.size(); ++i) {
        WriteWord(module_image, hook.routine + i * 4, routine[i]);
    }
    WriteWord(module_image, hook.call_site,
              0x94000000U | (((hook.routine - hook.call_site) >> 2) & 0x03FFFFFFU)); // bl
    return {};
}

} // namespace Loader
