// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <optional>
#include <span>
#include <string>
#include <vector>

#include "common/common_types.h"
#include "core/loader/realtime_step.h"

namespace FileSys::FrameRateTable {

/// A game's frame rate table, in its answers folder (answers/<title ID>/): builtin-frame_rate.txt
/// (shipped with the APK, copied there at start) and frame_rate.txt (this device's own, whose
/// entries replace the shipped ones of the same name). Each entry is a change to the game's code
/// that makes its logic follow real time instead of counting frames (Dynamic FPS), listed in the
/// game's Add-Ons, where it can be turned off.
///
///   # comment
///   patch <name>                  starts an entry (the Add-Ons name)
///   module <name>                 the module it changes (default main)
///   build <build id>              only this build of the module (default: any)
///   write <offset> <bytes> [expect <bytes>] [cave]
///                                 bytes at a module offset; expect: the bytes there first; cave:
///                                 into the zero padding after the code (executable)
///   state <offset> <size>         zero-filled BSS the code keeps its state in (checked)
///   replaces <name>               an entry or built-in this one contains (skipped after it)
///   find <label> [after <label> <from>..<to>] = <term>; <term>; ...
///                                 one instruction word, found by its neighbours; it must match
///                                 exactly once in the module's code (or the window after the
///                                 other label). Terms: <word>[/<mask>] at the word itself,
///                                 @<delta> <word>[/<mask>] at a word before or after it,
///                                 @<from>..<to> <word>[/<mask>] at any word in that range.
///   put <label> <delta> <word> [keep <mask>]
///                                 writes a word at a found one (keep: bits taken from the old)
///   swap-interval free            the game picks its own frame pacing: the vsync pacing doesn't
///                                 hold its swap interval
///   realtime-step call <offset> hash <hash> register <n> cave <offset> state <offset> units <n>
///                                 the game's frame step follows the host clock (realtime_step.h):
///                                 the instruction at `call` (checked by RealtimeStepHash, never
///                                 stored) computes the step into s<register>; a generated routine
///                                 in the padding at `cave` runs it and returns the step the
///                                 emulator writes to the BSS word at `state` each present, in the
///                                 game's units (`units` per second, decimal). Numbers only; an
///                                 entry with it has no write, find, put or state lines.
///   enable-env <VARIABLE>         applied (and listed in Add-Ons) only while it is "1"
///   end                           ends the entry
///
/// Numbers are hexadecimal (offsets, words, masks, bytes, hashes) except deltas, sizes, registers
/// and units, which are decimal (or 0x). An entry with any problem is skipped whole, with a log
/// line.
struct Term {
    s32 from{};
    s32 to{};
    u32 value{};
    u32 mask{0xFFFFFFFF};
};

struct Find {
    std::string label;
    std::string after; ///< Empty: the whole code segment
    s32 after_from{};
    s32 after_to{};
    std::vector<Term> terms; ///< terms[0] is the anchor (from = to = 0)
};

struct Put {
    std::string label;
    s32 delta{};
    u32 value{};
    u32 keep{};
};

struct Write {
    u64 offset{};
    std::vector<u8> bytes;
    std::vector<u8> expect;
    bool cave{};
};

struct Entry {
    std::string name;
    std::string module{"main"};
    std::string build_id; ///< Upper-case hex without trailing zeros, empty for any
    std::vector<Write> writes;
    std::vector<Find> finds;
    std::vector<Put> puts;
    u64 state_offset{};
    u64 state_size{};
    std::string replaces;
    bool free_swap_interval{};
    std::optional<Loader::RealtimeStepHook> realtime_step;
    std::string enable_env; ///< Applied and listed only while this variable is "1"
    std::string source;     ///< The file it came from
};

/// Whether the entry stays off: its enable-env variable isn't "1".
[[nodiscard]] bool OptedOut(const Entry& entry);

/// The entries of `title_id`'s table (shipped ones first, replaced by the device's of the same
/// name). Read once per title and cached.
[[nodiscard]] std::vector<Entry> Load(u64 title_id);

/// The module's image as PatchNSO sees it: the NSO header's segments, then the module memory
/// (text at its location, then rodata, data and BSS).
struct ModuleImage {
    std::span<u8> memory;  ///< From the module's start, BSS included
    u64 text_offset{};
    u64 text_size{};
    u64 rodata_offset{};
    u64 bss_offset{};      ///< data offset + data size
    u64 bss_size{};
};

struct Result {
    std::vector<std::string> applied;
    bool free_swap_interval{};
    u64 realtime_step_state{}; ///< Module offset of the step's BSS word, 0 when none applied
    float realtime_step_units{};
};

/// Applies `title_id`'s entries for `module` (build `build_id`), except those named in
/// `disabled` (the game's disabled Add-Ons) and those an applied one replaces.
Result Apply(u64 title_id, std::string_view module, std::string_view build_id,
             const ModuleImage& image, std::span<const std::string> disabled);

} // namespace FileSys::FrameRateTable
