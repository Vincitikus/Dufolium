// SPDX-FileCopyrightText: Copyright 2026 Dufolium Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <optional>
#include "common/common_types.h"

namespace Common::TitleDefaults {

/// The texture cache and pipeline switches below, resolved at every game start (Resolve, called once
/// the program id is known and before the GPU is made): each comes from the environment when it
/// is set there (the user's env file wins), else from the running title's row in the table (when the device has the RAM that row entry was verified on), else
/// it is the code default. A second game in the same process gets its own values. The readers
/// load the resolved value; the members' initial values are the code defaults.
struct Values {
    s64 scene_draws_wait_us = 0;         ///< DUFOLIUM_SCENE_DRAWS_WAIT_MS * 1000; 0 = off
    bool scene_draws_wait_half = false;  ///< DUFOLIUM_SCENE_DRAWS_WAIT_HALF=1
    std::optional<u64> host_room_mib;    ///< DUFOLIUM_TEST_HOST_ROOM_MIB; unset = default line
    int park_bad_overlap = 0;            ///< DUFOLIUM_TEST_PARK_BAD_OVERLAP (0/1/2)
    u64 park_cap_bytes = u64{512} << 20; ///< DUFOLIUM_TEST_PARK_CAP_MIB (0 or unset: 512)
    u64 keep_sampled_frames = 0;         ///< DUFOLIUM_TEST_TC_KEEP_SAMPLED_FRAMES; 0 = off
    u32 keep_read_mode = 2;              ///< DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN (0/1/2)
    std::optional<u64> boot_link_max;    ///< DUFOLIUM_BOOT_LINK_MAX; unset = the boot builds all
    std::optional<u64> tc_expected_mib;  ///< DUFOLIUM_TC_EXPECTED_MIB; unset = no override
    bool attr_type_mask = false;         ///< DUFOLIUM_PERF_ATTR_TYPE_MASK=1
    bool background_warm = false;        ///< DUFOLIUM_TEST_BACKGROUND_WARM=1
    u64 background_warm_max = 2000;      ///< DUFOLIUM_TEST_BACKGROUND_WARM_MAX (0 or unset: 2000)
    u64 background_warm_mib = 128;       ///< DUFOLIUM_TEST_BACKGROUND_WARM_MIB (0 or unset: 128)
    f32 texture_lod_bias = 0.0f;         ///< DUFOLIUM_TEST_TEXTURE_LOD_BIAS (0 < n <= 4; 0 = off)
};

/// Written only by Resolve (at a game start, no game threads running); read by the switches.
inline Values g_values;

[[nodiscard]] inline const Values& Get() {
    return g_values;
}

/// GPU and worker threads of the running game (GameThreadMark). Resolve warns when it is not 0:
/// the previous game's threads must be joined before the next game resolves.
inline std::atomic<int> g_live_game_threads{0};

/// Held for the life of a game's GPU or worker thread.
class GameThreadMark {
public:
    GameThreadMark() {
        g_live_game_threads.fetch_add(1, std::memory_order_relaxed);
    }
    ~GameThreadMark() {
        g_live_game_threads.fetch_sub(1, std::memory_order_relaxed);
    }
    GameThreadMark(const GameThreadMark&) = delete;
    GameThreadMark& operator=(const GameThreadMark&) = delete;
};

/// Resolves the values for the game being started and logs them (each switch's own echo,
/// plus one line naming the values taken from the title table and from the environment).
void Resolve(u64 program_id);

} // namespace Common::TitleDefaults
