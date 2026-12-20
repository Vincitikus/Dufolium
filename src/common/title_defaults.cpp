// SPDX-FileCopyrightText: Copyright 2026 Dufolium Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstdlib>
#include <string>
#include <string_view>

#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/title_defaults.h"
#include "common/title_key.h"
#include "common/title_path_log.h"

namespace Common::TitleDefaults {

namespace {

struct Entry {
    const char* name;
    const char* value;
};

struct Row {
    TitleKey title;
    std::array<Entry, 13> entries;
};

// The values every verified lap of the title ran with (ground fix, memory, pop-in). They apply on
// every device: verified on the 16 GB test devices (MemTotal 15,140 MiB), untested on smaller
// ones. The environment still overrides each row.
constexpr std::array<Row, 1> kRows{{
    {TitleKey{0x17ab3805a57ee2e5ULL},
     {{{"DUFOLIUM_BOOT_LINK_MAX", "0"},
       {"DUFOLIUM_SCENE_DRAWS_WAIT_MS", "60"},
       {"DUFOLIUM_SCENE_DRAWS_WAIT_HALF", "1"},
       {"DUFOLIUM_TEST_HOST_ROOM_MIB", "1024"},
       {"DUFOLIUM_TEST_PARK_BAD_OVERLAP", "2"},
       {"DUFOLIUM_TEST_PARK_CAP_MIB", "1024"},
       {"DUFOLIUM_TC_EXPECTED_MIB", "1792"},
       {"DUFOLIUM_TEST_TC_KEEP_SAMPLED_FRAMES", "3600"},
       {"DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN", "1"},
       // Merges pipeline keys; DUFOLIUM_PERF_ATTR_TYPE_MASK=0 turns it off.
       {"DUFOLIUM_PERF_ATTR_TYPE_MASK", "1"},
       // Holds finished pipelines until their first draw: measured with 300 on the test devices.
       {"DUFOLIUM_TEST_BACKGROUND_WARM", "1"},
       {"DUFOLIUM_TEST_BACKGROUND_WARM_MAX", "300"},
       // Sampler level bias, a picture trade (softer distant textures).
       // DUFOLIUM_TEST_TEXTURE_LOD_BIAS=0 turns it off.
       {"DUFOLIUM_TEST_TEXTURE_LOD_BIAS", "1"}}}},
}};

} // Anonymous namespace

void Resolve(u64 program_id) {
    const Row* row = nullptr;
    for (const Row& candidate : kRows) {
        if (candidate.title == program_id) {
            row = &candidate;
        }
    }
    if (const int live = g_live_game_threads.load(std::memory_order_relaxed); live != 0) {
        // A second game must resolve only after the previous game's GPU and worker threads are
        // joined: they read these values without a lock.
        LOG_WARNING(Common, "Title default settings resolved with {} GPU/worker thread(s) of a "
                            "previous game still running",
                    live);
    }
    const u64 ram_mib = Common::GetMemInfo().TotalPhysicalMemory >> 20;
    std::string from_table;
    std::string from_env;
    // The environment's value when set, else the row's, else nullptr (the code default).
    const auto value_of = [&](const char* name) -> const char* {
        if (const char* const env = std::getenv(name)) {
            from_env += fmt::format(" {}={} (env)", name, env);
            return env;
        }
        if (row != nullptr) {
            for (const Entry& entry : row->entries) {
                if (std::string_view{entry.name} == name) {
                    from_table += fmt::format(" {}={} (table)", name, entry.value);
                    return entry.value;
                }
            }
        }
        return nullptr;
    };

    Values v;
    {
        const char* const value = value_of("DUFOLIUM_SCENE_DRAWS_WAIT_MS");
        const s64 ms = value != nullptr ? std::strtoll(value, nullptr, 10) : 0;
        if (ms > 0) {
            LOG_INFO(Render_Vulkan, "Scene draws wait up to {} ms for their pipeline "
                                    "(DUFOLIUM_SCENE_DRAWS_WAIT_MS)", ms);
        } else {
            LOG_INFO(Render_Vulkan, "Scene draws wait: off (default)");
        }
        v.scene_draws_wait_us = ms > 0 ? ms * 1000 : 0;
    }
    {
        const char* const value = value_of("DUFOLIUM_SCENE_DRAWS_WAIT_HALF");
        v.scene_draws_wait_half = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan, "Scene draws wait on half-size targets: {}",
                 v.scene_draws_wait_half ? "on (DUFOLIUM_SCENE_DRAWS_WAIT_HALF=1)" : "off (default)");
    }
    {
        const char* const value = value_of("DUFOLIUM_TEST_HOST_ROOM_MIB");
        if (value != nullptr && value[0] != '\0') {
            v.host_room_mib = std::strtoull(value, nullptr, 10);
            LOG_INFO(HW_GPU,
                     "Host room line: {} MiB (DUFOLIUM_TEST_HOST_ROOM_MIB, a test; default {})",
                     *v.host_room_mib, 1536);
        }
    }
    {
        const char* const value = value_of("DUFOLIUM_TEST_PARK_BAD_OVERLAP");
        v.park_bad_overlap =
            value != nullptr && (value[0] == '1' || value[0] == '2') ? value[0] - '0' : 0;
        LOG_INFO(HW_GPU,
                 "Park dropped bad-overlap GPU-written images: {} (DUFOLIUM_TEST_PARK_BAD_OVERLAP="
                 "0/1/2; cap DUFOLIUM_TEST_PARK_CAP_MIB, default 512; a frame "
                 "DUFOLIUM_TEST_PARK_FRAME_MIB, default 64)",
                 v.park_bad_overlap == 0   ? "off (default)"
                 : v.park_bad_overlap == 1 ? "read ones"
                                           : "all");
    }
    {
        const char* const value = value_of("DUFOLIUM_TEST_PARK_CAP_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        v.park_cap_bytes = (mib != 0 ? mib : 512) << 20;
    }
    {
        const char* const value = value_of("DUFOLIUM_TEST_TC_KEEP_SAMPLED_FRAMES");
        v.keep_sampled_frames = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        LOG_INFO(HW_GPU, "Collector: age passes leave images used in the last {} frames "
                         "(DUFOLIUM_TEST_TC_KEEP_SAMPLED_FRAMES; 0 = off, default)",
                 v.keep_sampled_frames);
    }
    {
        const char* const value = value_of("DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN");
        v.keep_read_mode = value != nullptr && value[0] >= '0' && value[0] <= '2'
                               ? static_cast<u32>(value[0] - '0')
                               : 2U;
        LOG_INFO(HW_GPU, "Keep read GPU-written images that can't be downloaded: {}",
                 v.keep_read_mode == 1   ? "on, all of them (DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN=1)"
                 : v.keep_read_mode == 2 ? "on, only at keys seen read while lost (default; "
                                           "DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN=0 turns it off)"
                                         : "off (DUFOLIUM_TEST_KEEP_READ_GPU_WRITTEN=0)");
    }
    {
        // Not a number (or unset): the boot builds all records.
        const char* const value = value_of("DUFOLIUM_BOOT_LINK_MAX");
        if (value != nullptr && value[0] >= '0' && value[0] <= '9') {
            v.boot_link_max = std::strtoull(value, nullptr, 10);
        }
    }
    {
        const char* const value = value_of("DUFOLIUM_TC_EXPECTED_MIB");
        if (value != nullptr) {
            v.tc_expected_mib = std::strtoull(value, nullptr, 10);
        }
    }
    {
        // On for the titles whose row names it; DUFOLIUM_PERF_ATTR_TYPE_MASK=0 turns it off
        // there, =1 turns it on for any title.
        const bool from_environment = std::getenv("DUFOLIUM_PERF_ATTR_TYPE_MASK") != nullptr;
        const char* const value = value_of("DUFOLIUM_PERF_ATTR_TYPE_MASK");
        v.attr_type_mask = value != nullptr && value[0] == '1';
        LOG_INFO(Render_Vulkan,
                 "Attribute types of attributes the vertex program doesn't load: {}",
                 v.attr_type_mask
                     ? (from_environment
                            ? "left out of the pipeline key: on (DUFOLIUM_PERF_ATTR_TYPE_MASK=1)"
                            : "left out of the pipeline key: on (title default)")
                     : (from_environment
                            ? "in the pipeline key: off (DUFOLIUM_PERF_ATTR_TYPE_MASK=0)"
                            : "in the pipeline key: off (default)"));
    }
    {
        // On for the titles whose row names it; DUFOLIUM_TEST_BACKGROUND_WARM=0 turns it off
        // there, =1 turns it on for any title (then 2000 pipelines unless _MAX says otherwise).
        const bool from_environment = std::getenv("DUFOLIUM_TEST_BACKGROUND_WARM") != nullptr;
        const char* const value = value_of("DUFOLIUM_TEST_BACKGROUND_WARM");
        v.background_warm = value != nullptr && value[0] == '1';
        const auto number = [&](const char* name, u64 fallback) {
            const char* const text = value_of(name);
            const u64 parsed = text != nullptr ? std::strtoull(text, nullptr, 10) : 0;
            return parsed != 0 ? parsed : fallback;
        };
        v.background_warm_max = number("DUFOLIUM_TEST_BACKGROUND_WARM_MAX", 2000);
        v.background_warm_mib = number("DUFOLIUM_TEST_BACKGROUND_WARM_MIB", 128);
        if (v.background_warm) {
            LOG_INFO(Render_Vulkan,
                     "Background warm-up of skipped cached pipelines: {}, up to {} pipelines and "
                     "{} MiB of captured state, older sessions' first",
                     from_environment ? "on (DUFOLIUM_TEST_BACKGROUND_WARM=1)"
                                      : "on (title default)",
                     v.background_warm_max, v.background_warm_mib);
        } else {
            LOG_INFO(Render_Vulkan,
                     "Background warm-up of skipped cached pipelines: {}, 64 pipelines and 16 MiB "
                     "in the file's order",
                     from_environment ? "off (DUFOLIUM_TEST_BACKGROUND_WARM=0)" : "off (default)");
        }
    }
    {
        // On for the titles whose row names it; DUFOLIUM_TEST_TEXTURE_LOD_BIAS=0 turns it off
        // there, =<n> (above 0, at most 4) sets it for any title.
        const bool from_environment = std::getenv("DUFOLIUM_TEST_TEXTURE_LOD_BIAS") != nullptr;
        const char* const value = value_of("DUFOLIUM_TEST_TEXTURE_LOD_BIAS");
        const f32 parsed = value != nullptr ? std::strtof(value, nullptr) : 0.0f;
        v.texture_lod_bias = parsed > 0.0f && parsed <= 4.0f ? parsed : 0.0f;
        if (v.texture_lod_bias != 0.0f) {
            LOG_INFO(Render_Vulkan,
                     "Texture level bias: +{:.2f} on every game sampler that reads mip levels: {} "
                     "(the picture changes)",
                     v.texture_lod_bias,
                     from_environment ? "on (DUFOLIUM_TEST_TEXTURE_LOD_BIAS)"
                                      : "on (title default)");
        } else {
            LOG_INFO(Render_Vulkan, "Texture level bias: {}",
                     from_environment ? "off (DUFOLIUM_TEST_TEXTURE_LOD_BIAS=0)" : "off (default)");
        }
    }
    g_values = v;
    if (row != nullptr) {
        DUFOLIUM_TITLE_PATH_ENGAGED("title default settings");
    }
    LOG_INFO(Common, "Title default settings:{}{}; device RAM {} MiB",
             from_table.empty() && from_env.empty() ? std::string{" none (code defaults)"}
                                                    : from_table,
             from_env, ram_mib);
}

} // namespace Common::TitleDefaults
