// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Android has no way to pass environment variables to an app, so the DUFOLIUM_* diagnostic
// switches are read from <external files dir>/env.txt, one KEY=VALUE per line ('#' starts a
// comment).
// Several switches are read by static initializers, so this runs before them.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <android/log.h>

namespace {

std::string PackageName() {
    char name[256]{};
    if (FILE* file = std::fopen("/proc/self/cmdline", "rb")) {
        const size_t n = std::fread(name, 1, sizeof(name) - 1, file);
        name[n] = '\0';
        std::fclose(file);
    }
    // A process of the app may carry a ":service" suffix.
    if (char* colon = std::strchr(name, ':')) {
        *colon = '\0';
    }
    return name;
}

std::string Trim(const std::string& s) {
    const size_t begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return {};
    }
    const size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}

// Switches were renamed to DUFOLIUM_*. Old names in env.txt still work: each maps to its new
// name unless env.txt also sets the new name. The old prefixes are split so the rename script
// leaves them alone.
std::string NewSwitchName(const std::string& key) {
    static const char* const old_prefixes[] = {"EDEN" "_NX2_", "EDEN" "_DUF_", "EDEN" "_",
                                               "EGLANTINE" "_"};
    for (const char* prefix : old_prefixes) {
        const size_t length = std::strlen(prefix);
        if (key.size() > length && key.compare(0, length, prefix) == 0) {
            return "DUFOLIUM_" + key.substr(length);
        }
    }
    return {};
}

__attribute__((constructor(101))) void LoadEnvFile() {
    const std::string package = PackageName();
    if (package.empty()) {
        return;
    }
    const std::string env_path = "/storage/emulated/0/Android/data/" + package + "/files/env.txt";
    std::vector<std::pair<std::string, std::string>> old_names;
#ifdef DUFOLIUM_RELEASE_BUILD
    // Public release: test switches from a file never apply; the built-in defaults below do.
    static_cast<void>(env_path);
#else
    if (FILE* file = std::fopen(env_path.c_str(), "r")) {
        char buffer[1024];
        while (std::fgets(buffer, sizeof(buffer), file) != nullptr) {
            std::string line = Trim(buffer);
            if (line.empty() || line[0] == '#') {
                continue;
            }
            const size_t eq = line.find('=');
            if (eq == std::string::npos || eq == 0) {
                continue;
            }
            const std::string key = Trim(line.substr(0, eq));
            const std::string value = Trim(line.substr(eq + 1));
            setenv(key.c_str(), value.c_str(), 1);
            __android_log_print(ANDROID_LOG_WARN, "YuzuNative", "env.txt: %s=%s", key.c_str(),
                                value.c_str());
            if (std::string new_key = NewSwitchName(key); !new_key.empty()) {
                old_names.emplace_back(std::move(new_key), value);
            }
        }
        std::fclose(file);
    }
#endif
    for (const auto& [new_key, value] : old_names) {
        setenv(new_key.c_str(), value.c_str(), 0);
    }

    // Turnip's LRZ culls with stale data in a game's shadow maps (checkerboard holes), and
    // Turnip reads TU_DEBUG only when Vulkan starts. Qualcomm's own driver ignores TU_DEBUG.
    // DUFOLIUM_LRZ_WORKAROUND=0 keeps LRZ on.
    const char* lrz_workaround = std::getenv("DUFOLIUM_LRZ_WORKAROUND");
    if (lrz_workaround == nullptr || lrz_workaround[0] != '0') {
        const char* tu_debug = std::getenv("TU_DEBUG");
        std::string value = tu_debug != nullptr ? tu_debug : "";
        if (value.find("nolrz") == std::string::npos) {
            value += value.empty() ? "nolrz" : ",nolrz";
            setenv("TU_DEBUG", value.c_str(), 1);
            __android_log_print(ANDROID_LOG_WARN, "YuzuNative", "default: TU_DEBUG=%s",
                                value.c_str());
        }
    }

    const std::string mesa_cache_dir =
        "/storage/emulated/0/Android/data/" + package + "/files/mesa_cache";
    const auto set_default = [&](const char* key, const std::string& value) {
        if (std::getenv(key) != nullptr) {
            return;
        }
        setenv(key, value.c_str(), 0);
        __android_log_print(ANDROID_LOG_WARN, "YuzuNative", "default: %s=%s", key, value.c_str());
    };
    set_default("MESA_SHADER_CACHE_DIR", mesa_cache_dir);
    set_default("MESA_SHADER_CACHE_DISABLE", "false");
    set_default("MESA_DISK_CACHE_SINGLE_FILE", "1");
    // Mesa's default cap is 1 GB. The test runs all set 4G, so users get the same headroom
    // instead of evicting warm entries (and stuttering) once a game's cache outgrows the default.
    set_default("MESA_SHADER_CACHE_MAX_SIZE", "4G");

    // The performance switches every measured run has had on, with the values those runs used:
    // without them a clean install ran the town at about a quarter of the measured speed. A line
    // in env.txt still overrides each (KEY=0 turns one off). The global memory switches change
    // the shaders built, so the shipped tables and caches belong to exactly these values.
    static constexpr std::pair<const char*, const char*> performance_defaults[] = {
        {"DUFOLIUM_PERF_HOIST_GMEM_ROUTES", "2"},
        {"DUFOLIUM_PERF_SHARE_GMEM_ROUTES", "1"},
        {"DUFOLIUM_PERF_GMEM_ACCESS_CANDIDATES", "1"},
        {"DUFOLIUM_PERF_GMEM_LEAN", "1"},
        {"DUFOLIUM_PERF_GMEM_ROUTE_GUARDS", "1"},
        {"DUFOLIUM_PERF_POLL_DRAIN", "2"},
        {"DUFOLIUM_PERF_EVENT_WAKE", "1"},
        {"DUFOLIUM_PERF_HANDLER_NO_DRAIN", "1"},
        {"DUFOLIUM_PERF_SUBMIT_USAGE", "1"},
        {"DUFOLIUM_PERF_PREPASS_UPLOADS", "1"},
        {"DUFOLIUM_PERF_WFI_KEEP_PASS", "1"},
        {"DUFOLIUM_PERF_WFI_NO_QUERY_BARRIER", "1"},
        {"DUFOLIUM_PERF_NCE_RUNS", "1"},
        {"DUFOLIUM_PERF_IMAGE_RECYCLE", "1"},
        {"DUFOLIUM_PERF_TICK_EARLY_OUT", "1"},
        {"DUFOLIUM_PERF_VB_NULL_CLEAN", "1"},
        {"DUFOLIUM_PERF_FENCE_NO_GATHER", "1"},
        {"DUFOLIUM_PERF_NCE_REPROTECT_LATE", "1"},
        // Colour images with only their own view format (keeps framebuffer compression).
        {"DUFOLIUM_PERF_EXACT_VIEW_FORMATS", "1"},
        {"DUFOLIUM_PERF_STORAGE_SYNC_MEMO", "1"},
        {"DUFOLIUM_BIND_MEMO", "2"},
        // 4 idle mesh-emulation arenas (2 while MemAvailable is under 1024 MiB, 128 MiB band);
        // =2 or =0 keeps the old 2.
        {"DUFOLIUM_TEST_MESH_IDLE_ARENAS", "4"},
        // Back runs plain 3D method entries in one loop (RING_RUN_LOOP) and the draw reuses
        // PrepareDraw's pipeline (PIPELINE_ONCE): O2 B299 5+5 fwd -0.52, back flat.
        {"DUFOLIUM_PERF_RING_RUN_LOOP", "1"},
        {"DUFOLIUM_PERF_PIPELINE_ONCE", "1"},
        // General memory and boot set, measured pass/flat on both Odins: separate heap maps drop
        // only their overshoot, shader infos are freed on the GPU thread, and the boot builds the
        // pipelines the last 2 sessions used. KEY=0 turns one off.
        {"DUFOLIUM_TEST_HEAP_DROP_BATCH", "1000"},
        {"DUFOLIUM_TEST_SHADER_FREE_ON_GPU", "1"},
        {"DUFOLIUM_TEST_USED_SESSIONS", "2"},
        // Crash guards for the kernel's mapping limit, on in every device build since 12-14:
        // separate heap maps are dropped when fewer than 15530 mappings are left under the
        // limit, and a page protection that fails for want of mappings frees separate-heap maps
        // and tries again instead of stopping the process. Both stay idle far from the limit
        // (O2 town 3+3 12-17: the drop never fired, flat). KEY=0 turns one off.
        {"DUFOLIUM_PERF_HEAP_REAL_MAPS", "15530"},
        {"DUFOLIUM_PERF_PROTECT_SURVIVE", "1"},
        // A GPU-tracked page whose separate heap mapping was evicted is mapped back in the NCE
        // fault handler instead of faulting again forever while the GPU thread waits. On in
        // every device build since 12-14; idle unless a page was evicted (O2 town 3+3 12-17:
        // ~470k checks per lap, 0 pages mapped back, flat). =0 turns it off.
        {"DUFOLIUM_NCE_FAULT_MAP", "1"},
        // Five memory trims, measured together (O1 3+3 12-17, all games in theory: renderer
        // code, no title scope): kgsl peak -490 MiB (4340 vs 4830, A/A spread 196), fps flat
        // (fwd 36.90 vs 37.27, back 27.90 vs 27.80, inside the A/A), 0 kills. Each =0 turns
        // its trim off.
        {"DUFOLIUM_TEST_LAZY_RAW_IMAGES", "1"},
        // Mesh arenas back at 64 MiB (the size before this trim): at 16 MiB a submission
        // needing more loses the mesh workgroups that do not fit (the distribution pass
        // dispatches only what fits, emit_spirv_mesh.cpp); 140 of 166 laps on 12-19 needed
        // 16-20 MiB, play reached 33 and 51 MiB.
        {"DUFOLIUM_TEST_MESH_ARENA_MIB", "64"},
        {"DUFOLIUM_TEST_FXAA_ONE_TARGET", "1"},
        {"DUFOLIUM_TEST_SCRATCH_KEEP_MIB", "16"},
        {"DUFOLIUM_TEST_DESCRIPTOR_TABLE_EXACT", "1"},
        // Three general renderer guards (all games in theory, no title scope),
        // O2 3+3 12-17 21:33: flat (fwd/back +0.13/+0.13 inside the A/A 1.0/1.0), hitches equal,
        // kgsl +51 inside 470, 0 kills. CLEAR_WRITES_TARGET stops ~18.8k dropped uploads of
        // targets a clear does not write per 600 frames; the other two never fired in town
        // (12-17 rule: general guards that do not fire flip after an O2 3+3 with no regression).
        // Each =0 turns its guard off.
        {"DUFOLIUM_TEST_MESH_HOLD_BUFFERS", "1"},
        {"DUFOLIUM_TEST_REBIND_AFTER_SUBMIT", "1"},
        {"DUFOLIUM_TEST_CLEAR_WRITES_TARGET", "1"},
        // Buffer cache pool blocks of 1 MiB instead of 4 (general memory change, all games in
        // theory): O1 3+3 twice (12-16, ev BP1-1216 / BP1R-1216) kgsl peak -197 / -200 MiB, fwd
        // -1.6 / -0.9 ms; O2 3+3 (ev BP1O2-1216) kgsl peak -86 (inside the A/A 141), fwd/back
        // -0.4/-0.4, 0 kills. =4 restores the old size.
        {"DUFOLIUM_TEST_BUFFER_POOL_BLOCK_MIB", "1"},
        // Uniform compare in place, no scratch copy (general CPU change, all games in theory):
        // O1 3+3 flat with no regression (ev UCIP-1216-2029, fwd/back +0.1 inside A/A 2,
        // PSS -44 MiB); O2 3+3 area loads (ev UCIP-O2-1217b) hitches at or under the control,
        // 0 kills vs 1 in the control. =0 turns it off.
        {"DUFOLIUM_PERF_UBO_COMPARE_IN_PLACE", "1"},
        // Read-only storage buffers marked NonWritable in graphics SPIR-V (general shader change,
        // all games in theory): O2 3+3 12-13 >50 ms median 55 -> 29; O1 equal-cache rerun 12-14
        // (O1M/ro-chain.sh) fwd +0.9 fps, back +0.4 fps, >50 ms -7 and >100 ms -5 per lap; town
        // pictures same (12-17 SX/SO pair). It has its own cache_version term: an install that
        // did not have it set rebuilds its pipelines once. =0 turns it off.
        {"DUFOLIUM_TEST_SSBO_NONWRITABLE", "1"},
        // Neutral pipeline records (universal tables): records with no device data load as this
        // device's key and new records save neutral. Records of any other stamp are no longer
        // loaded or saved (code default since 12-20, no switch); RECORDS_NEUTRAL=2 is verify
        // mode (nothing recorded).
        {"DUFOLIUM_RECORDS_NEUTRAL", "1"},
        // Env-only switches flipped to defaults 12-19 (general renderer changes, all games in
        // theory, no title scope). Each names its ledger row; =0 turns one off.
        // Bindless handle tables read at a per-invocation index bound as a descriptor array
        // O2 12-06 row 4501 win, 0 fallback draws/s vs 500-612/s, water blocks
        // gone; never fires on the other titles checked (rows 4507, 4516). It has a
        // cache_version term: an install that ran without it rebuilds its pipelines once.
        {"DUFOLIUM_HANDLE_TABLE_ARRAYS", "1"},
        // Large sparse arrays and block-compressed images backed by sparse block: textures
        // terrain that was unbacked (O1 12-06 row 4062 visual win); never fires on the other
        // titles checked (rows 4064, 4111: flat).
        {"DUFOLIUM_SPARSE_ARRAY_TILES", "1"},
        // Equal and mask acquires decided on the settled release word instead of a drain:
        // O2 12-02 2+2 row 3052 lean win (-0.35/-0.40 ms), O2 3+3 row 3067 flat with the
        // counter firing (no regression); O1 12-13 row 5298 never fires (0 acquires, flat).
        // A general guard that does not fire is not a loss (12-17 rule).
        {"DUFOLIUM_PERF_ACQUIRE_SETTLED", "1"},
        // Memory switches from the stack that won on O1 (MFZ50 vs control 5v5, ledger row 6134:
        // RAM+swap -640 MiB, physical -1.5 GB, kills 0/20 vs 5/26; without page-out, row 6135,
        // no frame-time cost). Each one's use counter fires every lap on both Odins (verdict
        // rows 6185-6192). General memory changes, all games in theory, no title scope.
        // =0 turns one off (RECORDS_PACK_S: =off).
        {"DUFOLIUM_TEST_HOLE_RUNS_AS_ZERO", "1"},
        {"DUFOLIUM_TEST_ZERO_WRITES_INTO_HOLES", "1"},
        {"DUFOLIUM_TEST_PAGE_PUNCH", "1"},
        {"DUFOLIUM_TEST_DROP_UNMAPPED_BUFFERS", "1"},
        {"DUFOLIUM_TEST_STAGING_ROUND_MIB", "16"},
        {"DUFOLIUM_TEST_DESCRIPTOR_IDLE_TRIM_S", "30"},
        {"DUFOLIUM_TEST_DESCRIPTOR_POOL_SETS", "16"},
        {"DUFOLIUM_TEST_RECORDS_PACK_S", "120"},
        // Precache compute builds on a side device destroyed after the precache (falls back
        // to the main device if it can't be made): O2 12-19 row 6140 flat, RAM+swap -243 MiB,
        // side device kgsl -231 MiB at the destroy, no speed or stutter cost, 0 kills.
        {"DUFOLIUM_TEST_PRECACHE_SIDE_DEVICE", "1"},
        // Shared fonts decoded straight into the kernel's font shared memory: the two font
        // services no longer each hold their own zero-filled 17 MiB host copy (34 MiB less host
        // memory). General HLE change, all games in theory, no title scope. Ledger row 6365 win
        // (direct reading: "host copy 0" in every on log, O1 MX-1/2 and O2 play-env laps with no
        // regression, picture scan pass). =0 turns it off.
        {"DUFOLIUM_TEST_SHARED_FONT_ONE_COPY", "1"},
        // Macro memo compaction moves the live records down inside the arena instead of copying
        // them to a second arena kept for its capacity: 16 MiB less held (the kept second arena).
        // General GPU-side change, all games in theory, no title scope. Ledger MMI verdict win
        // (O2 MMI-1/2: "second arena 0 KiB" both laps, frames/kills/kgsl inside 4 controls,
        // pictures pass). =0 turns it off.
        {"DUFOLIUM_TEST_MACRO_MEMO_IN_PLACE", "1"},
        // Mesh emulation: every submission writes one shared 64 MiB output buffer instead of an
        // arena of its own (64-192 MiB less held). General mesh-emulation change, all games in
        // theory, no title scope. Ledger MSH verdict win (O2 MSH-2/3 vs PZM-1/2: arena peak line
        // held 64 MiB in every reading vs 128-256; largest submission 17.2 MiB fits; frames,
        // kills, pictures inside 4 controls). =0 turns it off.
        {"DUFOLIUM_TEST_MESH_SHARED_ARENA", "1"},
        // Mesh emulation arenas fall back every 10 s to the largest output asked for in that
        // window plus a quarter, instead of keeping their grown size. Acts only when the shared
        // arena is off (MESH_SHARED_ARENA=0). General mesh-emulation change, all games in theory,
        // no title scope. Ledger PAS verdict flat with no regression (row 6366, arena readings:
        // largest cut 16 MiB, inside the O2 floor). =0 turns it off.
        {"DUFOLIUM_TEST_MESH_ARENA_SHRINK_S", "10"},
        // Buffer cache collects unused buffers above 384 MiB and aggressively above 768 MiB, for
        // every title (native-tiling titles too), instead of the device-derived targets. General
        // buffer-cache change, all games in theory, no title scope. Ledger BCO verdict flat with no
        // regression (O2 BCO-1/2 = off vs 5 PZD controls on 1220c: physical, kgsl, frames, >100 ms,
        // kills, pictures all inside the O2 floor). =0 turns it off.
        {"DUFOLIUM_TEST_BUFFER_CACHE_MIB", "384"},
        // Parked copies held in process memory are packed losslessly on a Background worker
        // (PARK_PACK) as Zstandard level 3 (PARK_PACK_ZSTD). General texture-cache change, all
        // games in theory, no title scope. Ledger row 6489 PZC win (LZ4 pack: 217-250 MiB of
        // parked copies held packed instead of raw, 0 unpack failures, frames and pictures inside
        // 5 O2 controls) and row 6438 PZS win (Zstandard: held packed share 10-12% of raw vs LZ4
        // 22.6%, 25-36 MiB less again; longest unpack 2.3 vs 9.7 ms). PARK_PACK=0 turns packing
        // off; PARK_PACK_ZSTD=0 keeps LZ4.
        {"DUFOLIUM_TEST_PARK_PACK", "1"},
        {"DUFOLIUM_TEST_PARK_PACK_ZSTD", "3"},
        // GPU page-type tables kept in one lazily touched mapping: only the words an address
        // space uses get memory (768 KiB written of 66 MiB) instead of a dense table written in
        // full at address-space creation (64 MiB, heap-site reading MBS-1 #5). General GPU memory
        // manager change, all games in theory, no title scope. Ledger GTL verdict win (O1
        // GTL-1/2: frames, kills, pictures inside 6 controls). =0 turns it off.
        {"DUFOLIUM_TEST_GPU_TABLE_LAZY", "1"},
    };
    for (const auto& [key, value] : performance_defaults) {
        set_default(key, value);
    }
#ifdef DUFOLIUM_RELEASE_BUILD
    __android_log_print(ANDROID_LOG_WARN, "YuzuNative",
                        "Release build: env.txt ignored (%zu built-in defaults)",
                        std::size(performance_defaults));
#endif

    // How close the active Mesa cache is to its cap (the folder is app-private, so adb can't see
    // it): total size and file count, once at load.
    if (const char* cache_dir = std::getenv("MESA_SHADER_CACHE_DIR")) {
        std::error_code ec;
        std::uintmax_t bytes = 0;
        std::size_t files = 0;
        for (auto it = std::filesystem::recursive_directory_iterator(cache_dir, ec);
             !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
            std::error_code file_ec;
            if (it->is_regular_file(file_ec)) {
                const std::uintmax_t size = it->file_size(file_ec);
                if (!file_ec) {
                    bytes += size;
                    ++files;
                }
            }
        }
        const char* max_size = std::getenv("MESA_SHADER_CACHE_MAX_SIZE");
        __android_log_print(ANDROID_LOG_WARN, "YuzuNative",
                            "Mesa cache: %s holds %.1f MB in %zu files (cap %s)", cache_dir,
                            static_cast<double>(bytes) / (1024.0 * 1024.0), files,
                            max_size != nullptr ? max_size : "Mesa default, 1G");
    }
}

} // namespace
