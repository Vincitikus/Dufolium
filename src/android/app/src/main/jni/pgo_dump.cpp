// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// DUFOLIUM_PGO=generate builds only. An Android app is killed rather than exiting, so the
// runtime's own write at exit never runs: the profile is written on request instead, by marker
// files in <external files dir>/pgo/ (checked every second):
//   reset  zeroes the counters and deletes any earlier profile (create it once the game is at
//          the point the lap starts from, so boot and loading don't weigh in);
//   dump   writes everything counted since the last reset to dufolium.profraw.tmp, then renames
//          it to dufolium.profraw, so a pull never sees a half-written file. Wait for the
//          "PGO: profile written" log line before pulling or stopping the app.
// One thread does both, so a reset never races a write. Empty in every other build.

#ifdef DUFOLIUM_PGO_GENERATE

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#include <android/log.h>

extern "C" {
void __llvm_profile_set_filename(const char* name);
int __llvm_profile_write_file(void);
void __llvm_profile_reset_counters(void);
}

namespace {

std::string PackageName() {
    char name[256]{};
    if (FILE* file = std::fopen("/proc/self/cmdline", "rb")) {
        const size_t n = std::fread(name, 1, sizeof(name) - 1, file);
        name[n] = '\0';
        std::fclose(file);
    }
    if (char* colon = std::strchr(name, ':')) {
        *colon = '\0';
    }
    return name;
}

bool TakeMarker(const std::string& path) {
    return unlink(path.c_str()) == 0;
}

long long FileBytes(const std::string& path) {
    struct stat info {};
    return stat(path.c_str(), &info) == 0 ? static_cast<long long>(info.st_size) : -1;
}

__attribute__((constructor(102))) void StartProfileRequests() {
    const std::string package = PackageName();
    if (package.empty()) {
        return;
    }
    static const std::string dir = "/storage/emulated/0/Android/data/" + package + "/files/pgo";
    mkdir(dir.c_str(), 0770);
    static const std::string temp = dir + "/dufolium.profraw.tmp";
    static const std::string final_path = dir + "/dufolium.profraw";
    // A fixed name (no %m): the runtime truncates and rewrites, it never merges into the file.
    __llvm_profile_set_filename(temp.c_str());
    unlink(temp.c_str());
    __android_log_print(ANDROID_LOG_INFO, "YuzuNative",
                        "PGO: counting; create %s/reset to zero, %s/dump to write", dir.c_str(),
                        dir.c_str());
    std::thread([] {
        for (int dumps = 0;;) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            if (TakeMarker(dir + "/reset")) {
                unlink(final_path.c_str());
                unlink(temp.c_str());
                __llvm_profile_reset_counters();
                __android_log_print(ANDROID_LOG_INFO, "YuzuNative", "PGO: counters reset");
            }
            if (TakeMarker(dir + "/dump")) {
                unlink(temp.c_str());
                const int result = __llvm_profile_write_file();
                const bool renamed = result == 0 && rename(temp.c_str(), final_path.c_str()) == 0;
                ++dumps;
                __android_log_print(renamed ? ANDROID_LOG_INFO : ANDROID_LOG_WARN, "YuzuNative",
                                    "PGO: profile %s %s (%lld bytes, dump %d)",
                                    renamed ? "written" : "NOT written", final_path.c_str(),
                                    FileBytes(final_path), dumps);
            }
        }
    }).detach();
}

} // namespace

#endif
