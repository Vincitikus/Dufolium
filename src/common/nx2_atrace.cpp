// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdlib>

#include "common/logging.h"
#include "common/nx2_atrace.h"

#ifdef __ANDROID__
#include <dlfcn.h>
#endif

namespace Common::Nx2ATrace {
namespace {
using BeginFn = void (*)(const char*);
using EndFn = void (*)();
using CounterFn = void (*)(const char*, int64_t);
BeginFn g_begin{};
EndFn g_end{};
CounterFn g_counter{};
} // Anonymous namespace

void Init() {
    static bool done{};
    if (done) {
        return;
    }
    done = true;
    const char* const value = std::getenv("DUFOLIUM_ATRACE_WAITS");
    if (value == nullptr || value[0] != '1') {
        return;
    }
#ifdef __ANDROID__
    void* const library = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    if (library != nullptr) {
        g_begin = reinterpret_cast<BeginFn>(dlsym(library, "ATrace_beginSection"));
        g_end = reinterpret_cast<EndFn>(dlsym(library, "ATrace_endSection"));
        g_counter = reinterpret_cast<CounterFn>(dlsym(library, "ATrace_setCounter"));
    }
    g_on = g_begin != nullptr && g_end != nullptr;
    LOG_INFO(Common, "DUFOLIUM_ATRACE_WAITS=1: wait sections {} (counters {})",
             g_on ? "on" : "off: ATrace not found in libandroid",
             g_counter != nullptr ? "on" : "off");
#else
    LOG_INFO(Common, "DUFOLIUM_ATRACE_WAITS=1: off (Android only)");
#endif
}

void BeginSection(const char* name) {
    g_begin(name);
}

void EndSection() {
    g_end();
}

void SetCounter(const char* name, s64 value) {
    if (g_on && g_counter != nullptr) {
        g_counter(name, value);
    }
}

} // namespace Common::Nx2ATrace
