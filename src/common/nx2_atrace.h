// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// DUFOLIUM_ATRACE_WAITS=1 (log only, Android): app trace sections (ATrace, from libandroid) at
// the GPU threads' waits, so a perfetto trace with atrace_apps set shows each critical thread as
// working, spinning, sleeping or runnable. Off (the default, or off Android): one branch on a
// cached flag at each site.

#pragma once

#include "common/common_types.h"

namespace Common::Nx2ATrace {

/// Set once by Init(); read without synchronisation (a thread that reads it early just records
/// fewer sections).
inline bool g_on{};

/// Reads DUFOLIUM_ATRACE_WAITS and resolves the ATrace functions. Call after the environment file
/// is applied, before the GPU threads start waiting.
void Init();

void BeginSection(const char* name);
void EndSection();
/// A trace counter track (ATrace_setCounter, API 29; a no-op where it's missing).
void SetCounter(const char* name, s64 value);

/// A section for the scope, when on.
class Scope {
public:
    explicit Scope(const char* name) : on{g_on} {
        if (on) [[unlikely]] {
            BeginSection(name);
        }
    }
    ~Scope() {
        if (on) [[unlikely]] {
            EndSection();
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    bool on;
};

} // namespace Common::Nx2ATrace
