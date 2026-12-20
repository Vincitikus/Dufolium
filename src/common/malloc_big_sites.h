// SPDX-FileCopyrightText: Copyright 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

namespace Common {

/// DUFOLIUM_TEST_MALLOC_BIG_SITES=<KiB> (log only, default off): after the call, every malloc,
/// calloc, realloc, posix_memalign, aligned_alloc and memalign of at least <KiB> made by a loaded
/// library (found through its PLT slots, so no stack walk through foreign stacks) is recorded with
/// its first return addresses, and freed blocks are dropped. Every 30 s a thread logs the live
/// bytes by call site as library+offset. Call once, after the Vulkan driver is loaded.
void StartMallocBigSites();

} // namespace Common
