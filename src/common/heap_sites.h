// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

namespace Common {

/// DUFOLIUM_TEST_HEAP_SITES=<KiB> (off when unset or 0): samples the app's own C++ heap
/// allocations (operator new / delete in this library) about once per <KiB> allocated, keeps the
/// sampled live bytes per call site, and logs the top sites every 60 s from its own thread.
/// The stack walk uses the unwinder, so it works on fiber stacks (heapprofd stops on them).
/// Logs the boot echo line and starts the report thread when on. Call once, after logging is up.
void HeapSitesStart();

} // namespace Common
