// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdlib>
#include <filesystem>

#if defined(__linux__) || defined(__ANDROID__)
#include <fcntl.h>
#include <unistd.h>
#endif

#include "common/common_types.h"
#include "common/logging.h"

/// DUFOLIUM_TEST_TABLE_FSYNC (default on, speed group SPD-3; =0 turns it off): the learned-table
/// savers (pipeline records, translation answers, the used and built stage lists) fsync each temp
/// file before the rename that replaces the table, so a power cut right after a save cannot leave
/// a renamed but empty or short file. Off: the rename happens with the data still only in the page
/// cache, as before.
namespace Common::TableFsync {

[[nodiscard]] inline bool Enabled() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_TABLE_FSYNC");
        const bool result = value == nullptr || value[0] != '0';
        LOG_INFO(Common, "Table fsync before rename: {} (DUFOLIUM_TEST_TABLE_FSYNC={})",
                 result ? (value == nullptr ? "on (default)" : "on") : "off (=0)",
                 value != nullptr ? value : "unset");
        return result;
    }();
    return on;
}

/// Called with the closed temp file, before the rename. Returns false only when the switch is
/// on and the sync failed (the caller still renames: the file is complete in the page cache).
inline bool SyncBeforeRename(const std::filesystem::path& tmp) {
    if (!Enabled()) {
        return true;
    }
    static std::atomic<u64> syncs{0};
    static std::atomic<u64> failed{0};
    bool ok = false;
#if defined(__linux__) || defined(__ANDROID__)
    const int fd = ::open(tmp.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        ok = ::fsync(fd) == 0;
        ::close(fd);
    }
#else
    ok = true;
#endif
    const u64 count = syncs.fetch_add(1, std::memory_order_relaxed) + 1;
    const u64 fails = ok ? failed.load(std::memory_order_relaxed)
                         : failed.fetch_add(1, std::memory_order_relaxed) + 1;
    if (!ok || count <= 4 || (count & (count - 1)) == 0) {
        LOG_INFO(Common, "Table fsync #{}: {} {} ({} failed so far; DUFOLIUM_TEST_TABLE_FSYNC)",
                 count, tmp.filename().string(), ok ? "synced" : "sync failed", fails);
    }
    return ok;
}

} // namespace Common::TableFsync
