// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <mutex>
#include <vector>

#include "common/fs/file_lock.h"
#include "common/fs/path_util.h"
#include "common/logging.h"

#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace Common::FS {

namespace {

std::intptr_t OpenLockFile(const std::filesystem::path& path) {
    return ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
}

/// Takes the lock if it is free; `busy` tells whether another holds it.
bool TryLock(std::intptr_t handle, bool& busy) {
    int result;
    do {
        result = ::flock(static_cast<int>(handle), LOCK_EX | LOCK_NB);
    } while (result != 0 && errno == EINTR);
    busy = result != 0 && errno == EWOULDBLOCK;
    return result == 0;
}

void CloseLockFile(std::intptr_t handle, bool) {
    ::close(static_cast<int>(handle)); // Releases the lock
}

/// Locks that stayed taken through a whole wait, until they are taken here again
std::mutex stuck_mutex;
std::vector<std::filesystem::path> stuck_locks;

} // Anonymous namespace

FileLock::FileLock(const std::filesystem::path& path, std::chrono::milliseconds wait,
                   std::stop_token stop)
    : handle{OpenLockFile(path)} {
    if (handle == -1) {
        return;
    }
    const bool stuck = [&] {
        std::scoped_lock lock{stuck_mutex};
        return std::ranges::find(stuck_locks, path) != stuck_locks.end();
    }();
    const auto deadline = std::chrono::steady_clock::now() + wait;
    held = TryLock(handle, busy);
    while (!held && busy && !stuck && wait.count() > 0) {
        if (std::chrono::steady_clock::now() >= deadline) {
            std::scoped_lock lock{stuck_mutex};
            if (std::ranges::find(stuck_locks, path) == stuck_locks.end()) {
                LOG_WARNING(Common_Filesystem,
                            "Another process has held {} for {} ms: going on without the lock "
                            "until it is free",
                            PathToUTF8String(path), wait.count());
                stuck_locks.push_back(path);
            }
            return;
        }
        if (!Common::StoppableTimedWait(stop, std::chrono::milliseconds{10})) {
            return;
        }
        held = TryLock(handle, busy);
    }
    if (held && stuck) {
        std::scoped_lock lock{stuck_mutex};
        std::erase(stuck_locks, path);
    }
}

FileLock::~FileLock() {
    if (handle != -1) {
        CloseLockFile(handle, held);
    }
}

} // namespace Common::FS
