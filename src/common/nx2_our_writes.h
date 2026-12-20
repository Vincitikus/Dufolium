// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <mutex>
#include <vector>

#include "common/common_types.h"

/// Log only (DUFOLIUM_TEST_VERIFY_UPLOADS): the emulator's own writes to guest memory that mark
/// nothing (downloads, write-backs, fills), so a clean image whose guest bytes changed can name
/// the writer. Off: one relaxed load per write.
namespace Common::Nx2OurWrites {

struct Tag {
    const char* kind = nullptr; ///< nullptr: a writer that set no tag
    const char* pass = "";
    u64 gpu_addr = 0;
    u64 gpu_write_frame = 0;
    u32 format = 0;
    u32 width = 0;
    u32 height = 0;
};

struct Record {
    u64 addr = 0; ///< device address
    u64 size = 0;
    u64 frame = 0;
    Tag tag{};
};

inline std::atomic<bool> g_on{false};
inline std::atomic<u64> g_frame{0};
inline thread_local Tag t_tag{};
inline std::mutex g_mutex;
inline std::vector<Record> g_ring(32768);
inline u64 g_count = 0;
inline std::vector<Record> g_fresh; ///< since the texture cache last took them

struct Scope {
    explicit Scope(const Tag& tag) : old{t_tag} {
        t_tag = tag;
    }
    ~Scope() {
        t_tag = old;
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    Tag old;
};

inline void Note(u64 addr, u64 size) {
    if (!g_on.load(std::memory_order_relaxed)) [[likely]] {
        return;
    }
    const u64 frame = g_frame.load(std::memory_order_relaxed);
    const Tag tag = t_tag;
    std::scoped_lock lock{g_mutex};
    if (g_count != 0) {
        Record& last = g_ring[(g_count - 1) % g_ring.size()];
        if (last.frame == frame && last.tag.kind == tag.kind &&
            last.tag.gpu_addr == tag.gpu_addr && last.addr + last.size == addr) {
            last.size += size;
            if (!g_fresh.empty() && g_fresh.back().addr + g_fresh.back().size == addr &&
                g_fresh.back().tag.kind == tag.kind) {
                g_fresh.back().size += size;
            }
            return;
        }
    }
    const Record record{addr, size, frame, tag};
    g_ring[g_count++ % g_ring.size()] = record;
    if (g_fresh.size() < 4096) {
        g_fresh.push_back(record);
    }
}

/// The newest remembered write that covers any byte of the range.
inline bool Find(u64 addr, u64 size, Record& out) {
    std::scoped_lock lock{g_mutex};
    const u64 kept = g_count < g_ring.size() ? g_count : g_ring.size();
    for (u64 n = 0; n < kept; ++n) {
        const Record& record = g_ring[(g_count - 1 - n) % g_ring.size()];
        if (record.addr < addr + size && addr < record.addr + record.size) {
            out = record;
            return true;
        }
    }
    return false;
}

/// The frame of the oldest write still remembered (0: none).
inline u64 OldestFrame() {
    std::scoped_lock lock{g_mutex};
    if (g_count == 0) {
        return 0;
    }
    return g_count <= g_ring.size() ? g_ring[0].frame : g_ring[g_count % g_ring.size()].frame;
}

inline void TakeFresh(std::vector<Record>& out) {
    std::scoped_lock lock{g_mutex};
    out.swap(g_fresh);
    g_fresh.clear();
}

} // namespace Common::Nx2OurWrites
