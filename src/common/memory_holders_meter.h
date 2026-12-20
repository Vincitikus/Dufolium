// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>

#include "common/logging.h"

/// DUFOLIUM_TEST_MEMORY_HOLDERS_METER=1 (off when unset or 0), log only: every 10 s
/// (1) how much resident game RAM backs cached GPU images and buffers (the guest copy of what
/// the GPU also holds), (2) resident game RAM by guest memory state with the punched pages since
/// the last line (the RAM census runs every 10 s instead of 30 s), and (3) the GPU memory per
/// evicted pipeline, measured from the driver's total around their destroys, in the memory
/// census's kgsl split, and (4) who holds the image memory allocated in the texture cache's file
/// above the cache's own count (live images' real allocations by host format, deleted images
/// waiting for the GPU, released images waiting for reuse, the rest), (5) for images over 8192
/// texels a side, the driver's sparse offer and the guest sparse region, and (6) the driver GPU
/// memory per object class, read from the kgsl total around each create, and (7) the MSAA
/// resolve shadows (1-sample copies kept per MSAA image): live, stale and waiting for the GPU,
/// and (11) buffers of 16 MiB or more against the guest memory mapped under them, with idle time,
/// and (13) the kgsl total split into app allocations, VMA block slack, app memory outside VMA
/// and the driver's own, with kgsl around submits, recording, other creates and destroys, the
/// kgsl folder counters, the kgsl mapping sizes and what the shader precache leaves behind.
namespace Common::MemoryHoldersMeter {

[[nodiscard]] inline bool Enabled() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_MEMORY_HOLDERS_METER");
        const bool result = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(Common_Memory,
                 "Memory holders meter: {} (DUFOLIUM_TEST_MEMORY_HOLDERS_METER={})",
                 result ? "on, every 10 s: guest copies of GPU images and buffers, game RAM by "
                          "guest memory state, GPU memory per evicted pipeline, holders of image "
                          "memory above the texture cache's count, oversize image sparse facts, "
                          "driver memory per object class, MSAA resolve shadows, large buffers "
                          "against mapped guest memory, kgsl split and driver work"
                        : "off",
                 value != nullptr ? value : "unset");
        return result;
    }();
    return on;
}

} // namespace Common::MemoryHoldersMeter
