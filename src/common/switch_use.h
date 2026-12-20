// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"

/// Log-only use counts for armed env switches, so a lap shows "0 uses" as well as "N uses".
/// A switch calls Arm when it is on; from then on one line every 60 s names every armed switch
/// with the times it acted ("Switch use (60 s): NAME=N ..."). Each switch's own lines stay.
namespace Common::SwitchUse {

enum class Id : u32 {
    MultiRangeRetireFrames,
    BufferIdleCollectFrames,
    ImageRecycleCapMib,
    SparseDepthTiles,
    SgsrOneTarget,
    BufferCacheMib,
    PipelineCacheRebase,
    DestroyEmptyPools,
    IdlePipelinesS,
    ImageRecycleTtlS,
    BackCuts,
    DrawWaitUrgent,
    UniformGmem,
    SyncptPollUs,
    SyncptPollAcks,
    FramesAhead,
    FramesAheadBehind,
    EngineReleases,
    FastDrawMore,
    FastDrawRegCount,
    FastDrawQueries,
    SyncptPush,
    Count,
};

/// Marks the switch as on (idempotent) and starts the 60 s line on the first call.
void Arm(Id id);

/// Adds `n` acts to an armed switch's count (relaxed atomic add; a no-op if not armed).
void Add(Id id, u64 n = 1);

/// For a count only one thread adds to at a time (a hot path): relaxed load + store, no locked add.
void AddOneThread(Id id);

} // namespace Common::SwitchUse
