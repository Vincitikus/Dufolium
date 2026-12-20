// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string>

#include "common/common_types.h"

/// GPU-thread breadcrumbs (DUF-156): each registered thread (the GPU front, the GPU back) keeps
/// the phase it is in, where it can wait, so the hang watchdog can say what a stuck thread waits
/// on without a native backtrace. Unregistered threads record nothing. Relaxed atomic stores only.
namespace VideoCommon::Nx2Crumbs {

enum class Phase : u8 {
    None,
    FrontIdle,          ///< Waiting for a command
    FrontPendingSleep,  ///< Polling suspended channels
    FrontCommand,       ///< Running a command (detail: its type)
    FrontDrain,         ///< Waiting for the back to consume what it was given (detail: site)
    FrontBackoffSleep,  ///< Asleep on front_wake inside a drain (detail: target position)
    BackWait,           ///< The back asleep, nothing published
    BackIdleHook,       ///< The back running its idle hook (deferred submit)
    BackExecute,        ///< The back running entries
    AcquireWait,        ///< The puller waiting on a semaphore acquire (detail: method)
    Draw,
    Dispatch,
    TextureRefresh,     ///< Texture cache refreshing an image's contents
    TextureKeep,        ///< The same, on the parked-upload path (guest memory upload)
    GuestReadFlush,     ///< A guest-memory read flushing the caches over its range
    SchedulerWait,      ///< Waiting for a host GPU tick (detail: its low 24 bits)
    SchedulerFinish,
    PipelineWait,       ///< Waiting for a pipeline build
    FenceWait,          ///< The fence manager waiting on a fence
    Count,
};

/// Gives the calling thread a slot (at most 8 threads); later calls do nothing.
void RegisterThread(const char* name) noexcept;

/// Sets the calling thread's phase; a no-op on unregistered threads.
void Enter(Phase phase, u32 detail = 0) noexcept;

/// The phase of the registered thread with this name (Phase::Count if there is none).
[[nodiscard]] Phase PhaseOf(const char* name) noexcept;

/// The name of a phase.
[[nodiscard]] const char* PhaseName(Phase phase) noexcept;

/// Every registered thread's phase and how long it has been in it, and the last 16 changes.
[[nodiscard]] std::string Describe();

/// Enters a phase and returns to the previous one when it ends.
class Scope {
public:
    /// Quiet: for per-draw phases (Draw, Dispatch). Only the phase word is stored, with no clock
    /// read and no entry in the shared ring of changes, on entry and on return; the watchdog's
    /// "for N ms" then counts from the last timed change (an upper bound for the draw).
    struct Quiet {};
    explicit Scope(Phase phase, u32 detail = 0) noexcept;
    Scope(Phase phase, Quiet) noexcept;
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

    /// Changes the phase this scope holds (the previous one is still restored at its end).
    void Set(Phase phase, u32 detail = 0) noexcept;

private:
    u64 previous;
    bool active;
    bool quiet{};
};

} // namespace VideoCommon::Nx2Crumbs
