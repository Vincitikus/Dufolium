// SPDX-FileCopyrightText: 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <string>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "common/common_types.h"

namespace Tegra {

namespace Host1x {

class SyncpointManager {
public:
    static constexpr size_t NUM_MAX_SYNCPOINTS = 192;

    u32 GetGuestSyncpointValue(u32 id) const {
        return syncpoints_guest[id].load(std::memory_order_acquire);
    }

    u32 GetHostSyncpointValue(u32 id) const {
        return syncpoints_host[id].load(std::memory_order_acquire);
    }

    /// For a hang report (log only): each syncpoint with registered actions or with guest and
    /// host values apart, its values and the lowest value an action waits for.
    [[nodiscard]] std::string DebugPending();

    struct RegisteredAction {
        explicit RegisteredAction(u32 expected_value_, u64 id_, std::function<void()>&& action_)
            : expected_value{expected_value_}, id{id_}, action{std::move(action_)} {}
        u32 expected_value;
        u64 id;
        std::function<void()> action;
    };
    using ActionHandle = u64;

    template <typename Func>
    ActionHandle RegisterGuestAction(u32 syncpoint_id, u32 expected_value, Func&& action) {
        return RegisterAction(syncpoints_guest[syncpoint_id], guest_action_storage[syncpoint_id],
                              expected_value, std::move(action));
    }

    template <typename Func>
    ActionHandle RegisterHostAction(u32 syncpoint_id, u32 expected_value, Func&& action) {
        return RegisterAction(syncpoints_host[syncpoint_id], host_action_storage[syncpoint_id],
                              expected_value, std::move(action));
    }

    void DeregisterGuestAction(u32 syncpoint_id, const ActionHandle& handle);

    void DeregisterHostAction(u32 syncpoint_id, const ActionHandle& handle);

    void IncrementGuest(u32 syncpoint_id);

    /// PERF-37: called after every guest syncpoint increment (outside the manager's lock), or
    /// cleared with an empty function. The nx2:gsv value page uses it to answer waits at once
    /// instead of at its next 500 us poll.
    void SetGuestIncrementHook(std::function<void()> hook) {
        std::scoped_lock lk(guard);
        guest_increment_hook = std::make_shared<const std::function<void()>>(std::move(hook));
    }

    void IncrementHost(u32 syncpoint_id);

    void WaitGuest(u32 syncpoint_id, u32 expected_value);

    void WaitHost(u32 syncpoint_id, u32 expected_value);

    bool IsReadyGuest(u32 syncpoint_id, u32 expected_value) const {
        return syncpoints_guest[syncpoint_id].load(std::memory_order_acquire) >= expected_value;
    }

    bool IsReadyHost(u32 syncpoint_id, u32 expected_value) const {
        return syncpoints_host[syncpoint_id].load(std::memory_order_acquire) >= expected_value;
    }

private:
    void Increment(std::atomic<u32>& syncpoint, std::condition_variable& wait_cv,
                   std::list<RegisteredAction>& action_storage);

    ActionHandle RegisterAction(std::atomic<u32>& syncpoint,
                                std::list<RegisteredAction>& action_storage, u32 expected_value,
                                std::function<void()>&& action);

    void DeregisterAction(std::list<RegisteredAction>& action_storage, const ActionHandle& handle);

    void Wait(std::atomic<u32>& syncpoint, std::condition_variable& wait_cv, u32 expected_value);

    /// DUFOLIUM_SYNCPT_ACTIONS_UNLOCKED=1 (off by default, read once): due actions run after
    /// `guard` is released, so an action that blocks (the composite in AcquireNextImage) no
    /// longer holds up other increments, registrations and cancels.
    static bool ActionsUnlocked();

    /// Use count for the switch: actions run without the guard, logged every 10 s.
    static void CountUnlockedAction();

    /// Wakes the Waits on wait_cv, under `guard`; DUFOLIUM_PERF_SYNCPOINT_NOTIFY_WAITERS skips the
    /// call while none sleeps.
    void NotifyWaiters(std::condition_variable& wait_cv);

    /// Due actions an Increment took out of storage and runs after releasing `guard`.
    struct DueActions {
        std::list<RegisteredAction> pending; ///< Not started yet; a cancel removes them.
        ActionHandle running{};              ///< The one being called now, 0 between calls.
        std::thread::id thread{std::this_thread::get_id()};
    };

    std::array<std::atomic<u32>, NUM_MAX_SYNCPOINTS> syncpoints_guest{};
    std::array<std::atomic<u32>, NUM_MAX_SYNCPOINTS> syncpoints_host{};

    std::array<std::list<RegisteredAction>, NUM_MAX_SYNCPOINTS> guest_action_storage;
    std::array<std::list<RegisteredAction>, NUM_MAX_SYNCPOINTS> host_action_storage;

    std::mutex guard;
    u32 sleeping_waiters{}; ///< Waits asleep on either condition variable, under guard
    std::shared_ptr<const std::function<void()>> guest_increment_hook; ///< PERF-37, under guard
    u64 last_action_id{};
    std::vector<DueActions*> due_actions; ///< Guarded by `guard`.
    std::condition_variable wait_guest_cv;
    std::condition_variable wait_host_cv;
    std::condition_variable action_done_cv;
};

} // namespace Host1x

} // namespace Tegra
