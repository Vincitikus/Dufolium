// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <cstdlib>

#include <fmt/format.h>

#include "common/hot_switch.h"
#include "common/logging.h"
#include "video_core/host1x/syncpoint_manager.h"

namespace Tegra {

namespace Host1x {

SyncpointManager::ActionHandle SyncpointManager::RegisterAction(
    std::atomic<u32>& syncpoint, std::list<RegisteredAction>& action_storage, u32 expected_value,
    std::function<void()>&& action) {
    if (syncpoint.load(std::memory_order_acquire) >= expected_value) {
        action();
        return {};
    }

    if (ActionsUnlocked()) {
        {
            std::scoped_lock lk(guard);
            if (syncpoint.load(std::memory_order_relaxed) < expected_value) {
                auto it = action_storage.begin();
                while (it != action_storage.end() && it->expected_value < expected_value) {
                    ++it;
                }
                return action_storage
                    .emplace(it, expected_value, ++last_action_id, std::move(action))
                    ->id;
            }
        }
        // Reached while this waited for the guard: run it without the guard, as Increment does.
        CountUnlockedAction();
        action();
        return {};
    }

    std::scoped_lock lk(guard);
    if (syncpoint.load(std::memory_order_relaxed) >= expected_value) {
        action();
        return {};
    }
    auto it = action_storage.begin();
    while (it != action_storage.end()) {
        if (it->expected_value >= expected_value) {
            break;
        }
        ++it;
    }
    return action_storage.emplace(it, expected_value, ++last_action_id, std::move(action))->id;
}

void SyncpointManager::DeregisterAction(std::list<RegisteredAction>& action_storage,
                                        const ActionHandle& handle) {
    if (handle == 0) {
        return;
    }
    const auto matches = [&handle](const RegisteredAction& action) { return action.id == handle; };
    std::unique_lock lk(guard);
    if (const auto it = std::ranges::find_if(action_storage, matches); it != action_storage.end()) {
        action_storage.erase(it);
        return;
    }
    // With DUFOLIUM_SYNCPT_ACTIONS_UNLOCKED an Increment may have taken it out as due. If it
    // has not started it is dropped; if it is running, the cancel returns once it is done, so a
    // cancelled action never acts after its cancel. Its own thread can't wait for it.
    while (true) {
        const DueActions* running_in{};
        for (DueActions* due : due_actions) {
            if (const auto it = std::ranges::find_if(due->pending, matches);
                it != due->pending.end()) {
                due->pending.erase(it);
                return;
            }
            if (due->running == handle) {
                running_in = due;
            }
        }
        if (running_in == nullptr || running_in->thread == std::this_thread::get_id()) {
            return;
        }
        action_done_cv.wait(lk);
    }
}

void SyncpointManager::DeregisterGuestAction(u32 syncpoint_id, const ActionHandle& handle) {
    DeregisterAction(guest_action_storage[syncpoint_id], handle);
}

void SyncpointManager::DeregisterHostAction(u32 syncpoint_id, const ActionHandle& handle) {
    DeregisterAction(host_action_storage[syncpoint_id], handle);
}

void SyncpointManager::IncrementGuest(u32 syncpoint_id) {
    if (syncpoint_id >= NUM_MAX_SYNCPOINTS) {
        LOG_ERROR(HW_GPU, "Ignoring increment of invalid syncpoint {:#x}", syncpoint_id);
        return;
    }
    Increment(syncpoints_guest[syncpoint_id], wait_guest_cv, guest_action_storage[syncpoint_id]);
    std::shared_ptr<const std::function<void()>> hook;
    {
        std::scoped_lock lk(guard);
        hook = guest_increment_hook;
    }
    if (hook && *hook) {
        (*hook)();
    }
}

void SyncpointManager::IncrementHost(u32 syncpoint_id) {
    if (syncpoint_id >= NUM_MAX_SYNCPOINTS) {
        return;
    }
    Increment(syncpoints_host[syncpoint_id], wait_host_cv, host_action_storage[syncpoint_id]);
}

void SyncpointManager::WaitGuest(u32 syncpoint_id, u32 expected_value) {
    Wait(syncpoints_guest[syncpoint_id], wait_guest_cv, expected_value);
}

void SyncpointManager::WaitHost(u32 syncpoint_id, u32 expected_value) {
    Wait(syncpoints_host[syncpoint_id], wait_host_cv, expected_value);
}

void SyncpointManager::Increment(std::atomic<u32>& syncpoint, std::condition_variable& wait_cv,
                                 std::list<RegisteredAction>& action_storage) {
    auto new_value{syncpoint.fetch_add(1, std::memory_order_acq_rel) + 1};

    std::unique_lock lk(guard);
    if (!ActionsUnlocked()) {
        auto it = action_storage.begin();
        while (it != action_storage.end()) {
            if (it->expected_value > new_value) {
                break;
            }
            it->action();
            it = action_storage.erase(it);
        }
        NotifyWaiters(wait_cv);
        return;
    }
    NotifyWaiters(wait_cv);
    auto end = action_storage.begin();
    while (end != action_storage.end() && end->expected_value <= new_value) {
        ++end;
    }
    if (end == action_storage.begin()) {
        return;
    }
    // The due actions run in value order after the guard is released.
    DueActions due;
    due.pending.splice(due.pending.end(), action_storage, action_storage.begin(), end);
    due_actions.push_back(&due);
    while (!due.pending.empty()) {
        std::function<void()> action{std::move(due.pending.front().action)};
        due.running = due.pending.front().id;
        due.pending.pop_front();
        lk.unlock();
        CountUnlockedAction();
        action();
        action = nullptr;
        lk.lock();
        due.running = 0;
        action_done_cv.notify_all();
    }
    std::erase(due_actions, &due);
}

bool SyncpointManager::ActionsUnlocked() {
    static const bool enabled = [] {
        const char* value = std::getenv("DUFOLIUM_SYNCPT_ACTIONS_UNLOCKED");
        const bool on = value != nullptr && value[0] == '1';
        if (on) {
            LOG_INFO(HW_GPU, "DUFOLIUM_SYNCPT_ACTIONS_UNLOCKED=1: syncpoint actions run outside "
                             "the guard");
        }
        return on;
    }();
    return enabled;
}

void SyncpointManager::CountUnlockedAction() {
    static std::atomic<u64> count{};
    static std::atomic<s64> last_report_ms{};
    count.fetch_add(1, std::memory_order_relaxed);
    const s64 now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    s64 last = last_report_ms.load(std::memory_order_relaxed);
    if (now_ms - last < 10'000 ||
        !last_report_ms.compare_exchange_strong(last, now_ms, std::memory_order_relaxed)) {
        return;
    }
    LOG_INFO(HW_GPU, "DUFOLIUM_SYNCPT_ACTIONS_UNLOCKED in the last 10 s: {} actions ran outside "
                     "the guard",
             count.exchange(0, std::memory_order_relaxed));
}

void SyncpointManager::NotifyWaiters(std::condition_variable& wait_cv) {
    // DUFOLIUM_PERF_SYNCPOINT_NOTIFY_WAITERS=1: wake only when a Wait sleeps (it counts itself
    // under the same lock before sleeping), instead of a futex call on every increment.
    // A hot switch (Common::HotSwitch): Wait counts itself whatever the value.
    const bool waiters_only =
        Common::HotSwitch::On(Common::HotSwitch::Id::SyncpointNotifyWaiters);
    if (!waiters_only || sleeping_waiters != 0) {
        wait_cv.notify_all();
    } else {
        Common::HotSwitch::Used(Common::HotSwitch::Id::SyncpointNotifyWaiters); // a futex call saved
    }
}

void SyncpointManager::Wait(std::atomic<u32>& syncpoint, std::condition_variable& wait_cv,
                            u32 expected_value) {
    const auto pred = [&]() { return syncpoint.load(std::memory_order_acquire) >= expected_value; };
    if (pred()) {
        return;
    }

    std::unique_lock lk(guard);
    ++sleeping_waiters;
    wait_cv.wait(lk, pred);
    --sleeping_waiters;
}

std::string SyncpointManager::DebugPending() {
    std::scoped_lock lk(guard);
    std::string text;
    const auto lowest = [](const std::list<RegisteredAction>& actions) {
        u32 value = ~0U;
        for (const RegisteredAction& action : actions) {
            value = (std::min)(value, action.expected_value);
        }
        return value;
    };
    for (u32 id = 0; id < NUM_MAX_SYNCPOINTS; ++id) {
        const u32 guest = syncpoints_guest[id].load(std::memory_order_acquire);
        const u32 host = syncpoints_host[id].load(std::memory_order_acquire);
        const auto& guest_actions = guest_action_storage[id];
        const auto& host_actions = host_action_storage[id];
        if (guest == host && guest_actions.empty() && host_actions.empty()) {
            continue;
        }
        text += fmt::format("{}#{} guest {} host {}", text.empty() ? "" : "; ", id, guest, host);
        if (!guest_actions.empty()) {
            text += fmt::format(", {} guest actions from {}", guest_actions.size(),
                                lowest(guest_actions));
        }
        if (!host_actions.empty()) {
            text += fmt::format(", {} host actions from {}", host_actions.size(),
                                lowest(host_actions));
        }
    }
    return fmt::format("{} asleep in Wait; {}", sleeping_waiters, text.empty() ? "none pending" : text);
}

} // namespace Host1x

} // namespace Tegra
