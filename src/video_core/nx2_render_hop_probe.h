// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <thread>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/thread.h"
#include "common/unique_function.h"

namespace VideoCommon::Nx2RenderHopProbe {

/// DUFOLIUM_RENDER_HOP_PROBE (test, restart, default off): what handing each draw to a render
/// thread would cost the back, before any recording moves there. After each recorded draw the
/// back posts a packet the size of a draw's recording inputs to a "GPURender" thread, which runs
/// it doing nothing.
/// =1: the back waits only for the previous packet before posting (the overlapped design).
/// =2: the back also waits for the packet it just posted (lend and join at once).
/// Back time with it on, against off, is the hop's cost. Read once at load: off costs one load
/// and a branch per draw.
inline const int g_mode = [] {
    const char* const value = std::getenv("DUFOLIUM_RENDER_HOP_PROBE");
    return value != nullptr && (value[0] == '1' || value[0] == '2') ? value[0] - '0' : 0;
}();

/// A single packet slot, ordered: the back posts, the render thread plays and retires.
class Follower {
public:
    using Work = Common::UniqueFunction<void>;

    [[nodiscard]] bool Pending() const {
        return submitted.load(std::memory_order_relaxed) != played.load(std::memory_order_acquire);
    }

    /// Back: until every posted packet has been played.
    void Wait() const {
        const u64 target = submitted.load(std::memory_order_relaxed);
        for (u32 spins = 0; played.load(std::memory_order_acquire) != target; ++spins) {
            if (spins >= SpinLimit) {
                played.wait(played.load(std::memory_order_acquire), std::memory_order_acquire);
            }
        }
    }

    void Publish(Work work) {
        Wait();
        packet = std::move(work);
        submitted.store(submitted.load(std::memory_order_relaxed) + 1, std::memory_order_release);
        if (sleeping.load(std::memory_order_seq_cst)) {
            submitted.notify_one();
        }
    }

    /// Render thread.
    [[nodiscard]] Work Take() {
        const u64 last = played.load(std::memory_order_relaxed);
        for (u32 spins = 0; submitted.load(std::memory_order_acquire) == last; ++spins) {
            if (spins >= SpinLimit) {
                sleeping.store(true, std::memory_order_seq_cst);
                if (submitted.load(std::memory_order_seq_cst) == last) {
                    submitted.wait(last, std::memory_order_acquire);
                }
                sleeping.store(false, std::memory_order_relaxed);
            }
        }
        return std::move(packet);
    }

    void Retire() {
        played.store(played.load(std::memory_order_relaxed) + 1, std::memory_order_release);
        played.notify_one();
    }

private:
    static constexpr u32 SpinLimit = 4096;
    alignas(64) std::atomic<u64> submitted{};
    std::atomic<bool> sleeping{};
    Work packet;
    alignas(64) std::atomic<u64> played{};
};

/// The back's side: posts one packet per draw (starting the render thread on first use) and logs
/// packets/s and the back's time per post every 10 s.
inline void PostDraw(u64 now_ns) {
    static Follower follower;
    static std::thread render_thread = [] {
        LOG_INFO(HW_GPU, "DUFOLIUM_RENDER_HOP_PROBE={}: every draw posts a packet to GPURender",
                 g_mode);
        std::thread thread([] {
            Common::SetCurrentThreadName("GPURender");
            for (;;) {
                Follower::Work work = follower.Take();
                if (work) {
                    work();
                }
                work = {};
                follower.Retire();
            }
        });
        thread.detach();
        return thread;
    }();
    static u64 packets{}, post_ns{}, window_start{};
    // About what #2319's packet carries: the prepared binding and the draw's parameters.
    struct Inputs {
        std::array<u64, 24> words{};
    };
    Inputs inputs;
    inputs.words[0] = now_ns;
    const auto start = std::chrono::steady_clock::now();
    follower.Publish([inputs]() mutable {
        std::atomic_signal_fence(std::memory_order_seq_cst);
        inputs.words[1] = inputs.words[0];
    });
    if (g_mode == 2) {
        follower.Wait();
    }
    post_ns += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - start)
                                    .count());
    ++packets;
    if (window_start == 0) {
        window_start = now_ns;
    } else if (now_ns - window_start >= 10'000'000'000ULL) {
        const double seconds = static_cast<double>(now_ns - window_start) / 1e9;
        LOG_INFO(HW_GPU,
                 "Render hop probe (DUFOLIUM_RENDER_HOP_PROBE={}): {:.0f} packets/s, {:.3f} us of "
                 "back time a packet",
                 g_mode, static_cast<double>(packets) / seconds,
                 packets != 0 ? static_cast<double>(post_ns) / static_cast<double>(packets) / 1e3
                              : 0.0);
        packets = post_ns = 0;
        window_start = now_ns;
    }
}

} // namespace VideoCommon::Nx2RenderHopProbe
