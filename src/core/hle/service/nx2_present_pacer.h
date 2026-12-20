// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>

namespace Service {

/**
 * Returns the interval between paced presents: the vblank the game asked for, lengthened when an
 * explicit FPS limit is below the rate that vblank allows.
 *
 * @param vblank_interval The interval the game's present word asks for, already scaled by the
 *                        speed limit.
 * @param fps_limit       Frames per second to hold, or 0 to leave the game's interval alone.
 * @return The longer of the two intervals.
 */
[[nodiscard]] inline std::chrono::nanoseconds PacedInterval(std::chrono::nanoseconds vblank_interval,
                                                            std::uint32_t fps_limit) {
    if (fps_limit == 0) {
        return vblank_interval;
    }
    const auto limited_interval = std::chrono::nanoseconds{1'000'000'000LL / fps_limit};
    return (std::max)(vblank_interval, limited_interval);
}

/**
 * Whether a movie is playing: a video decoder session handed the game a decoded frame within
 * @p window_ns of @p now_ns.
 *
 * @param last_frame_ns When the last decoded movie frame was acquired (steady clock ns), 0 if never.
 * @param now_ns        Now, on the same clock.
 * @param window_ns     How long after the last acquired frame the movie still counts as playing.
 */
[[nodiscard]] inline bool MoviePlaying(std::int64_t last_frame_ns, std::int64_t now_ns,
                                       std::int64_t window_ns) {
    return last_frame_ns != 0 && now_ns >= last_frame_ns && now_ns - last_frame_ns <= window_ns;
}

/**
 * Returns the FPS limit to pace with: while a movie plays, at most @p movie_cap.
 *
 * @param fps_limit     The FPS limit otherwise in force, 0 for none.
 * @param movie_cap     Most frames per second while a movie plays, 0 for no cap.
 * @param movie_playing Whether a movie is playing (MoviePlaying).
 * @return @p movie_cap when a movie plays and no lower limit is set, else @p fps_limit.
 */
[[nodiscard]] inline std::uint32_t MovieFpsLimit(std::uint32_t fps_limit, std::uint32_t movie_cap,
                                                 bool movie_playing) {
    if (!movie_playing || movie_cap == 0) {
        return fps_limit;
    }
    return fps_limit == 0 ? movie_cap : (std::min)(fps_limit, movie_cap);
}

class Nx2PresentPacer {
public:
    using Clock = std::chrono::steady_clock;

    struct Step {
        Clock::time_point deadline;
        bool reset;
    };

    /**
     * Returns the deadline for the present arriving at @p now: the previous deadline plus the
     * interval, re-anchored to @p now once the caller has fallen more than one interval behind.
     *
     * @param now      When the present reached the pacer.
     * @param interval Present interval, normally the value from PacedInterval.
     * @return The deadline to hold until, and whether the pacer re-anchored because it was late.
     */
    Step Advance(Clock::time_point now, std::chrono::nanoseconds interval) {
        const auto deadline = last_deadline ? *last_deadline + interval : now;
        const bool reset = !last_deadline || now > deadline + interval;
        last_deadline = reset ? now : deadline;
        return {*last_deadline, reset};
    }

private:
    std::optional<Clock::time_point> last_deadline;
};

} // namespace Service
