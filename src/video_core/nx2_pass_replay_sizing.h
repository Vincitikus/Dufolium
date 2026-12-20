// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// DUFOLIUM_PASS_REPLAY_SIZING=1 (log only, read at the rasterizer's start): sizes two ideas from
// the draws the rasterizer records, and changes nothing it records.
//  (A) Pass replay: each pass (a run of draws into one framebuffer) is fingerprinted from every
//      draw's state (pipeline, framebuffer, sampled views and samplers, constant buffer addresses,
//      vertex and index buffers) and draw parameters, but not constant buffer contents. At each
//      frame the passes are compared with the previous frame's, by position and by any position:
//      the share of passes, draws and draw-prepare time on the thread that records that a replay
//      of last frame's commands could have covered.
//  (B) Multi-draw: runs of consecutive draws in a pass with the same state (including dynamic
//      state; storage or image writers never run) that differ only in their draw parameters,
//      strictly (same vertex and index buffers too) and loosely (the same guest buffers, moved by
//      whole vertices or indices), and how many saw constant buffer data written between draws.
//      Clears, dispatches, query resets and reports, and conditional rendering end a run. Draws a merge removes = run length - 1, with their prepare time and the top
//      pipelines (to join with the GPU profile's per-pipeline times).
//  For a pass that misses at its position, the first key part that differs (in the order of
//  Part) and every part that differs are counted, to tell object churn from real change.
// Logged every 5 s on the thread that records.

#pragma once

#include <algorithm>
#include <array>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"

namespace VideoCommon::Nx2PassReplaySizing {

/// Set once at the rasterizer's start.
inline bool g_on{};

inline void Init() {
    const char* const value = std::getenv("DUFOLIUM_PASS_REPLAY_SIZING");
    g_on = value != nullptr && value[0] == '1';
    if (g_on) {
        LOG_INFO(Render_Vulkan, "DUFOLIUM_PASS_REPLAY_SIZING=1: pass replay and multi-draw "
                                "sizing every 5 s (log only)");
    }
}

[[nodiscard]] constexpr u64 Mix(u64 hash, u64 value) noexcept {
    hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    hash *= 0xff51afd7ed558ccdULL;
    return hash ^ (hash >> 32);
}

/// The parts of a draw's key, in the order the first differing one is looked for.
enum Part : size_t {
    PartDrawCount, ///< the pass has a different number of draws (no part compared)
    PartFramebuffer,
    PartPipeline,
    PartTextures, ///< sampled views and samplers
    PartConstantBuffers, ///< constant buffer addresses and sizes
    PartVertexIndex, ///< vertex and index buffer addresses
    PartDynamic,
    PartParams,
    PartWriter, ///< a storage or image writer (unique every draw)
    PartCount,
};
inline constexpr std::array<const char*, PartCount> PartNames{
    "draw count", "framebuffer", "pipeline", "views/samplers", "cbuf addresses",
    "vertex/index buffers", "dynamic state", "draw params", "storage/image writer"};

class Sizer {
public:
    /// The next OnDraw's key parts (PartDrawCount unused); optional.
    void NoteParts(const std::array<u64, PartCount>& draw_parts) noexcept {
        next_parts = draw_parts;
    }

    /// One draw. framebuffer: the pass's identity; strict/loose: the state hash with and without
    /// vertex and index buffers; params: the draw parameters; uniform_written: constant buffer data
    /// was written or bound since the previous draw; prepare_ns: the draw's time on this thread.
    /// dirty_raised: a 3D dirty flag other than the vertex and index buffer ones was raised since
    /// the previous draw (ends a run whose hashes still match; counted apart).
    void OnDraw(const void* framebuffer, u64 strict, u64 loose, u64 params, bool uniform_written,
                bool dirty_raised, u64 pipeline_hash, u64 prepare_ns, u64 now) {
        if (framebuffer != pass_framebuffer) {
            ClosePass();
            pass_framebuffer = framebuffer;
        }
        pass.hash = Mix(pass.hash, Mix(strict, params));
        for (size_t part = 0; part < PartCount; ++part) {
            pass.parts[part] = Mix(pass.parts[part], next_parts[part]);
        }
        next_parts = {};
        ++pass.draws;
        pass.ns += prepare_ns;
        strict_run.Step(strict, uniform_written, dirty_raised, prepare_ns, pipeline_hash, *this,
                        true);
        loose_run.Step(loose, uniform_written, dirty_raised, prepare_ns, pipeline_hash, *this,
                       false);
        MaybeReport(now);
    }

    /// Something other than a draw ended the pass's run of draws (a clear, a dispatch, a copy).
    void OnOther() {
        strict_run.End(*this, true);
        loose_run.End(*this, false);
        ++pass.others;
    }

    void OnFrame(u64 now) {
        ClosePass();
        pass_framebuffer = nullptr;
        std::unordered_multiset<u64> previous_set;
        for (const Pass& old : previous) {
            previous_set.insert(old.hash);
        }
        for (size_t i = 0; i < current.size(); ++i) {
            const Pass& p = current[i];
            stats.passes += 1;
            stats.draws += p.draws;
            stats.ns += p.ns;
            stats.others += p.others;
            if (i < previous.size() && previous[i].hash == p.hash) {
                stats.passes_at += 1;
                stats.draws_at += p.draws;
                stats.ns_at += p.ns;
            } else if (i < previous.size()) {
                const Pass& old = previous[i];
                if (old.draws != p.draws) {
                    ++stats.first_part[PartDrawCount];
                    ++stats.any_part[PartDrawCount];
                } else {
                    bool first = true;
                    for (size_t part = PartFramebuffer; part < PartCount; ++part) {
                        if (old.parts[part] != p.parts[part]) {
                            ++stats.any_part[part];
                            if (first) {
                                ++stats.first_part[part];
                                first = false;
                            }
                        }
                    }
                }
            }
            if (const auto it = previous_set.find(p.hash); it != previous_set.end()) {
                previous_set.erase(it);
                stats.passes_any += 1;
                stats.draws_any += p.draws;
                stats.ns_any += p.ns;
            }
        }
        previous = std::move(current);
        current.clear();
        ++stats.frames;
        MaybeReport(now);
    }

private:
    struct Pass {
        u64 hash = 0x6a09e667f3bcc908ULL;
        u64 draws = 0;
        u64 ns = 0;
        u64 others = 0;
        std::array<u64, PartCount> parts{};
    };

    struct RunStats {
        u64 runs = 0;          ///< runs of 2 or more draws
        u64 draws = 0;         ///< draws in those runs
        u64 removed = 0;       ///< draws a merge removes (run length - 1)
        u64 removed_ns = 0;    ///< their prepare time
        u64 uniform_runs = 0;  ///< runs with constant buffer data written inside them
        u64 uniform_removed = 0;
        u64 removed_clean_ns = 0; ///< prepare time of removed draws in runs with no writes
        u64 dirty_breaks = 0;     ///< runs the hashes would continue, ended by a dirty flag
        std::unordered_map<u64, u64> removed_by_pipeline;
    };

    struct Run {
        u64 state = 0;
        u64 length = 0;
        u64 ns_after_first = 0;
        bool uniform = false;
        u64 pipeline = 0;

        void Step(u64 next, bool uniform_written, bool dirty_raised, u64 ns, u64 pipeline_hash,
                  Sizer& sizer, bool strict) {
            if (length != 0 && next == state && dirty_raised) {
                RunStats& s = strict ? sizer.stats.strict : sizer.stats.loose;
                ++s.dirty_breaks;
            } else if (length != 0 && next == state) {
                ++length;
                ns_after_first += ns;
                uniform |= uniform_written;
                return;
            }
            End(sizer, strict);
            state = next;
            length = 1;
            ns_after_first = 0;
            uniform = false;
            pipeline = pipeline_hash;
        }

        void End(Sizer& sizer, bool strict) {
            if (length >= 2) {
                RunStats& s = strict ? sizer.stats.strict : sizer.stats.loose;
                s.runs += 1;
                s.draws += length;
                s.removed += length - 1;
                s.removed_ns += ns_after_first;
                if (uniform) {
                    s.uniform_runs += 1;
                    s.uniform_removed += length - 1;
                } else {
                    s.removed_clean_ns += ns_after_first;
                }
                s.removed_by_pipeline[pipeline] += length - 1;
            }
            length = 0;
        }
    };

    struct Stats {
        u64 frames = 0;
        u64 passes = 0, passes_at = 0, passes_any = 0;
        u64 draws = 0, draws_at = 0, draws_any = 0;
        u64 ns = 0, ns_at = 0, ns_any = 0;
        u64 others = 0;
        std::array<u64, PartCount> first_part{}; ///< misses at a position, by first differing part
        std::array<u64, PartCount> any_part{};   ///< ... by every differing part
        RunStats strict;
        RunStats loose;
    };

    void ClosePass() {
        strict_run.End(*this, true);
        loose_run.End(*this, false);
        if (pass.draws != 0) {
            current.push_back(pass);
        }
        pass = Pass{};
    }

    static std::string Top(const std::unordered_map<u64, u64>& by_pipeline, double seconds) {
        std::vector<std::pair<u64, u64>> sorted(by_pipeline.begin(), by_pipeline.end());
        std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.second > b.second; });
        std::string out;
        for (size_t i = 0; i < sorted.size() && i < 6; ++i) {
            out += fmt::format("{}{:016x} {:.0f}/s", out.empty() ? "" : ", ", sorted[i].first,
                               static_cast<double>(sorted[i].second) / seconds);
        }
        return out;
    }

    void MaybeReport(u64 now) {
        if (window_start == 0) {
            window_start = now;
            return;
        }
        if (now - window_start < 5'000'000'000ULL || stats.frames == 0) {
            return;
        }
        const double seconds = static_cast<double>(now - window_start) / 1e9;
        const auto pct = [](u64 part, u64 whole) {
            return whole == 0 ? 0.0 : 100.0 * static_cast<double>(part) / static_cast<double>(whole);
        };
        const auto ms_s = [&](u64 ns) { return static_cast<double>(ns) / 1e6 / seconds; };
        LOG_INFO(Render_Vulkan,
                 "Pass replay sizing in {:.1f} s ({} frames, {:.1f} passes and {:.0f} draws a "
                 "frame, {:.1f} other breaks a frame): same as last frame's pass at its position "
                 "{:.1f}% of passes, {:.1f}% of draws, {:.1f} ms/s of {:.1f} prepare; anywhere in "
                 "last frame {:.1f}% / {:.1f}% / {:.1f} ms/s (framebuffer and view identity by "
                 "object errs low: a re-created target never matches; unhashed constant buffer "
                 "contents err high)",
                 seconds, stats.frames,
                 static_cast<double>(stats.passes) / static_cast<double>(stats.frames),
                 static_cast<double>(stats.draws) / static_cast<double>(stats.frames),
                 static_cast<double>(stats.others) / static_cast<double>(stats.frames),
                 pct(stats.passes_at, stats.passes), pct(stats.draws_at, stats.draws),
                 ms_s(stats.ns_at), ms_s(stats.ns), pct(stats.passes_any, stats.passes),
                 pct(stats.draws_any, stats.draws), ms_s(stats.ns_any));
        std::string first_list;
        std::string any_list;
        for (size_t part = 0; part < PartCount; ++part) {
            first_list += fmt::format("{}{} {:.1f}", first_list.empty() ? "" : ", ",
                                      PartNames[part],
                                      static_cast<double>(stats.first_part[part]) /
                                          static_cast<double>(stats.frames));
            if (part != PartDrawCount) {
                any_list += fmt::format("{}{} {:.1f}", any_list.empty() ? "" : ", ",
                                        PartNames[part],
                                        static_cast<double>(stats.any_part[part]) /
                                            static_cast<double>(stats.frames));
            }
        }
        LOG_INFO(Render_Vulkan,
                 "Pass replay misses at a position, passes a frame by the first part that "
                 "differs: {}; by every part that differs (same draw count): {}",
                 first_list, any_list);
        const auto runs_line = [&](const char* kind, const RunStats& r) {
            LOG_INFO(Render_Vulkan,
                     "Multi-draw sizing ({}) in {:.1f} s: a merge removes {:.0f} draws/s with no "
                     "constant buffer write or bind between them ({:.1f} ms/s of prepare), {:.0f} "
                     "draws/s in all; {:.0f} runs/s of {:.0f} draws/s (mean length {:.2f}), "
                     "{:.0f} runs/s with writes inside (only constant buffer methods are seen, "
                     "not CPU-written banks), {:.0f}/s runs ended by a dirty flag alone; top "
                     "pipelines by removed draws: {}",
                     kind, seconds, static_cast<double>(r.removed - r.uniform_removed) / seconds,
                     ms_s(r.removed_clean_ns), static_cast<double>(r.removed) / seconds,
                     static_cast<double>(r.runs) / seconds,
                     static_cast<double>(r.draws) / seconds,
                     r.runs == 0 ? 0.0
                                 : static_cast<double>(r.draws) / static_cast<double>(r.runs),
                     static_cast<double>(r.uniform_runs) / seconds,
                     static_cast<double>(r.dirty_breaks) / seconds,
                     Top(r.removed_by_pipeline, seconds));
        };
        runs_line("same buffers", stats.strict);
        runs_line("same guest buffers, addresses folding into first vertex or index",
                  stats.loose);
        stats = Stats{};
        window_start = now;
    }

    const void* pass_framebuffer{};
    std::array<u64, PartCount> next_parts{};
    Pass pass;
    std::vector<Pass> current;
    std::vector<Pass> previous;
    Run strict_run;
    Run loose_run;
    Stats stats;
    u64 window_start{};
};

} // namespace VideoCommon::Nx2PassReplaySizing
