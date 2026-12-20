// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "video_core/renderer_vulkan/vk_image_watch.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#include "video_core/renderer_vulkan/vk_frame_dump.h"

namespace Vulkan {
namespace {

enum class RuleKind { Address, SideAtLeast };

struct Rule {
    RuleKind kind{};
    u64 value{};
};

std::atomic<bool> g_enabled{};
std::atomic<bool> g_draws{};
std::atomic<u32> g_target_id_next{1};
std::atomic<u32> g_line_count{};
std::atomic<bool> g_capped{};

std::mutex g_mutex;
std::vector<Rule> g_rules;
std::vector<std::pair<GPUVAddr, u32>> g_addr_ids;
std::vector<std::pair<u32, std::pair<u64, u64>>> g_watched_ranges;
std::set<std::pair<u32, u64>> g_dumped_pipelines;
std::set<std::tuple<u64, u32, u64, u64>> g_samples_this_frame;
std::vector<ImageWatchTarget> g_active_pass_targets;
std::string g_dump_dir;
u64 g_sample_frame{};

constexpr u32 MaxLines = 50'000;
[[maybe_unused]] constexpr std::array<std::string_view, 4> kWatchOpProof{
    "op=sample", "op=pass_end", "op=dump", "clear_dropped"};

u64 ParseHexU64(std::string_view text) {
    u64 out{};
    const char* first = text.data();
    const char* last = text.data() + text.size();
    if (text.starts_with("0x") || text.starts_with("0X")) {
        first += 2;
    }
    std::from_chars_result result = std::from_chars(first, last, out, 16);
    return result.ec == std::errc{} ? out : 0;
}

u64 ParseDecU64(std::string_view text) {
    u64 out{};
    std::from_chars_result result = std::from_chars(text.data(), text.data() + text.size(), out, 10);
    return result.ec == std::errc{} ? out : 0;
}

void InitOnce() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* const env = std::getenv("DUFOLIUM_IMAGE_WATCH");
        if (!env || *env == '\0') {
            return;
        }
        std::string_view cfg{env};
        size_t start = 0;
        while (start < cfg.size()) {
            const size_t comma = cfg.find(',', start);
            const size_t end = comma == std::string_view::npos ? cfg.size() : comma;
            std::string_view item = cfg.substr(start, end - start);
            if (item.starts_with("side>=")) {
                g_rules.push_back({.kind = RuleKind::SideAtLeast, .value = ParseDecU64(item.substr(6))});
            } else if (!item.empty()) {
                g_rules.push_back({.kind = RuleKind::Address, .value = ParseHexU64(item)});
            }
            start = end + (comma == std::string_view::npos ? 0 : 1);
            if (comma == std::string_view::npos) {
                break;
            }
        }
        const char* const dump_dir = std::getenv("DUFOLIUM_IMAGE_WATCH_DIR");
        const char* const draws = std::getenv("DUFOLIUM_IMAGE_WATCH_DRAWS");
        if (dump_dir && *dump_dir != '\0') {
            g_dump_dir = dump_dir;
        }
        g_draws.store(draws && *draws != '\0' && *draws != '0', std::memory_order_relaxed);
        if (!g_rules.empty()) {
            g_enabled.store(true, std::memory_order_relaxed);
            LOG_INFO(Render_Vulkan, "Image watch: on, {}{}", cfg,
                     dump_dir && *dump_dir != '\0' ? fmt::format(" dir={}", dump_dir) : "");
        }
    });
}

bool Matches(const ImageWatchTarget& target) {
    const u64 begin = target.gpu_addr;
    const u64 size = target.range_bytes != 0 ? target.range_bytes
                                             : std::max<u64>(1, u64{target.width} * target.height *
                                                                    std::max<u32>(1, target.layers) * 4);
    const u64 end = begin + size;
    const auto overlaps_watched = [&] {
        std::scoped_lock lock{g_mutex};
        return std::ranges::any_of(g_watched_ranges, [&](const auto& item) {
            const auto [watched_begin, watched_end] = item.second;
            return begin < watched_end && watched_begin < end;
        });
    };
    if (g_rules.empty()) {
        return overlaps_watched();
    }
    const u64 side = std::max<u64>(target.width, target.height);
    bool direct_match = false;
    for (const Rule& rule : g_rules) {
        if (rule.kind == RuleKind::SideAtLeast) {
            if (side >= rule.value) {
                direct_match = true;
                break;
            }
        } else if (rule.value >= begin && rule.value < end) {
            direct_match = true;
            break;
        }
    }
    if (direct_match) {
        return true;
    }
    return overlaps_watched();
}

u32 TargetId(const ImageWatchTarget& target) {
    if (target.image_id != 0) {
        return target.image_id;
    }
    std::scoped_lock lock{g_mutex};
    const auto it = std::find_if(g_addr_ids.begin(), g_addr_ids.end(), [&](const auto& pair) {
        return pair.first == target.gpu_addr;
    });
    if (it != g_addr_ids.end()) {
        return it->second;
    }
    const u32 id = g_target_id_next.fetch_add(1, std::memory_order_relaxed);
    g_addr_ids.emplace_back(target.gpu_addr, id);
    return id;
}

void LogLine(const ImageWatchTarget& target, std::string_view op, std::string_view extra) {
    if (!g_enabled.load(std::memory_order_relaxed) || !Matches(target)) {
        return;
    }
    const u32 line = g_line_count.fetch_add(1, std::memory_order_relaxed);
    if (line >= MaxLines) {
        if (!g_capped.exchange(true, std::memory_order_relaxed)) {
            LOG_INFO(Render_Vulkan, "Image watch: capped");
        }
        return;
    }
    LOG_INFO(Render_Vulkan,
             "Image watch: frame={} id={} addr={:#x} {}x{}x{} mips={} fmt={} samples={} scale={} "
             "op={}{}{}",
             ZetaTraceFrame(), TargetId(target), target.gpu_addr, target.width,
             target.height, target.layers, target.mips, target.format, target.samples, target.scale,
             op, extra.empty() ? "" : " ", extra);
}

} // namespace

bool ImageWatchEnabled() noexcept {
    InitOnce();
    return g_enabled.load(std::memory_order_relaxed);
}

bool ImageWatchDrawsEnabled() noexcept {
    InitOnce();
    return g_draws.load(std::memory_order_relaxed);
}

void ImageWatchCreate(const ImageWatchTarget& target) {
    InitOnce();
    if (Matches(target)) {
        const u32 id = TargetId(target);
        std::scoped_lock lock{g_mutex};
        const u64 size = target.range_bytes != 0 ? target.range_bytes
                                                 : std::max<u64>(1, u64{target.width} * target.height *
                                                                        std::max<u32>(1, target.layers) * 4);
        const u64 begin = target.gpu_addr;
        const u64 end = begin + size;
        g_watched_ranges.push_back({id, {begin, end}});
    }
    LogLine(target, "create", {});
}

void ImageWatchDelete(const ImageWatchTarget& target) {
    InitOnce();
    const u32 id = TargetId(target);
    {
        std::scoped_lock lock{g_mutex};
        std::erase_if(g_watched_ranges, [id](const auto& item) { return item.first == id; });
    }
    LogLine(target, "delete", {});
}

void ImageWatchJoin(const ImageWatchTarget& target, GPUVAddr other_addr, bool copied) {
    InitOnce();
    LogLine(target, "join", fmt::format("other={:#x} copied={}", other_addr, copied ? 1 : 0));
}

void ImageWatchUpload(const ImageWatchTarget& target, u64 bytes, u64 xxh64, u64 zero_bytes,
                      std::string_view reason) {
    InitOnce();
    LogLine(target, "upload",
            fmt::format("bytes={} hash={:016x} zero={} reason={}", bytes, xxh64, zero_bytes,
                        reason));
}

void ImageWatchCpuWrite(const ImageWatchTarget& target, GPUVAddr write_addr, u64 size) {
    InitOnce();
    LogLine(target, "cpu_write", fmt::format("range=[{:#x}, {:#x})", write_addr, write_addr + size));
}

void ImageWatchDownload(const ImageWatchTarget& target, u64 bytes) {
    InitOnce();
    LogLine(target, "download", fmt::format("bytes={}", bytes));
}

void ImageWatchCopy(std::string_view op, const ImageWatchTarget& src, const ImageWatchTarget& dst,
                    std::string_view region) {
    InitOnce();
    LogLine(dst, op,
            fmt::format("src={:#x} src_size={}x{}x{} {}", src.gpu_addr, src.width, src.height,
                        src.layers, region));
}

void ImageWatchPass(const ImageWatchTarget& target, std::string_view extra) {
    InitOnce();
    LogLine(target, "pass", extra);
    if (Matches(target)) {
        std::scoped_lock lock{g_mutex};
        g_active_pass_targets.push_back(target);
    }
}

void ImageWatchPassEnd(std::string_view extra) {
    InitOnce();
    std::vector<ImageWatchTarget> targets;
    {
        std::scoped_lock lock{g_mutex};
        targets.swap(g_active_pass_targets);
    }
    for (const auto& target : targets) {
        LogLine(target, "pass_end", extra);
    }
}

void ImageWatchClear(const ImageWatchTarget& target, std::string_view extra) {
    InitOnce();
    LogLine(target, "clear", extra);
}

void ImageWatchClearDropped(const ImageWatchTarget& target, u32 queued_image_id,
                            u32 replacement_image_id) {
    InitOnce();
    LogLine(target, "clear_dropped",
            fmt::format("queued_id={} replacement_id={}", queued_image_id, replacement_image_id));
}

bool ImageWatchMatches(const ImageWatchTarget& target) {
    InitOnce();
    return Matches(target);
}

void ImageWatchSample(const ImageWatchTarget& target, u64 pipeline_hash, std::string_view extra) {
    InitOnce();
    if (!Matches(target)) {
        return;
    }
    const u64 frame = ZetaTraceFrame();
    if (frame != g_sample_frame) {
        std::scoped_lock lock{g_mutex};
        if (frame != g_sample_frame) {
            g_sample_frame = frame;
            g_samples_this_frame.clear();
        }
    }
    const auto key = std::make_tuple(frame, TargetId(target), target.gpu_addr, pipeline_hash);
    {
        std::scoped_lock lock{g_mutex};
        if (!g_samples_this_frame.insert(key).second) {
            return;
        }
    }
    LogLine(target, "sample", fmt::format("pipeline={:#x} {}", pipeline_hash, extra));
}

void ImageWatchDump(const ImageWatchTarget& target, u64 pipeline_hash, std::string_view extra) {
    InitOnce();
    if (g_dump_dir.empty() || !Matches(target)) {
        return;
    }
    const u32 id = TargetId(target);
    {
        std::scoped_lock lock{g_mutex};
        if (!g_dumped_pipelines.insert({id, pipeline_hash}).second) {
            return;
        }
    }
    const std::filesystem::path dir = std::filesystem::path(g_dump_dir) /
                                      fmt::format("pipe-{:016x}", pipeline_hash);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (!ec) {
        const std::filesystem::path metadata = dir / "watch-metadata.txt";
        std::ofstream file(metadata, std::ios::binary | std::ios::trunc);
        if (file.is_open()) {
            const std::string text = fmt::format("pipeline={:#x}\n{}\n", pipeline_hash, extra);
            file.write(text.data(), static_cast<std::streamsize>(text.size()));
        }
    }
    LogLine(target, "dump", fmt::format("pipeline={:#x} dir={} {}", pipeline_hash, dir.string(), extra));
}

} // namespace Vulkan
