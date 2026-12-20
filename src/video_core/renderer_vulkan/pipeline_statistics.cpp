// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/ranges.h>

#include "common/common_types.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

using namespace std::string_view_literals;

static u64 GetUint64(const VkPipelineExecutableStatisticKHR& statistic) {
    switch (statistic.format) {
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
        return static_cast<u64>(statistic.value.i64);
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
        return statistic.value.u64;
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
        return static_cast<u64>(statistic.value.f64);
    default:
        return 0;
    }
}

bool PipelineStatsLogEnabled() {
    static const bool enabled = std::getenv("DUFOLIUM_PIPELINE_STATS") != nullptr;
    return enabled;
}

static const std::vector<u64>& PipelineIrHashes() {
    static const std::vector<u64> hashes = [] {
        std::vector<u64> list;
        if (const char* value = std::getenv("DUFOLIUM_PIPELINE_IR")) {
            list.reserve(16);
            for (char* end = nullptr; *value && list.size() < 16; value = *end ? end + 1 : end) {
                list.push_back(std::strtoull(value, &end, 16));
                if (end == value) {
                    break;
                }
            }
        }
        return list;
    }();
    return hashes;
}

bool PipelineIrRequested(u64 shader_hash) {
    const auto& hashes = PipelineIrHashes();
    return std::find(hashes.begin(), hashes.end(), shader_hash) != hashes.end();
}

std::optional<u64> PipelineIrMatch(u64 census_hash, std::span<const u64> shader_hashes) {
    const auto& hashes = PipelineIrHashes();
    for (const u64 hash : hashes) {
        if (hash == census_hash) {
            return hash;
        }
        for (const u64 shader_hash : shader_hashes) {
            if (shader_hash == hash) {
                return hash;
            }
        }
    }
    return std::nullopt;
}

void LogPipelineStatistics(const Device& device, VkPipeline pipeline, u64 shader_hash,
                           std::optional<u64> ir_match) {
    const std::vector properties{device.GetLogical().GetPipelineExecutablePropertiesKHR(pipeline)};
    const bool write_ir = ir_match.has_value() || PipelineIrRequested(shader_hash);
    if (ir_match) {
        LOG_INFO(Render_Vulkan, "Pipeline IR: census={:#016x} matched={:#016x}", shader_hash,
                 *ir_match);
    }
    for (u32 executable = 0; executable < static_cast<u32>(properties.size()); ++executable) {
        std::string line;
        for (const auto& statistic :
             device.GetLogical().GetPipelineExecutableStatisticsKHR(pipeline, executable)) {
            line += fmt::format(" | {}={}", statistic.name, GetUint64(statistic));
        }
        LOG_INFO(Render_Vulkan, "Pipeline stats {:#016x} {}:{}", shader_hash,
                 properties[executable].name, line);
        if (!write_ir) {
            continue;
        }
        for (const auto& [name, text] :
             device.GetLogical().GetPipelineExecutableInternalRepresentationsKHR(pipeline,
                                                                                 executable)) {
            std::string file_name = fmt::format("pipeline-{:016x}-{}-{}.txt", shader_hash,
                                                executable, name);
            for (char& c : file_name) {
                if (c == ' ' || c == '/') {
                    c = '_';
                }
            }
            const auto path = Common::FS::GetDufoliumPath(Common::FS::DufoliumPath::LogDir) / file_name;
            std::ofstream{path} << text;
            LOG_INFO(Render_Vulkan, "Pipeline IR {:016x} {} written to {}", shader_hash, name,
                     path.string());
        }
    }
}

PipelineStatistics::PipelineStatistics(const Device& device_) {}

void PipelineStatistics::Collect(const Device& device, VkPipeline pipeline) {
    const std::vector properties{device.GetLogical().GetPipelineExecutablePropertiesKHR(pipeline)};
    const u32 num_executables{static_cast<u32>(properties.size())};
    for (u32 executable = 0; executable < num_executables; ++executable) {
        const auto statistics{device.GetLogical().GetPipelineExecutableStatisticsKHR(pipeline, executable)};
        if (statistics.empty()) {
            continue;
        }
        Stats stage_stats;
        for (const auto& statistic : statistics) {
            const char* const name{statistic.name};
            if (name == "Binary Size"sv || name == "Code size"sv || name == "Instruction Count"sv) {
                stage_stats.code_size = GetUint64(statistic);
            } else if (name == "Register Count"sv) {
                stage_stats.register_count = GetUint64(statistic);
            } else if (name == "SGPRs"sv || name == "numUsedSgprs"sv) {
                stage_stats.sgpr_count = GetUint64(statistic);
            } else if (name == "VGPRs"sv || name == "numUsedVgprs"sv) {
                stage_stats.vgpr_count = GetUint64(statistic);
            } else if (name == "Branches"sv) {
                stage_stats.branches_count = GetUint64(statistic);
            } else if (name == "Basic Block Count"sv) {
                stage_stats.basic_block_count = GetUint64(statistic);
            }
        }
        std::scoped_lock lock{mutex};
        collected_stats.push_back(stage_stats);
    }
}

void PipelineStatistics::Report() const {
    double num{};
    Stats total;
    {
        std::scoped_lock lock{mutex};
        for (const Stats& stats : collected_stats) {
            total.code_size += stats.code_size;
            total.register_count += stats.register_count;
            total.sgpr_count += stats.sgpr_count;
            total.vgpr_count += stats.vgpr_count;
            total.branches_count += stats.branches_count;
            total.basic_block_count += stats.basic_block_count;
        }
        num = static_cast<double>(collected_stats.size());
    }
    std::string report;
    const auto add = [&](const char* fmt, u64 value) {
        if (value > 0) {
            report += fmt::format(fmt::runtime(fmt), static_cast<double>(value) / num);
        }
    };
    add("Code size:      {:9.03f}\n", total.code_size);
    add("Register count: {:9.03f}\n", total.register_count);
    add("SGPRs:          {:9.03f}\n", total.sgpr_count);
    add("VGPRs:          {:9.03f}\n", total.vgpr_count);
    add("Branches count: {:9.03f}\n", total.branches_count);
    add("Basic blocks:   {:9.03f}\n", total.basic_block_count);

    LOG_INFO(Render_Vulkan,
             "\nAverage pipeline statistics\n"
             "==========================================\n"
             "{}\n",
             report);
}

} // namespace Vulkan
