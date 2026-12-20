// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;

/// DUFOLIUM_PIPELINE_STATS=1: log every driver statistic (registers, spills, code size) of each
/// compute pipeline, by shader hash.
bool PipelineStatsLogEnabled();
/// DUFOLIUM_PIPELINE_IR=<hash[,hash...]>: also write matching pipelines' internal
/// representations (the driver's IR and ISA) to the log directory.
bool PipelineIrRequested(u64 shader_hash);
std::optional<u64> PipelineIrMatch(u64 census_hash, std::span<const u64> shader_hashes);
void LogPipelineStatistics(const Device& device, VkPipeline pipeline, u64 shader_hash,
                           std::optional<u64> ir_match = std::nullopt);

class PipelineStatistics {
public:
    explicit PipelineStatistics(const Device& device_);
    void Collect(const Device& device, VkPipeline pipeline);
    void Report() const;

private:
    struct Stats {
        u64 code_size{};
        u64 register_count{};
        u64 sgpr_count{};
        u64 vgpr_count{};
        u64 branches_count{};
        u64 basic_block_count{};
    };
    mutable std::mutex mutex;
    std::vector<Stats> collected_stats;
};

} // namespace Vulkan
