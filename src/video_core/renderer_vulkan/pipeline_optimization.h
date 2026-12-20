// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <vector>
#include <cstdlib>
#include <array>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan.h"

namespace Vulkan {

/// DUFOLIUM_UNOPTIMIZED_HASHES=<hex>,<hex>,... (a test): these program hashes build with
/// DISABLE_OPTIMIZATION on any driver, for programs whose optimized build takes seconds.
inline const std::vector<u64>& UnoptimizedHashesFromEnv() {
    static const std::vector<u64> hashes = [] {
        std::vector<u64> result;
        const char* const value = std::getenv("DUFOLIUM_UNOPTIMIZED_HASHES");
        for (const char* cursor = value; cursor != nullptr && *cursor != '\0';) {
            char* end{};
            const u64 hash = std::strtoull(cursor, &end, 16);
            if (end == cursor) {
                break;
            }
            result.push_back(hash);
            cursor = *end == ',' ? end + 1 : end;
        }
        return result;
    }();
    return hashes;
}

inline bool BuildsUnoptimized(VkDriverId driver_id, u64 shader_hash) {
    if (const auto& listed = UnoptimizedHashesFromEnv();
        !listed.empty() && std::ranges::find(listed, shader_hash) != listed.end()) {
        return true;
    }
    // A game, driver 2.0.353 on an RX 6600 XT
    static constexpr std::array<u64, 2> amd_proprietary{
        0xeff3ccbe1438679dULL, // compute shader built as the AV1 intro starts: 6 min (#200)
        0xf9ea14a22394f5b1ULL, // compute shader built as the AV1 intro starts: 18 min (#200)
    };
    return driver_id == VK_DRIVER_ID_AMD_PROPRIETARY &&
           std::ranges::find(amd_proprietary, shader_hash) != amd_proprietary.end();
}

} // namespace Vulkan
