// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

/// Storage-pointer cbuf slots from evicted graphics pipelines, by key hash.
class EvictedPointerSlots {
public:
    static constexpr size_t NumPrograms = 6;
    using Slots = std::array<std::vector<u64>, NumPrograms>;

    void Remember(u64 key_hash, const Slots& slots) {
        bool any = false;
        for (const auto& keys : slots) {
            any |= !keys.empty();
        }
        if (!any) {
            return;
        }
        if (!entries.contains(key_hash) && entries.size() >= MaxEntries) {
            entries.erase(entries.begin());
        }
        entries.insert_or_assign(key_hash, slots);
    }

    [[nodiscard]] std::optional<Slots> Take(u64 key_hash) {
        auto node = entries.extract(key_hash);
        if (node.empty()) {
            return std::nullopt;
        }
        return std::move(node.mapped());
    }

private:
    static constexpr size_t MaxEntries = 8192;
    std::unordered_map<u64, Slots> entries;
};

} // namespace VideoCommon
