// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "common/common_types.h"
#include "common/container/unordered_map.h"
#include "common/container/unordered_set.h"

namespace Vulkan {

/// DUFOLIUM_TEST_FLAT_INDEXES (restart; default on, memory leftovers MMB-1, flat = win; =0 turns
/// it off): the pipeline lists' u64 lookup sets
/// and maps keep their entries in one open-addressing table (no heap node per entry) instead of
/// node-based std containers. Only lookups, inserts and erases: nobody iterates them, so the
/// order the two kinds keep is never seen.
[[nodiscard]] inline bool FlatIndexesOn() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_FLAT_INDEXES");
        return value == nullptr || value[0] != '0';
    }();
    return on;
}

/// Bytes a lookup container holds, from its own sizes (allocator rounding to 16 B included,
/// allocator headers not). Node kind: one node per entry plus one pointer per bucket; a libc++
/// node (Android) is next pointer + cached hash + value, a libstdc++ node of a u64 key is next
/// pointer + value (std::hash<u64> is not cached). Flat kind (boost unordered_flat_*): one slot
/// per bucket plus 16 B of metadata per group of 15 slots.
[[nodiscard]] constexpr u64 NodeKindBytes(u64 entries, u64 buckets, u64 value_size) noexcept {
#ifdef _LIBCPP_VERSION
    constexpr u64 header = 16;
#else
    constexpr u64 header = 8;
#endif
    return entries * ((header + value_size + 15) / 16 * 16) + buckets * sizeof(void*);
}
[[nodiscard]] constexpr u64 FlatKindBytes(u64 slots, u64 value_size) noexcept {
    return slots == 0 ? 0 : slots * value_size + (slots / 15 + 1) * 16;
}

/// A set of u64 keys, node-based or flat. The kind is chosen while empty (SetFlat).
class FlatIndexSet {
public:
    void SetFlat(bool on) {
        if (node.empty() && flat.empty()) {
            use_flat = on;
        }
    }
    [[nodiscard]] bool Flat() const noexcept {
        return use_flat;
    }
    /// True when `key` was not in the set.
    bool insert(u64 key) {
        return use_flat ? flat.insert(key).second : node.insert(key).second;
    }
    [[nodiscard]] bool contains(u64 key) const {
        return use_flat ? flat.contains(key) : node.contains(key);
    }
    size_t erase(u64 key) {
        return use_flat ? flat.erase(key) : node.erase(key);
    }
    [[nodiscard]] size_t size() const noexcept {
        return use_flat ? flat.size() : node.size();
    }
    [[nodiscard]] bool empty() const noexcept {
        return size() == 0;
    }
    /// DUFOLIUM_TEST_FLAT_INDEXES memory line: bytes this set holds now (either kind).
    [[nodiscard]] u64 HeldBytes() const noexcept {
        return use_flat ? FlatKindBytes(flat.bucket_count(), sizeof(u64))
                        : NodeKindBytes(node.size(), node.bucket_count(), sizeof(u64));
    }

private:
    bool use_flat{};
    std::unordered_set<u64> node;
    Common::unordered_set<u64> flat;
};

/// A u64 -> Value map, node-based or flat. The kind is chosen while empty (SetFlat).
template <typename Value>
class FlatIndexMap {
public:
    void SetFlat(bool on) {
        if (node.empty() && flat.empty()) {
            use_flat = on;
        }
    }
    [[nodiscard]] bool Flat() const noexcept {
        return use_flat;
    }
    /// The value now stored for `key` (the old one when it was there), and whether it was added.
    std::pair<Value, bool> try_emplace(u64 key, const Value& value) {
        if (use_flat) {
            const auto [it, inserted] = flat.try_emplace(key, value);
            return {it->second, inserted};
        }
        const auto [it, inserted] = node.try_emplace(key, value);
        return {it->second, inserted};
    }
    [[nodiscard]] bool contains(u64 key) const {
        return use_flat ? flat.contains(key) : node.contains(key);
    }
    [[nodiscard]] size_t size() const noexcept {
        return use_flat ? flat.size() : node.size();
    }
    /// DUFOLIUM_TEST_FLAT_INDEXES memory line: bytes this map holds now (either kind).
    [[nodiscard]] u64 HeldBytes() const noexcept {
        constexpr u64 value_size = sizeof(std::pair<const u64, Value>);
        return use_flat ? FlatKindBytes(flat.bucket_count(), value_size)
                        : NodeKindBytes(node.size(), node.bucket_count(), value_size);
    }

private:
    bool use_flat{};
    std::unordered_map<u64, Value> node;
    Common::unordered_map<u64, Value> flat;
};

} // namespace Vulkan
