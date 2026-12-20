// SPDX-FileCopyrightText: Copyright 2026 Dufolium Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include "common/common_types.h"

namespace Common {

/// A title matched by a salted hash of its program id, so source and tables hold no title ids.
/// Compare with a program id: `program_id == key` hashes the id (C++20 gives != and the swap).
struct TitleKey {
    u64 hash;

    static constexpr u64 Of(u64 program_id) {
        u64 h = 0xcbf29ce484222325ULL;
        constexpr char salt[] = "dufolium-title-v1:";
        for (std::size_t i = 0; i + 1 < sizeof(salt); ++i) {
            h = (h ^ static_cast<u8>(salt[i])) * 0x100000001b3ULL;
        }
        for (int i = 0; i < 8; ++i) {
            h = (h ^ ((program_id >> (8 * i)) & 0xff)) * 0x100000001b3ULL;
        }
        return h;
    }

    friend constexpr bool operator==(const TitleKey& key, u64 program_id) {
        return key.hash == Of(program_id);
    }
    friend constexpr bool operator==(const TitleKey&, const TitleKey&) = default;
};

} // namespace Common
