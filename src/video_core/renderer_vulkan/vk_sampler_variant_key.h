// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <vulkan/vulkan_core.h>

#include "common/common_types.h"

namespace Vulkan {

class SamplerVariantKey {
public:
    enum Flag : u32 {
        ReduceAnisotropy = 1U << 0,
        ForceNearest = 1U << 1,
        DropReduction = 1U << 2,
        DropCustomBorder = 1U << 3,
        SrgbBorder = 1U << 4,
        // Vulkan leaves plain samples through a compare sampler undefined; force compare off.
        DropCompare = 1U << 5,
    };

    constexpr void Set(Flag flag, bool enabled) noexcept {
        value = enabled ? value | flag : value & ~flag;
    }

    [[nodiscard]] constexpr bool Test(Flag flag) const noexcept {
        return (value & flag) != 0;
    }

    constexpr void SetSwizzle(const VkComponentMapping& mapping) noexcept {
        value = (value & FLAGS_MASK) | (static_cast<u32>(mapping.r) << 6) |
                (static_cast<u32>(mapping.g) << 9) | (static_cast<u32>(mapping.b) << 12) |
                (static_cast<u32>(mapping.a) << 15);
    }

    [[nodiscard]] constexpr VkComponentMapping Swizzle() const noexcept {
        return {
            static_cast<VkComponentSwizzle>((value >> 6) & 7),
            static_cast<VkComponentSwizzle>((value >> 9) & 7),
            static_cast<VkComponentSwizzle>((value >> 12) & 7),
            static_cast<VkComponentSwizzle>((value >> 15) & 7),
        };
    }

    constexpr void ClearSwizzle() noexcept {
        value &= FLAGS_MASK;
    }

    [[nodiscard]] constexpr bool HasSwizzle() const noexcept {
        return (value & ~FLAGS_MASK) != 0;
    }

    constexpr bool operator==(const SamplerVariantKey&) const noexcept = default;

private:
    static constexpr u32 FLAGS_MASK = (1U << 6) - 1;
    // Six flags and four three-bit Vulkan swizzles fit in a register-sized key.
    u32 value{};
};

static_assert(VK_COMPONENT_SWIZZLE_IDENTITY == 0);
static_assert(VK_COMPONENT_SWIZZLE_A < (1U << 3));
static_assert(sizeof(SamplerVariantKey) == sizeof(u32));

} // namespace Vulkan
