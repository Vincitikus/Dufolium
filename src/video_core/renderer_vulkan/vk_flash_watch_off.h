// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <span>

#include "common/common_types.h"

namespace Vulkan {

class Device;
class ImageView;
class MemoryAllocator;
class Scheduler;

/// Built without the flash-watch tool (CMake DUFOLIUM_FLASH_WATCH=OFF): every call is a no-op.
class FlashWatch {
public:
    explicit FlashWatch(const Device&, MemoryAllocator&, Scheduler&) {}

    [[nodiscard]] constexpr bool Enabled() const noexcept {
        return false;
    }
    [[nodiscard]] constexpr bool WatchesPasses() const noexcept {
        return false;
    }
    [[nodiscard]] constexpr u32 CurrentPassIndex() const noexcept {
        return 0;
    }
    bool BeginPass(const void*, std::span<ImageView* const>) {
        return false;
    }
    void NoteDraw(std::span<const u64>) {}
    bool EndPass() {
        return false;
    }
    void NoteDispatch(u64, std::span<ImageView* const>) {}
    void NotePresent(ImageView&) {}
    void TickFrame() {}
};

} // namespace Vulkan
