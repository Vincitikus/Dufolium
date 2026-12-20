// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string_view>

#include "common/common_types.h"

namespace Vulkan {

struct ImageWatchTarget {
    u32 image_id{};
    GPUVAddr gpu_addr{};
    u64 range_bytes{};
    u32 width{};
    u32 height{};
    u32 depth{};
    u32 layers{};
    u32 mips{};
    u32 format{};
    u32 samples{};
    float scale{1.0f};
};

[[nodiscard]] bool ImageWatchEnabled() noexcept;
[[nodiscard]] bool ImageWatchDrawsEnabled() noexcept;

void ImageWatchCreate(const ImageWatchTarget& target);
void ImageWatchDelete(const ImageWatchTarget& target);
void ImageWatchJoin(const ImageWatchTarget& target, GPUVAddr other_addr, bool copied);
void ImageWatchUpload(const ImageWatchTarget& target, u64 bytes, u64 xxh64, u64 zero_bytes,
                      std::string_view reason);
void ImageWatchCpuWrite(const ImageWatchTarget& target, GPUVAddr write_addr, u64 size);
void ImageWatchDownload(const ImageWatchTarget& target, u64 bytes);
void ImageWatchCopy(std::string_view op, const ImageWatchTarget& src, const ImageWatchTarget& dst,
                    std::string_view region);
void ImageWatchPass(const ImageWatchTarget& target, std::string_view extra);
void ImageWatchPassEnd(std::string_view extra);
void ImageWatchClear(const ImageWatchTarget& target, std::string_view extra);
void ImageWatchClearDropped(const ImageWatchTarget& target, u32 queued_image_id,
                            u32 replacement_image_id);
[[nodiscard]] bool ImageWatchMatches(const ImageWatchTarget& target);
void ImageWatchSample(const ImageWatchTarget& target, u64 pipeline_hash, std::string_view extra);
void ImageWatchDump(const ImageWatchTarget& target, u64 pipeline_hash, std::string_view extra);

} // namespace Vulkan
