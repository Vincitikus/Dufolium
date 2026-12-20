// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cmath>
#include <optional>
#include <string_view>
#include <utility>
#include "common/common_types.h"
#include "common/title_key.h"
#include "video_core/textures/texture.h"

namespace VideoCommon::NetworkUpscale {

constexpr Common::TitleKey ProgramId{0x34e63b3014438402ULL};
// NativeProgramKey of the captured DLSS final output pass, not its lowered shader hash.
constexpr u64 OutputProgramKey = 0x14b4222bbe23abeeULL;
constexpr u64 PrepassProgramKey = 0x4cbf6eff32525aecULL;
constexpr Common::TitleKey SpatialProgramId{0xc77de81ad3be45e5ULL};
constexpr u64 SpatialPrepassProgramKey = 0xd686ca0b9fad9e6dULL;
constexpr u64 SpatialOutputProgramKey = 0x7d3764ff101bec27ULL;
// One-pass upscale networks replaced by a bilinear 2D blit, one row per title. Each row names the
// title, the network's NativeProgramKeys (a title that builds one program per input resolution
// lists each; unused slots are 0), the cb0 offsets of its input and output image handles,
// the TIC formats both must have, the render-target formats the blit uses, the switch that
// forces it (=1 on, =0 off), and whether it is on when the switch is unset. A key of 0 never
// matches (a slot whose key is still to be measured).
struct NetworkUpscaleRow {
    Common::TitleKey program_id;
    std::array<u64, 4> native_keys;
    u32 input_offset;
    u32 output_offset;
    Tegra::Texture::TextureFormat input_format;
    Tegra::Texture::TextureFormat output_format;
    u32 input_blit_format;  // Tegra::RenderTargetFormat (gpu.h is not included here)
    u32 output_blit_format;
    const char* env;
    bool default_on;
};
inline constexpr std::array NetworkUpscaleRows{
    // v131072: scene colour RGBA16F 1600x900 at cb0+0x90 -> sRGB RGBA8 1920x1080 at +0xa0
    NetworkUpscaleRow{SpatialProgramId, {0xc7667271248a7fadULL}, 0x90, 0xa0,
                      Tegra::Texture::TextureFormat::R16G16B16A16,
                      Tegra::Texture::TextureFormat::A8B8G8R8,
                      0xCA /* R16G16B16A16_FLOAT */, 0xD6 /* A8B8G8R8_SRGB */,
                      "DUFOLIUM_UPSCALE_REPLACE_1", true},
    // B10G11R11_FLOAT input at cb0+0x60 -> 1920x1080 at +0x70 (12 KiB weights at +0x50), one
    // program per input size, each about 0.5 s a frame on emulated tensor ops: 1280x720,
    // 1397x786, 960x540 (keys measured on O1); a fourth size's key is still to measure. On by
    // default (a cutscene and gameplay went from 1.7 to about 93 fps); =0 keeps the network.
    NetworkUpscaleRow{Common::TitleKey{0x8624ce724a3ef1cfULL},
                      {0x23ad32f618fdd979ULL, 0x18c7fbbd5e6f9cb8ULL, 0xfacfa60fe17032a5ULL}, 0x60,
                      0x70,
                      Tegra::Texture::TextureFormat::B10G11R11,
                      Tegra::Texture::TextureFormat::B10G11R11,
                      0xE0 /* B10G11R11_FLOAT */, 0xE0 /* B10G11R11_FLOAT */,
                      "DUFOLIUM_UPSCALE_REPLACE_2", true},
};
constexpr u32 PrepassColorOffset = 0x278;
constexpr u32 JitterOffset = 0x1b0;
constexpr u32 OutputColorInputOffset = 0x328;
constexpr u32 OutputColorOffset = 0x348;

struct Passes {
    u64 prepass;
    u64 output;
    bool spatial_only;
};

template <typename Id>
constexpr std::optional<Passes> CapturedPasses(Id program_id) {
    if (program_id == ProgramId) {
        return Passes{PrepassProgramKey, OutputProgramKey, false};
    }
    if (program_id == SpatialProgramId) {
        return Passes{SpatialPrepassProgramKey, SpatialOutputProgramKey, true};
    }
    return std::nullopt;
}

struct JitterSample {
    GPUVAddr color{};
    u32 width{}, height{};
    std::array<f32, 2> offset{};
};

class FrameJitter {
public:
    void Capture(GPUVAddr color, u32 width, u32 height, std::array<f32, 2> offset) {
        sample.reset();
        if (color == 0 || width == 0 || height == 0 ||
            !std::isfinite(offset[0]) || !std::isfinite(offset[1]) ||
            std::abs(offset[0]) > 0.5f || std::abs(offset[1]) > 0.5f) {
            return;
        }
        sample = JitterSample{color, width, height, offset};
    }

    // Consume on every output attempt, even if its resources cannot be used.
    std::optional<JitterSample> Take() {
        return std::exchange(sample, std::nullopt);
    }

private:
    std::optional<JitterSample> sample;
};

template <typename Id>
inline bool UseReplacement(Id program_id, u64 native_key, const char* option) {
    const auto passes = CapturedPasses(program_id);
    return passes && native_key == passes->output &&
           (option == nullptr || (std::string_view{option} == "fsr" || std::string_view{option} == "dlss"));
}

inline bool PlainImage(const Tegra::Texture::TICEntry& image) {
    using namespace Tegra::Texture;
    return (image.texture_type == TextureType::Texture2D ||
            image.texture_type == TextureType::Texture2DNoMipmap) && image.IsBlockLinear() &&
           image.Depth() == 1 && image.BaseLayer() == 0 &&
           image.max_mip_level == 0 && image.Address() != 0;
}

inline bool SpatialColor(const Tegra::Texture::TICEntry& image,
                         Tegra::Texture::TextureFormat format,
                         Tegra::Texture::ComponentType component, bool srgb) {
    using namespace Tegra::Texture;
    return PlainImage(image) && image.format == format && (image.srgb_conversion != 0) == srgb &&
           image.r_type == component && image.g_type == component &&
           image.b_type == component && image.a_type == component &&
           image.x_source == SwizzleSource::R && image.y_source == SwizzleSource::G &&
           image.z_source == SwizzleSource::B && image.w_source == SwizzleSource::A &&
           image.res_min_mip_level == 0 && image.res_max_mip_level == 0 &&
           image.msaa_mode == MsaaMode::Msaa1x1 && image.block_width == 0 &&
           image.block_depth == 0 && image.is_sparse == 0;
}

inline bool ValidInput(const Tegra::Texture::TICEntry& input, bool spatial_only = false) {
    using namespace Tegra::Texture;
    if (spatial_only) {
        return SpatialColor(input, TextureFormat::A8B8G8R8, ComponentType::UNORM, true);
    }
    return input.format == TextureFormat::B10G11R11 && input.IsBlockLinear();
}

inline bool ValidPair(const Tegra::Texture::TICEntry& input,
                      const Tegra::Texture::TICEntry& output, bool spatial_only = false) {
    using namespace Tegra::Texture;
    if (spatial_only) {
        return ValidInput(input, true) &&
               SpatialColor(output, TextureFormat::R16G16B16A16, ComponentType::FLOAT, false) &&
               input.Address() != output.Address() && input.Width() == output.Width() &&
               input.Height() == output.Height();
    }
    return PlainImage(input) && PlainImage(output) &&
           input.format == TextureFormat::B10G11R11 && output.format == TextureFormat::B10G11R11 &&
           input.Address() != output.Address() && output.Width() > input.Width() &&
           output.Height() > input.Height();
}

// A successful substitute dispatch, not a shader rejection. Never cache it as a failure.
struct DispatchReplaced {};

} // namespace VideoCommon::NetworkUpscale
