// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/settings.h"
#include "common/title_key.h"
#include "common/title_path_log.h"

namespace Settings {

inline constexpr Common::TitleKey PresetTitleId{0xe54c5cfd93e9f7a8ULL};

inline void SetTitlePresetRecommendedSettings(Values& settings, bool global) {
    const auto session = [global](auto& setting, auto value) {
        setting.SetGlobal(global);
        setting.SetValue(value);
    };
    session(settings.renderer_backend, RendererBackend::Vulkan);
    session(settings.resolution_setup, ResolutionSetup::Res1X);
    session(settings.gpu_accuracy, GpuAccuracy::Low);
    session(settings.use_asynchronous_shaders, true);
    session(settings.astc_recompression, AstcRecompression::Bc3);
    session(settings.vram_usage_mode, VramUsageMode::Conservative);
    session(settings.use_reactive_flushing, false);
    session(settings.vsync_mode, VSyncMode::FifoRelaxed);
    session(settings.use_docked_mode, ConsoleMode::Handheld);
    session(settings.scaling_filter, ScalingFilter::Sgsr);
    session(settings.anti_aliasing, AntiAliasing::Fxaa);
}

inline bool ApplyTitlePreset(Values& settings, u64 program_id, bool accepted) {
    if (!accepted || program_id != PresetTitleId) {
        return false;
    }
    DUFOLIUM_TITLE_PATH_ENGAGED("settings preset");
    SetTitlePresetRecommendedSettings(settings, false);
    return true;
}

} // namespace Settings
