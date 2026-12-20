// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/settings_common.h"
#include "common/settings_enums.h"
#include "common/settings_input.h"
#include "common/settings_setting.h"

namespace Settings {

const char* TranslateCategory(Settings::Category category);

struct ResolutionScalingInfo {
    u32 up_scale{1};
    u32 down_shift{0};
    f32 up_factor{1.0f};
    f32 down_factor{1.0f};
    bool active{};
    bool downscale{};

    s32 ScaleUp(s32 value) const {
        if (value == 0) {
            return 0;
        }
        return (std::max)((value * static_cast<s32>(up_scale)) >> static_cast<s32>(down_shift), 1);
    }

    u32 ScaleUp(u32 value) const {
        if (value == 0U) {
            return 0U;
        }
        return (std::max)((value * up_scale) >> down_shift, 1U);
    }
};

#ifndef CANNOT_EXPLICITLY_INSTANTIATE
// Instantiate the classes elsewhere (settings.cpp) to reduce compiler/linker work
// TODO(crueter): Move new enums here
#define SETTING(TYPE, RANGED) extern template class Setting<TYPE, RANGED>
#define SWITCHABLE(TYPE, RANGED) extern template class SwitchableSetting<TYPE, RANGED>

SETTING(AudioEngine, false);
SETTING(bool, false);
SETTING(int, false);
SETTING(s32, false);
SETTING(std::string, false);
SETTING(std::string, false);
SETTING(u16, false);
SWITCHABLE(AnisotropyMode, true);
SWITCHABLE(AntiAliasing, false);
SWITCHABLE(NetworkAntiAliasing, false);
SWITCHABLE(AspectRatio, true);
SWITCHABLE(AstcDecodeMode, true);
SWITCHABLE(AstcRecompression, true);
SWITCHABLE(AudioMode, true);
SWITCHABLE(CpuBackend, true);
SWITCHABLE(CpuAccuracy, true);
SWITCHABLE(FullscreenMode, true);
SWITCHABLE(GpuAccuracy, true);
SWITCHABLE(Language, true);
SWITCHABLE(MemoryLayout, true);
SWITCHABLE(NvdecEmulation, false);
SWITCHABLE(Region, true);
SWITCHABLE(RendererBackend, true);
SWITCHABLE(ScalingFilter, false);
SWITCHABLE(SpirvOptimizeMode, true);
SWITCHABLE(TimeZone, true);
SETTING(VSyncMode, true);
SWITCHABLE(bool, false);
SWITCHABLE(int, false);
SWITCHABLE(int, true);
SWITCHABLE(s64, false);
SWITCHABLE(u16, true);
SWITCHABLE(u32, false);
SWITCHABLE(u8, false);
SWITCHABLE(u8, true);

// Used in UISettings
// TODO see if we can move this to uisettings.h
SWITCHABLE(ConfirmStop, true);

#undef SETTING
#undef SWITCHABLE
#endif

/**
 * The InputSetting class allows for getting a reference to either the global or custom members.
 * This is required as we cannot easily modify the values of user-defined types within containers
 * using the SetValue() member function found in the Setting class. The primary purpose of this
 * class is to store an array of 10 PlayerInput structs for both the global and custom setting and
 * allows for easily accessing and modifying both settings.
 */
template <typename Type>
class InputSetting final {
public:
    InputSetting() = default;
    explicit InputSetting(Type val) : Setting<Type>(val) {}
    ~InputSetting() = default;
    void SetGlobal(bool to_global) {
        use_global = to_global;
    }
    [[nodiscard]] bool UsingGlobal() const {
        return use_global;
    }
    [[nodiscard]] Type& GetValue(bool need_global = false) {
        if (use_global || need_global) {
            return global;
        }
        return custom;
    }

private:
    bool use_global{true}; ///< The setting's global state
    Type global{};         ///< The setting
    Type custom{};         ///< The custom setting value
};

struct TouchFromButtonMap {
    std::string name;
    std::vector<std::string> buttons;
};

struct Values {
    Linkage linkage{};

    // Applet
    SwitchableSetting<AppletMode> cabinet_applet_mode{linkage, AppletMode::LLE, "cabinet_applet_mode",
                                            Category::LibraryApplet};
    SwitchableSetting<AppletMode> controller_applet_mode{linkage, AppletMode::HLE, "controller_applet_mode",
                                               Category::LibraryApplet};
    Setting<AppletMode> data_erase_applet_mode{linkage, AppletMode::HLE, "data_erase_applet_mode",
                                               Category::LibraryApplet};
    SwitchableSetting<AppletMode> error_applet_mode{linkage, AppletMode::LLE, "error_applet_mode",
                                          Category::LibraryApplet};
    Setting<AppletMode> net_connect_applet_mode{linkage, AppletMode::LLE, "net_connect_applet_mode",
                                                Category::LibraryApplet};
    SwitchableSetting<AppletMode> player_select_applet_mode{
                                                  linkage, AppletMode::LLE, "player_select_applet_mode", Category::LibraryApplet};
    SwitchableSetting<AppletMode> swkbd_applet_mode{linkage, AppletMode::HLE, "swkbd_applet_mode",
                                          Category::LibraryApplet};
    SwitchableSetting<AppletMode> mii_edit_applet_mode{linkage, AppletMode::LLE, "mii_edit_applet_mode",
                                             Category::LibraryApplet};
    SwitchableSetting<AppletMode> web_applet_mode{linkage, AppletMode::HLE, "web_applet_mode",
                                        Category::LibraryApplet};
    Setting<AppletMode> shop_applet_mode{linkage, AppletMode::HLE, "shop_applet_mode",
                                         Category::LibraryApplet};
    SwitchableSetting<AppletMode> photo_viewer_applet_mode{
                                                 linkage, AppletMode::LLE, "photo_viewer_applet_mode", Category::LibraryApplet};
    SwitchableSetting<AppletMode> offline_web_applet_mode{linkage, AppletMode::LLE, "offline_web_applet_mode",
                                                Category::LibraryApplet};
    Setting<AppletMode> login_share_applet_mode{linkage, AppletMode::HLE, "login_share_applet_mode",
                                                Category::LibraryApplet};
    Setting<AppletMode> wifi_web_auth_applet_mode{
                                                  linkage, AppletMode::HLE, "wifi_web_auth_applet_mode", Category::LibraryApplet};
    Setting<AppletMode> my_page_applet_mode{linkage, AppletMode::LLE, "my_page_applet_mode",
                                            Category::LibraryApplet};
    SwitchableSetting<bool> enable_overlay{linkage, false, "enable_overlay", Category::LibraryApplet};

    // Audio
    SwitchableSetting<AudioEngine> sink_id{linkage,
                                           AudioEngine::Sdl3,
                                           "output_engine", Category::Audio, Specialization::RuntimeList};
    SwitchableSetting<std::string> audio_output_device_id{
                                                          linkage, "auto", "output_device", Category::Audio, Specialization::RuntimeList};
    SwitchableSetting<std::string> audio_input_device_id{
                                                         linkage, "auto", "input_device", Category::Audio, Specialization::RuntimeList};
    SwitchableSetting<AudioMode, true> sound_index{
                                                   linkage,       AudioMode::Stereo,
                                                   "sound_index", Category::SystemAudio, Specialization::Default, true,
                                                   true};
    SwitchableSetting<u8, true> volume{linkage,
                                       100,
                                       0,
                                       200,
                                       "volume",
                                       Category::Audio,
                                       Specialization::Scalar | Specialization::Percentage,
                                       true,
                                       true};
    Setting<bool, false> audio_muted{
                                     linkage, false, "audio_muted", Category::Audio, Specialization::Default, true, true};
    Setting<bool, false> dump_audio_commands{
                                             linkage, false, "dump_audio_commands", Category::Audio, Specialization::Default, false};

    // Guest capture from the device's microphone (off: games that listen hear silence).
    Setting<bool, false> microphone_enabled{
        linkage, false, "microphone_enabled", Category::Audio, Specialization::Default, true, true};

    Setting<u16, true> microphone_volume{linkage, 100, 0, 200, "microphone_volume",
                                        Category::Controls};

    // Core
    SwitchableSetting<bool> use_multi_core{linkage, true, "use_multi_core", Category::Core};
    // Host timing shortcuts for guest polling (on by default; switches for A/B testing).
    // Idle the host core on streaks of no-op yields / for short sleeps alone on a core.
    Setting<bool> kernel_yield_idle{linkage, true, "kernel_yield_idle", Category::Core};
    Setting<bool> kernel_inline_sleep{linkage, true, "kernel_inline_sleep", Category::Core};
    // NCE: on sequential write faults, release buffer tracking of a growing window ahead.
    Setting<bool> nce_fault_window{linkage, true, "nce_fault_window", Category::Core};
    // NCE: a guest store to a GPU-tracked page holding no GPU data only unprotects the page and
    // queues it for the GPU thread, which applies the queue at its next sync point (the native
    // counterpart of the JIT's HandleRasterizerWrite collection).
    Setting<bool> nce_deferred_writes{linkage, true, "nce_deferred_writes", Category::Core};
    // Native (Switch 2) shaders report the end of what they write through each storage buffer
    // pointer; the host marks only that as GPU-written instead of up to 8 MiB past the pointer.
    // Off by default: it showed no FPS gain on the Odin.
    Setting<bool> native_write_extents{linkage, false, "native_write_extents", Category::Renderer};
    // Android integrated GPUs: map the buffer cache and read GPU-written data in place, waiting
    // only for the work that last used the buffer instead of draining the whole queue.
    // Off by default: with it on, a game's bloom renders far too bright while shaders build.
    Setting<bool> uma_direct_readback{linkage, false, "uma_direct_readback",
                                      Category::RendererAdvanced};
    // Switch 2 titles on Android: submit every 128 draws like the desktop schedule, so the GPU
    // runs the frame while it is still being recorded (instead of every 512 draws).
    Setting<bool> android_native_flush{linkage, true, "android_native_flush",
                                       Category::RendererAdvanced};
    // Switch 2 presents: -1 waits for this frame's GPU fence unless a channel is suspended
    // (auto), 1 waits for the previous frame's so the game runs a frame ahead while the GPU
    // keeps up, 0 always waits for this frame's. DUFOLIUM_FRAMES_AHEAD overrides it.
    Setting<int> nx2_frames_ahead{linkage, -1, "nx2_frames_ahead", Category::RendererAdvanced};
    // Keep 64-bit integers in shaders on Qualcomm drivers (only their 64-bit atomics are
    // broken); off reproduces the old behaviour where every global memory load read zeros.
    Setting<bool> qualcomm_shader_int64{linkage, true, "qualcomm_shader_int64",
                                        Category::RendererAdvanced};
    SwitchableSetting<MemoryLayout, true> memory_layout_mode{linkage,
                                                             MemoryLayout::Memory_4Gb,
                                                             "memory_layout_mode",
                                                             Category::Core,
                                                             Specialization::Default,
                                                             true};
    SwitchableSetting<bool> use_speed_limit{
                                            linkage, true, "use_speed_limit", Category::Core, Specialization::Paired, true, true};

    SwitchableSetting<u16, true> speed_limit{linkage,
                                             100,
                                             0,
                                             9999,
                                             "speed_limit",
                                             Category::Core,
                                             Specialization::Countable | Specialization::Percentage,
                                             true,
                                             true,
                                             &use_speed_limit};

    SwitchableSetting<u16, true> slow_speed_limit{linkage,
                                             50,
                                             0,
                                             9999,
                                             "slow_speed_limit",
                                             Category::Core,
                                             Specialization::Countable | Specialization::Percentage,
                                             true,
                                             true};

    SwitchableSetting<u16, true> turbo_speed_limit{linkage,
                                             200,
                                             0,
                                             9999,
                                             "turbo_speed_limit",
                                             Category::Core,
                                             Specialization::Countable | Specialization::Percentage,
                                             true,
                                             true};

    // The currently used speed mode.
    Setting<SpeedMode> current_speed_mode{linkage, SpeedMode::Standard, "current_speed_mode", Category::Core, Specialization::Default, false, true};

    SwitchableSetting<bool> sync_core_speed{linkage, false, "sync_core_speed", Category::Core,
                                            Specialization::Default};

    // Cpu
    SwitchableSetting<CpuBackend, true> cpu_backend{linkage,
#ifdef HAS_NCE
                                                    CpuBackend::Nce,
#else
                                                    CpuBackend::Dynarmic,
#endif
                                                    CpuBackend::Dynarmic,
#ifdef HAS_NCE
                                                    CpuBackend::Nce,
#else
                                                    CpuBackend::Dynarmic,
#endif
                                                    "cpu_backend",
                                                    Category::Cpu};
    SwitchableSetting<CpuAccuracy, true> cpu_accuracy{linkage, CpuAccuracy::Auto,
                                                      "cpu_accuracy", Category::Cpu};
    SwitchableSetting<CpuClock> cpu_clock{linkage,
                                              CpuClock::Normal,
                                              "fast_cpu_time",
                                              Category::System,
                                              Specialization::Default,
                                              true,
                                              true};

    SwitchableSetting<bool> use_custom_cpu_ticks{linkage,
                                                 false,
                                                 "use_custom_cpu_ticks",
                                                 Category::Cpu,
                                                 Specialization::Paired,
                                                 true,
                                                 true};

    SwitchableSetting<u32, true> cpu_ticks{linkage,
                                           16000,
                                           77,
                                           65535,
                                           "cpu_ticks",
                                           Category::Cpu,
                                           Specialization::Countable,
                                           true,
                                           true,
                                           &use_custom_cpu_ticks};

    Setting<bool> cpuopt_page_tables{linkage, true, "cpuopt_page_tables", Category::CpuDebug};
    Setting<bool> cpuopt_block_linking{linkage, true, "cpuopt_block_linking", Category::CpuDebug};
    Setting<bool> cpuopt_return_stack_buffer{linkage, true, "cpuopt_return_stack_buffer",
                                             Category::CpuDebug};
    Setting<bool> cpuopt_fast_dispatcher{linkage, true, "cpuopt_fast_dispatcher",
                                         Category::CpuDebug};
    Setting<bool> cpuopt_context_elimination{linkage, true, "cpuopt_context_elimination",
                                             Category::CpuDebug};
    Setting<bool> cpuopt_const_prop{linkage, true, "cpuopt_const_prop", Category::CpuDebug};
    Setting<bool> cpuopt_misc_ir{linkage, true, "cpuopt_misc_ir", Category::CpuDebug};
    Setting<bool> cpuopt_reduce_misalign_checks{linkage, true, "cpuopt_reduce_misalign_checks",
                                                Category::CpuDebug};
    SwitchableSetting<bool> cpuopt_fastmem{linkage, true, "cpuopt_fastmem", Category::CpuDebug};
    SwitchableSetting<bool> cpuopt_fastmem_exclusives{linkage, true, "cpuopt_fastmem_exclusives",
                                                      Category::CpuDebug};
    Setting<bool> cpuopt_recompile_exclusives{linkage, true, "cpuopt_recompile_exclusives",
                                              Category::CpuDebug};
    Setting<bool> cpuopt_ignore_memory_aborts{linkage, true, "cpuopt_ignore_memory_aborts",
                                              Category::CpuDebug};

    SwitchableSetting<bool> cpuopt_unsafe_host_mmu{linkage,
                                        true,
                                        "cpuopt_unsafe_host_mmu",
                                        Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_unfuse_fma{linkage, true, "cpuopt_unsafe_unfuse_fma",
                                                     Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_reduce_fp_error{
                                                          linkage, true, "cpuopt_unsafe_reduce_fp_error", Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_ignore_standard_fpcr{
                                                               linkage, true, "cpuopt_unsafe_ignore_standard_fpcr", Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_inaccurate_nan{
                                                         linkage, true, "cpuopt_unsafe_inaccurate_nan", Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_fastmem_check{
                                                        linkage, true, "cpuopt_unsafe_fastmem_check", Category::CpuUnsafe};
    SwitchableSetting<bool> cpuopt_unsafe_ignore_global_monitor{
                                                                linkage, true, "cpuopt_unsafe_ignore_global_monitor", Category::CpuUnsafe};

    // Renderer
    SwitchableSetting<RendererBackend, true> renderer_backend{linkage,
        RendererBackend::Vulkan,
        "backend", Category::Renderer};
    SwitchableSetting<u32> vulkan_device{linkage, 0, "vulkan_device", Category::Renderer, Specialization::RuntimeList};

    // Graphics Settings
    ResolutionScalingInfo resolution_info{};
    SwitchableSetting<ResolutionSetup> resolution_setup{linkage, ResolutionSetup::Res1X,
                                                        "resolution_setup", Category::Renderer};

    SwitchableSetting<VSyncMode, true> vsync_mode{linkage,
                                                  VSyncMode::Fifo,
                                                  "use_vsync",
                                                  Category::Renderer,
                                                  Specialization::RuntimeList,
                                                  true,
                                                  true};

    // Caps how often the game's own compositor presents, so the game itself is paced to
    // this rate instead of only the display. 0 keeps the game's vblank and swap interval.
    SwitchableSetting<u32, true> fps_limit{linkage,
                                           0,
                                           0,
                                           480,
                                           "fps_limit",
                                           Category::Renderer,
                                           Specialization::Countable,
                                           true,
                                           true};

    SwitchableSetting<ScalingFilter> scaling_filter{linkage,
                                                    ScalingFilter::Sgsr,
                                                    "scaling_filter",
                                                    Category::Renderer,
                                                    Specialization::Default,
                                                    true,
                                                    true};
    // A Switch 2 game's own DLSS network (translated) in place of AMD FSR 3.1, where it runs and
    // its output passes the checks.
    SwitchableSetting<bool> game_dlss_network{linkage, false, "game_dlss_network",
                                              Category::Renderer};
    SwitchableSetting<int, true> fsr_sharpening_slider{linkage,
                                                       0,
                                                       0,
                                                       200,
                                                       "fsr_sharpening_slider",
                                                       Category::Renderer,
                                                       Specialization::Scalar |
                                                           Specialization::Percentage,
                                                       true,
                                                       true};
    // Switch 2 VSync event rate. Games start frames on it, so above 60 only games with a
    // real-time step (e.g. a game's "Real-time step" frame rate table entry) keep their speed.
    SwitchableSetting<u16, true> frame_rate_limit{linkage,
                                                  60,
                                                  30,
                                                  240,
                                                  "nx2_frame_rate_limit",
                                                  Category::Renderer,
                                                  Specialization::Scalar,
                                                  true,
                                                  false};
    // NVIDIA DLSS (through NVIDIA Streamline) in place of a game's DLSS.
    SwitchableSetting<bool> nvidia_dlss{linkage, false, "nvidia_dlss", Category::Renderer};
    SwitchableSetting<AspectRatio, true> aspect_ratio{linkage,
                                                      AspectRatio::R16_9,
                                                      "aspect_ratio",
                                                      Category::Renderer,
                                                      Specialization::Default,
                                                      true,
                                                      true};

    SwitchableSetting<AntiAliasing> anti_aliasing{linkage,
                                                  AntiAliasing::Fxaa,
                                                  "anti_aliasing",
                                                  Category::Renderer,
                                                  Specialization::Default,
                                                  true,
                                                  true};
    // a game's own anti-aliasing network and its sharpening output
    // pass, or the tonemapped image as the game renders it (video_core/aa_network.h).
    // No sharpening by default: on Adreno GPUs the network takes most of each frame's GPU time.
    SwitchableSetting<NetworkAntiAliasing> network_anti_aliasing{linkage,
                                                         NetworkAntiAliasing::NoSharpening,
                                                         "network_anti_aliasing", Category::Renderer};

    SwitchableSetting<std::string> post_shader_chain{linkage,
                                                     std::string(),
                                                     "post_shader_chain",
                                                     Category::Renderer,
                                                     Specialization::Default,
                                                     true,
                                                     true};

    SwitchableSetting<std::string> post_shader_preset{linkage,
                                                      std::string(),
                                                      "post_shader_preset",
                                                      Category::Renderer,
                                                      Specialization::Default,
                                                      true,
                                                      true};

    SwitchableSetting<bool> post_shader_enabled{linkage,
                                                true,
                                                "post_shader_enabled",
                                                Category::Renderer,
                                                Specialization::Default,
                                                true,
                                                true};

    SwitchableSetting<bool> frame_gen{linkage, false, "frame_gen", Category::Renderer,
                                      Specialization::Default, true, false};

    SwitchableSetting<FrameGenType> frame_gen_type{linkage,
                                                   FrameGenType::Fsr3,
                                                   "frame_gen_type",
                                                   Category::Renderer,
                                                   Specialization::Default,
                                                   true,
                                                   false,
                                                   &frame_gen};

    SwitchableSetting<u32, true> frame_gen_multiplier{linkage,
                                                      2,
                                                      2,
                                                      4,
                                                      "frame_gen_multiplier",
                                                      Category::Renderer,
                                                      Specialization::Countable,
                                                      true,
                                                      false,
                                                      &frame_gen};

    SwitchableSetting<u32, true> frame_gen_target_rate{linkage,
                                                       0,
                                                       0,
                                                       240,
                                                       "frame_gen_target_rate",
                                                       Category::Renderer,
                                                       Specialization::Countable,
                                                       true,
                                                       true,
                                                       &frame_gen};

    SwitchableSetting<bool> frame_gen_flow_scale_auto{linkage,
                                                      true,
                                                      "frame_gen_flow_scale_auto",
                                                      Category::Renderer,
                                                      Specialization::Default,
                                                      true,
                                                      false,
                                                      &frame_gen};

    SwitchableSetting<u32, true> frame_gen_flow_scale{linkage,
                                                      75,
                                                      25,
                                                      100,
                                                      "frame_gen_flow_scale",
                                                      Category::Renderer,
                                                      Specialization::Countable |
                                                          Specialization::Percentage,
                                                      true,
                                                      true,
                                                      &frame_gen};

    SwitchableSetting<u32, true> frame_gen_queue_target{linkage,
                                                        0,
                                                        0,
                                                        2,
                                                        "frame_gen_queue_target",
                                                        Category::Renderer,
                                                        Specialization::Countable,
                                                        true,
                                                        false,
                                                        &frame_gen};

    SwitchableSetting<bool> frame_gen_dump_flow{linkage, false, "frame_gen_dump_flow",
                                                Category::Renderer};

    SwitchableSetting<bool> use_asynchronous_gpu_emulation{linkage, true, "use_asynchronous_gpu_emulation",
                                                           Category::Renderer};
    // *nix platforms may have issues with the borderless windowed fullscreen mode.
    // Default to exclusive fullscreen on these platforms for now.
    SwitchableSetting<FullscreenMode, true> fullscreen_mode{linkage,
                                                            FullscreenMode::Exclusive,
                                                            "fullscreen_mode",
                                                            Category::Renderer,
                                                            Specialization::Default,
                                                            true,
                                                            true};

    SwitchableSetting<u8, false> bg_red{
                                        linkage, 0, "bg_red", Category::Renderer, Specialization::Default, true, true};
    SwitchableSetting<u8, false> bg_green{
                                          linkage, 0, "bg_green", Category::Renderer, Specialization::Default, true, true};
    SwitchableSetting<u8, false> bg_blue{
                                         linkage, 0, "bg_blue", Category::Renderer, Specialization::Default, true, true};

    SwitchableSetting<GpuAccuracy, true> gpu_accuracy{linkage,
                                                      GpuAccuracy::Low,
                                                      "gpu_accuracy",
                                                      Category::RendererAdvanced,
                                                      Specialization::Default,
                                                      true,
                                                      true};

    GpuAccuracy current_gpu_accuracy{GpuAccuracy::High};

    SwitchableSetting<DmaAccuracy, true> dma_accuracy{linkage,
                                                      DmaAccuracy::Default,
                                                      "dma_accuracy",
                                                      Category::RendererAdvanced,
                                                      Specialization::Default,
                                                      true,
                                                      true};

    SwitchableSetting<GpuFenceBehavior, true> gpu_fence_behavior{linkage,
                                                                 GpuFenceBehavior::Default,
                                                                 GpuFenceBehavior::Default,
                                                                 GpuFenceBehavior::Accurate,
                                                                 "gpu_fence_behavior",
                                                                 Category::RendererAdvanced,
                                                                 Specialization::Default,
                                                                 true,
                                                                 true};

    // Whether a Switch 2 title's presents wait for the previous frame's GPU work (On) instead of
    // the frame's own (Off). Auto: per title, as tested (nx2_gsv).
    SwitchableSetting<FramesAhead, true> frames_ahead{linkage,
                                                      FramesAhead::Auto,
                                                      FramesAhead::Auto,
                                                      FramesAhead::On,
                                                      "frames_ahead",
                                                      Category::RendererAdvanced,
                                                      Specialization::Default,
                                                      true,
                                                      true};
    // Whether upload staging is bounded while a scene loads (SceneMemoryCapEnabled): at most
    // 256 MiB pooled, waiting for the GPU past it, and large buffers freed every frame. Saves
    // memory, costs speed in games that stream textures. Auto: a game only.
    SwitchableSetting<SceneMemoryCap, true> scene_memory_cap{linkage,
                                                             SceneMemoryCap::Auto,
                                                             SceneMemoryCap::Auto,
                                                             SceneMemoryCap::On,
                                                             "scene_memory_cap",
                                                             Category::RendererAdvanced,
                                                             Specialization::Default,
                                                             true,
                                                             true};
    // How much of a native (Switch 2) compute program's storage binding a dispatch marks
    // GPU-written. Its pointer carries no size, so the binding is up to 8 MiB; marking all of it
    // defers the CPU's later writes to those pages (a game's white leaves) and has fences
    // copy them back. Auto: the extent the shader's stores provably reach (the whole binding when
    // unknown). Full: the whole binding (the behaviour before the store extent).
    SwitchableSetting<NativeComputeWriteMark, true> native_compute_write_mark{
        linkage,
        NativeComputeWriteMark::Auto,
        "native_compute_write_mark",
        Category::RendererAdvanced,
        Specialization::Default,
        true,
        true};

    SwitchableSetting<VramUsageMode, true> vram_usage_mode{linkage,
                                                           VramUsageMode::Conservative,
                                                           "vram_usage_mode",
                                                           Category::RendererAdvanced};

    SwitchableSetting<NvdecEmulation> nvdec_emulation{linkage, NvdecEmulation::Cpu,
                                                      "nvdec_emulation", Category::RendererAdvanced};

    SwitchableSetting<AnisotropyMode, true> max_anisotropy{linkage,
                                                           AnisotropyMode::Default,
                                                           "max_anisotropy",
                                                           Category::RendererAdvanced};
    SwitchableSetting<AstcDecodeMode, true> accelerate_astc{linkage,
                                                            AstcDecodeMode::Gpu,
                                                            "accelerate_astc",
                                                            Category::RendererAdvanced};

    SwitchableSetting<FramePacingMode, true> frame_pacing_mode{linkage,
                                                               FramePacingMode::Target_Auto,
                                                               FramePacingMode::Target_Auto,
                                                               FramePacingMode::Target_120,
                                                               "frame_pacing_mode",
                                                               Category::RendererAdvanced,
                                                               Specialization::Default,
                                                               true,
                                                               true};

    // BC3 by default: GPUs without ASTC otherwise keep ASTC textures as RGBA8, four times the
    // VRAM (another game: 7.3-7.8 GB of an 8 GB card, the rest paged into system RAM).
    SwitchableSetting<AstcRecompression, true> astc_recompression{linkage,
                                                                  AstcRecompression::Bc3,
                                                                  "astc_recompression",
                                                                  Category::RendererAdvanced};


    SwitchableSetting<bool> sync_memory_operations{linkage,
                                                   false,
                                                   "sync_memory_operations",
                                                   Category::RendererAdvanced,
                                                   Specialization::Default,
                                                   true,
                                                   true};

    SwitchableSetting<bool> renderer_force_max_clock{linkage, false, "force_max_clock",
                                                     Category::RendererAdvanced};

    SwitchableSetting<bool> use_disk_shader_cache{linkage, true, "use_disk_shader_cache",
                                                  Category::RendererAdvanced};

    SwitchableSetting<bool> use_vulkan_driver_pipeline_cache{
        linkage, true, "use_vulkan_driver_pipeline_cache", Category::RendererAdvanced,
        Specialization::Default};

    SwitchableSetting<NativeAsyncDraws> native_async_draws{linkage,
                                                           NativeAsyncDraws::Bounded,
                                                           "native_async_draws",
                                                           Category::RendererAdvanced,
                                                           Specialization::Default,
                                                           true,
                                                           true};

    SwitchableSetting<u32, true> native_pipeline_wait_ms{linkage,
                                                         8,
                                                         1,
                                                         100,
                                                         "native_pipeline_wait_ms",
                                                         Category::RendererAdvanced,
                                                         Specialization::Countable,
                                                         true,
                                                         true};

    // Precache shaders before the game starts: the compute programs in the game files and the
    // cached graphics pipelines the boot leaves for later are built on the loading screen, so the
    // driver's cache holds them before the game first uses them.
    // Ask: the desktop app asks at launch while the game has no finished precache; where nothing
    // asks, as Off.
    SwitchableSetting<PrecacheShaders> precache_shaders{linkage,
                                                        PrecacheShaders::Always,
                                                        "precache_shaders",
                                                        Category::RendererAdvanced,
                                                        Specialization::Default,
                                                        true,
                                                        true};

    SwitchableSetting<bool> enable_compute_pipelines{linkage, false, "enable_compute_pipelines",
                                                     Category::RendererAdvanced};

    SwitchableSetting<bool> use_video_framerate{linkage, false, "use_video_framerate",
                                                Category::RendererAdvanced};

    // another game: select a fixed or dynamic in-game frame-rate mode (loader/nso.cpp).
    SwitchableSetting<bool> fps_patch_30{linkage, false, "fps_patch_30", Category::RendererAdvanced};
    SwitchableSetting<bool> fps_patch_dynamic{linkage, false, "fps_patch_dynamic",
                                            Category::RendererAdvanced};

    SwitchableSetting<bool> use_reactive_flushing{linkage,
                                                  false,
                                                  "use_reactive_flushing",
                                                  Category::RendererAdvanced};

    SwitchableSetting<bool> barrier_feedback_loops{linkage, true, "barrier_feedback_loops",
                                                   Category::RendererAdvanced};

    SwitchableSetting<bool> enable_buffer_history{linkage,
                                                  false,
                                                  "enable_buffer_history",
                                                  Category::RendererAdvanced,
                                                  Specialization::Default,
                                                  true,
                                                  true};

    SwitchableSetting<bool> use_optimized_vertex_buffers{linkage,
                                                 true,
                                                 "use_optimized_vertex_buffers",
                                                 Category::RendererAdvanced,
                                                 Specialization::Default,
                                                 true,
                                                 true};

    // Renderer Hacks //
    SwitchableSetting<GpuClock> gpu_clock{linkage,
                                          GpuClock::Boost,
                                          "fast_gpu_time",
                                          Category::System,
                                          Specialization::Default,
                                          true,
                                          true};

    SwitchableSetting<bool> skip_cpu_inner_invalidation{linkage,
                                                        false,
                                                        "skip_cpu_inner_invalidation",
                                                        Category::RendererHacks,
                                                        Specialization::Default,
                                                        true,
                                                        true};
    SwitchableSetting<bool> async_presentation{linkage,
                                               true,
                                               "async_presentation", Category::RendererHacks};

    SwitchableSetting<bool> fix_bloom_effects{linkage, false, "fix_bloom_effects",
                                                     Category::RendererHacks};

    SwitchableSetting<bool> emulate_bgr565{linkage, false, "emulate_bgr565",
                                            Category::RendererHacks};

    // On by default on Android: building a new pipeline synchronously stalls the frame (a
    // visible hitch whenever a new effect or area first appears); asynchronously the draw is
    // skipped for a few frames instead. Pipelines seen before load from the disk cache either way.
    SwitchableSetting<bool> use_asynchronous_shaders{linkage,
                                                     true,
                                                     "use_asynchronous_shaders",
                                                     Category::RendererHacks};

    SwitchableSetting<GpuUnswizzleSize> gpu_unswizzle_texture_size{linkage,
                                                  GpuUnswizzleSize::Large,
                                                  "gpu_unswizzle_texture_size",
                                                  Category::RendererHacks,
                                                  Specialization::Default};

    SwitchableSetting<GpuUnswizzle> gpu_unswizzle_stream_size{linkage,
                                                  GpuUnswizzle::Medium,
                                                  "gpu_unswizzle_stream_size",
                                                  Category::RendererHacks,
                                                  Specialization::Default};

    SwitchableSetting<GpuUnswizzleChunk> gpu_unswizzle_chunk_size{linkage,
                                                  GpuUnswizzleChunk::Medium,
                                                  "gpu_unswizzle_chunk_size",
                                                  Category::RendererHacks,
                                                  Specialization::Default};

    SwitchableSetting<bool> gpu_unswizzle_enabled{linkage, false, "gpu_unswizzle_enabled",
                                                  Category::RendererHacks};

    SwitchableSetting<bool> pin_gpu_threads{linkage, true, "pin_gpu_threads",
                                            Category::RendererHacks};

    SwitchableSetting<ExtendedDynamicState> dyna_state{linkage,
                                           ExtendedDynamicState::EDS1,
                                           "dyna_state",
                                           Category::RendererExtensions};

    SwitchableSetting<u32, true> sample_shading{linkage,
                                                0,
                                                0,
                                                100,
                                                "sample_shading_fraction",
                                                Category::RendererExtensions,
                                                Specialization::Scalar};

    // On by default (a 1.3-1.5 ms per frame win on Turnip in town, no fast-draw mismatches);
    // vulkan_device.cpp keeps it off on Qualcomm's own driver, where it was never tested.
    SwitchableSetting<bool> vertex_input_dynamic_state{linkage,
                                                       true,
                                                       "vertex_input_dynamic_state", Category::RendererExtensions};

    Setting<bool> renderer_debug{linkage, false, "debug", Category::RendererDebug};
    // GPU-thread zone/drain profiler (DUFOLIUM_GPU_PROFILE), reported to the log
    // every 10 s; the variable cannot be set on Android.
    Setting<bool> nx2_gpu_profile{linkage, false, "nx2_gpu_profile", Category::RendererDebug};
    Setting<bool> renderer_shader_feedback{linkage, false, "shader_feedback",
                                           Category::RendererDebug};
    Setting<bool> enable_nsight_aftermath{linkage, false, "nsight_aftermath",
                                          Category::RendererDebug};
    Setting<bool> disable_shader_loop_safety_checks{
                                                    linkage, false, "disable_shader_loop_safety_checks", Category::RendererDebug};
    Setting<bool> enable_renderdoc_hotkey{linkage, false, "renderdoc_hotkey",
                                          Category::RendererDebug};
    // Debug override for automatic BCn patching detection
    Setting<bool> patch_old_qcom_drivers{linkage, false, "patch_old_qcom_drivers",
                                         Category::RendererDebug};
    SwitchableSetting<bool> disable_buffer_reorder{linkage, false, "disable_buffer_reorder",
                                         Category::RendererDebug,
                                         Specialization::Default,
                                                         true,
                                                         true};

    // System
    SwitchableSetting<Language, true> language_index{linkage,
                                                     Language::EnglishAmerican,
                                                     "language_index",
                                                     Category::System};
    SwitchableSetting<Region, true> region_index{linkage, Region::Usa, "region_index", Category::System};
    SwitchableSetting<TimeZone, true> time_zone_index{linkage, TimeZone::Auto, "time_zone_index", Category::System};
    Setting<u32> serial_battery{linkage, 0, "serial_battery", Category::Debugging};
    Setting<u32> serial_unit{linkage, 0, "serial_unit", Category::Debugging};
    // Measured in seconds since epoch
    SwitchableSetting<bool> custom_rtc_enabled{linkage, false, "custom_rtc_enabled", Category::System, Specialization::Paired, true, true};
    SwitchableSetting<s64> custom_rtc{
                                      linkage, 0,    "custom_rtc",       Category::System, Specialization::Time,
                                      false,   true, &custom_rtc_enabled};
    SwitchableSetting<s64, true> custom_rtc_offset{linkage,
                                                   0,
                                                   (std::numeric_limits<s64>::min)(),
                                                   (std::numeric_limits<s64>::max)(),
                                                   "custom_rtc_offset",
                                                   Category::System,
                                                   Specialization::Countable,
                                                   true,
                                                   true};
    SwitchableSetting<bool> rng_seed_enabled{
                                             linkage, false, "rng_seed_enabled", Category::System, Specialization::Paired, true, true};
    SwitchableSetting<u32> rng_seed{
                                    linkage, 0,    "rng_seed",       Category::System, Specialization::Hex,
                                    true,    true, &rng_seed_enabled};
    Setting<std::string> device_name{
        linkage, "Dufolium", "device_name", Category::System, Specialization::Default, true, true};

    Setting<s32> current_user{linkage, 0, "current_user", Category::System};

    SwitchableSetting<ConsoleMode> use_docked_mode{linkage,
                                                   ConsoleMode::Handheld,
                                                   "use_docked_mode",
                                                   Category::System,
                                                   Specialization::Radio,
                                                   true,
                                                   true};

    // Controls
    InputSetting<std::array<PlayerInput, 10>> players;
    Setting<bool> disable_wgi_xinput{
        linkage, false, "disable_wgi_xinput", Category::Controls, Specialization::Default,
// Only read/write disable_wgi_xinput on Windows platforms
        false
    };
    Setting<bool> enable_raw_input{
        linkage, false, "enable_raw_input", Category::Controls, Specialization::Default,
// Only read/write enable_raw_input on Windows platforms
        false
    };
    Setting<bool> controller_navigation{linkage, true, "controller_navigation", Category::Controls};
    Setting<bool> enable_joycon_driver{linkage, true, "enable_joycon_driver", Category::Controls};
    Setting<bool> enable_procon_driver{linkage, false, "enable_procon_driver", Category::Controls};

    SwitchableSetting<bool> vibration_enabled{linkage, true, "vibration_enabled",
                                              Category::Controls};
    SwitchableSetting<bool> enable_accurate_vibrations{linkage, false, "enable_accurate_vibrations",
                                                       Category::Controls};

    SwitchableSetting<bool> motion_enabled{linkage, true, "motion_enabled", Category::Controls};
    Setting<std::string> udp_input_servers{linkage, "127.0.0.1:26760", "udp_input_servers",
                                           Category::Controls};
    Setting<bool> enable_udp_controller{linkage, false, "enable_udp_controller",
                                        Category::Controls};

    Setting<bool> pause_tas_on_load{linkage, true, "pause_tas_on_load", Category::Controls};
    Setting<bool> tas_enable{linkage, false, "tas_enable", Category::Controls};
    Setting<bool> tas_loop{linkage, false, "tas_loop", Category::Controls};
    Setting<bool> tas_show_recording_dialog{linkage, true, "tas_show_recording_dialog", Category::Controls};

    Setting<bool> mouse_panning{
                                linkage, false, "mouse_panning", Category::Controls, Specialization::Default, false};
    Setting<u8, true> mouse_panning_sensitivity{
                                                linkage, 50, 1, 100, "mouse_panning_sensitivity", Category::Controls};
    Setting<bool> mouse_enabled{linkage, false, "mouse_enabled", Category::Controls};

    Setting<u8, true> mouse_panning_x_sensitivity{
                                                  linkage, 50, 1, 100, "mouse_panning_x_sensitivity", Category::Controls};
    Setting<u8, true> mouse_panning_y_sensitivity{
                                                  linkage, 50, 1, 100, "mouse_panning_y_sensitivity", Category::Controls};
    Setting<u8, true> mouse_panning_deadzone_counterweight{
                                                           linkage, 20, 0, 100, "mouse_panning_deadzone_counterweight", Category::Controls};
    Setting<u8, true> mouse_panning_decay_strength{
                                                   linkage, 18, 0, 100, "mouse_panning_decay_strength", Category::Controls};
    Setting<u8, true> mouse_panning_min_decay{
                                              linkage, 6, 0, 100, "mouse_panning_min_decay", Category::Controls};

    Setting<bool> emulate_analog_keyboard{linkage, false, "emulate_analog_keyboard",
                                          Category::Controls};
    Setting<bool> keyboard_enabled{linkage, false, "keyboard_enabled", Category::Controls};

    Setting<bool> debug_pad_enabled{linkage, false, "debug_pad_enabled", Category::Controls};
    ButtonsRaw debug_pad_buttons;
    AnalogsRaw debug_pad_analogs;

    TouchscreenInput touchscreen;

    Setting<std::string> touch_device{linkage, "min_x:100,min_y:50,max_x:1800,max_y:850",
                                      "touch_device", Category::Controls};
    Setting<u32> touch_from_button_map_index{linkage, 0, "touch_from_button_map",
                                             Category::Controls};
    std::vector<TouchFromButtonMap> touch_from_button_maps;

    Setting<bool> enable_ring_controller{linkage, true, "enable_ring_controller",
                                         Category::Controls};
    RingconRaw ringcon_analogs;

    Setting<bool> enable_ir_sensor{linkage, false, "enable_ir_sensor", Category::Controls};
    Setting<std::string> ir_sensor_device{linkage, "auto", "ir_sensor_device", Category::Controls};

    Setting<bool> random_amiibo_id{linkage, false, "random_amiibo_id", Category::Controls};

    // Data Storage
    Setting<bool> use_virtual_sd{linkage, true, "use_virtual_sd", Category::DataStorage};
    Setting<bool> gamecard_inserted{linkage, false, "gamecard_inserted", Category::DataStorage};
    Setting<bool> gamecard_current_game{linkage, false, "gamecard_current_game",
                                        Category::DataStorage};
    Setting<std::string> gamecard_path{linkage, std::string(), "gamecard_path",
                                       Category::DataStorage};
    Setting<bool> ext_content_from_game_dirs{linkage, true, "ext_content_from_game_dirs",
                                             Category::DataStorage};
    std::vector<std::string> external_content_dirs;

    // Debugging
    bool record_frame_times;
    Setting<bool> use_gdbstub{linkage, false, "use_gdbstub", Category::Debugging};
    Setting<u16> gdbstub_port{linkage, 6543, "gdbstub_port", Category::Debugging};
    SwitchableSetting<std::string> program_args{linkage,
                                                std::string(),
                                                "program_args",
                                                Category::Debugging,
                                                Specialization::Default,
                                                true,    // save_ - persist in config file
                                                false};  // runtime_modifiable_ - startup-only
    Setting<bool> dump_exefs{linkage, false, "dump_exefs", Category::Debugging};
    Setting<bool> dump_nso{linkage, false, "dump_nso", Category::Debugging};
    Setting<bool> dump_guest_shaders{
                               linkage, false, "dump_guest_shaders", Category::DebuggingGraphics, Specialization::Default,
                               false};
    Setting<bool> dump_macros{
                              linkage, false, "dump_macros", Category::DebuggingGraphics, Specialization::Default, false};
    Setting<bool> enable_fs_access_log{linkage, false, "enable_fs_access_log", Category::Debugging};
    Setting<bool> reporting_services{
                                     linkage, false, "reporting_services", Category::Debugging, Specialization::Default, false};
    Setting<bool> quest_flag{linkage, false, "quest_flag", Category::Debugging};
    Setting<bool> use_dev_keys{linkage, false, "use_dev_keys", Category::Debugging};
    Setting<bool> disable_macro_jit{linkage, false, "disable_macro_jit",
                                    Category::DebuggingGraphics};
    Setting<bool> disable_macro_hle{linkage, false, "disable_macro_hle",
                                    Category::DebuggingGraphics};
    Setting<bool> extended_logging{
                                   linkage, false, "extended_logging", Category::Debugging, Specialization::Default, false};
    Setting<bool> use_debug_asserts{linkage, false, "use_debug_asserts", Category::Debugging};
    Setting<bool> use_auto_stub{
                                linkage, false, "use_auto_stub", Category::Debugging};
    Setting<bool> enable_all_controllers{linkage, false, "enable_all_controllers",
                                         Category::Debugging};
    Setting<bool> perform_vulkan_check{linkage, true, "perform_vulkan_check", Category::Debugging};
    Setting<bool> disable_web_applet{linkage, true, "disable_web_applet", Category::Debugging};

    // GPU Logging
    Setting<GpuLogLevel> gpu_log_level{linkage, GpuLogLevel::Off, "gpu_log_level",
                                       Category::Debugging};
    Setting<bool> gpu_log_vulkan_calls{linkage, true, "gpu_log_vulkan_calls", Category::Debugging};
    Setting<bool> gpu_log_shader_dumps{linkage, false, "gpu_log_shader_dumps", Category::Debugging};
    Setting<bool> gpu_log_memory_tracking{linkage, true, "gpu_log_memory_tracking",
                                           Category::Debugging};
    Setting<bool> gpu_log_driver_debug{linkage, true, "gpu_log_driver_debug", Category::Debugging};
    Setting<s32> gpu_log_ring_buffer_size{linkage, 512, "gpu_log_ring_buffer_size",
                                           Category::Debugging};

    SwitchableSetting<u16, true> debug_knobs{linkage,
                                           0,
                                           0,
                                           65535,
                                           "debug_knobs",
                                           Category::Debugging,
                                           Specialization::Countable,
                                           true,
                                           true};

    // Miscellaneous
    Setting<std::string> log_filter{linkage, "*:Info", "log_filter", Category::Miscellaneous};
    Setting<bool> log_flush_line{linkage, false, "flush_line", Category::Miscellaneous, Specialization::Default, true, true};
    Setting<bool> censor_username{linkage, true, "censor_username", Category::Miscellaneous};
    Setting<bool> first_launch{linkage, true, "first_launch", Category::Miscellaneous};

    // Network
    Setting<std::string> network_interface{linkage, std::string(), "network_interface",
                                           Category::Network};
    SwitchableSetting<bool> airplane_mode{linkage, true, "airplane_mode", Category::Network};

    // WebService
    Setting<std::string> web_api_url{linkage, "api.ynet-fun.xyz", "web_api_url",
                                     Category::WebService};
    Setting<std::string> eden_username{linkage, "Dufolium", "eden_username",
                                       Category::WebService};
    Setting<std::string> eden_token{linkage, "",
                                    "eden_token", Category::WebService};

    // Add-Ons
    std::map<u64, std::vector<std::string>> disabled_addons;

    // Per-game overrides
    bool use_squashed_iterated_blend;

};

extern Values values;

constexpr u32 MIN_FRAME_GEN_MULTIPLIER = 2;
constexpr u32 MAX_FRAME_GEN_MULTIPLIER = 4;

[[nodiscard]] u32 FrameGenMultiplier();

[[nodiscard]] size_t FrameGenGenerations();

[[nodiscard]] size_t FrameGenMaxGenerations();

bool GetDebugKnobAt(u8 i);

void UpdateGPUAccuracy();
bool IsGPULevelHigh();

/// Each place GPU accuracy High changes behaviour (for bisecting what High fixes; a test).
/// DUFOLIUM_HIGH_<NAME>=1 gives that place High's behaviour while the setting stays lower, and
/// DUFOLIUM_HIGH_ALL=1 gives all of them. Default off: each is exactly IsGPULevelHigh().
/// Payload reports (query_cache.h) have their own switch, DUFOLIUM_LOW_PAYLOAD_QUEUED.
enum class HighGate : u8 {
    QueryPrecise,       ///< vk_query_cache: VK_QUERY_CONTROL_PRECISE_BIT (QUERY_PRECISE)
    CondRender,         ///< vk_query_cache: host conditional rendering gate (COND_RENDER)
    FenceDelay,         ///< fence_manager.h: delayed fence operations (FENCE_DELAY)
    AcquireRefence,     ///< puller: re-release fences while an acquire waits (ACQUIRE_REFENCE)
    MacroParams,        ///< maxwell_3d: macro parameter copy and refresh (MACRO_PARAMS)
    SplitOff,           ///< gpu_split: GPU thread split off (SPLIT_OFF)
    DmaSafe,            ///< dma_pusher: safe command-list reads without the split (DMA_SAFE)
    FlushOnInvalidate,  ///< gpu_thread + vk_rasterizer: flush before invalidate (FLUSH_ON_INVALIDATE)
    TextureGpuModified, ///< vk_rasterizer: texture cache counts as GPU-modified (TEXTURE_GPU_MODIFIED)
    Count,
};
/// IsGPULevelHigh(), or that place's override. Logs each override once, at its first use.
bool IsGPULevelHighAt(HighGate gate);
/// The overrides set, as one line for the boot echo ("none" when none).
std::string HighGateOverrides();

bool IsDMALevelDefault();
bool IsDMALevelSafe();

bool IsGPUFenceBehaviorDefault();
bool IsGPUFenceBehaviorBalanced();
bool IsGPUFenceBehaviorAccurate();

bool IsFastmemEnabled();
void SetNceEnabled(bool is_64bit);
bool IsNceEnabled();

void SetCurrentProgramID(u64 program_id);
u64 GetCurrentProgramID();

// Whether the program being loaded is a Switch 2 one (set by the core before the GPU starts).
void SetCurrentProgramIsSwitch2(bool is_switch2);
bool CurrentProgramIsSwitch2();

// Reactive flushing in effect for the running program: the setting, or a per-title case under NCE.
bool ReactiveFlushingEnabled();

// scene_memory_cap for the running program.
bool SceneMemoryCapEnabled();

// The ASTC recompression in effect: astc_recompression, unless the renderer picked another one
// for the running program (the configuration is left as is). The core clears it on load.
AstcRecompression GetAstcRecompression();
void SetAstcRecompressionOverride(std::optional<AstcRecompression> recompression);

bool IsOpenGL();

bool IsDockedMode();

float Volume();

// speed limit ops
u16 SpeedLimit();
void SetSpeedMode(const SpeedMode &mode);
void ToggleStandardMode();
void ToggleTurboMode();
void ToggleSlowMode();

std::string GetTimeZoneString(TimeZone time_zone);

void LogSettings();

void TranslateResolutionInfo(ResolutionSetup setup, ResolutionScalingInfo& info);
void UpdateRescalingInfo();

// Restore the global state of all applicable settings in the Values struct
void RestoreGlobalState(bool is_powered_on);

bool IsConfiguringGlobal();
void SetConfiguringGlobal(bool is_global);

} // namespace Settings
