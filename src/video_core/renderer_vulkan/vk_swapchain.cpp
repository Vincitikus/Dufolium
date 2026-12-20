// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <atomic>
#include <limits>
#include <vector>

#include <android/api-level.h>

#include "common/hang_report.h"
#include "common/hot_switch.h"
#include "common/logging.h"
#include "common/settings.h"
#include "common/settings_enums.h"
#include "video_core/renderer_vulkan/present/present_rotation.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_swapchain.h"
#include "video_core/vulkan_common/vk_enum_string_helper.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "vulkan/vulkan_core.h"

namespace Vulkan {

namespace {

VkSurfaceFormatKHR ChooseSwapSurfaceFormat(vk::Span<VkSurfaceFormatKHR> formats) {
    if (formats.size() == 1 && formats[0].format == VK_FORMAT_UNDEFINED) {
        VkSurfaceFormatKHR format;
        format.format = VK_FORMAT_B8G8R8A8_UNORM;
        format.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        return format;
    }
    const auto& found = std::find_if(formats.begin(), formats.end(), [](const auto& format) {
        return format.format == VK_FORMAT_B8G8R8A8_UNORM &&
               format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    });
    return found != formats.end() ? *found : formats[0];
}

namespace {
/// DUFOLIUM_PERF_PRESENT_MODE=fifo|relaxed|mailbox|immediate (PERF-13), read once: the present
/// mode to use when the surface has it. Unset (or any other value): the settings decide, as before.
std::optional<VkPresentModeKHR> PresentModeOverride() {
    static const std::optional<VkPresentModeKHR> mode = []() -> std::optional<VkPresentModeKHR> {
        const char* const value = std::getenv("DUFOLIUM_PERF_PRESENT_MODE");
        if (value == nullptr) {
            return std::nullopt;
        }
        const std::string_view name{value};
        if (name == "fifo") {
            return VK_PRESENT_MODE_FIFO_KHR;
        }
        if (name == "relaxed") {
            return VK_PRESENT_MODE_FIFO_RELAXED_KHR;
        }
        if (name == "mailbox") {
            return VK_PRESENT_MODE_MAILBOX_KHR;
        }
        if (name == "immediate") {
            return VK_PRESENT_MODE_IMMEDIATE_KHR;
        }
        LOG_WARNING(Render_Vulkan, "DUFOLIUM_PERF_PRESENT_MODE={} is not fifo, relaxed, mailbox "
                                   "or immediate: the settings decide", name);
        return std::nullopt;
    }();
    return mode;
}

const char* PresentModeName(VkPresentModeKHR mode) {
    switch (mode) {
    case VK_PRESENT_MODE_FIFO_KHR:
        return "fifo";
    case VK_PRESENT_MODE_FIFO_RELAXED_KHR:
        return "relaxed";
    case VK_PRESENT_MODE_MAILBOX_KHR:
        return "mailbox";
    case VK_PRESENT_MODE_IMMEDIATE_KHR:
        return "immediate";
    default:
        return "other";
    }
}

/// PERF-13: present-to-present intervals in vblanks of DUFOLIUM_VBLANK_HZ (default 60), every
/// 10 s, with the override or DUFOLIUM_GPU_PROFILE (log only).
void NotePresentInterval() {
    static const bool on = PresentModeOverride().has_value() || [] {
        const char* const value = std::getenv("DUFOLIUM_GPU_PROFILE");
        return value != nullptr && value[0] != '0';
    }();
    if (!on) {
        return;
    }
    static const double vblank_ms = [] {
        const char* const value = std::getenv("DUFOLIUM_VBLANK_HZ");
        const double hz = value != nullptr ? std::strtod(value, nullptr) : 60.0;
        return 1000.0 / (hz > 1.0 ? hz : 60.0);
    }();
    static std::chrono::steady_clock::time_point last{};
    static std::chrono::steady_clock::time_point window{};
    static std::array<u64, 8> buckets{}; // under 1 vblank, 1..6, 7 or more
    static double total_ms{};
    static u64 presents{};
    const auto now = std::chrono::steady_clock::now();
    if (last != std::chrono::steady_clock::time_point{}) {
        const double ms = std::chrono::duration<double, std::milli>(now - last).count();
        const double vblanks = ms / vblank_ms;
        const size_t bucket = vblanks < 0.5 ? 0 : (std::min)(static_cast<size_t>(vblanks + 0.5), size_t{7});
        ++buckets[bucket];
        total_ms += ms;
        ++presents;
    } else {
        window = now;
    }
    last = now;
    if (now - window < std::chrono::seconds{10}) {
        return;
    }
    LOG_INFO(Render_Vulkan,
             "Present intervals in 10 s (PERF-13, {:.2f} ms a vblank): <1 {}, 1 {}, 2 {}, 3 {}, "
             "4 {}, 5 {}, 6 {}, 7+ {}; average {:.2f} ms over {} presents",
             vblank_ms, buckets[0], buckets[1], buckets[2], buckets[3], buckets[4], buckets[5],
             buckets[6], buckets[7], presents != 0 ? total_ms / static_cast<double>(presents) : 0.0,
             presents);
    buckets = {};
    total_ms = 0;
    presents = 0;
    window = now;
}
} // Anonymous namespace

static VkPresentModeKHR ChooseSwapPresentMode(bool has_imm, bool has_mailbox,
                                              bool has_fifo_relaxed) {
    if (const auto requested = PresentModeOverride()) {
        const bool supported = *requested == VK_PRESENT_MODE_FIFO_KHR ||
                               (*requested == VK_PRESENT_MODE_FIFO_RELAXED_KHR && has_fifo_relaxed) ||
                               (*requested == VK_PRESENT_MODE_MAILBOX_KHR && has_mailbox) ||
                               (*requested == VK_PRESENT_MODE_IMMEDIATE_KHR && has_imm);
        if (supported) {
            return *requested;
        }
    }
    // Mailbox doesn't lock the application like FIFO (vsync)
    // FIFO present mode locks the framerate to the monitor's refresh rate
    Settings::VSyncMode setting = [has_imm, has_mailbox]() {
        // Choose Mailbox or Immediate if unlocked and those modes are supported
        const auto mode = Settings::values.vsync_mode.GetValue();
        if (Settings::values.frame_gen.GetValue()) {
            return mode == Settings::VSyncMode::FifoRelaxed ? mode : Settings::VSyncMode::Fifo;
        }
        if (Settings::values.use_speed_limit.GetValue() &&
            Settings::values.current_speed_mode.GetValue() != Settings::SpeedMode::Turbo) {
            return mode;
        }
        switch (mode) {
        case Settings::VSyncMode::Fifo:
        case Settings::VSyncMode::FifoRelaxed:
            if (has_mailbox) {
                return Settings::VSyncMode::Mailbox;
            } else if (has_imm) {
                return Settings::VSyncMode::Immediate;
            }
            [[fallthrough]];
        default:
            return mode;
        }
    }();
    if (setting == Settings::VSyncMode::Immediate && !has_imm) {
        setting = Settings::VSyncMode::Mailbox;
    }
    if ((setting == Settings::VSyncMode::Mailbox && !has_mailbox) ||
        (setting == Settings::VSyncMode::FifoRelaxed && !has_fifo_relaxed)) {
        setting = Settings::VSyncMode::Fifo;
    }

    switch (setting) {
    case Settings::VSyncMode::Immediate:
        return VK_PRESENT_MODE_IMMEDIATE_KHR;
    case Settings::VSyncMode::Mailbox:
        return VK_PRESENT_MODE_MAILBOX_KHR;
    case Settings::VSyncMode::Fifo:
        return VK_PRESENT_MODE_FIFO_KHR;
    case Settings::VSyncMode::FifoRelaxed:
        return VK_PRESENT_MODE_FIFO_RELAXED_KHR;
    default:
        return VK_PRESENT_MODE_FIFO_KHR;
    }
}

VkExtent2D ChooseSwapExtent(const VkSurfaceCapabilitiesKHR& capabilities, u32 width, u32 height) {
    constexpr auto undefined_size{(std::numeric_limits<u32>::max)()};
    if (capabilities.currentExtent.width != undefined_size) {
        return capabilities.currentExtent;
    }
    VkExtent2D extent;
    extent.width = (std::max)(capabilities.minImageExtent.width,
                            (std::min)(capabilities.maxImageExtent.width, width));
    extent.height = (std::max)(capabilities.minImageExtent.height,
                             (std::min)(capabilities.maxImageExtent.height, height));
    return extent;
}

VkCompositeAlphaFlagBitsKHR ChooseAlphaFlags(const VkSurfaceCapabilitiesKHR& capabilities) {
    if (capabilities.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) {
        return VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    } else if (capabilities.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR) {
        return VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    } else {
        LOG_ERROR(Render_Vulkan, "Unknown composite alpha flags value {:#x}",
                  capabilities.supportedCompositeAlpha);
        return VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    }
}

} // Anonymous namespace

Swapchain::Swapchain(
    VkSurfaceKHR_T* surface_,
    const Device& device_,
    Scheduler& scheduler_,
    u32 width_,
    u32 height_)
    : surface(surface_)
    , device{device_}
    , scheduler{scheduler_}
{
    Create(surface, width_, height_);
}

Swapchain::~Swapchain() = default;

void Swapchain::Create(
    VkSurfaceKHR_T* surface_,
    u32 width_,
    u32 height_)
{
    is_outdated = false;
    is_suboptimal = false;
    width = width_;
    height = height_;
    surface = surface_;

    const auto physical_device = device.GetPhysical();
    const auto capabilities{physical_device.GetSurfaceCapabilitiesKHR(VkSurfaceKHR(surface))};
    if (capabilities.maxImageExtent.width == 0 || capabilities.maxImageExtent.height == 0) {
        return;
    }

    // Submitted work may still wait on the old acquire/present semaphores; destroying them under
    // it loses the device on MoltenVK (window moved to a display with a different scale).
    if (swapchain) {
        std::scoped_lock lock{scheduler.submit_mutex};
        const VkResult result = device.GetLogical().WaitIdle();
        if (result == VK_ERROR_DEVICE_LOST) {
            device.ReportLoss();
        }
        vk::Check(result);
    }
    Destroy();

    CreateSwapchain(capabilities);
    CreateSemaphores();

    resource_ticks.clear();
    resource_ticks.resize(image_count);
}

namespace {
std::array<std::atomic<u64>, static_cast<size_t>(Swapchain::RecoveryEvent::Count)> recovery_counts{};

void ReportRecoveryCounts() {
    static std::atomic<s64> window_start_ns{};
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 start = window_start_ns.load(std::memory_order_relaxed);
    if (start == 0) {
        window_start_ns.compare_exchange_strong(start, now, std::memory_order_relaxed);
        return;
    }
    if (now - start < 10'000'000'000LL ||
        !window_start_ns.compare_exchange_strong(start, now, std::memory_order_relaxed)) {
        return;
    }
    const auto take = [](Swapchain::RecoveryEvent event) {
        return recovery_counts[static_cast<size_t>(event)].exchange(0, std::memory_order_relaxed);
    };
    const u64 timeouts = take(Swapchain::RecoveryEvent::AcquireTimeout);
    const u64 surface = take(Swapchain::RecoveryEvent::SurfaceChanged);
    const u64 dropped = take(Swapchain::RecoveryEvent::FrameDropped);
    if (timeouts != 0 || surface != 0 || dropped != 0) {
        LOG_INFO(Render_Vulkan,
                 "DUFOLIUM_PRESENT_RECOVERY in the last 10 s: {} acquires timed out, {} "
                 "swapchains recreated for a changed surface, {} frames dropped",
                 timeouts, surface, dropped);
    }
}
} // Anonymous namespace

bool Swapchain::PresentRecoveryEnabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_PRESENT_RECOVERY");
        const bool on = value != nullptr && value[0] == '1';
        if (on) {
            LOG_INFO(Render_Vulkan, "DUFOLIUM_PRESENT_RECOVERY=1: image acquires wait 1 s at most "
                                    "and a stalled or changed surface recreates the swapchain");
        }
        return on;
    }();
    return enabled;
}

void Swapchain::NoteRecovery(RecoveryEvent event) {
    recovery_counts[static_cast<size_t>(event)].fetch_add(1, std::memory_order_relaxed);
}

bool Swapchain::SurfaceExtentChanged() const {
    if (!swapchain) {
        return false;
    }
    const auto capabilities =
        device.GetPhysical().GetSurfaceCapabilitiesKHR(VkSurfaceKHR(surface));
    constexpr u32 undefined = 0xFFFFFFFFu;
    const VkExtent2D current = capabilities.currentExtent;
    if (current.width == undefined || current.height == undefined) {
        return false;
    }
    return current.width != extent.width || current.height != extent.height;
}

bool Swapchain::AcquireNextImage(bool may_flush) {
    // A window torn down or changed under the swapchain can leave an acquire with no timeout
    // waiting for ever on some drivers: the game runs on behind a black screen.
    const bool recovery = PresentRecoveryEnabled();
    const auto began = std::chrono::steady_clock::now();
    const VkResult result = device.GetLogical().AcquireNextImageKHR(
        *swapchain, recovery ? u64{1'000'000'000} : (std::numeric_limits<u64>::max)(),
        *present_semaphores[frame_index], VK_NULL_HANDLE, &image_index);
    const auto took = std::chrono::steady_clock::now() - began;
    if (took > std::chrono::seconds{1}) {
        // Measured with the switch off too: an acquire this slow is the stall it fixes.
        LOG_WARNING(Render_Vulkan, "vkAcquireNextImageKHR took {} ms and returned {}",
                    std::chrono::duration_cast<std::chrono::milliseconds>(took).count(),
                    string_VkResult(result));
    }
    if (recovery) {
        ReportRecoveryCounts();
        if (result == VK_TIMEOUT || result == VK_NOT_READY) {
            NoteRecovery(RecoveryEvent::AcquireTimeout);
            // No image was acquired: the caller recreates the swapchain and tries again.
            is_outdated = true;
            return true;
        }
    }
    switch (result) {
    case VK_SUCCESS:
        break;
    case VK_SUBOPTIMAL_KHR:
        is_suboptimal = true;
        break;
    case VK_ERROR_OUT_OF_DATE_KHR:
        is_outdated = true;
        break;
    case VK_ERROR_SURFACE_LOST_KHR:
        vk::Check(result);
        break;
    default:
        LOG_ERROR(Render_Vulkan, "vkAcquireNextImageKHR returned {}", string_VkResult(result));
        break;
    }
    if (result == VK_ERROR_OUT_OF_DATE_KHR) {
        // No image was acquired, so image_index is stale: the caller recreates and tries again.
        return true;
    }

    const auto wait_with_frame_pacing = [this, may_flush] {
    switch (Settings::values.frame_pacing_mode.GetValue()) {
    case Settings::FramePacingMode::Target_Auto:
        scheduler.Wait(resource_ticks[image_index], 0.0, may_flush);
        break;
    case Settings::FramePacingMode::Target_30:
        scheduler.Wait(resource_ticks[image_index], 30.0, may_flush);
        break;
    case Settings::FramePacingMode::Target_60:
        scheduler.Wait(resource_ticks[image_index], 60.0, may_flush);
        break;
    case Settings::FramePacingMode::Target_90:
        scheduler.Wait(resource_ticks[image_index], 90.0, may_flush);
        break;
    case Settings::FramePacingMode::Target_120:
        scheduler.Wait(resource_ticks[image_index], 120.0, may_flush);
        break;
    }
    };

    if (android_get_device_api_level() >= 30) {
        scheduler.Wait(resource_ticks[image_index], 0.0, may_flush);
    } else {
        wait_with_frame_pacing();
    }

    resource_ticks[image_index] = scheduler.CurrentTick();

    // A suboptimal acquire still acquired an image and signals its semaphore: present it, and let
    // NeedsRecreation() recreate at the next frame.
    return false;
}

void Swapchain::Present(VkSemaphore render_semaphore) {
    const auto present_queue{device.GetPresentQueue()};
    const VkPresentInfoKHR present_info{
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .pNext = nullptr,
        .waitSemaphoreCount = render_semaphore ? 1U : 0U,
        .pWaitSemaphores = &render_semaphore,
        .swapchainCount = 1,
        .pSwapchains = swapchain.address(),
        .pImageIndices = &image_index,
        .pResults = nullptr,
    };
    std::scoped_lock lock{scheduler.submit_mutex};
    NotePresentInterval(); // PERF-13
    Common::HotSwitch::NoteFrame(); // 250 ms frame times while the hot file is set
    Common::HangReport::NotePresent();
    switch (const VkResult result = present_queue.Present(present_info)) {
    case VK_SUCCESS:
        break;
    case VK_SUBOPTIMAL_KHR:
        LOG_DEBUG(Render_Vulkan, "Suboptimal swapchain");
        break;
    case VK_ERROR_OUT_OF_DATE_KHR:
        is_outdated = true;
        break;
    case VK_ERROR_SURFACE_LOST_KHR:
        vk::Check(result);
        break;
    default:
        LOG_CRITICAL(Render_Vulkan, "Failed to present with error {}", string_VkResult(result));
        break;
    }
    ++frame_index;
    if (frame_index >= image_count) {
        frame_index = 0;
    }
}

void Swapchain::CreateSwapchain(const VkSurfaceCapabilitiesKHR& capabilities) {
    const auto physical_device{device.GetPhysical()};
    const auto formats{physical_device.GetSurfaceFormatsKHR(VkSurfaceKHR(surface))};
    const auto present_modes = physical_device.GetSurfacePresentModesKHR(VkSurfaceKHR(surface));

    has_mailbox = std::find(present_modes.begin(), present_modes.end(), VK_PRESENT_MODE_MAILBOX_KHR)
                  != present_modes.end();
    has_imm = std::find(present_modes.begin(), present_modes.end(),
                        VK_PRESENT_MODE_IMMEDIATE_KHR) != present_modes.end();
    has_fifo_relaxed = std::find(present_modes.begin(), present_modes.end(),
                                 VK_PRESENT_MODE_FIFO_RELAXED_KHR) != present_modes.end();

    const VkCompositeAlphaFlagBitsKHR alpha_flags{ChooseAlphaFlags(capabilities)};
    surface_format = ChooseSwapSurfaceFormat(formats);
    present_mode = ChooseSwapPresentMode(has_imm, has_mailbox, has_fifo_relaxed);
    if (const auto requested = PresentModeOverride()) {
        LOG_INFO(Render_Vulkan,
                 "Present mode (PERF-13): {} requested ({} by the surface), using {}; surface "
                 "has fifo, relaxed {}, mailbox {}, immediate {}",
                 PresentModeName(*requested), *requested == present_mode ? "supported" : "not supported",
                 PresentModeName(present_mode), has_fifo_relaxed, has_mailbox, has_imm);
    } else {
        LOG_INFO(Render_Vulkan, "Present mode: {} (from the settings)", PresentModeName(present_mode));
    }

    u32 requested_image_count{capabilities.minImageCount + 1};
    // Ensure Triple buffering if possible.
    if (capabilities.maxImageCount > 0) {
        if (requested_image_count > capabilities.maxImageCount) {
            requested_image_count = capabilities.maxImageCount;
        } else {
            requested_image_count =
                (std::max)(requested_image_count, (std::min)(3U, capabilities.maxImageCount));
        }
    } else {
        requested_image_count = (std::max)(requested_image_count, 3U);
    }
    VkSwapchainCreateInfoKHR swapchain_ci{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .pNext = nullptr,
        .flags = 0,
        .surface = VkSurfaceKHR(surface),
        .minImageCount = requested_image_count,
        .imageFormat = surface_format.format,
        .imageColorSpace = surface_format.colorSpace,
        .imageExtent = {},
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        // On Android, do not allow surface rotation to deviate from the frontend.
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = alpha_flags,
        .presentMode = present_mode,
        .clipped = VK_FALSE,
        .oldSwapchain = VkSwapchainKHR{},
    };
    const u32 graphics_family{device.GetGraphicsFamily()};
    const u32 present_family{device.GetPresentFamily()};
    const std::array<u32, 2> queue_indices{graphics_family, present_family};
    if (graphics_family != present_family) {
        swapchain_ci.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        swapchain_ci.queueFamilyIndexCount = static_cast<u32>(queue_indices.size());
        swapchain_ci.pQueueFamilyIndices = queue_indices.data();
    }
    // According to Vulkan spec, when using VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR,
    // the base format (imageFormat) MUST be included in pViewFormats
    const std::array view_formats{
        swapchain_ci.imageFormat,  // Base format MUST be first
        VK_FORMAT_B8G8R8A8_UNORM,
        VK_FORMAT_B8G8R8A8_SRGB,
        VK_FORMAT_R8G8B8A8_UNORM,  // Android may use RGBA
        VK_FORMAT_R8G8B8A8_SRGB,
    };
    VkImageFormatListCreateInfo format_list{
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO_KHR,
        .pNext = nullptr,
        .viewFormatCount = static_cast<u32>(view_formats.size()),
        .pViewFormats = view_formats.data(),
    };
    if (device.IsKhrSwapchainMutableFormatEnabled()) {
        format_list.pNext = std::exchange(swapchain_ci.pNext, &format_list);
        swapchain_ci.flags |= VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
    }
    // Request the size again to reduce the possibility of a TOCTOU race condition.
    const auto updated_capabilities = physical_device.GetSurfaceCapabilitiesKHR(VkSurfaceKHR(surface));
    swapchain_ci.imageExtent = ChooseSwapExtent(updated_capabilities, width, height);
    // PERF-41: pre-rotation. A 90/270 degree surface takes its transform as the preTransform and
    // the identity size (the reported extent swapped); the frame is drawn rotated to match.
    {
        const VkSurfaceTransformFlagBitsKHR current = updated_capabilities.currentTransform;
        const bool quarter = current == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ||
                             current == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR;
        u32 turns = 0;
        if (PresentRotation::Enabled() && quarter &&
            (updated_capabilities.supportedTransforms & current) != 0) {
            swapchain_ci.preTransform = current;
            std::swap(swapchain_ci.imageExtent.width, swapchain_ci.imageExtent.height);
            turns = current == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ? 1 : 3;
        }
        if (PresentRotation::Enabled()) {
            LOG_INFO(Render_Vulkan,
                     "Pre-rotation (PERF-41): surface transform {:#x}, swapchain {}x{}, frame "
                     "drawn with {} quarter turns",
                     static_cast<u32>(current), swapchain_ci.imageExtent.width,
                     swapchain_ci.imageExtent.height, turns);
        }
        PresentRotation::g_quarter_turns.store(turns, std::memory_order_release);
    }
    // Don't add code within this and the swapchain creation.
    swapchain = device.GetLogical().CreateSwapchainKHR(swapchain_ci);

    extent = swapchain_ci.imageExtent;

    images = swapchain.GetImages();
    image_count = static_cast<u32>(images.size());
    // Android is already ordered the same as Switch.
    image_view_format = VK_FORMAT_R8G8B8A8_UNORM;
}

void Swapchain::CreateSemaphores() {
    present_semaphores.resize(image_count);
    std::ranges::generate(present_semaphores,
                          [this] { return device.GetLogical().CreateSemaphore(); });
    render_semaphores.resize(image_count);
    std::ranges::generate(render_semaphores,
                          [this] { return device.GetLogical().CreateSemaphore(); });
}

void Swapchain::Destroy() {
    frame_index = 0;
    present_semaphores.clear();
    render_semaphores.clear();
    swapchain.reset();
}

bool Swapchain::NeedsPresentModeUpdate() const {
    const auto requested_mode = ChooseSwapPresentMode(has_imm, has_mailbox, has_fifo_relaxed);
    return present_mode != requested_mode;
}

} // namespace Vulkan
