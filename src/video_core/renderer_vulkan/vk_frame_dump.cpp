// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include "common/cityhash.h"
#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/settings.h"
#include "common/stb.h"
#include "common/zstd_compression.h"
#include "video_core/guest_memory.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_debug_control.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/vk_frame_dump.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/texture_cache/formatter.h"
#include "video_core/texture_cache/util.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace Vulkan {
namespace {

using VideoCore::Surface::PixelFormat;

constexpr size_t SIZE_CAP = size_t{2} << 30;
/// Sampled textures and buffers stop here so the later passes' render targets and the present
/// fit under SIZE_CAP: T-149's first dump reached the cap at pass 67 of 104, before the scene's
/// color passes.
constexpr size_t SAMPLED_CAP = size_t{1280} << 20;
/// RecordingSampledTextures: a sampled capture is running.
std::atomic<bool> recording_sampled{};
std::atomic<u32> zeta_trace_min_side{};
std::atomic<u32> zeta_trace_window_frames{};
std::atomic<u32> zeta_trace_window_default_frames{3};
std::atomic<u64> zeta_trace_frame{};
std::atomic<u32> zeta_trace_lines{};
std::atomic<bool> zeta_trace_capped_logged{};
// T-148 was killed in its first capture: 256 MiB of readbacks a drain, copied to the writer's
// queue faster than it compressed them, took 880 MB of heap in 2 s with 1.3 GB available.
constexpr size_t STAGING_BUDGET = size_t{64} << 20;
/// Buffer bytes waiting for the writer; Enqueue waits past this. An image waits until the writer
/// holds nothing: T-149's first dump raised the process heap 1,056 MB.
constexpr size_t QUEUE_BUDGET = size_t{64} << 20;
/// Everything the writer holds for one job: its bytes, the compressed copy and the PNG's scratch.
constexpr size_t WRITER_BUDGET = size_t{256} << 20;
/// An image or buffer is skipped while the host has less than this available; the capture goes
/// on with the draw list (T-149's dumps 2 and 3 stopped at 1,536 with no images).
constexpr u64 AVAILABLE_FLOOR = u64{768} << 20;
/// Sampled textures with more guest bytes than this are not compared with guest memory.
constexpr size_t GUEST_HOLD = size_t{128} << 20;

u32 ParseEnvU32(const char* key, u32 fallback) {
    const char* const value = std::getenv(key);
    if (!value || *value == '\0') {
        return fallback;
    }
    const unsigned long parsed = std::strtoul(value, nullptr, 10);
    return parsed != 0 ? static_cast<u32>(parsed) : fallback;
}

template <typename T>
T Load(const u8* pixel, int index) {
    T value;
    std::memcpy(&value, pixel + index * sizeof(T), sizeof(T));
    return value;
}

template <typename T, typename Convert>
int Channels(const u8* pixel, int count, std::array<float, 4>& out, Convert&& convert) {
    for (int channel = 0; channel < count; ++channel) {
        out[channel] = convert(Load<T>(pixel, channel));
    }
    return count;
}

/// Unsigned float with a 5-bit exponent, as in half, B10G11R11 and friends.
float PackedFloat(u32 bits, int mantissa_bits) {
    const u32 exponent = bits >> mantissa_bits;
    const u32 mantissa = bits & ((1U << mantissa_bits) - 1);
    if (exponent == 0) {
        return std::ldexp(static_cast<float>(mantissa), -14 - mantissa_bits);
    }
    if (exponent == 31) {
        return mantissa != 0 ? std::numeric_limits<float>::quiet_NaN()
                             : std::numeric_limits<float>::infinity();
    }
    return std::ldexp(static_cast<float>(mantissa | (1U << mantissa_bits)),
                      static_cast<int>(exponent) - 15 - mantissa_bits);
}

float Half(u16 bits) {
    const float magnitude = PackedFloat(bits & 0x7fff, 10);
    return (bits & 0x8000) != 0 ? -magnitude : magnitude;
}

float Unorm8(u8 value) {
    return value / 255.0f;
}

float Unorm16(u16 value) {
    return value / 65535.0f;
}

float Identity(float value) {
    return value;
}

/// Returns the number of channels, or 0 when the format has no preview.
int DecodePixel(PixelFormat format, const u8* pixel, std::array<float, 4>& out) {
    out = {0.0f, 0.0f, 0.0f, 1.0f};
    switch (format) {
    case PixelFormat::A8B8G8R8_UNORM:
    case PixelFormat::A8B8G8R8_SRGB:
        return Channels<u8>(pixel, 4, out, Unorm8);
    case PixelFormat::B8G8R8A8_UNORM:
    case PixelFormat::B8G8R8A8_SRGB:
        out = {Unorm8(pixel[2]), Unorm8(pixel[1]), Unorm8(pixel[0]), Unorm8(pixel[3])};
        return 4;
    case PixelFormat::R8_UNORM:
        return Channels<u8>(pixel, 1, out, Unorm8);
    case PixelFormat::R8G8_UNORM:
        return Channels<u8>(pixel, 2, out, Unorm8);
    case PixelFormat::R16_UNORM:
        return Channels<u16>(pixel, 1, out, Unorm16);
    case PixelFormat::R16G16_UNORM:
        return Channels<u16>(pixel, 2, out, Unorm16);
    case PixelFormat::R16G16B16A16_UNORM:
        return Channels<u16>(pixel, 4, out, Unorm16);
    case PixelFormat::R16_FLOAT:
        return Channels<u16>(pixel, 1, out, Half);
    case PixelFormat::R16G16_FLOAT:
        return Channels<u16>(pixel, 2, out, Half);
    case PixelFormat::R16G16B16A16_FLOAT:
        return Channels<u16>(pixel, 4, out, Half);
    case PixelFormat::R32_FLOAT:
        return Channels<float>(pixel, 1, out, Identity);
    case PixelFormat::R32G32_FLOAT:
        return Channels<float>(pixel, 2, out, Identity);
    case PixelFormat::R32G32B32A32_FLOAT:
        return Channels<float>(pixel, 4, out, Identity);
    case PixelFormat::B10G11R11_FLOAT: {
        const u32 value = Load<u32>(pixel, 0);
        out = {PackedFloat(value & 0x7ff, 6), PackedFloat((value >> 11) & 0x7ff, 6),
               PackedFloat(value >> 22, 5), 1.0f};
        return 3;
    }
    case PixelFormat::A2B10G10R10_UNORM: {
        const u32 value = Load<u32>(pixel, 0);
        out = {(value & 0x3ff) / 1023.0f, ((value >> 10) & 0x3ff) / 1023.0f,
               ((value >> 20) & 0x3ff) / 1023.0f, (value >> 30) / 3.0f};
        return 4;
    }
    default:
        return 0;
    }
}

bool IsFloat(PixelFormat format) {
    switch (format) {
    case PixelFormat::R16_FLOAT:
    case PixelFormat::R16G16_FLOAT:
    case PixelFormat::R16G16B16A16_FLOAT:
    case PixelFormat::R32_FLOAT:
    case PixelFormat::R32G32_FLOAT:
    case PixelFormat::R32G32B32A32_FLOAT:
    case PixelFormat::B10G11R11_FLOAT:
        return true;
    default:
        return false;
    }
}

/// Float targets hold linear values, so the preview encodes them to sRGB; UNORM bytes are kept.
u8 PreviewByte(float value, bool encode) {
    if (!(value > 0.0f)) {
        return 0;
    }
    if (value >= 1.0f) {
        return 255;
    }
    if (encode) {
        value = value <= 0.0031308f ? value * 12.92f
                                    : 1.055f * std::pow(value, 1.0f / 2.4f) - 0.055f;
    }
    return static_cast<u8>(value * 255.0f + 0.5f);
}

std::string JsonNumber(double value) {
    return std::isfinite(value) ? fmt::format("{:.6g}", value) : "null";
}

template <typename T>
std::string JsonArray(std::span<T> values) {
    std::string out{"["};
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out += ',';
        }
        if constexpr (std::is_floating_point_v<T>) {
            out += JsonNumber(values[i]);
        } else {
            out += fmt::format("{}", values[i]);
        }
    }
    return out + "]";
}

std::string_view FilterName(VkFilter filter) {
    return filter == VK_FILTER_NEAREST ? "nearest" : filter == VK_FILTER_LINEAR ? "linear" : "other";
}

std::string_view WrapName(VkSamplerAddressMode mode) {
    switch (mode) {
    case VK_SAMPLER_ADDRESS_MODE_REPEAT:
        return "repeat";
    case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
        return "mirrored_repeat";
    case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
        return "clamp_to_edge";
    case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
        return "clamp_to_border";
    case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
        return "mirror_clamp_to_edge";
    default:
        return "other";
    }
}

/// The host sampler state and the raw guest TSC words it came from.
std::string SamplerJson(const Sampler* sampler) {
    if (!sampler) {
        return {};
    }
    const VkSamplerCreateInfo& ci = sampler->CreateInfo();
    std::array<u32, 8> words;
    static_assert(sizeof(words) == sizeof(Tegra::Texture::TSCEntry));
    std::memcpy(words.data(), &sampler->Descriptor(), sizeof(words));
    std::string tsc;
    for (const u32 word : words) {
        tsc += fmt::format("{}\"{:08x}\"", tsc.empty() ? "" : ",", word);
    }
    return fmt::format(
        R"(,"sampler":{{"mag":"{}","min":"{}","mip":"{}","wrap":["{}","{}","{}"],"unnormalized":{},"compare":{},"compare_op":{},"lod_bias":{},"min_lod":{},"max_lod":{},"anisotropy":{},"tsc":[{}]}})",
        FilterName(ci.magFilter), FilterName(ci.minFilter),
        ci.mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR ? "linear" : "nearest",
        WrapName(ci.addressModeU), WrapName(ci.addressModeV), WrapName(ci.addressModeW),
        ci.unnormalizedCoordinates != VK_FALSE, ci.compareEnable != VK_FALSE,
        static_cast<u32>(ci.compareOp), JsonNumber(ci.mipLodBias), JsonNumber(ci.minLod),
        JsonNumber(ci.maxLod), ci.anisotropyEnable != VK_FALSE ? JsonNumber(ci.maxAnisotropy) : "1",
        tsc);
}

void ZetaTraceStartWindow() {
    zeta_trace_window_frames.store(zeta_trace_window_default_frames.load(std::memory_order_relaxed),
                                   std::memory_order_relaxed);
    zeta_trace_lines.store(0, std::memory_order_relaxed);
    zeta_trace_capped_logged.store(false, std::memory_order_relaxed);
}

void ZetaTraceTickFrame() {
    zeta_trace_frame.fetch_add(1, std::memory_order_relaxed);
    const u32 active = zeta_trace_window_frames.load(std::memory_order_relaxed);
    if (active != 0) {
        zeta_trace_window_frames.store(active - 1, std::memory_order_relaxed);
    }
}

} // Anonymous namespace

FrameDump::FrameDump(const Device& device_, MemoryAllocator& memory_allocator_,
                     Scheduler& scheduler_)
    : device{device_}, memory_allocator{memory_allocator_}, scheduler{scheduler_} {
    if (const char* const step = std::getenv("DUFOLIUM_DUMP_PASS_DRAWS"); step != nullptr) {
        if (step[0] == '0' && (step[1] == 'x' || step[1] == 'X')) {
            step_target_addr = std::strtoull(step + 2, nullptr, 16);
        } else {
            step_pass_index = static_cast<u32>(std::strtoul(step, nullptr, 10));
        }
        LOG_INFO(Render_Vulkan, "Frame dump: pass read back after each draw: {}", step);
    }
    const u32 zeta_min_side = ParseEnvU32("DUFOLIUM_ZETA_TRACE", 0);
    const u32 zeta_window_frames = ParseEnvU32("DUFOLIUM_ZETA_TRACE_WINDOW", 3);
    zeta_trace_min_side.store(zeta_min_side, std::memory_order_relaxed);
    zeta_trace_window_default_frames.store(zeta_window_frames, std::memory_order_relaxed);
    if (zeta_min_side != 0) {
        LOG_INFO(Render_Vulkan, "Zeta trace: on, min side {}, window {} frames", zeta_min_side,
                 zeta_window_frames);
    }
    min_depth_side = ParseEnvU32("DUFOLIUM_FRAME_DUMP_MIN_DEPTH_SIDE", 0);
    capture_step = ParseEnvU32("DUFOLIUM_FRAME_DUMP_STEP", 1);
    const char* const dir = std::getenv("DUFOLIUM_FRAME_DUMP");
    if (!dir || *dir == '\0') {
        return;
    }
    const char* const sampled_value = std::getenv("DUFOLIUM_FRAME_DUMP_SAMPLED");
    directory = dir;
    root_directory = dir;
    start = std::chrono::steady_clock::now();
    const char* const at = std::getenv("DUFOLIUM_FRAME_DUMP_AT");
    const std::string_view value = at ? at : "60";
    // "file" captures into <dir>/frame-<N> each time <dir>/capture.now appears, so frames can be
    // picked while playing.
    schedule.Configure(value, directory / "capture.now",
                       sampled_value && *sampled_value != '\0' && *sampled_value != '0');
    LOG_INFO(Render_Vulkan, "Frame dump armed: dir={} at={}", directory.string(), value);
    if (min_depth_side != 0 || capture_step != 1) {
        LOG_INFO(Render_Vulkan, "Frame dump lean mode: min_depth_side={} step={}", min_depth_side,
                 capture_step);
    }
}

FrameDump::~FrameDump() {
    StopWriter();
}

void FrameDump::StopWriter() {
    if (!writer.joinable()) {
        return;
    }
    {
        std::scoped_lock lock{queue_mutex};
        stop_writer = true;
    }
    queue_ready.notify_one();
    writer.join();
    stop_writer = false;
}

void FrameDump::Arm(std::filesystem::path directory_, bool sampled, bool buffers, u64 id) {
    if (!schedule.Arm(sampled, buffers, id)) {
        VideoCore::Nx2Debug::FinishCapture(id, {.error = "another capture is in progress"});
        return;
    }
    ResetCapture();
    directory = std::move(directory_);
    if (start == std::chrono::steady_clock::time_point{}) {
        start = std::chrono::steady_clock::now();
    }
}

void FrameDump::ResetCapture() {
    StopWriter();
    report_id = schedule.CaptureId();
    truncated = false;
    skipped_images = 0;
    skipped_buffers = 0;
    capped_sampled = 0;
    step_draws = 0;
    sampled_compared = 0;
    sampled_differ = 0;
    queued_bytes = 0;
    recorded_bytes = 0;
    written_bytes = 0;
    sequence = 0;
    images = 0;
    pass_framebuffer = nullptr;
    pass_sampled.clear();
    pass_pending_sampled.clear();
    sampled_depth_once.clear();
    dispatch_sampled.clear();
    seen_buffers.clear();
    written_buffers.clear();
    pass_index = 0;
    draws = 0;
    dispatches = 0;
}

std::optional<FrameDump::Target> FrameDump::MakeTarget(ImageView& view, u32 slot,
                                                       bool blocks) const {
    using namespace VideoCore::Surface;
    const Image* const image = view.BackingImage();
    if (!image) {
        return std::nullopt;
    }
    const auto& info = image->info;
    const SurfaceType type = GetFormatType(info.format);
    const bool compressed = DefaultBlockWidth(info.format) != 1 || DefaultBlockHeight(info.format) != 1;
    if (info.type == VideoCommon::ImageType::Buffer ||
        (type != SurfaceType::ColorTexture && type != SurfaceType::Depth &&
         type != SurfaceType::DepthStencil) ||
        (compressed && !blocks)) {
        return std::nullopt;
    }
    if (compressed) {
        // The host holds the guest's blocks only when the format is native.
        if (True(image->flags & VideoCommon::ImageFlagBits::Converted) || image->IsRescaled()) {
            return std::nullopt;
        }
        const u32 level = static_cast<u32>(view.range.base.level);
        return Target{
            .slot = slot,
            .image = image->Handle(),
            .format = info.format,
            .width = std::max(1U, info.size.width >> level),
            .height = std::max(1U, info.size.height >> level),
            .depth = info.type == VideoCommon::ImageType::e3D
                         ? std::max(1U, info.size.depth >> level)
                         : 1U,
            .level = view.range.base.level,
            .layer = info.type == VideoCommon::ImageType::e3D ? 0 : view.range.base.layer,
            .gpu_addr = image->gpu_addr,
            .rescaled = false,
            .msaa = info.num_samples > 1,
            .depth_encoding = DepthEncoding::None,
            .block_width = DefaultBlockWidth(info.format),
            .block_height = DefaultBlockHeight(info.format),
        };
    }
    DepthEncoding depth_encoding = DepthEncoding::None;
    if (type != SurfaceType::ColorTexture) {
        // The depth aspect copies in the host format's layout, which may differ from the guest's.
        switch (MaxwellToVK::SurfaceFormat(device, FormatType::Optimal, false, info.format).format) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D16_UNORM_S8_UINT:
            depth_encoding = DepthEncoding::Unorm16;
            break;
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_D24_UNORM_S8_UINT:
            depth_encoding = DepthEncoding::Unorm24;
            break;
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            depth_encoding = DepthEncoding::Float32;
            break;
        default:
            return std::nullopt;
        }
    }
    const bool rescaled = image->IsRescaled();
    const auto& resolution = Settings::values.resolution_info;
    const u32 width = rescaled ? resolution.ScaleUp(info.size.width) : info.size.width;
    const u32 height = rescaled ? resolution.ScaleUp(info.size.height) : info.size.height;
    const u32 level = static_cast<u32>(view.range.base.level);
    return Target{
        .slot = slot,
        .image = image->Handle(),
        .format = BytesPerBlock(view.format) == BytesPerBlock(info.format) ? view.format
                                                                           : info.format,
        .width = std::max(1U, width >> level),
        .height = std::max(1U, height >> level),
        .depth = info.type == VideoCommon::ImageType::e3D ? std::max(1U, info.size.depth >> level)
                                                          : 1U,
        .level = view.range.base.level,
        .layer = info.type == VideoCommon::ImageType::e3D ? 0 : view.range.base.layer,
        .gpu_addr = image->gpu_addr,
        .rescaled = rescaled,
        .msaa = info.num_samples > 1,
        .depth_encoding = depth_encoding,
    };
}

std::optional<FrameDump::GuestCompare> FrameDump::MakeCompare(const ImageView& view,
                                                              std::string& tags) const {
    using namespace VideoCore::Surface;
    using VideoCommon::ImageFlagBits;
    const auto skip = [&tags](std::string_view why) -> std::optional<GuestCompare> {
        tags += fmt::format(R"(,"guest_match":null,"compare":"{}")", why);
        return std::nullopt;
    };
    const Image* const image = view.BackingImage();
    if (!image || !gpu_memory) {
        return skip("no image");
    }
    const auto& info = image->info;
    tags += fmt::format(R"(,"cpu_modified":{})", True(image->flags & ImageFlagBits::CpuModified));
    if (True(image->flags & ImageFlagBits::GpuModified)) {
        return skip("gpu written");
    }
    if (True(image->flags & ImageFlagBits::Converted)) {
        return skip("converted");
    }
    if (True(image->flags & (ImageFlagBits::Unbacked | ImageFlagBits::IsDecoding))) {
        return skip("not uploaded");
    }
    if (image->IsRescaled() || info.num_samples > 1) {
        return skip("rescaled or msaa");
    }
    if (GetFormatType(info.format) != SurfaceType::ColorTexture) {
        return skip("depth");
    }
    if (info.type == VideoCommon::ImageType::Linear || info.type == VideoCommon::ImageType::Buffer) {
        return skip("linear");
    }
    GuestCompare compare{
        .memory = gpu_memory,
        .info = info,
        .gpu_addr = image->gpu_addr,
        .guest_size = image->guest_size_bytes,
        .level = view.range.base.level,
    };
    if (info.type != VideoCommon::ImageType::e3D && info.resources.layers > 1) {
        compare.info.resources.layers = 1;
        compare.gpu_addr += u64{static_cast<u32>(view.range.base.layer)} * info.layer_stride;
        compare.guest_size = info.layer_stride;
    }
    return compare;
}

bool FrameDump::ReadGuest(GuestCompare& compare) {
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead> swizzled(
        *compare.memory, compare.gpu_addr, compare.guest_size, &swizzle_scratch);
    unswizzle_scratch.resize(VideoCommon::CalculateUnswizzledSizeBytes(compare.info));
    const auto copies = VideoCommon::UnswizzleImage(*compare.memory, compare.gpu_addr,
                                                    compare.info, swizzled, unswizzle_scratch);
    for (const auto& copy : copies) {
        if (copy.image_subresource.base_level != compare.level) {
            continue;
        }
        if (copy.buffer_offset + copy.buffer_size > unswizzle_scratch.size()) {
            return false;
        }
        const auto begin = unswizzle_scratch.begin() + static_cast<std::ptrdiff_t>(copy.buffer_offset);
        compare.bytes.assign(begin, begin + static_cast<std::ptrdiff_t>(copy.buffer_size));
        compare.read = true;
        return true;
    }
    return false;
}

u32 FrameDump::TexelBytes(const Target& target) {
    switch (target.depth_encoding) {
    case DepthEncoding::None:
        return VideoCore::Surface::BytesPerBlock(target.format);
    case DepthEncoding::Unorm16:
        return 2;
    default:
        return 4;
    }
}

int FrameDump::Decode(const Target& target, const u8* pixel, std::array<float, 4>& out) {
    switch (target.depth_encoding) {
    case DepthEncoding::None:
        return DecodePixel(target.format, pixel, out);
    case DepthEncoding::Unorm16:
        out = {Unorm16(Load<u16>(pixel, 0)), 0.0f, 0.0f, 1.0f};
        return 1;
    case DepthEncoding::Unorm24:
        out = {static_cast<float>(Load<u32>(pixel, 0) & 0xffffff) / 16777215.0f, 0.0f, 0.0f, 1.0f};
        return 1;
    case DepthEncoding::Float32:
        out = {Load<float>(pixel, 0), 0.0f, 0.0f, 1.0f};
        return 1;
    }
    return 0;
}

bool FrameDump::ShouldRecordTarget(const Target& target) const {
    if (min_depth_side == 0) {
        return true;
    }
    return target.depth_encoding != DepthEncoding::None &&
           (target.width >= min_depth_side || target.height >= min_depth_side);
}

bool FrameDump::BeginPass(const void* framebuffer, std::span<ImageView* const> colors,
                          ImageView* depth) {
    if (framebuffer == pass_framebuffer) {
        return false;
    }
    const bool recorded = EndPass();
    pass_framebuffer = framebuffer;
    pass_targets.clear();
    for (u32 slot = 0; slot < colors.size(); ++slot) {
        if (!colors[slot]) {
            continue;
        }
        if (const auto target = MakeTarget(*colors[slot], slot)) {
            pass_targets.push_back(*target);
        }
    }
    // DUF-159 D: the depth target too (slot 8), so depth-only passes have a record.
    if (depth != nullptr) {
        if (const auto target = MakeTarget(*depth, 8)) {
            pass_targets.push_back(*target);
        }
    }
    step_this_pass = pass_index == step_pass_index ||
                     (step_target_addr != 0 &&
                      std::ranges::any_of(pass_targets, [this](const Target& target) {
                          return target.gpu_addr == step_target_addr;
                      }));
    pass_hashes.clear();
    pass_sampled.clear();
    pass_pending_sampled.clear();
    pass_first_draw = draws;
    return recorded;
}

namespace {
std::optional<std::pair<GPUVAddr, u32>> SampledKey(const FrameDump::Sampled& texture) {
    const Image* const image = texture.view ? texture.view->BackingImage() : nullptr;
    if (!image) {
        return std::nullopt;
    }
    return std::pair{image->gpu_addr, (static_cast<u32>(texture.view->format) << 16) |
                                          (static_cast<u32>(texture.view->range.base.level) << 8) |
                                          static_cast<u32>(texture.view->range.base.layer)};
}
} // Anonymous namespace

bool FrameDump::RecordSampled(const Sampled& texture, u32 index, std::string name,
                              std::string tags) {
    tags += SamplerJson(texture.sampler);
    if (const auto target = MakeTarget(*texture.view, index, true)) {
        auto compare = MakeCompare(*texture.view, tags);
        return Record(*target, std::move(name), std::move(tags), true, std::move(compare));
    }
    const Image& image = *texture.view->BackingImage();
    const auto& info = image.info;
    Enqueue({.tags = fmt::format(
                 R"({{"name":"{}",{},"format":"{}","width":{},"height":{},"depth":{},"type":{},"gpu_addr":"{:#x}","skipped":"format"}})",
                 name, tags, info.format, info.size.width, info.size.height, info.size.depth,
                 static_cast<u32>(info.type), image.gpu_addr)});
    return false;
}

bool FrameDump::NoteSampled(std::span<const Sampled> textures) {
    bool recorded = false;
    if (min_depth_side != 0) {
        for (const Sampled& texture : textures) {
            const auto key = SampledKey(texture);
            if (!key || std::ranges::find(sampled_depth_once, *key) != sampled_depth_once.end()) {
                continue;
            }
            const auto target = texture.view ? MakeTarget(*texture.view, 0) : std::nullopt;
            if (!target || target->depth_encoding == DepthEncoding::None ||
                (target->width < min_depth_side && target->height < min_depth_side)) {
                continue;
            }
            const u32 index = static_cast<u32>(sampled_depth_once.size());
            sampled_depth_once.push_back(*key);
            recorded |= RecordSampled(
                texture, index,
                fmt::format("{:04}_sampled_depth{:03}_s{}_tic{}", sequence++, index, texture.stage,
                            texture.tic),
                fmt::format(
                    R"("kind":"sampled_depth","pass":{},"draw":{},"stage":{},"tic":{},"index":{})",
                    pass_index, draws - 1, texture.stage, texture.tic, index));
        }
        return recorded;
    }
    for (const Sampled& texture : textures) {
        const auto key = SampledKey(texture);
        if (!key || std::ranges::find(pass_sampled, *key) != pass_sampled.end()) {
            continue;
        }
        const u32 index = static_cast<u32>(pass_sampled.size());
        pass_sampled.push_back(*key);
        std::string name = fmt::format("{:04}_pass{:03}_tex{:02}_s{}_tic{}", sequence++,
                                       pass_index, index, texture.stage, texture.tic);
        std::string tags =
            fmt::format(R"("kind":"sampled","pass":{},"draw":{},"stage":{},"tic":{},"index":{})",
                        pass_index, draws - 1, texture.stage, texture.tic, index);
        // Held as values: the view can move before the pass ends.
        if (const auto target = MakeTarget(*texture.view, index, true)) {
            std::string pending_tags = tags + SamplerJson(texture.sampler);
            auto compare = MakeCompare(*texture.view, pending_tags);
            pass_pending_sampled.push_back({.target = *target,
                                            .name = std::move(name),
                                            .tags = std::move(pending_tags),
                                            .compare = std::move(compare)});
        } else {
            recorded |= RecordSampled(texture, index, std::move(name), std::move(tags));
        }
    }
    return recorded;
}

void FrameDump::NoteDispatchSampled(u64 shader_hash, std::span<const Sampled> textures) {
    if (min_depth_side != 0) {
        for (const Sampled& texture : textures) {
            const auto key = SampledKey(texture);
            if (!key || std::ranges::find(sampled_depth_once, *key) != sampled_depth_once.end()) {
                continue;
            }
            const auto target = texture.view ? MakeTarget(*texture.view, 0) : std::nullopt;
            if (!target || target->depth_encoding == DepthEncoding::None ||
                (target->width < min_depth_side && target->height < min_depth_side)) {
                continue;
            }
            const u32 index = static_cast<u32>(sampled_depth_once.size());
            sampled_depth_once.push_back(*key);
            RecordSampled(
                texture, index,
                fmt::format("{:04}_sampled_depth_dispatch{:04}_{:016x}_tex{:02}_tic{}", sequence++,
                            dispatches, shader_hash, index, texture.tic),
                fmt::format(
                    R"("kind":"sampled_depth","dispatch":{},"after_draws":{},"stage":{},"tic":{},"index":{},"shaders":["{:016x}"])",
                    dispatches, draws, texture.stage, texture.tic, index, shader_hash));
        }
        return;
    }
    for (u32 index = 0; index < textures.size(); ++index) {
        const Sampled& texture = textures[index];
        const auto key = SampledKey(texture);
        if (!key) {
            continue;
        }
        const std::tuple<u64, GPUVAddr, u32> seen{shader_hash, key->first, key->second};
        if (std::ranges::find(dispatch_sampled, seen) != dispatch_sampled.end()) {
            continue;
        }
        dispatch_sampled.push_back(seen);
        RecordSampled(
            texture, index,
            fmt::format("{:04}_dispatch{:04}_{:016x}_tex{:02}_tic{}", sequence++, dispatches,
                        shader_hash, index, texture.tic),
            fmt::format(
                R"("kind":"sampled","dispatch":{},"after_draws":{},"stage":{},"tic":{},"index":{},"shaders":["{:016x}"])",
                dispatches, draws, texture.stage, texture.tic, index, shader_hash));
    }
}

bool FrameDump::NoteBuffers(bool compute, std::span<const u64> shader_hashes,
                            std::span<BoundBuffer> buffers) {
    if (min_depth_side != 0) {
        return false;
    }
    bool recorded = false;
    for (BoundBuffer& buffer : buffers) {
        const size_t program = compute ? 0 : buffer.stage + 1;
        const u64 shader = program < shader_hashes.size() ? shader_hashes[program] : 0;
        const std::tuple<u64, bool, u32, u64, u32> key{shader, buffer.storage, buffer.index,
                                                       buffer.device_addr, buffer.size};
        if (std::ranges::find(seen_buffers, key) != seen_buffers.end()) {
            continue;
        }
        seen_buffers.push_back(key);
        const std::string owner =
            compute ? fmt::format(R"("dispatch":{},"after_draws":{})", dispatches, draws)
                    : fmt::format(R"("pass":{},"draw":{})", pass_index, draws - 1);
        const bool from_host = buffer.guest.empty();
        std::string tags = fmt::format(
            R"("kind":"buffer",{},"stage":{},"shader":"{:016x}","type":"{}","index":{},"written":{},"gpu_addr":"{:#x}","device_addr":"{:#x}","bound_size":{},"size":{},"gpu_modified":{},"source":"{}")",
            owner, buffer.stage, shader, buffer.storage ? "storage" : "uniform", buffer.index,
            buffer.written, buffer.gpu_addr, buffer.device_addr, buffer.bound_size, buffer.size,
            buffer.gpu_modified, from_host ? "host" : "guest");
        if (!from_host) {
            if (UnderFloor()) {
                ++skipped_buffers;
                Enqueue({.tags = fmt::format(R"({{{},"skipped":"floor"}})", tags)});
                continue;
            }
            Enqueue({.tags = std::move(tags), .data = std::move(buffer.guest), .raw = true});
            continue;
        }
        recorded |= RecordBuffer(buffer.host, buffer.host_offset, buffer.size, std::move(tags));
    }
    return recorded;
}

void FrameDump::NoteLaunch(u64 shader_hash, const std::array<u32, 3>& grid,
                           const std::array<u32, 3>& block, std::optional<GPUVAddr> indirect,
                           std::optional<std::array<u32, 3>> indirect_grid) {
    std::string tags = fmt::format(
        R"({{"kind":"launch","dispatch":{},"after_draws":{},"shaders":["{:016x}"],"grid":[{},{},{}],"block":[{},{},{}])",
        dispatches, draws, shader_hash, grid[0], grid[1], grid[2], block[0], block[1], block[2]);
    if (indirect) {
        tags += fmt::format(R"(,"indirect":"{:#x}")", *indirect);
    }
    if (indirect_grid) {
        tags += fmt::format(R"(,"indirect_grid_guest":[{},{},{}])", (*indirect_grid)[0],
                            (*indirect_grid)[1], (*indirect_grid)[2]);
    }
    Enqueue({.tags = tags + "}"});
}

void FrameDump::NoteDraw(std::span<const u64> shader_hashes) {
    ++draws;
    for (const u64 hash : shader_hashes) {
        if (hash != 0 && pass_hashes.size() < 32 &&
            std::ranges::find(pass_hashes, hash) == pass_hashes.end()) {
            pass_hashes.push_back(hash);
        }
    }
}

void FrameDump::NoteDrawDetail(std::string_view fields) {
    Enqueue(Job{.tags = fmt::format(R"({{"kind":"draw","pass":{},"draw":{},{}}})", pass_index,
                                    draws - 1, fields)});
}

bool FrameDump::RecordStep() {
    constexpr u32 StepDrawsCap = 128;
    if (!step_this_pass || !pass_framebuffer || step_draws >= StepDrawsCap) {
        return false;
    }
    ++step_draws;
    bool recorded = false;
    for (const Target& target : pass_targets) {
        recorded |= Record(
            target,
            fmt::format("{:04}_pass{:03}_afterdraw{}_rt{}", sequence++, pass_index, draws - 1,
                        target.slot),
            fmt::format(R"("kind":"pass_step","pass":{},"draw":{},"slot":{})", pass_index,
                        draws - 1, target.slot));
    }
    return recorded;
}

bool FrameDump::EndPass() {
    if (!pass_framebuffer) {
        return false;
    }
    pass_framebuffer = nullptr;
    std::string shaders;
    for (const u64 hash : pass_hashes) {
        shaders += fmt::format("{}\"{:016x}\"", shaders.empty() ? "" : ",", hash);
    }
    bool recorded = false;
    for (const Target& target : pass_targets) {
        recorded |= Record(
            target,
            fmt::format("{:04}_pass{:03}_d{}-{}_rt{}", sequence++, pass_index, pass_first_draw,
                        draws, target.slot),
            fmt::format(R"("kind":"pass","pass":{},"first_draw":{},"draw_count":{},"slot":{},"shaders":[{}])",
                        pass_index, pass_first_draw, draws - pass_first_draw, target.slot,
                        shaders));
    }
    // The pass's render targets go first, then what it sampled (read back at the pass's end).
    // DUF-153 C: a pass of at most 2 draws (full-screen passes; T-152's NaN came from one) reads
    // back all its inputs past the sampled share; only SIZE_CAP stops them.
    const bool small_pass = draws - pass_first_draw <= 2;
    for (PendingSampled& pending : pass_pending_sampled) {
        recorded |= Record(pending.target, std::move(pending.name), std::move(pending.tags),
                           !small_pass, std::move(pending.compare));
    }
    pass_pending_sampled.clear();
    ++pass_index;
    return recorded;
}

void FrameDump::CaptureDispatch(u64 shader_hash, std::span<ImageView* const> written) {
    const u32 dispatch = dispatches++;
    for (u32 slot = 0; slot < written.size(); ++slot) {
        const auto target = written[slot] ? MakeTarget(*written[slot], slot) : std::nullopt;
        if (!target) {
            continue;
        }
        Record(*target,
               fmt::format("{:04}_dispatch{:04}_{:016x}_img{}", sequence++, dispatch, shader_hash,
                           slot),
               fmt::format(R"("kind":"dispatch","dispatch":{},"after_draws":{},"slot":{},"shaders":["{:016x}"])",
                           dispatch, draws, slot, shader_hash));
    }
}

void FrameDump::CapturePresent(ImageView& view) {
    if (const auto target = MakeTarget(view, 0)) {
        Record(*target, fmt::format("{:04}_present", sequence++),
               fmt::format(R"("kind":"present","after_draws":{})", draws));
    }
}

bool FrameDump::Record(const Target& target, std::string name, std::string tags, bool sampled,
                       std::optional<GuestCompare> compare) {
    if (!ShouldRecordTarget(target)) {
        return false;
    }
    name += target.depth > 1 ? fmt::format("_{}_{}x{}x{}_{:x}", target.format, target.width,
                                           target.height, target.depth, target.gpu_addr)
                             : fmt::format("_{}_{}x{}_{:x}", target.format, target.width,
                                           target.height, target.gpu_addr);
    if (target.msaa) {
        Enqueue({.tags = fmt::format(R"({{"name":"{}",{},"skipped":"msaa"}})", name, tags)});
        return false;
    }
    // Compressed formats are read back whole, as stored: block rows, no step.
    const bool blocks = target.block_width != 1 || target.block_height != 1;
    const u32 step =
        (!blocks && capture_step > 1 && (target.width >= 4096 || target.height >= 4096))
            ? capture_step
            : 1;
    const u32 out_width = step == 1 ? target.width : std::max(1U, target.width / step);
    const u32 out_height = step == 1 ? target.height : std::max(1U, target.height / step);
    const u32 bytes_per_pixel = TexelBytes(target);
    const u32 block_columns = (target.width + target.block_width - 1) / target.block_width;
    const u32 block_rows = (target.height + target.block_height - 1) / target.block_height;
    const size_t size = blocks
                            ? size_t{block_columns} * block_rows * target.depth * bytes_per_pixel
                            : size_t{target.width} * out_height * target.depth * bytes_per_pixel;
    if (sampled && recorded_bytes + size > SAMPLED_CAP) {
        ++capped_sampled;
        Enqueue({.tags = fmt::format(R"({{"name":"{}",{},"skipped":"sampled cap"}})", name, tags)});
        return false;
    }
    if (recorded_bytes + size > SIZE_CAP) {
        truncated = true;
        return false;
    }
    if (UnderFloor()) {
        ++skipped_images;
        Enqueue({.tags = fmt::format(R"({{"name":"{}",{},"skipped":"floor"}})", name, tags)});
        return false;
    }
    recorded_bytes += size;
    vk::Buffer buffer = memory_allocator.CreateBuffer(
        VkBufferCreateInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        },
        MemoryUsage::Download);
    std::vector<VkBufferImageCopy> copies;
    copies.reserve(static_cast<size_t>(out_height) * target.depth);
    VkDeviceSize offset{};
    for (u32 z = 0; blocks && z < target.depth; ++z) {
        copies.push_back(VkBufferImageCopy{
            .bufferOffset = offset,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevel = static_cast<u32>(target.level),
                .baseArrayLayer = static_cast<u32>(target.layer),
                .layerCount = 1,
            },
            .imageOffset{0, 0, static_cast<s32>(z)},
            .imageExtent{target.width, target.height, 1},
        });
        offset += VkDeviceSize{block_columns} * block_rows * bytes_per_pixel;
    }
    for (u32 z = 0; !blocks && z < target.depth; ++z) {
        for (u32 row = 0; row < out_height; ++row) {
            copies.push_back(VkBufferImageCopy{
                .bufferOffset = offset,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource{
                    .aspectMask = target.depth_encoding == DepthEncoding::None
                                      ? VkImageAspectFlags{VK_IMAGE_ASPECT_COLOR_BIT}
                                      : VkImageAspectFlags{VK_IMAGE_ASPECT_DEPTH_BIT},
                    .mipLevel = static_cast<u32>(target.level),
                    .baseArrayLayer = static_cast<u32>(target.layer),
                    .layerCount = 1,
                },
                .imageOffset{0, static_cast<s32>(row * step), static_cast<s32>(z)},
                .imageExtent{target.width, 1, 1},
            });
            offset += VkDeviceSize{target.width} * bytes_per_pixel;
        }
    }
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record(
        [image = target.image, destination = *buffer, copies = std::move(copies)](
            vk::CommandBuffer cmdbuf) {
        const VkMemoryBarrier before{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, before);
        cmdbuf.CopyImageToBuffer(image, VK_IMAGE_LAYOUT_GENERAL, destination, copies);
        const VkMemoryBarrier after{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT |
                             VK_ACCESS_MEMORY_WRITE_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0,
                               after);
    });
    pending_bytes += size;
    Target captured = target;
    captured.width = out_width;
    captured.height = out_height;
    readbacks.push_back({.buffer = std::move(buffer),
                         .target = captured,
                         .name = std::move(name),
                         .tags = std::move(tags),
                         .raw = false,
                         .bytes = size,
                         .source_width = target.width,
                         .source_height = target.height,
                         .step = step,
                         .compare = std::move(compare)});
    return true;
}

bool FrameDump::RecordBuffer(VkBuffer source, u32 offset, u32 size, std::string tags) {
    if (recorded_bytes + size > SAMPLED_CAP) {
        ++capped_sampled;
        Enqueue({.tags = fmt::format(R"({{{},"skipped":"sampled cap"}})", tags)});
        return false;
    }
    if (recorded_bytes + size > SIZE_CAP) {
        truncated = true;
        return false;
    }
    if (UnderFloor()) {
        ++skipped_buffers;
        Enqueue({.tags = fmt::format(R"({{{},"skipped":"floor"}})", tags)});
        return false;
    }
    recorded_bytes += size;
    vk::Buffer buffer = memory_allocator.CreateBuffer(
        VkBufferCreateInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        },
        MemoryUsage::Download);
    const VkBufferCopy copy{.srcOffset = offset, .dstOffset = 0, .size = size};
    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([source, destination = *buffer, copy](vk::CommandBuffer cmdbuf) {
        const VkMemoryBarrier before{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, before);
        cmdbuf.CopyBuffer(source, destination, copy);
        const VkMemoryBarrier after{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT |
                             VK_ACCESS_MEMORY_WRITE_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0,
                               after);
    });
    pending_bytes += size;
    readbacks.push_back({.buffer = std::move(buffer),
                         .target = {},
                         .name = {},
                         .tags = std::move(tags),
                         .raw = true,
                         .bytes = size});
    return true;
}

void FrameDump::DrainIfFull() {
    if (pending_bytes >= STAGING_BUDGET) {
        Drain();
    }
}

void FrameDump::Drain() {
    if (readbacks.empty()) {
        return;
    }
    scheduler.Finish();
    for (Readback& readback : readbacks) {
        if (!readback.raw) {
            // One image at a time from readback to written file.
            std::unique_lock lock{queue_mutex};
            queue_room.wait(lock, [this] { return queued_bytes == 0 || stop_writer; });
        }
        readback.buffer.Invalidate();
        const auto mapped = readback.buffer.Mapped().first(readback.bytes);
        std::vector<u8> data;
        if (readback.raw || readback.step == 1) {
            data.assign(mapped.begin(), mapped.end());
        } else {
            const u32 bytes_per_pixel = TexelBytes(readback.target);
            const u32 source_width = readback.source_width;
            const u32 source_height = readback.target.height;
            const u32 target_width = readback.target.width;
            const size_t source_row_bytes = size_t{source_width} * bytes_per_pixel;
            const size_t target_row_bytes = size_t{target_width} * bytes_per_pixel;
            data.resize(target_row_bytes * source_height * readback.target.depth);
            for (u32 z = 0; z < readback.target.depth; ++z) {
                for (u32 y = 0; y < source_height; ++y) {
                    const u8* const src_row =
                        mapped.data() + (static_cast<size_t>(z) * source_height + y) * source_row_bytes;
                    u8* const dst_row =
                        data.data() + (static_cast<size_t>(z) * source_height + y) * target_row_bytes;
                    for (u32 x = 0; x < target_width; ++x) {
                        std::memcpy(dst_row + static_cast<size_t>(x) * bytes_per_pixel,
                                    src_row + static_cast<size_t>(x * readback.step) * bytes_per_pixel,
                                    bytes_per_pixel);
                    }
                }
            }
        }
        if (readback.compare) {
            CompareGuest(readback, data);
        }
        Enqueue({.target = readback.target,
                 .name = std::move(readback.name),
                 .tags = std::move(readback.tags),
                 .data = std::move(data),
                 .raw = readback.raw});
    }
    readbacks.clear();
    pending_bytes = 0;
}

void FrameDump::CompareGuest(Readback& readback, std::span<const u8> data) {
    GuestCompare& compare = *readback.compare;
    if (readback.step != 1) {
        readback.tags += R"(,"guest_match":null,"compare":"downscaled")";
        return;
    }
    if (compare.guest_size > GUEST_HOLD) {
        readback.tags += R"(,"guest_match":null,"compare":"too large")";
        return;
    }
    if (!ReadGuest(compare)) {
        readback.tags += R"(,"guest_match":null,"compare":"layout")";
        return;
    }
    if (compare.bytes.size() != data.size()) {
        readback.tags += fmt::format(R"(,"guest_match":null,"compare":"size {} vs {}")",
                                     compare.bytes.size(), data.size());
        compare.bytes = {};
        return;
    }
    size_t diff_bytes = 0;
    for (size_t i = 0; i < data.size(); ++i) {
        diff_bytes += data[i] != compare.bytes[i] ? 1 : 0;
    }
    compare.bytes = {};
    ++sampled_compared;
    if (diff_bytes != 0) {
        ++sampled_differ;
    }
    readback.tags +=
        fmt::format(R"(,"guest_match":{},"diff_bytes":{})", diff_bytes == 0, diff_bytes);
}

bool FrameDump::UnderFloor() {
    const u64 available = Common::GetAvailablePhysicalMemory();
    if (available == 0 || available >= AVAILABLE_FLOOR) {
        return false;
    }
    if (skipped_images + skipped_buffers == 0) {
        LOG_WARNING(Render_Vulkan, "Frame dump: {} MiB available (floor {} MiB), skipping readbacks",
                    available >> 20, AVAILABLE_FLOOR >> 20);
    }
    return true;
}

void FrameDump::Enqueue(Job job) {
    const size_t bytes = job.data.size();
    const bool image = !job.raw && !job.name.empty();
    {
        std::unique_lock lock{queue_mutex};
        queue_room.wait(lock, [&] {
            if (stop_writer || queued_bytes == 0) {
                return true;
            }
            return !image && queued_bytes + bytes <= QUEUE_BUDGET;
        });
        queued_bytes += bytes;
        queue.push_back(std::move(job));
    }
    queue_ready.notify_one();
}

void FrameDump::WriterLoop() {
    for (;;) {
        Job job;
        {
            std::unique_lock lock{queue_mutex};
            queue_ready.wait(lock, [this] { return !queue.empty() || stop_writer; });
            if (queue.empty()) {
                return;
            }
            job = std::move(queue.front());
            queue.pop_front();
        }
        const size_t job_bytes = job.data.size();
        const auto release = [this, job_bytes] {
            {
                std::scoped_lock lock{queue_mutex};
                queued_bytes -= job_bytes;
            }
            queue_room.notify_all();
        };
        if (job.summary) {
            manifest << fmt::format(
                            R"({{"kind":"summary","images":{},{},"bytes":{},"truncated":{},"skipped_images":{},"skipped_buffers":{},"sampled_compared":{},"sampled_differ":{}}})",
                            images, job.tags, written_bytes, job.truncated, job.skipped_images,
                            job.skipped_buffers, job.sampled_compared, job.sampled_differ)
                     << '\n';
            manifest.close();
            const std::string stop =
                job.truncated ? fmt::format(" (stopped at the {} GiB cap)", SIZE_CAP >> 30) : "";
            LOG_INFO(Render_Vulkan,
                     "Frame dump done: {} images, {}, {} MiB in {}{}; {} sampled textures and "
                     "buffers over the {} MiB share; {} buffers skipped, {} images skipped under "
                     "the floor; {} sampled textures compared with guest memory, {} sampled "
                     "textures differ from guest memory",
                     images, job.tags, written_bytes >> 20, directory.string(), stop,
                     job.capped_sampled, SAMPLED_CAP >> 20, job.skipped_buffers,
                     job.skipped_images, job.sampled_compared, job.sampled_differ);
            release();
            if (report_id != 0) {
                VideoCore::Nx2Debug::FinishCapture(report_id, {});
            }
            continue;
        }
        if (job.raw) {
            WriteBuffer(job);
        } else if (job.name.empty()) {
            manifest << job.tags << '\n';
        } else {
            Write(job);
        }
        manifest.flush();
        job.data = {};
        release();
    }
}

void FrameDump::Write(const Job& job) {
    const Target& target = job.target;
    const u32 bytes_per_pixel = TexelBytes(target);
    const size_t pixels = size_t{target.width} * target.height * target.depth;
    const std::span<const u8> data = job.data;
    WriteFile(job.name + ".raw.zst",
              Common::Compression::CompressDataZSTDDefault(data.data(), data.size()));
    ++images;

    std::array<float, 4> pixel;
    const bool blocks = target.block_width != 1 || target.block_height != 1;
    const int channels = blocks ? 0 : Decode(target, data.data(), pixel);
    std::string stats;
    std::string depth_stats = blocks ? fmt::format(R"(,"block":[{},{}],"png_skipped":"compressed")",
                                                   target.block_width, target.block_height)
                                     : std::string{};
    std::string png{"null"};
    // The preview's RGB copy and the PNG encoder's filter rows and deflate output, about four
    // RGB copies.
    const bool preview_fits = data.size() + pixels * 3 * 4 <= WRITER_BUDGET;
    if (!preview_fits) {
        png = R"(null,"png_skipped":"writer budget")";
    }
    if (channels != 0 && preview_fits) {
        constexpr double inf = std::numeric_limits<double>::infinity();
        std::array<double, 4> lo{inf, inf, inf, inf};
        std::array<double, 4> hi{-inf, -inf, -inf, -inf};
        std::array<double, 4> sum{};
        std::array<u64, 4> nans{};
        std::array<u64, 4> infs{};
        const bool encode = target.depth_encoding == DepthEncoding::None && IsFloat(target.format);
        const bool depth = target.depth_encoding != DepthEncoding::None;
        double depth_min = inf;
        double depth_max = -inf;
        if (depth) {
            for (size_t index = 0; index < pixels; ++index) {
                Decode(target, data.data() + index * bytes_per_pixel, pixel);
                const double value = pixel[0];
                if (value > 0.0 && value < 1.0 && std::isfinite(value)) {
                    depth_min = std::min(depth_min, value);
                    depth_max = std::max(depth_max, value);
                }
            }
            depth_stats =
                fmt::format(R"(,"depth_min":{},"depth_max":{})", JsonNumber(depth_min),
                            JsonNumber(depth_max));
        }
        std::vector<u8> rgb(pixels * 3);
        for (size_t index = 0; index < pixels; ++index) {
            Decode(target, data.data() + index * bytes_per_pixel, pixel);
            bool finite = true;
            for (int c = 0; c < channels; ++c) {
                const double value = pixel[c];
                if (std::isnan(value)) {
                    ++nans[c];
                    finite = false;
                } else if (std::isinf(value)) {
                    ++infs[c];
                    finite = false;
                } else {
                    lo[c] = std::min(lo[c], value);
                    hi[c] = std::max(hi[c], value);
                    sum[c] += value;
                }
            }
            u8* const out = &rgb[index * 3];
            if (!finite) {
                out[0] = 255;
                out[1] = 0;
                out[2] = 255;
                continue;
            }
            if (depth) {
                const double value = pixel[0];
                u8 shade{};
                if (!(value > 0.0)) {
                    shade = 0;
                } else if (value >= 1.0) {
                    shade = 255;
                } else if (std::isfinite(depth_min) && std::isfinite(depth_max) &&
                           depth_max > depth_min) {
                    const double scaled = std::clamp((value - depth_min) / (depth_max - depth_min),
                                                     0.0, 1.0);
                    shade = PreviewByte(static_cast<float>(scaled), false);
                } else {
                    shade = 127;
                }
                out[0] = shade;
                out[1] = shade;
                out[2] = shade;
            } else {
                for (int c = 0; c < 3; ++c) {
                    out[c] = PreviewByte(pixel[channels == 1 ? 0 : c], encode);
                }
            }
        }
        std::array<double, 4> mean{};
        for (int c = 0; c < channels; ++c) {
            const u64 finite_count = pixels - nans[c] - infs[c];
            mean[c] = finite_count != 0 ? sum[c] / static_cast<double>(finite_count) : inf;
        }
        const auto first = [channels](const auto& values) {
            return std::span(values.data(), static_cast<size_t>(channels));
        };
        stats = fmt::format(R"(,"min":{},"max":{},"mean":{},"nan":{},"inf":{})",
                            JsonArray(first(lo)), JsonArray(first(hi)), JsonArray(first(mean)),
                            JsonArray(first(nans)), JsonArray(first(infs)));
        // DUF-153 C: name each image holding NaN; the manifest's sampled lines for the same
        // pass and draw carry their own NaN counts.
        if (const u64 nan_pixels = *std::ranges::max_element(first(nans)); nan_pixels != 0) {
            LOG_INFO(Render_Vulkan, "Frame dump: {} holds {} NaN pixels", job.name, nan_pixels);
        }
        std::vector<u8> encoded;
        const int ok = stbi_write_png_to_func(
            [](void* context, void* bytes, int size) {
                auto* const out = static_cast<std::vector<u8>*>(context);
                const auto* const begin = static_cast<const u8*>(bytes);
                out->insert(out->end(), begin, begin + size);
            },
            &encoded, static_cast<int>(target.width), static_cast<int>(target.height * target.depth), 3,
            rgb.data(), static_cast<int>(target.width * 3));
        if (ok != 0) {
            WriteFile(job.name + ".png", encoded);
            png = fmt::format("\"{}.png\"", job.name);
        }
    }
    manifest << fmt::format(
                    R"({{"name":"{}",{},"format":"{}","width":{},"height":{},"depth":{},"level":{},"layer":{},"gpu_addr":"{:#x}","rescaled":{},"depth_encoding":{},"raw":"{}.raw.zst","png":{}{}{}}})",
                    job.name, job.tags, target.format, target.width, target.height,
                    target.depth, target.level, target.layer, target.gpu_addr, target.rescaled,
                    static_cast<u32>(target.depth_encoding), job.name, png, stats, depth_stats)
             << '\n';
}

void FrameDump::WriteBuffer(const Job& job) {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(job.data.data()),
                                        job.data.size());
    const std::string name = fmt::format("buffer_{:016x}.bin.zst", hash);
    if (std::ranges::find(written_buffers, hash) == written_buffers.end()) {
        written_buffers.push_back(hash);
        WriteFile(name, Common::Compression::CompressDataZSTDDefault(job.data.data(),
                                                                     job.data.size()));
    }
    manifest << fmt::format(R"({{{},"hash":"{:016x}","raw":"{}"}})", job.tags, hash, name) << '\n';
}

void FrameDump::WriteFile(const std::string& name, std::span<const u8> data) {
    std::ofstream file{directory / name, std::ios::binary};
    file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    written_bytes += data.size();
}

void FrameDump::TickFrame() {
    ZetaTraceTickFrame();
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    switch (schedule.Tick(elapsed)) {
    case FrameDumpSchedule::Step::None:
        return;
    case FrameDumpSchedule::Step::Finish:
        EndPass();
        Drain();
        Enqueue({.tags = fmt::format(R"("passes":{},"draws":{},"dispatches":{})", pass_index,
                                     draws, dispatches),
                 .summary = true,
                 .truncated = truncated,
                 .skipped_images = skipped_images,
                 .skipped_buffers = skipped_buffers,
                 .capped_sampled = capped_sampled,
                 .sampled_compared = sampled_compared,
                 .sampled_differ = sampled_differ});
        return;
    case FrameDumpSchedule::Step::Start:
        if (schedule.FileTriggered()) {
            ResetCapture();
            directory = root_directory / fmt::format("frame-{}", schedule.Frame());
        }
        ZetaTraceStartWindow();
        break;
    }
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    manifest.open(directory / "manifest.jsonl", std::ios::trunc);
    if (!manifest) {
        LOG_ERROR(Render_Vulkan, "Frame dump: cannot write {}", directory.string());
        if (const u64 id = schedule.CaptureId(); id != 0) {
            VideoCore::Nx2Debug::FinishCapture(
                id, {.error = fmt::format("cannot write {}", directory.generic_string())});
        }
        schedule.Abort();
        return;
    }
    const u64 frame = schedule.Frame();
    manifest << fmt::format(R"({{"kind":"frame","frame":{},"seconds":{:.3f}}})", frame, elapsed)
             << '\n';
    writer = std::thread{[this] { WriterLoop(); }};
    LOG_INFO(Render_Vulkan, "Frame dump: capturing frame {} ({:.1f} s after boot){} into {}", frame,
             elapsed, schedule.Sampled() ? (schedule.Buffers() ? " with sampled textures and buffers" : " with sampled textures") : (schedule.Buffers() ? " with buffers" : ""), directory.string());
}

void FrameDumpSchedule::Configure(std::string_view at, std::filesystem::path trigger_file_,
                                  bool sampled_) {
    enabled = true;
    done = false;
    sampled = sampled_;
    buffers = sampled_;
    file_trigger_mode = false;
    file_capture = false;
    trigger_file.clear();
    trigger_frame = ~0ULL;
    trigger_seconds = std::numeric_limits<double>::infinity();
    if (at == "file") {
        file_trigger_mode = true;
        trigger_file = std::move(trigger_file_);
    } else if (at.ends_with('f')) {
        trigger_frame = std::strtoull(std::string{at}.c_str(), nullptr, 10);
    } else {
        trigger_seconds = std::strtod(std::string{at}.c_str(), nullptr);
    }
}

bool FrameDumpSchedule::Arm(bool sampled_, bool buffers_, u64 id) {
    if (capturing) {
        return false;
    }
    enabled = true;
    done = false;
    sampled = sampled_;
    buffers = buffers_;
    trigger_frame = 0;
    capture_id = id;
    return true;
}

FrameDumpSchedule::Step FrameDumpSchedule::Tick(double elapsed_seconds) {
    if (!enabled || done) {
        return Step::None;
    }
    ++frame;
    if (capturing) {
        SetCapturing(false);
        if (!file_trigger_mode) {
            done = true;
        } else if (file_capture) {
            std::error_code error;
            std::filesystem::remove(trigger_file, error);
            if (error) {
                LOG_WARNING(Render_Vulkan, "Frame dump: cannot remove {}, file trigger off",
                            trigger_file.string());
                done = true;
            }
        } else {
            trigger_frame = ~0ULL;
        }
        return Step::Finish;
    }
    std::error_code error;
    if (frame < trigger_frame && elapsed_seconds < trigger_seconds &&
        (!file_trigger_mode || frame % 30 != 0 ||
         !std::filesystem::exists(trigger_file, error))) {
        return Step::None;
    }
    file_capture = file_trigger_mode && frame < trigger_frame;
    if (file_capture) {
        capture_id = 0;
    }
    SetCapturing(true);
    return Step::Start;
}

void FrameDumpSchedule::Abort() {
    SetCapturing(false);
    done = true;
}

void FrameDumpSchedule::SetCapturing(bool value) {
    capturing = value;
    recording_sampled.store(value && sampled, std::memory_order_relaxed);
}

bool RecordingSampledTextures() noexcept {
    return recording_sampled.load(std::memory_order_relaxed);
}

namespace {
const std::vector<u64>& WatchedPipelineHashes() {
    static const std::vector<u64> hashes = [] {
        std::vector<u64> parsed;
        const char* value = std::getenv("DUFOLIUM_WATCH_PIPELINE");
        while (value != nullptr && *value != '\0' && parsed.size() < 8) {
            char* end = nullptr;
            const u64 hash = std::strtoull(value, &end, 16);
            if (end == value) {
                break;
            }
            if (hash != 0) {
                parsed.push_back(hash);
                LOG_INFO(Render_Vulkan, "Pipeline watch: {:016x} (DUFOLIUM_WATCH_PIPELINE)", hash);
            }
            value = *end == ',' ? end + 1 : end;
        }
        return parsed;
    }();
    return hashes;
}
} // Anonymous namespace

u64 WatchedPipelineHash() noexcept {
    const auto& hashes = WatchedPipelineHashes();
    return hashes.empty() ? 0 : hashes.front();
}

bool IsWatchedPipeline(u64 hash) noexcept {
    const auto& hashes = WatchedPipelineHashes();
    return !hashes.empty() && std::ranges::find(hashes, hash) != hashes.end();
}

bool UndefinedReadsWatch() noexcept {
    static const bool enabled = [] {
        const char* const value = std::getenv("DUFOLIUM_UNDEFINED_READS");
        const bool on = value != nullptr && value[0] == '1';
        if (on) {
            LOG_INFO(Render_Vulkan, "Undefined reads watch: on (DUFOLIUM_UNDEFINED_READS=1)");
        }
        return on;
    }();
    return enabled;
}

bool ZetaTraceActive() noexcept {
    return zeta_trace_min_side.load(std::memory_order_relaxed) != 0 &&
           zeta_trace_window_frames.load(std::memory_order_relaxed) != 0;
}

bool ZetaTraceShouldLog(u32 width, u32 height) noexcept {
    if (!ZetaTraceActive()) {
        return false;
    }
    const u32 min_side = zeta_trace_min_side.load(std::memory_order_relaxed);
    return width >= min_side || height >= min_side;
}

u64 ZetaTraceFrame() noexcept {
    return zeta_trace_frame.load(std::memory_order_relaxed);
}

void ZetaTraceLog(GPUVAddr zeta, u32 width, u32 height, u32 format, u32 samples,
                  std::string_view op, std::string_view extra) {
    if (!ZetaTraceShouldLog(width, height)) {
        return;
    }
    const u32 line = zeta_trace_lines.fetch_add(1, std::memory_order_relaxed);
    if (line >= 20'000) {
        if (!zeta_trace_capped_logged.exchange(true, std::memory_order_relaxed)) {
            LOG_INFO(Render_Vulkan, "Zeta trace: capped");
        }
        return;
    }
    LOG_INFO(Render_Vulkan, "Zeta trace: frame={} zeta={:#x} {}x{} fmt={} samples={} op={}{}{}",
             ZetaTraceFrame(), zeta, width, height, format, samples, op,
             extra.empty() ? "" : " ", extra);
}

} // namespace Vulkan
