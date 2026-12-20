// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdlib>
#include <type_traits>
#include <algorithm>
#include <unordered_map>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <fmt/ranges.h>
#include "common/hot_switch.h"
#include "common/assert.h"
#include "common/bit_util.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "video_core/dirty_flags.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/gpu.h"
#include "video_core/engines/puller.h"
#include "video_core/gpu_split.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_async_readback.h"
#include "video_core/nx2_cmdpage_diag.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/nx2_mme_hle.h"
#include "video_core/nx2_perf.h"
#include "video_core/nx2_profile.h"
#include "video_core/query_cache/frame_trace.h"
#include "video_core/query_dma.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/textures/texture.h"

namespace Tegra::Engines {

namespace {
/// DUFOLIUM_GPU_PROFILE (log only, GPU front): the writes the front sends for macros, each one
/// ring entry unless an HLE batch takes it, and how many are constant buffer data words in runs
/// of two or more with nothing else between (what one ring entry per run would carry).
/// Logged every 10 s.
struct MacroWriteSizing {
    u64 entries{};      ///< macro writes sent as their own ring entry
    u64 batched{};      ///< macro writes an HLE batch took
    u64 cb_words{};     ///< constant buffer data words among the entries
    u64 runs{};         ///< runs of 2+ consecutive constant buffer words
    u64 run_words{};    ///< words in those runs
    u64 longest{};
    u64 current{};      ///< length of the run in progress
    u64 others{};       ///< writes not from macros that passed here (end runs)
    std::chrono::steady_clock::time_point window{};

    void EndRun() {
        if (current >= 2) {
            ++runs;
            run_words += current;
            longest = (std::max)(longest, current);
        }
        current = 0;
    }
};
MacroWriteSizing g_macro_write_sizing;

/// Profile only: sizes sending runs of state writes as one ring entry (a register block). A run is state writes (no executable method) sent as their own entries
/// back to back: nothing else entered the ring between them.
struct StateRunSizing {
    u64 state{};        ///< state writes sent as their own entry
    u64 runs{};         ///< runs of 2 or more
    u64 run_words{};    ///< writes in those runs
    u64 longest{};
    std::array<u64, 4> by_length{}; ///< runs of 2, 3-4, 5-8, 9+
    u64 current{};
    u64 end_position{~0ULL}; ///< ring position after the last state write sent
    u64 first_position{};    ///< ring position at the first entry of the window
    std::chrono::steady_clock::time_point window{};

    void EndRun() {
        if (current >= 2) {
            ++runs;
            run_words += current;
            longest = (std::max)(longest, current);
            ++by_length[current == 2 ? 0 : current <= 4 ? 1 : current <= 8 ? 2 : 3];
        }
        current = 0;
    }
};
StateRunSizing g_state_run_sizing;

void NoteStateWriteForSizing(u64 position_before, u64 position_after) {
    StateRunSizing& m = g_state_run_sizing;
    ++m.state;
    if (position_before != m.end_position) {
        m.EndRun();
    }
    ++m.current;
    m.end_position = position_after;
    if ((m.state & 0xfff) != 0) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (m.window == std::chrono::steady_clock::time_point{}) {
        m.window = now;
        m.first_position = position_after;
        return;
    }
    const double seconds = std::chrono::duration<double>(now - m.window).count();
    if (seconds < 10.0) {
        return;
    }
    m.EndRun();
    const double ring_words = static_cast<double>(position_after - m.first_position);
    LOG_INFO(HW_GPU,
             "State write runs per second (front, log only): {:.0f} state writes sent as their own "
             "entry, of ~{:.0f} ring words/s; runs of 2+: {:.0f}/s carrying {:.0f} writes/s "
             "(mean {:.2f}, longest {}; runs of 2 {:.0f}, 3-4 {:.0f}, 5-8 {:.0f}, 9+ {:.0f}), so "
             "one entry per run removes {:.0f} entries/s",
             static_cast<double>(m.state) / seconds, ring_words / seconds,
             static_cast<double>(m.runs) / seconds, static_cast<double>(m.run_words) / seconds,
             m.runs == 0 ? 0.0 : static_cast<double>(m.run_words) / static_cast<double>(m.runs),
             m.longest, static_cast<double>(m.by_length[0]) / seconds,
             static_cast<double>(m.by_length[1]) / seconds,
             static_cast<double>(m.by_length[2]) / seconds,
             static_cast<double>(m.by_length[3]) / seconds,
             static_cast<double>(m.run_words - m.runs) / seconds);
    m = StateRunSizing{};
    m.window = now;
    m.first_position = position_after;
    m.end_position = position_after;
}

void NoteMacroWriteForSizing(bool from_macro, bool batched, bool cb_word) {
    MacroWriteSizing& m = g_macro_write_sizing;
    if (!from_macro) {
        ++m.others;
        m.EndRun();
    } else if (batched) {
        ++m.batched;
        m.EndRun();
    } else {
        ++m.entries;
        if (cb_word) {
            ++m.cb_words;
            ++m.current;
        } else {
            m.EndRun();
        }
    }
    if (((m.entries + m.others + m.batched) & 0xfff) != 0) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (m.window == std::chrono::steady_clock::time_point{}) {
        m.window = now;
        return;
    }
    const double seconds = std::chrono::duration<double>(now - m.window).count();
    if (seconds < 10.0) {
        return;
    }
    LOG_INFO(HW_GPU,
             "Macro writes per second (front): {:.0f} sent as their own ring entry ({:.0f} "
             "constant buffer data words), {:.0f} taken by HLE batches, {:.0f} other writes; "
             "constant buffer words in runs of 2+: {:.0f} runs/s carrying {:.0f} words/s (longest "
             "{}), so one entry per run removes {:.0f} entries/s",
             static_cast<double>(m.entries) / seconds, static_cast<double>(m.cb_words) / seconds,
             static_cast<double>(m.batched) / seconds, static_cast<double>(m.others) / seconds,
             static_cast<double>(m.runs) / seconds, static_cast<double>(m.run_words) / seconds,
             m.longest, static_cast<double>(m.run_words - m.runs) / seconds);
    const auto window = now;
    m = MacroWriteSizing{};
    m.window = window;
}
} // Anonymous namespace

/// First register id that is actually a Macro call.
constexpr u32 MacroRegistersStart = 0xE00;

Maxwell3D::Maxwell3D(MemoryManager& memory_manager_)
    : draw_manager()
    , memory_manager{memory_manager_}
    , macro_engine(true)
    , upload_state{memory_manager, regs.upload}
{
    dirty.flags.flip();
    InitializeRegisterDefaults();
    reports_fast_draw_breaks = true;
    execution_mask.reset();
    for (size_t i = 0; i < execution_mask.size(); i++)
        execution_mask[i] = IsMethodExecutable(u32(i));
    fast_maxwell3d = !record_write_history &&
                     !trace_first_method_writes && !VideoCommon::Nx2Profile::Enabled();
}

Maxwell3D::~Maxwell3D() = default;

void Maxwell3D::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
    upload_state.BindRasterizer(rasterizer_);
}

void Maxwell3D::InitializeRegisterDefaults() {
    // Initializes registers to their default values - what games expect them to be at boot. This is
    // for certain registers that may not be explicitly set by games.

    // Reset all registers to zero
    std::memset(&regs, 0, sizeof(regs));

    // Depth range near/far is not always set, but is expected to be the default 0.0f, 1.0f. This is
    // needed for ARMS.
    for (auto& viewport : regs.viewports) {
        viewport.depth_range_near = 0.0f;
        viewport.depth_range_far = 1.0f;
    }
    for (auto& viewport : regs.viewport_transform) {
        viewport.swizzle.x.Assign(Regs::ViewportSwizzle::PositiveX);
        viewport.swizzle.y.Assign(Regs::ViewportSwizzle::PositiveY);
        viewport.swizzle.z.Assign(Regs::ViewportSwizzle::PositiveZ);
        viewport.swizzle.w.Assign(Regs::ViewportSwizzle::PositiveW);
    }

    // Doom and Bomberman seems to use the uninitialized registers and just enable blend
    // so initialize blend registers with sane values
    regs.blend.color_op = Regs::Blend::Equation::Add_D3D;
    regs.blend.color_source = Regs::Blend::Factor::One_D3D;
    regs.blend.color_dest = Regs::Blend::Factor::Zero_D3D;
    regs.blend.alpha_op = Regs::Blend::Equation::Add_D3D;
    regs.blend.alpha_source = Regs::Blend::Factor::One_D3D;
    regs.blend.alpha_dest = Regs::Blend::Factor::Zero_D3D;
    for (auto& blend : regs.blend_per_target) {
        blend.color_op = Regs::Blend::Equation::Add_D3D;
        blend.color_source = Regs::Blend::Factor::One_D3D;
        blend.color_dest = Regs::Blend::Factor::Zero_D3D;
        blend.alpha_op = Regs::Blend::Equation::Add_D3D;
        blend.alpha_source = Regs::Blend::Factor::One_D3D;
        blend.alpha_dest = Regs::Blend::Factor::Zero_D3D;
    }
    regs.stencil_front_op.fail = Regs::StencilOp::Op::Keep_D3D;
    regs.stencil_front_op.zfail = Regs::StencilOp::Op::Keep_D3D;
    regs.stencil_front_op.zpass = Regs::StencilOp::Op::Keep_D3D;
    regs.stencil_front_op.func = Regs::ComparisonOp::Always_GL;
    regs.stencil_front_func_mask = 0xFFFFFFFF;
    regs.stencil_front_mask = 0xFFFFFFFF;
    regs.stencil_two_side_enable = 1;
    regs.stencil_back_op.fail = Regs::StencilOp::Op::Keep_D3D;
    regs.stencil_back_op.zfail = Regs::StencilOp::Op::Keep_D3D;
    regs.stencil_back_op.zpass = Regs::StencilOp::Op::Keep_D3D;
    regs.stencil_back_op.func = Regs::ComparisonOp::Always_GL;
    regs.stencil_back_func_mask = 0xFFFFFFFF;
    regs.stencil_back_mask = 0xFFFFFFFF;

    regs.depth_test_func = Regs::ComparisonOp::Always_GL;
    regs.gl_front_face = Regs::FrontFace::CounterClockWise;
    regs.gl_cull_face = Regs::CullFace::Back;

    // TODO(Rodrigo): Most games do not set a point size. I think this is a case of a
    // register carrying a default value. Assume it's OpenGL's default (1).
    regs.point_size = 1.0f;

    // TODO(bunnei): Some games do not initialize the color masks (e.g. one game). Assuming a
    // default of enabled fixes rendering here.
    for (auto& color_mask : regs.color_mask) {
        color_mask.R.Assign(1);
        color_mask.G.Assign(1);
        color_mask.B.Assign(1);
        color_mask.A.Assign(1);
    }

    for (auto& format : regs.vertex_attrib_format) {
        format.constant.Assign(1);
    }

    // NVN games expect these values to be enabled at boot
    regs.rasterize_enable = 1;
    regs.color_target_mrt_enable = 1;
    regs.framebuffer_srgb = 1;
    regs.line_width_aliased = 1.0f;
    regs.line_width_smooth = 1.0f;
    regs.gl_front_face = Maxwell3D::Regs::FrontFace::ClockWise;
    regs.polygon_mode_back = Maxwell3D::Regs::PolygonMode::Fill;
    regs.polygon_mode_front = Maxwell3D::Regs::PolygonMode::Fill;

    shadow_state = regs;
}

bool Maxwell3D::IsMethodExecutable(u32 method) {
    if (method >= MacroRegistersStart) {
        return true;
    }
    switch (method) {
    case MAXWELL3D_REG_INDEX(draw.end):
    case MAXWELL3D_REG_INDEX(draw.begin):
    case MAXWELL3D_REG_INDEX(vertex_buffer.first):
    case MAXWELL3D_REG_INDEX(vertex_buffer.count):
    case MAXWELL3D_REG_INDEX(index_buffer.first):
    case MAXWELL3D_REG_INDEX(index_buffer.count):
    case MAXWELL3D_REG_INDEX(draw_inline_index):
    case MAXWELL3D_REG_INDEX(index_buffer32_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer16_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer8_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer32_first):
    case MAXWELL3D_REG_INDEX(index_buffer16_first):
    case MAXWELL3D_REG_INDEX(index_buffer8_first):
    case MAXWELL3D_REG_INDEX(inline_index_2x16.even):
    case MAXWELL3D_REG_INDEX(inline_index_4x8.index0):
    case MAXWELL3D_REG_INDEX(vertex_array_instance_first):
    case MAXWELL3D_REG_INDEX(vertex_array_instance_subsequent):
    case MAXWELL3D_REG_INDEX(draw_texture.src_y0):
    case RootTables::SelectMethod:
    case RootTables::LoadMethod:
    case MAXWELL3D_REG_INDEX(wait_for_idle):
    case MAXWELL3D_REG_INDEX(shadow_ram_control):
    case MAXWELL3D_REG_INDEX(load_mme.instruction_ptr):
    case MAXWELL3D_REG_INDEX(load_mme.instruction):
    case MAXWELL3D_REG_INDEX(load_mme.start_address):
    case MAXWELL3D_REG_INDEX(falcon[4]):
    case MAXWELL3D_REG_INDEX(const_buffer.buffer):
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 1:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 2:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 3:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 4:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 5:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 6:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 7:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 8:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 9:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 10:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 11:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 12:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 13:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 14:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 15:
    case MAXWELL3D_REG_INDEX(bind_groups[0].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[1].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[2].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[3].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[4].raw_config):
    case MAXWELL3D_REG_INDEX(topology_override):
    case MAXWELL3D_REG_INDEX(clear_surface):
    case MAXWELL3D_REG_INDEX(report_semaphore.query):
    case MAXWELL3D_REG_INDEX(render_enable.mode):
    case MAXWELL3D_REG_INDEX(clear_report_value):
    case MAXWELL3D_REG_INDEX(sync_info):
    case MAXWELL3D_REG_INDEX(launch_dma):
    case MAXWELL3D_REG_INDEX(inline_data):
    case MAXWELL3D_REG_INDEX(fragment_barrier):
    case MAXWELL3D_REG_INDEX(invalidate_texture_data_cache):
    case MAXWELL3D_REG_INDEX(tiled_cache_barrier):
        return true;
    default:
        return false;
    }
}

void Maxwell3D::ProcessMacro(Core::System& system, u32 method, const u32* base_start, u32 amount, bool is_last_call) {
    if (executing_macro == 0) {
        // A macro call must begin by writing the macro method's register, not its argument.
        ASSERT((method % 2) == 0 && "Can't start macro execution by writing to the ARGS register");
        executing_macro = method;
    }

    macro_segments.emplace_back(current_dma_segment, amount);
    current_macro_dirty |= current_dirty;
    current_dirty = false;

    // Nearly every call arrives whole in one method run (title 1 makes ~1,000,000 a second):
    // copy it to the stack instead of growing the parameter vector. Still a copy: the command
    // list is often guest memory read in place, which the guest may reuse while the macro runs
    // (and the macro memo stores the parameters after it ran). Only accurate GPU mode rewrites
    // the parameters in place (RefreshParameters), so it keeps the vector.
    // DUFOLIUM_MACRO_COPY=1: always use the vector (for comparisons).
    static const bool always_copy = std::getenv("DUFOLIUM_MACRO_COPY") != nullptr;
    if (is_last_call && macro_params.empty() && amount <= 64 && !always_copy &&
        !Settings::IsGPULevelHighAt(Settings::HighGate::MacroParams)) {
        std::array<u32, 64> parameters;
        std::copy_n(base_start, amount, parameters.begin());
        ConsumeSink(system);
        CallMacroMethod(system, executing_macro, std::span<const u32>{parameters.data(), amount});
        macro_segments.clear();
        current_macro_dirty = false;
        return;
    }
    macro_params.insert(macro_params.end(), base_start, base_start + amount);

    // Call the macro when there are no more parameters in the command buffer
    if (is_last_call) {
        ConsumeSink(system);
        CallMacroMethod(system, executing_macro, macro_params);
        macro_params.clear();
        macro_segments.clear();
        current_macro_dirty = false;
    }
}

void Maxwell3D::RefreshParametersImpl() {
    if (!Settings::IsGPULevelHighAt(Settings::HighGate::MacroParams)) {
        return;
    }
    size_t current_index = 0;
    for (auto& segment : macro_segments) {
        if (segment.first == 0) {
            current_index += segment.second;
            continue;
        }
        memory_manager.ReadBlock(segment.first, &macro_params[current_index],
                                 sizeof(u32) * segment.second);
        current_index += segment.second;
    }
}

u32 Maxwell3D::GetMaxCurrentVertices() {
    u32 num_vertices = 0;
    for (size_t index = 0; index < Regs::NumVertexArrays; ++index) {
        const auto& array = regs.vertex_streams[index];
        if (array.enable == 0) {
            continue;
        }
        const auto& attribute = regs.vertex_attrib_format[index];
        if (attribute.constant) {
            num_vertices = (std::max)(num_vertices, 1U);
            continue;
        }
        const auto& limit = regs.vertex_stream_limits[index];
        const GPUVAddr gpu_addr_begin = array.Address();
        const GPUVAddr gpu_addr_end = limit.Address() + 1;
        const u64 stream_size = GetNativeMacroEngine().native_turing
                                    ? regs.NativeVertexStreamSize(index)
                                    : gpu_addr_end - gpu_addr_begin;
        const u32 address_size = static_cast<u32>((std::min<u64>)(stream_size, (std::numeric_limits<u32>::max)()));
        num_vertices = (std::max)(
            num_vertices, address_size / (std::max)(attribute.SizeInBytes(), array.stride.Value()));
        break;
    }
    return num_vertices;
}

size_t Maxwell3D::EstimateIndexBufferSize() {
    GPUVAddr start_address = regs.index_buffer.StartAddress();
    GPUVAddr end_address = regs.index_buffer.EndAddress();
    auto const byte_size = regs.index_buffer.FormatSizeInBytes();
    auto const max_size = 1ull << (byte_size * CHAR_BIT);
    auto const upper_cap = GetMaxCurrentVertices() * 4 * byte_size;
    auto const lower_cap = std::min<size_t>(size_t(end_address - start_address), upper_cap);
    return std::min<size_t>(memory_manager.GetMemoryLayoutSize(start_address, byte_size * max_size) / byte_size, lower_cap);
}

u32 Maxwell3D::ProcessShadowRam(u32 method, u32 argument) {
    // Keep track of the register value in shadow_state when requested.
    auto const c = shadow_state.shadow_ram_control;
    if (c == Regs::ShadowRamControl::Track || c == Regs::ShadowRamControl::TrackWithFilter)
        return shadow_state.reg_array[method] = argument;
    else if (c == Regs::ShadowRamControl::Replay)
        return shadow_state.reg_array[method];
    return argument;
}

void Maxwell3D::ConsumeSinkImpl(Core::System& system) {
    if (front_macros && !VideoCommon::GpuSplit::OnBackThread()) {
        ReleaseFront();
    }
    const auto control = shadow_state.shadow_ram_control;
    // Sunk methods are state writes only (not in execution_mask): skip unchanged values, as
    // CallMethod does.
    const bool skip_same = SkipSameValueWrites();
    const auto process = [&](u32 method, u32 value) {
        if (!skip_same || regs.reg_array[method] != value) {
            ProcessDirtyRegisters(method, value);
        }
    };
    if (control == Regs::ShadowRamControl::Track || control == Regs::ShadowRamControl::TrackWithFilter) {
        for (auto [method, value] : method_sink) {
            shadow_state.reg_array[method] = value;
            process(method, value);
        }
    } else if (control == Regs::ShadowRamControl::Replay) {
        for (auto [method, value] : method_sink)
            process(method, shadow_state.reg_array[method]);
    } else {
        for (auto [method, value] : method_sink)
            process(method, value);
    }
    method_sink.clear();
}

namespace {
/// DUFOLIUM_SAME_WRITE_STATS=1 (log only): plain register writes of the value the register
/// already holds that still raise a dirty flag that was clear, by flag, every 10 s. Each such
/// flag makes the next draw redo that state's update for nothing.
struct SameWriteStats {
    u64 writes{};
    u64 same{};
    u64 same_raising{};
    std::array<u64, 256> raised_by_flag{};
    std::chrono::steady_clock::time_point next_log{};
};
bool SameWriteStatsOn() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_SAME_WRITE_STATS");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}
} // Anonymous namespace

void Maxwell3D::ProcessDirtyRegisters(u32 method, u32 argument) {
    if (SameWriteStatsOn()) [[unlikely]] {
        static SameWriteStats stats;
        ++stats.writes;
        if (regs.reg_array[method] == argument) {
            ++stats.same;
            bool raising = false;
            for (auto const& table : dirty.tables) {
                const u8 flag = table[method];
                if (flag != 0 && !dirty.flags[flag]) {
                    raising = true;
                    ++stats.raised_by_flag[flag];
                }
            }
            stats.same_raising += raising ? 1 : 0;
        }
        if ((stats.writes & 0xffff) == 0) {
            const auto now = std::chrono::steady_clock::now();
            if (stats.next_log == std::chrono::steady_clock::time_point{}) {
                stats = {};
                stats.next_log = now + std::chrono::seconds{10};
            } else if (now >= stats.next_log) {
                std::array<u32, 256> order;
                for (u32 i = 0; i < order.size(); ++i) {
                    order[i] = i;
                }
                std::partial_sort(order.begin(), order.begin() + 8, order.end(),
                                  [&](u32 a, u32 b) {
                                      return stats.raised_by_flag[a] > stats.raised_by_flag[b];
                                  });
                std::string top;
                for (size_t i = 0; i < 8 && stats.raised_by_flag[order[i]] != 0; ++i) {
                    top += fmt::format("{}flag {} x{}", top.empty() ? "" : ", ", order[i],
                                       stats.raised_by_flag[order[i]]);
                }
                LOG_INFO(HW_GPU,
                         "Register writes in 10 s (DUFOLIUM_SAME_WRITE_STATS): {}, {} with the "
                         "value held, {} of those raising a clear dirty flag ({})",
                         stats.writes, stats.same, stats.same_raising, top);
                stats = {};
                stats.next_log = now + std::chrono::seconds{10};
            }
        }
    }
    // The instances after the first are drawn together once their loop ends, and they must see
    // the state they were begun with: NVN's draw macros reset the base instance (and its copy in
    // c[0][0x644]) right after the loop, before the macro returns.
    if (draw_manager.HasDeferredDraw() && !DrawManager::IsInstanceLoopMethod(method)) [[unlikely]] {
        draw_manager.DrawDeferred(*this, true);
    }
    if (VideoCommon::Nx2FastDraw::Enabled() && regs.reg_array[method] != argument &&
        !(Common::HotSwitch::On(Common::HotSwitch::Id::FastDrawParamTable)
              ? IsFastDrawParameterTable(method)
              : IsFastDrawParameter(method)) &&
        !IsFastDrawStrideWrite(method, regs.reg_array[method], argument) &&
        !IsFastDrawAttribWrite(method, regs.reg_array[method], argument)) {
        VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::Register, method);
    }
    regs.reg_array[method] = argument;
    for (auto const& table : dirty.tables)
        dirty.flags[table[method]] = true;
}

bool Maxwell3D::IsFastDrawParameterTable(u32 method) {
    namespace FastDraw = VideoCommon::Nx2FastDraw;
    // DUFOLIUM_PERF_FAST_DRAW_PARAM_TABLE (hot, cpu): IsFastDrawParameter is a pure function of
    // the method once its switches are read (they are read once), apart from four kept-reuse
    // counters. Each method's answer, and which counter it bumps, is recorded once; the counters
    // are put back after recording.
    enum : u8 { No, Yes, Queries, VertexBase, RegCount, MmeAddress };
    static const std::array<u8, Regs::NUM_REGS> table = [] {
        const u64 queries = FastDraw::g_queries_kept;
        const u64 vertex_base = FastDraw::g_vertex_base_kept;
        const u64 reg_count = FastDraw::g_regcount_kept;
        const u64 mme_address = FastDraw::g_mme_address_kept;
        std::array<u8, Regs::NUM_REGS> result{};
        for (u32 index = 0; index < Regs::NUM_REGS; ++index) {
            const u64 q = FastDraw::g_queries_kept;
            const u64 v = FastDraw::g_vertex_base_kept;
            const u64 r = FastDraw::g_regcount_kept;
            const u64 m = FastDraw::g_mme_address_kept;
            if (!IsFastDrawParameter(index)) {
                result[index] = No;
            } else if (FastDraw::g_queries_kept != q) {
                result[index] = Queries;
            } else if (FastDraw::g_vertex_base_kept != v) {
                result[index] = VertexBase;
            } else if (FastDraw::g_regcount_kept != r) {
                result[index] = RegCount;
            } else if (FastDraw::g_mme_address_kept != m) {
                result[index] = MmeAddress;
            } else {
                result[index] = Yes;
            }
        }
        FastDraw::g_queries_kept = queries;
        FastDraw::g_vertex_base_kept = vertex_base;
        FastDraw::g_regcount_kept = reg_count;
        FastDraw::g_mme_address_kept = mme_address;
        return result;
    }();
    if (method >= Regs::NUM_REGS) [[unlikely]] {
        return IsFastDrawParameter(method);
    }
    Common::HotSwitch::Used(Common::HotSwitch::Id::FastDrawParamTable);
    switch (table[method]) {
    case No:
        return false;
    case Queries:
        ++FastDraw::g_queries_kept;
        // Counted here, not in IsFastDrawParameter: building the table calls that for every
        // method. Not counted with DUFOLIUM_PERF_FAST_DRAW_PARAM_TABLE=0.
        Common::SwitchUse::AddOneThread(Common::SwitchUse::Id::FastDrawQueries);
        return true;
    case VertexBase:
        ++FastDraw::g_vertex_base_kept;
        return true;
    case RegCount:
        ++FastDraw::g_regcount_kept;
        Common::SwitchUse::AddOneThread(Common::SwitchUse::Id::FastDrawRegCount);
        return true;
    case MmeAddress:
        ++FastDraw::g_mme_address_kept;
        return true;
    default:
        return true;
    }
}

bool Maxwell3D::IsFastDrawParameter(u32 method) {
    switch (method) {
    case MAXWELL3D_REG_INDEX(const_buffer.size):
    case MAXWELL3D_REG_INDEX(const_buffer.address_high):
    case MAXWELL3D_REG_INDEX(const_buffer.address_low):
    case MAXWELL3D_REG_INDEX(const_buffer.offset):
    case MAXWELL3D_REG_INDEX(global_base_vertex_index):
    case MAXWELL3D_REG_INDEX(global_base_instance_index):
    case MAXWELL3D_REG_INDEX(index_buffer.start_addr_high):
    case MAXWELL3D_REG_INDEX(index_buffer.start_addr_low):
    case MAXWELL3D_REG_INDEX(index_buffer.limit_addr_high):
    case MAXWELL3D_REG_INDEX(index_buffer.limit_addr_low):
    case MAXWELL3D_REG_INDEX(index_buffer.format):
        return true;
    case MAXWELL3D_REG_INDEX(report_semaphore.address_high):
    case MAXWELL3D_REG_INDEX(report_semaphore.address_low):
    case MAXWELL3D_REG_INDEX(report_semaphore.payload):
        // PERF-52 (with PERF-50): read only by the query method, which breaks for a payload
        // release and is kept for counter reports.
        if (VideoCommon::Nx2FastDraw::PerfQueries()) {
            ++VideoCommon::Nx2FastDraw::g_queries_kept;
            return true;
        }
        return false;
    case MAXWELL3D_REG_INDEX(vertex_id_base):
        // PERF-28: read nowhere (the base vertex comes from global_base_vertex_index).
        if (VideoCommon::Nx2FastDraw::PerfVertexBase()) {
            ++VideoCommon::Nx2FastDraw::g_vertex_base_kept;
            return true;
        }
        return false;
    case 0x154: // SET_MME_MEM_ADDRESS_A
    case 0x155: // SET_MME_MEM_ADDRESS_B
    case 0x156: // SET_MME_DATA_RAM_ADDRESS
        // PERF-28b: read only when a macro reaches MME_DMA_READ(_FIFOED) (0x157/0x158, which
        // stay breaks): no draw reads them.
        if (VideoCommon::Nx2FastDraw::PerfMmeAddress()) {
            ++VideoCommon::Nx2FastDraw::g_mme_address_kept;
            return true;
        }
        return false;
    default:
        if (VideoCommon::Nx2FastDraw::PerfRegCount()) {
            // PERF-49: read nowhere (host shaders come from the program bytes).
            constexpr u32 pipelines = MAXWELL3D_REG_INDEX(pipelines);
            constexpr u32 pipeline_words = sizeof(Regs::Pipeline) / sizeof(u32);
            constexpr u32 count_word = 3; // enable/program, offset, reservedA, register_count
            if (method >= pipelines && method < pipelines + Regs::MaxShaderProgram * pipeline_words &&
                (method - pipelines) % pipeline_words == count_word) {
                ++VideoCommon::Nx2FastDraw::g_regcount_kept;
                return true;
            }
        }
        return DrawManager::IsInstanceLoopMethod(method) || IsFastDrawDeltaMethod(method) ||
               IsFastDrawVertexBuffer(method);
    }
}

bool Maxwell3D::IsFastDrawStrideWrite(u32 method, u32 old_value, u32 new_value) {
    namespace FastDraw = VideoCommon::Nx2FastDraw;
    if (!FastDraw::PerfMore() || !FastDraw::g_dynamic_vertex_strides) {
        return false;
    }
    constexpr u32 streams = MAXWELL3D_REG_INDEX(vertex_streams);
    constexpr u32 stream_words = sizeof(Regs::VertexStream) / sizeof(u32);
    if (method < streams || method >= streams + Regs::NumVertexArrays * stream_words ||
        (method - streams) % stream_words != 0) {
        return false;
    }
    // PERF-31: only the stride (bits 0-11) changed; the enable bit and the rest are the same.
    if (((old_value ^ new_value) & ~u32{0xfff}) != 0) {
        return false;
    }
    ++FastDraw::g_strides_kept;
    Common::SwitchUse::AddOneThread(Common::SwitchUse::Id::FastDrawMore);
    return true;
}

bool Maxwell3D::IsFastDrawCounterReport(u32 query) {
    // report_semaphore.query: operation in bits 0-1 (Release 0, ReportOnly 2), report in 23-27
    // (0 is Payload, a semaphore release of the payload into guest memory).
    const u32 operation = query & 3;
    const u32 report = (query >> 23) & 0x1f;
    return (operation == 0 || operation == 2) && report != 0;
}

bool Maxwell3D::IsFastDrawAttribWrite(u32 method, u32 old_value, u32 new_value) {
    namespace FastDraw = VideoCommon::Nx2FastDraw;
    if (!FastDraw::PerfAttribs() || !FastDraw::g_dynamic_vertex_input) {
        return false;
    }
    constexpr u32 attribs = MAXWELL3D_REG_INDEX(vertex_attrib_format);
    if (method < attribs || method >= attribs + Regs::NumVertexAttributes) {
        return false;
    }
    // PERF-51: what FixedPipelineState keeps under dynamic vertex input (its attribute_types LUT).
    static constexpr std::array<u32, 8> type_class{0, 1, 1, 2, 3, 1, 1, 1};
    Regs::VertexAttribute old_attrib{};
    Regs::VertexAttribute new_attrib{};
    old_attrib.hex = old_value;
    new_attrib.hex = new_value;
    if (old_attrib.constant != new_attrib.constant ||
        type_class[static_cast<u32>(old_attrib.type.Value()) & 7] !=
            type_class[static_cast<u32>(new_attrib.type.Value()) & 7]) {
        return false;
    }
    FastDraw::g_delta.vertex_input = true;
    ++FastDraw::g_attribs_kept;
    return true;
}

bool Maxwell3D::IsFastDrawVertexBuffer(u32 method) {
    constexpr u32 streams = MAXWELL3D_REG_INDEX(vertex_streams);
    constexpr u32 stream_words = sizeof(Regs::VertexStream) / sizeof(u32);
    if (method >= streams && method < streams + Regs::NumVertexArrays * stream_words) {
        const u32 word = (method - streams) % stream_words;
        return word == 1 || word == 2; // address_high, address_low
    }
    constexpr u32 sizes = 0x600 / sizeof(u32); // SET_VERTEX_STREAM_SIZE_A/B (NativeVertexStreamSize)
    constexpr u32 limits = MAXWELL3D_REG_INDEX(vertex_stream_limits);
    constexpr u32 limit_words = sizeof(Regs::VertexStreamLimit) / sizeof(u32);
    return (method >= sizes && method < sizes + Regs::NumVertexArrays * 2) ||
           (method >= limits && method < limits + Regs::NumVertexArrays * limit_words);
}

bool Maxwell3D::IsFastDrawDeltaMethod(u32 method) {
    constexpr u32 cb_data = MAXWELL3D_REG_INDEX(const_buffer.buffer);
    if (method >= cb_data && method < cb_data + Regs::NumCBData) {
        return true;
    }
    switch (method) {
    case MAXWELL3D_REG_INDEX(bind_groups[0].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[1].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[2].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[3].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[4].raw_config):
        return true;
    default:
        return false;
    }
}

void Maxwell3D::ProcessMethodCall(u32 method, u32 argument, u32 nonshadow_argument, bool is_last_call) {
    if (!DrawManager::IsInstanceLoopMethod(method) && !IsFastDrawDeltaMethod(method)) {
        if (method == MAXWELL3D_REG_INDEX(clear_report_value) &&
            VideoCommon::Nx2FastDraw::PerfMore()) {
            // PERF-31: a counter reset changes only the query cache's counters.
            ++VideoCommon::Nx2FastDraw::g_report_resets_kept;
            Common::SwitchUse::AddOneThread(Common::SwitchUse::Id::FastDrawMore);
        } else if (method == MAXWELL3D_REG_INDEX(report_semaphore.query) &&
                   VideoCommon::Nx2FastDraw::PerfQueries() &&
                   IsFastDrawCounterReport(argument)) {
            // PERF-50: a counter or timestamp report changes only the query cache.
            ++VideoCommon::Nx2FastDraw::g_queries_kept;
            Common::SwitchUse::AddOneThread(Common::SwitchUse::Id::FastDrawQueries);
        } else if (method == MAXWELL3D_REG_INDEX(topology_override) &&
                   VideoCommon::Nx2FastDraw::PerfTopology()) {
            // Read at draw time; a different topology fails TakeReusableDraw's kind check.
            ++VideoCommon::Nx2FastDraw::g_topology_kept;
        } else if (method == MAXWELL3D_REG_INDEX(render_enable.mode) &&
                   VideoCommon::Nx2FastDraw::PerfQueries()) {
            // PERF-50: ShouldExecute and conditional rendering run for every draw.
            ++VideoCommon::Nx2FastDraw::g_render_enables_kept;
            Common::SwitchUse::AddOneThread(Common::SwitchUse::Id::FastDrawQueries);
        } else {
            VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::Method, method);
        }
    }
    if (GetNativeMacroEngine().native_turing && method == MAXWELL3D_REG_INDEX(clear_surface)) {
        LOG_DEBUG(HW_GPU, "Native GPU surface clear: value={:#x}", argument);
    }
    switch (method) {
    case RootTables::SelectMethod:
        root_tables.selected = argument & 7;
        root_tables.offset = (argument >> 8) & 0xff;
        return;
    case RootTables::LoadMethod:
        if (root_tables.offset < 256 && root_tables.offset % 4 == 0) {
            root_tables.tables[root_tables.selected][root_tables.offset / 4] = argument;
            root_tables.loaded = true;
        }
        root_tables.offset += 4;
        return;
    case MAXWELL3D_REG_INDEX(wait_for_idle):
        return rasterizer->WaitForIdle();
    case MAXWELL3D_REG_INDEX(shadow_ram_control):
        shadow_state.shadow_ram_control = static_cast<Regs::ShadowRamControl>(nonshadow_argument);
        return;
    // With macros on the split GPU thread's front (FrontWrite), the front loads and binds them.
    case MAXWELL3D_REG_INDEX(load_mme.instruction_ptr):
        if (front_macros) return;
        return GetNativeMacroEngine().ClearCode(regs.load_mme.instruction_ptr);
    case MAXWELL3D_REG_INDEX(load_mme.instruction):
        if (front_macros) return;
        return GetNativeMacroEngine().AddCode(regs.load_mme.instruction_ptr, argument);
    case MAXWELL3D_REG_INDEX(load_mme.start_address):
        if (front_macros) {
            ++regs.load_mme.start_address_ptr;
            return;
        }
        return ProcessMacroBind(argument);
    case MAXWELL3D_REG_INDEX(falcon[4]):
        return ProcessFirmwareCall4();
    case MAXWELL3D_REG_INDEX(const_buffer.buffer):
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 1:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 2:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 3:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 4:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 5:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 6:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 7:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 8:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 9:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 10:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 11:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 12:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 13:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 14:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 15:
        return ProcessCBData(argument);
    case MAXWELL3D_REG_INDEX(bind_groups[0].raw_config):
        return ProcessCBBind(0);
    case MAXWELL3D_REG_INDEX(bind_groups[1].raw_config):
        return ProcessCBBind(1);
    case MAXWELL3D_REG_INDEX(bind_groups[2].raw_config):
        return ProcessCBBind(2);
    case MAXWELL3D_REG_INDEX(bind_groups[3].raw_config):
        return ProcessCBBind(3);
    case MAXWELL3D_REG_INDEX(bind_groups[4].raw_config):
        return ProcessCBBind(4);
    case MAXWELL3D_REG_INDEX(report_semaphore.query):
        return ProcessQueryGet();
    case MAXWELL3D_REG_INDEX(render_enable.mode):
        return ProcessQueryCondition();
    case MAXWELL3D_REG_INDEX(clear_report_value):
        return ProcessCounterReset();
    case MAXWELL3D_REG_INDEX(sync_info):
        return ProcessSyncPoint();
    case MAXWELL3D_REG_INDEX(launch_dma):
        return upload_state.ProcessExec(regs.launch_dma.memory_layout.Value() == Regs::LaunchDMA::Layout::Pitch);
    case MAXWELL3D_REG_INDEX(inline_data):
        upload_state.ProcessData(argument, is_last_call);
        return;
    case MAXWELL3D_REG_INDEX(fragment_barrier):
        return rasterizer->FragmentBarrier();
    case MAXWELL3D_REG_INDEX(invalidate_texture_data_cache):
        rasterizer->InvalidateGPUCache();
        return rasterizer->WaitForIdle();
    case MAXWELL3D_REG_INDEX(tiled_cache_barrier):
        return rasterizer->TiledCacheBarrier();
    default:
        draw_manager.ProcessMethodCall(*this, method, argument);
        break;
    }
}

void Maxwell3D::CallMacroMethod(Core::System& system, u32 method, std::span<const u32> parameters) {
    // Reset the current macro.
    executing_macro = 0;

    // Lookup the macro offset
    const u32 entry =
        ((method - MacroRegistersStart) >> 1) % static_cast<u32>(GetNativeMacroPositions().size());

    // Execute the current macro.
    GetNativeMacroEngine().Execute(system, *this, GetNativeMacroPositions()[entry], parameters);
    draw_manager.DrawDeferred(*this);
}

void Maxwell3D::TraceFirstMethodWrite(u32 method, u32 argument) {
    static std::array<bool, Regs::NUM_REGS> seen{};
    if (method < seen.size() && !seen[method]) {
        seen[method] = true;
        LOG_INFO(HW_GPU, "3D method first write: {:#x} (byte {:#x}) = {:#x}", method, method * 4, argument);
    }
}

void Maxwell3D::CallMethod(Core::System& system, u32 method, u32 method_argument, bool is_last_call) {
    if (front_macros && !VideoCommon::GpuSplit::OnBackThread()) {
        ReleaseFront();
    }
    if (!fast_maxwell3d || executing_macro != 0 || method >= MacroRegistersStart ||
        method == MAXWELL3D_REG_INDEX(shadow_ram_control)) {
        return CallMethodSlow(system, method, method_argument, is_last_call);
    }
    if (perf_verify) {
        return VerifyCallMethod(system, method, method_argument, is_last_call);
    }
    CallMethodFast(method, method_argument, is_last_call);
}

namespace {

// Executable methods the draw manager does nothing for (ProcessDirtyRegisters is all they do).
bool IsStoreOnlyExecutable(u32 method) {
    switch (method) {
    case MAXWELL3D_REG_INDEX(vertex_buffer.first):
    case MAXWELL3D_REG_INDEX(vertex_buffer.count):
    case MAXWELL3D_REG_INDEX(index_buffer.first):
    case MAXWELL3D_REG_INDEX(topology_override):
        return true;
    default:
        return false;
    }
}

} // Anonymous namespace

// CallMethodSlow without the checks that cannot apply (CallMethod): no macro collects parameters,
// no write history, trace or profile, not a macro call or SET_SHADOW_RAM_CONTROL. The hot
// executable methods go straight to their handler.
void Maxwell3D::CallMethodFast(u32 method, u32 method_argument, bool is_last_call) {
    const u32 argument = ProcessShadowRam(method, method_argument);
    if (!execution_mask[method]) {
        if (!SkipSameValueWrites() || regs.reg_array[method] != argument) {
            ProcessDirtyRegisters(method, argument);
        }
        return;
    }
    ProcessDirtyRegisters(method, argument);
    constexpr u32 cb_data = MAXWELL3D_REG_INDEX(const_buffer.buffer);
    if (method - cb_data < 16) {
        return ProcessCBData(argument);
    }
    switch (method) {
    case MAXWELL3D_REG_INDEX(draw.begin):
        return draw_manager.DrawBegin(*this);
    case MAXWELL3D_REG_INDEX(draw.end):
        return draw_manager.DrawEnd(*this);
    case MAXWELL3D_REG_INDEX(vertex_buffer.first):
    case MAXWELL3D_REG_INDEX(vertex_buffer.count):
    case MAXWELL3D_REG_INDEX(index_buffer.first):
    case MAXWELL3D_REG_INDEX(topology_override):
        return;
    case MAXWELL3D_REG_INDEX(bind_groups[0].raw_config):
        return ProcessCBBind(0);
    case MAXWELL3D_REG_INDEX(bind_groups[1].raw_config):
        return ProcessCBBind(1);
    case MAXWELL3D_REG_INDEX(bind_groups[2].raw_config):
        return ProcessCBBind(2);
    case MAXWELL3D_REG_INDEX(bind_groups[3].raw_config):
        return ProcessCBBind(3);
    case MAXWELL3D_REG_INDEX(bind_groups[4].raw_config):
        return ProcessCBBind(4);
    default:
        return ProcessMethodCall(method, argument, method_argument, is_last_call);
    }
}

void Maxwell3D::VerifyCallMethod(Core::System& system, u32 method, u32 method_argument,
                                 bool is_last_call) {
    // Only register writes can run twice: handlers draw, upload and bind, and a deferred draw
    // ProcessDirtyRegisters may issue is a draw too.
    if ((execution_mask[method] && !IsStoreOnlyExecutable(method)) ||
        draw_manager.HasDeferredDraw()) {
        return CallMethodSlow(system, method, method_argument, is_last_call);
    }
    const u32 reg = regs.reg_array[method];
    const u32 shadow = shadow_state.reg_array[method];
    const DirtyState::Flags flags = dirty.flags;
    CallMethodFast(method, method_argument, is_last_call);
    const u32 fast_reg = regs.reg_array[method];
    const u32 fast_shadow = shadow_state.reg_array[method];
    const DirtyState::Flags fast_flags = dirty.flags;
    regs.reg_array[method] = reg;
    shadow_state.reg_array[method] = shadow;
    dirty.flags = flags;
    CallMethodSlow(system, method, method_argument, is_last_call);
    if (fast_reg == regs.reg_array[method] && fast_shadow == shadow_state.reg_array[method] &&
        fast_flags == dirty.flags) {
        return;
    }
    static std::atomic<u32> reports{};
    if (reports.fetch_add(1, std::memory_order_relaxed) >= 64) {
        return;
    }
    std::string flag_differences;
    const DirtyState::Flags differing = fast_flags ^ dirty.flags;
    for (size_t i = 0; i < differing.size(); ++i) {
        if (differing[i]) {
            flag_differences += fmt::format(" {}={}", i, fast_flags[i] ? 1 : 0);
        }
    }
    LOG_ERROR(HW_GPU,
              "Nx2Perf method: {:#x} = {:#x}: register {:#x} (old {:#x}), shadow {:#x} (old {:#x}), "
              "fast dirty flags differ:{}",
              method, method_argument, fast_reg, regs.reg_array[method], fast_shadow,
              shadow_state.reg_array[method], flag_differences);
}

void Maxwell3D::CallConstBufferWords(Core::System& system, const u32* methods,
                                     const u32* arguments, u32 count) {
    const u32 offset = regs.const_buffer.offset;
    const u64 bytes = u64{count} * sizeof(u32);
    const GPUVAddr address = regs.const_buffer.Address();
    // Keep per-word translation across device pages and per-word clipping at buffer limits.
    if (!fast_maxwell3d || executing_macro != 0 || address == 0 ||
        offset > regs.const_buffer.size || bytes > regs.const_buffer.size - offset ||
        bytes > Core::DEVICE_PAGESIZE - ((address + offset) & Core::DEVICE_PAGEMASK)) {
        for (u32 i = 0; i < count; ++i) {
            CallMethod(system, methods[i], arguments[i], true);
        }
        return;
    }
    std::array<u32, 64> values;
    const bool replay = shadow_state.shadow_ram_control == Regs::ShadowRamControl::Replay;
    for (u32 i = 0; i < count; ++i) {
        values[i] = replay ? shadow_state.reg_array[methods[i]] : arguments[i];
    }
    if (perf_verify) {
        for (u32 i = 0; i < count; ++i) {
            CallMethod(system, methods[i], arguments[i], true);
        }
        std::array<u32, 64> written;
        const bool mapped = memory_manager.IsFullyMappedRange(address + offset, bytes);
        if (mapped) {
            memory_manager.ReadBlockUnsafe(address + offset, written.data(), bytes);
        }
        if (regs.const_buffer.offset != offset + bytes ||
            (mapped && std::memcmp(written.data(), values.data(), bytes) != 0)) {
            static std::atomic<u32> reports{};
            if (reports.fetch_add(1, std::memory_order_relaxed) < 64) {
                LOG_ERROR(HW_GPU,
                          "Nx2Perf method: {} constant buffer words at {:#x}+{:#x}: offset {:#x}, "
                          "expected {:#x}, memory {}",
                          count, address, offset, regs.const_buffer.offset, offset + bytes,
                          mapped && std::memcmp(written.data(), values.data(), bytes) != 0
                              ? "differs"
                              : "matches");
            }
        }
        return;
    }
    // As CallMethodFast for each word: the first may issue a deferred draw, before any upload.
    for (u32 i = 0; i < count; ++i) {
        ProcessDirtyRegisters(methods[i], ProcessShadowRam(methods[i], arguments[i]));
    }
    if (VideoCommon::Nx2FastDraw::Enabled()) {
        NoteFastDrawConstantData(address + offset, address + offset + bytes, values.data());
    }
    memory_manager.WriteWordsCached(address + offset, values.data(), count);
    regs.const_buffer.offset += static_cast<u32>(bytes);
}

void Maxwell3D::CallMethodSlow(Core::System& system, u32 method, u32 method_argument, bool is_last_call) {
    // Every word of a macro register run is a parameter of the macro it started, whichever macro
    // register it writes (as on the split front, FrontCallMethod). Only a write to an ordinary
    // register before the macro has all its parameters is an error.
    if (executing_macro != 0 && method < MacroRegistersStart) {
        DumpRecentWrites(method);
    }
    if (executing_macro != 0) {
        ASSERT(method >= MacroRegistersStart);
    }
    RecordWrite(method, method_argument, 1, is_last_call ? 1 : 2);

    // Methods after 0xE00 are special, they're actually triggers for some microcode that was
    // uploaded to the GPU during initialization.
    if (method >= MacroRegistersStart) {
        ProcessMacro(system, method, &method_argument, 1, is_last_call);
        return;
    }
    if (trace_first_method_writes) [[unlikely]] {
        TraceFirstMethodWrite(method, method_argument);
    }

    ASSERT(method < Regs::NUM_REGS && "Invalid Maxwell3D register, increase the size of the Regs structure");
    if (VideoCommon::Nx2Profile::Enabled()) [[unlikely]] {
        VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::MethodWrites, 1);
        const bool same = regs.reg_array[method] == method_argument;
        if (same) {
            VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::SameValueWrites, 1);
        }
        VideoCommon::Nx2Profile::CountMethod(method, same);
    }
    if (method == MAXWELL3D_REG_INDEX(shadow_ram_control) && front_macros) [[unlikely]] {
        back_control_writes[back_control_count++ % back_control_writes.size()] = {
            method_argument, static_cast<u32>(shadow_state.shadow_ram_control), is_last_call ? 1U : 0U};
    }
    const u32 argument = ProcessShadowRam(method, method_argument);
    // A state register written with the value it holds changes nothing: no dirty flags (they
    // would make the next draw re-check that state), no method processing. Title 1 makes ~6
    // million 3D register writes a second, ~60% of them same-value, most from macro replays.
    // Methods with side effects (execution_mask: draws, clears, constant buffer data and
    // binds, semaphores, ...) always run. DUFOLIUM_SKIP_SAME=0 turns it off.
    if (!execution_mask[method]) {
        // ProcessMethodCall (and the draw manager behind it) acts only on executable methods.
        if (!SkipSameValueWrites() || regs.reg_array[method] != argument) {
            ProcessDirtyRegisters(method, argument);
        }
        return;
    }
    ProcessDirtyRegisters(method, argument);
    ProcessMethodCall(method, argument, method_argument, is_last_call);
}

void Maxwell3D::DumpRecentWrites(u32 method) {
    static u32 dumps{};
    if (dumps++ >= 4) {
        return;
    }
    LOG_ERROR(HW_GPU, "Write to {:#x} while macro {:#x} collects parameters ({} so far); last writes:",
              method, executing_macro, macro_params.size());
    if (!record_write_history) {
        LOG_ERROR(HW_GPU, "Register write history disabled; DUFOLIUM_3D_HISTORY=1 enables it");
        return;
    }
    for (size_t i = 0; i < recent_writes.size(); ++i) {
        const auto& w = recent_writes[(recent_write_index + i) % recent_writes.size()];
        if (w.amount != 0) {
            LOG_ERROR(HW_GPU, "  method {:#x} arg {:#x} amount {} pending {}", w.method, w.argument,
                      w.amount, w.pending);
        }
    }
}

void Maxwell3D::CallMultiMethod(Core::System& system, u32 method, const u32* base_start, u32 amount, u32 methods_pending) {
    if (front_macros && !VideoCommon::GpuSplit::OnBackThread()) {
        ReleaseFront();
    }
    RecordWrite(method, amount ? base_start[0] : 0, amount, methods_pending);
    // Methods after 0xE00 are special, they're actually triggers for some microcode that was
    // uploaded to the GPU during initialization.
    if (method >= MacroRegistersStart) {
        ProcessMacro(system, method, base_start, amount, amount == methods_pending);
        return;
    }
    // As in ProcessDirtyRegisters: the paths below write without it.
    if (draw_manager.HasDeferredDraw() && !DrawManager::IsInstanceLoopMethod(method)) [[unlikely]] {
        draw_manager.DrawDeferred(*this, true);
    }
    switch (method) {
    case MAXWELL3D_REG_INDEX(const_buffer.buffer):
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 1:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 2:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 3:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 4:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 5:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 6:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 7:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 8:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 9:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 10:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 11:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 12:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 13:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 14:
    case MAXWELL3D_REG_INDEX(const_buffer.buffer) + 15:
        ProcessCBMultiData(base_start, amount);
        break;
    case MAXWELL3D_REG_INDEX(inline_data): {
        ASSERT(methods_pending == amount);
        VideoCommon::Nx2FastDraw::Break(VideoCommon::Nx2FastDraw::Reason::InlineData);
        upload_state.ProcessData(base_start, amount);
        return;
    }
    case MAXWELL3D_REG_INDEX(draw_inline_index):
    case MAXWELL3D_REG_INDEX(inline_index_2x16.even):
    case MAXWELL3D_REG_INDEX(inline_index_4x8.index0):
        if (shadow_state.shadow_ram_control != Regs::ShadowRamControl::Replay) {
            ProcessInlineIndexMultiData(method, base_start, amount);
            break;
        }
        [[fallthrough]];
    default:
        for (u32 i = 0; i < amount; i++) {
            CallMethod(system, method, base_start[i], methods_pending - i <= 1);
        }
        break;
    }
}

void Maxwell3D::ProcessMacroUpload(u32 data) {
    GetNativeMacroEngine().AddCode(regs.load_mme.instruction_ptr++, data);
}

void Maxwell3D::ProcessMacroBind(u32 data) {
    const auto positions = GetNativeMacroPositions();
    const u32 index = regs.load_mme.start_address_ptr++;
    if (index < positions.size()) {
        positions[index] = data;
    }
}

void Maxwell3D::ProcessFirmwareCall4() {
    LOG_DEBUG(HW_GPU, "(STUBBED) called");

    // Firmware call 4 is a blob that changes some registers depending on its parameters.
    // These registers don't affect emulation and so are stubbed by setting 0xd00 to 1.
    regs.shadow_scratch[0] = 1;
}

void Maxwell3D::StampQueryResult(Core::System& system, u64 payload, bool long_query) {
    const GPUVAddr sequence_address{regs.report_semaphore.Address()};
    if (long_query) {
        memory_manager.Write<u64>(sequence_address + sizeof(u64), system.GPU().GetTicks());
        memory_manager.Write<u64>(sequence_address, payload);
    } else {
        memory_manager.Write<u32>(sequence_address, static_cast<u32>(payload));
    }
    if (const u64 trace = VideoCommon::QueryTrace::Sample(VideoCommon::QueryTrace::Event::Write)) {
        LOG_INFO(HW_GPU,
                 "QUERY_TRACE write n={} path=stamp as={} gpu={:#x} bytes={} value={:#x}",
                 trace, memory_manager.GetID(), sequence_address, long_query ? 8 : 4,
                 long_query ? payload : static_cast<u32>(payload));
    }
}

void Maxwell3D::ProcessQueryGet() {
    VideoCommon::QueryPropertiesFlags flags{};
    if (regs.report_semaphore.query.short_query == 0) {
        flags |= VideoCommon::QueryPropertiesFlags::HasTimeout;
    }
    const GPUVAddr sequence_address{regs.report_semaphore.Address()};
    const VideoCommon::QueryType query_type =
        static_cast<VideoCommon::QueryType>(regs.report_semaphore.query.report.Value());
    const u32 payload = regs.report_semaphore.payload;
    const u32 subreport = regs.report_semaphore.query.sub_report;
    switch (regs.report_semaphore.query.operation) {
    case Regs::ReportSemaphore::Operation::Release:
        if (regs.report_semaphore.query.short_query != 0) {
            flags |= VideoCommon::QueryPropertiesFlags::IsAFence;
        }
        rasterizer->Query(sequence_address, query_type, flags, payload, subreport);
        break;
    case Regs::ReportSemaphore::Operation::Acquire:
        // TODO(Blinkhawk): Under this operation, the GPU waits for the CPU to write a value that
        // matches the current payload.
        UNIMPLEMENTED_MSG("Unimplemented query operation ACQUIRE");
        break;
    case Regs::ReportSemaphore::Operation::ReportOnly:
        rasterizer->Query(sequence_address, query_type, flags, payload, subreport);
        break;
    case Regs::ReportSemaphore::Operation::Trap:
        UNIMPLEMENTED_MSG("Unimplemented query operation TRAP");
        break;
    default:
        UNIMPLEMENTED_MSG("Unknown query operation");
        break;
    }
}

void Maxwell3D::ProcessQueryCondition() {
    if (rasterizer->AccelerateConditionalRendering()) {
        execute_on = true;
        return;
    }
    const GPUVAddr condition_address{regs.render_enable.Address()};
    Regs::ReportSemaphore::Compare cmp{};
    bool operands_read = false;
    switch (regs.render_enable_override) {
    case Regs::RenderEnable::Override::AlwaysRender:
        execute_on = true;
        break;
    case Regs::RenderEnable::Override::NeverRender:
        execute_on = false;
        break;
    case Regs::RenderEnable::Override::UseRenderEnable: {
        switch (regs.render_enable.mode) {
        case Regs::RenderEnable::Mode::True: {
            execute_on = true;
            break;
        }
        case Regs::RenderEnable::Mode::False: {
            execute_on = false;
            break;
        }
        case Regs::RenderEnable::Mode::Conditional: {
            memory_manager.ReadBlock(condition_address, &cmp, sizeof(cmp));
            operands_read = true;
            execute_on = cmp.initial_sequence != 0U && cmp.initial_mode != 0U;
            break;
        }
        case Regs::RenderEnable::Mode::IfEqual: {
            memory_manager.ReadBlock(condition_address, &cmp, sizeof(cmp));
            operands_read = true;
            execute_on = cmp.initial_sequence == cmp.current_sequence &&
                         cmp.initial_mode == cmp.current_mode;
            break;
        }
        case Regs::RenderEnable::Mode::IfNotEqual: {
            memory_manager.ReadBlock(condition_address, &cmp, sizeof(cmp));
            operands_read = true;
            execute_on = cmp.initial_sequence != cmp.current_sequence ||
                         cmp.initial_mode != cmp.current_mode;
            break;
        }
        default: {
            UNIMPLEMENTED_MSG("Uninplemented Condition Mode!");
            execute_on = true;
            break;
        }
        }
        break;
    }
    }
    if (const u64 trace =
            VideoCommon::QueryTrace::Sample(VideoCommon::QueryTrace::Event::CpuCondition)) {
        LOG_INFO(HW_GPU,
                 "CONDITION_TRACE cpu n={} as={} gpu={:#x} mode={} override={} execute={} "
                 "operands_read={} initial={:#x}/{:#x} current={:#x}/{:#x}",
                 trace, memory_manager.GetID(), condition_address,
                 static_cast<u32>(regs.render_enable.mode),
                 static_cast<u32>(regs.render_enable_override), execute_on, operands_read,
                 cmp.initial_sequence, cmp.initial_mode, cmp.current_sequence, cmp.current_mode);
    }
}

void Maxwell3D::ProcessCounterReset() {
    const auto query_type = [clear_report = regs.clear_report_value]() {
        switch (clear_report) {
        case Tegra::Engines::Maxwell3D::Regs::ClearReport::ZPassPixelCount:
            return VideoCommon::QueryType::ZPassPixelCount64;
        case Tegra::Engines::Maxwell3D::Regs::ClearReport::StreamingPrimitivesSucceeded:
            return VideoCommon::QueryType::StreamingPrimitivesSucceeded;
        case Tegra::Engines::Maxwell3D::Regs::ClearReport::PrimitivesGenerated:
            return VideoCommon::QueryType::PrimitivesGenerated;
        case Tegra::Engines::Maxwell3D::Regs::ClearReport::VtgPrimitivesOut:
            return VideoCommon::QueryType::VtgPrimitivesOut;
        default:
            LOG_DEBUG(HW_GPU, "Unimplemented counter reset={}", clear_report);
            return VideoCommon::QueryType::Payload;
        }
    }();
    rasterizer->ResetCounter(query_type);
}

void Maxwell3D::ProcessSyncPoint() {
    if (GetNativeMacroEngine().native_turing) {
        LOG_DEBUG(HW_GPU, "Native 3D syncpoint increment: id={}, raw={:#x}", regs.sync_info.sync_point.Value(), regs.reg_array[MAXWELL3D_REG_INDEX(sync_info)]);
    }
    const u32 sync_point = regs.sync_info.sync_point.Value();
    [[maybe_unused]] const u32 cache_flush = regs.sync_info.clean_l2.Value();
    rasterizer->SignalSyncPoint(sync_point);
}

void Maxwell3D::ProcessCBBind(size_t stage_index) {
    // Bind the buffer currently in CB_ADDRESS to the specified index in the desired shader
    // stage.
    const auto& bind_data = regs.bind_groups[stage_index];
    static std::array<std::array<bool, 32>, 5> seen{};
    if (!seen[stage_index][bind_data.shader_slot]) {
        seen[stage_index][bind_data.shader_slot] = true;
        LOG_INFO(HW_GPU, "Constant buffer bind: stage {} slot {} address {:#x} size {:#x}", stage_index,
                 bind_data.shader_slot.Value(), regs.const_buffer.Address(), regs.const_buffer.size);
    }
    if (bind_data.shader_slot >= Regs::MaxConstBuffers) {
        return; // slot field is 5 bits; the state array holds 18
    }
    auto& buffer = state.shader_stages[stage_index].const_buffers[bind_data.shader_slot];
    if (VideoCommon::Nx2FastDraw::Enabled() &&
        (buffer.enabled != (bind_data.valid.Value() != 0) ||
         buffer.address != regs.const_buffer.Address() || buffer.size != regs.const_buffer.size)) {
        VideoCommon::Nx2FastDraw::NoteBind(stage_index, bind_data.shader_slot);
    }
    buffer.enabled = bind_data.valid.Value() != 0;
    buffer.address = regs.const_buffer.Address();
    buffer.size = regs.const_buffer.size;

    const bool is_enabled = bind_data.valid.Value() != 0;
    if (!is_enabled) {
        rasterizer->DisableGraphicsUniformBuffer(stage_index, bind_data.shader_slot);
        return;
    }
    const GPUVAddr gpu_addr = regs.const_buffer.Address();
    const u32 size = regs.const_buffer.size;
    rasterizer->BindGraphicsUniformBuffer(stage_index, bind_data.shader_slot, gpu_addr, size);
}

void Maxwell3D::PublishFastDrawHeaders() {
    namespace FastDraw = VideoCommon::Nx2FastDraw;
    if (!FastDraw::PerfCpuHeaders()) {
        return;
    }
    // As NoteFastDrawConstantData (and TextureCache::SynchronizeDescriptors) size the tables.
    constexpr u64 HeaderSize = 0x20;
    const u64 tic_size = (u64{regs.tex_header.limit} + 1) * HeaderSize;
    const u64 tsc_size = (u64{regs.sampler_binding == Regs::SamplerBinding::ViaHeaderBinding
                                  ? regs.tex_header.limit
                                  : regs.tex_sampler.limit} +
                          1) *
                         HeaderSize;
    fast_draw_header_spans.Update(memory_manager, regs.tex_header.Address(), tic_size);
    fast_draw_sampler_spans.Update(memory_manager, regs.tex_sampler.Address(), tsc_size);
    if (fast_draw_header_spans.Generation() == published_header_generation &&
        fast_draw_sampler_spans.Generation() == published_sampler_generation) {
        return;
    }
    published_header_generation = fast_draw_header_spans.Generation();
    published_sampler_generation = fast_draw_sampler_spans.Generation();
    FastDraw::g_header_watch.Publish(fast_draw_header_spans.Spans(),
                                     fast_draw_sampler_spans.Spans());
}

void Maxwell3D::NoteFastDrawConstantData(GPUVAddr begin, GPUVAddr end, const void* data) {
    namespace FastDraw = VideoCommon::Nx2FastDraw;
    // Texture and sampler headers are read when image views are resolved, which delta draws skip.
    constexpr u64 HeaderSize = 0x20;
    const GPUVAddr tic = regs.tex_header.Address();
    const u64 tic_size = (u64{regs.tex_header.limit} + 1) * HeaderSize;
    // As TextureCache::SynchronizeDescriptors sizes the sampler table.
    const GPUVAddr tsc = regs.tex_sampler.Address();
    const u64 tsc_size = (u64{regs.sampler_binding == Regs::SamplerBinding::ViaHeaderBinding
                                  ? regs.tex_header.limit
                                  : regs.tex_sampler.limit} +
                          1) *
                         HeaderSize;
    if ((begin < tic + tic_size && tic < end) || (begin < tsc + tsc_size && tsc < end)) {
        FastDraw::Break(FastDraw::Reason::TextureHeaders);
        return;
    }
    // DUFOLIUM_CBUF_EQUAL_SKIP: data memory already holds (texture handles written again with the
    // values they have) changes nothing the next delta draw keeps. Header tables still break.
    bool equal = false;
    if (data != nullptr && FastDraw::CbufEqualSkip()) {
        equal = memory_manager.ConstantDataUnchanged(begin, data, end - begin);
        FastDraw::CountCbufEqual(equal);
    }
    if (!equal) {
        FastDraw::NoteConstantData(begin, end);
    }
    // The same device memory can be mapped at other GPU addresses: compare where it lands.
    fast_draw_header_spans.Update(memory_manager, tic, tic_size);
    fast_draw_sampler_spans.Update(memory_manager, tsc, tsc_size);
    constexpr u64 PageSize = 0x1000; // the smallest GPU page
    for (GPUVAddr page = begin; page < end;) {
        const GPUVAddr page_end = (std::min)(end, (page & ~(PageSize - 1)) + PageSize);
        if (const std::optional<DAddr> device = memory_manager.GpuToCpuAddress(page)) {
            const DAddr device_end = *device + (page_end - page);
            if (fast_draw_header_spans.Intersects(*device, device_end) ||
                fast_draw_sampler_spans.Intersects(*device, device_end)) {
                FastDraw::Break(FastDraw::Reason::TextureHeaders);
                return;
            }
            if (!equal) {
                FastDraw::NoteDeviceData(*device, device_end);
            }
        }
        page = page_end;
    }
}

void Maxwell3D::ProcessCBMultiData(const u32* start_base, u32 amount) {
    // Write the input value to the current const buffer at the current position.
    const GPUVAddr buffer_address = regs.const_buffer.Address();
    ASSERT(buffer_address != 0);

    // Don't allow writing past the end of the buffer.
    const size_t copy_size = amount * sizeof(u32);
    const size_t room = regs.const_buffer.offset < regs.const_buffer.size
                            ? regs.const_buffer.size - regs.const_buffer.offset
                            : 0;
    const size_t write_size = std::min(copy_size, room / sizeof(u32) * sizeof(u32));
    if (write_size != 0) {
        const GPUVAddr address{buffer_address + regs.const_buffer.offset};
        if (VideoCommon::Nx2FastDraw::Enabled()) {
            NoteFastDrawConstantData(address, address + write_size, start_base);
        }
        memory_manager.WriteBlockCached(address, start_base, write_size);
    }
    if (write_size != copy_size) {
        static std::atomic<bool> warned{};
        if (!warned.exchange(true, std::memory_order_relaxed)) {
            LOG_ERROR(HW_GPU,
                      "Dropping constant buffer words past the end: offset={:#x}, size={:#x}, "
                      "bytes={:#x}, written={:#x}",
                      regs.const_buffer.offset, regs.const_buffer.size, copy_size, write_size);
        }
    }

    // Increment the current buffer position.
    regs.const_buffer.offset += static_cast<u32>(copy_size);
}

void Maxwell3D::ProcessCBData(u32 value) {
    ProcessCBMultiData(&value, 1);
}

void Maxwell3D::ProcessInlineIndexMultiData(u32 method, const u32* start_base, u32 amount) {
    if (amount == 0) {
        return;
    }
    const u32 argument = ProcessShadowRam(method, start_base[amount - 1]);
    ProcessDirtyRegisters(method, argument);
    draw_manager.SetInlineIndexBuffer(*this, method, start_base, amount);
}

Texture::TICEntry Maxwell3D::GetTICEntry(u32 tic_index) const {
    const GPUVAddr tic_address_gpu{regs.tex_header.Address() +
                                   tic_index * sizeof(Texture::TICEntry)};
    Texture::TICEntry tic_entry;
    memory_manager.ReadBlockUnsafe(tic_address_gpu, &tic_entry, sizeof(Texture::TICEntry));
    return tic_entry;
}

Texture::TSCEntry Maxwell3D::GetTSCEntry(u32 tsc_index) const {
    const GPUVAddr tsc_address_gpu{regs.tex_sampler.Address() +
                                   tsc_index * sizeof(Texture::TSCEntry)};
    Texture::TSCEntry tsc_entry;
    memory_manager.ReadBlockUnsafe(tsc_address_gpu, &tsc_entry, sizeof(Texture::TSCEntry));
    return tsc_entry;
}

u32 Maxwell3D::GetRegisterValue(u32 method) const {
    ASSERT(method < Regs::NUM_REGS && "Invalid Maxwell3D register");
    return regs.reg_array[method];
}

void Maxwell3D::SetHLEReplacementAttributeType(u32 bank, u32 offset,
                                               HLEReplacementAttributeType name) {
    const u64 key = (static_cast<u64>(bank) << 32) | offset;
    replace_table.emplace(key, name);
}

// Split GPU thread with macros on its front half (gpu_split.h, DUFOLIUM_SPLIT=2). The front keeps
// what macros read: the registers as the back thread will hold them when it reaches the same
// point of the method stream. That is every write the front sends, with the shadow RAM applied,
// plus the few changes the back makes on its own (constant buffer offset, shadow_scratch[0] on
// falcon[4], the macro bind pointer); the front loads and binds the macro code itself. Macros
// that read memory run on the back instead (FrontRunOnBack), and the registers they can write
// are the back's until the front writes them or reads them back (FrontRegister).
struct Maxwell3D::FrontHleMacro {
    bool known{};
    bool batch{}; ///< Batches its constant buffer select, data and bind writes (PERF-32)
    bool draw{};  ///< A draw macro whose tail can be held (PERF-32)
};

struct Maxwell3D::FrontState {
    std::array<ControlWrite, 16> control_writes{};
    u32 control_count{};
    std::array<u32, Regs::NUM_REGS> regs{};
    std::array<u32, Regs::NUM_REGS> shadow{};
    Regs::ShadowRamControl control{};
    u32 executing_macro{};
    std::vector<u32> parameters;
    u64 calls{};
    /// A method the draw manager handles was sent since the back last ran DrawDeferred: only
    /// then can it have a deferred instanced draw to issue at the end of a macro.
    bool draw_pending{true};
    /// The back holds state writes in its method sink, which its next executable method consumes
    /// (issuing a deferred draw a changed one ends). Front() consumes it before copying the state.
    bool sink_pending{};
    u32 split_start{}; ///< GpuSplit::Starts() when this copy was made
    bool skip_same{}; ///< SkipSameValueWrites() && FrontSkipSame(), read once
    /// Macro DMA read snapshots (FrontDmaRead): device pages a drained read flushed whole, and the
    /// split position right after. Cleared past 8192 pages.
    std::unordered_map<u64, u64> dma_snapshots;
    /// The back's draw manager is in an instance loop (DrawMode::Instance): draw.end does nothing.
    bool instance_loop{};

    /// Registers a macro the back ran may have written (FrontRunOnBack), and their shadow RAM
    /// entries: the ring position after the last such macro, 0 once the front knows the value.
    std::array<u64, Regs::NUM_REGS> back_regs{};
    std::array<u64, Regs::NUM_REGS> back_shadow{};
    std::bitset<Regs::NUM_REGS> back_owned; ///< back_regs or back_shadow set
    struct BackMacro {
        u32 start{};
        bool back{};                           ///< Runs on the back (else on the front)
        std::vector<u32> writes;               ///< The registers its code can write
        std::bitset<Regs::NUM_REGS> write_set; ///< The same, for the back's check
        std::atomic<bool> escaped{};           ///< The back saw it write another register
    };
    /// By start in the macro code of back_generation, once called.
    std::vector<std::unique_ptr<BackMacro>> back_macros;
    u64 back_generation{~u64{0}};
    std::vector<u32> back_demoted; ///< Starts of macros that wrote outside their write set
    /// The back's macro engine, its code a copy of the front's (when back_code_copied).
    std::unique_ptr<MacroEngine> back_engine;
    bool back_code_copied{};
    u64 back_last{};                 ///< The position after the last macro sent to the back
    std::atomic<u32> back_escapes{}; ///< Back macros that wrote outside their write set
    u32 back_escapes_seen{};

    // PERF-32 (nx2_mme_hle.h).
    Core::System* system{};
    std::vector<FrontHleMacro> hle_macros; ///< By start in the macro code of hle_generation
    u64 hle_generation{~u64{0}};
    u32 hle_calls{};
    bool hle_batching{};          ///< The running macro's batchable writes go to hle_batch
    std::vector<u32> hle_batch;   ///< Method, argument pairs not sent yet
    std::vector<u32> hle_sending; ///< hle_batch while it is sent
    bool hle_batch_note{};        ///< The back may write guest memory running the batch
    std::vector<std::pair<u32, u32>> hle_collect; ///< A draw macro's writes, before they're sent
    std::vector<u32> hle_items;   ///< Verify: what the back checks
    /// A draw macro's tail (its writes after its last draw.end) the front holds (or, in verify,
    /// tracks): what later macro writes replaced of it since.
    struct HeldTail {
        bool active{};
        bool sent{}; ///< Verify: sent as usual, only tracked
        u32 reg_count{};
        std::array<u32, 4> reg_methods{};
        std::array<u32, 4> reg_values{};
        u32 regs_covered{}; ///< By index in reg_methods
        bool has_offset{};
        u32 offset_value{}; ///< The const_buffer.offset it wrote; its data words follow it
        bool offset_covered{};
        u32 words{};
        std::array<u32, 8> word_methods{};
        std::array<u32, 8> word_values{};
        u32 words_covered{};                ///< Words a later write put new data in
        std::array<u32, 8> cover_values{};  ///< That data
        u32 data_regs_covered{};            ///< cb_data registers written again (bit per index)
        GPUVAddr address{};                 ///< Of the first word
        DAddr device{};
        u32 tail_writes{};
    } held;
};

namespace {

// Notes the guest memory the back writes for a report or an inline upload sent from the front,
// for its macro DMA read snapshots (FrontDmaRead). `value` is the method's argument.
void NoteFrontMemoryWrite(VideoCommon::GpuSplit& split, MemoryManager& memory,
                          const std::array<u32, Maxwell3D::Regs::NUM_REGS>& regs, u32 method,
                          u32 value) {
    if (method == MAXWELL3D_REG_INDEX(report_semaphore.query)) {
        constexpr u32 base = MAXWELL3D_REG_INDEX(report_semaphore);
        const GPUVAddr address = (GPUVAddr{regs[base]} << 32) | regs[base + 1];
        if (const auto device = memory.GpuToCpuAddress(address)) {
            split.NoteMemoryWrite(*device, 16);
        }
        return;
    }
    if (method != MAXWELL3D_REG_INDEX(launch_dma)) {
        return;
    }
    constexpr u32 base = MAXWELL3D_REG_INDEX(upload);
    const u64 line_length = regs[base];
    const u64 lines = (std::max)(regs[base + 1], 1U);
    const u64 pitch = (std::max<u64>)(regs[base + 4], line_length);
    const GPUVAddr address = (GPUVAddr{regs[base + 2]} << 32) | regs[base + 3];
    const u64 size = pitch * (lines - 1) + line_length;
    const auto device = memory.GpuToCpuAddress(address);
    // LAUNCH_DMA: bit 0 pitch (linear) layout; completion 2 also releases a semaphore.
    const bool linear = (value & 1) != 0;
    if (!linear || ((value >> 4) & 3) == 2 || !device || size == 0 || size > (u64{64} << 20) ||
        memory.GpuToCpuAddress(address + size - 1) != *device + size - 1) {
        split.NoteUnrangedWriter();
        return;
    }
    split.NoteMemoryWrite(*device, size);
}

// DUFOLIUM_SPLIT_VERIFY=1: every 4096 front macro calls, wait for the back and compare the
// front's registers with the back's (logs and resynchronizes differences).
bool FrontVerifyEnabled() {
    static const bool verify = std::getenv("DUFOLIUM_SPLIT_VERIFY") != nullptr;
    return verify;
}

/// A macro DMA read of `words` at `source`: whether the caches held them (`drained`), and else
/// whether it waited for queued writers and what it read before the drain (`undrained`).
void CheckDmaRead(u32 macro, GPUVAddr source, bool drained, bool waited,
                  std::span<const u32> undrained, std::span<const u32> words) {
    static u64 reads{};
    static u64 undrained_reads{};
    static u64 waits{};
    static u64 differences{};
    static u64 total_differences{};
    static std::chrono::steady_clock::time_point last_report{};
    ++reads;
    if (!drained) {
        ++undrained_reads;
        waits += waited ? 1 : 0;
        if (!std::ranges::equal(undrained, words)) {
            ++differences;
            if (++total_differences <= 16) {
                const size_t shown = std::min<size_t>(words.size(), 8);
                LOG_WARNING(HW_GPU,
                            "Macro DMA read check: macro {:#x} read {} words at {:#x} as {:08x} "
                            "without draining the split, as {:08x} after it",
                            macro, words.size(), source, fmt::join(undrained.first(shown), ","),
                            fmt::join(words.first(shown), ","));
            }
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (last_report == std::chrono::steady_clock::time_point{}) {
        last_report = now;
        return;
    }
    const double seconds = std::chrono::duration<double>(now - last_report).count();
    if (seconds < 10.0) {
        return;
    }
    last_report = now;
    LOG_INFO(HW_GPU,
             "Macro DMA read checks (DUFOLIUM_DMA_READ_VERIFY) in {:.1f} s: {} reads, {} "
             "without draining the split ({} waited for queued writers), {} of those with other "
             "words than after a drain ({} in all)",
             seconds, reads, undrained_reads, waits, differences, total_differences);
    reads = 0;
    undrained_reads = 0;
    waits = 0;
    differences = 0;
}

// Executable methods ProcessMethodCall handles itself; the rest go to the draw manager.
bool FrontHandledOutsideDrawManager(u32 method) {
    constexpr u32 cb_data = MAXWELL3D_REG_INDEX(const_buffer.buffer);
    if (method >= cb_data && method < cb_data + 16) {
        return true;
    }
    switch (method) {
    case Maxwell3D::RootTables::SelectMethod:
    case Maxwell3D::RootTables::LoadMethod:
    case MAXWELL3D_REG_INDEX(wait_for_idle):
    case MAXWELL3D_REG_INDEX(shadow_ram_control):
    case MAXWELL3D_REG_INDEX(load_mme.instruction_ptr):
    case MAXWELL3D_REG_INDEX(load_mme.instruction):
    case MAXWELL3D_REG_INDEX(load_mme.start_address):
    case MAXWELL3D_REG_INDEX(falcon[4]):
    case MAXWELL3D_REG_INDEX(bind_groups[0].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[1].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[2].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[3].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[4].raw_config):
    case MAXWELL3D_REG_INDEX(report_semaphore.query):
    case MAXWELL3D_REG_INDEX(render_enable.mode):
    case MAXWELL3D_REG_INDEX(clear_report_value):
    case MAXWELL3D_REG_INDEX(sync_info):
    case MAXWELL3D_REG_INDEX(launch_dma):
    case MAXWELL3D_REG_INDEX(inline_data):
    case MAXWELL3D_REG_INDEX(fragment_barrier):
    case MAXWELL3D_REG_INDEX(invalidate_texture_data_cache):
    case MAXWELL3D_REG_INDEX(tiled_cache_barrier):
        return true;
    default:
        return false;
    }
}

// PERF-32: constant buffer select (size, address, offset), data and bind writes, which a macro's
// run of goes to the back in one entry.
bool IsHleBatchMethod(u32 method) {
    constexpr u32 const_buffer = MAXWELL3D_REG_INDEX(const_buffer);
    if (method - const_buffer < 4 + Maxwell3D::Regs::NumCBData) {
        return true;
    }
    switch (method) {
    case MAXWELL3D_REG_INDEX(bind_groups[0].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[1].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[2].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[3].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[4].raw_config):
        return true;
    default:
        return false;
    }
}

// PERF-32: the base vertex and instance registers a draw macro sets for its draw and writes back
// after it.
bool IsHleBaseMethod(u32 method) {
    switch (method) {
    case MAXWELL3D_REG_INDEX(vertex_id_base):
    case MAXWELL3D_REG_INDEX(global_base_vertex_index):
    case MAXWELL3D_REG_INDEX(global_base_instance_index):
        return true;
    default:
        return false;
    }
}

// PERF-32: what a draw macro whose tail can be held may write: the draw, its index or vertex
// range, the base vertex and instance, and constant buffer data at an offset it sets.
bool IsHleDrawMacroMethod(u32 method) {
    constexpr u32 cb_data = MAXWELL3D_REG_INDEX(const_buffer.buffer);
    if (method - cb_data < Maxwell3D::Regs::NumCBData || IsHleBaseMethod(method)) {
        return true;
    }
    switch (method) {
    case MAXWELL3D_REG_INDEX(const_buffer.offset):
    case MAXWELL3D_REG_INDEX(index_buffer.first):
    case MAXWELL3D_REG_INDEX(index_buffer.count):
    case MAXWELL3D_REG_INDEX(vertex_buffer.first):
    case MAXWELL3D_REG_INDEX(vertex_buffer.count):
    case MAXWELL3D_REG_INDEX(draw.begin):
    case MAXWELL3D_REG_INDEX(draw.end):
        return true;
    default:
        return false;
    }
}

// DUFOLIUM_SPLIT_SKIP=0: send state writes that keep the register's value too.
bool FrontSkipSame() {
    static const bool skip = [] {
        const char* value = std::getenv("DUFOLIUM_SPLIT_SKIP");
        return value == nullptr || value[0] != '0';
    }();
    return skip;
}

// Whether a macro the split's back runs may write `method` (FrontRunOnBack): the front then only
// loses track of the register's value. Not the methods with effects the front tracks (macro code
// and bindings, the shadow RAM mode, draws, constant buffer data, reports, uploads, syncpoints),
// nor the registers it reads to note their memory writes, nor registers the back changes itself,
// nor MME_DMA_READ, whose words land in the front's data RAM.
bool BackWritable(const Maxwell3D& maxwell3d, u32 method) {
    constexpr u32 const_buffer = MAXWELL3D_REG_INDEX(const_buffer);
    constexpr u32 report = MAXWELL3D_REG_INDEX(report_semaphore);
    constexpr u32 upload = MAXWELL3D_REG_INDEX(upload);
    constexpr u32 upload_end = MAXWELL3D_REG_INDEX(launch_dma);
    if (method - const_buffer < 4 || method - report < 4 || method - upload < upload_end - upload) {
        return false;
    }
    switch (method) {
    case MAXWELL3D_REG_INDEX(load_mme.start_address_ptr): // Advanced by load_mme.start_address
    case MAXWELL3D_REG_INDEX(shadow_scratch):             // Set by falcon[4]
    case MAXWELL3D_REG_INDEX(logic_op.enable):            // Cleared by draws on AMD
    case 0x157:
        return false;
    case Maxwell3D::RootTables::SelectMethod:
    case Maxwell3D::RootTables::LoadMethod:
    case MAXWELL3D_REG_INDEX(wait_for_idle):
    case MAXWELL3D_REG_INDEX(bind_groups[0].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[1].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[2].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[3].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[4].raw_config):
    case MAXWELL3D_REG_INDEX(render_enable.mode):
    case MAXWELL3D_REG_INDEX(clear_report_value):
    case MAXWELL3D_REG_INDEX(fragment_barrier):
    case MAXWELL3D_REG_INDEX(invalidate_texture_data_cache):
    case MAXWELL3D_REG_INDEX(tiled_cache_barrier):
        return true; // Executable, with effects on the back only
    default:
        return method < MacroRegistersStart && !maxwell3d.execution_mask[method];
    }
}

// split.WaitUntil for a macro the back runs in the front's place (FrontRunOnBack), counted for the
// async read-back line (DUFOLIUM_GPU_PROFILE).
bool WaitForBackMacros(VideoCommon::GpuSplit& split, u64 position, VideoCommon::DrainSite site) {
    if (!VideoCommon::Nx2Profile::Enabled()) {
        return split.WaitUntil(position, site);
    }
    const u64 start = VideoCore::AsyncReadback::Now();
    const bool waited = split.WaitUntil(position, site);
    if (waited) {
        VideoCore::AsyncReadback::CountBackWait(VideoCore::AsyncReadback::Now() - start);
    }
    return waited;
}

} // Anonymous namespace

Maxwell3D::FrontState& Maxwell3D::Front(Core::System& system, VideoCommon::GpuSplit& split) {
    // Copied during an earlier start: while the split was stopped, state writes went to the
    // method sink without reaching it (they hand the front back only once consumed).
    if (front && front->split_start != split.Starts()) [[unlikely]] {
        split.Drain(VideoCommon::DrainSite::FrontStart); // The engine's state is the back's.
        ReleaseFront();
    }
    if (!front) [[unlikely]] {
        // Copy the back's state and take the macros over while it is idle (state writes it
        // still holds in its method sink first).
        split.Drain(VideoCommon::DrainSite::FrontStart);
        ConsumeSink(system);
        front = std::make_unique<FrontState>();
        std::memcpy(front->regs.data(), regs.reg_array.data(), sizeof(front->regs));
        std::memcpy(front->shadow.data(), shadow_state.reg_array.data(), sizeof(front->shadow));
        front->control = shadow_state.shadow_ram_control;
        front->skip_same = SkipSameValueWrites() && FrontSkipSame();
        front->split_start = split.Starts();
        front->executing_macro = executing_macro;
        front->parameters = std::move(macro_params);
        macro_params.clear();
        executing_macro = 0;
        front_macros = true;
    }
    return *front;
}

// With the split on, engine methods run on its back only: one here on another thread means the
// split stopped (accuracy settings changed mid-game). Hand the macros back: the front's copy
// goes stale from now on, and a restart copies the registers again (Front).
void Maxwell3D::ReleaseFront() {
    executing_macro = front->executing_macro;
    macro_params = std::move(front->parameters);
    // Entries macros the back ran may have written are the engine's already.
    for (u32 i = 0; i < Regs::NUM_REGS; ++i) {
        if (front->back_shadow[i] == 0) {
            shadow_state.reg_array[i] = front->shadow[i];
        }
    }
    shadow_state.shadow_ram_control = front->control;
    front.reset();
    front_macros = false;
    LOG_INFO(HW_GPU, "GPU thread split stopped: 3D macros back on the engine");
}

void Maxwell3D::FrontWrite(VideoCommon::GpuSplit& split, FrontState& fs, u32 method,
                           u32 argument, bool is_last_call, bool from_macro) {
    namespace Profile = VideoCommon::Nx2Profile;
    // As ProcessShadowRam does on the back. A register a macro the back ran may have written is
    // the front's again, and its write is sent even if the front's copies hold the value.
    u32 value = argument;
    bool shadow_kept = !(fs.back_owned[method] && FrontTakeOver(split, fs, method));
    if (fs.control == Regs::ShadowRamControl::Track ||
        fs.control == Regs::ShadowRamControl::TrackWithFilter) {
        shadow_kept = shadow_kept && fs.shadow[method] == argument;
        fs.shadow[method] = argument;
    } else if (fs.control == Regs::ShadowRamControl::Replay) {
        value = fs.shadow[method];
    }
    if (Profile::Enabled()) [[unlikely]] {
        Profile::Add(Profile::Counter::MethodWrites, 1);
    }
    if (method == MAXWELL3D_REG_INDEX(shadow_ram_control) && FrontVerifyEnabled()) [[unlikely]] {
        fs.control_writes[fs.control_count++ % fs.control_writes.size()] = {
            argument, static_cast<u32>(fs.control), from_macro ? 2U : 1U};
    }
    if (execution_mask[method] && FrontSkipsLoopWrite(fs, method, value, shadow_kept)) {
        if (Profile::Enabled()) [[unlikely]] {
            Profile::Add(Profile::Counter::SameValueWrites, 1);
        }
        return;
    }
    if (!execution_mask[method]) {
        // Nothing would change on the back: CallMethod and ConsumeSinkImpl skip same-value state
        // writes, and the shadow RAM (tracked by default) holds the value already.
        if (fs.regs[method] == value && shadow_kept && fs.skip_same) {
            if (Profile::Enabled()) [[unlikely]] {
                Profile::Add(Profile::Counter::SameValueWrites, 1);
            }
            return;
        }
        fs.regs[method] = value;
    } else {
        fs.regs[method] = value;
        constexpr u32 cb_data = MAXWELL3D_REG_INDEX(const_buffer.buffer);
        switch (method) {
        case MAXWELL3D_REG_INDEX(shadow_ram_control):
            // The back's mode is shadow_state.shadow_ram_control: the shadow copy of this very
            // register, which a later Replay write reads back.
            fs.control = static_cast<Regs::ShadowRamControl>(argument);
            fs.shadow[method] = argument;
            break;
        case MAXWELL3D_REG_INDEX(load_mme.instruction_ptr):
            GetNativeMacroEngine().ClearCode(fs.regs[MAXWELL3D_REG_INDEX(load_mme.instruction_ptr)]);
            break;
        case MAXWELL3D_REG_INDEX(load_mme.instruction):
            GetNativeMacroEngine().AddCode(fs.regs[MAXWELL3D_REG_INDEX(load_mme.instruction_ptr)], value);
            break;
        case MAXWELL3D_REG_INDEX(load_mme.start_address): {
            const auto positions = GetNativeMacroPositions();
            u32& pointer = fs.regs[MAXWELL3D_REG_INDEX(load_mme.start_address_ptr)];
            if (pointer < positions.size()) {
                positions[pointer] = value;
            }
            ++pointer;
            break;
        }
        case MAXWELL3D_REG_INDEX(falcon[4]):
            fs.regs[MAXWELL3D_REG_INDEX(shadow_scratch)] = 1;
            break;
        default:
            if (method >= cb_data && method < cb_data + 16) {
                fs.regs[MAXWELL3D_REG_INDEX(const_buffer.offset)] += sizeof(u32);
            } else if (!FrontHandledOutsideDrawManager(method)) {
                fs.draw_pending = true;
            }
            break;
        }
    }
    using Writes = VideoCommon::GpuSplit::Writes;
    if (VideoCommon::Nx2Profile::Enabled()) [[unlikely]] {
        NoteMacroWriteForSizing(from_macro, fs.hle_batching && IsHleBatchMethod(method),
                                method - MAXWELL3D_REG_INDEX(const_buffer.buffer) < 16);
    }
    if (from_macro && fs.hle_batching && IsHleBatchMethod(method)) {
        // PERF-32: sent with the rest of the run (FrontHleFlushBatch), which notes its writes.
        fs.hle_batch.push_back(method);
        fs.hle_batch.push_back(argument);
        fs.hle_batch_note = fs.hle_batch_note || fs.draw_pending ||
                            method - MAXWELL3D_REG_INDEX(const_buffer.buffer) < 16;
        fs.sink_pending = false; // The batch consumes the sink first, as a direct write does
        return;
    }
    if (!fs.hle_batch.empty()) {
        FrontHleFlushBatch(split, fs);
    }
    const u64 sizing_position = VideoCommon::Nx2Profile::Enabled() ? split.Position() : 0;
    if (from_macro) {
        // Direct writes consume the sink first.
        split.MacroWrite(this, method, argument, Writes::Noted);
        fs.sink_pending = false;
    } else {
        split.Method(this, method, argument, is_last_call, nullptr, Writes::Noted);
        fs.sink_pending = !execution_mask[method];
    }
    if (VideoCommon::Nx2Profile::Enabled() && !execution_mask[method]) [[unlikely]] {
        NoteStateWriteForSizing(sizing_position, split.Position());
    }
    // A write the back only keeps for later (its method sink) runs nothing there yet.
    if (from_macro || execution_mask[method]) {
        FrontNoteWrites(split, fs, method, 1);
    }
    if (method == MAXWELL3D_REG_INDEX(report_semaphore.query)) {
        FrontNoteReport(split, fs);
    }
}

void Maxwell3D::FrontNoteReport(VideoCommon::GpuSplit& split, const FrontState& fs) {
    // What ProcessQueryGet will write on the back: a payload report writes the payload, a counter
    // what the GPU counted.
    Regs::ReportSemaphore report;
    std::memcpy(&report, &fs.regs[MAXWELL3D_REG_INDEX(report_semaphore)], sizeof(report));
    const auto operation = report.query.operation.Value();
    if (operation != Regs::ReportSemaphore::Operation::Release &&
        operation != Regs::ReportSemaphore::Operation::ReportOnly) {
        return;
    }
    // The fence releases ProcessQueryGet makes (IsAFence, which the rasterizer notes when a
    // payload): a short payload report's release.
    if (VideoCommon::g_perf_engine_releases &&
        operation == Regs::ReportSemaphore::Operation::Release &&
        report.query.short_query != 0 &&
        report.query.report == Regs::ReportSemaphore::Report::Payload) {
        QueueEngineRelease(report.Address(), report.payload);
    }
    const auto device = memory_manager.GpuToCpuAddress(report.Address());
    if (!device) {
        return;
    }
    const bool payload = report.query.report == Regs::ReportSemaphore::Report::Payload;
    split.NoteSemaphoreWrite(*device, report.payload, payload);
    if (report.query.short_query == 0) {
        // 64 bits (a timestamp follows).
        split.NoteSemaphoreWrite(*device + 4, 0, payload);
    }
}

void Maxwell3D::FrontCallMethod(Core::System& system, VideoCommon::GpuSplit& split, u32 method,
                                u32 argument, bool is_last_call) {
    auto& fs = Front(system, split);
    if (method >= MacroRegistersStart) {
        if (fs.executing_macro == 0) {
            fs.executing_macro = method;
        }
        fs.parameters.push_back(argument);
        if (is_last_call) {
            FrontRunMacro(system, split, fs);
        }
        return;
    }
    if (fs.held.active) [[unlikely]] {
        // PERF-32: before this write's own bookkeeping, which the held tail comes before.
        FrontHleFlushReset(split, fs, static_cast<u32>(VideoCommon::Nx2MmeHle::Flush::Other));
    }
    FrontWrite(split, fs, method, argument, is_last_call, false);
}

void Maxwell3D::FrontCallMultiMethod(Core::System& system, VideoCommon::GpuSplit& split,
                                     u32 method, const u32* base_start, u32 amount,
                                     u32 methods_pending) {
    auto& fs = Front(system, split);
    if (method >= MacroRegistersStart) {
        if (fs.executing_macro == 0) {
            fs.executing_macro = method;
        }
        fs.parameters.insert(fs.parameters.end(), base_start, base_start + amount);
        if (amount == methods_pending) {
            FrontRunMacro(system, split, fs);
        }
        return;
    }
    if (fs.held.active) [[unlikely]] {
        // PERF-32: before this run's own bookkeeping, which the held tail comes before.
        FrontHleFlushReset(split, fs, static_cast<u32>(VideoCommon::Nx2MmeHle::Flush::Other));
    }
    // What CallMultiMethod does to the registers on the back, then one entry for all the words
    // (sent whatever the front's copies hold).
    if (fs.back_owned[method]) {
        FrontTakeOver(split, fs, method);
    }
    constexpr u32 cb_data = MAXWELL3D_REG_INDEX(const_buffer.buffer);
    const auto tracked = [&fs] {
        return fs.control == Regs::ShadowRamControl::Track ||
               fs.control == Regs::ShadowRamControl::TrackWithFilter;
    };
    if (method >= cb_data && method < cb_data + 16) {
        fs.regs[MAXWELL3D_REG_INDEX(const_buffer.offset)] += amount * sizeof(u32);
    } else if (method == MAXWELL3D_REG_INDEX(inline_data)) {
        // Upload data only.
    } else if ((method == MAXWELL3D_REG_INDEX(draw_inline_index) ||
                method == MAXWELL3D_REG_INDEX(inline_index_2x16.even) ||
                method == MAXWELL3D_REG_INDEX(inline_index_4x8.index0)) &&
               fs.control != Regs::ShadowRamControl::Replay) {
        FrontTrackInstanceLoop(fs, method, 0);
        if (amount != 0) {
            const u32 last = base_start[amount - 1];
            if (tracked()) {
                fs.shadow[method] = last;
            }
            fs.regs[method] = last;
        }
        fs.draw_pending = true;
    } else {
        // CallMethod for each word, macro uploads among them (load_mme.instruction). A word may
        // change the shadow RAM mode for the next (a run of SET_SHADOW_RAM_CONTROL writes).
        for (u32 i = 0; i < amount; ++i) {
            const u32 argument = base_start[i];
            u32 value = argument;
            if (method == MAXWELL3D_REG_INDEX(shadow_ram_control) && FrontVerifyEnabled()) [[unlikely]] {
                fs.control_writes[fs.control_count++ % fs.control_writes.size()] = {
                    argument, static_cast<u32>(fs.control), 3U};
            }
            if (tracked()) {
                fs.shadow[method] = argument;
            } else if (fs.control == Regs::ShadowRamControl::Replay) {
                value = fs.shadow[method];
            }
            fs.regs[method] = value;
            FrontTrackInstanceLoop(fs, method, value); // DrawBegin runs for every word
            if (!execution_mask[method]) {
                continue;
            }
            switch (method) {
            case MAXWELL3D_REG_INDEX(shadow_ram_control):
                fs.control = static_cast<Regs::ShadowRamControl>(argument);
                fs.shadow[method] = argument; // The same word on the back (see FrontWrite)
                break;
            case MAXWELL3D_REG_INDEX(load_mme.instruction_ptr):
                GetNativeMacroEngine().ClearCode(value);
                break;
            case MAXWELL3D_REG_INDEX(load_mme.instruction):
                GetNativeMacroEngine().AddCode(fs.regs[MAXWELL3D_REG_INDEX(load_mme.instruction_ptr)], value);
                break;
            case MAXWELL3D_REG_INDEX(load_mme.start_address): {
                const auto positions = GetNativeMacroPositions();
                u32& pointer = fs.regs[MAXWELL3D_REG_INDEX(load_mme.start_address_ptr)];
                if (pointer < positions.size()) {
                    positions[pointer] = value;
                }
                ++pointer;
                break;
            }
            case MAXWELL3D_REG_INDEX(falcon[4]):
                fs.regs[MAXWELL3D_REG_INDEX(shadow_scratch)] = 1;
                break;
            default:
                if (!FrontHandledOutsideDrawManager(method)) {
                    fs.draw_pending = true;
                }
                break;
            }
        }
    }
    split.MultiMethod(this, method, base_start, amount, methods_pending, nullptr,
                      VideoCommon::GpuSplit::Writes::Noted);
    fs.sink_pending = false; // The back consumes the sink before a run.
    FrontNoteWrites(split, fs, method, amount);
    if (method == MAXWELL3D_REG_INDEX(report_semaphore.query) && amount != 0) {
        FrontNoteReport(split, fs);
    }
    fs.sink_pending = false; // The back consumes the sink before a run.
}

void Maxwell3D::FrontRunMacro(Core::System& system, VideoCommon::GpuSplit& split,
                              FrontState& fs) {
    const u32 method = fs.executing_macro;
    fs.executing_macro = 0;
    auto& engine = GetNativeMacroEngine();
    const auto positions = GetNativeMacroPositions();
    const u32 start = positions[((method - MacroRegistersStart) >> 1) % positions.size()];
    VideoCommon::Nx2Profile::CountMethod(method, false);
    namespace Hle = VideoCommon::Nx2MmeHle;
    const int hle = Hle::Mode();
    // PERF-32: a draw macro's writes are taken first, to send all but its tail (a drawn tail
    // goes before the macro's end, FinishFrontMacro, else after it as held).
    bool hle_draw = false;
    size_t hle_tail = 0;
    if (!FrontRunOnBack(system, split, fs, engine, start)) {
        VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::Macro};
        engine.native_interpreter.active_dram = &native_data_ram;
        const auto parameter_count = fs.parameters.size();
        if (hle != 0) [[unlikely]] {
            const FrontHleMacro& hle_macro = FrontHleClass(fs, engine, start);
            fs.system = &system;
            fs.hle_batching = hle_macro.batch;
            hle_draw = hle_macro.draw;
            fs.hle_collect.clear();
        }
        bool collecting = hle_draw;
        const auto read = [&](u32 address) {
            if (fs.held.active) [[unlikely]] {
                FrontHleFlushReset(split, fs, static_cast<u32>(Hle::Flush::Read));
            }
            if (address >= Regs::NUM_REGS) {
                return 0U;
            }
            return fs.back_owned[address] ? FrontRegister(split, fs, address) : fs.regs[address];
        };
        bool read_memory = false;
        const auto emit = [&](u32 address, u32 value) {
            if (address >= MacroRegistersStart) {
                return false;
            }
            if (collecting) [[unlikely]] {
                fs.hle_collect.emplace_back(address, value);
                return true;
            }
            if (fs.held.active && FrontHleObserve(split, fs, address, value)) [[unlikely]] {
                // It can't see the held tail: its entry doesn't send the tail first.
                VideoCommon::GpuSplit::PendingBypass bypass{split};
                FrontWrite(split, fs, address, value, true, true);
                return true;
            }
            FrontWrite(split, fs, address, value, true, true);
            // MME_DMA_READ (into data RAM) and MME_DMA_READ_FIFOED (into the load FIFO).
            if (address == 0x157 || address == 0x158) {
                read_memory = true;
                FrontDmaRead(split, fs, method, address, value);
            }
            return true;
        };
        // Replay repeated calls instead of interpreting them (macro_memo.h), as the non-split
        // path does: ~96% of a 3D scene's calls repeat an earlier one exactly, and the ARM64
        // build has no macro JIT (the interpreter was ~45% of the GPU front thread on an
        // Odin 3). DUFOLIUM_MME_MEMO=0 interprets every call.
        static const bool use_memo = [] {
            const char* value = std::getenv("DUFOLIUM_MME_MEMO");
            return value == nullptr || value[0] != '0';
        }();
        bool replayed = false;
        if (use_memo) {
            engine.native_memo.Synchronize(engine.native_code_generation);
            if (std::remove_reference_t<decltype(engine.native_memo)>::Effects effects;
                engine.native_memo.Find(start, fs.parameters, native_data_ram, effects)) {
                for (size_t i = 0; i < effects.data_ram_writes.size(); i += 2) {
                    native_data_ram[effects.data_ram_writes[i]] = effects.data_ram_writes[i + 1];
                }
                for (size_t i = 0; i < effects.writes.size(); i += 2) {
                    emit(effects.writes[i], effects.writes[i + 1]);
                }
                replayed = true;
            } else {
                engine.native_writes.clear();
            }
        }
        if (!replayed) {
            const u64 code_generation = engine.native_code_generation;
            const auto result = engine.native_interpreter.Execute(
                engine.native_code, start, fs.parameters, read, [&](u32 address, u32 value) {
                    if (use_memo) {
                        engine.native_writes.emplace_back(address, value);
                    }
                    return emit(address, value);
                });
            // Remember the call if its effects depend only on its parameters and the data RAM
            // words it read (no register reads, no DMA from guest memory, same macro code).
            if (use_memo && result.success && !read_memory &&
                !engine.native_interpreter.read_registers &&
                !engine.native_interpreter.reread_data_ram &&
                code_generation == engine.native_code_generation) {
                engine.native_memo.Store(start, fs.parameters,
                                         engine.native_interpreter.data_ram_reads,
                                         engine.native_interpreter.data_ram_writes,
                                         engine.native_writes);
            }
            if (!result.success) {
                engine.native_execution_failed = true;
                hle_draw = false; // Its writes go out as they came (below), none held
                LOG_ERROR(HW_GPU,
                          "Native MME (split front) failed: start={:#x}, consumed={}/{}, error={}",
                          start, result.consumed, parameter_count, result.error);
            }
        }
        if (collecting) [[unlikely]] {
            // PERF-32: send the draw macro's writes up to its last draw.end; the rest is its tail.
            collecting = false;
            const auto& writes = fs.hle_collect;
            hle_tail = writes.size();
            if (hle_draw) {
                for (size_t i = writes.size(); i-- > 0;) {
                    if (writes[i].first == MAXWELL3D_REG_INDEX(draw.end)) {
                        hle_tail = i + 1;
                        break;
                    }
                }
            }
            for (size_t i = 0; i < hle_tail; ++i) {
                emit(writes[i].first, writes[i].second);
            }
            if (fs.held.active) {
                // Its draw.end saw the one held before already; this can't happen.
                FrontHleFlushReset(split, fs, static_cast<u32>(Hle::Flush::Executable));
            }
            const u32 skip = hle_draw ? FrontHleCapture(
                                      fs, std::span<const std::pair<u32, u32>>(writes).subspan(hle_tail))
                                : 1;
            if (skip != 0) {
                if (hle_draw) {
                    ++Hle::g_skips[skip - 1];
                }
                hle_draw = false;
            }
            // Not held, or verify (held as sent): the tail goes before the macro's end.
            if (!hle_draw || hle == 2) {
                for (size_t i = hle_tail; i < writes.size(); ++i) {
                    emit(writes[i].first, writes[i].second);
                }
            }
        }
    }
    fs.parameters.clear();
    if (!fs.hle_batch.empty()) [[unlikely]] {
        FrontHleFlushBatch(split, fs);
    }
    fs.hle_batching = false;
    if (fs.draw_pending) {
        fs.draw_pending = false;
        split.Defer([this, system_ptr = &system] { FinishFrontMacro(*system_ptr); },
                    VideoCommon::GpuSplit::FastDrawNeutral);
    }
    if (hle_draw) [[unlikely]] {
        // PERF-32: held from here (verify: tracked as if held) until a later write could see it
        // or replaced all of it (FrontHleObserve), or anything else goes to the back or waits for
        // it (FrontHleFlushHook).
        fs.held.active = true;
        fs.held.sent = hle == 2;
        ++Hle::g_holds;
        split.SetPendingFlush(&Maxwell3D::FrontHleFlushHook, this);
    }
    if (hle != 0 && (++fs.hle_calls & 4095) == 0) [[unlikely]] {
        Hle::Report();
    }
    if (FrontVerifyEnabled() && (++fs.calls & 4095) == 0) [[unlikely]] {
        FrontVerify(split, fs);
    }
}

// A macro whose code reads memory into its FIFO (MME_DMA_READ_FIFOED) and writes only registers
// BackWritable allows runs on the back, at its point of the method stream: it reads the words as
// a drained front would, and the front goes on without waiting for the work queued before it.
// The registers it can write (and, in a tracked shadow RAM mode, their entries) are the back's
// until the front writes them (FrontTakeOver) or needs them (FrontRegister). Returns whether the
// call went to the back.
bool Maxwell3D::FrontRunOnBack(Core::System& system, VideoCommon::GpuSplit& split, FrontState& fs,
                               const MacroEngine& engine, u32 start) {
    using DrainSite = VideoCommon::DrainSite;
    using BackMacro = FrontState::BackMacro;
    if (fs.parameters.size() > 0x1000) {
        return false;
    }
    // A macro the back ran wrote another register: the front's copies may be stale anywhere. It
    // runs on the front from now on, and the front takes the back's registers (FrontVerify).
    const auto take_escapes = [&] {
        fs.back_escapes_seen = fs.back_escapes.load(std::memory_order_acquire);
        for (const auto& macro : fs.back_macros) {
            if (macro && macro->back && macro->escaped.load(std::memory_order_relaxed)) {
                macro->back = false;
                fs.back_demoted.push_back(macro->start);
                LOG_ERROR(HW_GPU,
                          "Split back macro at {:#x} wrote outside the registers its code "
                          "can write; it runs on the front from now on",
                          macro->start);
            }
        }
        FrontVerify(split, fs);
    };
    if (fs.back_generation != engine.native_code_generation) {
        // The macros sent before run the code they were sent with, and check their records.
        WaitForBackMacros(split, fs.back_last, DrainSite::BackCode);
        if (fs.back_escapes.load(std::memory_order_relaxed) != fs.back_escapes_seen) {
            take_escapes();
        }
        fs.back_macros.clear();
        fs.back_macros.resize(engine.native_code.size() / 3);
        fs.back_generation = engine.native_code_generation;
        fs.back_code_copied = false;
    } else if (fs.back_escapes.load(std::memory_order_relaxed) != fs.back_escapes_seen) {
        take_escapes();
    }
    if (start >= fs.back_macros.size()) {
        return false;
    }
    auto& known = fs.back_macros[start];
    if (!known) {
        known = std::make_unique<BackMacro>();
        known->start = start;
        const auto effects = TuringMacroInterpreter::AnalyzeEffects(engine.native_code, start);
        const auto& methods = effects.methods;
        const bool fifo_read = std::ranges::binary_search(methods, 0x158U);
        if (fifo_read || std::ranges::binary_search(methods, 0x157U)) {
            std::string reason;
            if (std::ranges::find(fs.back_demoted, start) != fs.back_demoted.end()) {
                reason = "it wrote another register on the back before";
            } else if (!effects.methods_known) {
                reason = "it computes the method of a write";
            } else if (effects.data_ram) {
                reason = "it uses the data RAM";
            } else if (const auto it = std::ranges::find_if(
                           methods, [this](u32 m) { return !BackWritable(*this, m); });
                       it != methods.end()) {
                reason = fmt::format("it writes {:#x}", *it);
            }
            known->back = reason.empty() && fifo_read;
            if (known->back) {
                known->writes = methods;
                for (const u32 written : methods) {
                    known->write_set.set(written);
                }
            }
            static u32 logged{};
            if (logged < 32) {
                ++logged;
                LOG_INFO(HW_GPU, "Split macro at {:#x} reads memory and runs on the {}: {}", start,
                         known->back ? "back" : "front",
                         known->back ? fmt::format("writes {:#x}", fmt::join(methods, ","))
                                     : reason);
            }
        }
    }
    if (!known->back) {
        return false;
    }
    if (!fs.back_engine) {
        fs.back_engine = std::make_unique<MacroEngine>(true);
        fs.back_engine->native_turing = true;
    }
    MacroEngine& back = *fs.back_engine;
    if (!fs.back_code_copied) {
        // Nothing sent with the old code is left to run (waited for above).
        back.native_code = engine.native_code;
        back.native_code_generation = engine.native_code_generation;
        fs.back_code_copied = true;
    }
    split.DeferWords(
        [this, system_ptr = &system, engine_ptr = &back, macro = known.get(),
         escapes = &fs.back_escapes](std::span<const u32> parameters) {
            // As ProcessMacro calls a macro, with the back's engine.
            namespace AsyncReadback = VideoCore::AsyncReadback;
            const bool profiled = VideoCommon::Nx2Profile::Enabled();
            const u64 start = profiled ? AsyncReadback::Now() : 0;
            ConsumeSink(*system_ptr);
            engine_ptr->split_writes = &macro->write_set;
            const u64 unexpected = engine_ptr->split_unexpected_writes;
            engine_ptr->Execute(*system_ptr, *this, macro->start, parameters);
            if (engine_ptr->split_unexpected_writes != unexpected) {
                macro->escaped.store(true, std::memory_order_relaxed);
                escapes->fetch_add(1, std::memory_order_release);
            }
            if (profiled) {
                AsyncReadback::CountBackMacro(AsyncReadback::Now() - start);
                AsyncReadback::MaybeReport();
            }
        },
        fs.parameters);
    const u64 position = split.Position();
    fs.back_last = position;
    const bool tracked = fs.control == Regs::ShadowRamControl::Track ||
                         fs.control == Regs::ShadowRamControl::TrackWithFilter;
    for (const u32 written : known->writes) {
        fs.back_regs[written] = position;
        if (tracked) {
            fs.back_shadow[written] = position;
        }
        fs.back_owned[written] = true;
    }
    return true;
}

// A register as the back holds it once it ran what the front sent: the front's copy, or the
// back's once it ran the last macro there that can write it. No entry sent after that macro
// writes the register (a front write takes it over first, a later macro there would be the one
// waited for), so the back's value stays until the front writes the register again.
u32 Maxwell3D::FrontRegister(VideoCommon::GpuSplit& split, FrontState& fs, u32 method) {
    if (fs.back_regs[method] != 0) {
        WaitForBackMacros(split, fs.back_regs[method], VideoCommon::DrainSite::BackRegister);
        fs.regs[method] = regs.reg_array[method];
        fs.back_regs[method] = 0;
        fs.back_owned[method] = fs.back_shadow[method] != 0;
    }
    return fs.regs[method];
}

// Before the front writes `method`: the register, and its shadow RAM entry unless the mode
// leaves that alone, are the front's again; a replay takes the entry from the back first (as
// FrontRegister). Returns whether the back may hold another value or entry than the front's
// copies, so that the write must be sent even if it seems to change nothing.
bool Maxwell3D::FrontTakeOver(VideoCommon::GpuSplit& split, FrontState& fs, u32 method) {
    using Control = Regs::ShadowRamControl;
    const bool tracked = fs.control == Control::Track || fs.control == Control::TrackWithFilter;
    if (fs.back_shadow[method] != 0 && fs.control == Control::Replay) {
        WaitForBackMacros(split, fs.back_shadow[method], VideoCommon::DrainSite::BackRegister);
        fs.shadow[method] = shadow_state.reg_array[method];
        fs.back_shadow[method] = 0;
    }
    const bool differs = fs.back_regs[method] != 0 || (tracked && fs.back_shadow[method] != 0);
    fs.back_regs[method] = 0;
    if (tracked) {
        fs.back_shadow[method] = 0;
    }
    fs.back_owned[method] = fs.back_shadow[method] != 0;
    return differs;
}

void Maxwell3D::FrontTrackInstanceLoop(FrontState& fs, u32 method, u32 value) {
    switch (method) {
    case MAXWELL3D_REG_INDEX(draw.begin):
        // Instance id, bits 27:26: First leaves an instance loop, Subsequent enters one.
        if (((value >> 26) & 3) == 0) {
            fs.instance_loop = false;
        } else if (((value >> 26) & 3) == 1) {
            fs.instance_loop = true;
        }
        break;
    case MAXWELL3D_REG_INDEX(draw_inline_index):
    case MAXWELL3D_REG_INDEX(inline_index_2x16.even):
    case MAXWELL3D_REG_INDEX(inline_index_4x8.index0):
        fs.instance_loop = false; // DrawMode::InlineIndex: draw.end draws
        break;
    default:
        break;
    }
}

bool Maxwell3D::FrontSkipsLoopWrite(FrontState& fs, u32 method, u32 value, bool shadow_kept) {
    FrontTrackInstanceLoop(fs, method, value);
    switch (method) {
    case MAXWELL3D_REG_INDEX(draw.end):
    case MAXWELL3D_REG_INDEX(vertex_buffer.first):
    case MAXWELL3D_REG_INDEX(vertex_buffer.count):
        break;
    default:
        return false;
    }
    // Sent while state writes wait in the back's sink: it consumes them at the next executable
    // method, and a changed one ends a deferred draw that must issue before the next engine's work
    // (a compute dispatch after a dropped vertex_buffer.count would otherwise run first).
    if (!fs.skip_same || fs.sink_pending || !shadow_kept || fs.regs[method] != value) {
        return false;
    }
    // Instance loop methods flush no deferred draw, and the draw manager ignores these: DrawEnd
    // draws nothing in an instance loop, and it only reads the vertex buffer first and count
    // (index_buffer writes also mark the index buffer dirty, so they are always sent).
    return method != MAXWELL3D_REG_INDEX(draw.end) || fs.instance_loop;
}

// What the back can write to guest memory running the entry just sent, `amount` words of `method`
// (GpuSplit::Writes::Noted), for the macro DMA reads after it (FrontDmaRead). The executable
// methods (IsMethodExecutable) not named here change registers and host state only: bindings,
// barriers, counter resets, the WFI's host query copies, shadow RAM and macro code.
void Maxwell3D::FrontNoteWrites(VideoCommon::GpuSplit& split, const FrontState& fs, u32 method,
                                u32 amount) {
    constexpr u32 cb_data = MAXWELL3D_REG_INDEX(const_buffer.buffer);
    const auto address = [&fs](u32 high) {
        return (GPUVAddr{fs.regs[high]} << 32) | fs.regs[high + 1];
    };
    if (fs.draw_pending) {
        // A draw, or one an instance loop deferred to this entry (ProcessDirtyRegisters): where
        // its shaders store, and what the caches download for it, only the back knows.
        split.NoteAnyWrite();
        return;
    }
    if (method >= cb_data && method < cb_data + 16) {
        // FrontWrite and FrontCallMultiMethod advanced the offset past these words already.
        const u32 bytes = amount * static_cast<u32>(sizeof(u32));
        const u32 offset = fs.regs[MAXWELL3D_REG_INDEX(const_buffer.offset)] - bytes;
        split.NoteWrite(memory_manager,
                        address(MAXWELL3D_REG_INDEX(const_buffer.address_high)) + offset, bytes);
        return;
    }
    switch (method) {
    case MAXWELL3D_REG_INDEX(report_semaphore.query):
        // CounterReport: the value and its timestamp, now or once the host result is in.
        split.NoteWrite(memory_manager, address(MAXWELL3D_REG_INDEX(report_semaphore.address_high)),
                        16);
        break;
    case MAXWELL3D_REG_INDEX(inline_data): {
        // Upload::State::ProcessData: lines of line_length_in bytes, pitch apart.
        const auto launch =
            std::bit_cast<Regs::LaunchDMA>(fs.regs[MAXWELL3D_REG_INDEX(launch_dma)]);
        const u32 lines = fs.regs[MAXWELL3D_REG_INDEX(upload.line_count)];
        const u32 length = fs.regs[MAXWELL3D_REG_INDEX(upload.line_length_in)];
        if (launch.memory_layout != Regs::LaunchDMA::Layout::Pitch) {
            split.NoteAnyWrite(); // Swizzled into the destination surface
        } else if (lines != 0 && length != 0) {
            split.NoteWrite(memory_manager, address(MAXWELL3D_REG_INDEX(upload.dest.address_high)),
                            u64{fs.regs[MAXWELL3D_REG_INDEX(upload.dest.pitch)]} * (lines - 1) +
                                length);
        }
        break;
    }
    case MAXWELL3D_REG_INDEX(render_enable.mode): {
        // A condition read from memory (ProcessQueryCondition) flushes every cache over it.
        const auto mode =
            static_cast<Regs::RenderEnable::Mode>(fs.regs[MAXWELL3D_REG_INDEX(render_enable.mode)]);
        if (static_cast<Regs::RenderEnable::Override>(
                fs.regs[MAXWELL3D_REG_INDEX(render_enable_override)]) ==
                Regs::RenderEnable::Override::UseRenderEnable &&
            (mode == Regs::RenderEnable::Mode::Conditional ||
             mode == Regs::RenderEnable::Mode::IfEqual ||
             mode == Regs::RenderEnable::Mode::IfNotEqual)) {
            split.NoteAnyWrite();
        }
        break;
    }
    case MAXWELL3D_REG_INDEX(sync_info):
        // A syncpoint increment: macros read syncpoints through memory too (MemoryManager::Read).
        split.NoteAnyWrite();
        break;
    default:
        break;
    }
}

void Maxwell3D::FrontDmaRead(VideoCommon::GpuSplit& split, FrontState& fs, u32 macro,
                             u32 method, u32 count) {
    const GPUVAddr source = (GPUVAddr{fs.regs[0x154] & 0x1ffffff} << 32) | fs.regs[0x155];
    const u32 ram = fs.regs[0x156];
    const u32 words = std::min<u32>(count, 0x1000);
    const size_t read_bytes = size_t{words} * sizeof(u32);
    std::vector<u32> diag_before;
    if (Tegra::Nx2CmdPageDiag::g_enabled) {
        diag_before.resize(words);
        memory_manager.ReadBlockUnsafe(source, diag_before.data(), read_bytes);
    }
    VideoCommon::Nx2Profile::CountDmaRead(macro);
    if (VideoCommon::Nx2Profile::BackSplitMeter()) [[unlikely]] {
        VideoCommon::Nx2Profile::g_split_mme_reads.fetch_add(1, std::memory_order_relaxed);
    }
    if (VideoCommon::Nx2Profile::Enabled()) {
        VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::DmaReadBytes, read_bytes);
    }
    // Drains the split, and has the back write out what its caches hold of the words: data the
    // GPU wrote (indirect draw arguments from a culling dispatch), reports the query cache holds
    // until their fence or host result (else the read returns stale occlusion counts).
    const auto write_out = [&] {
        split.Drain(VideoCommon::DrainSite::MacroDmaRead);
        if (VideoCommon::QueryDma::TraceEnabled()) {
            split.Run(
                [this, macro, method, source, read_bytes] {
                    if (VideoCommon::QueryDma::HasPendingQueries(memory_manager, *rasterizer,
                                                                 source, read_bytes)) {
                        VideoCommon::QueryDma::Trace(memory_manager, *rasterizer, macro, method,
                                                     source, read_bytes);
                    }
                },
                VideoCommon::DrainSite::MacroDmaFlush);
        }
        if (memory_manager.IsMemoryDirty(source, read_bytes, VideoCommon::CacheType::BufferCache)) {
            split.Run(
                [memory = &memory_manager, source, read_bytes] {
                    memory->FlushRegion(source, read_bytes, VideoCommon::CacheType::BufferCache);
                },
                VideoCommon::DrainSite::MacroDmaFlush);
        }
        split.Run(
            [this, source, read_bytes] {
                VideoCommon::QueryDma::FlushPending(memory_manager, *rasterizer, source,
                                                    read_bytes);
            },
            VideoCommon::DrainSite::MacroDmaFlush);
    };
    namespace AsyncReadback = VideoCore::AsyncReadback;
    const u64 wait_start = AsyncReadback::Now();
    // Only the work still queued that can write the words has to run first (FrontNoteWrites,
    // GpuSplit::WaitForWrites). Past it no entry can make them GPU-written or add reports there,
    // so the caches have nothing to write out unless they already hold it now.
    const bool waited = split.WaitForWrites(memory_manager, source, read_bytes);
    const bool drained =
        memory_manager.IsMemoryDirty(source, read_bytes, VideoCommon::CacheType::BufferCache) ||
        VideoCommon::QueryDma::HoldsReports(memory_manager, *rasterizer, source, read_bytes);
    if (drained) {
        write_out();
    }
    AsyncReadback::CountDmaRead(waited || drained, drained, AsyncReadback::Now() - wait_start);
    if (VideoCommon::Nx2Profile::Enabled()) {
        AsyncReadback::MaybeReport();
    }
    // DUFOLIUM_DMA_READ_VERIFY: a read made without draining the split drains it anyway and has
    // the caches write the words out, as a full drain would, and the macro gets those words.
    // CheckDmaRead counts the reads whose words differ from the ones read first.
    const bool verify = AsyncReadback::DmaReadVerify();
    std::vector<u32> undrained;
    std::vector<u32> checked;
    if (verify) {
        if (!drained) {
            for (u32 i = 0; i < words; ++i) {
                undrained.push_back(memory_manager.Read<u32>(source + u64{i} * sizeof(u32)));
            }
            write_out();
        }
        checked.reserve(words);
    }
    u32 changed{};
    for (u32 i = 0; i < words; ++i) {
        const u32 word = memory_manager.Read<u32>(source + u64{i} * sizeof(u32));
        if (method == 0x158) {
            fs.parameters.push_back(word);
        } else if (ram + i < native_data_ram.size()) {
            native_data_ram[ram + i] = word;
        }
        if (!diag_before.empty() && diag_before[i] != word) {
            ++changed;
        }
        if (verify) {
            checked.push_back(word);
        }
    }
    if (verify) {
        CheckDmaRead(macro, source, drained, waited, undrained, checked);
    }
    if (Tegra::Nx2CmdPageDiag::g_enabled) {
        bool gpu_written = false;
        for (GPUVAddr page = source & ~GPUVAddr{0xfff}; page < source + read_bytes; page += 0x1000) {
            const auto device = memory_manager.GpuToCpuAddress(page);
            gpu_written |= device && Tegra::Nx2IsGpuWritten(*device);
        }
        Tegra::Nx2CmdPageDiag::RecordDmaRead(source, words, changed, gpu_written);
    }
}

void Maxwell3D::FrontVerify(VideoCommon::GpuSplit& split, FrontState& fs) {
    split.Drain(VideoCommon::DrainSite::FrontVerify);
    static u64 checks{};
    static u64 differences{};
    ++checks;
    // State writes the back still holds in its method sink count as done.
    std::array<u32, Regs::NUM_REGS> expected;
    std::memcpy(expected.data(), regs.reg_array.data(), sizeof(expected));
    for (const auto& [method, value] : method_sink) {
        expected[method] = shadow_state.shadow_ram_control == Regs::ShadowRamControl::Replay
                               ? shadow_state.reg_array[method]
                               : value;
    }
    // What macros the back ran may have written, the front takes over (FrontRunOnBack).
    for (u32 i = 0; i < Regs::NUM_REGS; ++i) {
        if (fs.back_regs[i] != 0) {
            fs.regs[i] = expected[i];
        }
        if (fs.back_shadow[i] != 0) {
            fs.shadow[i] = shadow_state.reg_array[i];
        }
    }
    fs.back_regs.fill(0);
    fs.back_shadow.fill(0);
    fs.back_owned.reset();
    static u64 control_differences{};
    if ((fs.control != shadow_state.shadow_ram_control ||
         fs.shadow[MAXWELL3D_REG_INDEX(shadow_ram_control)] != shadow_state.reg_array[MAXWELL3D_REG_INDEX(shadow_ram_control)] ||
         fs.regs[MAXWELL3D_REG_INDEX(shadow_ram_control)] != expected[MAXWELL3D_REG_INDEX(shadow_ram_control)]) &&
        control_differences < 4) {
        LOG_WARNING(HW_GPU, "Split shadow RAM control writes, front ({} total) / back ({} total):",
                    fs.control_count, back_control_count);
        for (u32 i = 0; i < 16; ++i) {
            const auto& f = fs.control_writes[(fs.control_count + i) % 16];
            const auto& b = back_control_writes[(back_control_count + i) % 16];
            LOG_WARNING(HW_GPU, "  front {:#x} (mode {}, path {}) | back {:#x} (mode {}, last {})",
                        f.argument, f.before, f.path, b.argument, b.before, b.path);
        }
    }
    for (u32 i = 0; i < Regs::NUM_REGS; ++i) {
        if (fs.regs[i] != expected[i]) {
            if (differences++ < 64) {
                LOG_WARNING(HW_GPU, "Split front register {:#x}: front {:#x}, back {:#x}", i,
                            fs.regs[i], expected[i]);
            }
            fs.regs[i] = expected[i];
        }
    }
    if (fs.control != shadow_state.shadow_ram_control) {
        if (control_differences++ < 16) {
            LOG_WARNING(HW_GPU, "Split front shadow RAM control {} vs back {}",
                        static_cast<u32>(fs.control),
                        static_cast<u32>(shadow_state.shadow_ram_control));
        }
        fs.control = shadow_state.shadow_ram_control;
    }
    for (u32 i = 0; i < Regs::NUM_REGS; ++i) {
        if (fs.shadow[i] != shadow_state.reg_array[i]) {
            if (control_differences++ < 16) {
                LOG_WARNING(HW_GPU, "Split front shadow register {:#x}: front {:#x}, back {:#x}", i,
                            fs.shadow[i], shadow_state.reg_array[i]);
            }
            fs.shadow[i] = shadow_state.reg_array[i];
        }
    }
    if ((checks & 63) == 1) {
        LOG_INFO(HW_GPU, "Split front register checks: {} done, {} differences", checks, differences);
    }
}

void Maxwell3D::FinishFrontMacro(Core::System& system) {
    // What ProcessMacro and CallMacroMethod do around the macro.
    ConsumeSink(system);
    draw_manager.DrawDeferred(*this);
}

// PERF-32: what a macro does, from what its code can write (TuringMacroInterpreter::
// AnalyzeEffects), once per start and macro code.
const Maxwell3D::FrontHleMacro& Maxwell3D::FrontHleClass(FrontState& fs, const MacroEngine& engine,
                                                         u32 start) {
    static const FrontHleMacro none{};
    if (fs.hle_generation != engine.native_code_generation) {
        fs.hle_macros.assign(engine.native_code.size() / 3, FrontHleMacro{});
        fs.hle_generation = engine.native_code_generation;
    }
    if (start >= fs.hle_macros.size()) {
        return none;
    }
    FrontHleMacro& macro = fs.hle_macros[start];
    if (macro.known) {
        return macro;
    }
    macro.known = true;
    const auto effects = TuringMacroInterpreter::AnalyzeEffects(engine.native_code, start);
    if (!effects.methods_known) {
        return macro;
    }
    u32 batchable = 0;
    bool reads_memory = false;
    bool draw_only = !effects.register_reads;
    bool draws = false;
    for (const u32 written : effects.methods) {
        batchable += IsHleBatchMethod(written) ? 1 : 0;
        reads_memory = reads_memory || written == 0x157 || written == 0x158; // MME_DMA_READ(_FIFOED)
        draw_only = draw_only && IsHleDrawMacroMethod(written);
        draws = draws || written == MAXWELL3D_REG_INDEX(draw.end);
    }
    // A run of one write gains nothing; a DMA read goes out on its own (FrontDmaRead).
    macro.batch = batchable >= 2 && !reads_memory;
    macro.draw = draw_only && draws;
    static u32 logged{};
    if ((macro.batch || macro.draw) && logged < 32) {
        ++logged;
        LOG_INFO(HW_GPU, "Macro cbuf HLE (PERF-32): macro at {:#x} writes {:#x}: {}{}", start,
                 fmt::join(effects.methods, ","), macro.batch ? "batched" : "",
                 macro.draw ? (macro.batch ? ", draw tail held" : "draw tail held") : "");
    }
    return macro;
}

void Maxwell3D::FrontHleFlushBatch(VideoCommon::GpuSplit& split, FrontState& fs) {
    namespace Hle = VideoCommon::Nx2MmeHle;
    if (fs.hle_batch.empty()) {
        return;
    }
    // Anything sent from here (a held tail first) mustn't find the batch still open.
    fs.hle_sending.swap(fs.hle_batch);
    const bool note = fs.hle_batch_note;
    fs.hle_batch_note = false;
    ++Hle::g_batches;
    Hle::g_batched_writes += fs.hle_sending.size() / 2;
    {
        // Its writes were all ones a held tail can't see (FrontHleObserve): a tail held before
        // the first of them stays held.
        VideoCommon::GpuSplit::PendingBypass bypass{split};
        if (fs.hle_sending.size() == 2) {
            split.MacroWrite(this, fs.hle_sending[0], fs.hle_sending[1],
                             VideoCommon::GpuSplit::Writes::Noted);
        } else {
            split.DeferWords(
                [this, system_ptr = fs.system](std::span<const u32> words) {
                    ApplyHleBatch(*system_ptr, words);
                },
                fs.hle_sending, VideoCommon::GpuSplit::Writes::Noted,
                VideoCommon::GpuSplit::FastDrawNeutral);
        }
        // What FrontNoteWrites notes for the writes (a constant buffer upload, or anything after
        // a draw method): NoteWrite counts as anywhere.
        if (note) {
            split.NoteAnyWrite();
        }
        if (Hle::Mode() == 2) {
            // The back's registers after the batch, against the front's.
            fs.hle_items.clear();
            for (size_t i = 0; i < fs.hle_sending.size(); i += 2) {
                const u32 written = fs.hle_sending[i];
                fs.hle_items.insert(fs.hle_items.end(), {0U, written, 0U, fs.regs[written]});
            }
            split.DeferWords([this](std::span<const u32> items) { CheckHleState(items); },
                             fs.hle_items, VideoCommon::GpuSplit::Writes::Noted,
                             VideoCommon::GpuSplit::FastDrawNeutral);
        }
    }
    fs.hle_sending.clear();
}

void Maxwell3D::ApplyHleBatch(Core::System& system, std::span<const u32> words) {
    // As the back runs the writes one entry each (GpuSplit::Execute): direct writes consume the
    // sink first, constant buffer words in a row go up in one write.
    VideoCommon::Nx2Profile::Scope method_scope{VideoCommon::Nx2Profile::Zone::Method};
    ConsumeSink(system);
    constexpr u32 cb_data = MAXWELL3D_REG_INDEX(const_buffer.buffer);
    std::array<u32, 64> methods;
    std::array<u32, 64> arguments;
    for (size_t i = 0; i + 1 < words.size();) {
        if (words[i] - cb_data >= Regs::NumCBData) {
            CallMethod(system, words[i], words[i + 1], true);
            i += 2;
            continue;
        }
        u32 count = 0;
        while (i + 1 < words.size() && words[i] - cb_data < Regs::NumCBData &&
               count < methods.size()) {
            methods[count] = words[i];
            arguments[count] = words[i + 1];
            ++count;
            i += 2;
        }
        if (count == 1) {
            CallMethod(system, methods[0], arguments[0], true);
        } else {
            CallConstBufferWords(system, methods.data(), arguments.data(), count);
        }
    }
}

bool Maxwell3D::FrontHleObserve(VideoCommon::GpuSplit& split, FrontState& fs, u32 method,
                                u32 value) {
    namespace Hle = VideoCommon::Nx2MmeHle;
    auto& held = fs.held;
    constexpr u32 cb_data = MAXWELL3D_REG_INDEX(const_buffer.buffer);
    constexpr u32 offset = MAXWELL3D_REG_INDEX(const_buffer.offset);
    for (u32 i = 0; i < held.reg_count; ++i) {
        if (held.reg_methods[i] == method) {
            held.regs_covered |= 1U << i; // Its value replaces the tail's before anything reads it
        }
    }
    if (method == offset) {
        held.offset_covered = true;
        return true;
    }
    if (method - cb_data < Regs::NumCBData) {
        // Data goes where the select and offset point: the tail's offset must be replaced.
        if (held.has_offset && !held.offset_covered) {
            FrontHleFlushReset(split, fs, static_cast<u32>(Hle::Flush::DataBefore));
            return false;
        }
        held.data_regs_covered |= 1U << (method - cb_data);
        const u32 at = fs.regs[offset];
        if (u64{at} + sizeof(u32) > fs.regs[MAXWELL3D_REG_INDEX(const_buffer.size)]) {
            return true; // Past the buffer's end: ProcessCBMultiData writes nothing
        }
        constexpr u32 high = MAXWELL3D_REG_INDEX(const_buffer.address_high);
        const GPUVAddr address = ((GPUVAddr{fs.regs[high]} << 32) | fs.regs[high + 1]) + at;
        const auto device = address % sizeof(u32) == 0 && address != at
                                ? memory_manager.GpuToCpuAddress(address)
                                : std::nullopt;
        if (!device) {
            FrontHleFlushReset(split, fs, static_cast<u32>(Hle::Flush::DataUnmapped));
            return false;
        }
        // Both word aligned (FrontHleCapture), on pages mapped whole: a word overlaps the tail's
        // only where it is one of them.
        // The same device memory may be mapped at another GPU address: compare where it lands.
        if (held.words != 0 && *device >= held.device &&
            *device < held.device + u64{held.words} * sizeof(u32)) {
            const u32 word = static_cast<u32>((*device - held.device) / sizeof(u32));
            held.words_covered |= 1U << word;
            held.cover_values[word] = value;
        }
        return true;
    }
    switch (method) {
    case MAXWELL3D_REG_INDEX(bind_groups[0].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[1].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[2].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[3].raw_config):
    case MAXWELL3D_REG_INDEX(bind_groups[4].raw_config):
        // Binds the selected buffer: reads the select registers, not the tail's.
        return true;
    case 0x157: // MME_DMA_READ(_FIFOED): reads guest memory (FrontDmaRead)
    case 0x158:
        FrontHleFlushReset(split, fs, static_cast<u32>(Hle::Flush::Executable));
        return false;
    default:
        break;
    }
    // A state write only stores its register (with no deferred draw left to issue: FinishFrontMacro
    // ran after the tail's draw, and any draw since would have sent the tail). So do the executable
    // methods no handler runs for (a draw macro's index_buffer.first, before its base vertex).
    if (!execution_mask[method] || IsStoreOnlyExecutable(method)) {
        return true;
    }
    FrontHleFlushReset(split, fs, static_cast<u32>(Hle::Flush::Executable));
    return false;
}

u32 Maxwell3D::FrontHleCapture(FrontState& fs, std::span<const std::pair<u32, u32>> tail) {
    using Skip = VideoCommon::Nx2MmeHle::Skip;
    const auto skip = [](Skip reason) { return static_cast<u32>(reason) + 1; };
    auto& held = fs.held;
    held = {};
    if (tail.empty()) {
        return skip(Skip::NoTail);
    }
    if (fs.control == Regs::ShadowRamControl::Replay) {
        return skip(Skip::Replay);
    }
    constexpr u32 cb_data = MAXWELL3D_REG_INDEX(const_buffer.buffer);
    constexpr u32 offset = MAXWELL3D_REG_INDEX(const_buffer.offset);
    for (const auto& [method, value] : tail) {
        if (fs.back_owned[method]) {
            return skip(Skip::BackOwned);
        }
        if (IsHleBaseMethod(method) && !execution_mask[method] && held.words == 0) {
            u32 index = 0;
            while (index < held.reg_count && held.reg_methods[index] != method) {
                ++index;
            }
            if (index == held.reg_methods.size()) {
                return skip(Skip::Shape);
            }
            held.reg_count = (std::max)(held.reg_count, index + 1);
            held.reg_methods[index] = method;
            held.reg_values[index] = value;
        } else if (method == offset && !held.has_offset) {
            held.has_offset = true;
            held.offset_value = value;
        } else if (method - cb_data < Regs::NumCBData && held.has_offset &&
                   held.words < held.word_methods.size()) {
            held.word_methods[held.words] = method;
            held.word_values[held.words] = value;
            ++held.words;
        } else {
            return skip(Skip::Shape);
        }
    }
    if (held.words != 0) {
        // Where the data lands, as CallConstBufferWords would put it in one write.
        const u64 bytes = u64{held.words} * sizeof(u32);
        constexpr u32 high = MAXWELL3D_REG_INDEX(const_buffer.address_high);
        const GPUVAddr base = (GPUVAddr{fs.regs[high]} << 32) | fs.regs[high + 1];
        const GPUVAddr address = base + held.offset_value;
        if (base == 0 || address % sizeof(u32) != 0 ||
            u64{held.offset_value} + bytes > fs.regs[MAXWELL3D_REG_INDEX(const_buffer.size)] ||
            (address & Core::DEVICE_PAGEMASK) + bytes > Core::DEVICE_PAGESIZE) {
            return skip(Skip::Placement);
        }
        const auto device = memory_manager.GpuToCpuAddress(address);
        if (!device) {
            return skip(Skip::Placement);
        }
        held.address = address;
        held.device = *device;
    }
    held.tail_writes = static_cast<u32>(tail.size());
    return 0;
}

void Maxwell3D::FrontHleFlushHook(void* maxwell3d) {
    auto* const self = static_cast<Maxwell3D*>(maxwell3d);
    if (self->front) {
        self->FrontHleFlushReset(VideoCommon::GpuSplit::Get(), *self->front,
                                 static_cast<u32>(VideoCommon::Nx2MmeHle::Flush::Other));
    }
}

void Maxwell3D::FrontHleFlushReset(VideoCommon::GpuSplit& split, FrontState& fs, u32 reason) {
    namespace Hle = VideoCommon::Nx2MmeHle;
    using Writes = VideoCommon::GpuSplit::Writes;
    auto& held = fs.held;
    if (!held.active) {
        return;
    }
    held.active = false;
    split.ClearPendingFlush();
    const auto all = [](u32 count) { return count >= 32 ? ~0U : (1U << count) - 1; };
    u32 data_regs{};
    for (u32 i = 0; i < held.words; ++i) {
        data_regs |= 1U << (held.word_methods[i] - MAXWELL3D_REG_INDEX(const_buffer.buffer));
    }
    const bool dropped = held.regs_covered == all(held.reg_count) &&
                         (!held.has_offset || held.offset_covered) &&
                         held.words_covered == all(held.words) &&
                         (held.data_regs_covered & data_regs) == data_regs;
    if (dropped) {
        ++Hle::g_drops;
        Hle::g_dropped_writes += held.tail_writes;
    } else {
        ++Hle::g_flushes[reason];
    }
    if (held.sent) {
        // Verify: the tail went out as usual; check that the back holds what the held path
        // would have left.
        FrontHleCheck(split, fs);
        return;
    }
    if (dropped) {
        return;
    }
    // Send what wasn't replaced as the tail would have left it, ahead of anything open: a batch
    // has only writes that can't see it.
    const bool batching = fs.hle_batching;
    fs.hle_batching = false;
    for (u32 i = 0; i < held.reg_count; ++i) {
        if ((held.regs_covered & (1U << i)) == 0) {
            FrontWrite(split, fs, held.reg_methods[i], held.reg_values[i], true, true);
        }
    }
    if (held.has_offset &&
        (!held.offset_covered || held.words_covered != all(held.words) ||
         (held.data_regs_covered & data_regs) != data_regs)) {
        constexpr u32 offset = MAXWELL3D_REG_INDEX(const_buffer.offset);
        if (!held.offset_covered) {
            FrontWrite(split, fs, offset, held.offset_value, true, true);
            fs.regs[offset] = held.offset_value + held.words * static_cast<u32>(sizeof(u32));
        }
        const bool tracked = fs.control == Regs::ShadowRamControl::Track ||
                             fs.control == Regs::ShadowRamControl::TrackWithFilter;
        // Address, whether to set the offset and to what, then method, value, flags per word.
        fs.hle_items.clear();
        fs.hle_items.insert(fs.hle_items.end(),
                            {static_cast<u32>(held.address), static_cast<u32>(held.address >> 32),
                             held.offset_covered ? 0U : 1U, fs.regs[offset]});
        for (u32 i = 0; i < held.words; ++i) {
            const u32 written = held.word_methods[i];
            const bool reg = (held.data_regs_covered &
                              (1U << (written - MAXWELL3D_REG_INDEX(const_buffer.buffer)))) == 0;
            const bool data = (held.words_covered & (1U << i)) == 0;
            if (reg) {
                fs.regs[written] = held.word_values[i];
                if (tracked) {
                    fs.shadow[written] = held.word_values[i];
                }
            }
            fs.hle_items.insert(fs.hle_items.end(),
                                {written, held.word_values[i], (reg ? 1U : 0U) | (data ? 2U : 0U)});
        }
        split.DeferWords(
            [this, system_ptr = fs.system](std::span<const u32> words) {
                ApplyHleReset(*system_ptr, words);
            },
            fs.hle_items, Writes::Noted, VideoCommon::GpuSplit::FastDrawNeutral);
        split.NoteAnyWrite(); // The constant buffer words (FrontNoteWrites)
    }
    fs.hle_batching = batching;
}

void Maxwell3D::ApplyHleReset(Core::System& system, std::span<const u32> words) {
    // What the tail's offset and data writes would have left (CallConstBufferWords), for the
    // words and registers nothing replaced since, at the address they had then.
    VideoCommon::Nx2Profile::Scope method_scope{VideoCommon::Nx2Profile::Zone::Method};
    ConsumeSink(system);
    const GPUVAddr address = GPUVAddr{words[0]} | (GPUVAddr{words[1]} << 32);
    for (size_t i = 4, word = 0; i + 2 < words.size(); i += 3, ++word) {
        const u32 method = words[i];
        const u32 flags = words[i + 2];
        u32 value = words[i + 1];
        if ((flags & 1) != 0) {
            value = ProcessShadowRam(method, value);
            ProcessDirtyRegisters(method, value);
        }
        if ((flags & 2) != 0) {
            const GPUVAddr at = address + word * sizeof(u32);
            if (VideoCommon::Nx2FastDraw::Enabled()) {
                NoteFastDrawConstantData(at, at + sizeof(u32), &value);
            }
            memory_manager.WriteWordsCached(at, &value, 1);
        }
    }
    if (words[2] != 0) {
        regs.const_buffer.offset = words[3];
    }
}

// Verify (DUFOLIUM_PERF_MME_CBUF_HLE=2): where the held path would have dropped or sent the tail,
// what it would have left: the registers as the front holds them, the tail's words as the last
// write since put them (or the tail's own).
void Maxwell3D::FrontHleCheck(VideoCommon::GpuSplit& split, FrontState& fs) {
    const auto& held = fs.held;
    fs.hle_items.clear();
    for (u32 i = 0; i < held.reg_count; ++i) {
        const u32 method = held.reg_methods[i];
        fs.hle_items.insert(fs.hle_items.end(), {0U, method, 0U, fs.regs[method]});
    }
    if (held.has_offset) {
        constexpr u32 offset = MAXWELL3D_REG_INDEX(const_buffer.offset);
        fs.hle_items.insert(fs.hle_items.end(), {0U, offset, 0U, fs.regs[offset]});
    }
    for (u32 i = 0; i < held.words; ++i) {
        const GPUVAddr at = held.address + i * sizeof(u32);
        const u32 expected =
            (held.words_covered & (1U << i)) != 0 ? held.cover_values[i] : held.word_values[i];
        fs.hle_items.insert(fs.hle_items.end(),
                            {1U, static_cast<u32>(at), static_cast<u32>(at >> 32), expected});
    }
    split.DeferWords([this](std::span<const u32> items) { CheckHleState(items); }, fs.hle_items,
                     VideoCommon::GpuSplit::Writes::Noted, VideoCommon::GpuSplit::FastDrawNeutral);
}

void Maxwell3D::CheckHleState(std::span<const u32> items) {
    namespace Hle = VideoCommon::Nx2MmeHle;
    // Items of 4 words: 0, method, 0, value (a register) or 1, address low, high, value (a word).
    // The method sink's state writes count as done (FrontVerify).
    Hle::g_checks.fetch_add(1, std::memory_order_relaxed);
    for (size_t i = 0; i + 3 < items.size(); i += 4) {
        u32 actual;
        if (items[i] == 0) {
            const u32 method = items[i + 1];
            actual = regs.reg_array[method];
            for (const auto& [sunk, value] : method_sink) {
                if (sunk == method) {
                    actual = value;
                }
            }
        } else {
            actual = memory_manager.Read<u32>(GPUVAddr{items[i + 1]} |
                                              (GPUVAddr{items[i + 2]} << 32));
        }
        if (actual == items[i + 3]) {
            continue;
        }
        if (Hle::g_mismatches.fetch_add(1, std::memory_order_relaxed) < 32) {
            LOG_WARNING(HW_GPU, "Macro cbuf HLE check (PERF-32): {} {:#x}: back {:#x}, expected {:#x}",
                        items[i] == 0 ? "register" : "word",
                        items[i] == 0 ? GPUVAddr{items[i + 1]}
                                      : GPUVAddr{items[i + 1]} | (GPUVAddr{items[i + 2]} << 32),
                        actual, items[i + 3]);
        }
    }
}

} // namespace Tegra::Engines
