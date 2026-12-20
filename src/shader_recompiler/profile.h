// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <vector>

#include "common/common_types.h"

namespace Shader {

enum class Stage : u32;

/// PERF-22c (logs only): the hash of the shader being emitted on this thread, 0 if unknown.
inline thread_local u64 g_log_shader_hash{};

struct Profile {
    u32 supported_spirv{0x00010000};
    bool unified_descriptor_binding{};
    bool support_descriptor_aliasing{};
    bool support_int8{};
    bool support_uniform_and_storage_buffer_8bit{};
    bool support_storage_buffer_8bit{};
    bool support_int16{};
    bool support_uniform_and_storage_buffer_16bit{};
    bool support_storage_buffer_16bit{};
    bool support_int64{};
    bool support_vertex_instance_id{};
    bool support_float_controls{};
    bool support_separate_denorm_behavior{};
    bool support_separate_rounding_mode{};
    bool support_fp16_denorm_preserve{};
    bool support_fp32_denorm_preserve{};
    bool support_fp16_denorm_flush{};
    bool support_fp32_denorm_flush{};
    bool support_fp16_signed_zero_nan_preserve{};
    bool support_fp32_signed_zero_nan_preserve{};
    bool support_fp64_signed_zero_nan_preserve{};
    bool support_explicit_workgroup_layout{};
    bool support_workgroup_layout_8bit_access{};
    bool support_workgroup_layout_16bit_access{};
    bool support_shader_quad_control{};
    bool support_quad_shuffles{};
    bool support_vote{};
    bool support_shuffle_relative{};
    u32 supported_subgroup_stages{0x7F};
    bool support_viewport_index_layer_non_geometry{};
    bool support_viewport_mask{};
    bool support_typeless_image_loads{};
    bool support_demote_to_helper_invocation{};
    bool support_int64_atomics{};
    bool support_shared_int64_atomics{};
    bool support_derivative_control{};
    bool support_geometry_shader_passthrough{};
    bool support_native_ndc{};
    bool support_gl_nv_gpu_shader_5{};
    bool support_gl_amd_gpu_shader_half_float{};
    bool support_gl_texture_shadow_lod{};
    bool support_gl_warp_intrinsics{};
    bool support_gl_variable_aoffi{};
    bool support_gl_sparse_textures{};
    bool support_gl_derivative_control{};
    bool support_scaled_attributes{};
    bool support_multi_viewport{};
    bool support_geometry_streams{};
    bool support_sampled_image_array_nonuniform_indexing{};
    bool support_storage_image_array_nonuniform_indexing{};
    bool support_uniform_texel_buffer_array_nonuniform_indexing{};
    bool support_storage_texel_buffer_array_nonuniform_indexing{};
    /// Routed global memory accesses pick their storage buffer with OpSelect on a NonUniform
    /// variable pointer instead of one branch per candidate buffer.
    bool select_global_memory_buffer{};
    /// PERF-19 (DUFOLIUM_PERF_UNIFORM_GMEM): with select_global_memory_buffer, a routed access
    /// with one candidate buffer uses it without NonUniform, and one with more takes a uniform
    /// access when the whole subgroup routes to the same buffer (subgroup vote and ballot).
    bool uniform_global_memory_routes{};
    /// ...and the device has subgroup vote and ballot for the subgroup test (mode 1 only).
    bool uniform_global_memory_vote{};
    /// PERF-19b mode 3: multi-candidate selects drop NonUniform outright (no subgroup test).
    bool uniform_global_memory_drop_nonuniform{};
    /// PERF-20 (DUFOLIUM_PERF_HOIST_GMEM_ROUTES): routed accesses read each candidate's base and
    /// end from Private variables the prologue fills, instead of computing them at every access.
    bool hoist_global_memory_routes{};
    /// PERF-20c (DUFOLIUM_PERF_HOIST_GMEM_ROUTES=2): whether the program writes memory comes from
    /// its instructions (stores, atomics, image writes) instead of the descriptors' written flags.
    bool hoist_global_memory_by_instructions{};
    /// PERF-21 (DUFOLIUM_PERF_SHARE_GMEM_ROUTES): with every base hoisted, the prologue sorts the
    /// bases once and routed accesses take the last one at or below their address.
    bool share_global_memory_routes{};
    /// PERF-21 mode 2: accesses built from a candidate's own pointer test its interval first.
    bool share_global_memory_fast_path{};
    /// PERF-22 (DUFOLIUM_PERF_GMEM_ACCESS_CANDIDATES): a global access with candidates of its own
    /// is routed among those only.
    bool global_memory_access_candidates{};
    /// PERF-22c (=2): each access's set also takes the holder of every pointer it loads from
    /// memory (the buffer the pointer is read through), which the full route already had.
    bool global_memory_access_candidates_holders{};
    /// PERF-22c (=3, native programs with sorted bases): an access takes its own route only where
    /// the full route picks one of its own candidates too, else the full route (a branch).
    bool global_memory_access_candidates_exact{};
    /// PERF-22d (=4): =2's sets, and an access with 2-4 candidates of its own takes one branch
    /// per candidate (uniform buffer pointers) instead of the NonUniform select.
    bool global_memory_access_candidates_branches{};
    /// PERF-22e (=5): as =4, but a load reads every candidate through its own uniform pointer
    /// and selects the routed result (no branch, no NonUniform); stores keep =4's branches.
    bool global_memory_access_candidates_dual{};
    /// PERF-56 (on by default; DUFOLIUM_PERF_GMEM_CANDIDATES_GRAPHICS=0 turns it off): candidates in graphics
    /// stages only; compute programs keep the full route. A game's culling computes pick a parity's
    /// pool at run time, and the own route read the other frame's pool as 0 (foliage dropping out
    /// every other frame in an open field).
    bool global_memory_access_candidates_graphics_only{};
    /// PERF-57 (DUFOLIUM_PERF_GMEM_FULL_HASHES=<hex>,<hex>,...; a test): the shaders listed keep
    /// the full route with per-access candidates on. An 8-digit entry matches the leading 32 bits.
    std::vector<u64> global_memory_full_route_hashes;
    /// DUFOLIUM_TEST_SSBO_NONWRITABLE=1 (Android default on, =0 off): graphics-stage storage buffers the program
    /// never writes (descriptor is_written false) are decorated NonWritable, so the driver may
    /// take a read-only load path.
    bool ssbo_nonwritable{};
    /// PERF-39 (DUFOLIUM_PERF_GMEM_POISON_MISS=1, a test): own-candidate loads that find no
    /// buffer return all ones instead of zero.
    bool global_memory_poison_miss{};
    /// PERF-40 (DUFOLIUM_PERF_GMEM_LEAN=1): a load with one candidate of its own skips the route
    /// (a 32-bit offset from its base, out-of-range indexes left to robust buffer access).
    bool global_memory_lean{};
    /// DUFOLIUM_ROUTE_MISS_FULL=1: a compute access routed among its own candidates takes the
    /// full route wherever the full route picks a buffer outside its own set (PERF-22c's check,
    /// compute only), so an address in a pool the translation did not see is not read as zero.
    bool global_memory_route_miss_full{};
    /// DUFOLIUM_ROUTE_MISS_LOG=1 (with ROUTE_MISS_FULL): those fallbacks count into a host-visible
    /// buffer, logged by shader hash and route variant every 2 s (ComputePipeline).
    bool global_memory_route_miss_log{};
    /// The storage buffers a stage can bind (ROUTE_MISS_LOG adds its counter only below it).
    u32 route_miss_storage_buffer_limit{};

    bool warp_size_potentially_larger_than_guest{};

    bool lower_left_origin_mode{};
    /// Fragment outputs have to be declared even if they are not written to avoid undefined values.
    /// See Ori and the Blind Forest's main menu for reference.
    bool need_declared_frag_colors{};
    /// Prevents fast math optimizations that may cause inaccuracies
    bool need_fastmath_off{};
    /// Some GPU vendors use a different rounding precision when calculating texture pixel
    /// coordinates with the 16.8 format in the ImageGather instruction than the Maxwell
    /// architecture. Applying an offset does fix this mismatching rounding behaviour.
    bool need_gather_subpixel_offset{};

    /// OpFClamp is broken and OpFMax + OpFMin should be used instead
    bool has_broken_spirv_clamp{};
    /// The Position builtin needs to be wrapped in a struct when used as an input
    bool has_broken_spirv_position_input{};
    /// Offset image operands with an unsigned type do not work
    bool has_broken_unsigned_image_offsets{};
    /// Signed instructions with unsigned data types are misinterpreted
    bool has_broken_signed_operations{};
    /// Float controls break when fp16 is enabled
    bool has_broken_fp16_float_controls{};
    /// Shared memory limit for compute shaders in bytes (0 = unknown).
    u32 max_compute_shared_memory_size{};
    /// Declaring fp32 denorm flush to zero miscompiles on some drivers
    bool has_broken_fp32_denorm_flush{};
    /// Dynamic vec4 indexing is broken on some OpenGL drivers
    bool has_gl_component_indexing_bug{};
    /// The precise type qualifier is broken in the fragment stage of some drivers
    bool has_gl_precise_bug{};
    /// Some drivers do not properly support floatBitsToUint when used on cbufs
    bool has_gl_cbuf_ftou_bug{};
    /// Some drivers poorly optimize boolean variable references
    bool has_gl_bool_ref_bug{};
    /// Ignores SPIR-V ordered vs unordered using GLSL semantics
    bool ignore_nan_fp_comparisons{};
    /// Some drivers have broken support for OpVectorExtractDynamic on subgroup mask inputs
    bool has_broken_spirv_subgroup_mask_vector_extract_dynamic{};
    bool has_broken_spirv_subgroup_shuffle{};
    bool has_broken_spirv_fragment_shuffle{};
    /// The guest's HMMA.16816.F16 runs on a cooperative matrix, in compute shaders
    bool support_cooperative_hmma{};
    /// Without the above, HMMA runs on 16x16x16 cooperative matrices through shared memory
    bool support_cooperative_hmma_16x16x16{};
    u32 max_subgroup_size{};

    u32 gl_max_compute_smem_size{};

    /// Maxwell and earlier nVidia architectures have broken robust support
    bool has_broken_robust{};

    u64 min_ssbo_alignment{};
    u32 max_user_clip_distances{};

    bool SupportsSubgroupStage(Stage stage) const {
        return (supported_subgroup_stages & (1u << static_cast<u32>(stage))) != 0;
    }
};

} // namespace Shader
