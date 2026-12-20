// SPDX-FileCopyrightText: 2026 Dufolium contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/program.h"

namespace Shader {
struct HostTranslateInfo;
}

namespace Shader::Optimization {

void CollectShaderInfoPass(Environment& env, IR::Program& program);
void ConditionalBarrierPass(IR::Program& program);
void ConstantPropagationPass(Environment& env, IR::Program& program);
void DeadCodeEliminationPass(IR::Program& program);
void GeometryCompactionPass(IR::Program& program, const HostTranslateInfo& host_info);
void GlobalMemoryToStorageBufferPass(Environment& env, IR::Program& program,
                                     const HostTranslateInfo& host_info);
/// How many storage buffers a program may bind: MAX_SSBOS, or fewer if the device's per-stage or
/// descriptor set limit is lower
size_t StorageBufferLimit(const HostTranslateInfo& host_info);
void IdentityRemovalPass(IR::Program& program);
void LowerFp64ToFp32(IR::Program& program);
void LowerFp16ToFp32(IR::Program& program);
void LowerInt64ToInt32(IR::Program& program);
void RescalingPass(IR::Program& program);
void SsaRewritePass(IR::Program& program);
void PositionPass(Environment& env, IR::Program& program);
void BlitConstantsPass(Environment& env, IR::Program& program);
void TexturePass(Environment& env, IR::Program& program, const HostTranslateInfo& host_info);
void LimitSampledTextureArrays(IR::Program& program, const HostTranslateInfo& host_info);
void LayerPass(IR::Program& program, const HostTranslateInfo& host_info);
void VendorWorkaroundPass(IR::Program& program);
void VerificationPass(const IR::Program& program);
bool HasBrokenPattern(const IR::Program& program);

// Dual Vertex
void VertexATransformPass(IR::Program& program);
void VertexBTransformPass(IR::Program& program);
void JoinTextureInfo(Info& base, Info& source);
/// Adds the storage buffers of source to base, at most limit in all
void JoinStorageInfo(Info& base, Info& source, size_t limit = Info::MAX_SSBOS);
/// Native programs: append the write-extents storage buffer (Info::write_extent_mask).
void AddWriteExtentsPass(IR::Program& program, const HostTranslateInfo& host_info);

/// What SharedMemoryBoundsPass changed in a program.
struct SharedMemoryBounds {
    u32 guarded{};          ///< accesses with a computed offset, now checked at run time
    u32 fixed_redirected{}; ///< accesses with a fixed offset that did not fit
};
inline constexpr u32 SharedMemorySinkBytes = 16;
/// For a compute program whose shared memory was cut to the device's limit
/// (program.shared_memory_size is the cut size): every load, store and atomic that does not fit
/// in the array goes to its last 16 bytes instead. Their results are wrong either way; without
/// this they index past the array, which is undefined.
SharedMemoryBounds SharedMemoryBoundsPass(IR::Program& program);

} // namespace Shader::Optimization
