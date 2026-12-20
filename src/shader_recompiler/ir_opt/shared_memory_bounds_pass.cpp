// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace Shader::Optimization {
namespace {
/// Bytes a shared memory instruction reads or writes at its offset (argument 0), 0 for any
/// other instruction.
u32 SharedAccessBytes(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::LoadSharedU8:
    case IR::Opcode::LoadSharedS8:
    case IR::Opcode::WriteSharedU8:
        return 1;
    case IR::Opcode::LoadSharedU16:
    case IR::Opcode::LoadSharedS16:
    case IR::Opcode::WriteSharedU16:
        return 2;
    case IR::Opcode::LoadSharedU32:
    case IR::Opcode::WriteSharedU32:
    case IR::Opcode::SharedAtomicIAdd32:
    case IR::Opcode::SharedAtomicSMin32:
    case IR::Opcode::SharedAtomicUMin32:
    case IR::Opcode::SharedAtomicSMax32:
    case IR::Opcode::SharedAtomicUMax32:
    case IR::Opcode::SharedAtomicInc32:
    case IR::Opcode::SharedAtomicDec32:
    case IR::Opcode::SharedAtomicAnd32:
    case IR::Opcode::SharedAtomicOr32:
    case IR::Opcode::SharedAtomicXor32:
    case IR::Opcode::SharedAtomicExchange32:
        return 4;
    case IR::Opcode::LoadSharedU64:
    case IR::Opcode::WriteSharedU64:
    case IR::Opcode::SharedAtomicExchange64:
    case IR::Opcode::SharedAtomicExchange32x2:
        return 8;
    case IR::Opcode::LoadSharedU128:
    case IR::Opcode::WriteSharedU128:
        return 16;
    default:
        return 0;
    }
}
} // Anonymous namespace

SharedMemoryBounds SharedMemoryBoundsPass(IR::Program& program) {
    SharedMemoryBounds result{};
    const u32 size{program.shared_memory_size};
    if (size < SharedMemorySinkBytes) {
        return result;
    }
    // The last 16 bytes of the array, on a 16 byte boundary: the widest access fits there.
    const u32 sink{(size - SharedMemorySinkBytes) & ~(SharedMemorySinkBytes - 1)};
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            const u32 bytes{SharedAccessBytes(inst.GetOpcode())};
            if (bytes == 0) {
                continue;
            }
            // The last offset at which this access is inside the array.
            const u32 last_offset{size - bytes};
            const IR::Value offset{inst.Arg(0)};
            if (offset.IsImmediate()) {
                if (offset.U32() > last_offset) {
                    inst.SetArg(0, IR::Value{sink});
                    ++result.fixed_redirected;
                }
                continue;
            }
            // Unsigned: an offset with the top bit set is far outside as well.
            IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
            const IR::U32 offset_u32{offset};
            const IR::U1 inside{ir.ILessThanEqual(offset_u32, ir.Imm32(last_offset), false)};
            inst.SetArg(0, ir.Select(inside, offset_u32, ir.Imm32(sink)));
            ++result.guarded;
        }
    }
    return result;
}

} // namespace Shader::Optimization
