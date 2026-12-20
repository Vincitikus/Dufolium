// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <climits>
#include <functional>

#include <boost/container/static_vector.hpp>

#include <fmt/ranges.h>

#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/logging.h"
#include "common/switch_use.h"
#include "shader_recompiler/backend/nvn_storage_descriptor.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"
#include "shader_recompiler/frontend/ir/memory_effects.h"

namespace Shader::Backend::SPIRV {
namespace {
enum class Operation {
    Increment,
    Decrement,
    FPAdd,
    FPMin,
    FPMax,
};

Id ImageType(EmitContext& ctx, const TextureDescriptor& desc) {
    const spv::ImageFormat format{spv::ImageFormat::Unknown};
    const Id type{desc.is_integer ? ctx.U32[1] : ctx.F32[1]};
    const bool depth{desc.is_depth};
    const bool ms{desc.is_multisample};
    switch (desc.type) {
    case TextureType::Color1D:
        return ctx.TypeImage(type, spv::Dim::Dim1D, depth, false, false, 1, format);
    case TextureType::ColorArray1D:
        return ctx.TypeImage(type, spv::Dim::Dim1D, depth, true, false, 1, format);
    case TextureType::Color2D:
    case TextureType::Color2DRect:
        return ctx.TypeImage(type, spv::Dim::Dim2D, depth, false, ms, 1, format);
    case TextureType::ColorArray2D:
        return ctx.TypeImage(type, spv::Dim::Dim2D, depth, true, ms, 1, format);
    case TextureType::Color3D:
        return ctx.TypeImage(type, spv::Dim::Dim3D, depth, false, false, 1, format);
    case TextureType::ColorCube:
        return ctx.TypeImage(type, spv::Dim::Cube, depth, false, false, 1, format);
    case TextureType::ColorArrayCube:
        return ctx.TypeImage(type, spv::Dim::Cube, depth, true, false, 1, format);
    case TextureType::Buffer:
        break;
    }
    throw InvalidArgument("Invalid texture type {}", desc.type);
}

spv::ImageFormat GetImageFormat(ImageFormat format) {
    switch (format) {
    case ImageFormat::Typeless:
        return spv::ImageFormat::Unknown;
    case ImageFormat::R8_UINT:
        return spv::ImageFormat::R8ui;
    case ImageFormat::R8_SINT:
        return spv::ImageFormat::R8i;
    case ImageFormat::R16_UINT:
        return spv::ImageFormat::R16ui;
    case ImageFormat::R16_SINT:
        return spv::ImageFormat::R16i;
    case ImageFormat::R32_UINT:
        return spv::ImageFormat::R32ui;
    case ImageFormat::R32G32_UINT:
        return spv::ImageFormat::Rg32ui;
    case ImageFormat::R32G32B32A32_UINT:
        return spv::ImageFormat::Rgba32ui;
    }
    throw InvalidArgument("Invalid image format {}", format);
}

Id ImageType(EmitContext& ctx, const ImageDescriptor& desc, Id sampled_type) {
    const spv::ImageFormat format{GetImageFormat(desc.format)};
    switch (desc.type) {
    case TextureType::Color1D:
        return ctx.TypeImage(sampled_type, spv::Dim::Dim1D, false, false, false, 2, format);
    case TextureType::ColorArray1D:
        return ctx.TypeImage(sampled_type, spv::Dim::Dim1D, false, true, false, 2, format);
    case TextureType::Color2D:
        return ctx.TypeImage(sampled_type, spv::Dim::Dim2D, false, false, false, 2, format);
    case TextureType::ColorArray2D:
        return ctx.TypeImage(sampled_type, spv::Dim::Dim2D, false, true, false, 2, format);
    case TextureType::Color3D:
        return ctx.TypeImage(sampled_type, spv::Dim::Dim3D, false, false, false, 2, format);
    case TextureType::Buffer:
        throw NotImplementedException("Image buffer");
    default:
        break;
    }
    throw InvalidArgument("Invalid texture type {}", desc.type);
}

Id DefineVariable(EmitContext& ctx, Id type, std::optional<spv::BuiltIn> builtin,
                  spv::StorageClass storage_class, std::optional<Id> initializer = std::nullopt) {
    const Id pointer_type{ctx.TypePointer(storage_class, type)};
    const Id id{ctx.AddGlobalVariable(pointer_type, storage_class, initializer)};
    if (builtin) {
        ctx.Decorate(id, spv::Decoration::BuiltIn, *builtin);
    }
    ctx.interfaces.push_back(id);
    return id;
}

u32 NumVertices(InputTopology input_topology) {
    switch (input_topology) {
    case InputTopology::Points:
        return 1;
    case InputTopology::Lines:
        return 2;
    case InputTopology::LinesAdjacency:
        return 4;
    case InputTopology::Triangles:
        return 3;
    case InputTopology::TrianglesAdjacency:
        return 6;
    }
    throw InvalidArgument("Invalid input topology {}", input_topology);
}

Id DefineInput(EmitContext& ctx, Id type, bool per_invocation,
               std::optional<spv::BuiltIn> builtin = std::nullopt) {
    switch (ctx.stage) {
    case Stage::TessellationControl:
    case Stage::TessellationEval:
        if (per_invocation) {
            type = ctx.TypeArray(type, ctx.Const(32u));
        }
        break;
    case Stage::Geometry:
        if (per_invocation) {
            const u32 num_vertices{NumVertices(ctx.runtime_info.input_topology)};
            type = ctx.TypeArray(type, ctx.Const(num_vertices));
        }
        break;
    default:
        break;
    }
    return DefineVariable(ctx, type, builtin, spv::StorageClass::Input);
}

Id DefineOutput(EmitContext& ctx, Id type, std::optional<u32> invocations,
                std::optional<spv::BuiltIn> builtin = std::nullopt,
                std::optional<Id> initializer = std::nullopt) {
    if (invocations && ctx.stage == Stage::TessellationControl) {
        type = ctx.TypeArray(type, ctx.Const(*invocations));
    }
    return DefineVariable(ctx, type, builtin, spv::StorageClass::Output, initializer);
}

void DefineGenericOutput(EmitContext& ctx, size_t index, std::optional<u32> invocations) {
    static constexpr std::string_view swizzle{"xyzw"};
    const size_t base_attr_index{static_cast<size_t>(IR::Attribute::Generic0X) + index * 4};
    u32 element{0};
    while (element < 4) {
        const u32 remainder{4 - element};
        const TransformFeedbackVarying* xfb_varying{};
        const size_t xfb_varying_index{base_attr_index + element};
        if (xfb_varying_index < ctx.runtime_info.xfb_count) {
            xfb_varying = &ctx.runtime_info.xfb_varyings[xfb_varying_index];
            xfb_varying = xfb_varying->components > 0 ? xfb_varying : nullptr;
        }
        const u32 num_components{xfb_varying ? xfb_varying->components : remainder};

        const Id id{DefineOutput(ctx, ctx.F32[num_components], invocations)};
        ctx.Decorate(id, spv::Decoration::Location, static_cast<u32>(index));
        if (element > 0) {
            ctx.Decorate(id, spv::Decoration::Component, element);
        }
        if (xfb_varying) {
            ctx.Decorate(id, spv::Decoration::XfbBuffer, xfb_varying->buffer);
            ctx.Decorate(id, spv::Decoration::XfbStride, xfb_varying->stride);
            ctx.Decorate(id, spv::Decoration::Offset, xfb_varying->offset);
            if (ctx.stage == Stage::Geometry && xfb_varying->stream != 0) {
                ctx.Decorate(id, spv::Decoration::Stream, xfb_varying->stream);
            }
        }
        if (num_components < 4 || element > 0) {
            const std::string_view subswizzle{swizzle.substr(element, num_components)};
            ctx.Name(id, fmt::format("out_attr{}_{}", index, subswizzle));
        } else {
            ctx.Name(id, fmt::format("out_attr{}", index));
        }
        const GenericElementInfo info{
            .id = id,
            .first_element = element,
            .num_components = num_components,
        };
        std::fill_n(ctx.output_generics[index].begin() + element, num_components, info);
        element += num_components;
    }
}

Id GetAttributeType(EmitContext& ctx, AttributeType type) {
    switch (type) {
    case AttributeType::Float:
        return ctx.F32[4];
    case AttributeType::SignedInt:
        return ctx.TypeVector(ctx.TypeInt(32, true), 4);
    case AttributeType::UnsignedInt:
        return ctx.U32[4];
    case AttributeType::SignedScaled:
        return ctx.profile.support_scaled_attributes ? ctx.F32[4]
                                                     : ctx.TypeVector(ctx.TypeInt(32, true), 4);
    case AttributeType::UnsignedScaled:
        return ctx.profile.support_scaled_attributes ? ctx.F32[4] : ctx.U32[4];
    case AttributeType::Disabled:
        break;
    }
    throw InvalidArgument("Invalid attribute type {}", type);
}

InputGenericInfo GetAttributeInfo(EmitContext& ctx, AttributeType type, Id id) {
    switch (type) {
    case AttributeType::Float:
        return InputGenericInfo{id, ctx.input_f32, ctx.F32[1], InputGenericLoadOp::None};
    case AttributeType::UnsignedInt:
        return InputGenericInfo{id, ctx.input_u32, ctx.U32[1], InputGenericLoadOp::Bitcast};
    case AttributeType::SignedInt:
        return InputGenericInfo{id, ctx.input_s32, ctx.TypeInt(32, true),
                                InputGenericLoadOp::Bitcast};
    case AttributeType::SignedScaled:
        return ctx.profile.support_scaled_attributes
                   ? InputGenericInfo{id, ctx.input_f32, ctx.F32[1], InputGenericLoadOp::None}
                   : InputGenericInfo{id, ctx.input_s32, ctx.TypeInt(32, true),
                                      InputGenericLoadOp::SToF};
    case AttributeType::UnsignedScaled:
        return ctx.profile.support_scaled_attributes
                   ? InputGenericInfo{id, ctx.input_f32, ctx.F32[1], InputGenericLoadOp::None}
                   : InputGenericInfo{id, ctx.input_u32, ctx.U32[1], InputGenericLoadOp::UToF};
    case AttributeType::Disabled:
        return InputGenericInfo{};
    }
    throw InvalidArgument("Invalid attribute type {}", type);
}

std::string_view StageName(Stage stage) {
    switch (stage) {
    case Stage::VertexA:
        return "vs_a";
    case Stage::VertexB:
        return "vs";
    case Stage::TessellationControl:
        return "tcs";
    case Stage::TessellationEval:
        return "tes";
    case Stage::Geometry:
        return "gs";
    case Stage::Fragment:
        return "fs";
    case Stage::Compute:
        return "cs";
    case Stage::Task:
        return "ts";
    case Stage::Mesh:
        return "ms";
    }
    throw InvalidArgument("Invalid stage {}", stage);
}

template <typename... Args>
void Name(EmitContext& ctx, Id object, std::string_view format_str, Args&&... args) {
    ctx.Name(object, fmt::format(fmt::runtime(format_str), StageName(ctx.stage),
                                 std::forward<Args>(args)...)
                         .c_str());
}

void DefineConstBuffers(EmitContext& ctx, const Info& info, Id UniformDefinitions::*member_type,
                        u32 binding, Id type, char type_char, u32 element_size) {
    const Id array_type{ctx.TypeArray(type, ctx.Const(65536U / element_size))};
    ctx.Decorate(array_type, spv::Decoration::ArrayStride, element_size);

    const Id struct_type{ctx.TypeStruct(array_type)};
    Name(ctx, struct_type, "{}_cbuf_block_{}{}", ctx.stage, type_char, element_size * CHAR_BIT);
    ctx.Decorate(struct_type, spv::Decoration::Block);
    ctx.MemberName(struct_type, 0, "data");
    ctx.MemberDecorate(struct_type, 0, spv::Decoration::Offset, 0U);

    const Id struct_pointer_type{ctx.TypePointer(spv::StorageClass::Uniform, struct_type)};
    const Id uniform_type{ctx.TypePointer(spv::StorageClass::Uniform, type)};
    ctx.uniform_types.*member_type = uniform_type;

    for (const ConstantBufferDescriptor& desc : info.constant_buffer_descriptors) {
        const Id id{ctx.AddGlobalVariable(struct_pointer_type, spv::StorageClass::Uniform)};
        ctx.Decorate(id, spv::Decoration::Binding, binding);
        ctx.Decorate(id, spv::Decoration::DescriptorSet, ctx.descriptor_set);
        ctx.Name(id, fmt::format("c{}", desc.index));
        for (size_t i = 0; i < desc.count; ++i) {
            ctx.cbufs[desc.index + i].*member_type = id;
        }
        if (ctx.profile.supported_spirv >= 0x00010400) {
            ctx.interfaces.push_back(id);
        }
        binding += desc.count;
    }
}

void DefineSsbos(EmitContext& ctx, StorageTypeDefinition& type_def,
                 Id StorageDefinitions::*member_type, const Info& info, u32 binding, Id type,
                 u32 stride) {
    const Id array_type{ctx.TypeRuntimeArray(type)};
    ctx.Decorate(array_type, spv::Decoration::ArrayStride, stride);

    const Id struct_type{ctx.TypeStruct(array_type)};
    ctx.Decorate(struct_type, spv::Decoration::Block);
    ctx.MemberDecorate(struct_type, 0, spv::Decoration::Offset, 0U);
    if (info.requires_coherent_global_memory) {
        ctx.MemberDecorate(struct_type, 0, spv::Decoration::Coherent);
    }

    const Id struct_pointer{ctx.TypePointer(spv::StorageClass::StorageBuffer, struct_type)};
    type_def.array = struct_pointer;
    type_def.element = ctx.TypePointer(spv::StorageClass::StorageBuffer, type);

    u32 index{};
    for (const StorageBufferDescriptor& desc : info.storage_buffers_descriptors) {
        const Id id{ctx.AddGlobalVariable(struct_pointer, spv::StorageClass::StorageBuffer)};
        ctx.Decorate(id, spv::Decoration::Binding, binding);
        ctx.Decorate(id, spv::Decoration::DescriptorSet, ctx.descriptor_set);
        ctx.Name(id, fmt::format("ssbo{}", index));
        if (ctx.profile.ssbo_nonwritable && ctx.stage != Stage::Compute && !desc.is_written &&
            !info.requires_coherent_global_memory) {
            ctx.Decorate(id, spv::Decoration::NonWritable); // DUFOLIUM_TEST_SSBO_NONWRITABLE
            // Use counter: the 1st, 2nd, 4th, 8th ... decorated buffer is logged.
            static std::atomic<u64> decorated{};
            const u64 count = decorated.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((count & (count - 1)) == 0) {
                LOG_INFO(Shader,
                         "DUFOLIUM_TEST_SSBO_NONWRITABLE: {} storage buffers decorated "
                         "NonWritable so far (stage {})",
                         count, static_cast<u32>(ctx.stage));
            }
        }
        if (ctx.profile.supported_spirv >= 0x00010400) {
            ctx.interfaces.push_back(id);
        }
        for (size_t i = 0; i < desc.count; ++i) {
            ctx.ssbos[index + i].*member_type = id;
        }
        index += desc.count;
        binding += desc.count;
    }
}

Id CasFunction(EmitContext& ctx, Operation operation, Id value_type) {
    const Id func_type{ctx.TypeFunction(value_type, value_type, value_type)};
    const Id func{ctx.OpFunction(value_type, spv::FunctionControlMask::MaskNone, func_type)};
    const Id op_a{ctx.OpFunctionParameter(value_type)};
    const Id op_b{ctx.OpFunctionParameter(value_type)};
    ctx.AddLabel();
    Id result{};
    switch (operation) {
    case Operation::Increment: {
        const Id pred{ctx.OpUGreaterThanEqual(ctx.U1, op_a, op_b)};
        const Id incr{ctx.OpIAdd(value_type, op_a, ctx.Constant(value_type, 1))};
        result = ctx.OpSelect(value_type, pred, ctx.u32_zero_value, incr);
        break;
    }
    case Operation::Decrement: {
        const Id lhs{ctx.OpIEqual(ctx.U1, op_a, ctx.Constant(value_type, 0u))};
        const Id rhs{ctx.OpUGreaterThan(ctx.U1, op_a, op_b)};
        const Id pred{ctx.OpLogicalOr(ctx.U1, lhs, rhs)};
        const Id decr{ctx.OpISub(value_type, op_a, ctx.Constant(value_type, 1))};
        result = ctx.OpSelect(value_type, pred, op_b, decr);
        break;
    }
    case Operation::FPAdd:
        result = ctx.OpFAdd(value_type, op_a, op_b);
        break;
    case Operation::FPMin:
        result = ctx.OpNMin(value_type, op_a, op_b);
        break;
    case Operation::FPMax:
        result = ctx.OpNMax(value_type, op_a, op_b);
        break;
    default:
        break;
    }
    ctx.OpReturnValue(result);
    ctx.OpFunctionEnd();
    return func;
}

Id CasLoop(EmitContext& ctx, Operation operation, Id array_pointer, Id element_pointer,
           Id value_type, spv::Scope scope) {
    const bool is_shared{scope == spv::Scope::Workgroup};
    const bool is_struct{!is_shared || ctx.uses_explicit_workgroup_layout};
    const Id cas_func{CasFunction(ctx, operation, value_type)};
    const Id zero{ctx.u32_zero_value};
    const Id scope_id{ctx.Const(static_cast<u32>(scope))};

    const Id loop_header{ctx.OpLabel()};
    const Id continue_block{ctx.OpLabel()};
    const Id merge_block{ctx.OpLabel()};
    const Id func_type{is_shared
                           ? ctx.TypeFunction(value_type, ctx.U32[1], value_type)
                           : ctx.TypeFunction(value_type, ctx.U32[1], value_type, array_pointer)};

    const Id func{ctx.OpFunction(value_type, spv::FunctionControlMask::MaskNone, func_type)};
    const Id index{ctx.OpFunctionParameter(ctx.U32[1])};
    const Id op_b{ctx.OpFunctionParameter(value_type)};
    const Id base{is_shared ? ctx.shared_memory_u32 : ctx.OpFunctionParameter(array_pointer)};
    ctx.AddLabel();
    // Each attempt expects the word the previous compare-exchange returned. A plain reload can
    // keep returning a stale copy (AMD), and the invocations that lost would never match again.
    const Id expected_var{ctx.AddLocalVariable(
        ctx.TypePointer(spv::StorageClass::Function, ctx.U32[1]), spv::StorageClass::Function)};
    const Id word_pointer{is_struct ? ctx.OpAccessChain(element_pointer, base, zero, index)
                                    : ctx.OpAccessChain(element_pointer, base, index)};
    ctx.OpStore(expected_var, ctx.OpLoad(ctx.U32[1], word_pointer));
    ctx.OpBranch(loop_header);
    ctx.AddLabel(loop_header);

    ctx.OpLoopMerge(merge_block, continue_block, spv::LoopControlMask::MaskNone);
    ctx.OpBranch(continue_block);

    ctx.AddLabel(continue_block);
    // The word holds a u32, an f32, an f16x2, or an f32x2 packed as two halves.
    const bool packed_half{value_type.value == ctx.F32[2].value};
    const bool is_u32{value_type.value == ctx.U32[1].value};
    const auto from_word{[&](Id word) {
        if (packed_half) {
            return ctx.OpUnpackHalf2x16(ctx.F32[2], word);
        }
        return is_u32 ? word : ctx.OpBitcast(value_type, word);
    }};
    const Id expected{ctx.OpLoad(ctx.U32[1], expected_var)};
    const Id new_value{ctx.OpFunctionCall(value_type, cas_func, from_word(expected), op_b)};
    const Id new_word{packed_half ? ctx.OpPackHalf2x16(ctx.U32[1], new_value)
                      : is_u32    ? new_value
                                  : ctx.OpBitcast(ctx.U32[1], new_value)};
    const Id atomic_res{ctx.OpAtomicCompareExchange(ctx.U32[1], word_pointer, scope_id, zero, zero,
                                                    new_word, expected)};
    ctx.OpStore(expected_var, atomic_res);
    const Id success{ctx.OpIEqual(ctx.U1, atomic_res, expected)};
    ctx.OpBranchConditional(success, merge_block, loop_header);

    ctx.AddLabel(merge_block);
    ctx.OpReturnValue(from_word(atomic_res));
    ctx.OpFunctionEnd();
    return func;
}

template <typename Desc>
std::string NameOf(Stage stage, const Desc& desc, std::string_view prefix) {
    if (desc.count > 1) {
        return fmt::format("{}_{}{}_{:02x}x{}", StageName(stage), prefix, desc.cbuf_index,
                           desc.cbuf_offset, desc.count);
    } else {
        return fmt::format("{}_{}{}_{:02x}", StageName(stage), prefix, desc.cbuf_index,
                           desc.cbuf_offset);
    }
}

Id DescType(EmitContext& ctx, Id sampled_type, Id pointer_type, u32 count) {
    if (count > 1) {
        const Id array_type{ctx.TypeArray(sampled_type, ctx.Const(count))};
        return ctx.TypePointer(spv::StorageClass::UniformConstant, array_type);
    } else {
        return pointer_type;
    }
}
} // Anonymous namespace

void VectorTypes::Define(Sirit::Module& sirit_ctx, Id base_type, std::string_view name) {
    defs[0] = sirit_ctx.Name(base_type, name);

    std::array<char, 6> def_name;
    for (int i = 1; i < 4; ++i) {
        const std::string_view def_name_view(
            def_name.data(),
            fmt::format_to_n(def_name.data(), def_name.size(), "{}x{}", name, i + 1).size);
        defs[static_cast<size_t>(i)] =
            sirit_ctx.Name(sirit_ctx.TypeVector(base_type, i + 1), def_name_view);
    }
}

EmitContext::EmitContext(const Profile& profile_, const RuntimeInfo& runtime_info_,
                         IR::Program& program, Bindings& bindings)
    : Sirit::Module(profile_.supported_spirv), profile{profile_}, runtime_info{runtime_info_},
      requires_coherent_global_memory{program.info.requires_coherent_global_memory},
      requires_coherent_image_memory{program.info.requires_coherent_image_memory},
      stage{program.stage}, descriptor_set{bindings.descriptor_set},
      texture_rescaling_index{bindings.texture_scaling_index},
      image_rescaling_index{bindings.image_scaling_index} {
    const bool is_unified{profile.unified_descriptor_binding};
    u32& uniform_binding{is_unified ? bindings.unified : bindings.uniform_buffer};
    u32& storage_binding{is_unified ? bindings.unified : bindings.storage_buffer};
    u32& texture_binding{is_unified ? bindings.unified : bindings.texture};
    u32& image_binding{is_unified ? bindings.unified : bindings.image};
    AddCapability(spv::Capability::Shader);
    DefineCommonTypes(program.info);
    DefineCommonConstants();
    DefineInterfaces(program);
    DefineMesh(program);
    DefineLocalMemory(program);
    DefineSharedMemory(program);
    DefineSharedMemoryFunctions(program);
    DefineConstantBuffers(program.info, uniform_binding);
    DefineConstantBufferIndirectFunctions(program.info);
    DefineStorageBuffers(program.info, storage_binding);
    DefineTextureBuffers(program.info, texture_binding);
    DefineImageBuffers(program.info, image_binding);
    DefineTextures(program.info, texture_binding, bindings.texture_scaling_index);
    DefineImages(program.info, image_binding, bindings.image_scaling_index);
    DefineRouteMissCounter(program, image_binding);
    DefineAttributeMemAccess(program.info);
    DefineWriteStorageCasLoopFunction(program.info);
    DefineNoteStorageWriteFunction(program.info);
    DefineGlobalMemoryFunctions(program);
    DefineMeshEmulationOutput();
    DefineRescalingInput(program.info);
    DefineRenderArea(program.info);
}

EmitContext::~EmitContext() = default;

Id EmitContext::Def(const IR::Value& value) {
    if (!value.IsImmediate()) {
        return value.InstRecursive()->Definition<Id>();
    }
    switch (value.Type()) {
    case IR::Type::Void:
        // Void instructions are used for optional arguments (e.g. texture offsets)
        // They are not meant to be used in the SPIR-V module
        return Id{};
    case IR::Type::U1:
        return value.U1() ? true_value : false_value;
    case IR::Type::U32:
        return Const(value.U32());
    case IR::Type::U64:
        return Constant(U64, value.U64());
    case IR::Type::F32:
        return Const(value.F32());
    case IR::Type::F64:
        return Constant(F64[1], value.F64());
    default:
        throw NotImplementedException("Immediate type {}", value.Type());
    }
}

Id EmitContext::BitOffset8(const IR::Value& offset) {
    if (offset.IsImmediate()) {
        return Const((offset.U32() % 4) * 8);
    }
    return OpBitwiseAnd(U32[1], OpShiftLeftLogical(U32[1], Def(offset), Const(3u)), Const(24u));
}

Id EmitContext::BitOffset16(const IR::Value& offset) {
    if (offset.IsImmediate()) {
        return Const(((offset.U32() / 2) % 2) * 16);
    }
    return OpBitwiseAnd(U32[1], OpShiftLeftLogical(U32[1], Def(offset), Const(3u)), Const(16u));
}

void EmitContext::DefineCommonTypes(const Info& info) {
    void_id = TypeVoid();

    U1 = Name(TypeBool(), "u1");

    F32.Define(*this, TypeFloat(32), "f32");
    U32.Define(*this, TypeInt(32, false), "u32");
    S32.Define(*this, TypeInt(32, true), "s32");

    private_u32 = Name(TypePointer(spv::StorageClass::Private, U32[1]), "private_u32");

    input_f32 = Name(TypePointer(spv::StorageClass::Input, F32[1]), "input_f32");
    input_u32 = Name(TypePointer(spv::StorageClass::Input, U32[1]), "input_u32");
    input_s32 = Name(TypePointer(spv::StorageClass::Input, TypeInt(32, true)), "input_s32");

    output_f32 = Name(TypePointer(spv::StorageClass::Output, F32[1]), "output_f32");
    output_u32 = Name(TypePointer(spv::StorageClass::Output, U32[1]), "output_u32");

    if (info.uses_int8 && profile.support_int8) {
        AddCapability(spv::Capability::Int8);
        U8 = Name(TypeInt(8, false), "u8");
        S8 = Name(TypeInt(8, true), "s8");
    }
    if (info.uses_int16 && profile.support_int16) {
        AddCapability(spv::Capability::Int16);
        U16 = Name(TypeInt(16, false), "u16");
        S16 = Name(TypeInt(16, true), "s16");
    }
    if (info.uses_int64 && profile.support_int64) {
        AddCapability(spv::Capability::Int64);
        U64 = Name(TypeInt(64, false), "u64");
    }
    if (info.uses_fp16) {
        AddCapability(spv::Capability::Float16);
        F16.Define(*this, TypeFloat(16), "f16");
    }
    if (info.uses_fp64) {
        AddCapability(spv::Capability::Float64);
        F64.Define(*this, TypeFloat(64), "f64");
    }
}

void EmitContext::DefineCommonConstants() {
    true_value = ConstantTrue(U1);
    false_value = ConstantFalse(U1);
    u32_zero_value = Const(0U);
    f32_zero_value = Const(0.0f);
}

void EmitContext::DefineInterfaces(const IR::Program& program) {
    DefineInputs(program);
    DefineOutputs(program);
}

namespace {
bool LocalMemoryClamp() {
    static const bool on = [] {
        const char* const value = std::getenv("DUFOLIUM_TEST_LOCAL_MEMORY_CLAMP");
        const bool enabled = value != nullptr && value[0] != '\0' && value[0] != '0';
        LOG_INFO(Shader, "Local memory clamp: {} (DUFOLIUM_TEST_LOCAL_MEMORY_CLAMP={})",
                 enabled ? "on, local memory indices clamped to one spare element" : "off",
                 value != nullptr ? value : "unset");
        return enabled;
    }();
    return on;
}

void NoteLocalMemoryClamped(u32 num_elements) {
    static std::atomic<u64> shaders{};
    const u64 count = shaders.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count <= 8 || (count & (count - 1)) == 0) {
        LOG_INFO(Shader,
                 "Local memory clamp: {} shaders translated with clamped local memory (this one "
                 "{} words) (DUFOLIUM_TEST_LOCAL_MEMORY_CLAMP)",
                 count, num_elements);
    }
}
} // Anonymous namespace

void EmitContext::DefineLocalMemory(const IR::Program& program) {
    if (program.local_memory_size == 0) {
        return;
    }
    const u32 num_elements{Common::DivCeil(program.local_memory_size, 4U)};
    const Id element_type{TypeStruct(U32[1])};
    // DUFOLIUM_TEST_LOCAL_MEMORY_CLAMP: one spare element takes the accesses whose run-time
    // offset is past the array (undefined in SPIR-V), and every index is clamped to it.
    const bool clamp{LocalMemoryClamp()};
    const Id type{TypeArray(element_type, Const(clamp ? num_elements + 1 : num_elements))};
    if (clamp) {
        local_memory_spare = Const(num_elements);
        local_memory_clamped = true;
        NoteLocalMemoryClamped(num_elements);
    }
    const Id pointer{TypePointer(spv::StorageClass::Private, type)};
    local_memory = AddGlobalVariable(pointer, spv::StorageClass::Private);
    if (profile.supported_spirv >= 0x00010400) {
        interfaces.push_back(local_memory);
    }
}

void EmitContext::DefineSharedMemory(const IR::Program& program) {
    uses_explicit_workgroup_layout =
        profile.support_explicit_workgroup_layout &&
        (!program.info.uses_int8 || profile.support_workgroup_layout_8bit_access) &&
        (!program.info.uses_int16 || profile.support_workgroup_layout_16bit_access);
    if (program.shared_memory_size == 0) {
        return;
    }
    const auto make{[&](Id element_type, u32 element_size) {
        const u32 num_elements{Common::DivCeil(program.shared_memory_size, element_size)};
        const Id array_type{TypeArray(element_type, Const(num_elements))};
        Decorate(array_type, spv::Decoration::ArrayStride, element_size);

        const Id struct_type{TypeStruct(array_type)};
        MemberDecorate(struct_type, 0U, spv::Decoration::Offset, 0U);
        Decorate(struct_type, spv::Decoration::Block);

        const Id pointer{TypePointer(spv::StorageClass::Workgroup, struct_type)};
        const Id element_pointer{TypePointer(spv::StorageClass::Workgroup, element_type)};
        const Id variable{AddGlobalVariable(pointer, spv::StorageClass::Workgroup)};
        Decorate(variable, spv::Decoration::Aliased);
        interfaces.push_back(variable);

        return std::make_tuple(variable, element_pointer, pointer);
    }};
    if (uses_explicit_workgroup_layout) {
        AddExtension("SPV_KHR_workgroup_memory_explicit_layout");
        AddCapability(spv::Capability::WorkgroupMemoryExplicitLayoutKHR);
        if (program.info.uses_int8 && profile.support_int8) {
            AddCapability(spv::Capability::WorkgroupMemoryExplicitLayout8BitAccessKHR);
            std::tie(shared_memory_u8, shared_u8, std::ignore) = make(U8, 1);
        }
        if (program.info.uses_int16 && profile.support_int16) {
            AddCapability(spv::Capability::WorkgroupMemoryExplicitLayout16BitAccessKHR);
            std::tie(shared_memory_u16, shared_u16, std::ignore) = make(U16, 2);
        }
        if (program.info.uses_int64 && profile.support_int64) {
            std::tie(shared_memory_u64, shared_u64, std::ignore) = make(U64, 8);
        }
        std::tie(shared_memory_u32, shared_u32, shared_memory_u32_type) = make(U32[1], 4);
        std::tie(shared_memory_u32x2, shared_u32x2, std::ignore) = make(U32[2], 8);
        std::tie(shared_memory_u32x4, shared_u32x4, std::ignore) = make(U32[4], 16);
        return;
    }
    const u32 num_elements{Common::DivCeil(program.shared_memory_size, 4U)};
    const Id type{TypeArray(U32[1], Const(num_elements))};
    shared_memory_u32_type = TypePointer(spv::StorageClass::Workgroup, type);

    shared_u32 = TypePointer(spv::StorageClass::Workgroup, U32[1]);
    shared_memory_u32 = AddGlobalVariable(shared_memory_u32_type, spv::StorageClass::Workgroup);
    interfaces.push_back(shared_memory_u32);

    const Id func_type{TypeFunction(void_id, U32[1], U32[1])};
    const auto make_function{[&](u32 mask, u32 size) {
        const Id loop_header{OpLabel()};
        const Id continue_block{OpLabel()};
        const Id merge_block{OpLabel()};

        const Id func{OpFunction(void_id, spv::FunctionControlMask::MaskNone, func_type)};
        const Id offset{OpFunctionParameter(U32[1])};
        const Id insert_value{OpFunctionParameter(U32[1])};
        AddLabel();
        const Id expected_var{AddLocalVariable(TypePointer(spv::StorageClass::Function, U32[1]),
                                               spv::StorageClass::Function)};
        const Id word_offset{OpShiftRightArithmetic(U32[1], offset, Const(2U))};
        const Id shift_offset{OpShiftLeftLogical(U32[1], offset, Const(3U))};
        const Id bit_offset{OpBitwiseAnd(U32[1], shift_offset, Const(mask))};
        const Id count{Const(size)};
        const Id word_pointer{OpAccessChain(shared_u32, shared_memory_u32, word_offset)};
        OpStore(expected_var, OpLoad(U32[1], word_pointer));
        OpBranch(loop_header);

        AddLabel(loop_header);
        OpLoopMerge(merge_block, continue_block, spv::LoopControlMask::MaskNone);
        OpBranch(continue_block);

        AddLabel(continue_block);
        const Id old_value{OpLoad(U32[1], expected_var)};
        const Id new_value{OpBitFieldInsert(U32[1], old_value, insert_value, bit_offset, count)};
        const Id atomic_res{OpAtomicCompareExchange(U32[1], word_pointer, Const(1U), u32_zero_value,
                                                    u32_zero_value, new_value, old_value)};
        OpStore(expected_var, atomic_res);
        const Id success{OpIEqual(U1, atomic_res, old_value)};
        OpBranchConditional(success, merge_block, loop_header);

        AddLabel(merge_block);
        OpReturn();
        OpFunctionEnd();
        return func;
    }};
    if (program.info.uses_int8) {
        shared_store_u8_func = make_function(24, 8);
    }
    if (program.info.uses_int16) {
        shared_store_u16_func = make_function(16, 16);
    }
}

void EmitContext::DefineSharedMemoryFunctions(const IR::Program& program) {
    if (program.info.uses_shared_increment) {
        increment_cas_shared = CasLoop(*this, Operation::Increment, shared_memory_u32_type,
                                       shared_u32, U32[1], spv::Scope::Workgroup);
    }
    if (program.info.uses_shared_decrement) {
        decrement_cas_shared = CasLoop(*this, Operation::Decrement, shared_memory_u32_type,
                                       shared_u32, U32[1], spv::Scope::Workgroup);
    }
}

void EmitContext::DefineAttributeMemAccess(const Info& info) {
    const auto make_load{[&] {
        const bool is_array{stage == Stage::Geometry};
        const Id end_block{OpLabel()};
        const Id default_label{OpLabel()};

        const Id func_type_load{is_array ? TypeFunction(F32[1], U32[1], U32[1])
                                         : TypeFunction(F32[1], U32[1])};
        const Id func{OpFunction(F32[1], spv::FunctionControlMask::MaskNone, func_type_load)};
        const Id offset{OpFunctionParameter(U32[1])};
        const Id vertex{is_array ? OpFunctionParameter(U32[1]) : Id{}};

        AddLabel();
        const Id base_index{OpShiftRightArithmetic(U32[1], offset, Const(2U))};
        const Id masked_index{OpBitwiseAnd(U32[1], base_index, Const(3U))};
        const Id compare_index{OpShiftRightArithmetic(U32[1], base_index, Const(2U))};
        std::vector<Sirit::Literal> literals;
        std::vector<Id> labels;
        if (info.loads.AnyComponent(IR::Attribute::PositionX)) {
            literals.push_back(static_cast<u32>(IR::Attribute::PositionX) >> 2);
            labels.push_back(OpLabel());
        }
        const u32 base_attribute_value = static_cast<u32>(IR::Attribute::Generic0X) >> 2;
        for (u32 index = 0; index < static_cast<u32>(IR::NUM_GENERICS); ++index) {
            if (!info.loads.Generic(index)) {
                continue;
            }
            literals.push_back(base_attribute_value + index);
            labels.push_back(OpLabel());
        }
        OpSelectionMerge(end_block, spv::SelectionControlMask::MaskNone);
        OpSwitch(compare_index, default_label, literals, labels);
        AddLabel(default_label);
        OpReturnValue(Const(0.0f));
        size_t label_index{0};
        if (info.loads.AnyComponent(IR::Attribute::PositionX)) {
            AddLabel(labels[label_index]);
            const Id pointer{[&]() {
                if (need_input_position_indirect) {
                    if (is_array)
                        return OpAccessChain(input_f32, input_position, vertex, u32_zero_value,
                                             masked_index);
                    else
                        return OpAccessChain(input_f32, input_position, u32_zero_value,
                                             masked_index);
                } else {
                    if (is_array)
                        return OpAccessChain(input_f32, input_position, vertex, masked_index);
                    else
                        return OpAccessChain(input_f32, input_position, masked_index);
                }
            }()};
            const Id result{OpLoad(F32[1], pointer)};
            OpReturnValue(result);
            ++label_index;
        }
        for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
            if (!info.loads.Generic(index)) {
                continue;
            }
            AddLabel(labels[label_index]);
            const auto& generic{input_generics.at(index)};
            const Id generic_id{generic.id};
            if (!ValidId(generic_id)) {
                OpReturnValue(Const(0.0f));
                ++label_index;
                continue;
            }
            const Id pointer{
                is_array ? OpAccessChain(generic.pointer_type, generic_id, vertex, masked_index)
                         : OpAccessChain(generic.pointer_type, generic_id, masked_index)};
            const Id value{OpLoad(generic.component_type, pointer)};
            const Id result{[this, generic, value]() {
                switch (generic.load_op) {
                case InputGenericLoadOp::Bitcast:
                    return OpBitcast(F32[1], value);
                case InputGenericLoadOp::SToF:
                    return OpConvertSToF(F32[1], value);
                case InputGenericLoadOp::UToF:
                    return OpConvertUToF(F32[1], value);
                default:
                    return value;
                };
            }()};
            OpReturnValue(result);
            ++label_index;
        }
        AddLabel(end_block);
        OpUnreachable();
        OpFunctionEnd();
        return func;
    }};
    const auto make_store{[&] {
        const Id end_block{OpLabel()};
        const Id default_label{OpLabel()};

        const Id func_type_store{TypeFunction(void_id, U32[1], F32[1])};
        const Id func{OpFunction(void_id, spv::FunctionControlMask::MaskNone, func_type_store)};
        const Id offset{OpFunctionParameter(U32[1])};
        const Id store_value{OpFunctionParameter(F32[1])};
        AddLabel();
        const Id base_index{OpShiftRightArithmetic(U32[1], offset, Const(2U))};
        const Id masked_index{OpBitwiseAnd(U32[1], base_index, Const(3U))};
        const Id compare_index{OpShiftRightArithmetic(U32[1], base_index, Const(2U))};
        std::vector<Sirit::Literal> literals;
        std::vector<Id> labels;
        if (info.stores.AnyComponent(IR::Attribute::PositionX)) {
            literals.push_back(static_cast<u32>(IR::Attribute::PositionX) >> 2);
            labels.push_back(OpLabel());
        }
        const u32 base_attribute_value = static_cast<u32>(IR::Attribute::Generic0X) >> 2;
        for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
            if (!info.stores.Generic(index)) {
                continue;
            }
            literals.push_back(base_attribute_value + static_cast<u32>(index));
            labels.push_back(OpLabel());
        }
        if (info.stores.ClipDistances()) {
            if (profile.max_user_clip_distances >= 4) {
                literals.push_back(static_cast<u32>(IR::Attribute::ClipDistance0) >> 2);
                labels.push_back(OpLabel());
            }
            if (profile.max_user_clip_distances >= 8) {
                literals.push_back(static_cast<u32>(IR::Attribute::ClipDistance4) >> 2);
                labels.push_back(OpLabel());
            }
        }
        OpSelectionMerge(end_block, spv::SelectionControlMask::MaskNone);
        OpSwitch(compare_index, default_label, literals, labels);
        AddLabel(default_label);
        OpReturn();
        size_t label_index{0};
        if (info.stores.AnyComponent(IR::Attribute::PositionX)) {
            AddLabel(labels[label_index]);
            const Id pointer{OpAccessChain(output_f32, output_position, masked_index)};
            OpStore(pointer, store_value);
            OpReturn();
            ++label_index;
        }
        for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
            if (!info.stores.Generic(index)) {
                continue;
            }
            if (output_generics[index][0].num_components != 4) {
                throw NotImplementedException("Physical stores and transform feedbacks");
            }
            AddLabel(labels[label_index]);
            const Id generic_id{output_generics[index][0].id};
            const Id pointer{OpAccessChain(output_f32, generic_id, masked_index)};
            OpStore(pointer, store_value);
            OpReturn();
            ++label_index;
        }
        if (info.stores.ClipDistances()) {
            if (profile.max_user_clip_distances >= 4) {
                AddLabel(labels[label_index]);
                const Id pointer{OpAccessChain(output_f32, clip_distances, masked_index)};
                OpStore(pointer, store_value);
                OpReturn();
                ++label_index;
            }
            if (profile.max_user_clip_distances >= 8) {
                AddLabel(labels[label_index]);
                const Id fixed_index{OpIAdd(U32[1], masked_index, Const(4U))};
                const Id pointer{OpAccessChain(output_f32, clip_distances, fixed_index)};
                OpStore(pointer, store_value);
                OpReturn();
                ++label_index;
            }
        }
        AddLabel(end_block);
        OpUnreachable();
        OpFunctionEnd();
        return func;
    }};
    if (info.loads_indexed_attributes) {
        indexed_load_func = make_load();
    }
    if (info.stores_indexed_attributes) {
        indexed_store_func = make_store();
    }
}

void EmitContext::DefineNoteStorageWriteFunction(const Info& info) {
    if (info.write_extent_mask == 0 || info.write_extent_descriptor >= ssbos.size()) {
        return;
    }
    // The end rounded up to 64 bytes, and the atomic only when it grows the extent: most
    // invocations of a pass write below an end another one already reported.
    const Id ssbo{ssbos[info.write_extent_descriptor].U32};
    const Id func_type{TypeFunction(void_id, U32[1], U32[1])};
    const Id func{OpFunction(void_id, spv::FunctionControlMask::MaskNone, func_type)};
    const Id index{OpFunctionParameter(U32[1])};
    const Id end{OpFunctionParameter(U32[1])};
    AddLabel();
    const Id page_end{OpBitwiseAnd(U32[1], OpIAdd(U32[1], end, Const(63U)), Const(~63U))};
    const Id pointer{OpAccessChain(storage_types.U32.element, ssbo, u32_zero_value, index)};
    const Id current{OpLoad(U32[1], pointer)};
    const Id grows{OpUGreaterThan(U1, page_end, current)};
    const Id update_label{OpLabel()};
    const Id end_label{OpLabel()};
    OpSelectionMerge(end_label, spv::SelectionControlMask::MaskNone);
    OpBranchConditional(grows, update_label, end_label);
    AddLabel(update_label);
    OpAtomicUMax(U32[1], pointer, Const(static_cast<u32>(spv::Scope::Device)), u32_zero_value,
                 page_end);
    OpBranch(end_label);
    AddLabel(end_label);
    OpReturn();
    OpFunctionEnd();
    note_storage_write_func = func;
    write_extent_mask = info.write_extent_mask;
}

void EmitContext::NoteStorageWrite(const IR::Value& binding, const IR::Value& offset, u32 bytes) {
    if (write_extent_mask == 0 || !binding.IsImmediate()) {
        return;
    }
    const u32 index{binding.U32()};
    if (index >= 31 || ((write_extent_mask >> index) & 1) == 0) {
        return;
    }
    const Id end{offset.IsImmediate() ? Const(offset.U32() + bytes)
                                      : OpIAdd(U32[1], Def(offset), Const(bytes))};
    OpFunctionCall(void_id, note_storage_write_func, Const(index), end);
}

void EmitContext::DefineWriteStorageCasLoopFunction(const Info& info) {
    // Must match the conditions in EmitWriteStorage{U,S}{8,16}: the CAS loop is also used when
    // storage buffer 8/16-bit access or descriptor aliasing is unavailable (e.g. Qualcomm).
    const bool direct_int8{profile.support_int8 && profile.support_storage_buffer_8bit &&
                           profile.support_descriptor_aliasing};
    const bool direct_int16{profile.support_int16 && profile.support_storage_buffer_16bit &&
                            profile.support_descriptor_aliasing};
    if ((direct_int8 || !info.uses_int8) && (direct_int16 || !info.uses_int16)) {
        return;
    }

    AddCapability(spv::Capability::VariablePointersStorageBuffer);

    const Id ptr_type{TypePointer(spv::StorageClass::StorageBuffer, U32[1])};
    const Id func_type{TypeFunction(void_id, ptr_type, U32[1], U32[1], U32[1])};
    const Id func{OpFunction(void_id, spv::FunctionControlMask::MaskNone, func_type)};
    const Id pointer{OpFunctionParameter(ptr_type)};
    const Id value{OpFunctionParameter(U32[1])};
    const Id bit_offset{OpFunctionParameter(U32[1])};
    const Id bit_count{OpFunctionParameter(U32[1])};

    AddLabel();
    // Each attempt expects the word the previous compare-exchange returned (see CasLoop).
    const Id expected_var{
        AddLocalVariable(TypePointer(spv::StorageClass::Function, U32[1]), spv::StorageClass::Function)};
    OpStore(expected_var, OpLoad(U32[1], pointer));
    const Id scope_device{Const(1u)};
    const Id ordering_relaxed{u32_zero_value};
    const Id body_label{OpLabel()};
    const Id continue_label{OpLabel()};
    const Id endloop_label{OpLabel()};
    const Id beginloop_label{OpLabel()};
    OpBranch(beginloop_label);

    AddLabel(beginloop_label);
    OpLoopMerge(endloop_label, continue_label, spv::LoopControlMask::MaskNone);
    OpBranch(body_label);

    AddLabel(body_label);
    const Id expected_value{OpLoad(U32[1], expected_var)};
    const Id desired_value{OpBitFieldInsert(U32[1], expected_value, value, bit_offset, bit_count)};
    const Id actual_value{OpAtomicCompareExchange(U32[1], pointer, scope_device, ordering_relaxed,
                                                  ordering_relaxed, desired_value, expected_value)};
    OpStore(expected_var, actual_value);
    const Id store_successful{OpIEqual(U1, expected_value, actual_value)};
    OpBranchConditional(store_successful, endloop_label, continue_label);

    AddLabel(endloop_label);
    OpReturn();

    AddLabel(continue_label);
    OpBranch(beginloop_label);

    OpFunctionEnd();

    write_storage_cas_loop_func = func;
}

namespace {
/// PERF-21 mode 2: a pointer a global address may be built from, as a storage buffer descriptor
/// names it: the constant buffer slot (binding, byte offset) holding the pointer, and for a
/// pointer loaded from memory, its byte offset from the pointer in that slot (~0 otherwise).
struct RoutePointerKey {
    u32 binding;
    u32 offset;
    u32 indirect;
};

std::optional<std::pair<u32, u32>> ImmediateSlot(const IR::Inst* cbuf) {
    if (cbuf->Arg(0).IsImmediate() && cbuf->Arg(1).IsImmediate()) {
        return std::make_pair(cbuf->Arg(0).U32(), cbuf->Arg(1).U32());
    }
    return std::nullopt;
}

/// The slots the low word of a value may be read from directly: a slot, or the first word of a
/// slot pair.
std::optional<std::pair<u32, u32>> LowWordSlot(const IR::Value& value, int depth) {
    if (depth > 4 || value.IsImmediate()) {
        return std::nullopt;
    }
    const IR::Inst* const inst{value.InstRecursive()};
    switch (inst->GetOpcode()) {
    case IR::Opcode::GetCbufU32:
        return ImmediateSlot(inst);
    case IR::Opcode::CompositeExtractU32x2: {
        if (!inst->Arg(1).IsImmediate() || inst->Arg(1).U32() != 0 || inst->Arg(0).IsImmediate()) {
            return std::nullopt;
        }
        const IR::Inst* const pair{inst->Arg(0).InstRecursive()};
        if (pair->GetOpcode() == IR::Opcode::GetCbufU32x2) {
            return ImmediateSlot(pair);
        }
        if (pair->GetOpcode() == IR::Opcode::CompositeConstructU32x2) {
            return LowWordSlot(pair->Arg(0), depth + 1);
        }
        return std::nullopt;
    }
    default:
        return std::nullopt;
    }
}

void CollectLowWordKeys(const IR::Value& value, int depth, std::vector<RoutePointerKey>& keys);

/// A word read from a storage buffer at (slot pointer + k - binding base): an indirect pointer.
void CollectStorageWordKeys(const IR::Inst* load, std::vector<RoutePointerKey>& keys) {
    const IR::Value offset{load->Arg(1)};
    if (offset.IsImmediate()) {
        return;
    }
    const IR::Inst* const sub{offset.InstRecursive()};
    if (sub->GetOpcode() != IR::Opcode::ISub32 || sub->Arg(0).IsImmediate()) {
        return;
    }
    const IR::Inst* const add{sub->Arg(0).InstRecursive()};
    if (add->GetOpcode() != IR::Opcode::IAdd32) {
        return;
    }
    for (size_t side = 0; side < 2; ++side) {
        const IR::Value constant{add->Arg(1 - side)};
        if (!constant.IsImmediate()) {
            continue;
        }
        if (const auto slot{LowWordSlot(add->Arg(side), 0)}) {
            keys.push_back({slot->first, slot->second, constant.U32()});
        }
    }
}

void CollectLowWordKeys(const IR::Value& value, int depth, std::vector<RoutePointerKey>& keys) {
    if (depth > 8 || value.IsImmediate()) {
        return;
    }
    const IR::Inst* const inst{value.InstRecursive()};
    switch (inst->GetOpcode()) {
    case IR::Opcode::GetCbufU32:
        if (const auto slot{ImmediateSlot(inst)}) {
            keys.push_back({slot->first, slot->second, ~0U});
        }
        return;
    case IR::Opcode::LoadStorage32:
        CollectStorageWordKeys(inst, keys);
        return;
    case IR::Opcode::CompositeExtractU32x2: {
        if (!inst->Arg(1).IsImmediate() || inst->Arg(1).U32() != 0 || inst->Arg(0).IsImmediate()) {
            return;
        }
        const IR::Inst* const pair{inst->Arg(0).InstRecursive()};
        if (pair->GetOpcode() == IR::Opcode::GetCbufU32x2) {
            if (const auto slot{ImmediateSlot(pair)}) {
                keys.push_back({slot->first, slot->second, ~0U});
            }
        } else if (pair->GetOpcode() == IR::Opcode::LoadStorage64) {
            CollectStorageWordKeys(pair, keys);
        } else if (pair->GetOpcode() == IR::Opcode::CompositeConstructU32x2) {
            CollectLowWordKeys(pair->Arg(0), depth + 1, keys);
        }
        return;
    }
    case IR::Opcode::IAdd32:
        CollectLowWordKeys(inst->Arg(0), depth + 1, keys);
        CollectLowWordKeys(inst->Arg(1), depth + 1, keys);
        return;
    default:
        return;
    }
}

/// The pointers a global access's 64-bit address may be built from.
void CollectAddressKeys(const IR::Value& value, int depth, std::vector<RoutePointerKey>& keys) {
    if (depth > 8 || value.IsImmediate()) {
        return;
    }
    const IR::Inst* const inst{value.InstRecursive()};
    switch (inst->GetOpcode()) {
    case IR::Opcode::IAdd64:
        CollectAddressKeys(inst->Arg(0), depth + 1, keys);
        CollectAddressKeys(inst->Arg(1), depth + 1, keys);
        return;
    case IR::Opcode::PackUint2x32: {
        if (inst->Arg(0).IsImmediate()) {
            return;
        }
        const IR::Inst* const pair{inst->Arg(0).InstRecursive()};
        if (pair->GetOpcode() == IR::Opcode::GetCbufU32x2) {
            if (const auto slot{ImmediateSlot(pair)}) {
                keys.push_back({slot->first, slot->second, ~0U});
            }
        } else if (pair->GetOpcode() == IR::Opcode::LoadStorage64) {
            CollectStorageWordKeys(pair, keys);
        } else if (pair->GetOpcode() == IR::Opcode::CompositeConstructU32x2) {
            CollectLowWordKeys(pair->Arg(0), depth + 1, keys);
        }
        return;
    }
    default:
        return;
    }
}
} // Anonymous namespace

std::optional<size_t> EmitContext::GlobalRouteCandidate(const IR::Inst& inst) const {
    if (gmem_info == nullptr || inst.NumArgs() == 0) {
        return std::nullopt;
    }
    std::vector<RoutePointerKey> keys;
    CollectAddressKeys(inst.Arg(0), 0, keys);
    const auto& descriptors{gmem_info->storage_buffers_descriptors};
    for (const RoutePointerKey& key : keys) {
        for (size_t index = 0; index < descriptors.size(); ++index) {
            const auto& desc{descriptors[index]};
            if (desc.cbuf_index == key.binding && desc.cbuf_offset == key.offset &&
                desc.indirect_offset == key.indirect) {
                return index;
            }
        }
    }
    return std::nullopt;
}
Id EmitContext::GlobalHelperVariant(Id function) const {
    if (gmem_access_variant.empty() || gmem_current_inst == nullptr) {
        return function;
    }
    const auto variant{gmem_access_variant.find(gmem_current_inst)};
    if (variant == gmem_access_variant.end()) {
        return function;
    }
    const auto& funcs{gmem_variant_funcs[variant->second]};
    const auto found{funcs.find(function.value)};
    return found != funcs.end() ? found->second : function;
}

std::vector<Id> EmitContext::GlobalHelperArgs(std::initializer_list<Id> args) const {
    std::vector<Id> all(args);
    all.insert(all.end(), gmem_route_args.begin(), gmem_route_args.end());
    // In main, each call passes the route hint of the candidate its address is built from.
    if (!gmem_route_hints.empty() && gmem_current_inst != nullptr) {
        const auto candidate{GlobalRouteCandidate(*gmem_current_inst)};
        if (candidate && *candidate < gmem_route_hints.size() &&
            Sirit::ValidId(gmem_route_hints[*candidate][0])) {
            const auto& hint{gmem_route_hints[*candidate]};
            std::copy(hint.begin(), hint.end(), all.end() - 3);
        }
    }
    return all;
}
/// Defines the functions that route global memory accesses and atomics to the storage buffer
/// holding the address at run time.
void EmitContext::DefineGlobalMemoryFunctions(const IR::Program& program) {
    const Info& info{program.info};
    if (!info.uses_global_memory || !profile.support_int64) {
        return;
    }
    using DefPtr = Id StorageDefinitions::*;
    const Id zero{u32_zero_value};
    // A candidate buffer's base address, read from its constant buffer (or through the buffer
    // bound for the constant buffer pointer, for a pointer loaded from memory).
    const auto candidate_base{[this, zero](const Info& program_info, size_t index) -> Id {
        const u64 ssbo_align_mask{~(profile.min_ssbo_alignment - 1U)};
        const auto& ssbo{program_info.storage_buffers_descriptors[index]};
        const Id words{
            EmitGetCbufU32x2(*this, IR::Value{ssbo.cbuf_index}, IR::Value{ssbo.cbuf_offset})};
        if (ssbo.indirect_offset == ~0U) {
            return OpBitwiseAnd(U64, OpBitcast(U64, words), Constant(U64, ssbo_align_mask));
        }
        // The pointer is read through the buffer bound for the constant buffer pointer.
        const auto holder{std::ranges::find_if(
            program_info.storage_buffers_descriptors, [&ssbo](const auto& desc) {
                return desc.cbuf_index == ssbo.cbuf_index && desc.cbuf_offset == ssbo.cbuf_offset &&
                       desc.indirect_offset == ~0U;
            })};
        if (holder == program_info.storage_buffers_descriptors.end()) {
            return Constant(U64, ~u64{0});
        }
        const size_t holder_index{static_cast<size_t>(
            std::distance(program_info.storage_buffers_descriptors.begin(), holder))};
        const Id holder_low{OpCompositeExtract(U32[1], words, 0U)};
        const Id byte{OpIAdd(U32[1],
                             OpBitwiseAnd(U32[1], holder_low,
                                          Const(static_cast<u32>(profile.min_ssbo_alignment - 1))),
                             Const(ssbo.indirect_offset))};
        const Id word_index{OpShiftRightLogical(U32[1], byte, Const(2U))};
        const Id storage{ssbos[holder_index].U32};
        const auto load_word{[&](Id word) {
            return OpLoad(U32[1], OpAccessChain(storage_types.U32.element, storage, zero, word));
        }};
        const Id pointer_words{OpCompositeConstruct(
            U32[2], load_word(word_index), load_word(OpIAdd(U32[1], word_index, Const(1U))))};
        const Id pointer{
            OpBitwiseAnd(U64, OpBitcast(U64, pointer_words), Constant(U64, ssbo_align_mask))};
        return pointer;
    }};
    // PERF-20 (DUFOLIUM_PERF_HOIST_GMEM_ROUTES): every candidate's base (and, for NVN
    // descriptors, its end) is computed once, as SSA values in the entry block after the
    // Prologue, and passed to every routed helper as extra U64 parameters (route_slots order),
    // so the helpers stop recomputing them per access. Constant buffers can't change in a draw. A
    // pointer loaded from memory (indirect) is hoisted only when the program writes no storage
    // buffer or image, so nothing in it can change the pointer words after the entry block. Needs
    // the program's Prologue at the top of the entry block.
    // PERF-21b caps: past these candidate counts, a program keeps today's per-access code (the
    // extra helper parameters and the prologue's sort grow with them).
    static constexpr size_t MaxHoistedCandidates = 32;
    static constexpr size_t MaxSortedCandidates = 16;
    const size_t num_candidates{info.storage_buffers_descriptors.size()};
    if (profile.hoist_global_memory_routes && num_candidates > MaxHoistedCandidates) {
        LOG_INFO(Shader,
                 "Hoisted global memory routes (PERF-20): skipped, {} candidates (cap {})",
                 num_candidates, MaxHoistedCandidates);
    }
    const bool hoist_routes{[&] {
        if (!profile.hoist_global_memory_routes || num_candidates > MaxHoistedCandidates ||
            program.syntax_list.empty() ||
            program.syntax_list.front().type != IR::AbstractSyntaxNode::Type::Block) {
            return false;
        }
        for (const IR::Inst& inst : program.syntax_list.front().data.block->Instructions()) {
            const IR::Opcode opcode{inst.GetOpcode()};
            if (opcode == IR::Opcode::Prologue) {
                return true;
            }
            if (opcode != IR::Opcode::Phi && opcode != IR::Opcode::Identity &&
                opcode != IR::Opcode::Void) {
                return false;
            }
        }
        return false;
    }()};
    // The hoisted values as the function being defined sees them (its parameters), by
    // descriptor; invalid when not hoisted.
    std::vector<Id> hoisted_base;
    std::vector<Id> hoisted_end;
    // (descriptor index, end) per extra parameter.
    std::vector<std::pair<size_t, bool>> route_slots;
    // PERF-21 (DUFOLIUM_PERF_SHARE_GMEM_ROUTES): with every candidate base hoisted (native
    // bounds, select routing), the prologue also sorts the bases once, and a routed access takes
    // the last sorted base at or below its address: one compare and two selects a candidate
    // instead of a subtraction, two compares, an and and two selects, and the element index from
    // the chosen base once instead of once a candidate. The parameters as the function being
    // defined sees them, in sorted order.
    // PERF-22: the descriptors the helper being defined routes among (bit per index; all bits for
    // the shared helpers, whose route takes every descriptor).
    u64 route_mask{~u64{0}};
    // DUFOLIUM_ROUTE_MISS_LOG: the variant (index into variant_masks) of the helper being defined.
    size_t route_variant{};
    bool share_routes{};
    std::vector<Id> sorted_base;
    std::vector<Id> sorted_index;
    // PERF-21 mode 2: the call's route hint (route, lo, hi), as the helper being defined sees it.
    bool route_hints{};
    Id hint_route{};
    Id hint_lo{};
    Id hint_hi{};
    if (hoist_routes) {
        const auto& descriptors{info.storage_buffers_descriptors};
        const auto written{[](const auto& desc) { return desc.is_written; }};
        // PERF-20c: any instruction that writes memory, so a program whose descriptors are
        // marked written but that never stores (its write helpers go uncalled) hoists its
        // indirect pointers too. Nothing else in a program can change the pointer words.
        const auto writes_by_instructions{[&] {
            for (const IR::Block* const block : program.blocks) {
                for (const IR::Inst& inst : block->Instructions()) {
                    // PERF-21b: the explicit list, checked against every opcode with side
                    // effects at compile time (memory_effects.h).
                    if (IR::OpcodeWritesStorageMemory(inst.GetOpcode())) {
                        return true;
                    }
                }

            }
            return false;
        }};
        const bool writes_memory{profile.hoist_global_memory_by_instructions
                                     ? writes_by_instructions()
                                     : std::ranges::any_of(descriptors, written) ||
                                           std::ranges::any_of(info.image_descriptors, written) ||
                                           std::ranges::any_of(info.image_buffer_descriptors,
                                                               written)};
        hoisted_base.resize(descriptors.size());
        hoisted_end.resize(descriptors.size());
        for (size_t index = 0; index < descriptors.size(); ++index) {
            if (descriptors[index].indirect_offset != ~0U && writes_memory) {
                continue;
            }
            route_slots.emplace_back(index, false);
            if (!info.native_global_bounds &&
                UsesNvnStorageDescriptor(info, descriptors[index])) {
                route_slots.emplace_back(index, true);
            }
        }
        const size_t hoisted_bases{static_cast<size_t>(std::ranges::count_if(
            route_slots, [](const auto& slot) { return !slot.second; }))};
        share_routes = profile.share_global_memory_routes && info.native_global_bounds &&
                       profile.select_global_memory_buffer && descriptors.size() >= 2 &&
                       descriptors.size() <= MaxSortedCandidates &&
                       hoisted_bases == descriptors.size();
        if (profile.share_global_memory_routes && info.native_global_bounds &&
            descriptors.size() > MaxSortedCandidates) {
            LOG_INFO(Shader,
                     "Shared global memory routes (PERF-21): skipped, {} candidates (cap {})",
                     descriptors.size(), MaxSortedCandidates);
        }
        if (share_routes) {
            sorted_base.resize(descriptors.size());
            sorted_index.resize(descriptors.size());
            size_t routed{};
            for (const IR::Block* const block : program.blocks) {
                for (const IR::Inst& inst : block->Instructions()) {
                    const std::string_view name{IR::NameOf(inst.GetOpcode())};
                    routed += name.starts_with("LoadGlobal") || name.starts_with("WriteGlobal") ||
                                      name.starts_with("GlobalAtomic")
                                  ? 1
                                  : 0;
                }
            }
            LOG_INFO(Shader,
                     "Shared global memory routes (PERF-21): {} routed accesses, {} candidate "
                     "bases sorted once per invocation",
                     routed, descriptors.size());
        }
        // PERF-21 mode 2: the accesses whose address is built from a candidate's own pointer.
        std::vector<bool> hinted(descriptors.size());
        if (share_routes && profile.share_global_memory_fast_path) {
            gmem_info = &program.info;
            size_t routed{};
            size_t matched{};
            for (const IR::Block* const block : program.blocks) {
                for (const IR::Inst& inst : block->Instructions()) {
                    const std::string_view name{IR::NameOf(inst.GetOpcode())};
                    if (!name.starts_with("LoadGlobal") && !name.starts_with("WriteGlobal") &&
                        !name.starts_with("GlobalAtomic")) {
                        continue;
                    }
                    ++routed;
                    if (const auto candidate{GlobalRouteCandidate(inst)}) {
                        ++matched;
                        hinted[*candidate] = true;
                    }
                }
            }
            route_hints = matched != 0;
            LOG_INFO(Shader,
                     "Shared global memory routes (PERF-21 mode 2): {} of {} routed accesses "
                     "built from {} candidate pointers",
                     matched, routed, std::count(hinted.begin(), hinted.end(), true));
            if (!route_hints) {
                gmem_info = nullptr;
            }
        }
        // In the entry block: the values the main function passes to the helpers.
        gmem_route_init = [this, candidate_base, &program_info = program.info, route_slots,
                           share_routes, route_hints, hinted] {
            gmem_route_args.clear();
            Id base{};
            std::vector<std::pair<Id, Id>> bases; // (base, descriptor index), by descriptor
            for (const auto& [index, is_end] : route_slots) {
                const auto& ssbo{program_info.storage_buffers_descriptors[index]};
                if (!is_end) {
                    base = candidate_base(program_info, index);
                    gmem_route_args.push_back(base);
                    bases.emplace_back(base, Const(static_cast<u32>(index)));
                    continue;
                }
                const Id size{EmitGetCbufU32(*this, IR::Value{ssbo.cbuf_index},
                                             IR::Value{ssbo.cbuf_offset + 8})};
                gmem_route_args.push_back(OpIAdd(U64, base, OpUConvert(U64, size)));
            }
            if (!share_routes) {
                return;
            }
            const std::vector<std::pair<Id, Id>> unsorted{bases};
            // Odd-even transposition sort: bases ascending, equal bases by descending descriptor
            // index, so the last one at or below an address is the lowest index among equals,
            // as the closest-base search picks.
            for (size_t round = 0; round < bases.size(); ++round) {
                for (size_t i = round % 2; i + 1 < bases.size(); i += 2) {
                    auto& [base_a, index_a] = bases[i];
                    auto& [base_b, index_b] = bases[i + 1];
                    const Id swap{OpLogicalOr(
                        U1, OpULessThan(U1, base_b, base_a),
                        OpLogicalAnd(U1, OpIEqual(U1, base_b, base_a),
                                     OpUGreaterThan(U1, index_b, index_a)))};
                    const Id low_base{OpSelect(U64, swap, base_b, base_a)};
                    const Id high_base{OpSelect(U64, swap, base_a, base_b)};
                    const Id low_index{OpSelect(U32[1], swap, index_b, index_a)};
                    const Id high_index{OpSelect(U32[1], swap, index_a, index_b)};
                    base_a = low_base;
                    base_b = high_base;
                    index_a = low_index;
                    index_b = high_index;
                }
            }
            for (const auto& entry : bases) {
                gmem_route_args.push_back(entry.first);
            }
            for (const auto& entry : bases) {
                gmem_route_args.push_back(entry.second);
            }
            if (!route_hints) {
                return;
            }
            // PERF-21 mode 2, per hinted candidate c: [base_c, the next base above it) routes to
            // the lowest descriptor index whose base equals base_c, as the closest-base search.
            gmem_route_hints.assign(unsorted.size(), {});
            for (size_t c = 0; c < unsorted.size(); ++c) {
                if (!hinted[c]) {
                    continue;
                }
                const Id base_c{unsorted[c].first};
                Id route_c{unsorted[c].second};
                for (size_t j = c; j-- > 0;) {
                    route_c = OpSelect(U32[1], OpIEqual(U1, unsorted[j].first, base_c),
                                       unsorted[j].second, route_c);
                }
                Id next{Constant(U64, ~u64{0})};
                for (size_t j = 0; j < unsorted.size(); ++j) {
                    if (j == c) {
                        continue;
                    }
                    const Id base_j{unsorted[j].first};
                    const Id closer{OpLogicalAnd(U1, OpUGreaterThan(U1, base_j, base_c),
                                                 OpULessThan(U1, base_j, next))};
                    next = OpSelect(U64, closer, base_j, next);
                }
                gmem_route_hints[c] = {route_c, base_c, next};
            }
            // The placeholder a call without a hint passes: an empty interval.
            gmem_route_args.push_back(Const(~0U));
            gmem_route_args.push_back(Constant(U64, u64{1}));
            gmem_route_args.push_back(Constant(U64, u64{0}));
        };
    }
    // PERF-20: declares the extra parameters of a helper being defined, after its own.
    const auto declare_route_params{[&] {
        if (route_slots.empty()) {
            return;
        }
        gmem_route_args.clear();
        for (const auto& [index, is_end] : route_slots) {
            const Id param{OpFunctionParameter(U64)};
            (is_end ? hoisted_end : hoisted_base)[index] = param;
            gmem_route_args.push_back(param);
        }
        if (share_routes) {
            for (Id& param : sorted_base) {
                param = OpFunctionParameter(U64);
                gmem_route_args.push_back(param);
            }
            for (Id& param : sorted_index) {
                param = OpFunctionParameter(U32[1]);
                gmem_route_args.push_back(param);
            }
        }
        if (route_hints) {
            hint_route = OpFunctionParameter(U32[1]);
            hint_lo = OpFunctionParameter(U64);
            hint_hi = OpFunctionParameter(U64);
            gmem_route_args.push_back(hint_route);
            gmem_route_args.push_back(hint_lo);
            gmem_route_args.push_back(hint_hi);
        }
    }};
    // PERF-20: a helper's function type, with the extra parameters.
    const auto helper_type{[&](Id return_type, std::vector<Id> params) {
        params.insert(params.end(), route_slots.size(), U64);
        if (share_routes) {
            params.insert(params.end(), sorted_base.size(), U64);
            params.insert(params.end(), sorted_index.size(), U32[1]);
        }
        if (route_hints) {
            params.push_back(U32[1]);
            params.push_back(U64);
            params.push_back(U64);
        }
        return TypeFunction(return_type, std::span<const Id>{params});
    }};
    // The buffer a routed access goes through can differ between invocations, so a pointer chosen
    // per invocation and the element pointers derived from it are NonUniform.
    const auto element{[&](Id pointer_type, Id ssbo, Id index) {
        const Id pointer{OpAccessChain(pointer_type, ssbo, zero, index)};
        if (non_uniform_ids.contains(ssbo.value)) {
            Decorate(pointer, spv::Decoration::NonUniform);
            non_uniform_ids.insert(pointer.value);
        }
        return pointer;
    }};
    // Load: no side effects. Write: stores and atomics. PerBuffer: the access needs a uniform
    // buffer pointer (atomics that call a storage buffer CAS loop function).
    enum class Routing { Load, Write, PerBuffer };
    // Routes the access to the candidate buffer that holds the address. NVIDIA inlines the helpers
    // at every access, and a chain of one selection per buffer hangs its Linux driver in the
    // a game programs of #619, with or without a return inside each branch. With
    // select_global_memory_buffer, OpSelect picks the buffer (a variable pointer) and the element
    // index, and one access goes through them: loads take no branch, and stores and atomics take
    // one for an address no buffer holds. Otherwise the access takes one branch per candidate
    // buffer, and every branch merges back so the helper returns once, from its last block.
    // PERF-22d: the most candidates an access routes among with branches (=4).
    static constexpr size_t MaxBranchCandidates{4};
    const auto define_body{[&](DefPtr ssbo_member, Id addr, const StorageTypeDefinition& type_def,
                               u32 shift, Id result_type, Id fallback, Routing routing,
                               auto&& callback) -> Id {
        const Id header_label{AddLabel()};
        const bool has_value{result_type.value != void_id.value};
        // PERF-39 (DUFOLIUM_PERF_GMEM_POISON_MISS=1, a test): a load of an access with its own
        // candidates that finds no buffer returns all ones (NaN as a float) instead of zero, so
        // a miss shows on screen.
        if (profile.global_memory_poison_miss && has_value && route_mask != ~u64{0} &&
            routing == Routing::Load) {
            fallback = OpNot(result_type, fallback);
        }
        // The candidate search from entry_label: its value and the block it ends in.
        const auto route_chain_plain{[&](Id entry_label) -> std::pair<Id, Id> {
        const size_t num_buffers{info.storage_buffers_descriptors.size()};
        // PERF-20: a hoisted candidate's base and end are parameters of the helper.
        const auto base_address{[&](size_t index) {
            if (hoist_routes && Sirit::ValidId(hoisted_base[index])) {
                return hoisted_base[index];
            }
            return candidate_base(info, index);
        }};
        // PERF-40 (DUFOLIUM_PERF_GMEM_LEAN=1, with ACCESS_CANDIDATES=1): a load with exactly one
        // candidate of its own skips the route: index = (low word of the address - low word of
        // the base) >> shift, one 32-bit subtract. An address outside the buffer gives an index
        // outside it, which robust buffer access keeps in bounds (PERF-39's poison showed none).
        if (profile.global_memory_lean && route_mask != ~u64{0} && routing == Routing::Load &&
            profile.select_global_memory_buffer && info.native_global_bounds &&
            num_buffers <= 64 && std::popcount(route_mask & ((num_buffers == 64)
                                                                 ? ~u64{0}
                                                                 : (u64{1} << num_buffers) - 1)) ==
                                     1) {
            const size_t index{static_cast<size_t>(std::countr_zero(route_mask))};
            const Id base{base_address(index)};
            const Id offset{OpISub(U32[1], OpUConvert(U32[1], addr), OpUConvert(U32[1], base))};
            const Id ssbo_id{ssbos[index].*ssbo_member};
            const Id ssbo_index{OpShiftRightLogical(U32[1], offset, Const(shift))};
            const Id result{
                callback(element(type_def.element, ssbo_id, ssbo_index), ssbo_id, ssbo_index)};
            return {has_value ? result : Id{}, entry_label};
        }
        std::vector<u32> candidates;
        std::vector<Id> bases;
        Id route{Const(~0U)};
        // PERF-21: the base the sorted route chose, for the element index.
        Id chosen_base{};
        // The block the route ends in (PERF-21 mode 2 branches).
        Id route_label{entry_label};
        if (share_routes && route_mask == ~u64{0} && routing != Routing::PerBuffer) {
            const auto sorted_route{[&] {
                // The last sorted base at or below the address: the closest one below it.
                Id sorted_route_value{Const(~0U)};
                Id sorted_chosen{Constant(U64, u64{0})};
                for (size_t k = 0; k < sorted_base.size(); ++k) {
                    const Id at_or_below{OpUGreaterThanEqual(U1, addr, sorted_base[k])};
                    sorted_route_value =
                        OpSelect(U32[1], at_or_below, sorted_index[k], sorted_route_value);
                    sorted_chosen = OpSelect(U64, at_or_below, sorted_base[k], sorted_chosen);
                }
                return std::make_pair(sorted_route_value, sorted_chosen);
            }};
            if (!Sirit::ValidId(hint_route)) {
                std::tie(route, chosen_base) = sorted_route();
            } else {
                // PERF-21 mode 2: the caller's interval [hint_lo, hint_hi) routes to hint_route
                // whole (no other base inside it). Inside it, no search; else the sorted one.
                const Id in_range{OpLogicalAnd(U1, OpUGreaterThanEqual(U1, addr, hint_lo),
                                               OpULessThan(U1, addr, hint_hi))};
                const Id fast_label{OpLabel()};
                const Id slow_label{OpLabel()};
                const Id merge_label{OpLabel()};
                OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
                OpBranchConditional(in_range, fast_label, slow_label);
                AddLabel(fast_label);
                OpBranch(merge_label);
                AddLabel(slow_label);
                const auto [slow_route, slow_chosen] = sorted_route();
                OpBranch(merge_label);
                AddLabel(merge_label);
                route = OpPhi(U32[1], hint_route, fast_label, slow_route, slow_label);
                chosen_base = OpPhi(U64, hint_lo, fast_label, slow_chosen, slow_label);
                route_label = merge_label;
            }
            for (size_t index = 0; index < num_buffers; ++index) {
                candidates.push_back(static_cast<u32>(index));
                bases.push_back(base_address(index)); // A parameter: no instruction
            }
        } else if (info.native_global_bounds) {
            // Native pointers carry no NVN size word. The address belongs to the candidate buffer
            // whose base is the closest one at or below it (bounds come from the binding).
            Id best_distance{Constant(U64, ~u64{0})};
            for (size_t index = 0; index < num_buffers; ++index) {
                if (index < 64 && ((route_mask >> index) & 1) == 0) {
                    continue; // PERF-22: not one of this access's candidates
                }
                const Id base{base_address(index)};
                const Id distance{OpISub(U64, addr, base)};
                const Id better{OpLogicalAnd(U1, OpUGreaterThanEqual(U1, addr, base),
                                             OpULessThan(U1, distance, best_distance))};
                best_distance = OpSelect(U64, better, distance, best_distance);
                route = OpSelect(U32[1], better, Const(static_cast<u32>(index)), route);
                candidates.push_back(static_cast<u32>(index));
                bases.push_back(base);
            }
        } else {
            std::vector<Id> holds;
            for (size_t index = 0; index < num_buffers; ++index) {
                if (!UsesNvnStorageDescriptor(info, info.storage_buffers_descriptors[index]) ||
                    (index < 64 && ((route_mask >> index) & 1) == 0)) {
                    continue;
                }
                const auto& ssbo{info.storage_buffers_descriptors[index]};
                const Id ssbo_addr{base_address(index)};
                const Id ssbo_end{[&] {
                    if (hoist_routes && Sirit::ValidId(hoisted_end[index])) {
                        return hoisted_end[index];
                    }
                    const Id size{EmitGetCbufU32(*this, IR::Value{ssbo.cbuf_index},
                                                 IR::Value{ssbo.cbuf_offset + 8})};
                    return OpIAdd(U64, ssbo_addr, OpUConvert(U64, size));
                }()};
                holds.push_back(OpLogicalAnd(U1, OpUGreaterThanEqual(U1, addr, ssbo_addr),
                                             OpULessThan(U1, addr, ssbo_end)));
                candidates.push_back(static_cast<u32>(index));
                bases.push_back(ssbo_addr);
            }
            // The first buffer that holds the address wins.
            for (size_t i = holds.size(); i-- > 0;) {
                route = OpSelect(U32[1], holds[i], Const(candidates[i]), route);
            }
        }
        // PERF-22d (DUFOLIUM_PERF_GMEM_ACCESS_CANDIDATES=4): an access with a few candidates of
        // its own (its pointer's buffer plus the holder it was loaded through, =2's sets) takes
        // one branch per candidate, each through a uniform buffer pointer, instead of the
        // NonUniform select, which Turnip lowers to a per-lane loop and which cost =2 all of =1's
        // gain. Lanes split only where their addresses really fall in different buffers.
        const bool few_branches{profile.global_memory_access_candidates_branches &&
                                route_mask != ~u64{0} && candidates.size() >= 2 &&
                                candidates.size() <= MaxBranchCandidates};
        // PERF-22e (=5): a load with a few candidates reads every candidate through its own
        // uniform pointer (index 0 where not routed) and selects the routed result. No branch and
        // no NonUniform, so ir3 can still issue the loads back to back the way it does for =1.
        // Stores and atomics keep =4's branches (the hoisted programs write nothing).
        if (few_branches && routing == Routing::Load && profile.global_memory_access_candidates_dual &&
            profile.select_global_memory_buffer) {
            Id value{fallback};
            for (size_t i = 0; i < candidates.size(); ++i) {
                const Id routed{OpIEqual(U1, route, Const(candidates[i]))};
                const Id ssbo_id{ssbos[candidates[i]].*ssbo_member};
                const Id offset{OpUConvert(U32[1], OpISub(U64, addr, bases[i]))};
                const Id ssbo_index{OpSelect(
                    U32[1], routed, OpShiftRightLogical(U32[1], offset, Const(shift)), zero)};
                const Id result{callback(element(type_def.element, ssbo_id, ssbo_index), ssbo_id,
                                         ssbo_index)};
                value = OpSelect(result_type, routed, result, value);
            }
            return {value, route_label};
        }
        if (routing != Routing::PerBuffer && profile.select_global_memory_buffer && !few_branches) {
            if (candidates.empty()) {
                return {fallback, route_label};
            }
            // The access through the buffer `route_value` names, from start_label: its value and
            // the block it ends in. NonUniform unless the route is known to be the same for the
            // whole subgroup.
            const auto select_access{[&](Id route_value, bool non_uniform,
                                         Id start_label) -> std::pair<Id, Id> {
                Id ssbo_id{ssbos[candidates[0]].*ssbo_member};
                Id ssbo_index{zero};
                if (!non_uniform && candidates.size() == 1) {
                    // PERF-19: one candidate, so the buffer is the same for every invocation.
                    const Id routed{OpIEqual(U1, route_value, Const(candidates[0]))};
                    const Id offset{OpUConvert(
                        U32[1], OpISub(U64, addr,
                                       Sirit::ValidId(chosen_base) ? chosen_base : bases[0]))};
                    ssbo_index = OpSelect(U32[1], routed,
                                          OpShiftRightLogical(U32[1], offset, Const(shift)), zero);
                } else {
                    AddCapability(spv::Capability::VariablePointersStorageBuffer);
                    if (Sirit::ValidId(chosen_base)) {
                        // PERF-21: the index from the chosen base, once.
                        const Id offset{OpUConvert(U32[1], OpISub(U64, addr, chosen_base))};
                        ssbo_index = OpShiftRightLogical(U32[1], offset, Const(shift));
                    }
                    for (size_t i = 0; i < candidates.size(); ++i) {
                        const Id routed{OpIEqual(U1, route_value, Const(candidates[i]))};
                        if (Sirit::ValidId(chosen_base)) {
                            ssbo_id = OpSelect(type_def.array, routed,
                                               ssbos[candidates[i]].*ssbo_member, ssbo_id);
                            continue;
                        }
                        const Id offset{OpUConvert(U32[1], OpISub(U64, addr, bases[i]))};
                        ssbo_id = OpSelect(type_def.array, routed,
                                           ssbos[candidates[i]].*ssbo_member, ssbo_id);
                        ssbo_index =
                            OpSelect(U32[1], routed,
                                     OpShiftRightLogical(U32[1], offset, Const(shift)), ssbo_index);
                    }
                    if (non_uniform) {
                        Decorate(ssbo_id, spv::Decoration::NonUniform);
                        non_uniform_ids.insert(ssbo_id.value);
                    }
                }
                const Id found{OpINotEqual(U1, route_value, Const(~0U))};
                if (routing == Routing::Load) {
                    // An address no buffer holds reads element 0 of the first one and returns
                    // fallback.
                    const Id result{callback(element(type_def.element, ssbo_id, ssbo_index),
                                             ssbo_id, ssbo_index)};
                    return {OpSelect(result_type, found, result, fallback), start_label};
                }
                const Id then_label{OpLabel()};
                const Id merge_label{OpLabel()};
                OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
                OpBranchConditional(found, then_label, merge_label);
                AddLabel(then_label);
                const Id result{callback(element(type_def.element, ssbo_id, ssbo_index), ssbo_id,
                                         ssbo_index)};
                OpBranch(merge_label);
                AddLabel(merge_label);
                return {has_value ? OpPhi(result_type, result, then_label, fallback, start_label)
                                  : Id{},
                        merge_label};
            }};
            if (route_mask != ~u64{0} && candidates.size() == 1) {
                // PERF-22: this access's one candidate, the same buffer for every invocation.
                return select_access(route, false, route_label);
            }
            if (!profile.uniform_global_memory_routes) {
                return select_access(route, true, route_label);
            }
            if (candidates.size() == 1) {
                Common::SwitchUse::Add(Common::SwitchUse::Id::UniformGmem);
                return select_access(route, false, route_label);
            }
            if (profile.uniform_global_memory_drop_nonuniform) {
                // PERF-19b mode 3 (a test, spec-unsafe): the select's pointer without NonUniform.
                Common::SwitchUse::Add(Common::SwitchUse::Id::UniformGmem);
                return select_access(route, false, route_label);
            }
            if (!profile.uniform_global_memory_vote || !SupportsSubgroups()) {
                return select_access(route, true, route_label);
            }
            Common::SwitchUse::Add(Common::SwitchUse::Id::UniformGmem);
            // PERF-19: when every active invocation of the subgroup routes to the same buffer,
            // the access takes it as a uniform pointer (no per-lane loop for NonUniform on
            // drivers that lower it that way); otherwise today's NonUniform access.
            AddCapability(spv::Capability::GroupNonUniformVote);
            AddCapability(spv::Capability::GroupNonUniformBallot);
            const Id scope{Const(static_cast<u32>(spv::Scope::Subgroup))};
            const Id same{OpGroupNonUniformAllEqual(U1, scope, route)};
            const Id uniform_label{OpLabel()};
            const Id divergent_label{OpLabel()};
            const Id merge_label{OpLabel()};
            OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
            OpBranchConditional(same, uniform_label, divergent_label);
            AddLabel(uniform_label);
            const Id first{OpGroupNonUniformBroadcastFirst(U32[1], scope, route)};
            const auto [uniform_value, uniform_end] = select_access(first, false, uniform_label);
            OpBranch(merge_label);
            AddLabel(divergent_label);
            const auto [divergent_value, divergent_end] =
                select_access(route, true, divergent_label);
            OpBranch(merge_label);
            AddLabel(merge_label);
            return {has_value ? OpPhi(result_type, uniform_value, uniform_end, divergent_value,
                                      divergent_end)
                              : Id{},
                    merge_label};
        }
        Id value{fallback};
        Id predecessor{entry_label};
        for (size_t i = 0; i < candidates.size(); ++i) {
            const Id routed{OpIEqual(U1, route, Const(candidates[i]))};
            const Id then_label{OpLabel()};
            const Id merge_label{OpLabel()};
            OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
            OpBranchConditional(routed, then_label, merge_label);
            AddLabel(then_label);
            const Id ssbo_id{ssbos[candidates[i]].*ssbo_member};
            const Id ssbo_offset{OpUConvert(U32[1], OpISub(U64, addr, bases[i]))};
            const Id ssbo_index{OpShiftRightLogical(U32[1], ssbo_offset, Const(shift))};
            const Id result{
                callback(element(type_def.element, ssbo_id, ssbo_index), ssbo_id, ssbo_index)};
            OpBranch(merge_label);
            AddLabel(merge_label);
            if (has_value) {
                value = OpPhi(result_type, result, then_label, value, predecessor);
            }
            predecessor = merge_label;
        }
        return {value, predecessor};
        }};
        // PERF-22c (DUFOLIUM_PERF_GMEM_ACCESS_CANDIDATES=3): an access's own route picks the
        // closest of its own bases at or below the address, the full route the closest of all.
        // They agree exactly where the full route's pick is one of the access's own (or none):
        // there the own route, else the full one (a branch the flicker cases take).
        const auto route_chain{[&](Id entry_label) -> std::pair<Id, Id> {
            const bool exact{profile.global_memory_access_candidates_exact ||
                             (profile.global_memory_route_miss_full &&
                              stage == Stage::Compute)}; // ROUTE_MISS_FULL
            if (!exact || route_mask == ~u64{0} ||
                routing == Routing::PerBuffer || !info.native_global_bounds ||
                !profile.select_global_memory_buffer) {
                return route_chain_plain(entry_label);
            }
            Id full{Const(~0U)};
            if (share_routes && !sorted_base.empty()) {
                for (size_t k = 0; k < sorted_base.size(); ++k) {
                    full = OpSelect(U32[1], OpUGreaterThanEqual(U1, addr, sorted_base[k]),
                                    sorted_index[k], full);
                }
            } else {
                Id best_distance{Constant(U64, ~u64{0})};
                for (size_t index = 0; index < info.storage_buffers_descriptors.size(); ++index) {
                    const Id base{hoist_routes && Sirit::ValidId(hoisted_base[index])
                                      ? hoisted_base[index]
                                      : candidate_base(info, index)};
                    const Id distance{OpISub(U64, addr, base)};
                    const Id better{OpLogicalAnd(U1, OpUGreaterThanEqual(U1, addr, base),
                                                 OpULessThan(U1, distance, best_distance))};
                    best_distance = OpSelect(U64, better, distance, best_distance);
                    full = OpSelect(U32[1], better, Const(static_cast<u32>(index)), full);
                }
            }
            const Id none{OpIEqual(U1, full, Const(~0U))};
            const Id bit{OpBitwiseAnd(
                U64,
                OpShiftRightLogical(U64, Constant(U64, route_mask),
                                    OpUConvert(U64, OpBitwiseAnd(U32[1], full, Const(63U)))),
                Constant(U64, u64{1}))};
            const Id own_pick{OpLogicalAnd(U1, OpULessThan(U1, full, Const(64U)),
                                           OpINotEqual(U1, bit, Constant(U64, u64{0})))};
            const Id own{OpLogicalOr(U1, none, own_pick)};
            const Id own_label{OpLabel()};
            const Id full_label{OpLabel()};
            const Id merge_label{OpLabel()};
            OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
            OpBranchConditional(own, own_label, full_label);
            AddLabel(own_label);
            const auto [own_value, own_end] = route_chain_plain(own_label);
            OpBranch(merge_label);
            AddLabel(full_label);
            if (Sirit::ValidId(route_miss_counter)) {
                // ROUTE_MISS_LOG: count the fallback by variant, access width and direction.
                const u32 width{shift <= 2 ? 0U : (std::min)(shift - 2U, 2U)};
                const u32 word{static_cast<u32>(route_variant) *
                                   Info::ROUTE_MISS_WORDS_PER_VARIANT +
                               width * 2U + (routing == Routing::Write ? 1U : 0U)};
                if (word < program_route_miss_words) {
                    const Id pointer{OpAccessChain(storage_types.U32.element, route_miss_counter,
                                                   zero, Const(word))};
                    OpAtomicIAdd(U32[1], pointer, Const(static_cast<u32>(spv::Scope::Device)),
                                 zero, Const(1U));
                }
            }
            // ROUTE_MISS_LOG: a load also reads through its own route here and counts, in the
            // variant's word 6, the fallbacks whose two reads differ. The fallback test says
            // only that a closer base below the address is not one of the access's own; when
            // that buffer is a view inside its own pool, both reads agree and the miss is benign.
            Id compare_value{};
            Id compare_end{full_label};
            u32 components{};
            for (u32 c = 1; c <= 4; ++c) {
                components = result_type.value == U32[c].value ? c : components;
            }
            if (Sirit::ValidId(route_miss_counter) && has_value && routing == Routing::Load &&
                components != 0) {
                std::tie(compare_value, compare_end) = route_chain_plain(full_label);
            }
            const u64 own_mask{route_mask};
            route_mask = ~u64{0};
            auto [full_value, full_end] = route_chain_plain(compare_end);
            route_mask = own_mask;
            if (Sirit::ValidId(compare_value)) {
                const u32 word{static_cast<u32>(route_variant) *
                                   Info::ROUTE_MISS_WORDS_PER_VARIANT +
                               6U};
                if (word < program_route_miss_words) {
                    const Id diff{OpBitwiseXor(result_type, compare_value, full_value)};
                    Id any{components == 1 ? diff : OpCompositeExtract(U32[1], diff, 0U)};
                    for (u32 c = 1; c < components; ++c) {
                        any = OpBitwiseOr(U32[1], any, OpCompositeExtract(U32[1], diff, c));
                    }
                    const Id pointer{OpAccessChain(storage_types.U32.element, route_miss_counter,
                                                   zero, Const(word))};
                    OpAtomicIAdd(U32[1], pointer, Const(static_cast<u32>(spv::Scope::Device)),
                                 zero,
                                 OpSelect(U32[1], OpINotEqual(U1, any, zero), Const(1U),
                                          zero));
                }
            }
            OpBranch(merge_label);
            AddLabel(merge_label);
            return {has_value ? OpPhi(result_type, own_value, own_end, full_value, full_end)
                              : Id{},
                    merge_label};
        }};
        return route_chain(header_label).first;
    }};
    const auto define_load{[&](DefPtr ssbo_member, const StorageTypeDefinition& type_def, Id type,
                               u32 shift) {
        const Id function_type{route_slots.empty() ? TypeFunction(type, U64)
                                                   : helper_type(type, {U64})};
        const Id func_id{OpFunction(type, spv::FunctionControlMask::MaskNone, function_type)};
        const Id addr{OpFunctionParameter(U64)};
        declare_route_params();
        if (!profile.support_descriptor_aliasing && shift > 2) {
            AddLabel();
            std::array<Id, 4> words;
            const u32 count = 1U << (shift - 2);
            for (u32 i = 0; i < count; ++i) {
                const Id word_address{OpIAdd(U64, addr, Constant(U64, i * sizeof(u32)))};
                words[i] = CallGlobalHelper(U32[1], load_global_func_u32, {word_address});
            }
            OpReturnValue(OpCompositeConstruct(type, std::span{words}.first(count)));
            OpFunctionEnd();
            return func_id;
        }
        // Buffers are bound at the device's storage buffer alignment (4 bytes on AMD), so an
        // aligned 8 or 16 byte guest access can start at any word of the binding and the vector
        // view (offset >> shift) would read the vector before it. Those accesses read the words
        // of the buffer found for the address.
        if (shift > 2 && profile.min_ssbo_alignment < (1U << shift)) {
            const u32 count = 1U << (shift - 2);
            OpReturnValue(define_body(
                &StorageDefinitions::U32, addr, storage_types.U32, 2, type, ConstantNull(type),
                Routing::Load, [&](Id, Id ssbo_id, Id word_index) {
                    std::array<Id, 4> words;
                    for (u32 i = 0; i < count; ++i) {
                        const Id index{i == 0 ? word_index : OpIAdd(U32[1], word_index, Const(i))};
                        words[i] =
                            OpLoad(U32[1], element(storage_types.U32.element, ssbo_id, index));
                    }
                    return OpCompositeConstruct(type, std::span{words}.first(count));
                }));
            OpFunctionEnd();
            return func_id;
        }
        OpReturnValue(define_body(ssbo_member, addr, type_def, shift, type, ConstantNull(type),
                                  Routing::Load, [&](Id ssbo_pointer, Id, Id) {
                                      return OpLoad(type, ssbo_pointer);
                                  }));
        OpFunctionEnd();
        return func_id;
    }};
    const auto define_write{[&](DefPtr ssbo_member, const StorageTypeDefinition& type_def, Id type,
                                u32 shift) {
        const Id function_type{route_slots.empty() ? TypeFunction(void_id, U64, type)
                                                   : helper_type(void_id, {U64, type})};
        const Id func_id{OpFunction(void_id, spv::FunctionControlMask::MaskNone, function_type)};
        const Id addr{OpFunctionParameter(U64)};
        const Id data{OpFunctionParameter(type)};
        declare_route_params();
        if (!profile.support_descriptor_aliasing && shift > 2) {
            AddLabel();
            const u32 count = 1U << (shift - 2);
            for (u32 i = 0; i < count; ++i) {
                const Id word_address{OpIAdd(U64, addr, Constant(U64, i * sizeof(u32)))};
                const Id word{OpCompositeExtract(U32[1], data, i)};
                CallGlobalHelper(void_id, write_global_func_u32, {word_address, word});
            }
            OpReturn();
            OpFunctionEnd();
            return func_id;
        }
        if (shift > 2 && profile.min_ssbo_alignment < (1U << shift)) {
            const u32 count = 1U << (shift - 2);
            define_body(&StorageDefinitions::U32, addr, storage_types.U32, 2, void_id, Id{},
                        Routing::Write, [&](Id, Id ssbo_id, Id word_index) {
                            for (u32 i = 0; i < count; ++i) {
                                const Id index{i == 0 ? word_index
                                                      : OpIAdd(U32[1], word_index, Const(i))};
                                OpStore(element(storage_types.U32.element, ssbo_id, index),
                                        OpCompositeExtract(U32[1], data, i));
                            }
                            return Id{};
                        });
            OpReturn();
            OpFunctionEnd();
            return func_id;
        }
        define_body(ssbo_member, addr, type_def, shift, void_id, Id{}, Routing::Write,
                    [&](Id ssbo_pointer, Id, Id) {
                        OpStore(ssbo_pointer, data);
                        return Id{};
                    });
        OpReturn();
        OpFunctionEnd();
        return func_id;
    }};
    const auto define{
        [&](DefPtr ssbo_member, const StorageTypeDefinition& type_def, Id type, size_t size) {
            const u32 shift{static_cast<u32>(std::countr_zero(size))};
            const Id load_func{define_load(ssbo_member, type_def, type, shift)};
            const Id write_func{define_write(ssbo_member, type_def, type, shift)};
            return std::make_pair(load_func, write_func);
        }};
    std::tie(load_global_func_u32, write_global_func_u32) =
        define(&StorageDefinitions::U32, storage_types.U32, U32[1], sizeof(u32));
    std::tie(load_global_func_u32x2, write_global_func_u32x2) =
        define(&StorageDefinitions::U32x2, storage_types.U32x2, U32[2], sizeof(u32[2]));
    std::tie(load_global_func_u32x4, write_global_func_u32x4) =
        define(&StorageDefinitions::U32x4, storage_types.U32x4, U32[4], sizeof(u32[4]));
    // PERF-22 (DUFOLIUM_PERF_GMEM_ACCESS_CANDIDATES): loads and stores the storage buffer pass left
    // global with candidates of their own get helpers that route among those only. One variant
    // per distinct candidate set, at most MaxVariants; the rest, and accesses without candidates
    // (the NVN fallbacks), keep the shared helpers above.
    if (profile.global_memory_access_candidates && !info.global_access_candidates.empty() &&
        profile.select_global_memory_buffer &&
        !(profile.global_memory_access_candidates_graphics_only && stage == Stage::Compute) &&
        std::ranges::none_of(profile.global_memory_full_route_hashes, [](u64 listed) {
            // An 8-digit entry names the hash's leading 32 bits, as the logs print it short.
            return listed == g_log_shader_hash ||
                   (listed <= 0xffffffffULL && (g_log_shader_hash >> 32) == listed);
        })) {
        static constexpr size_t MaxVariants = 8;
        std::vector<u64> variant_masks;
        std::vector<size_t> variant_accesses;
        size_t full_route{};
        // PERF-22c: the holder (the buffer a loaded pointer is read through) of each descriptor
        // that is a pointer loaded from memory, as a mask bit (0 when it has none bound).
        const auto& descriptors{info.storage_buffers_descriptors};
        const auto holder_bits{[&](u64 mask) {
            u64 holders{};
            for (size_t index = 0; index < descriptors.size() && index < 64; ++index) {
                if (((mask >> index) & 1) == 0 || descriptors[index].indirect_offset == ~0U) {
                    continue;
                }
                for (size_t holder = 0; holder < descriptors.size() && holder < 64; ++holder) {
                    if (descriptors[holder].cbuf_index == descriptors[index].cbuf_index &&
                        descriptors[holder].cbuf_offset == descriptors[index].cbuf_offset &&
                        descriptors[holder].indirect_offset == ~0U) {
                        holders |= u64{1} << holder;
                    }
                }
            }
            return holders;
        }};
        // Accesses whose own set leaves out the holder of a pointer they load (the full route
        // has it): where an address can land in the holder, the own route reads zeros there.
        size_t without_holder{};
        // PERF-22c =3: the full route's pick needs the native closest-below rule.
        const bool exact_only_native{profile.global_memory_access_candidates_exact &&
                                     !info.native_global_bounds};
        for (const IR::Block* const block : program.blocks) {
            for (const IR::Inst& inst : block->Instructions()) {
                const std::string_view name{IR::NameOf(inst.GetOpcode())};
                if (!name.starts_with("LoadGlobal") && !name.starts_with("WriteGlobal")) {
                    continue;
                }
                const auto found{info.global_access_candidates.find(&inst)};
                const u64 all{info.storage_buffers_descriptors.size() >= 64
                                  ? ~u64{0}
                                  : (u64{1} << info.storage_buffers_descriptors.size()) - 1};
                if (found == info.global_access_candidates.end() || found->second == 0 ||
                    found->second == all || exact_only_native) {
                    ++full_route;
                    continue;
                }
                u64 mask{found->second};
                const u64 holders{holder_bits(mask)};
                if ((holders & ~mask) != 0) {
                    ++without_holder;
                    if (profile.global_memory_access_candidates_holders) {
                        mask |= holders;
                    }
                }
                if (mask == all) {
                    ++full_route;
                    continue;
                }
                auto variant{std::ranges::find(variant_masks, mask)};
                if (variant == variant_masks.end()) {
                    if (variant_masks.size() == MaxVariants) {
                        ++full_route;
                        continue;
                    }
                    variant_masks.push_back(mask);
                    variant_accesses.push_back(0);
                    variant = variant_masks.end() - 1;
                }
                const size_t index{static_cast<size_t>(variant - variant_masks.begin())};
                ++variant_accesses[index];
                gmem_access_variant.insert_or_assign(&inst, index);
            }
        }
        std::string summary;
        for (size_t index = 0; index < variant_masks.size(); ++index) {
            route_mask = variant_masks[index];
            route_variant = index;
            std::unordered_map<u32, Id> funcs;
            const auto add{[&](Id base_load, Id base_write, const auto& pair) {
                funcs.emplace(base_load.value, pair.first);
                funcs.emplace(base_write.value, pair.second);
            }};
            add(load_global_func_u32, write_global_func_u32,
                define(&StorageDefinitions::U32, storage_types.U32, U32[1], sizeof(u32)));
            add(load_global_func_u32x2, write_global_func_u32x2,
                define(&StorageDefinitions::U32x2, storage_types.U32x2, U32[2], sizeof(u32[2])));
            add(load_global_func_u32x4, write_global_func_u32x4,
                define(&StorageDefinitions::U32x4, storage_types.U32x4, U32[4], sizeof(u32[4])));
            gmem_variant_funcs.push_back(std::move(funcs));
            summary += fmt::format(" | {{{}}}: {} accesses", fmt::join(
                [&] {
                    std::vector<u32> bits;
                    for (u32 bit = 0; bit < 64; ++bit) {
                        if ((variant_masks[index] >> bit) & 1) {
                            bits.push_back(bit);
                        }
                    }
                    return bits;
                }(),
                ","), variant_accesses[index]);
        }
        route_mask = ~u64{0};
        if (profile.global_memory_route_miss_full && stage == Stage::Compute &&
            !variant_masks.empty() &&
            (!info.native_global_bounds || !profile.select_global_memory_buffer)) {
            // ROUTE_MISS_FULL's check needs the native closest-below rule: say so per shader, so a
            // run without the fix's effect isn't read as the theory failing.
            LOG_INFO(Shader,
                     "Global memory route miss fallback (ROUTE_MISS_FULL): shader {:016x} "
                     "skipped, {} variants without native bounds",
                     g_log_shader_hash, variant_masks.size());
        }
        // PERF-22c: the shader's hash, its descriptors (c<buffer>[offset], +<offset> for a
        // pointer loaded through the buffer at that slot), and the accesses missing a holder.
        std::string bound;
        for (size_t index = 0; index < descriptors.size(); ++index) {
            bound += fmt::format(" {}:c{}[{:#x}]{}", index, descriptors[index].cbuf_index,
                                 descriptors[index].cbuf_offset,
                                 descriptors[index].indirect_offset != ~0U
                                     ? fmt::format("+{:#x}", descriptors[index].indirect_offset)
                                     : std::string{});
        }
        LOG_INFO(Shader,
                 "Global memory access candidates (PERF-22): shader {:016x} ({}): {} variants, {} "
                 "accesses on the full route of {} descriptors{} | {} accesses without the holder "
                 "of a pointer they load{} | descriptors:{}",
                 g_log_shader_hash, stage == Stage::Compute ? "compute" : "graphics",
                 variant_masks.size(), full_route,
                 info.storage_buffers_descriptors.size(), summary, without_holder,
                 profile.global_memory_access_candidates_dual       ? " (holders, dual loads, PERF-22e)"
                 : profile.global_memory_access_candidates_branches ? " (holders, branches, PERF-22d)"
                 : profile.global_memory_access_candidates_holders  ? " (holders added, PERF-22c)"
                 : profile.global_memory_access_candidates_exact ? " (exact route, PERF-22c)"
                                                                 : "",
                 bound);
    }
    if (!std::ranges::any_of(info.storage_buffers_descriptors, [&](const auto& descriptor) {
            return info.native_global_bounds || UsesNvnStorageDescriptor(info, descriptor);
        })) {
        return;
    }
    // Atomics the storage buffer pass could not track: the same routing, with the operation on
    // the routed word (INC, DEC and F32 add through their storage buffer CAS loops).
    using enum GlobalAtomic;
    const auto kind_of = [](IR::Opcode opcode) -> std::optional<GlobalAtomic> {
        switch (opcode) {
        case IR::Opcode::GlobalAtomicIAdd32: return IAdd;
        case IR::Opcode::GlobalAtomicSMin32: return SMin;
        case IR::Opcode::GlobalAtomicUMin32: return UMin;
        case IR::Opcode::GlobalAtomicSMax32: return SMax;
        case IR::Opcode::GlobalAtomicUMax32: return UMax;
        case IR::Opcode::GlobalAtomicInc32: return Inc;
        case IR::Opcode::GlobalAtomicDec32: return Dec;
        case IR::Opcode::GlobalAtomicAnd32: return And;
        case IR::Opcode::GlobalAtomicOr32: return Or;
        case IR::Opcode::GlobalAtomicXor32: return Xor;
        case IR::Opcode::GlobalAtomicExchange32: return Exchange;
        case IR::Opcode::GlobalAtomicAddF32: return AddF32;
        default: return std::nullopt;
        }
    };
    std::array<bool, static_cast<size_t>(Count)> used{};
    for (const IR::Block* const block : program.blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            if (const auto kind = kind_of(inst.GetOpcode())) {
                used[static_cast<size_t>(*kind)] = true;
            }
        }
    }
    const Id scope{Const(static_cast<u32>(spv::Scope::Device))};
    for (size_t index = 0; index < used.size(); ++index) {
        if (!used[index]) {
            continue;
        }
        const auto kind = static_cast<GlobalAtomic>(index);
        const Id type{kind == AddF32 ? F32[1] : U32[1]};
        const Id func_id{OpFunction(type, spv::FunctionControlMask::MaskNone,
                                    route_slots.empty() ? TypeFunction(type, U64, type)
                                                        : helper_type(type, {U64, type}))};
        const Id addr{OpFunctionParameter(U64)};
        const Id value{OpFunctionParameter(type)};
        declare_route_params();
        const bool calls_cas_loop{kind == Inc || kind == Dec || kind == AddF32};
        OpReturnValue(define_body(
            &StorageDefinitions::U32, addr, storage_types.U32, 2, type, ConstantNull(type),
            calls_cas_loop ? Routing::PerBuffer : Routing::Write, [&](Id pointer, Id ssbo, Id word) {
                const auto atomic = [&](Id (Sirit::Module::*op)(Id, Id, Id, Id, Id)) {
                    return (this->*op)(U32[1], pointer, scope, zero, value);
                };
                switch (kind) {
                case IAdd:
                    return atomic(&Sirit::Module::OpAtomicIAdd);
                case SMin:
                    return atomic(&Sirit::Module::OpAtomicSMin);
                case UMin:
                    return atomic(&Sirit::Module::OpAtomicUMin);
                case SMax:
                    return atomic(&Sirit::Module::OpAtomicSMax);
                case UMax:
                    return atomic(&Sirit::Module::OpAtomicUMax);
                case And:
                    return atomic(&Sirit::Module::OpAtomicAnd);
                case Or:
                    return atomic(&Sirit::Module::OpAtomicOr);
                case Xor:
                    return atomic(&Sirit::Module::OpAtomicXor);
                case Exchange:
                    return atomic(&Sirit::Module::OpAtomicExchange);
                case Inc:
                    return OpFunctionCall(U32[1], increment_cas_ssbo, word, value, ssbo);
                case Dec:
                    return OpFunctionCall(U32[1], decrement_cas_ssbo, word, value, ssbo);
                case AddF32:
                    return OpFunctionCall(F32[1], f32_add_cas, word, value, ssbo);
                case Count:
                    break;
                }
                return ConstantNull(type);
            }));
        OpFunctionEnd();
        global_atomic_funcs[index] = func_id;
    }
    if (std::ranges::any_of(program.blocks, [](const IR::Block* block) {
            return std::ranges::any_of(block->Instructions(), [](const IR::Inst& inst) {
                return inst.GetOpcode() == IR::Opcode::GlobalAtomicCompareExchange32;
            });
        })) {
        const Id function_type{route_slots.empty()
                                   ? TypeFunction(U32[1], U64, U32[1], U32[1])
                                   : helper_type(U32[1], {U64, U32[1], U32[1]})};
        atomic_cas_global_func_u32 =
            OpFunction(U32[1], spv::FunctionControlMask::MaskNone, function_type);
        const Id address{OpFunctionParameter(U64)};
        const Id comparator{OpFunctionParameter(U32[1])};
        const Id value{OpFunctionParameter(U32[1])};
        declare_route_params();
        // No buffer matched: report success so a guest CAS retry loop cannot spin forever.
        OpReturnValue(define_body(&StorageDefinitions::U32, address, storage_types.U32, 2, U32[1],
                                  comparator, Routing::Write, [&](Id pointer, Id, Id) {
                                      return OpAtomicCompareExchange(U32[1], pointer, scope,
                                                                     u32_zero_value, u32_zero_value,
                                                                     value, comparator);
                                  }));
        OpFunctionEnd();
    }
}

void EmitContext::DefineRescalingInput(const Info& info) {
    if (!info.uses_rescaling_uniform || rescaling_push_constants.value != 0) {
        return;
    }
    if (profile.unified_descriptor_binding) {
        DefineRescalingInputPushConstant(info);
    } else {
        DefineRescalingInputUniformConstant();
    }
}

void EmitContext::DefineRescalingInputPushConstant(const Info& info) {
    boost::container::static_vector<Id, 6> members{};
    u32 member_index{0};
    const bool rescaling{info.uses_rescaling_uniform};
    if (rescaling) {
    rescaling_textures_type = TypeArray(U32[1], Const(4u));
    Decorate(rescaling_textures_type, spv::Decoration::ArrayStride, 4u);
    members.push_back(rescaling_textures_type);
    rescaling_textures_member_index = member_index++;

    rescaling_images_type = TypeArray(U32[1], Const(NUM_IMAGE_SCALING_WORDS));
    Decorate(rescaling_images_type, spv::Decoration::ArrayStride, 4u);
    members.push_back(rescaling_images_type);
    rescaling_images_member_index = member_index++;

    if (stage != Stage::Compute) {
        members.push_back(F32[1]);
        rescaling_downfactor_member_index = member_index++;
    }
    }
    const Id push_constant_struct{TypeStruct(std::span(members.data(), members.size()))};
    Decorate(push_constant_struct, spv::Decoration::Block);
    Name(push_constant_struct, "ResolutionInfo");

    if (rescaling) {
    MemberDecorate(push_constant_struct, rescaling_textures_member_index, spv::Decoration::Offset,
                   static_cast<u32>(offsetof(RescalingLayout, rescaling_textures)));
    MemberName(push_constant_struct, rescaling_textures_member_index, "rescaling_textures");

    MemberDecorate(push_constant_struct, rescaling_images_member_index, spv::Decoration::Offset,
                   static_cast<u32>(offsetof(RescalingLayout, rescaling_images)));
    MemberName(push_constant_struct, rescaling_images_member_index, "rescaling_images");

    if (stage != Stage::Compute) {
        MemberDecorate(push_constant_struct, rescaling_downfactor_member_index,
                       spv::Decoration::Offset,
                       static_cast<u32>(offsetof(RescalingLayout, down_factor)));
        MemberName(push_constant_struct, rescaling_downfactor_member_index, "down_factor");
    }
    }
    const Id pointer_type{TypePointer(spv::StorageClass::PushConstant, push_constant_struct)};
    rescaling_push_constants = AddGlobalVariable(pointer_type, spv::StorageClass::PushConstant);
    Name(rescaling_push_constants, "rescaling_push_constants");

    if (profile.supported_spirv >= 0x00010400) {
        interfaces.push_back(rescaling_push_constants);
    }
}

void EmitContext::DefineRescalingInputUniformConstant() {
    const Id pointer_type{TypePointer(spv::StorageClass::UniformConstant, F32[4])};
    rescaling_uniform_constant =
        AddGlobalVariable(pointer_type, spv::StorageClass::UniformConstant);
    Decorate(rescaling_uniform_constant, spv::Decoration::Location, 0u);

    if (profile.supported_spirv >= 0x00010400) {
        interfaces.push_back(rescaling_uniform_constant);
    }
}

void EmitContext::DefineRenderArea(const Info& info) {
    if (!info.uses_render_area) {
        return;
    }

    if (profile.unified_descriptor_binding) {
        boost::container::static_vector<Id, 1> members{};
        u32 member_index{0};

        members.push_back(F32[4]);
        render_are_member_index = member_index++;

        const Id push_constant_struct{TypeStruct(std::span(members.data(), members.size()))};
        Decorate(push_constant_struct, spv::Decoration::Block);
        Name(push_constant_struct, "RenderAreaInfo");

        MemberDecorate(push_constant_struct, render_are_member_index, spv::Decoration::Offset, 0);
        MemberName(push_constant_struct, render_are_member_index, "render_area");

        const Id pointer_type{TypePointer(spv::StorageClass::PushConstant, push_constant_struct)};
        render_area_push_constant =
            AddGlobalVariable(pointer_type, spv::StorageClass::PushConstant);
        Name(render_area_push_constant, "render_area_push_constants");

        if (profile.supported_spirv >= 0x00010400) {
            interfaces.push_back(render_area_push_constant);
        }
    }
}

void EmitContext::DefineConstantBuffers(const Info& info, u32& binding) {
    if (info.constant_buffer_descriptors.empty()) {
        return;
    }
    if (!profile.support_descriptor_aliasing) {
        DefineConstBuffers(*this, info, &UniformDefinitions::U32x4, binding, U32[4], 'u',
                           sizeof(u32[4]));
        for (const ConstantBufferDescriptor& desc : info.constant_buffer_descriptors) {
            binding += desc.count;
        }
        return;
    }
    IR::Type types{info.used_constant_buffer_types | info.used_indirect_cbuf_types};
    if (True(types & IR::Type::U8)) {
        if (profile.support_int8 && profile.support_uniform_and_storage_buffer_8bit) {
            DefineConstBuffers(*this, info, &UniformDefinitions::U8, binding, U8, 'u', sizeof(u8));
            DefineConstBuffers(*this, info, &UniformDefinitions::S8, binding, S8, 's', sizeof(s8));
        } else {
            types |= IR::Type::U32;
        }
    }
    if (True(types & IR::Type::U16)) {
        if (profile.support_int16 && profile.support_uniform_and_storage_buffer_16bit) {
            DefineConstBuffers(*this, info, &UniformDefinitions::U16, binding, U16, 'u',
                               sizeof(u16));
            DefineConstBuffers(*this, info, &UniformDefinitions::S16, binding, S16, 's',
                               sizeof(s16));
        } else {
            types |= IR::Type::U32;
        }
    }
    if (True(types & IR::Type::U32)) {
        DefineConstBuffers(*this, info, &UniformDefinitions::U32, binding, U32[1], 'u',
                           sizeof(u32));
    }
    if (True(types & IR::Type::F32)) {
        DefineConstBuffers(*this, info, &UniformDefinitions::F32, binding, F32[1], 'f',
                           sizeof(f32));
    }
    if (True(types & IR::Type::U32x2)) {
        DefineConstBuffers(*this, info, &UniformDefinitions::U32x2, binding, U32[2], 'u',
                           sizeof(u32[2]));
    }
    binding += static_cast<u32>(info.constant_buffer_descriptors.size());
}

void EmitContext::DefineConstantBufferIndirectFunctions(const Info& info) {
    if (!info.uses_cbuf_indirect) {
        return;
    }
    const auto make_accessor{[&](Id buffer_type, Id UniformDefinitions::*member_ptr) {
        const Id func_type{TypeFunction(buffer_type, U32[1], U32[1])};
        const Id func{OpFunction(buffer_type, spv::FunctionControlMask::MaskNone, func_type)};
        const Id binding{OpFunctionParameter(U32[1])};
        const Id offset{OpFunctionParameter(U32[1])};

        AddLabel();

        const Id merge_label{OpLabel()};
        const Id uniform_type{uniform_types.*member_ptr};

        std::array<Id, Info::MAX_INDIRECT_CBUFS> buf_labels;
        std::array<Sirit::Literal, Info::MAX_INDIRECT_CBUFS> buf_literals;
        for (u32 i = 0; i < Info::MAX_INDIRECT_CBUFS; i++) {
            buf_labels[i] = OpLabel();
            buf_literals[i] = Sirit::Literal{i};
        }
        OpSelectionMerge(merge_label, spv::SelectionControlMask::MaskNone);
        OpSwitch(binding, buf_labels[0], buf_literals, buf_labels);
        for (u32 i = 0; i < Info::MAX_INDIRECT_CBUFS; i++) {
            AddLabel(buf_labels[i]);
            const Id cbuf{cbufs[i].*member_ptr};
            const Id access_chain{OpAccessChain(uniform_type, cbuf, u32_zero_value, offset)};
            const Id result{OpLoad(buffer_type, access_chain)};
            OpReturnValue(result);
        }
        AddLabel(merge_label);
        OpUnreachable();
        OpFunctionEnd();
        return func;
    }};
    IR::Type types{info.used_indirect_cbuf_types};
    bool supports_aliasing = profile.support_descriptor_aliasing;
    if (supports_aliasing && True(types & IR::Type::U8)) {
        if (profile.support_int8 && profile.support_uniform_and_storage_buffer_8bit) {
            load_const_func_u8 = make_accessor(U8, &UniformDefinitions::U8);
        } else {
            types |= IR::Type::U32;
        }
    }
    if (supports_aliasing && True(types & IR::Type::U16)) {
        if (profile.support_int16 && profile.support_uniform_and_storage_buffer_16bit) {
            load_const_func_u16 = make_accessor(U16, &UniformDefinitions::U16);
        } else {
            types |= IR::Type::U32;
        }
    }
    if (supports_aliasing && True(types & IR::Type::F32)) {
        load_const_func_f32 = make_accessor(F32[1], &UniformDefinitions::F32);
    }
    if (supports_aliasing && True(types & IR::Type::U32)) {
        load_const_func_u32 = make_accessor(U32[1], &UniformDefinitions::U32);
    }
    if (supports_aliasing && True(types & IR::Type::U32x2)) {
        load_const_func_u32x2 = make_accessor(U32[2], &UniformDefinitions::U32x2);
    }
    if (!supports_aliasing || True(types & IR::Type::U32x4)) {
        load_const_func_u32x4 = make_accessor(U32[4], &UniformDefinitions::U32x4);
    }
}

void EmitContext::DefineStorageBuffers(const Info& info, u32& binding) {
    if (info.storage_buffers_descriptors.empty()) {
        return;
    }
    AddExtension("SPV_KHR_storage_buffer_storage_class");

    IR::Type used_types{profile.support_descriptor_aliasing ? info.used_storage_buffer_types
                                                            : IR::Type::U32};
    used_types |= IR::Type::U32;
    if (profile.support_int8 && profile.support_storage_buffer_8bit &&
        True(used_types & IR::Type::U8)) {
        DefineSsbos(*this, storage_types.U8, &StorageDefinitions::U8, info, binding, U8,
                    sizeof(u8));
        DefineSsbos(*this, storage_types.S8, &StorageDefinitions::S8, info, binding, S8,
                    sizeof(u8));
    }
    if (profile.support_int16 && profile.support_storage_buffer_16bit &&
        True(used_types & IR::Type::U16)) {
        DefineSsbos(*this, storage_types.U16, &StorageDefinitions::U16, info, binding, U16,
                    sizeof(u16));
        DefineSsbos(*this, storage_types.S16, &StorageDefinitions::S16, info, binding, S16,
                    sizeof(u16));
    }
    if (True(used_types & IR::Type::U32)) {
        DefineSsbos(*this, storage_types.U32, &StorageDefinitions::U32, info, binding, U32[1],
                    sizeof(u32));
    }
    if (True(used_types & IR::Type::F32)) {
        DefineSsbos(*this, storage_types.F32, &StorageDefinitions::F32, info, binding, F32[1],
                    sizeof(f32));
    }
    if (True(used_types & IR::Type::U64)) {
        DefineSsbos(*this, storage_types.U64, &StorageDefinitions::U64, info, binding, U64,
                    sizeof(u64));
    }
    if (True(used_types & IR::Type::U32x2)) {
        DefineSsbos(*this, storage_types.U32x2, &StorageDefinitions::U32x2, info, binding, U32[2],
                    sizeof(u32[2]));
    }
    if (True(used_types & IR::Type::U32x4)) {
        DefineSsbos(*this, storage_types.U32x4, &StorageDefinitions::U32x4, info, binding, U32[4],
                    sizeof(u32[4]));
    }
    for (const StorageBufferDescriptor& desc : info.storage_buffers_descriptors) {
        binding += desc.count;
    }
    const bool needs_function{
        info.uses_global_increment || info.uses_global_decrement || info.uses_atomic_f32_add ||
        info.uses_atomic_f16x2_add || info.uses_atomic_f16x2_min || info.uses_atomic_f16x2_max ||
        info.uses_atomic_f32x2_add || info.uses_atomic_f32x2_min || info.uses_atomic_f32x2_max};
    if (needs_function) {
        AddCapability(spv::Capability::VariablePointersStorageBuffer);
    }
    if (info.uses_global_increment) {
        increment_cas_ssbo = CasLoop(*this, Operation::Increment, storage_types.U32.array,
                                     storage_types.U32.element, U32[1], spv::Scope::Device);
    }
    if (info.uses_global_decrement) {
        decrement_cas_ssbo = CasLoop(*this, Operation::Decrement, storage_types.U32.array,
                                     storage_types.U32.element, U32[1], spv::Scope::Device);
    }
    if (info.uses_atomic_f32_add) {
        f32_add_cas = CasLoop(*this, Operation::FPAdd, storage_types.U32.array,
                              storage_types.U32.element, F32[1], spv::Scope::Device);
    }
    if (info.uses_atomic_f16x2_add) {
        f16x2_add_cas = CasLoop(*this, Operation::FPAdd, storage_types.U32.array,
                                storage_types.U32.element, F16[2], spv::Scope::Device);
    }
    if (info.uses_atomic_f16x2_min) {
        f16x2_min_cas = CasLoop(*this, Operation::FPMin, storage_types.U32.array,
                                storage_types.U32.element, F16[2], spv::Scope::Device);
    }
    if (info.uses_atomic_f16x2_max) {
        f16x2_max_cas = CasLoop(*this, Operation::FPMax, storage_types.U32.array,
                                storage_types.U32.element, F16[2], spv::Scope::Device);
    }
    if (info.uses_atomic_f32x2_add) {
        f32x2_add_cas = CasLoop(*this, Operation::FPAdd, storage_types.U32.array,
                                storage_types.U32.element, F32[2], spv::Scope::Device);
    }
    if (info.uses_atomic_f32x2_min) {
        f32x2_min_cas = CasLoop(*this, Operation::FPMin, storage_types.U32.array,
                                storage_types.U32.element, F32[2], spv::Scope::Device);
    }
    if (info.uses_atomic_f32x2_max) {
        f32x2_max_cas = CasLoop(*this, Operation::FPMax, storage_types.U32.array,
                                storage_types.U32.element, F32[2], spv::Scope::Device);
    }
}

void EmitContext::DefineTextureBuffers(const Info& info, u32& binding) {
    if (info.texture_buffer_descriptors.empty()) {
        return;
    }
    const spv::ImageFormat format{spv::ImageFormat::Unknown};
    image_buffer_type = TypeImage(F32[1], spv::Dim::Buffer, 0U, false, false, 1, format);

    const Id type{TypePointer(spv::StorageClass::UniformConstant, image_buffer_type)};
    texture_buffers.reserve(info.texture_buffer_descriptors.size());
    for (const TextureBufferDescriptor& desc : info.texture_buffer_descriptors) {
        if (desc.count != 1) {
            throw NotImplementedException("Array of texture buffers");
        }
        const Id id{AddGlobalVariable(type, spv::StorageClass::UniformConstant)};
        Decorate(id, spv::Decoration::Binding, binding);
        Decorate(id, spv::Decoration::DescriptorSet, descriptor_set);
        Name(id, NameOf(stage, desc, "texbuf"));
        texture_buffers.push_back({
            .id = id,
            .count = desc.count,
        });
        if (profile.supported_spirv >= 0x00010400) {
            interfaces.push_back(id);
        }
        ++binding;
    }
}

void EmitContext::DefineImageBuffers(const Info& info, u32& binding) {
    image_buffers.reserve(info.image_buffer_descriptors.size());
    for (const ImageBufferDescriptor& desc : info.image_buffer_descriptors) {
        const spv::ImageFormat format{GetImageFormat(desc.format)};
        const Id sampled_type{desc.is_integer ? U32[1] : F32[1]};
        const Id image_type{
            TypeImage(sampled_type, spv::Dim::Buffer, false, false, false, 2, format)};
        const Id pointer_type{TypePointer(spv::StorageClass::UniformConstant, image_type)};
        const Id id{AddGlobalVariable(pointer_type, spv::StorageClass::UniformConstant)};
        Decorate(id, spv::Decoration::Binding, binding);
        Decorate(id, spv::Decoration::DescriptorSet, descriptor_set);
        Name(id, NameOf(stage, desc, "imgbuf"));
        if (info.requires_coherent_image_memory) {
            Decorate(id, spv::Decoration::Coherent);
        }
        image_buffers.push_back({
            .id = id,
            .image_type = image_type,
            .pointer_type = pointer_type,
            .count = desc.count,
            .is_integer = desc.is_integer,
        });
        if (profile.supported_spirv >= 0x00010400) {
            interfaces.push_back(id);
        }
        ++binding;
    }
}

void EmitContext::DefineTextures(const Info& info, u32& binding, u32& scaling_index) {
    textures.reserve(info.texture_descriptors.size());
    for (const TextureDescriptor& desc : info.texture_descriptors) {
        const Id image_type{ImageType(*this, desc)};
        const Id sampled_type{TypeSampledImage(image_type)};
        const Id pointer_type{TypePointer(spv::StorageClass::UniformConstant, sampled_type)};
        const Id desc_type{DescType(*this, sampled_type, pointer_type, desc.count)};
        const Id id{AddGlobalVariable(desc_type, spv::StorageClass::UniformConstant)};
        Decorate(id, spv::Decoration::Binding, binding);
        Decorate(id, spv::Decoration::DescriptorSet, descriptor_set);
        Name(id, NameOf(stage, desc, "tex"));
        textures.push_back({
            .id = id,
            .sampled_type = sampled_type,
            .pointer_type = pointer_type,
            .image_type = image_type,
            .count = desc.count,
            .is_multisample = desc.is_multisample,
            .is_integer = desc.is_integer,
        });
        if (profile.supported_spirv >= 0x00010400) {
            interfaces.push_back(id);
        }
        ++binding;
        ++scaling_index;
    }
    if (info.uses_atomic_image_u32) {
        image_u32 = TypePointer(spv::StorageClass::Image, U32[1]);
    }
}

void EmitContext::DefineImages(const Info& info, u32& binding, u32& scaling_index) {
    images.reserve(info.image_descriptors.size());
    for (const ImageDescriptor& desc : info.image_descriptors) {
        const Id sampled_type{desc.is_integer ? U32[1] : F32[1]};
        const Id image_type{ImageType(*this, desc, sampled_type)};
        const Id pointer_type{TypePointer(spv::StorageClass::UniformConstant, image_type)};
        const Id id{AddGlobalVariable(pointer_type, spv::StorageClass::UniformConstant)};
        Decorate(id, spv::Decoration::Binding, binding);
        Decorate(id, spv::Decoration::DescriptorSet, descriptor_set);
        Name(id, NameOf(stage, desc, "img"));
        if (info.requires_coherent_image_memory) {
            Decorate(id, spv::Decoration::Coherent);
        }
        images.push_back({
            .id = id,
            .image_type = image_type,
            .pointer_type = pointer_type,
            .count = desc.count,
            .is_integer = desc.is_integer,
        });
        if (profile.supported_spirv >= 0x00010400) {
            interfaces.push_back(id);
        }
        ++binding;
        ++scaling_index;
    }
}

void EmitContext::DefineInputs(const IR::Program& program) {
    const Info& info{program.info};
    const VaryingState& loads{info.loads};

    if (info.uses_workgroup_id) {
        workgroup_id = DefineInput(*this, U32[3], false, spv::BuiltIn::WorkgroupId);
    }
    if (info.uses_local_invocation_id) {
        local_invocation_id = DefineInput(*this, U32[3], false, spv::BuiltIn::LocalInvocationId);
    }
    if (info.uses_invocation_id) {
        invocation_id = DefineInput(*this, U32[1], false, spv::BuiltIn::InvocationId);
    }
    if (info.uses_invocation_info &&
        (stage == Shader::Stage::TessellationControl || stage == Shader::Stage::TessellationEval)) {
        patch_vertices_in = DefineInput(*this, U32[1], false, spv::BuiltIn::PatchVertices);
    }
    if (info.uses_sample_id) {
        sample_id = DefineInput(*this, U32[1], false, spv::BuiltIn::SampleId);
        if (stage == Stage::Fragment) {
            Decorate(sample_id, spv::Decoration::Flat);
        }
    }
    if (info.uses_is_helper_invocation) {
        is_helper_invocation = DefineInput(*this, U1, false, spv::BuiltIn::HelperInvocation);
    }
    if (info.uses_subgroup_mask && SupportsSubgroups()) {
        subgroup_mask_eq = DefineInput(*this, U32[4], false, spv::BuiltIn::SubgroupEqMaskKHR);
        subgroup_mask_lt = DefineInput(*this, U32[4], false, spv::BuiltIn::SubgroupLtMaskKHR);
        subgroup_mask_le = DefineInput(*this, U32[4], false, spv::BuiltIn::SubgroupLeMaskKHR);
        subgroup_mask_gt = DefineInput(*this, U32[4], false, spv::BuiltIn::SubgroupGtMaskKHR);
        subgroup_mask_ge = DefineInput(*this, U32[4], false, spv::BuiltIn::SubgroupGeMaskKHR);
        if (stage == Stage::Fragment) {
            Decorate(subgroup_mask_eq, spv::Decoration::Flat);
            Decorate(subgroup_mask_lt, spv::Decoration::Flat);
            Decorate(subgroup_mask_le, spv::Decoration::Flat);
            Decorate(subgroup_mask_gt, spv::Decoration::Flat);
            Decorate(subgroup_mask_ge, spv::Decoration::Flat);
        }
    }
    if ((info.uses_fswzadd || info.uses_subgroup_invocation_id || info.uses_subgroup_shuffles ||
         (profile.warp_size_potentially_larger_than_guest &&
          (info.uses_subgroup_vote || info.uses_subgroup_mask))) &&
        SupportsSubgroups()) {
        AddCapability(spv::Capability::GroupNonUniform);
        subgroup_local_invocation_id =
            DefineInput(*this, U32[1], false, spv::BuiltIn::SubgroupLocalInvocationId);
        if (stage == Stage::Fragment) {
            Decorate(subgroup_local_invocation_id, spv::Decoration::Flat);
        }
    }
    if (info.uses_fswzadd) {
        const Id f32_one{Const(1.0f)};
        const Id f32_minus_one{Const(-1.0f)};
        const Id f32_zero{Const(0.0f)};
        fswzadd_lut_a = ConstantComposite(F32[4], f32_minus_one, f32_one, f32_minus_one, f32_zero);
        fswzadd_lut_b =
            ConstantComposite(F32[4], f32_minus_one, f32_minus_one, f32_one, f32_minus_one);
    }
    if (loads[IR::Attribute::PrimitiveId]) {
        primitive_id = DefineInput(*this, U32[1], false, spv::BuiltIn::PrimitiveId);
        if (stage == Stage::Fragment) {
            // A fragment PrimitiveId input requires Geometry (geometryShader is a required feature).
            AddCapability(spv::Capability::Geometry);
            Decorate(primitive_id, spv::Decoration::Flat);
        }
    }
    if (loads[IR::Attribute::Layer]) {
        AddCapability(spv::Capability::Geometry);
        layer = DefineInput(*this, U32[1], false, spv::BuiltIn::Layer);
        Decorate(layer, spv::Decoration::Flat);
    }
    const bool noperspective_as_smooth{
        stage == Stage::Fragment && runtime_info.scaled_noperspective_inputs &&
        std::ranges::any_of(info.interpolation, [](Interpolation mode) {
            return mode == Interpolation::NoPerspective;
        })};
    const bool alpha_dither = stage == Stage::Fragment && runtime_info.alpha_test_func &&
                              *runtime_info.alpha_test_func == CompareFunction::Greater &&
                              runtime_info.alpha_test_reference ==
                                  AlphaToCoverageDitherReference; // PERF-60
    if (loads.AnyComponent(IR::Attribute::PositionX) ||
        info.passthrough.AnyComponent(IR::Attribute::PositionX) || noperspective_as_smooth ||
        alpha_dither) {
        const bool is_fragment{stage == Stage::Fragment};
        if (!is_fragment && profile.has_broken_spirv_position_input) {
            need_input_position_indirect = true;

            const Id input_position_struct = TypeStruct(F32[4]);
            input_position = DefineInput(*this, input_position_struct, true);

            MemberDecorate(input_position_struct, 0, spv::Decoration::BuiltIn,
                           static_cast<unsigned>(spv::BuiltIn::Position));
            Decorate(input_position_struct, spv::Decoration::Block);
        } else {
            const spv::BuiltIn built_in{is_fragment ? spv::BuiltIn::FragCoord
                                                    : spv::BuiltIn::Position};
            input_position = DefineInput(*this, F32[4], true, built_in);

            if (profile.support_geometry_shader_passthrough) {
                if (info.passthrough.AnyComponent(IR::Attribute::PositionX)) {
                    Decorate(input_position, spv::Decoration::PassthroughNV);
                }
            }
        }
    }
    // BaseInstance, BaseVertex and DrawIndex are only valid with the DrawParameters capability.
    const auto define_draw_parameter{[this](spv::BuiltIn builtin) {
        AddExtension("SPV_KHR_shader_draw_parameters");
        AddCapability(spv::Capability::DrawParameters);
        return DefineInput(*this, U32[1], true, builtin);
    }};
    if (loads[IR::Attribute::InstanceId]) {
        if (profile.support_vertex_instance_id) {
            instance_id = DefineInput(*this, U32[1], true, spv::BuiltIn::InstanceId);
            if (loads[IR::Attribute::BaseInstance]) {
                base_instance = define_draw_parameter(spv::BuiltIn::BaseInstance);
            }
        } else {
            instance_index = DefineInput(*this, U32[1], true, spv::BuiltIn::InstanceIndex);
            base_instance = define_draw_parameter(spv::BuiltIn::BaseInstance);
        }
    } else if (loads[IR::Attribute::BaseInstance]) {
        base_instance = define_draw_parameter(spv::BuiltIn::BaseInstance);
    }
    if (loads[IR::Attribute::VertexId]) {
        if (profile.support_vertex_instance_id) {
            vertex_id = DefineInput(*this, U32[1], true, spv::BuiltIn::VertexId);
            if (loads[IR::Attribute::BaseVertex]) {
                base_vertex = define_draw_parameter(spv::BuiltIn::BaseVertex);
            }
        } else {
            vertex_index = DefineInput(*this, U32[1], true, spv::BuiltIn::VertexIndex);
            base_vertex = define_draw_parameter(spv::BuiltIn::BaseVertex);
        }
    } else if (loads[IR::Attribute::BaseVertex]) {
        base_vertex = define_draw_parameter(spv::BuiltIn::BaseVertex);
    }
    if (loads[IR::Attribute::DrawID]) {
        draw_index = define_draw_parameter(spv::BuiltIn::DrawIndex);
    }
    if (loads[IR::Attribute::FrontFace]) {
        front_face = DefineInput(*this, U1, true, spv::BuiltIn::FrontFacing);
    }
    if (loads[IR::Attribute::PointSpriteS] || loads[IR::Attribute::PointSpriteT]) {
        point_coord = DefineInput(*this, F32[2], true, spv::BuiltIn::PointCoord);
    }
    if (loads[IR::Attribute::TessellationEvaluationPointU] ||
        loads[IR::Attribute::TessellationEvaluationPointV]) {
        tess_coord = DefineInput(*this, F32[3], false, spv::BuiltIn::TessCoord);
    }
    for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
        const AttributeType input_type{runtime_info.generic_input_types[index]};
        if (!runtime_info.previous_stage_stores.Generic(index)) {
            continue;
        }
        if (!loads.Generic(index) && !info.passthrough.Generic(index)) {
            continue;
        }
        if (input_type == AttributeType::Disabled) {
            continue;
        }
        const Id type{GetAttributeType(*this, input_type)};
        const Id id{DefineInput(*this, type, true)};
        Decorate(id, spv::Decoration::Location, static_cast<u32>(index));
        Name(id, fmt::format("in_attr{}", index));
        input_generics[index] = GetAttributeInfo(*this, input_type, id);

        if (info.passthrough.Generic(index) && profile.support_geometry_shader_passthrough) {
            Decorate(id, spv::Decoration::PassthroughNV);
        }
        if (stage != Stage::Fragment) {
            continue;
        }
        const bool is_integer = input_type == AttributeType::SignedInt ||
                                input_type == AttributeType::UnsignedInt;
        if (runtime_info.per_primitive_generics.test(index)) {
            // Written per primitive by a mesh program: constant over the primitive.
            AddExtension("SPV_EXT_mesh_shader");
            AddCapability(spv::Capability::MeshShadingEXT);
            Decorate(id, spv::Decoration::PerPrimitiveEXT);
            if (is_integer) {
                Decorate(id, spv::Decoration::Flat);
            }
            continue;
        }
        if (is_integer) {
            Decorate(id, spv::Decoration::Flat);
        } else {
            switch (info.interpolation[index]) {
            case Interpolation::Smooth:
                break;
            case Interpolation::NoPerspective:
                // The previous stage may write it times Position.w (noperspective_outputs).
                if (!runtime_info.scaled_noperspective_inputs) {
                    Decorate(id, spv::Decoration::NoPerspective);
                } else {
                    noperspective_as_smooth_inputs[index] = true;
                }
                break;
            case Interpolation::Flat:
                Decorate(id, spv::Decoration::Flat);
                break;
            }
        }
    }
    if (stage == Stage::TessellationEval) {
        for (size_t index = 0; index < info.uses_patches.size(); ++index) {
            if (!info.uses_patches[index]) {
                continue;
            }
            const Id id{DefineInput(*this, F32[4], false)};
            Decorate(id, spv::Decoration::Patch);
            Decorate(id, spv::Decoration::Location, static_cast<u32>(index));
            patches[index] = id;
        }
    }
}

void EmitContext::DefineMesh(const IR::Program& program) {
    if (stage != Stage::Task && stage != Stage::Mesh) {
        return;
    }
    // Mesh emulation: a compute shader with the same workgroup memory, writing a storage buffer.
    const bool as_compute{runtime_info.mesh_as_compute};
    if (!as_compute) {
        AddExtension("SPV_EXT_mesh_shader");
        AddCapability(spv::Capability::MeshShadingEXT);
    }
    mesh_info = program.mesh;
    mesh_threads = program.workgroup_size[0];
    // The task's output region, which its mesh workgroups read as their input region. In the
    // emulation it is plain workgroup memory, copied through the task payload buffer.
    const spv::StorageClass payload_class{as_compute ? spv::StorageClass::Workgroup
                                                     : spv::StorageClass::TaskPayloadWorkgroupEXT};
    const Id payload_type{TypeArray(U32[1], Const((std::max)(mesh_info.payload_words, 1U)))};
    mesh_payload = DefineVariable(*this, payload_type, std::nullopt, payload_class);
    Name(mesh_payload, "task_payload");
    mesh_payload_u32 = TypePointer(payload_class, U32[1]);
    if (stage == Stage::Task) {
        return;
    }
    // Output attribute region: groups of 32 vertices, then groups of 32 primitives, one 32-word
    // line per attribute. The map region keeps one map byte per word.
    const u32 vertex_lines{static_cast<u32>(mesh_info.vertex_lines.size())};
    const u32 primitive_lines{static_cast<u32>(mesh_info.primitive_lines.size())};
    mesh_primitive_base = Common::DivCeil(mesh_info.max_vertices, 32U) * vertex_lines * 32;
    mesh_attribute_words = (std::max)(
        mesh_primitive_base + Common::DivCeil(mesh_info.max_primitives, 32U) * primitive_lines * 32,
        1U);
    mesh_map_bytes = 4 + mesh_info.PrimitiveVertices() * mesh_info.max_primitives;
    mesh_shared_u32 = TypePointer(spv::StorageClass::Workgroup, U32[1]);
    mesh_attributes = DefineVariable(*this, TypeArray(U32[1], Const(mesh_attribute_words)),
                                     std::nullopt, spv::StorageClass::Workgroup);
    Name(mesh_attributes, "isbe_attributes");
    mesh_map = DefineVariable(*this, TypeArray(U32[1], Const(mesh_map_bytes)), std::nullopt,
                              spv::StorageClass::Workgroup);
    Name(mesh_map, "isbe_map");
    mesh_primitive_count =
        DefineVariable(*this, U32[1], std::nullopt, spv::StorageClass::Workgroup);
    Name(mesh_primitive_count, "isbe_primitive_count");

    if (as_compute) {
        return; // the output buffer: DefineMeshEmulationOutput, after the storage buffers
    }

    const Id vertex_count{Const(mesh_info.max_vertices)};
    const Id primitive_count{Const(mesh_info.max_primitives)};
    const u32 primitive_vertices{mesh_info.PrimitiveVertices()};
    mesh_primitive_indices = DefineVariable(
        *this, TypeArray(U32[primitive_vertices], primitive_count),
        primitive_vertices == 1   ? spv::BuiltIn::PrimitivePointIndicesEXT
        : primitive_vertices == 2 ? spv::BuiltIn::PrimitiveLineIndicesEXT
                                  : spv::BuiltIn::PrimitiveTriangleIndicesEXT,
        spv::StorageClass::Output);
    std::array<Id, IR::NUM_GENERICS> generics[2]{};
    Id& point_size{mesh_point_size};
    Id primitive_layer{}, primitive_viewport{}, primitive_id_output{};
    if (primitive_vertices == 1) {
        point_size = DefineVariable(*this, TypeArray(F32[1], vertex_count), spv::BuiltIn::PointSize,
                                    spv::StorageClass::Output);
    }
    const auto per_primitive_builtin = [&](Id& variable, spv::BuiltIn builtin) {
        if (!Sirit::ValidId(variable)) {
            variable = DefineVariable(*this, TypeArray(U32[1], primitive_count), builtin,
                                      spv::StorageClass::Output);
            Decorate(variable, spv::Decoration::PerPrimitiveEXT);
        }
        return MeshLineTarget{variable, ~0U, false};
    };
    const auto target = [&](u32 line, bool per_primitive) -> MeshLineTarget {
        const IR::Attribute attribute{line};
        if (IR::IsGeneric(attribute)) {
            const u32 index{IR::GenericAttributeIndex(attribute)};
            Id& variable{generics[per_primitive][index]};
            if (!Sirit::ValidId(variable)) {
                variable = DefineVariable(
                    *this, TypeArray(F32[4], per_primitive ? primitive_count : vertex_count),
                    std::nullopt, spv::StorageClass::Output);
                Decorate(variable, spv::Decoration::Location, index);
                if (per_primitive) {
                    Decorate(variable, spv::Decoration::PerPrimitiveEXT);
                }
            }
            return {variable, IR::GenericAttributeElement(attribute), true};
        }
        if (per_primitive) {
            switch (attribute) {
            case IR::Attribute::PrimitiveId:
                return per_primitive_builtin(primitive_id_output, spv::BuiltIn::PrimitiveId);
            case IR::Attribute::Layer:
                return per_primitive_builtin(primitive_layer, spv::BuiltIn::Layer);
            case IR::Attribute::ViewportIndex:
                return per_primitive_builtin(primitive_viewport, spv::BuiltIn::ViewportIndex);
            default:
                return {};
            }
        }
        switch (attribute) {
        case IR::Attribute::PositionX:
        case IR::Attribute::PositionY:
        case IR::Attribute::PositionZ:
        case IR::Attribute::PositionW:
            if (!Sirit::ValidId(output_position)) {
                output_position = DefineVariable(*this, TypeArray(F32[4], vertex_count),
                                                 spv::BuiltIn::Position, spv::StorageClass::Output);
            }
            return {output_position,
                    static_cast<u32>(attribute) - static_cast<u32>(IR::Attribute::PositionX), true};
        case IR::Attribute::PointSize:
            if (!Sirit::ValidId(point_size)) {
                point_size = DefineVariable(*this, TypeArray(F32[1], vertex_count),
                                            spv::BuiltIn::PointSize, spv::StorageClass::Output);
            }
            return {point_size, ~0U, true};
        default:
            return {}; // per-primitive values in vertex lines have no vertex output
        }
    };
    for (const u32 line : mesh_info.vertex_lines) {
        mesh_vertex_targets.push_back(target(line, false));
    }
    for (const u32 line : mesh_info.primitive_lines) {
        mesh_primitive_targets.push_back(target(line, true));
    }
}

void EmitContext::DefineMeshEmulationOutput() {
    if ((stage != Stage::Mesh && stage != Stage::Task) || !runtime_info.mesh_as_compute) {
        return;
    }
    // u32 arrays: the output MeshEpilogue writes each workgroup's block to
    // (EmitMeshEmulationVertex) and the task payload, offset and argument buffers (RuntimeInfo).
    // Sirit shares identical types, so reuse the u32 storage buffer type when the program's own
    // storage buffers declared it: decorating it again would be invalid SPIR-V.
    AddExtension("SPV_KHR_storage_buffer_storage_class");
    Id struct_pointer{storage_types.U32.array};
    if (!Sirit::ValidId(struct_pointer)) {
        const Id array_type{TypeRuntimeArray(U32[1])};
        Decorate(array_type, spv::Decoration::ArrayStride, 4U);
        const Id struct_type{TypeStruct(array_type)};
        Decorate(struct_type, spv::Decoration::Block);
        MemberDecorate(struct_type, 0, spv::Decoration::Offset, 0U);
        struct_pointer = TypePointer(spv::StorageClass::StorageBuffer, struct_type);
    }
    const auto define = [&](u32 binding, std::string_view name) {
        const Id buffer{AddGlobalVariable(struct_pointer, spv::StorageClass::StorageBuffer)};
        Decorate(buffer, spv::Decoration::Binding, binding);
        Decorate(buffer, spv::Decoration::DescriptorSet, 0U);
        Name(buffer, name);
        if (profile.supported_spirv >= 0x00010400) {
            interfaces.push_back(buffer);
        }
        return buffer;
    };
    mesh_output_u32 = TypePointer(spv::StorageClass::StorageBuffer, U32[1]);
    const bool has_task{runtime_info.mesh_task_payload_binding != ~0U};
    if (has_task) {
        mesh_task_payload_buffer =
            define(runtime_info.mesh_task_payload_binding, "mesh_emulation_task_payload");
    }
    if (stage == Stage::Task) {
        return;
    }
    mesh_output_buffer = define(runtime_info.mesh_output_binding, "mesh_emulation_output");
    if (has_task) {
        mesh_task_offsets_buffer =
            define(runtime_info.mesh_task_offsets_binding, "mesh_emulation_task_offsets");
        mesh_task_args_buffer =
            define(runtime_info.mesh_task_args_binding, "mesh_emulation_task_args");
        mesh_group_index = AddGlobalVariable(TypePointer(spv::StorageClass::Private, U32[1]),
                                             spv::StorageClass::Private);
        Name(mesh_group_index, "mesh_group_index");
        if (profile.supported_spirv >= 0x00010400) {
            interfaces.push_back(mesh_group_index);
        }
    }
}

void EmitContext::DefineOutputs(const IR::Program& program) {
    const Info& info{program.info};
    if (stage == Stage::Task || stage == Stage::Mesh) {
        return; // DefineMesh
    }
    const std::optional<u32> invocations{program.invocations};
    if (runtime_info.convert_depth_mode || info.stores.AnyComponent(IR::Attribute::PositionX) ||
        stage == Stage::VertexB) {
        output_position = DefineOutput(*this, F32[4], invocations, spv::BuiltIn::Position);
    }
    if (info.stores[IR::Attribute::PointSize] || runtime_info.fixed_state_point_size) {
        if (stage == Stage::Fragment) {
            throw NotImplementedException("Storing PointSize in fragment stage");
        }
        output_point_size = DefineOutput(*this, F32[1], invocations, spv::BuiltIn::PointSize);
    }
    if (info.stores.ClipDistances()) {
        if (stage == Stage::Fragment) {
            throw NotImplementedException("Storing ClipDistance in fragment stage");
        }
        if (profile.max_user_clip_distances > 0) {
            const u32 used{(std::min)(profile.max_user_clip_distances, 8u)};
            const std::array<Id, 8> zero{f32_zero_value, f32_zero_value, f32_zero_value,
                                         f32_zero_value, f32_zero_value, f32_zero_value,
                                         f32_zero_value, f32_zero_value};
            const Id type{TypeArray(F32[1], Const(used))};
            const Id initializer{ConstantComposite(type, std::span(zero).subspan(0, used))};
            clip_distances =
                DefineOutput(*this, type, invocations, spv::BuiltIn::ClipDistance, initializer);
        }
    }
    if (info.stores[IR::Attribute::Layer] &&
        (profile.support_viewport_index_layer_non_geometry || stage == Stage::Geometry)) {
        if (stage == Stage::Fragment) {
            throw NotImplementedException("Storing Layer in fragment stage");
        }
        layer = DefineOutput(*this, U32[1], invocations, spv::BuiltIn::Layer);
    }
    if (info.stores[IR::Attribute::ViewportIndex] &&
        (profile.support_viewport_index_layer_non_geometry || stage == Stage::Geometry)) {
        if (stage == Stage::Fragment) {
            throw NotImplementedException("Storing ViewportIndex in fragment stage");
        }
        viewport_index = DefineOutput(*this, U32[1], invocations, spv::BuiltIn::ViewportIndex);
    }
    if (info.stores[IR::Attribute::ViewportMask] && profile.support_viewport_mask) {
        viewport_mask = DefineOutput(*this, TypeArray(U32[1], Const(1u)), std::nullopt,
                                     spv::BuiltIn::ViewportMaskNV);
    }
    for (size_t index = 0; index < IR::NUM_GENERICS; ++index) {
        if (info.stores.Generic(index)) {
            DefineGenericOutput(*this, index, invocations);
        }
    }
    switch (stage) {
    case Stage::TessellationControl:
        if (info.stores_tess_level_outer) {
            const Id type{TypeArray(F32[1], Const(4U))};
            output_tess_level_outer =
                DefineOutput(*this, type, std::nullopt, spv::BuiltIn::TessLevelOuter);
            Decorate(output_tess_level_outer, spv::Decoration::Patch);
        }
        if (info.stores_tess_level_inner) {
            const Id type{TypeArray(F32[1], Const(2U))};
            output_tess_level_inner =
                DefineOutput(*this, type, std::nullopt, spv::BuiltIn::TessLevelInner);
            Decorate(output_tess_level_inner, spv::Decoration::Patch);
        }
        for (size_t index = 0; index < info.uses_patches.size(); ++index) {
            if (!info.uses_patches[index]) {
                continue;
            }
            const Id id{DefineOutput(*this, F32[4], std::nullopt)};
            Decorate(id, spv::Decoration::Patch);
            Decorate(id, spv::Decoration::Location, static_cast<u32>(index));
            patches[index] = id;
        }
        break;
    case Stage::Fragment:
        for (u32 index = 0; index < 8; ++index) {
            const bool need_dual_source = runtime_info.dual_source_blend && index <= 1;
            if (!need_dual_source && !info.stores_frag_color[index] &&
                !profile.need_declared_frag_colors) {
                continue;
            }
            const Id type{GetAttributeType(*this, runtime_info.color_output_types[index])};
            frag_color[index] = DefineOutput(*this, type, std::nullopt);
            // Correct mapping for dual-source blending
            if (runtime_info.dual_source_blend && index <= 1) {
                Decorate(frag_color[index], spv::Decoration::Location, 0u);
                Decorate(frag_color[index], spv::Decoration::Index, index);
                Name(frag_color[index], index == 0 ? "frag_color0" : "frag_color0_secondary");
            } else {
                Decorate(frag_color[index], spv::Decoration::Location, index);
                Name(frag_color[index], fmt::format("frag_color{}", index));
            }
        }
        if (info.stores_frag_depth) {
            frag_depth = DefineOutput(*this, F32[1], std::nullopt);
            Decorate(frag_depth, spv::Decoration::BuiltIn, spv::BuiltIn::FragDepth);
        }
        if (info.stores_sample_mask) {
            const Id array_type{TypeArray(U32[1], Const(1U))};
            sample_mask = DefineOutput(*this, array_type, std::nullopt);
            Decorate(sample_mask, spv::Decoration::BuiltIn, spv::BuiltIn::SampleMask);
        }
        break;
    default:
        break;
    }
}

void EmitContext::DefineRouteMissCounter(IR::Program& program, u32& binding) {
    // DUFOLIUM_ROUTE_MISS_LOG: one storage buffer after the images, for compute programs whose
    // accesses route among their own candidates (PERF-22) with ROUTE_MISS_FULL's fallback.
    Info& info{program.info};
    info.route_miss_counter_words = 0;
    if (!profile.global_memory_route_miss_log || !profile.global_memory_route_miss_full ||
        !profile.global_memory_access_candidates || !profile.select_global_memory_buffer ||
        profile.global_memory_access_candidates_graphics_only ||
        !profile.unified_descriptor_binding || stage != Stage::Compute ||
        !info.native_global_bounds || info.global_access_candidates.empty() ||
        info.storage_buffers_descriptors.empty() ||
        info.storage_buffers_descriptors.size() + 1 > profile.route_miss_storage_buffer_limit) {
        return;
    }
    // Every variant the emitter can make (MaxVariants in DefineGlobalMemoryFunctions).
    static constexpr u32 Variants = 8;
    program_route_miss_words = Variants * Info::ROUTE_MISS_WORDS_PER_VARIANT;
    route_miss_counter =
        AddGlobalVariable(storage_types.U32.array, spv::StorageClass::StorageBuffer);
    Decorate(route_miss_counter, spv::Decoration::Binding, binding);
    Decorate(route_miss_counter, spv::Decoration::DescriptorSet, descriptor_set);
    Name(route_miss_counter, "route_miss_counter");
    if (profile.supported_spirv >= 0x00010400) {
        interfaces.push_back(route_miss_counter);
    }
    ++binding;
    info.route_miss_counter_words = program_route_miss_words;
}

} // namespace Shader::Backend::SPIRV
