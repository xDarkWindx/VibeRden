//! Pure Rust SPIR-V 1.3 binary emitter (`Vec<u32>`).

use std::collections::BTreeMap;

use crate::backend::spirv::emit_alu::{emit_alu_inst, emit_hmma_168_helper, lookup_val};
use crate::backend::spirv::emit_io::{
    emit_clip_position_epilogue, emit_frag_depth_unorm24_prologue, emit_load_cbuf_dynamic,
    emit_store_attr_inst, emit_store_attr_vertex_inst, emit_sysval_inst, emit_terminator_inst,
    emit_tex_inst, input_var_key, ir_writes_frag_depth, output_var_key,
};
use crate::backend::spirv::emit_mem::SsboArrayVar;
use crate::backend::spirv::emit_mem::{MemEmitOutcome, emit_mem_inst};
use crate::backend::spirv::emit_mesh::{MeshRegions, emit_isbe_inst};
use crate::backend::spirv::ops::{
    BUILTIN_BASE_INSTANCE, BUILTIN_CLIP_DISTANCE, BUILTIN_FRAG_COORD, BUILTIN_FRAG_DEPTH,
    BUILTIN_FRONT_FACING, BUILTIN_HELPER_INVOCATION, BUILTIN_INSTANCE_INDEX, BUILTIN_INVOCATION_ID,
    BUILTIN_LAYER, BUILTIN_LOCAL_INVOCATION_ID, BUILTIN_PATCH_VERTICES, BUILTIN_POINT_COORD,
    BUILTIN_POINT_SIZE, BUILTIN_POSITION, BUILTIN_PRIMITIVE_ID, BUILTIN_SAMPLE_ID,
    BUILTIN_SAMPLE_MASK, BUILTIN_SUBGROUP_EQ_MASK, BUILTIN_SUBGROUP_GE_MASK,
    BUILTIN_SUBGROUP_GT_MASK, BUILTIN_SUBGROUP_LE_MASK, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID,
    BUILTIN_SUBGROUP_LT_MASK, BUILTIN_TESS_COORD, BUILTIN_TESS_LEVEL_INNER,
    BUILTIN_TESS_LEVEL_OUTER, BUILTIN_VERTEX_INDEX, BUILTIN_VIEWPORT_INDEX, BUILTIN_WORKGROUP_ID,
    DEC_ARRAY_STRIDE, DEC_BINDING, DEC_BLOCK, DEC_BUILT_IN, DEC_COMPONENT, DEC_DESCRIPTOR_SET,
    DEC_FLAT, DEC_INDEX, DEC_LOCATION, DEC_NO_PERSPECTIVE, DEC_NON_UNIFORM, DEC_OFFSET, DEC_PATCH,
    DEC_XFB_BUFFER, DEC_XFB_STRIDE, EXEC_MODE_DENORM_FLUSH_TO_ZERO, EXEC_MODE_DEPTH_REPLACING,
    EXEC_MODE_EARLY_FRAGMENT_TESTS, EXEC_MODE_INPUT_LINES, EXEC_MODE_INPUT_LINES_ADJACENCY,
    EXEC_MODE_INPUT_POINTS, EXEC_MODE_INPUT_TRIANGLES_ADJACENCY, EXEC_MODE_INVOCATIONS,
    EXEC_MODE_ISOLINES, EXEC_MODE_LOCAL_SIZE, EXEC_MODE_ORIGIN_UPPER_LEFT,
    EXEC_MODE_OUTPUT_LINE_STRIP, EXEC_MODE_OUTPUT_POINTS, EXEC_MODE_OUTPUT_TRIANGLE_STRIP,
    EXEC_MODE_OUTPUT_VERTICES, EXEC_MODE_POINT_MODE, EXEC_MODE_QUADS, EXEC_MODE_SPACING_EQUAL,
    EXEC_MODE_SPACING_FRACTIONAL_EVEN, EXEC_MODE_SPACING_FRACTIONAL_ODD, EXEC_MODE_TRIANGLES,
    EXEC_MODE_VERTEX_ORDER_CCW, EXEC_MODE_VERTEX_ORDER_CW, EXEC_MODE_XFB, GLSL_UMIN,
    OP_ACCESS_CHAIN, OP_BITCAST, OP_COMPOSITE_CONSTRUCT, OP_CONSTANT, OP_CONSTANT_COMPOSITE,
    OP_CONSTANT_FALSE, OP_CONSTANT_TRUE, OP_DECORATE, OP_EMIT_VERTEX, OP_END_PRIMITIVE,
    OP_ENTRY_POINT, OP_EXECUTION_MODE, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_EXTENSION, OP_FMUL,
    OP_FSUB, OP_FUNCTION, OP_FUNCTION_END, OP_LABEL, OP_LOAD, OP_MEMBER_DECORATE, OP_MEMORY_MODEL,
    OP_PHI, OP_SELECT, OP_STORE, OP_TYPE_ARRAY, OP_TYPE_BOOL, OP_TYPE_FLOAT, OP_TYPE_FUNCTION,
    OP_TYPE_INT, OP_TYPE_POINTER, OP_TYPE_STRUCT, OP_TYPE_VECTOR, OP_TYPE_VOID, OP_VARIABLE,
    OP_VECTOR_EXTRACT_DYNAMIC, STORAGE_FUNCTION, STORAGE_INPUT, STORAGE_OUTPUT, STORAGE_UNIFORM,
    STORAGE_UNIFORM_CONSTANT, encode_literal_string, push_op,
};
use crate::backend::spirv::ops::{
    DEC_NON_WRITABLE, DEC_PER_PRIMITIVE_EXT, EXEC_MODE_OUTPUT_LINES_EXT,
    EXEC_MODE_OUTPUT_PRIMITIVES_EXT, EXEC_MODE_OUTPUT_TRIANGLES_EXT, OP_ARRAY_LENGTH,
    OP_BITWISE_AND, OP_ISUB, OP_SAMPLED_IMAGE, OP_SHIFT_RIGHT_LOGICAL, STORAGE_PUSH_CONSTANT,
    STORAGE_STORAGE_BUFFER,
};
use crate::backend::spirv::types::{SpvCapabilities, SpvTypeInterner, SpvTypeKey, emit_type_op};
use crate::backend::spirv::validate::{SPIRV_MAGIC, SPIRV_VERSION_1_3, SPIRV_VERSION_1_4};
use crate::contract::{
    ColorOutputType, DRAW_INSTANCE_OFFSET_PUSH_CONSTANT, DeviceCaps, GeometryInputTopology,
    GeometryOutputTopology, MAX_COLOR_OUTPUT_TARGETS, ShaderError, ShaderStage, TessellationDomain,
    TessellationSpacing, TessellationWinding, TranslateConfig, VertexInputType, XfbConfig,
    XfbVarying, cbuf_descriptor_binding,
};
use crate::header::PixelImap;
use crate::ir::{
    AttrId, BlockId, Inst, IrProgram, IrType, LocalId, StorageImageView, TexTarget, ValueId,
};
use crate::ir::{
    BINDLESS_HEAP_PLACES_BINDING, BINDLESS_HEAP_SAMPLER_BINDING, BINDLESS_HEAP_SAMPLER_COUNT,
    BINDLESS_HEAP_SET, BINDLESS_HEAP_TARGETS, BINDLESS_HEAP_TEXTURE_COUNT,
};
use crate::mesh::MeshTopology;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum VarKey {
    InputPosition,
    OutputPosition,
    InputPointSize,
    OutputPointSize,
    InputPointCoord,
    InputGeneric(u8),
    OutputGeneric(u8),
    OutputColor(u8),
    OutputFragDepth,
    OutputSampleMask,
    InputClipDistance,
    OutputClipDistance,
    InputLayer,
    OutputLayer,
    InputViewportIndex,
    OutputViewportIndex,
    InputPrimitiveId,
    OutputPrimitiveId,
    InputInvocationId,
    InputTessCoord,
    InputTessLevelOuter,
    OutputTessLevelOuter,
    InputTessLevelInner,
    OutputTessLevelInner,
    InputPatchGeneric(u8),
    OutputPatchGeneric(u8),
    InputVertexIndex,
    InputInstanceIndex,
    InputBaseInstance,
    InputSubgroupLocalInvocationId,
    InputSubgroupEqMask,
    InputSubgroupLtMask,
    InputSubgroupLeMask,
    InputSubgroupGtMask,
    InputSubgroupGeMask,
    InputLocalInvocationId,
    InputWorkgroupId,
    InputFrontFacing,
    InputSampleId,
    InputHelperInvocation,
    InputPatchVertices,
}

/// Pointer token [`SpirvBuilder::lookup_tex_var`] returns for a bindless heap texture; never a
/// valid SPIR-V id (ids stay below the bound, far from `u32::MAX`).
pub(super) const HEAP_TEX_PTR: u32 = u32::MAX;

/// Per-component mapping for a generic output split into scalar/sub-vector SPIR-V variables
/// to satisfy `OpExecutionMode Xfb` (`Location` + `Component` + `XfbBuffer`/`XfbStride`/`Offset`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SplitOutputSlot {
    pub(super) var_id: u32,
    pub(super) first_comp: u8,
    pub(super) num_comps: u8,
}

pub(super) struct SpirvBuilder<'a> {
    pub(super) stage: ShaderStage,
    pub(super) ir_program: &'a IrProgram,
    pub(super) input_generic_imap: &'a BTreeMap<u8, PixelImap>,
    pub(super) config: &'a TranslateConfig,
    pub(super) device_caps: DeviceCaps,
    pub(super) next_id: u32,
    pub(super) annotations: Vec<u32>,
    pub(super) types_consts_vars: Vec<u32>,
    pub(super) body: Vec<u32>,
    pub(super) ty_void: u32,
    pub(super) ty_fn: u32,
    pub(super) ty_bool: u32,
    pub(super) ty_u32: u32,
    pub(super) ty_f32: u32,
    pub(super) ty_vec4_f32: u32,
    pub(super) ty_vec4_u32: u32,
    pub(super) ty_ptr_in_vec4: u32,
    pub(super) ty_ptr_out_vec4: u32,
    pub(super) ty_ptr_in_f32: u32,
    pub(super) ty_ptr_out_f32: u32,
    pub(super) ty_ptr_uniform_u32: u32,
    pub(super) types: SpvTypeInterner,
    pub(super) glsl_ext_id: u32,
    pub(super) capabilities: SpvCapabilities,
    pub(super) const_true: Option<u32>,
    pub(super) const_false: Option<u32>,
    pub(super) consts_u32: BTreeMap<u32, u32>,
    pub(super) consts_i32: BTreeMap<i32, u32>,
    pub(super) consts_f32: BTreeMap<u32, u32>,
    pub(super) io_vars: BTreeMap<VarKey, u32>,
    /// Push constant block variable and its `u32` member pointer type, once a load needs them.
    push_constant_block: Option<(u32, u32)>,
    pub(super) split_output_generics: BTreeMap<u8, [SplitOutputSlot; 4]>,
    pub(super) interface_order: Vec<u32>,
    pub(super) cbuf_vars: BTreeMap<u32, (u32, u32, u32)>,
    pub(super) tex2d_vars: BTreeMap<(Option<u32>, u32), (u32, TexTarget, u32)>,
    /// Bindless heap image arrays by heap binding, and the heap sampler array.
    pub(super) heap_image_vars: BTreeMap<u32, u32>,
    pub(super) heap_sampler_var: Option<u32>,
    /// The buffer of `BINDLESS_HEAP_PLACES_BINDING`.
    heap_places_var: Option<u32>,
    /// `(handle id, target)` of the texture instruction being emitted when it reads through the
    /// bindless heap. Set by `emit_tex_inst` around one instruction; [`Self::lookup_tex_var`] then
    /// returns [`HEAP_TEX_PTR`] and [`Self::load_tex`] builds the value from the heap.
    pub(super) tex_heap: Option<(u32, TexTarget)>,
    /// Block type behind each pointer type to a storage buffer block.
    pub(super) ssbo_blocks: BTreeMap<u32, u32>,
    pub(super) ssbo_u32_types: Option<(u32, u32)>,
    pub(super) ssbo_f32_types: Option<(u32, u32)>,
    pub(super) ssbo_vars: BTreeMap<(u32, u32), (u32, u32)>,
    pub(super) ssbo_f32_vars: BTreeMap<u32, u32>,
    pub(super) ssbo_arrays: Vec<SsboArrayVar>,
    /// SPIR-V result of each [`Inst::ElementOffset`], with the element it is for.
    pub(super) element_offsets: BTreeMap<u32, u32>,
    pub(super) storage_image_vars: BTreeMap<StorageImageView, (u32, u32)>,
    pub(super) local_mem_var: Option<(u32, u32)>,
    pub(super) shared_mem_var: Option<(u32, u32)>,
    pub(super) mesh_regions: Option<MeshRegions>,
    pub(super) hmma_168_fn_id: Option<u32>,
}

impl<'a> SpirvBuilder<'a> {
    pub(super) fn new(
        ir_program: &'a IrProgram,
        config: &'a TranslateConfig,
        device_caps: DeviceCaps,
    ) -> Self {
        let mut b = Self {
            stage: ir_program.stage,
            ir_program,
            input_generic_imap: &ir_program.resources.input_generic_imap,
            config,
            device_caps,
            next_id: 1,
            annotations: Vec::new(),
            types_consts_vars: Vec::new(),
            body: Vec::new(),
            ty_void: 0,
            ty_fn: 0,
            ty_bool: 0,
            ty_u32: 0,
            ty_f32: 0,
            ty_vec4_f32: 0,
            ty_vec4_u32: 0,
            ty_ptr_in_vec4: 0,
            ty_ptr_out_vec4: 0,
            ty_ptr_in_f32: 0,
            ty_ptr_out_f32: 0,
            ty_ptr_uniform_u32: 0,
            types: SpvTypeInterner::new(),
            glsl_ext_id: 0,
            capabilities: SpvCapabilities::new(),
            const_true: None,
            const_false: None,
            consts_u32: BTreeMap::new(),
            consts_i32: BTreeMap::new(),
            consts_f32: BTreeMap::new(),
            io_vars: BTreeMap::new(),
            push_constant_block: None,
            split_output_generics: BTreeMap::new(),
            interface_order: Vec::new(),
            cbuf_vars: BTreeMap::new(),
            tex2d_vars: BTreeMap::new(),
            heap_image_vars: BTreeMap::new(),
            heap_sampler_var: None,
            heap_places_var: None,
            tex_heap: None,
            ssbo_blocks: BTreeMap::new(),
            ssbo_u32_types: None,
            ssbo_f32_types: None,
            ssbo_vars: BTreeMap::new(),
            ssbo_f32_vars: BTreeMap::new(),
            ssbo_arrays: Vec::new(),
            element_offsets: BTreeMap::new(),
            storage_image_vars: BTreeMap::new(),
            local_mem_var: None,
            shared_mem_var: None,
            mesh_regions: None,
            hmma_168_fn_id: None,
        };
        b.glsl_ext_id = b.alloc_id();
        b.ty_void = b.alloc_id();
        b.ty_fn = b.alloc_id();
        b.ty_bool = b.alloc_id();
        b.ty_u32 = b.alloc_id();
        b.ty_f32 = b.alloc_id();
        b.ty_vec4_f32 = b.alloc_id();
        b.ty_vec4_u32 = b.alloc_id();
        b.ty_ptr_in_vec4 = b.alloc_id();
        b.ty_ptr_out_vec4 = b.alloc_id();
        b.ty_ptr_in_f32 = b.alloc_id();
        b.ty_ptr_out_f32 = b.alloc_id();
        b.ty_ptr_uniform_u32 = b.alloc_id();

        push_op(&mut b.types_consts_vars, OP_TYPE_VOID, &[b.ty_void]);
        push_op(
            &mut b.types_consts_vars,
            OP_TYPE_FUNCTION,
            &[b.ty_fn, b.ty_void],
        );
        push_op(&mut b.types_consts_vars, OP_TYPE_BOOL, &[b.ty_bool]);
        push_op(&mut b.types_consts_vars, OP_TYPE_INT, &[b.ty_u32, 32, 0]);
        push_op(&mut b.types_consts_vars, OP_TYPE_FLOAT, &[b.ty_f32, 32]);
        push_op(
            &mut b.types_consts_vars,
            OP_TYPE_VECTOR,
            &[b.ty_vec4_f32, b.ty_f32, 4],
        );
        push_op(
            &mut b.types_consts_vars,
            OP_TYPE_VECTOR,
            &[b.ty_vec4_u32, b.ty_u32, 4],
        );
        push_op(
            &mut b.types_consts_vars,
            OP_TYPE_POINTER,
            &[b.ty_ptr_in_vec4, STORAGE_INPUT, b.ty_vec4_f32],
        );
        push_op(
            &mut b.types_consts_vars,
            OP_TYPE_POINTER,
            &[b.ty_ptr_out_vec4, STORAGE_OUTPUT, b.ty_vec4_f32],
        );
        push_op(
            &mut b.types_consts_vars,
            OP_TYPE_POINTER,
            &[b.ty_ptr_in_f32, STORAGE_INPUT, b.ty_f32],
        );
        push_op(
            &mut b.types_consts_vars,
            OP_TYPE_POINTER,
            &[b.ty_ptr_out_f32, STORAGE_OUTPUT, b.ty_f32],
        );
        push_op(
            &mut b.types_consts_vars,
            OP_TYPE_POINTER,
            &[b.ty_ptr_uniform_u32, STORAGE_UNIFORM, b.ty_u32],
        );
        b.preregister_hot_types();
        b
    }

    fn preregister_hot_types(&mut self) {
        // Pre-register hot scalar/vec4/pointer types in the interner so later intern_type calls
        // reuse these exact IDs instead of emitting duplicate OpType* declarations (Wave 22-Prep D1).
        let hot = [
            (
                SpvTypeKey::Int {
                    width: 32,
                    signed: false,
                },
                self.ty_u32,
            ),
            (
                SpvTypeKey::Vector {
                    elem: self.ty_f32,
                    count: 4,
                },
                self.ty_vec4_f32,
            ),
            (
                SpvTypeKey::Vector {
                    elem: self.ty_u32,
                    count: 4,
                },
                self.ty_vec4_u32,
            ),
            (
                SpvTypeKey::Pointer {
                    storage: STORAGE_INPUT,
                    pointee: self.ty_vec4_f32,
                },
                self.ty_ptr_in_vec4,
            ),
            (
                SpvTypeKey::Pointer {
                    storage: STORAGE_OUTPUT,
                    pointee: self.ty_vec4_f32,
                },
                self.ty_ptr_out_vec4,
            ),
            (
                SpvTypeKey::Pointer {
                    storage: STORAGE_INPUT,
                    pointee: self.ty_f32,
                },
                self.ty_ptr_in_f32,
            ),
            (
                SpvTypeKey::Pointer {
                    storage: STORAGE_OUTPUT,
                    pointee: self.ty_f32,
                },
                self.ty_ptr_out_f32,
            ),
            (
                SpvTypeKey::Pointer {
                    storage: STORAGE_UNIFORM,
                    pointee: self.ty_u32,
                },
                self.ty_ptr_uniform_u32,
            ),
        ];
        for (key, id) in hot {
            self.types.insert(key, id);
        }
    }

    pub(super) fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    pub(super) fn type_id(&self, ty: IrType) -> u32 {
        match ty {
            IrType::U1 => self.ty_bool,
            IrType::U32 | IrType::U64 => self.ty_u32,
            IrType::F32 => self.ty_f32,
            IrType::Vec4F32 => self.ty_vec4_f32,
        }
    }

    pub(super) fn const_bool(&mut self, val: bool) -> u32 {
        if val {
            if let Some(id) = self.const_true {
                return id;
            }
            let id = self.alloc_id();
            push_op(
                &mut self.types_consts_vars,
                OP_CONSTANT_TRUE,
                &[self.ty_bool, id],
            );
            self.const_true = Some(id);
            id
        } else {
            if let Some(id) = self.const_false {
                return id;
            }
            let id = self.alloc_id();
            push_op(
                &mut self.types_consts_vars,
                OP_CONSTANT_FALSE,
                &[self.ty_bool, id],
            );
            self.const_false = Some(id);
            id
        }
    }

    pub(super) fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.consts_u32.get(&val) {
            return id;
        }
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_CONSTANT,
            &[self.ty_u32, id, val],
        );
        self.consts_u32.insert(val, id);
        id
    }

    pub(super) fn const_i32(&mut self, val: i32) -> u32 {
        if let Some(&id) = self.consts_i32.get(&val) {
            return id;
        }
        let ty = self.ty_i32();
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_CONSTANT,
            &[ty, id, val.cast_unsigned()],
        );
        self.consts_i32.insert(val, id);
        id
    }

    pub(super) fn const_composite(&mut self, ty: u32, elems: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(elems.len().saturating_add(2));
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(elems);
        push_op(&mut self.types_consts_vars, OP_CONSTANT_COMPOSITE, &ops);
        id
    }

    pub(super) fn const_f32(&mut self, bits: u32) -> u32 {
        if let Some(&id) = self.consts_f32.get(&bits) {
            return id;
        }
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_CONSTANT,
            &[self.ty_f32, id, bits],
        );
        self.consts_f32.insert(bits, id);
        id
    }

    pub(super) fn intern_type(&mut self, key: SpvTypeKey) -> u32 {
        if let Some(id) = self.types.get(key) {
            return id;
        }
        let id = self.alloc_id();
        emit_type_op(key, id, &mut self.types_consts_vars);
        self.types.insert(key, id);
        id
    }

    pub(super) fn ty_struct_u32_pair(&mut self) -> u32 {
        self.intern_type(SpvTypeKey::StructPair {
            first: self.ty_u32,
            second: self.ty_u32,
        })
    }

    pub(super) fn ty_vec2_f32(&mut self) -> u32 {
        self.intern_type(SpvTypeKey::Vector {
            elem: self.ty_f32,
            count: 2,
        })
    }

    pub(super) fn ty_f16(&mut self) -> u32 {
        self.intern_type(SpvTypeKey::Float { width: 16 })
    }

    pub(super) fn ty_vec2_f16(&mut self) -> u32 {
        let f16 = self.ty_f16();
        self.intern_type(SpvTypeKey::Vector {
            elem: f16,
            count: 2,
        })
    }

    pub(super) fn ty_ptr_in_vec2_f32(&mut self) -> u32 {
        let vec2 = self.ty_vec2_f32();
        self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_INPUT,
            pointee: vec2,
        })
    }

    pub(super) fn ty_vec3_u32(&mut self) -> u32 {
        self.intern_type(SpvTypeKey::Vector {
            elem: self.ty_u32,
            count: 3,
        })
    }

    pub(super) fn ty_ptr_in_u32(&mut self) -> u32 {
        self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_INPUT,
            pointee: self.ty_u32,
        })
    }

    pub(super) fn ty_ptr_in_vec3_u32(&mut self) -> u32 {
        let vec3 = self.ty_vec3_u32();
        self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_INPUT,
            pointee: vec3,
        })
    }

    pub(super) fn ty_ptr_in_vec4_u32(&mut self) -> u32 {
        self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_INPUT,
            pointee: self.ty_vec4_u32,
        })
    }

    pub(super) fn ty_ptr_in_vec4_i32(&mut self) -> u32 {
        let vec4_i32 = self.ty_vec4_i32();
        self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_INPUT,
            pointee: vec4_i32,
        })
    }

    pub(super) fn ty_ptr_in_i32(&mut self) -> u32 {
        let i32_ty = self.ty_i32();
        self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_INPUT,
            pointee: i32_ty,
        })
    }

    pub(super) fn ty_ptr_in_bool(&mut self) -> u32 {
        self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_INPUT,
            pointee: self.ty_bool,
        })
    }

    pub(super) fn ty_vec_f32(&mut self, count: u32) -> u32 {
        if count == 4 {
            return self.ty_vec4_f32;
        }
        self.intern_type(SpvTypeKey::Vector {
            elem: self.ty_f32,
            count,
        })
    }

    pub(super) fn ty_vec_u32(&mut self, count: u32) -> u32 {
        if count == 4 {
            return self.ty_vec4_u32;
        }
        self.intern_type(SpvTypeKey::Vector {
            elem: self.ty_u32,
            count,
        })
    }

    pub(super) fn ty_vec_i32(&mut self, count: u32) -> u32 {
        let i32_ty = self.ty_i32();
        self.intern_type(SpvTypeKey::Vector {
            elem: i32_ty,
            count,
        })
    }

    pub(super) fn is_tex_buffer(&self, target: TexTarget, rank: u32) -> bool {
        target == TexTarget::Color1D
            && rank < 128
            && ((self.config.sampled_buffer_tex_mask >> rank) & 1) != 0
    }

    pub(super) fn tex_sampled_type_for_rank(&mut self, rank: u32) -> (u32, bool, bool) {
        if rank < 128 {
            let is_unsigned = ((self.config.uint_tex_mask >> rank) & 1) != 0;
            let is_signed = ((self.config.sint_tex_mask >> rank) & 1) != 0;
            if is_unsigned {
                return (self.ty_u32, true, false);
            }
            if is_signed {
                return (self.ty_i32(), false, true);
            }
        }
        (self.ty_f32, false, false)
    }

    pub(super) fn ty_image_for_rank(&mut self, target: TexTarget, rank: u32) -> u32 {
        let is_buf = target == TexTarget::Color1D
            && rank < 128
            && ((self.config.sampled_buffer_tex_mask >> rank) & 1) != 0;
        let dim = if is_buf {
            self.capabilities.enable(SpvCapabilities::SAMPLED_BUFFER);
            5
        } else {
            if matches!(target, TexTarget::Color1D | TexTarget::ColorArray1D) {
                self.capabilities.enable(SpvCapabilities::SAMPLED_1D);
            }
            if target == TexTarget::ColorArrayCube {
                self.capabilities
                    .enable(SpvCapabilities::SAMPLED_CUBE_ARRAY);
            }
            target.spirv_dim()
        };
        let (sampled_ty, _, _) = self.tex_sampled_type_for_rank(rank);
        self.intern_type(SpvTypeKey::Image {
            sampled_ty,
            dim,
            arrayed: target.is_arrayed(),
            // A multisampled texture is bound as the grid of its samples (`tex_sample_grid`).
            ms: false,
        })
    }

    pub(super) fn ty_sampled_image_for_rank(&mut self, target: TexTarget, rank: u32) -> u32 {
        let img = self.ty_image_for_rank(target, rank);
        self.intern_type(SpvTypeKey::SampledImage { image_ty: img })
    }

    pub(super) fn ty_ptr_uc_sampled_image_for_rank(&mut self, target: TexTarget, rank: u32) -> u32 {
        let si = self.ty_sampled_image_for_rank(target, rank);
        self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_UNIFORM_CONSTANT,
            pointee: si,
        })
    }

    pub(super) fn ty_ptr_uc_image_for_rank(&mut self, target: TexTarget, rank: u32) -> u32 {
        let img = self.ty_image_for_rank(target, rank);
        self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_UNIFORM_CONSTANT,
            pointee: img,
        })
    }

    pub(super) fn ty_i32(&mut self) -> u32 {
        self.intern_type(SpvTypeKey::Int {
            width: 32,
            signed: true,
        })
    }

    pub(super) fn ty_vec4_i32(&mut self) -> u32 {
        let i32_ty = self.ty_i32();
        self.intern_type(SpvTypeKey::Vector {
            elem: i32_ty,
            count: 4,
        })
    }

    pub(super) fn ty_ptr_out_vec4_u32(&mut self) -> u32 {
        self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_OUTPUT,
            pointee: self.ty_vec4_u32,
        })
    }

    pub(super) fn ty_ptr_out_u32(&mut self) -> u32 {
        self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_OUTPUT,
            pointee: self.ty_u32,
        })
    }

    pub(super) fn ty_ptr_out_vec4_i32(&mut self) -> u32 {
        let vec4_i32 = self.ty_vec4_i32();
        self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_OUTPUT,
            pointee: vec4_i32,
        })
    }

    pub(super) fn ty_ptr_out_i32(&mut self) -> u32 {
        let i32_ty = self.ty_i32();
        self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_OUTPUT,
            pointee: i32_ty,
        })
    }

    pub(super) fn ty_ptr_fn(&mut self, ty: IrType) -> Result<u32, ShaderError> {
        let pointee = match ty {
            IrType::U32 => self.ty_u32,
            IrType::U1 => self.ty_bool,
            IrType::F32 => self.ty_f32,
            IrType::U64 | IrType::Vec4F32 => {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "unsupported function local variable type",
                });
            }
        };
        Ok(self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_FUNCTION,
            pointee,
        }))
    }

    pub(super) fn color_output_type(&self, rt: u8) -> Result<ColorOutputType, ShaderError> {
        self.config
            .color_output_types
            .get(usize::from(rt))
            .copied()
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "color output target index out of range",
            })
    }

    pub(super) fn emit_builtin_var(
        &mut self,
        id: u32,
        builtin: u32,
        ptr_ty: u32,
        storage: u32,
        flat: bool,
    ) {
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[id, DEC_BUILT_IN, builtin],
        );
        if flat {
            push_op(&mut self.annotations, OP_DECORATE, &[id, DEC_FLAT]);
        }
        push_op(
            &mut self.types_consts_vars,
            OP_VARIABLE,
            &[ptr_ty, id, storage],
        );
    }

    pub(super) fn declare_sample_mask_var(&mut self, id: u32) {
        let len_one = self.const_u32(1);
        let arr_ty = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_ARRAY,
            &[arr_ty, self.ty_u32, len_one],
        );
        let ptr_arr_ty = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_POINTER,
            &[ptr_arr_ty, STORAGE_OUTPUT, arr_ty],
        );
        self.emit_builtin_var(id, BUILTIN_SAMPLE_MASK, ptr_arr_ty, STORAGE_OUTPUT, false);
    }

    fn per_vertex_input_count(&self) -> Result<Option<u32>, ShaderError> {
        match self.stage {
            ShaderStage::Geometry => {
                let info = self.ir_program.geometry.ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "Geometry shader missing GeometryInfo metadata",
                })?;
                Ok(Some(info.input_topology.vertex_count()))
            }
            ShaderStage::TessControl | ShaderStage::TessEval => Ok(Some(32)),
            _ => Ok(None),
        }
    }

    fn tcs_output_vertex_count(&self) -> Result<u32, ShaderError> {
        let info = self
            .ir_program
            .tess_control
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "TessControl shader missing TessControlInfo metadata",
            })?;
        Ok(info.output_vertices)
    }

    fn ty_ptr_in_per_vertex_or_vec4(&mut self) -> Result<u32, ShaderError> {
        let Some(n) = self.per_vertex_input_count()? else {
            return Ok(self.ty_ptr_in_vec4);
        };
        let len_v = self.const_u32(n);
        let arr_ty = self.intern_type(SpvTypeKey::Array {
            elem: self.ty_vec4_f32,
            len_const: len_v,
        });
        Ok(self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_INPUT,
            pointee: arr_ty,
        }))
    }

    fn ty_ptr_out_per_vertex_or_vec4(&mut self) -> Result<u32, ShaderError> {
        if self.stage != ShaderStage::TessControl {
            return Ok(self.ty_ptr_out_vec4);
        }
        let n = self.tcs_output_vertex_count()?;
        let len_v = self.const_u32(n);
        let arr_ty = self.intern_type(SpvTypeKey::Array {
            elem: self.ty_vec4_f32,
            len_const: len_v,
        });
        Ok(self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_OUTPUT,
            pointee: arr_ty,
        }))
    }

    fn declare_tess_var(&mut self, key: VarKey, id: u32) {
        match key {
            VarKey::InputInvocationId => {
                let ptr_ty = self.ty_ptr_in_u32();
                self.emit_builtin_var(id, BUILTIN_INVOCATION_ID, ptr_ty, STORAGE_INPUT, false);
            }
            VarKey::InputTessCoord => {
                let vec3_f32 = self.ty_vec_f32(3);
                let ptr_ty = self.intern_type(SpvTypeKey::Pointer {
                    storage: STORAGE_INPUT,
                    pointee: vec3_f32,
                });
                self.emit_builtin_var(id, BUILTIN_TESS_COORD, ptr_ty, STORAGE_INPUT, false);
            }
            VarKey::InputTessLevelOuter | VarKey::OutputTessLevelOuter => {
                let storage = if key == VarKey::OutputTessLevelOuter {
                    STORAGE_OUTPUT
                } else {
                    STORAGE_INPUT
                };
                let len4 = self.const_u32(4);
                let arr_ty = self.intern_type(SpvTypeKey::Array {
                    elem: self.ty_f32,
                    len_const: len4,
                });
                let ptr_ty = self.intern_type(SpvTypeKey::Pointer {
                    storage,
                    pointee: arr_ty,
                });
                push_op(&mut self.annotations, OP_DECORATE, &[id, DEC_PATCH]);
                self.emit_builtin_var(id, BUILTIN_TESS_LEVEL_OUTER, ptr_ty, storage, false);
            }
            VarKey::InputTessLevelInner | VarKey::OutputTessLevelInner => {
                let storage = if key == VarKey::OutputTessLevelInner {
                    STORAGE_OUTPUT
                } else {
                    STORAGE_INPUT
                };
                let len2 = self.const_u32(2);
                let arr_ty = self.intern_type(SpvTypeKey::Array {
                    elem: self.ty_f32,
                    len_const: len2,
                });
                let ptr_ty = self.intern_type(SpvTypeKey::Pointer {
                    storage,
                    pointee: arr_ty,
                });
                push_op(&mut self.annotations, OP_DECORATE, &[id, DEC_PATCH]);
                self.emit_builtin_var(id, BUILTIN_TESS_LEVEL_INNER, ptr_ty, storage, false);
            }
            VarKey::InputPatchGeneric(loc) | VarKey::OutputPatchGeneric(loc) => {
                let (storage, ptr_ty) = if matches!(key, VarKey::OutputPatchGeneric(_)) {
                    (STORAGE_OUTPUT, self.ty_ptr_out_vec4)
                } else {
                    (STORAGE_INPUT, self.ty_ptr_in_vec4)
                };
                push_op(&mut self.annotations, OP_DECORATE, &[id, DEC_PATCH]);
                push_op(
                    &mut self.annotations,
                    OP_DECORATE,
                    &[id, DEC_LOCATION, u32::from(loc)],
                );
                push_op(
                    &mut self.types_consts_vars,
                    OP_VARIABLE,
                    &[ptr_ty, id, storage],
                );
            }
            _ => {}
        }
    }

    fn declare_layer_viewport_prim_var(&mut self, key: VarKey, id: u32) -> Result<(), ShaderError> {
        let is_output = matches!(
            key,
            VarKey::OutputLayer | VarKey::OutputViewportIndex | VarKey::OutputPrimitiveId
        );
        let builtin = match key {
            VarKey::InputLayer => {
                if !self.device_caps.supports_geometry_shader {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: 0,
                        detail: "Layer input requires DeviceCaps::supports_geometry_shader",
                    });
                }
                self.capabilities.enable(SpvCapabilities::GEOMETRY);
                BUILTIN_LAYER
            }
            VarKey::InputViewportIndex => {
                if !self.device_caps.supports_multi_viewport {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: 0,
                        detail: "ViewportIndex input requires DeviceCaps::supports_multi_viewport",
                    });
                }
                self.capabilities.enable(SpvCapabilities::MULTI_VIEWPORT);
                BUILTIN_VIEWPORT_INDEX
            }
            VarKey::InputPrimitiveId => {
                if matches!(self.stage, ShaderStage::TessControl | ShaderStage::TessEval) {
                    self.capabilities.enable(SpvCapabilities::TESSELLATION);
                } else {
                    if !self.device_caps.supports_geometry_shader {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: 0,
                            detail: "PrimitiveId input requires DeviceCaps::supports_geometry_shader",
                        });
                    }
                    self.capabilities.enable(SpvCapabilities::GEOMETRY);
                }
                BUILTIN_PRIMITIVE_ID
            }
            VarKey::OutputLayer => {
                if matches!(self.stage, ShaderStage::Vertex | ShaderStage::TessEval) {
                    if !self.device_caps.supports_shader_viewport_index_layer {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: 0,
                            detail: "Layer/ViewportIndex output requires DeviceCaps::supports_shader_viewport_index_layer",
                        });
                    }
                    self.capabilities
                        .enable(SpvCapabilities::SHADER_VIEWPORT_INDEX_LAYER_EXT);
                } else {
                    self.capabilities.enable(SpvCapabilities::GEOMETRY);
                }
                BUILTIN_LAYER
            }
            VarKey::OutputViewportIndex => {
                if matches!(self.stage, ShaderStage::Vertex | ShaderStage::TessEval) {
                    if !self.device_caps.supports_shader_viewport_index_layer {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: 0,
                            detail: "Layer/ViewportIndex output requires DeviceCaps::supports_shader_viewport_index_layer",
                        });
                    }
                    self.capabilities
                        .enable(SpvCapabilities::SHADER_VIEWPORT_INDEX_LAYER_EXT);
                } else {
                    if !self.device_caps.supports_multi_viewport {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: 0,
                            detail: "ViewportIndex output requires DeviceCaps::supports_multi_viewport",
                        });
                    }
                    self.capabilities.enable(SpvCapabilities::MULTI_VIEWPORT);
                }
                BUILTIN_VIEWPORT_INDEX
            }
            _ => {
                self.capabilities.enable(SpvCapabilities::GEOMETRY);
                BUILTIN_PRIMITIVE_ID
            }
        };
        let storage = if is_output {
            STORAGE_OUTPUT
        } else {
            STORAGE_INPUT
        };
        let ty_i32 = self.ty_i32();
        let ptr_ty = self.intern_type(SpvTypeKey::Pointer {
            storage,
            pointee: ty_i32,
        });
        self.emit_builtin_var(
            id,
            builtin,
            ptr_ty,
            storage,
            !is_output && self.stage == ShaderStage::Fragment,
        );
        if is_output {
            let attr_idx = match key {
                VarKey::OutputLayer => Some(25_u8),
                VarKey::OutputViewportIndex => Some(26_u8),
                _ => None,
            };
            if let Some(v) = attr_idx.and_then(|a| self.active_xfb().and_then(|x| x.varying_at(a)))
            {
                self.emit_xfb_decorations(id, v);
            }
        }
        Ok(())
    }

    fn declare_special_builtin_var(&mut self, key: VarKey, id: u32) -> Result<(), ShaderError> {
        match key {
            VarKey::InputPointSize => {
                let n = self
                    .per_vertex_input_count()?
                    .ok_or(ShaderError::InvalidSpirv {
                        word_offset: 0,
                        reason: "InputPointSize requires per-vertex input stage",
                    })?;
                let len_c = self.const_u32(n);
                let arr_ty = self.intern_type(SpvTypeKey::Array {
                    elem: self.ty_f32,
                    len_const: len_c,
                });
                let ptr_ty = self.intern_type(SpvTypeKey::Pointer {
                    storage: STORAGE_INPUT,
                    pointee: arr_ty,
                });
                self.emit_builtin_var(id, BUILTIN_POINT_SIZE, ptr_ty, STORAGE_INPUT, false);
            }
            VarKey::OutputPointSize => {
                let ptr_ty = if self.stage == ShaderStage::TessControl {
                    let n = self.tcs_output_vertex_count()?;
                    let len_c = self.const_u32(n);
                    let arr_ty = self.intern_type(SpvTypeKey::Array {
                        elem: self.ty_f32,
                        len_const: len_c,
                    });
                    self.intern_type(SpvTypeKey::Pointer {
                        storage: STORAGE_OUTPUT,
                        pointee: arr_ty,
                    })
                } else {
                    self.ty_ptr_out_f32
                };
                self.emit_builtin_var(id, BUILTIN_POINT_SIZE, ptr_ty, STORAGE_OUTPUT, false);
                if let Some(v) = self.active_xfb().and_then(|x| x.varying_at(27)) {
                    self.emit_xfb_decorations(id, v);
                }
            }
            VarKey::InputPointCoord => {
                let ptr_ty = self.ty_ptr_in_vec2_f32();
                self.emit_builtin_var(id, BUILTIN_POINT_COORD, ptr_ty, STORAGE_INPUT, false);
            }
            VarKey::InputClipDistance | VarKey::OutputClipDistance => {
                if !self.device_caps.supports_shader_clip_distance {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: 0,
                        detail: "ClipDistance requires DeviceCaps::supports_shader_clip_distance",
                    });
                }
                self.capabilities.enable(SpvCapabilities::CLIP_DISTANCE);
                let arr_len = if key == VarKey::OutputClipDistance
                    && self.stage == ShaderStage::Vertex
                    && self.config.user_clip_enable != 0
                {
                    8u32.saturating_sub(self.config.user_clip_enable.leading_zeros())
                } else {
                    8
                };
                let len_const = self.const_u32(arr_len);
                let base_arr = self.intern_type(SpvTypeKey::Array {
                    elem: self.ty_f32,
                    len_const,
                });
                let (storage, pointee) = if key == VarKey::InputClipDistance {
                    let ty = if let Some(n) = self.per_vertex_input_count()? {
                        let len_v = self.const_u32(n);
                        self.intern_type(SpvTypeKey::Array {
                            elem: base_arr,
                            len_const: len_v,
                        })
                    } else {
                        base_arr
                    };
                    (STORAGE_INPUT, ty)
                } else {
                    let ty = if self.stage == ShaderStage::TessControl {
                        let n = self.tcs_output_vertex_count()?;
                        let len_v = self.const_u32(n);
                        self.intern_type(SpvTypeKey::Array {
                            elem: base_arr,
                            len_const: len_v,
                        })
                    } else {
                        base_arr
                    };
                    (STORAGE_OUTPUT, ty)
                };
                let ptr_ty = self.intern_type(SpvTypeKey::Pointer { storage, pointee });
                self.emit_builtin_var(id, BUILTIN_CLIP_DISTANCE, ptr_ty, storage, false);
            }
            VarKey::InputLayer
            | VarKey::InputViewportIndex
            | VarKey::InputPrimitiveId
            | VarKey::OutputLayer
            | VarKey::OutputViewportIndex
            | VarKey::OutputPrimitiveId => self.declare_layer_viewport_prim_var(key, id)?,
            VarKey::InputSubgroupEqMask
            | VarKey::InputSubgroupLtMask
            | VarKey::InputSubgroupLeMask
            | VarKey::InputSubgroupGtMask
            | VarKey::InputSubgroupGeMask => {
                self.capabilities
                    .enable(SpvCapabilities::GROUP_NON_UNIFORM_BALLOT);
                let builtin = match key {
                    VarKey::InputSubgroupEqMask => BUILTIN_SUBGROUP_EQ_MASK,
                    VarKey::InputSubgroupLtMask => BUILTIN_SUBGROUP_LT_MASK,
                    VarKey::InputSubgroupLeMask => BUILTIN_SUBGROUP_LE_MASK,
                    VarKey::InputSubgroupGtMask => BUILTIN_SUBGROUP_GT_MASK,
                    _ => BUILTIN_SUBGROUP_GE_MASK,
                };
                let ptr_ty = self.ty_ptr_in_vec4_u32();
                self.emit_builtin_var(
                    id,
                    builtin,
                    ptr_ty,
                    STORAGE_INPUT,
                    self.stage == ShaderStage::Fragment,
                );
            }
            _ => {}
        }
        Ok(())
    }

    fn declare_input_generic_var(&mut self, loc: u8, id: u32) -> Result<(), ShaderError> {
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[id, DEC_LOCATION, u32::from(loc)],
        );
        let per_primitive = self.stage == ShaderStage::Fragment
            && self
                .config
                .per_primitive_generics
                .checked_shr(u32::from(loc))
                .is_some_and(|bits| bits & 1 != 0);
        if per_primitive {
            // Written once per primitive by a mesh program: nothing to interpolate.
            self.capabilities.enable(SpvCapabilities::MESH_SHADING_EXT);
            push_op(
                &mut self.annotations,
                OP_DECORATE,
                &[id, DEC_PER_PRIMITIVE_EXT],
            );
        } else if self.stage == ShaderStage::Fragment {
            match self
                .input_generic_imap
                .get(&loc)
                .copied()
                .unwrap_or(PixelImap::Perspective)
            {
                PixelImap::Constant => {
                    push_op(&mut self.annotations, OP_DECORATE, &[id, DEC_FLAT]);
                }
                PixelImap::ScreenLinear => {
                    push_op(
                        &mut self.annotations,
                        OP_DECORATE,
                        &[id, DEC_NO_PERSPECTIVE],
                    );
                }
                PixelImap::Perspective => {}
                PixelImap::Unused => {
                    return Err(ShaderError::InvalidSpirv {
                        word_offset: 0,
                        reason: "fragment generic input has Unused interpolation mode",
                    });
                }
            }
        }
        let ptr_ty = if self.stage == ShaderStage::Vertex {
            match self
                .config
                .vertex_input_types
                .get(usize::from(loc))
                .copied()
                .unwrap_or_default()
            {
                VertexInputType::Float | VertexInputType::Constant => {
                    self.ty_ptr_in_per_vertex_or_vec4()?
                }
                VertexInputType::Uint => self.ty_ptr_in_vec4_u32(),
                VertexInputType::Sint => self.ty_ptr_in_vec4_i32(),
            }
        } else {
            self.ty_ptr_in_per_vertex_or_vec4()?
        };
        push_op(
            &mut self.types_consts_vars,
            OP_VARIABLE,
            &[ptr_ty, id, STORAGE_INPUT],
        );
        Ok(())
    }

    pub(super) fn active_xfb(&self) -> Option<&XfbConfig> {
        if !matches!(
            self.stage,
            ShaderStage::Vertex | ShaderStage::TessEval | ShaderStage::Geometry
        ) {
            return None;
        }
        self.config
            .xfb
            .as_deref()
            .filter(|x| !x.varyings.is_empty())
    }

    pub(super) fn xfb_has_generic(&self, loc: u8) -> bool {
        self.active_xfb().is_some_and(|x| x.has_generic(loc))
    }

    fn emit_xfb_decorations(&mut self, var_id: u32, v: XfbVarying) {
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[var_id, DEC_XFB_BUFFER, u32::from(v.buffer)],
        );
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[var_id, DEC_XFB_STRIDE, u32::from(v.stride)],
        );
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[var_id, DEC_OFFSET, u32::from(v.offset)],
        );
    }

    pub(super) fn declare_output_generic_split(
        &mut self,
        loc: u8,
    ) -> Result<[SplitOutputSlot; 4], ShaderError> {
        if let Some(&existing) = self.split_output_generics.get(&loc) {
            return Ok(existing);
        }
        let base_attr = 32_u8.saturating_add(loc.saturating_mul(4));
        let mut xfb_comps: [Option<XfbVarying>; 4] = [None; 4];
        if let Some(xfb) = self.active_xfb() {
            for c in 0_u8..4 {
                if let Some(slot) = xfb_comps.get_mut(usize::from(c)) {
                    *slot = xfb.varying_at(base_attr.saturating_add(c));
                }
            }
        }
        let mut slots = [SplitOutputSlot {
            var_id: 0,
            first_comp: 0,
            num_comps: 0,
        }; 4];
        let mut elem: u8 = 0;
        while elem < 4 {
            let xfb_v = xfb_comps.get(usize::from(elem)).copied().flatten();
            let num_comps: u8 = if let Some(v) = xfb_v {
                let rem = 4_u8.saturating_sub(elem);
                if v.components == 0 || v.components > rem {
                    return Err(ShaderError::InvalidSpirv {
                        word_offset: 0,
                        reason: "Xfb generic varying component range exceeds vec4 boundary",
                    });
                }
                v.components
            } else {
                let mut next_c = 4_u8;
                let mut probe = elem.saturating_add(1);
                while probe < 4 {
                    if xfb_comps
                        .get(usize::from(probe))
                        .copied()
                        .flatten()
                        .is_some()
                    {
                        next_c = probe;
                        break;
                    }
                    probe = probe.saturating_add(1);
                }
                next_c.saturating_sub(elem)
            };
            let var_id = self.alloc_id();
            let elem_ty = if num_comps == 1 {
                self.ty_f32
            } else {
                self.ty_vec_f32(u32::from(num_comps))
            };
            let ptr_ty = self.intern_type(SpvTypeKey::Pointer {
                storage: STORAGE_OUTPUT,
                pointee: elem_ty,
            });
            push_op(
                &mut self.annotations,
                OP_DECORATE,
                &[var_id, DEC_LOCATION, u32::from(loc)],
            );
            if elem > 0 {
                push_op(
                    &mut self.annotations,
                    OP_DECORATE,
                    &[var_id, DEC_COMPONENT, u32::from(elem)],
                );
            }
            if let Some(v) = xfb_v {
                self.emit_xfb_decorations(var_id, v);
            }
            push_op(
                &mut self.types_consts_vars,
                OP_VARIABLE,
                &[ptr_ty, var_id, STORAGE_OUTPUT],
            );
            self.interface_order.push(var_id);
            let slot_info = SplitOutputSlot {
                var_id,
                first_comp: elem,
                num_comps,
            };
            for c in elem..elem.saturating_add(num_comps) {
                if let Some(dst) = slots.get_mut(usize::from(c)) {
                    *dst = slot_info;
                }
            }
            elem = elem.saturating_add(num_comps);
        }
        self.split_output_generics.insert(loc, slots);
        Ok(slots)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one arm per input/output slot kind, each a handful of decorations"
    )]
    pub(super) fn declare_io_var(&mut self, key: VarKey) -> Result<u32, ShaderError> {
        if let Some(&id) = self.io_vars.get(&key) {
            return Ok(id);
        }
        let id = self.alloc_id();
        match key {
            VarKey::InputPosition => {
                let (builtin, ptr_ty) = if matches!(
                    self.stage,
                    ShaderStage::Geometry | ShaderStage::TessControl | ShaderStage::TessEval
                ) {
                    (BUILTIN_POSITION, self.ty_ptr_in_per_vertex_or_vec4()?)
                } else {
                    (BUILTIN_FRAG_COORD, self.ty_ptr_in_vec4)
                };
                self.emit_builtin_var(id, builtin, ptr_ty, STORAGE_INPUT, false);
            }
            VarKey::OutputPosition => {
                let ptr_ty = self.ty_ptr_out_per_vertex_or_vec4()?;
                self.emit_builtin_var(id, BUILTIN_POSITION, ptr_ty, STORAGE_OUTPUT, false);
                if let Some(v) = self.active_xfb().and_then(|x| x.varying_at(28)) {
                    self.emit_xfb_decorations(id, v);
                }
            }
            VarKey::InputInvocationId
            | VarKey::InputTessCoord
            | VarKey::InputTessLevelOuter
            | VarKey::OutputTessLevelOuter
            | VarKey::InputTessLevelInner
            | VarKey::OutputTessLevelInner
            | VarKey::InputPatchGeneric(_)
            | VarKey::OutputPatchGeneric(_) => self.declare_tess_var(key, id),
            VarKey::InputPointSize
            | VarKey::OutputPointSize
            | VarKey::InputPointCoord
            | VarKey::InputClipDistance
            | VarKey::OutputClipDistance
            | VarKey::InputLayer
            | VarKey::OutputLayer
            | VarKey::InputViewportIndex
            | VarKey::OutputViewportIndex
            | VarKey::InputPrimitiveId
            | VarKey::OutputPrimitiveId
            | VarKey::InputSubgroupEqMask
            | VarKey::InputSubgroupLtMask
            | VarKey::InputSubgroupLeMask
            | VarKey::InputSubgroupGtMask
            | VarKey::InputSubgroupGeMask => self.declare_special_builtin_var(key, id)?,
            VarKey::InputGeneric(loc) => self.declare_input_generic_var(loc, id)?,
            VarKey::OutputGeneric(loc) => {
                push_op(
                    &mut self.annotations,
                    OP_DECORATE,
                    &[id, DEC_LOCATION, u32::from(loc)],
                );
                let ptr_ty = self.ty_ptr_out_per_vertex_or_vec4()?;
                push_op(
                    &mut self.types_consts_vars,
                    OP_VARIABLE,
                    &[ptr_ty, id, STORAGE_OUTPUT],
                );
            }
            VarKey::OutputColor(rt) => {
                let ptr_ty = match self.color_output_type(rt)? {
                    ColorOutputType::Float => self.ty_ptr_out_vec4,
                    ColorOutputType::Uint => self.ty_ptr_out_vec4_u32(),
                    ColorOutputType::Sint => self.ty_ptr_out_vec4_i32(),
                };
                if self.config.dual_source_blend && self.stage == ShaderStage::Fragment && rt < 2 {
                    push_op(&mut self.annotations, OP_DECORATE, &[id, DEC_LOCATION, 0]);
                    push_op(
                        &mut self.annotations,
                        OP_DECORATE,
                        &[id, DEC_INDEX, u32::from(rt)],
                    );
                } else {
                    push_op(
                        &mut self.annotations,
                        OP_DECORATE,
                        &[id, DEC_LOCATION, u32::from(rt)],
                    );
                }
                push_op(
                    &mut self.types_consts_vars,
                    OP_VARIABLE,
                    &[ptr_ty, id, STORAGE_OUTPUT],
                );
            }
            VarKey::OutputFragDepth => {
                self.emit_builtin_var(
                    id,
                    BUILTIN_FRAG_DEPTH,
                    self.ty_ptr_out_f32,
                    STORAGE_OUTPUT,
                    false,
                );
            }
            VarKey::OutputSampleMask => self.declare_sample_mask_var(id),
            VarKey::InputVertexIndex
            | VarKey::InputInstanceIndex
            | VarKey::InputBaseInstance
            | VarKey::InputSubgroupLocalInvocationId => {
                let builtin = match key {
                    VarKey::InputVertexIndex => BUILTIN_VERTEX_INDEX,
                    VarKey::InputInstanceIndex => BUILTIN_INSTANCE_INDEX,
                    VarKey::InputBaseInstance => {
                        self.capabilities.enable(SpvCapabilities::DRAW_PARAMETERS);
                        BUILTIN_BASE_INSTANCE
                    }
                    _ => {
                        self.capabilities.enable(SpvCapabilities::GROUP_NON_UNIFORM);
                        BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID
                    }
                };
                let ptr_ty = self.ty_ptr_in_u32();
                self.emit_builtin_var(
                    id,
                    builtin,
                    ptr_ty,
                    STORAGE_INPUT,
                    self.stage == ShaderStage::Fragment,
                );
            }
            VarKey::InputLocalInvocationId | VarKey::InputWorkgroupId => {
                let builtin = if key == VarKey::InputLocalInvocationId {
                    BUILTIN_LOCAL_INVOCATION_ID
                } else {
                    BUILTIN_WORKGROUP_ID
                };
                let ptr_ty = self.ty_ptr_in_vec3_u32();
                self.emit_builtin_var(id, builtin, ptr_ty, STORAGE_INPUT, false);
            }
            VarKey::InputFrontFacing => {
                let ptr_ty = self.ty_ptr_in_bool();
                self.emit_builtin_var(id, BUILTIN_FRONT_FACING, ptr_ty, STORAGE_INPUT, false);
            }
            VarKey::InputHelperInvocation => {
                let ptr_ty = self.ty_ptr_in_bool();
                self.emit_builtin_var(id, BUILTIN_HELPER_INVOCATION, ptr_ty, STORAGE_INPUT, false);
            }
            VarKey::InputSampleId => {
                self.capabilities
                    .enable(SpvCapabilities::SAMPLE_RATE_SHADING);
                let ptr_ty = self.ty_ptr_in_u32();
                self.emit_builtin_var(id, BUILTIN_SAMPLE_ID, ptr_ty, STORAGE_INPUT, true);
            }
            VarKey::InputPatchVertices => {
                let ptr_ty = self.ty_ptr_in_u32();
                self.emit_builtin_var(id, BUILTIN_PATCH_VERTICES, ptr_ty, STORAGE_INPUT, false);
            }
        }
        self.io_vars.insert(key, id);
        self.interface_order.push(id);
        Ok(id)
    }

    pub(super) fn declare_tex2d(
        &mut self,
        binding: u32,
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
        target: TexTarget,
        rank: u32,
    ) -> Result<(), ShaderError> {
        if self
            .tex2d_vars
            .contains_key(&(cbuf_binding, cbuf_byte_offset))
        {
            return Ok(());
        }
        if target == TexTarget::ColorArrayCube && !self.device_caps.supports_image_cube_array {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "CubeArray texture requires VkPhysicalDeviceFeatures::imageCubeArray",
            });
        }
        let ptr_ty = if self.is_tex_buffer(target, rank) {
            self.ty_ptr_uc_image_for_rank(target, rank)
        } else {
            self.ty_ptr_uc_sampled_image_for_rank(target, rank)
        };
        let var_id = self.alloc_id();
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[var_id, DEC_DESCRIPTOR_SET, 0],
        );
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[var_id, DEC_BINDING, binding],
        );
        push_op(
            &mut self.types_consts_vars,
            OP_VARIABLE,
            &[ptr_ty, var_id, STORAGE_UNIFORM_CONSTANT],
        );
        self.tex2d_vars
            .insert((cbuf_binding, cbuf_byte_offset), (var_id, target, rank));
        Ok(())
    }

    pub(super) fn lookup_tex_var(
        &self,
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
    ) -> Result<(u32, TexTarget, u32), ShaderError> {
        if let Some((_, target)) = self.tex_heap {
            // Heap textures have no per-rank metadata (float, normalized, not a buffer).
            return Ok((HEAP_TEX_PTR, target, u32::MAX));
        }
        self.tex2d_vars
            .get(&(cbuf_binding, cbuf_byte_offset))
            .copied()
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "undeclared texture binding (run collect_resources first)",
            })
    }

    /// Declares the bindless texture heap arrays the program reads (`DescriptorSet 1`).
    pub(super) fn declare_bindless_heap(&mut self, bindings: u8) -> Result<(), ShaderError> {
        if bindings == 0 {
            return Ok(());
        }
        if !self.device_caps.supports_bindless_texture_heap {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "bindless texture heap requires DeviceCaps::supports_bindless_texture_heap",
            });
        }
        self.capabilities
            .enable(SpvCapabilities::SHADER_NON_UNIFORM);
        self.capabilities
            .enable(SpvCapabilities::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
        let sampler_ty = self.intern_type(SpvTypeKey::Sampler);
        let sampler_len = self.const_u32(BINDLESS_HEAP_SAMPLER_COUNT);
        let sampler_arr = self.intern_type(SpvTypeKey::Array {
            elem: sampler_ty,
            len_const: sampler_len,
        });
        let sampler_var = self.declare_heap_var(sampler_arr, BINDLESS_HEAP_SAMPLER_BINDING);
        self.heap_sampler_var = Some(sampler_var);
        let (ptr_block, _) = self.ensure_ssbo_u32_types();
        let places_var = self.declare_ssbo_var(
            ptr_block,
            None,
            BINDLESS_HEAP_SET,
            BINDLESS_HEAP_PLACES_BINDING,
        );
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[places_var, DEC_NON_WRITABLE],
        );
        self.heap_places_var = Some(places_var);
        for target in BINDLESS_HEAP_TARGETS {
            let Some(binding) = target.heap_binding() else {
                continue;
            };
            if bindings & (1u8 << binding) == 0 {
                continue;
            }
            if target == TexTarget::ColorArrayCube && !self.device_caps.supports_image_cube_array {
                return Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "CubeArray texture requires VkPhysicalDeviceFeatures::imageCubeArray",
                });
            }
            if matches!(target, TexTarget::Color1D | TexTarget::ColorArray1D) {
                self.capabilities.enable(SpvCapabilities::SAMPLED_1D);
            }
            if target == TexTarget::ColorArrayCube {
                self.capabilities
                    .enable(SpvCapabilities::SAMPLED_CUBE_ARRAY);
            }
            let img_ty = self.ty_image_for_rank(target, u32::MAX);
            let len = self.const_u32(BINDLESS_HEAP_TEXTURE_COUNT);
            let arr = self.intern_type(SpvTypeKey::Array {
                elem: img_ty,
                len_const: len,
            });
            let var = self.declare_heap_var(arr, binding);
            self.heap_image_vars.insert(binding, var);
        }
        Ok(())
    }

    fn declare_heap_var(&mut self, array_ty: u32, binding: u32) -> u32 {
        let ptr_ty = self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_UNIFORM_CONSTANT,
            pointee: array_ty,
        });
        let var_id = self.alloc_id();
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[var_id, DEC_DESCRIPTOR_SET, BINDLESS_HEAP_SET],
        );
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[var_id, DEC_BINDING, binding],
        );
        push_op(
            &mut self.types_consts_vars,
            OP_VARIABLE,
            &[ptr_ty, var_id, STORAGE_UNIFORM_CONSTANT],
        );
        var_id
    }

    pub(super) fn decorate_non_uniform(&mut self, id: u32) {
        push_op(&mut self.annotations, OP_DECORATE, &[id, DEC_NON_UNIFORM]);
    }

    pub(super) fn emit_u32_op(&mut self, op: u16, a: u32, b: u32) -> u32 {
        let id = self.alloc_id();
        push_op(&mut self.body, op, &[self.ty_u32, id, a, b]);
        id
    }

    fn emit_umin(&mut self, a: u32, b: u32) -> u32 {
        let id = self.alloc_id();
        push_op(
            &mut self.body,
            OP_EXT_INST,
            &[self.ty_u32, id, self.glsl_ext_id, GLSL_UMIN, a, b],
        );
        id
    }

    /// The place in the heap of the texture in `slot` of the guest's pool.
    fn emit_heap_place(&mut self, slot: u32) -> Option<u32> {
        let places_var = self.heap_places_var?;
        let (_, ptr_word) = self.ensure_ssbo_u32_types();
        let zero = self.const_u32(0);
        let one = self.const_u32(1);
        let len = self.alloc_id();
        push_op(
            &mut self.body,
            OP_ARRAY_LENGTH,
            &[self.ty_u32, len, places_var, 0],
        );
        let last = self.emit_u32_op(OP_ISUB, len, one);
        let index = self.emit_umin(slot, last);
        let ptr = self.alloc_id();
        push_op(
            &mut self.body,
            OP_ACCESS_CHAIN,
            &[ptr_word, ptr, places_var, zero, index],
        );
        let place = self.alloc_id();
        push_op(&mut self.body, OP_LOAD, &[self.ty_u32, place, ptr]);
        Some(place)
    }

    /// Loads a texture value from a pointer returned by [`Self::lookup_tex_var`]: a plain load,
    /// or for [`HEAP_TEX_PTR`] the heap element of the current handle (the place of slot
    /// `handle & 0xFFFFF`,
    /// `tsc = handle >> 20`, or the TIC index when samplers are linked), as the hardware indexes
    /// its texture and sampler pools. `ty` selects a sampled image or an image.
    pub(super) fn load_tex(&mut self, ty: u32, id: u32, ptr: u32) -> Result<(), ShaderError> {
        if ptr != HEAP_TEX_PTR {
            push_op(&mut self.body, OP_LOAD, &[ty, id, ptr]);
            return Ok(());
        }
        let (handle, target) = self.tex_heap.ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "heap texture load outside a heap texture instruction",
        })?;
        let missing = || ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "undeclared bindless heap binding (run collect_resources first)",
        };
        let binding = target.heap_binding().ok_or_else(missing)?;
        let image_var = self
            .heap_image_vars
            .get(&binding)
            .copied()
            .ok_or_else(missing)?;
        let tic_mask = self.const_u32(0x000F_FFFF);
        let tic_raw = self.emit_u32_op(OP_BITWISE_AND, handle, tic_mask);
        let place = self.emit_heap_place(tic_raw).ok_or_else(missing)?;
        self.decorate_non_uniform(place);
        let img_ty = self.ty_image_for_rank(target, u32::MAX);
        let img_ptr_ty = self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_UNIFORM_CONSTANT,
            pointee: img_ty,
        });
        let img_ptr = self.alloc_id();
        push_op(
            &mut self.body,
            OP_ACCESS_CHAIN,
            &[img_ptr_ty, img_ptr, image_var, place],
        );
        self.decorate_non_uniform(img_ptr);
        let si_ty = self.ty_sampled_image_for_rank(target, u32::MAX);
        if ty != si_ty {
            push_op(&mut self.body, OP_LOAD, &[img_ty, id, img_ptr]);
            self.decorate_non_uniform(id);
            return Ok(());
        }
        let image = self.alloc_id();
        push_op(&mut self.body, OP_LOAD, &[img_ty, image, img_ptr]);
        self.decorate_non_uniform(image);
        let sampler_var = self.heap_sampler_var.ok_or_else(missing)?;
        let sampler_last = self.const_u32(BINDLESS_HEAP_SAMPLER_COUNT - 1);
        let sampler_raw = if self.config.linked_tsc {
            tic_raw
        } else {
            let shift = self.const_u32(20);
            self.emit_u32_op(OP_SHIFT_RIGHT_LOGICAL, handle, shift)
        };
        let sampler_index = self.emit_umin(sampler_raw, sampler_last);
        self.decorate_non_uniform(sampler_index);
        let sampler_ty = self.intern_type(SpvTypeKey::Sampler);
        let sampler_ptr_ty = self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_UNIFORM_CONSTANT,
            pointee: sampler_ty,
        });
        let sampler_ptr = self.alloc_id();
        push_op(
            &mut self.body,
            OP_ACCESS_CHAIN,
            &[sampler_ptr_ty, sampler_ptr, sampler_var, sampler_index],
        );
        self.decorate_non_uniform(sampler_ptr);
        let sampler = self.alloc_id();
        push_op(&mut self.body, OP_LOAD, &[sampler_ty, sampler, sampler_ptr]);
        self.decorate_non_uniform(sampler);
        push_op(
            &mut self.body,
            OP_SAMPLED_IMAGE,
            &[si_ty, id, image, sampler],
        );
        self.decorate_non_uniform(id);
        Ok(())
    }

    pub(super) fn is_tex_unnormalized(&self, rank: u32) -> bool {
        self.config
            .unnormalized_tex_mask
            .checked_shr(rank)
            .is_some_and(|v| (v & 1) != 0)
    }

    pub(super) fn declare_cbuf(
        &mut self,
        guest_slot: u32,
        descriptor_binding: u32,
        max_byte_offset: u32,
    ) {
        let vec4_count = (max_byte_offset / 16).saturating_add(1);
        let len_id = self.const_u32(vec4_count);
        let arr_ty = self.alloc_id();
        let struct_ty = self.alloc_id();
        let ptr_ty = self.alloc_id();
        let var_id = self.alloc_id();

        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[arr_ty, DEC_ARRAY_STRIDE, 16],
        );
        push_op(
            &mut self.annotations,
            OP_MEMBER_DECORATE,
            &[struct_ty, 0, DEC_OFFSET, 0],
        );
        push_op(&mut self.annotations, OP_DECORATE, &[struct_ty, DEC_BLOCK]);
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[var_id, DEC_DESCRIPTOR_SET, 0],
        );
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[var_id, DEC_BINDING, descriptor_binding],
        );

        let as_ssbo = guest_slot < 32 && (self.config.cbuf_as_ssbo_mask & (1u32 << guest_slot)) != 0;
        let storage_class = if as_ssbo {
            STORAGE_STORAGE_BUFFER
        } else {
            STORAGE_UNIFORM
        };
        if as_ssbo {
            push_op(
                &mut self.annotations,
                OP_DECORATE,
                &[var_id, DEC_NON_WRITABLE],
            );
        }
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_ARRAY,
            &[arr_ty, self.ty_vec4_u32, len_id],
        );
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_STRUCT,
            &[struct_ty, arr_ty],
        );
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_POINTER,
            &[ptr_ty, storage_class, struct_ty],
        );
        push_op(
            &mut self.types_consts_vars,
            OP_VARIABLE,
            &[ptr_ty, var_id, storage_class],
        );
        let ptr_u32_ty = if as_ssbo {
            self.intern_type(SpvTypeKey::Pointer {
                storage: STORAGE_STORAGE_BUFFER,
                pointee: self.ty_u32,
            })
        } else {
            self.ty_ptr_uniform_u32
        };
        self.cbuf_vars
            .insert(guest_slot, (var_id, vec4_count, ptr_u32_ty));
    }

    /// Emits a pointer to the [`DRAW_INSTANCE_OFFSET_PUSH_CONSTANT`] member. The block is declared on
    /// first use, so shaders that never read the instance ID need no push constant range.
    pub(super) fn draw_instance_offset_ptr(&mut self) -> u32 {
        let (var_id, member_ptr_ty) = if let Some(ids) = self.push_constant_block {
            ids
        } else {
            let struct_ty = self.alloc_id();
            let ptr_ty = self.alloc_id();
            let member_ptr_ty = self.alloc_id();
            let var_id = self.alloc_id();
            push_op(
                &mut self.annotations,
                OP_MEMBER_DECORATE,
                &[
                    struct_ty,
                    0,
                    DEC_OFFSET,
                    DRAW_INSTANCE_OFFSET_PUSH_CONSTANT.offset,
                ],
            );
            push_op(&mut self.annotations, OP_DECORATE, &[struct_ty, DEC_BLOCK]);
            push_op(
                &mut self.types_consts_vars,
                OP_TYPE_STRUCT,
                &[struct_ty, self.ty_u32],
            );
            push_op(
                &mut self.types_consts_vars,
                OP_TYPE_POINTER,
                &[ptr_ty, STORAGE_PUSH_CONSTANT, struct_ty],
            );
            push_op(
                &mut self.types_consts_vars,
                OP_TYPE_POINTER,
                &[member_ptr_ty, STORAGE_PUSH_CONSTANT, self.ty_u32],
            );
            push_op(
                &mut self.types_consts_vars,
                OP_VARIABLE,
                &[ptr_ty, var_id, STORAGE_PUSH_CONSTANT],
            );
            self.push_constant_block = Some((var_id, member_ptr_ty));
            (var_id, member_ptr_ty)
        };
        let member = self.const_u32(0);
        let id = self.alloc_id();
        push_op(
            &mut self.body,
            OP_ACCESS_CHAIN,
            &[member_ptr_ty, id, var_id, member],
        );
        id
    }
}

/// Component `comp` of a vertex attribute no stream feeds (`Vibeden` `emit_spirv_context_get_set.cpp`).
const fn constant_attribute_bits(comp: u32) -> u32 {
    if comp == 3 { 1.0_f32.to_bits() } else { 0 }
}

fn emit_load_attr_inst(b: &mut SpirvBuilder<'_>, attr: AttrId) -> Result<u32, ShaderError> {
    let (key, comp) = input_var_key(b.stage, attr).ok_or(ShaderError::InvalidSpirv {
        word_offset: 0,
        reason: "invalid input attribute for stage",
    })?;
    if b.stage == ShaderStage::Vertex
        && let AttrId::Generic(loc, _) = attr
        && b.config
            .vertex_input_types
            .get(usize::from(loc))
            .copied()
            .unwrap_or_default()
            == VertexInputType::Constant
    {
        return Ok(b.const_f32(constant_attribute_bits(comp)));
    }
    let var_id = b.declare_io_var(key)?;
    if matches!(
        key,
        VarKey::InputLayer | VarKey::InputViewportIndex | VarKey::InputPrimitiveId
    ) {
        let ty_i32 = b.ty_i32();
        let loaded = b.alloc_id();
        let res_id = b.alloc_id();
        push_op(&mut b.body, OP_LOAD, &[ty_i32, loaded, var_id]);
        push_op(&mut b.body, OP_BITCAST, &[b.ty_u32, res_id, loaded]);
        return Ok(res_id);
    }
    let idx_id = b.const_u32(comp);
    let ptr_id = b.alloc_id();
    let res_id = b.alloc_id();
    if b.stage == ShaderStage::Vertex
        && let AttrId::Generic(loc, _) = attr
    {
        match b
            .config
            .vertex_input_types
            .get(usize::from(loc))
            .copied()
            .unwrap_or_default()
        {
            VertexInputType::Float => {}
            VertexInputType::Constant => {
                return Ok(b.const_f32(constant_attribute_bits(comp)));
            }
            VertexInputType::Uint => {
                let ptr_ty = b.ty_ptr_in_u32();
                let loaded = b.alloc_id();
                push_op(
                    &mut b.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_ty, ptr_id, var_id, idx_id],
                );
                push_op(&mut b.body, OP_LOAD, &[b.ty_u32, loaded, ptr_id]);
                push_op(&mut b.body, OP_BITCAST, &[b.ty_f32, res_id, loaded]);
                return Ok(res_id);
            }
            VertexInputType::Sint => {
                let ptr_ty = b.ty_ptr_in_i32();
                let i32_ty = b.ty_i32();
                let loaded = b.alloc_id();
                push_op(
                    &mut b.body,
                    OP_ACCESS_CHAIN,
                    &[ptr_ty, ptr_id, var_id, idx_id],
                );
                push_op(&mut b.body, OP_LOAD, &[i32_ty, loaded, ptr_id]);
                push_op(&mut b.body, OP_BITCAST, &[b.ty_f32, res_id, loaded]);
                return Ok(res_id);
            }
        }
    }
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[b.ty_ptr_in_f32, ptr_id, var_id, idx_id],
    );
    push_op(&mut b.body, OP_LOAD, &[b.ty_f32, res_id, ptr_id]);
    if b.stage == ShaderStage::Fragment
        && b.config.invert_point_coord_y
        && attr == AttrId::PointCoord(1)
    {
        let one_id = b.const_f32(1.0_f32.to_bits());
        let inv_id = b.alloc_id();
        push_op(&mut b.body, OP_FSUB, &[b.ty_f32, inv_id, one_id, res_id]);
        return Ok(inv_id);
    }
    let mut coord = res_id;
    if attr == AttrId::Position(1)
        && let Some(height_bits) = b.config.lower_left_frag_coord_height_bits
    {
        let height_id = b.const_f32(height_bits);
        coord = b.alloc_id();
        push_op(&mut b.body, OP_FSUB, &[b.ty_f32, coord, height_id, res_id]);
    }
    let samples = match attr {
        AttrId::Position(0) => b.config.sample_grid[0],
        AttrId::Position(1) => b.config.sample_grid[1],
        _ => 1,
    };
    if b.stage == ShaderStage::Fragment && samples > 1 {
        let part = b.const_f32(f32::from(samples).recip().to_bits());
        let pixel = b.alloc_id();
        push_op(&mut b.body, OP_FMUL, &[b.ty_f32, pixel, coord, part]);
        coord = pixel;
    }
    Ok(coord)
}

fn emit_load_attr_vertex_inst(
    b: &mut SpirvBuilder<'_>,
    attr: AttrId,
    vertex: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    if !matches!(
        b.stage,
        ShaderStage::Geometry | ShaderStage::TessControl | ShaderStage::TessEval
    ) {
        return Err(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "LoadAttrVertex only valid in geometry or tessellation stage",
        });
    }
    let (key, comp) = input_var_key(b.stage, attr).ok_or(ShaderError::InvalidSpirv {
        word_offset: 0,
        reason: "invalid per-vertex input attribute for stage",
    })?;
    let var_id = b.declare_io_var(key)?;
    let raw_v_id = lookup_val(vertex, val_map)?;
    // #298 [D6]: clamp dynamic vertex index to 0..vertex_count - 1 to prevent SPIR-V OOB UB.
    let max_v = b
        .per_vertex_input_count()?
        .ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "LoadAttrVertex requires per-vertex input stage",
        })?
        .saturating_sub(1);
    let max_v_id = b.const_u32(max_v);
    let v_id = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[b.ty_u32, v_id, b.glsl_ext_id, GLSL_UMIN, raw_v_id, max_v_id],
    );
    let ptr_id = b.alloc_id();
    let res_id = b.alloc_id();
    if key == VarKey::InputPointSize {
        push_op(
            &mut b.body,
            OP_ACCESS_CHAIN,
            &[b.ty_ptr_in_f32, ptr_id, var_id, v_id],
        );
    } else {
        let comp_id = b.const_u32(comp);
        push_op(
            &mut b.body,
            OP_ACCESS_CHAIN,
            &[b.ty_ptr_in_f32, ptr_id, var_id, v_id, comp_id],
        );
    }
    push_op(&mut b.body, OP_LOAD, &[b.ty_f32, res_id, ptr_id]);
    Ok(res_id)
}

#[expect(
    clippy::too_many_lines,
    reason = "indexed attribute SPIR-V switch handles scalar/vector/constant vertex inputs uniformly"
)]
fn emit_load_attr_indexed_inst(
    b: &mut SpirvBuilder<'_>,
    byte_offset: ValueId,
    vertex: Option<ValueId>,
    active_slot_mask: u32,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    if matches!(
        b.stage,
        ShaderStage::Geometry | ShaderStage::TessControl | ShaderStage::TessEval
    ) && vertex.is_none()
    {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "LoadAttrIndexed in per-vertex stage requires explicit vertex index",
        });
    }
    if b.stage == ShaderStage::Fragment && vertex.is_some() {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "LoadAttrIndexed in fragment stage cannot use vertex index",
        });
    }
    let off_id = lookup_val(byte_offset, val_map)?;
    if active_slot_mask == 0 {
        return Ok(b.const_f32(0));
    }
    let c80 = b.const_u32(0x80);
    let rel = b.alloc_id();
    push_op(
        &mut b.body,
        crate::backend::spirv::ops::OP_ISUB,
        &[b.ty_u32, rel, off_id, c80],
    );
    let c4 = b.const_u32(4);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c31 = b.const_u32(31);
    let raw_slot = b.alloc_id();
    push_op(
        &mut b.body,
        crate::backend::spirv::ops::OP_SHIFT_RIGHT_LOGICAL,
        &[b.ty_u32, raw_slot, rel, c4],
    );
    let slot = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[b.ty_u32, slot, b.glsl_ext_id, GLSL_UMIN, raw_slot, c31],
    );
    let word_off = b.alloc_id();
    push_op(
        &mut b.body,
        crate::backend::spirv::ops::OP_SHIFT_RIGHT_LOGICAL,
        &[b.ty_u32, word_off, rel, c2],
    );
    let comp = b.alloc_id();
    push_op(
        &mut b.body,
        crate::backend::spirv::ops::OP_BITWISE_AND,
        &[b.ty_u32, comp, word_off, c3],
    );

    let load_slot_vec4 = |b: &mut SpirvBuilder<'_>, s: u8| -> Result<u32, ShaderError> {
        let vi_ty = if b.stage == ShaderStage::Vertex {
            b.config
                .vertex_input_types
                .get(usize::from(s))
                .copied()
                .unwrap_or_default()
        } else {
            VertexInputType::Float
        };
        if vi_ty == VertexInputType::Constant {
            let v_id = b.alloc_id();
            let [c0, c1, c2, c3] = [0, 1, 2, 3].map(|c| b.const_f32(constant_attribute_bits(c)));
            push_op(
                &mut b.body,
                OP_COMPOSITE_CONSTRUCT,
                &[b.ty_vec4_f32, v_id, c0, c1, c2, c3],
            );
            return Ok(v_id);
        }
        let var_id = b.declare_io_var(VarKey::InputGeneric(s))?;
        let v_id = b.alloc_id();
        if let Some(v_val) = vertex {
            let raw_v = lookup_val(v_val, val_map)?;
            let max_v = b.per_vertex_input_count()?.unwrap_or(1).saturating_sub(1);
            let max_v_id = b.const_u32(max_v);
            let clamped_v = b.alloc_id();
            push_op(
                &mut b.body,
                OP_EXT_INST,
                &[
                    b.ty_u32,
                    clamped_v,
                    b.glsl_ext_id,
                    GLSL_UMIN,
                    raw_v,
                    max_v_id,
                ],
            );
            let ptr_id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_ACCESS_CHAIN,
                &[b.ty_ptr_in_vec4, ptr_id, var_id, clamped_v],
            );
            push_op(&mut b.body, OP_LOAD, &[b.ty_vec4_f32, v_id, ptr_id]);
            return Ok(v_id);
        }
        match vi_ty {
            VertexInputType::Float | VertexInputType::Constant => {
                push_op(&mut b.body, OP_LOAD, &[b.ty_vec4_f32, v_id, var_id]);
                Ok(v_id)
            }
            VertexInputType::Uint => {
                push_op(&mut b.body, OP_LOAD, &[b.ty_vec4_u32, v_id, var_id]);
                let bc = b.alloc_id();
                push_op(&mut b.body, OP_BITCAST, &[b.ty_vec4_f32, bc, v_id]);
                Ok(bc)
            }
            VertexInputType::Sint => {
                let v4i = b.ty_vec4_i32();
                push_op(&mut b.body, OP_LOAD, &[v4i, v_id, var_id]);
                let bc = b.alloc_id();
                push_op(&mut b.body, OP_BITCAST, &[b.ty_vec4_f32, bc, v_id]);
                Ok(bc)
            }
        }
    };

    let mut acc = b.const_f32(0);
    for s in 0u8..32u8 {
        if (active_slot_mask & (1u32 << s)) == 0 {
            continue;
        }
        let s_vec = load_slot_vec4(b, s)?;
        let s_comp = b.alloc_id();
        push_op(
            &mut b.body,
            OP_VECTOR_EXTRACT_DYNAMIC,
            &[b.ty_f32, s_comp, s_vec, comp],
        );
        let s_const = b.const_u32(u32::from(s));
        let eq_id = b.alloc_id();
        push_op(
            &mut b.body,
            crate::backend::spirv::ops::OP_IEQUAL,
            &[b.ty_bool, eq_id, slot, s_const],
        );
        let next_acc = b.alloc_id();
        push_op(
            &mut b.body,
            OP_SELECT,
            &[b.ty_f32, next_acc, eq_id, s_comp, acc],
        );
        acc = next_acc;
    }
    Ok(acc)
}

fn emit_block_inst(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    inst: &Inst,
    block_labels: &BTreeMap<BlockId, u32>,
    local_vars: &BTreeMap<LocalId, (u32, IrType)>,
    val_map: &BTreeMap<ValueId, u32>,
    phi_pred_patches: &mut Vec<(usize, BlockId)>,
) -> Result<Option<u32>, ShaderError> {
    if emit_terminator_inst(b, inst, block_labels, val_map)? {
        return Ok(None);
    }
    match inst {
        &Inst::LoadLocal(local) => {
            let &(var_id, ty) = local_vars.get(&local).ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "undeclared function local variable",
            })?;
            let res = b.alloc_id();
            let ty_id = b.type_id(ty);
            b.load_tex(ty_id, res, var_id)?;
            Ok(Some(res))
        }
        &Inst::StoreLocal { local, value } => {
            let &(var_id, _) = local_vars.get(&local).ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "undeclared function local variable",
            })?;
            let src = lookup_val(value, val_map)?;
            push_op(&mut b.body, OP_STORE, &[var_id, src]);
            Ok(None)
        }
        Inst::Phi { ty, incoming } => {
            let id = b.alloc_id();
            let ty_id = b.type_id(*ty);
            let mut ops = Vec::with_capacity(incoming.len().saturating_mul(2).saturating_add(2));
            ops.push(ty_id);
            ops.push(id);
            let base_word = b.body.len();
            for (pair_idx, &(pred_blk, val)) in incoming.iter().enumerate() {
                let val_id = lookup_val(val, val_map)?;
                let lbl =
                    block_labels
                        .get(&pred_blk)
                        .copied()
                        .ok_or(ShaderError::InvalidSpirv {
                            word_offset: 0,
                            reason: "missing Phi predecessor block label",
                        })?;
                ops.push(val_id);
                ops.push(lbl);
                // Patch predecessor label after block loop in case a predecessor split its CFG
                // (e.g. bounds-guarded local/shared memory access).
                let patch_idx = base_word
                    .saturating_add(4)
                    .saturating_add(pair_idx.saturating_mul(2));
                phi_pred_patches.push((patch_idx, pred_blk));
            }
            push_op(&mut b.body, OP_PHI, &ops);
            Ok(Some(id))
        }
        &Inst::ConstU32(val) => Ok(Some(b.const_u32(val))),
        &Inst::ConstF32(bits) => Ok(Some(b.const_f32(bits))),
        &Inst::ConstBool(val) => Ok(Some(b.const_bool(val))),
        &Inst::LoadAttr { attr } => Ok(Some(emit_load_attr_inst(b, attr)?)),
        &Inst::LoadAttrVertex { attr, vertex } => {
            Ok(Some(emit_load_attr_vertex_inst(b, attr, vertex, val_map)?))
        }
        &Inst::LoadAttrIndexed {
            byte_offset,
            vertex,
            active_slot_mask,
        } => Ok(Some(emit_load_attr_indexed_inst(
            b,
            byte_offset,
            vertex,
            active_slot_mask,
            val_map,
        )?)),
        &Inst::StoreAttr { attr, value } => {
            emit_store_attr_inst(b, attr, value, val_map)?;
            Ok(None)
        }
        &Inst::StoreAttrVertex {
            attr,
            vertex,
            value,
        } => {
            emit_store_attr_vertex_inst(b, attr, vertex, value, val_map)?;
            Ok(None)
        }
        &Inst::EmitVertex => {
            emit_clip_position_epilogue(b)?;
            push_op(&mut b.body, OP_EMIT_VERTEX, &[]);
            Ok(None)
        }
        &Inst::EndPrimitive => {
            push_op(&mut b.body, OP_END_PRIMITIVE, &[]);
            Ok(None)
        }
        &Inst::LoadCbuf {
            binding,
            byte_offset,
        } => {
            let (var_id, _, ptr_u32_ty) =
                b.cbuf_vars
                    .get(&binding)
                    .copied()
                    .ok_or(ShaderError::InvalidSpirv {
                        word_offset: 0,
                        reason: "undeclared cbuf binding (run collect_resources first)",
                    })?;
            let zero_id = b.const_u32(0);
            let vec_idx = b.const_u32(byte_offset / 16);
            let comp_idx = b.const_u32((byte_offset % 16) / 4);
            let ptr_id = b.alloc_id();
            let res_id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_ACCESS_CHAIN,
                &[
                    ptr_u32_ty,
                    ptr_id,
                    var_id,
                    zero_id,
                    vec_idx,
                    comp_idx,
                ],
            );
            push_op(&mut b.body, OP_LOAD, &[b.ty_u32, res_id, ptr_id]);
            Ok(Some(res_id))
        }
        &Inst::LoadCbufDynamic {
            binding,
            byte_offset,
        } => Ok(Some(emit_load_cbuf_dynamic(
            b,
            binding,
            byte_offset,
            val_map,
        )?)),
        &Inst::LoadSysVal(sv) => Ok(Some(emit_sysval_inst(b, sv)?)),
        Inst::LoadIsbeInput { .. }
        | Inst::LoadIsbeOutput { .. }
        | Inst::StoreIsbeAttr { .. }
        | Inst::StoreIsbeMap { .. } => emit_isbe_inst(b, cur_label, inst, val_map),
        _ => match emit_mem_inst(b, cur_label, inst, val_map)? {
            MemEmitOutcome::HandledValue(id) => Ok(Some(id)),
            MemEmitOutcome::HandledVoid => Ok(None),
            MemEmitOutcome::NotMem => {
                if let Some(id) = emit_tex_inst(b, inst, val_map)? {
                    Ok(Some(id))
                } else {
                    emit_alu_inst(b, inst, val_map)
                }
            }
        },
    }
}

/// Emits a valid SPIR-V 1.3 binary (`Vec<u32>`) from an [`IrProgram`] using default `Float`
/// Fragment color output types.
pub fn emit_spirv(program: &IrProgram, caps: &DeviceCaps) -> Result<Vec<u32>, ShaderError> {
    emit_spirv_with_outputs(
        program,
        caps,
        &[ColorOutputType::Float; MAX_COLOR_OUTPUT_TARGETS],
    )
}

/// Emits a valid SPIR-V 1.3 binary (`Vec<u32>`) from an [`IrProgram`] with explicit per-target
/// Fragment [`ColorOutputType`] bindings (`location = 0..8`).
pub fn emit_spirv_with_outputs(
    program: &IrProgram,
    caps: &DeviceCaps,
    color_output_types: &[ColorOutputType; MAX_COLOR_OUTPUT_TARGETS],
) -> Result<Vec<u32>, ShaderError> {
    let cfg = TranslateConfig {
        color_output_types: *color_output_types,
        ..TranslateConfig::default()
    };
    emit_spirv_with_config(program, caps, &cfg)
}

fn emit_stage_execution_modes(
    b: &SpirvBuilder<'_>,
    stage: ShaderStage,
    main_fn_id: u32,
    quantize_frag_depth: bool,
    early_fragment_tests: bool,
    words: &mut Vec<u32>,
) {
    match stage {
        ShaderStage::Fragment => {
            push_op(
                words,
                OP_EXECUTION_MODE,
                &[main_fn_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
            );
            if early_fragment_tests {
                push_op(
                    words,
                    OP_EXECUTION_MODE,
                    &[main_fn_id, EXEC_MODE_EARLY_FRAGMENT_TESTS],
                );
            }
            if quantize_frag_depth {
                push_op(
                    words,
                    OP_EXECUTION_MODE,
                    &[main_fn_id, EXEC_MODE_DEPTH_REPLACING],
                );
            }
        }
        ShaderStage::TessControl => {
            if let Some(tcs) = b.ir_program.tess_control {
                push_op(
                    words,
                    OP_EXECUTION_MODE,
                    &[main_fn_id, EXEC_MODE_OUTPUT_VERTICES, tcs.output_vertices],
                );
            }
        }
        ShaderStage::TessEval => {
            if let Some(tes) = b.ir_program.tess_eval {
                let domain_mode = match tes.domain {
                    TessellationDomain::Triangles => EXEC_MODE_TRIANGLES,
                    TessellationDomain::Quads => EXEC_MODE_QUADS,
                    TessellationDomain::Isolines => EXEC_MODE_ISOLINES,
                };
                let spacing_mode = match tes.spacing {
                    TessellationSpacing::Equal => EXEC_MODE_SPACING_EQUAL,
                    TessellationSpacing::FractionalEven => EXEC_MODE_SPACING_FRACTIONAL_EVEN,
                    TessellationSpacing::FractionalOdd => EXEC_MODE_SPACING_FRACTIONAL_ODD,
                };
                let winding_mode = match tes.winding {
                    TessellationWinding::Cw => EXEC_MODE_VERTEX_ORDER_CW,
                    TessellationWinding::Ccw => EXEC_MODE_VERTEX_ORDER_CCW,
                };
                push_op(words, OP_EXECUTION_MODE, &[main_fn_id, domain_mode]);
                push_op(words, OP_EXECUTION_MODE, &[main_fn_id, spacing_mode]);
                push_op(words, OP_EXECUTION_MODE, &[main_fn_id, winding_mode]);
                if tes.point_mode {
                    push_op(
                        words,
                        OP_EXECUTION_MODE,
                        &[main_fn_id, EXEC_MODE_POINT_MODE],
                    );
                }
            }
        }
        ShaderStage::Geometry => {
            if let Some(gs) = b.ir_program.geometry {
                let in_mode = match gs.input_topology {
                    GeometryInputTopology::Points => EXEC_MODE_INPUT_POINTS,
                    GeometryInputTopology::Lines => EXEC_MODE_INPUT_LINES,
                    GeometryInputTopology::LinesAdjacency => EXEC_MODE_INPUT_LINES_ADJACENCY,
                    GeometryInputTopology::Triangles => EXEC_MODE_TRIANGLES,
                    GeometryInputTopology::TrianglesAdjacency => {
                        EXEC_MODE_INPUT_TRIANGLES_ADJACENCY
                    }
                };
                let out_mode = match gs.output_topology {
                    GeometryOutputTopology::Points => EXEC_MODE_OUTPUT_POINTS,
                    GeometryOutputTopology::LineStrip => EXEC_MODE_OUTPUT_LINE_STRIP,
                    GeometryOutputTopology::TriangleStrip => EXEC_MODE_OUTPUT_TRIANGLE_STRIP,
                };
                push_op(
                    words,
                    OP_EXECUTION_MODE,
                    &[main_fn_id, EXEC_MODE_INVOCATIONS, gs.invocations],
                );
                push_op(words, OP_EXECUTION_MODE, &[main_fn_id, in_mode]);
                push_op(
                    words,
                    OP_EXECUTION_MODE,
                    &[
                        main_fn_id,
                        EXEC_MODE_OUTPUT_VERTICES,
                        gs.max_output_vertices,
                    ],
                );
                push_op(words, OP_EXECUTION_MODE, &[main_fn_id, out_mode]);
            }
        }
        ShaderStage::Task | ShaderStage::Mesh => {
            if let Some(mesh) = &b.ir_program.mesh {
                let mut mode = |operands: &[u32]| {
                    let mut ops = vec![main_fn_id];
                    ops.extend_from_slice(operands);
                    push_op(words, OP_EXECUTION_MODE, &ops);
                };
                mode(&[EXEC_MODE_LOCAL_SIZE, mesh.threads, 1, 1]);
                if stage == ShaderStage::Mesh {
                    mode(&[EXEC_MODE_OUTPUT_VERTICES, mesh.max_vertices]);
                    mode(&[EXEC_MODE_OUTPUT_PRIMITIVES_EXT, mesh.max_primitives]);
                    mode(&[match mesh.topology {
                        MeshTopology::Points => EXEC_MODE_OUTPUT_POINTS,
                        MeshTopology::Lines => EXEC_MODE_OUTPUT_LINES_EXT,
                        MeshTopology::Triangles => EXEC_MODE_OUTPUT_TRIANGLES_EXT,
                    }]);
                }
            }
        }
        ShaderStage::Compute => {
            let local_size = if b.config.compute_local_size == [1, 1, 1] {
                b.ir_program.compute_local_size
            } else {
                b.config.compute_local_size
            };
            push_op(
                words,
                OP_EXECUTION_MODE,
                &[
                    main_fn_id,
                    EXEC_MODE_LOCAL_SIZE,
                    local_size[0],
                    local_size[1],
                    local_size[2],
                ],
            );
        }
        ShaderStage::Vertex => {}
    }
    if b.capabilities.contains(SpvCapabilities::TRANSFORM_FEEDBACK) {
        push_op(words, OP_EXECUTION_MODE, &[main_fn_id, EXEC_MODE_XFB]);
    }
    if b.ir_program.fp32_denorm_flush {
        push_op(
            words,
            OP_EXECUTION_MODE,
            &[main_fn_id, EXEC_MODE_DENORM_FLUSH_TO_ZERO, 32],
        );
    }
}

/// Ids of the variables declared in the global section `words`.
fn global_variables(words: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut rest = words;
    while let Some(&head) = rest.first() {
        let count = usize::try_from(head >> 16).unwrap_or(1).max(1);
        if head & 0xFFFF == u32::from(OP_VARIABLE)
            && let Some(&id) = rest.get(2)
        {
            out.push(id);
        }
        rest = rest.get(count..).unwrap_or(&[]);
    }
    out
}

fn assemble_spirv_module(
    b: &SpirvBuilder<'_>,
    stage: ShaderStage,
    exec_model: u32,
    main_fn_id: u32,
    quantize_frag_depth: bool,
    early_fragment_tests: bool,
) -> Vec<u32> {
    // `SPV_EXT_mesh_shader` needs SPIR-V 1.4, where the entry point lists every global variable.
    let mesh_shading = b.capabilities.contains(SpvCapabilities::MESH_SHADING_EXT);
    let version = if mesh_shading {
        SPIRV_VERSION_1_4
    } else {
        SPIRV_VERSION_1_3
    };
    let mut words = vec![SPIRV_MAGIC, version, 0, b.next_id, 0];
    b.capabilities.emit_into(&mut words);
    if b.capabilities
        .contains(SpvCapabilities::ATOMIC_FLOAT32_ADD_EXT)
    {
        push_op(
            &mut words,
            OP_EXTENSION,
            &encode_literal_string("SPV_EXT_shader_atomic_float_add"),
        );
    }
    if b.capabilities
        .contains(SpvCapabilities::SHADER_VIEWPORT_INDEX_LAYER_EXT)
    {
        push_op(
            &mut words,
            OP_EXTENSION,
            &encode_literal_string("SPV_EXT_shader_viewport_index_layer"),
        );
    }
    if b.capabilities
        .contains(SpvCapabilities::DEMOTE_TO_HELPER_INVOCATION)
    {
        push_op(
            &mut words,
            OP_EXTENSION,
            &encode_literal_string("SPV_EXT_demote_to_helper_invocation"),
        );
    }
    if b.capabilities.contains(SpvCapabilities::SHADER_NON_UNIFORM) {
        push_op(
            &mut words,
            OP_EXTENSION,
            &encode_literal_string("SPV_EXT_descriptor_indexing"),
        );
    }
    if b.capabilities
        .contains(SpvCapabilities::DENORM_FLUSH_TO_ZERO)
    {
        push_op(
            &mut words,
            OP_EXTENSION,
            &encode_literal_string("SPV_KHR_float_controls"),
        );
    }

    if mesh_shading {
        push_op(
            &mut words,
            OP_EXTENSION,
            &encode_literal_string("SPV_EXT_mesh_shader"),
        );
    }

    let mut ext_ops = vec![b.glsl_ext_id];
    ext_ops.extend_from_slice(&encode_literal_string("GLSL.std.450"));
    push_op(&mut words, OP_EXT_INST_IMPORT, &ext_ops);

    push_op(&mut words, OP_MEMORY_MODEL, &[0, 1]);

    // List every declared Input/Output variable in OpEntryPoint (including any lazily declared
    // during body emission when emit_spirv is called directly without collect_resources).
    let mut ep_ops = vec![exec_model, main_fn_id];
    ep_ops.extend_from_slice(&encode_literal_string("main"));
    if mesh_shading {
        ep_ops.extend(global_variables(&b.types_consts_vars));
    } else {
        ep_ops.extend_from_slice(&b.interface_order);
    }
    push_op(&mut words, OP_ENTRY_POINT, &ep_ops);

    emit_stage_execution_modes(
        b,
        stage,
        main_fn_id,
        quantize_frag_depth,
        early_fragment_tests,
        &mut words,
    );

    words.extend_from_slice(&b.annotations);
    words.extend_from_slice(&b.types_consts_vars);
    words.extend_from_slice(&b.body);
    words
}

struct DeclaredResources {
    fixed_ps_var: Option<u32>,
    clip_init: Option<(u32, u32)>,
    vs_vec4_output_defaults: Vec<u32>,
    vs_split_output_defaults: Vec<SplitOutputSlot>,
    frag_depth_vars: Option<(u32, u32)>,
    early_fragment_tests: bool,
}

fn declare_program_resources(
    b: &mut SpirvBuilder<'_>,
    program: &IrProgram,
    fixed_ps: Option<u32>,
    quantize_frag_depth: bool,
) -> Result<DeclaredResources, ShaderError> {
    for &attr in &program.resources.input_attrs {
        let (key, _) = input_var_key(program.stage, attr).ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "invalid input attribute for stage",
        })?;
        let _ = b.declare_io_var(key)?;
    }
    // Vertex outputs the guest never stores read as (0, 0, 0, 1) on hardware, so a VS that writes
    // only `Position.xy` still rasterizes with `w = 1` (FE NX2 fullscreen composite).
    let mut vs_vec4_output_defaults = Vec::new();
    let mut vs_split_output_defaults: Vec<SplitOutputSlot> = Vec::new();
    for &attr in &program.resources.output_attrs {
        let (key, _) = output_var_key(program.stage, attr).ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "invalid output attribute for stage",
        })?;
        if let VarKey::OutputGeneric(loc) = key
            && b.xfb_has_generic(loc)
        {
            let slots = b.declare_output_generic_split(loc)?;
            if b.stage == ShaderStage::Vertex {
                for slot in slots {
                    if !vs_split_output_defaults.contains(&slot) {
                        vs_split_output_defaults.push(slot);
                    }
                }
            }
            continue;
        }
        let var = b.declare_io_var(key)?;
        if b.stage == ShaderStage::Vertex
            && matches!(key, VarKey::OutputPosition | VarKey::OutputGeneric(_))
            && !vs_vec4_output_defaults.contains(&var)
        {
            vs_vec4_output_defaults.push(var);
        }
    }
    if let Some(xfb_attrs) = b
        .active_xfb()
        .map(|x| x.varyings.iter().map(|&(a, _)| a).collect::<Vec<_>>())
    {
        for attr_idx in xfb_attrs {
            match attr_idx {
                32..=159 => {
                    let loc = attr_idx.saturating_sub(32) >> 2;
                    let slots = b.declare_output_generic_split(loc)?;
                    if b.stage == ShaderStage::Vertex {
                        for slot in slots {
                            if !vs_split_output_defaults.contains(&slot) {
                                vs_split_output_defaults.push(slot);
                            }
                        }
                    }
                }
                28 => {
                    let var = b.declare_io_var(VarKey::OutputPosition)?;
                    if b.stage == ShaderStage::Vertex && !vs_vec4_output_defaults.contains(&var) {
                        vs_vec4_output_defaults.push(var);
                    }
                }
                27 => {
                    let _ = b.declare_io_var(VarKey::OutputPointSize)?;
                }
                25 => {
                    let _ = b.declare_io_var(VarKey::OutputLayer)?;
                }
                26 => {
                    let _ = b.declare_io_var(VarKey::OutputViewportIndex)?;
                }
                _ => {}
            }
        }
    }
    let fixed_ps_var = if fixed_ps.is_some() {
        Some(b.declare_io_var(VarKey::OutputPointSize)?)
    } else {
        None
    };
    let clip_init = if b.stage == ShaderStage::Vertex && b.config.user_clip_enable != 0 {
        let active_len = 8u32.saturating_sub(b.config.user_clip_enable.leading_zeros());
        let clip_var = b.declare_io_var(VarKey::OutputClipDistance)?;
        Some((clip_var, active_len))
    } else {
        None
    };
    let writes_frag_depth = ir_writes_frag_depth(program);
    let early_fragment_tests = b.stage == ShaderStage::Fragment && b.config.mandated_early_z;
    if early_fragment_tests && (quantize_frag_depth || writes_frag_depth) {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "mandated_early_z cannot preserve early-Z equivalence when FragDepth/DepthReplacing is active",
        });
    }
    let frag_depth_vars = if quantize_frag_depth && !writes_frag_depth {
        let frag_coord_var = b.declare_io_var(VarKey::InputPosition)?;
        let frag_depth_var = b.declare_io_var(VarKey::OutputFragDepth)?;
        Some((frag_coord_var, frag_depth_var))
    } else {
        None
    };
    for cbuf in &program.resources.cbufs {
        b.declare_cbuf(
            cbuf.binding,
            cbuf_descriptor_binding(program.stage, cbuf.binding),
            cbuf.max_byte_offset,
        );
    }
    b.declare_bindless_heap(program.resources.bindless_heap_bindings)?;
    for (rank, tex) in program.resources.textures_2d.iter().enumerate() {
        b.declare_tex2d(
            tex.binding,
            tex.cbuf_binding,
            tex.cbuf_byte_offset,
            tex.target,
            u32::try_from(rank).unwrap_or(u32::MAX),
        )?;
    }
    for ssbo in &program.resources.ssbos {
        b.declare_ssbo(ssbo, &program.resources.ssbos)?;
    }
    for img in &program.resources.storage_images {
        b.declare_storage_image(*img, &program.resources.storage_images)?;
    }
    b.declare_local_mem(program.resources.local_mem_words);
    b.declare_shared_mem(program.resources.shared_mem_words);
    if let Some(mesh) = &program.mesh {
        b.declare_mesh_regions(mesh);
    }
    Ok(DeclaredResources {
        fixed_ps_var,
        clip_init,
        vs_vec4_output_defaults,
        vs_split_output_defaults,
        frag_depth_vars,
        early_fragment_tests,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "flat list of per-stage metadata checks"
)]
fn validate_stage_metadata(
    b: &mut SpirvBuilder<'_>,
    program: &IrProgram,
) -> Result<(), ShaderError> {
    match program.stage {
        ShaderStage::TessControl => {
            if !b.device_caps.supports_tessellation_shader {
                return Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "TessControl shader requires DeviceCaps::supports_tessellation_shader",
                });
            }
            if program.tess_control.is_none() {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "TessControl shader missing TessControlInfo metadata",
                });
            }
            b.capabilities.enable(SpvCapabilities::TESSELLATION);
        }
        ShaderStage::TessEval => {
            if !b.device_caps.supports_tessellation_shader {
                return Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "TessEval shader requires DeviceCaps::supports_tessellation_shader",
                });
            }
            if program.tess_eval.is_none() {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "TessEval shader missing TessEvalInfo metadata",
                });
            }
            b.capabilities.enable(SpvCapabilities::TESSELLATION);
        }
        ShaderStage::Geometry => {
            if !b.device_caps.supports_geometry_shader {
                return Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "Geometry shader requires DeviceCaps::supports_geometry_shader",
                });
            }
            if program.geometry.is_none() {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "Geometry shader missing GeometryInfo metadata",
                });
            }
            b.capabilities.enable(SpvCapabilities::GEOMETRY);
        }
        ShaderStage::Task | ShaderStage::Mesh => {
            if !b.device_caps.supports_mesh_shader {
                return Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "task and mesh programs require DeviceCaps::supports_mesh_shader",
                });
            }
            if program.mesh.is_none() {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "task or mesh stage without its execution metadata",
                });
            }
            if program.resources.shared_mem_words != 0 {
                return Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "shared memory in a task or mesh program (its size is unknown)",
                });
            }
        }
        _ => {}
    }
    if program.stage == ShaderStage::Compute {
        let local_size = if b.config.compute_local_size == [1, 1, 1] {
            program.compute_local_size
        } else {
            b.config.compute_local_size
        };
        if local_size[0] == 0 || local_size[1] == 0 || local_size[2] == 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "compute_local_size components must be >= 1",
            });
        }
    }
    if b.config.demote_to_helper_invocation && !b.device_caps.supports_demote_to_helper_invocation {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "demote_to_helper_invocation requires DeviceCaps::supports_demote_to_helper_invocation",
        });
    }
    if b.config.dual_source_blend && !b.device_caps.supports_dual_src_blend {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "dual_source_blend requires DeviceCaps::supports_dual_src_blend",
        });
    }
    if let Some(xfb) = b.active_xfb() {
        if !b.device_caps.supports_transform_feedback {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "transform feedback requires DeviceCaps::supports_transform_feedback",
            });
        }
        let mut strides: [Option<u16>; 4] = [None; 4];
        let mut generic_comp_masks = [0_u8; 32];
        let mut buf_ranges: [Vec<(u32, u32)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for &(attr, v) in &xfb.varyings {
            if v.buffer >= 4 {
                return Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "transform feedback buffer index out of range",
                });
            }
            if v.stream != 0 {
                return Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "non-zero transform feedback stream requires GeometryStreams",
                });
            }
            if v.components == 0
                || v.components > 4
                || v.stride == 0
                || !v.stride.is_multiple_of(4)
                || !v.offset.is_multiple_of(4)
            {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "invalid transform feedback varying stride, offset, or component count",
                });
            }
            let byte_size = u32::from(v.components).wrapping_mul(4);
            let end_off = u32::from(v.offset).saturating_add(byte_size);
            if end_off > u32::from(v.stride) {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "transform feedback varying extends past buffer stride",
                });
            }
            let buf_idx = usize::from(v.buffer);
            if let Some(stride_slot) = strides.get_mut(buf_idx) {
                if let Some(prev) = *stride_slot {
                    if prev != v.stride {
                        return Err(ShaderError::InvalidSpirv {
                            word_offset: 0,
                            reason: "inconsistent XfbStride across varyings targeting the same buffer",
                        });
                    }
                } else {
                    *stride_slot = Some(v.stride);
                }
            }
            if let Some(ranges) = buf_ranges.get_mut(buf_idx) {
                let start = u32::from(v.offset);
                if ranges.iter().any(|&(s, e)| start < e && s < end_off) {
                    return Err(ShaderError::InvalidSpirv {
                        word_offset: 0,
                        reason: "overlapping transform feedback varying offsets in buffer",
                    });
                }
                ranges.push((start, end_off));
            }
            match attr {
                32..=159 => {
                    let rel = attr.saturating_sub(32);
                    let loc = usize::from(rel >> 2);
                    let comp = rel & 3;
                    if comp.saturating_add(v.components) > 4 {
                        return Err(ShaderError::InvalidSpirv {
                            word_offset: 0,
                            reason: "transform feedback generic varying crosses vec4 slot boundary",
                        });
                    }
                    let bits = ((1_u8 << v.components).wrapping_sub(1)) << comp;
                    if let Some(mask) = generic_comp_masks.get_mut(loc) {
                        if (*mask & bits) != 0 {
                            return Err(ShaderError::InvalidSpirv {
                                word_offset: 0,
                                reason: "duplicate transform feedback generic component capture",
                            });
                        }
                        *mask |= bits;
                    }
                }
                28 => {
                    if v.components != 4 {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: 0,
                            detail: "partial Position transform feedback capture not supported",
                        });
                    }
                }
                25..=27 => {
                    if v.components != 1 {
                        return Err(ShaderError::InvalidSpirv {
                            word_offset: 0,
                            reason: "scalar builtin transform feedback varying must have 1 component",
                        });
                    }
                }
                _ => {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: 0,
                        detail: "unsupported transform feedback output attribute index",
                    });
                }
            }
        }
        b.capabilities.enable(SpvCapabilities::TRANSFORM_FEEDBACK);
    }
    Ok(())
}

/// Emits a valid SPIR-V 1.3 binary (`Vec<u32>`) from an [`IrProgram`] using all stage-relevant
/// options in [`TranslateConfig`] (Fragment `color_output_types`, `invert_point_coord_y`,
/// `quantize_frag_depth_unorm24`, Vertex `fixed_state_point_size`).
#[expect(
    clippy::too_many_lines,
    reason = "module assembly follows the section order SPIR-V mandates"
)]
pub fn emit_spirv_with_config(
    program: &IrProgram,
    caps: &DeviceCaps,
    config: &TranslateConfig,
) -> Result<Vec<u32>, ShaderError> {
    let exec_model: u32 = match program.stage {
        ShaderStage::Vertex => 0,
        ShaderStage::TessControl => 1,
        ShaderStage::TessEval => 2,
        ShaderStage::Geometry => 3,
        ShaderStage::Fragment => 4,
        ShaderStage::Compute => 5,
        ShaderStage::Task => 5364,
        ShaderStage::Mesh => 5365,
    };

    let mut b = SpirvBuilder::new(program, config, *caps);
    if program.fp32_denorm_flush {
        b.capabilities.enable(SpvCapabilities::DENORM_FLUSH_TO_ZERO);
    }
    validate_stage_metadata(&mut b, program)?;
    let fixed_ps = if b.stage == ShaderStage::Vertex {
        b.config.fixed_state_point_size
    } else {
        None
    };
    let quantize_frag_depth =
        b.stage == ShaderStage::Fragment && b.config.quantize_frag_depth_unorm24;
    let main_fn_id = b.alloc_id();
    let DeclaredResources {
        fixed_ps_var,
        clip_init,
        vs_vec4_output_defaults,
        vs_split_output_defaults,
        frag_depth_vars,
        early_fragment_tests,
    } = declare_program_resources(&mut b, program, fixed_ps, quantize_frag_depth)?;

    if !program.locals.is_empty() && program.blocks.is_empty() {
        return Err(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "function locals require at least one basic block",
        });
    }

    let mut local_vars: BTreeMap<LocalId, (u32, IrType)> = BTreeMap::new();
    let mut local_decls: Vec<(u32, u32)> = Vec::with_capacity(program.locals.len());
    for local in &program.locals {
        if local_vars.contains_key(&local.id) {
            return Err(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "duplicate function local variable id",
            });
        }
        let ptr_ty = b.ty_ptr_fn(local.ty)?;
        let var_id = b.alloc_id();
        local_vars.insert(local.id, (var_id, local.ty));
        local_decls.push((ptr_ty, var_id));
    }

    let mut block_labels: BTreeMap<BlockId, u32> = BTreeMap::new();
    for blk in &program.blocks {
        block_labels.insert(blk.id, b.alloc_id());
    }

    let has_hmma = program.blocks.iter().any(|blk| {
        blk.insts
            .iter()
            .any(|node| matches!(node.inst, Inst::TensorMulAdd168 { .. }))
    });
    if has_hmma {
        let fn_id = emit_hmma_168_helper(&mut b)?;
        b.hmma_168_fn_id = Some(fn_id);
    }

    // A task or mesh program becomes a function its entry point calls (`emit_mesh`).
    let program_fn_id = if program.mesh.is_some() {
        b.alloc_id()
    } else {
        main_fn_id
    };
    push_op(
        &mut b.body,
        OP_FUNCTION,
        &[b.ty_void, program_fn_id, 0, b.ty_fn],
    );
    let mut val_map: BTreeMap<ValueId, u32> = BTreeMap::new();
    let mut block_exit_labels: BTreeMap<BlockId, u32> = BTreeMap::new();
    let mut phi_pred_patches: Vec<(usize, BlockId)> = Vec::new();

    for (blk_idx, blk) in program.blocks.iter().enumerate() {
        let label = block_labels
            .get(&blk.id)
            .copied()
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "missing block label",
            })?;
        let mut cur_label = label;
        push_op(&mut b.body, OP_LABEL, &[label]);
        if blk_idx == 0 {
            for &(ptr_ty, var_id) in &local_decls {
                push_op(
                    &mut b.body,
                    OP_VARIABLE,
                    &[ptr_ty, var_id, STORAGE_FUNCTION],
                );
            }
            if let (Some(ps_var), Some(bits)) = (fixed_ps_var, fixed_ps) {
                let c = b.const_f32(bits);
                push_op(&mut b.body, OP_STORE, &[ps_var, c]);
            }
            if !vs_vec4_output_defaults.is_empty() || !vs_split_output_defaults.is_empty() {
                let zero = b.const_f32(0.0_f32.to_bits());
                let one = b.const_f32(1.0_f32.to_bits());
                if !vs_vec4_output_defaults.is_empty() {
                    let ty = b.ty_vec4_f32;
                    let default_vec4 = b.const_composite(ty, &[zero, zero, zero, one]);
                    for &var in &vs_vec4_output_defaults {
                        push_op(&mut b.body, OP_STORE, &[var, default_vec4]);
                    }
                }
                for slot in &vs_split_output_defaults {
                    if slot.num_comps == 1 {
                        let def = if slot.first_comp == 3 { one } else { zero };
                        push_op(&mut b.body, OP_STORE, &[slot.var_id, def]);
                    } else {
                        let ty = b.ty_vec_f32(u32::from(slot.num_comps));
                        let mut elems = Vec::with_capacity(usize::from(slot.num_comps));
                        for i in 0..slot.num_comps {
                            let c = slot.first_comp.saturating_add(i);
                            elems.push(if c == 3 { one } else { zero });
                        }
                        let def_vec = b.const_composite(ty, &elems);
                        push_op(&mut b.body, OP_STORE, &[slot.var_id, def_vec]);
                    }
                }
            }
            if let Some((clip_var, active_len)) = clip_init {
                let one = b.const_f32(1.0_f32.to_bits());
                for slot in 0..active_len {
                    let idx_id = b.const_u32(slot);
                    let ptr_id = b.alloc_id();
                    push_op(
                        &mut b.body,
                        OP_ACCESS_CHAIN,
                        &[b.ty_ptr_out_f32, ptr_id, clip_var, idx_id],
                    );
                    push_op(&mut b.body, OP_STORE, &[ptr_id, one]);
                }
            }
            if let Some((frag_coord_var, frag_depth_var)) = frag_depth_vars {
                emit_frag_depth_unorm24_prologue(&mut b, frag_coord_var, frag_depth_var);
            }
        }

        for node in &blk.insts {
            if let Some(id) = emit_block_inst(
                &mut b,
                &mut cur_label,
                &node.inst,
                &block_labels,
                &local_vars,
                &val_map,
                &mut phi_pred_patches,
            )? {
                val_map.insert(node.id, id);
            }
        }
        block_exit_labels.insert(blk.id, cur_label);
    }
    for (word_idx, pred_blk) in phi_pred_patches {
        if let Some(&exit_lbl) = block_exit_labels.get(&pred_blk)
            && let Some(slot) = b.body.get_mut(word_idx)
        {
            *slot = exit_lbl;
        }
    }
    push_op(&mut b.body, OP_FUNCTION_END, &[]);
    if let Some(mesh) = &program.mesh {
        b.emit_mesh_entry_point(mesh, main_fn_id, program_fn_id)?;
    }
    Ok(assemble_spirv_module(
        &b,
        program.stage,
        exec_model,
        main_fn_id,
        quantize_frag_depth || b.io_vars.contains_key(&VarKey::OutputFragDepth),
        early_fragment_tests,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::spirv::ops::{
        CAP_GROUP_NON_UNIFORM, DEC_NO_CONTRACTION, GLSL_CEIL, GLSL_COS, GLSL_EXP2, GLSL_FABS,
        GLSL_FLOOR, GLSL_FMA, GLSL_FMAX, GLSL_FMIN, GLSL_INVERSE_SQRT, GLSL_LOG2, GLSL_NMAX,
        GLSL_NMIN, GLSL_ROUND_EVEN, GLSL_SIN, GLSL_SMAX, GLSL_SMIN, GLSL_SQRT, GLSL_TRUNC,
        GLSL_UMAX, GLSL_UMIN, OP_BITCAST, OP_BITFIELD_INSERT, OP_BITFIELD_S_EXTRACT,
        OP_BITFIELD_U_EXTRACT, OP_BITWISE_AND, OP_BITWISE_XOR, OP_CAPABILITY, OP_COMPOSITE_CONSTRUCT,
        OP_COMPOSITE_EXTRACT, OP_CONVERT_F_TO_S, OP_CONVERT_F_TO_U, OP_CONVERT_S_TO_F,
        OP_CONVERT_U_TO_F, OP_DEMOTE_TO_HELPER_INVOCATION, OP_EXT_INST, OP_FADD, OP_FDIV, OP_FMUL,
        OP_FNEGATE, OP_FUNORD_EQUAL, OP_FUNORD_GREATER_THAN, OP_FUNORD_GREATER_THAN_EQUAL,
        OP_FUNORD_LESS_THAN, OP_FUNORD_LESS_THAN_EQUAL, OP_FUNORD_NOT_EQUAL, OP_IADD, OP_IMAGE,
        OP_IMAGE_FETCH, OP_IMAGE_QUERY_LEVELS, OP_IMAGE_SAMPLE_IMPLICIT_LOD, OP_IMUL, OP_ISUB,
        OP_KILL, OP_LOGICAL_NOT_EQUAL, OP_LOOP_MERGE, OP_SELECT, OP_SHIFT_LEFT_LOGICAL,
        OP_SHIFT_RIGHT_ARITHMETIC, OP_SHIFT_RIGHT_LOGICAL, OP_SWITCH, OP_TYPE_IMAGE,
        OP_TYPE_SAMPLED_IMAGE, OP_UGREATER_THAN_EQUAL, OP_ULESS_THAN, OP_UMUL_EXTENDED,
    };
    use crate::backend::spirv::validate::validate_spirv_structure;
    use crate::ir::IrPassBudget;
    use crate::ir::collect_resources;
    use crate::ir::{CmpOp, SysVal};

    #[test]
    fn every_float_sum_and_product_is_rounded_on_its_own() {
        let mut prog = IrProgram::new(ShaderStage::Vertex);
        let blk = prog.new_block();
        let [x, y, z] = [0, 1, 2].map(|component| {
            prog.emit(
                blk,
                Some(IrType::F32),
                Inst::LoadAttr {
                    attr: AttrId::Generic(0, component),
                },
            )
        });
        let product = prog.emit(blk, Some(IrType::F32), Inst::FMul(x, y));
        let sum = prog.emit(blk, Some(IrType::F32), Inst::FAdd(product, z));
        let fused = prog.emit(blk, Some(IrType::F32), Inst::FFma(sum, x, y));
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::Position(0),
                value: fused,
            },
        );
        let _ = prog.emit(blk, None, Inst::Return);
        collect_resources(&mut prog, &mut IrPassBudget::new(64)).unwrap();

        let spv = emit_spirv(&prog, &DeviceCaps::default()).unwrap();
        validate_spirv_structure(&spv).unwrap();
        let insts = spv_insts(&spv);
        let alone: std::collections::BTreeSet<u32> = insts
            .iter()
            .filter(|&&(op, ops)| op == OP_DECORATE && ops.get(1) == Some(&DEC_NO_CONTRACTION))
            .map(|&(_, ops)| ops[0])
            .collect();
        let arithmetic: std::collections::BTreeSet<u32> = insts
            .iter()
            .filter(|&&(op, ops)| {
                op == OP_FADD || op == OP_FMUL || (op == OP_EXT_INST && ops[3] == GLSL_FMA)
            })
            .map(|&(_, ops)| ops[1])
            .collect();
        assert_eq!(arithmetic.len(), 3);
        assert_eq!(alone, arithmetic);
    }

    #[test]
    fn emit_spirv_handles_imul_logical_xor_and_rejects_bad_attr_components() {
        let mut prog = IrProgram::new(ShaderStage::Vertex);
        let blk = prog.new_block();
        let a = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(3));
        let b = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(5));
        let mul = prog.emit(blk, Some(IrType::U32), Inst::IMul(a, b));
        let cbuf = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 0,
            },
        );
        let t = prog.emit(blk, Some(IrType::U1), Inst::ConstBool(true));
        let f = prog.emit(blk, Some(IrType::U1), Inst::ConstBool(false));
        let xor = prog.emit(blk, Some(IrType::U1), Inst::LogicalXor(t, f));
        let _sel = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::Select {
                cond: xor,
                if_true: mul,
                if_false: cbuf,
                ty: IrType::U32,
            },
        );
        let px = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Generic(0, 0),
            },
        );
        let py = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Generic(0, 1),
            },
        );
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::Position(0),
                value: px,
            },
        );
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::Position(1),
                value: py,
            },
        );
        let _ = prog.emit(blk, None, Inst::Return);

        let mut budget = IrPassBudget::new(64);
        collect_resources(&mut prog, &mut budget).unwrap();
        let spv = emit_spirv(&prog, &DeviceCaps::default()).unwrap();
        validate_spirv_structure(&spv).unwrap();
        // Verify OpIMul, OpLogicalNotEqual, OpSelect, OpStore, and OpLoad appear in emitted words.
        for expected_op in [OP_IMUL, OP_LOGICAL_NOT_EQUAL, OP_SELECT, OP_STORE, OP_LOAD] {
            assert!(
                spv.iter().any(|&w| (w & 0xFFFF) == u32::from(expected_op)),
                "missing SPIR-V opcode {expected_op}"
            );
        }

        // Verify OpEntryPoint lists each interface variable at most once (2 vars: in pos, out pos).
        let ep_word = spv
            .iter()
            .copied()
            .find(|&w| (w & 0xFFFF) == u32::from(OP_ENTRY_POINT))
            .unwrap();
        // 1 header + 1 exec_model + 1 main_id + 2 "main\0" words + 2 interface vars = 7 words
        assert_eq!(ep_word >> 16, 7);

        // Out-of-range component (>= 4) and invalid stage/direction pairs rejected.
        for bad in [
            AttrId::Position(4),
            AttrId::Generic(0, 4),
            AttrId::ColorTarget(0, 4),
        ] {
            assert_eq!(input_var_key(ShaderStage::Vertex, bad), None);
            assert_eq!(input_var_key(ShaderStage::Fragment, bad), None);
            assert_eq!(output_var_key(ShaderStage::Vertex, bad), None);
            assert_eq!(output_var_key(ShaderStage::Fragment, bad), None);
        }
        assert_eq!(
            input_var_key(ShaderStage::Vertex, AttrId::Position(0)),
            None
        );
        assert_eq!(
            output_var_key(ShaderStage::Vertex, AttrId::ColorTarget(0, 0)),
            None
        );
        assert_eq!(
            output_var_key(ShaderStage::Fragment, AttrId::Position(0)),
            None
        );
        assert_eq!(
            output_var_key(ShaderStage::Fragment, AttrId::Generic(0, 0)),
            None
        );
        assert_eq!(
            input_var_key(ShaderStage::Fragment, AttrId::Position(0)),
            Some((VarKey::InputPosition, 0))
        );
        assert_eq!(
            output_var_key(ShaderStage::Vertex, AttrId::Generic(0, 0)),
            Some((VarKey::OutputGeneric(0), 0))
        );
        assert_eq!(
            output_var_key(ShaderStage::Fragment, AttrId::ColorTarget(0, 0)),
            Some((VarKey::OutputColor(0), 0))
        );
    }

    #[test]
    fn emit_spirv_decorates_fragment_interpolation_modes_and_rejects_invalid_io() {
        // Helper to scan OpDecorate instructions: (target_id, decoration)
        let has_decoration = |words: &[u32], dec: u32| -> bool {
            let mut i = 5usize;
            while let Some(&w) = words.get(i) {
                let count = usize::try_from(w >> 16).unwrap_or(1).max(1);
                let op = u16::try_from(w & 0xFFFF).unwrap_or(0);
                if op == OP_DECORATE
                    && count >= 3
                    && words.get(i.saturating_add(2)).copied() == Some(dec)
                {
                    return true;
                }
                i = i.saturating_add(count);
            }
            false
        };

        // Fragment shader with Flat (slot 0), NoPerspective (slot 1), Perspective (slot 2), FragCoord.
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        let v0 = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Generic(0, 0),
            },
        );
        let v1 = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Generic(1, 0),
            },
        );
        let v2 = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Generic(2, 0),
            },
        );
        let fc = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Position(0),
            },
        );
        let pair_a = prog.emit(blk, Some(IrType::F32), Inst::FAdd(v0, v1));
        let pair_b = prog.emit(blk, Some(IrType::F32), Inst::FAdd(v2, fc));
        let out = prog.emit(blk, Some(IrType::F32), Inst::FAdd(pair_a, pair_b));
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 0),
                value: out,
            },
        );
        let _ = prog.emit(blk, None, Inst::Return);
        prog.resources
            .input_generic_imap
            .insert(0, PixelImap::Constant);
        prog.resources
            .input_generic_imap
            .insert(1, PixelImap::ScreenLinear);
        prog.resources
            .input_generic_imap
            .insert(2, PixelImap::Perspective);

        let mut budget = IrPassBudget::new(64);
        collect_resources(&mut prog, &mut budget).unwrap();
        let spv = emit_spirv(&prog, &DeviceCaps::default()).unwrap();
        validate_spirv_structure(&spv).unwrap();
        assert!(has_decoration(&spv, DEC_FLAT));
        assert!(has_decoration(&spv, DEC_NO_PERSPECTIVE));

        // Perspective-only emits neither Flat nor NoPerspective.
        let mut persp = IrProgram::new(ShaderStage::Fragment);
        let pblk = persp.new_block();
        let pv = persp.emit(
            pblk,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Generic(0, 0),
            },
        );
        let _ = persp.emit(
            pblk,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 0),
                value: pv,
            },
        );
        let _ = persp.emit(pblk, None, Inst::Return);
        persp
            .resources
            .input_generic_imap
            .insert(0, PixelImap::Perspective);
        collect_resources(&mut persp, &mut IrPassBudget::new(32)).unwrap();
        let persp_spv = emit_spirv(&persp, &DeviceCaps::default()).unwrap();
        assert!(!has_decoration(&persp_spv, DEC_FLAT));
        assert!(!has_decoration(&persp_spv, DEC_NO_PERSPECTIVE));

        // Unused interpolation mode fails closed in emitter.
        persp
            .resources
            .input_generic_imap
            .insert(0, PixelImap::Unused);
        assert!(matches!(
            emit_spirv(&persp, &DeviceCaps::default()),
            Err(ShaderError::InvalidSpirv { .. })
        ));

        // Vertex InputPosition and Fragment OutputPosition fail closed in emitter.
        let mut bad_vs = IrProgram::new(ShaderStage::Vertex);
        let b1 = bad_vs.new_block();
        let _ = bad_vs.emit(
            b1,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Position(0),
            },
        );
        let _ = bad_vs.emit(b1, None, Inst::Return);
        collect_resources(&mut bad_vs, &mut IrPassBudget::new(16)).unwrap();
        assert!(matches!(
            emit_spirv(&bad_vs, &DeviceCaps::default()),
            Err(ShaderError::InvalidSpirv { .. })
        ));

        let mut invalid_frag = IrProgram::new(ShaderStage::Fragment);
        let b2 = invalid_frag.new_block();
        let c = invalid_frag.emit(b2, Some(IrType::F32), Inst::ConstF32(0));
        let _ = invalid_frag.emit(
            b2,
            None,
            Inst::StoreAttr {
                attr: AttrId::Position(0),
                value: c,
            },
        );
        let _ = invalid_frag.emit(b2, None, Inst::Return);
        collect_resources(&mut invalid_frag, &mut IrPassBudget::new(16)).unwrap();
        assert!(matches!(
            emit_spirv(&invalid_frag, &DeviceCaps::default()),
            Err(ShaderError::InvalidSpirv { .. })
        ));
    }

    #[test]
    fn emit_spirv_emits_unordered_fp_compares_and_op_phi() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let entry = prog.new_block();
        let fall = prog.new_block();
        let merge = prog.new_block();
        let f0 = prog.emit(entry, Some(IrType::F32), Inst::ConstF32(0));
        let f1 = prog.emit(entry, Some(IrType::F32), Inst::ConstF32(1.0f32.to_bits()));
        let u0 = prog.emit(entry, Some(IrType::U32), Inst::ConstU32(10));
        for op in [
            CmpOp::Eq,
            CmpOp::Ne,
            CmpOp::Lt,
            CmpOp::Le,
            CmpOp::Gt,
            CmpOp::Ge,
        ] {
            let _ = prog.emit(
                entry,
                Some(IrType::U1),
                Inst::CmpF32 {
                    op,
                    ordered: false,
                    lhs: f0,
                    rhs: f1,
                },
            );
        }
        let cond = prog.emit(
            entry,
            Some(IrType::U1),
            Inst::CmpF32 {
                op: CmpOp::Ne,
                ordered: false,
                lhs: f0,
                rhs: f1,
            },
        );
        let _ = prog.emit(
            entry,
            None,
            Inst::CondBranch {
                cond,
                true_block: merge,
                false_block: fall,
                merge_block: merge,
            },
        );
        let u1 = prog.emit(fall, Some(IrType::U32), Inst::ConstU32(20));
        let _ = prog.emit(fall, None, Inst::Branch(merge));
        let _phi = prog.emit(
            merge,
            Some(IrType::U32),
            Inst::Phi {
                ty: IrType::U32,
                incoming: vec![(entry, u0), (fall, u1)],
            },
        );
        let _ = prog.emit(merge, None, Inst::Return);

        let spv = emit_spirv(&prog, &DeviceCaps::default()).unwrap();
        validate_spirv_structure(&spv).unwrap();
        for expected_op in [
            OP_FUNORD_EQUAL,
            OP_FUNORD_NOT_EQUAL,
            OP_FUNORD_LESS_THAN,
            OP_FUNORD_LESS_THAN_EQUAL,
            OP_FUNORD_GREATER_THAN,
            OP_FUNORD_GREATER_THAN_EQUAL,
            OP_PHI,
        ] {
            assert!(
                spv.iter().any(|&w| (w & 0xFFFF) == u32::from(expected_op)),
                "missing SPIR-V opcode {expected_op}"
            );
        }
    }

    fn spv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
        let mut out = Vec::new();
        let mut pos = 5usize;
        while pos < words.len() {
            let hdr = words[pos];
            let wc = usize::try_from(hdr >> 16).unwrap_or(1);
            let op = u16::try_from(hdr & 0xFFFF).unwrap_or(0);
            out.push((op, &words[pos.saturating_add(1)..pos.saturating_add(wc)]));
            pos = pos.saturating_add(wc);
        }
        out
    }

    #[test]
    fn emit_spirv_stage2_ops_sysvals_textures_compute_and_direct_entrypoint() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        let f1 = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(1.0f32.to_bits()));
        let f2 = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(2.0f32.to_bits()));
        let u1 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(4));
        let u2 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(8));

        let mut cur_f = prog.emit(blk, Some(IrType::F32), Inst::FNeg(f1));
        cur_f = prog.emit(blk, Some(IrType::F32), Inst::FAbs(cur_f));
        cur_f = prog.emit(blk, Some(IrType::F32), Inst::FDiv(cur_f, f2));
        cur_f = prog.emit(blk, Some(IrType::F32), Inst::FSqrt(cur_f));
        cur_f = prog.emit(blk, Some(IrType::F32), Inst::FInvSqrt(cur_f));
        cur_f = prog.emit(blk, Some(IrType::F32), Inst::FSin(cur_f));
        cur_f = prog.emit(blk, Some(IrType::F32), Inst::FCos(cur_f));
        cur_f = prog.emit(blk, Some(IrType::F32), Inst::FExp2(cur_f));
        cur_f = prog.emit(blk, Some(IrType::F32), Inst::FLog2(cur_f));
        cur_f = prog.emit(blk, Some(IrType::F32), Inst::FMin(cur_f, f2));
        cur_f = prog.emit(blk, Some(IrType::F32), Inst::FMax(cur_f, f1));
        cur_f = prog.emit(blk, Some(IrType::F32), Inst::FRoundEven(cur_f));
        cur_f = prog.emit(blk, Some(IrType::F32), Inst::FFloor(cur_f));
        cur_f = prog.emit(blk, Some(IrType::F32), Inst::FCeil(cur_f));
        let ftr = prog.emit(blk, Some(IrType::F32), Inst::FTrunc(cur_f));

        let mut cur_u = prog.emit(blk, Some(IrType::U32), Inst::IAdd(u1, u2));
        cur_u = prog.emit(blk, Some(IrType::U32), Inst::ISub(cur_u, u1));
        cur_u = prog.emit(blk, Some(IrType::U32), Inst::SMin(cur_u, u2));
        cur_u = prog.emit(blk, Some(IrType::U32), Inst::SMax(cur_u, u1));
        cur_u = prog.emit(blk, Some(IrType::U32), Inst::UMin(cur_u, u2));
        cur_u = prog.emit(blk, Some(IrType::U32), Inst::UMax(cur_u, u1));
        cur_u = prog.emit(blk, Some(IrType::U32), Inst::SAbs(cur_u));
        cur_u = prog.emit(blk, Some(IrType::U32), Inst::Shl(cur_u, u1));
        cur_u = prog.emit(blk, Some(IrType::U32), Inst::ShrU(cur_u, u1));
        cur_u = prog.emit(blk, Some(IrType::U32), Inst::ShrS(cur_u, u1));
        cur_u = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: cur_u,
                offset: u1,
                count: u2,
                signed: true,
            },
        );
        cur_u = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: cur_u,
                offset: u1,
                count: u2,
                signed: false,
            },
        );
        let bfi = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::BitFieldInsert {
                base: cur_u,
                insert: u2,
                offset: u1,
                count: u2,
            },
        );
        let stof = prog.emit(blk, Some(IrType::F32), Inst::ConvertSToF(bfi));
        let utof = prog.emit(blk, Some(IrType::F32), Inst::ConvertUToF(bfi));
        let cvt_s = prog.emit(blk, Some(IrType::U32), Inst::ConvertFToS(stof));
        let cvt_u = prog.emit(blk, Some(IrType::U32), Inst::ConvertFToU(utof));
        let lane = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId),
        );
        let sum = prog.emit(blk, Some(IrType::U32), Inst::IAdd(cvt_s, cvt_u));
        let sum2 = prog.emit(blk, Some(IrType::U32), Inst::IAdd(sum, lane));
        let out_f = prog.emit(blk, Some(IrType::F32), Inst::BitcastU32ToF32(sum2));
        let out_sum = prog.emit(blk, Some(IrType::F32), Inst::FAdd(out_f, ftr));
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 0),
                value: out_sum,
            },
        );
        let _ = prog.emit(blk, None, Inst::Return);

        let mut budget = IrPassBudget::new(128);
        collect_resources(&mut prog, &mut budget).unwrap();
        let spv = emit_spirv(&prog, &DeviceCaps::default()).unwrap();
        validate_spirv_structure(&spv).unwrap();
        let insts = spv_insts(&spv);
        for expected_op in [
            OP_FNEGATE,
            OP_FDIV,
            OP_IADD,
            OP_ISUB,
            OP_SHIFT_LEFT_LOGICAL,
            OP_SHIFT_RIGHT_LOGICAL,
            OP_SHIFT_RIGHT_ARITHMETIC,
            OP_BITWISE_XOR,
            OP_BITFIELD_S_EXTRACT,
            OP_BITFIELD_U_EXTRACT,
            OP_BITFIELD_INSERT,
            OP_CONVERT_S_TO_F,
            OP_CONVERT_U_TO_F,
            OP_CONVERT_F_TO_S,
            OP_CONVERT_F_TO_U,
        ] {
            assert!(
                insts.iter().any(|&(op, _)| op == expected_op),
                "missing SPIR-V opcode {expected_op}"
            );
        }
        for ext_op in [
            GLSL_FABS,
            GLSL_SQRT,
            GLSL_INVERSE_SQRT,
            GLSL_SIN,
            GLSL_COS,
            GLSL_EXP2,
            GLSL_LOG2,
            GLSL_NMIN,
            GLSL_NMAX,
            GLSL_SMIN,
            GLSL_SMAX,
            GLSL_UMIN,
            GLSL_UMAX,
            GLSL_ROUND_EVEN,
            GLSL_FLOOR,
            GLSL_CEIL,
            GLSL_TRUNC,
        ] {
            assert!(
                insts
                    .iter()
                    .any(|&(op, ops)| op == OP_EXT_INST && ops.get(3) == Some(&ext_op)),
                "missing OpExtInst GLSL op {ext_op}"
            );
        }
        assert!(
            insts
                .iter()
                .any(|&(op, ops)| op == OP_CAPABILITY && ops == [CAP_GROUP_NON_UNIFORM])
        );
        assert!(
            insts
                .iter()
                .any(|&(op, ops)| op == OP_DECORATE && ops.get(1) == Some(&DEC_FLAT))
        );
    }

    #[test]
    fn emit_spirv_stage2_textures_2d() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        let f1 = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(1.0f32.to_bits()));
        let f2 = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(2.0f32.to_bits()));
        let u1 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(4));
        let u2 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(8));
        let s = prog.emit(
            blk,
            Some(IrType::Vec4F32),
            Inst::SampleTex2d {
                cbuf_binding: None,
                cbuf_byte_offset: 32,
                heap_handle: None,
                coord_u: f1,
                coord_v: f2,
            },
        );
        let t = prog.emit(
            blk,
            Some(IrType::Vec4F32),
            Inst::FetchTex2d {
                cbuf_binding: None,
                cbuf_byte_offset: 32,
                heap_handle: None,
                coord_x: u1,
                coord_y: u2,
                lod: u1,
            },
        );
        let c0 = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::Vec4ExtractF32 {
                vec: s,
                component: 0,
            },
        );
        let _ = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::Vec4ExtractF32 {
                vec: t,
                component: 3,
            },
        );
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 0),
                value: c0,
            },
        );
        let _ = prog.emit(blk, None, Inst::Return);

        let mut budget = IrPassBudget::new(64);
        collect_resources(&mut prog, &mut budget).unwrap();
        let spv = emit_spirv(&prog, &DeviceCaps::default()).unwrap();
        validate_spirv_structure(&spv).unwrap();
        let insts = spv_insts(&spv);
        let img_id = insts
            .iter()
            .find_map(|&(op, ops)| (op == OP_TYPE_IMAGE).then(|| ops[0]))
            .unwrap();
        let si_id = insts
            .iter()
            .find_map(|&(op, ops)| {
                (op == OP_TYPE_SAMPLED_IMAGE && ops[1] == img_id).then(|| ops[0])
            })
            .unwrap();
        let ptr_si_id = insts
            .iter()
            .find_map(|&(op, ops)| {
                (op == OP_TYPE_POINTER && ops[1] == STORAGE_UNIFORM_CONSTANT && ops[2] == si_id)
                    .then(|| ops[0])
            })
            .unwrap();
        assert!(img_id > 1 && si_id > 1 && ptr_si_id > 1);
        assert!(
            insts
                .iter()
                .any(|&(op, ops)| op == OP_VARIABLE && ops[0] == ptr_si_id)
        );
        let vec2_ids: Vec<u32> = insts
            .iter()
            .filter(|&&(op, ops)| op == OP_TYPE_VECTOR && ops[2] == 2)
            .map(|&(_, ops)| ops[0])
            .collect();
        assert_eq!(vec2_ids.len(), 2);
        for &vid in &vec2_ids {
            assert!(vid > 1);
            assert!(
                insts
                    .iter()
                    .any(|&(op, ops)| op == OP_COMPOSITE_CONSTRUCT && ops[0] == vid)
            );
        }
        assert!(
            insts
                .iter()
                .any(|&(op, _)| op == OP_IMAGE_SAMPLE_IMPLICIT_LOD)
        );
        assert!(insts.iter().any(|&(op, _)| op == OP_IMAGE_FETCH));
        assert!(
            insts
                .iter()
                .any(|&(op, ops)| op == OP_IMAGE && ops[0] == img_id)
        );
        assert!(insts.iter().any(|&(op, _)| op == OP_COMPOSITE_EXTRACT));
    }

    #[test]
    fn push_constant_block_exists_once_and_only_for_the_instance_id() {
        for (loads, blocks) in [
            (&[SysVal::VertexIndex][..], 0),
            (&[SysVal::InstanceIndex, SysVal::InstanceIndex][..], 1),
        ] {
            let mut prog = IrProgram::new(ShaderStage::Vertex);
            let block = prog.new_block();
            for &sv in loads {
                let _ = prog.emit(block, Some(IrType::U32), Inst::LoadSysVal(sv));
            }
            let _ = prog.emit(block, None, Inst::Return);
            let spv = emit_spirv(&prog, &DeviceCaps::default()).unwrap();
            let declared = spv_insts(&spv)
                .iter()
                .filter(|&&(op, ops)| op == OP_VARIABLE && ops[2] == STORAGE_PUSH_CONSTANT)
                .count();
            assert_eq!(declared, blocks, "{loads:?}");
        }
    }

    #[test]
    fn emit_spirv_direct_entrypoint_compute_stage_and_bounds_errors() {
        let mut direct = IrProgram::new(ShaderStage::Vertex);
        let db = direct.new_block();
        let _vi = direct.emit(db, Some(IrType::U32), Inst::LoadSysVal(SysVal::VertexIndex));
        let _ii = direct.emit(
            db,
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::InstanceIndex),
        );
        let g = direct.emit(
            db,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Generic(0, 0),
            },
        );
        let _ = direct.emit(
            db,
            None,
            Inst::StoreAttr {
                attr: AttrId::Position(0),
                value: g,
            },
        );
        let _ = direct.emit(db, None, Inst::Return);
        let direct_spv = emit_spirv(&direct, &DeviceCaps::default()).unwrap();
        validate_spirv_structure(&direct_spv).unwrap();
        let d_insts = spv_insts(&direct_spv);
        let ep_word = direct_spv
            .iter()
            .copied()
            .find(|&w| (w & 0xFFFF) == u32::from(OP_ENTRY_POINT))
            .unwrap();
        // 5 fixed words + Position, Generic(0), VertexIndex, InstanceIndex and BaseInstance (guest
        // instance IDs exclude the base, so the emitter subtracts it). SPIR-V 1.3 interfaces list
        // only Input/Output variables, so the push constant block is not among them.
        assert_eq!(ep_word >> 16, 10);
        assert!(d_insts.iter().any(|&(op, ops)| {
            op == OP_DECORATE && ops[1] == DEC_BUILT_IN && ops[2] == BUILTIN_BASE_INSTANCE
        }));
        assert!(d_insts.iter().any(|&(op, ops)| {
            op == OP_DECORATE && ops[1] == DEC_BUILT_IN && ops[2] == BUILTIN_VERTEX_INDEX
        }));
        assert!(d_insts.iter().any(|&(op, ops)| {
            op == OP_DECORATE && ops[1] == DEC_BUILT_IN && ops[2] == BUILTIN_INSTANCE_INDEX
        }));
        assert!(
            !d_insts
                .iter()
                .any(|&(op, ops)| op == OP_DECORATE && ops[1] == DEC_FLAT)
        );
        let ptr_u32_id = d_insts
            .iter()
            .find_map(|&(op, ops)| {
                (op == OP_TYPE_POINTER && ops[1] == STORAGE_INPUT && ops[2] > 1 && ops[0] > 12)
                    .then(|| ops[0])
            })
            .unwrap();
        assert!(
            d_insts
                .iter()
                .any(|&(op, ops)| op == OP_VARIABLE && ops[0] == ptr_u32_id)
        );

        let mut comp = IrProgram::new(ShaderStage::Compute);
        let cb = comp.new_block();
        let _ = comp.emit(
            cb,
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::LocalInvocationId(2)),
        );
        let _ = comp.emit(cb, None, Inst::Return);
        let comp_spv = emit_spirv(&comp, &DeviceCaps::default()).unwrap();
        validate_spirv_structure(&comp_spv).unwrap();
        let c_insts = spv_insts(&comp_spv);
        assert!(
            c_insts
                .iter()
                .any(|&(op, ops)| op == OP_EXECUTION_MODE && ops[1] == EXEC_MODE_LOCAL_SIZE)
        );
        assert!(c_insts.iter().any(|&(op, ops)| {
            op == OP_DECORATE && ops[1] == DEC_BUILT_IN && ops[2] == BUILTIN_LOCAL_INVOCATION_ID
        }));
        assert!(!c_insts.iter().any(|&(op, ops)| {
            op == OP_DECORATE && ops[1] == DEC_BUILT_IN && ops[2] == BUILTIN_WORKGROUP_ID
        }));
        let mut comp_wg = IrProgram::new(ShaderStage::Compute);
        let wb = comp_wg.new_block();
        let _ = comp_wg.emit(
            wb,
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::WorkgroupId(1)),
        );
        let _ = comp_wg.emit(wb, None, Inst::Return);
        let wg_spv = emit_spirv(&comp_wg, &DeviceCaps::default()).unwrap();
        validate_spirv_structure(&wg_spv).unwrap();
        assert!(spv_insts(&wg_spv).iter().any(|&(op, ops)| {
            op == OP_DECORATE && ops[1] == DEC_BUILT_IN && ops[2] == BUILTIN_WORKGROUP_ID
        }));
        let vec3_id = c_insts
            .iter()
            .find_map(|&(op, ops)| (op == OP_TYPE_VECTOR && ops[2] == 3).then(|| ops[0]))
            .unwrap();
        let ptr_vec3_id = c_insts
            .iter()
            .find_map(|&(op, ops)| {
                (op == OP_TYPE_POINTER && ops[1] == STORAGE_INPUT && ops[2] == vec3_id)
                    .then(|| ops[0])
            })
            .unwrap();
        let ptr_in_u32 = c_insts
            .iter()
            .find_map(|&(op, ops)| {
                (op == OP_TYPE_POINTER
                    && ops[1] == STORAGE_INPUT
                    && ops[2] != vec3_id
                    && ops[0] > 12)
                    .then(|| ops[0])
            })
            .unwrap();
        assert!(vec3_id > 1 && ptr_vec3_id > 1 && ptr_in_u32 > 1);
        assert!(
            c_insts
                .iter()
                .any(|&(op, ops)| op == OP_VARIABLE && ops[0] == ptr_vec3_id)
        );
        assert!(
            c_insts
                .iter()
                .any(|&(op, ops)| op == OP_ACCESS_CHAIN && ops[0] == ptr_in_u32)
        );

        let mut bad_sv = IrProgram::new(ShaderStage::Compute);
        let bb = bad_sv.new_block();
        let _ = bad_sv.emit(
            bb,
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::LocalInvocationId(3)),
        );
        let _ = bad_sv.emit(bb, None, Inst::Return);
        assert!(emit_spirv(&bad_sv, &DeviceCaps::default()).is_err());

        let mut bad_ext = IrProgram::new(ShaderStage::Fragment);
        let eb = bad_ext.new_block();
        let fv = bad_ext.emit(eb, Some(IrType::F32), Inst::ConstF32(0));
        let _ = bad_ext.emit(
            eb,
            Some(IrType::F32),
            Inst::Vec4ExtractF32 {
                vec: fv,
                component: 4,
            },
        );
        let _ = bad_ext.emit(eb, None, Inst::Return);
        assert!(emit_spirv(&bad_ext, &DeviceCaps::default()).is_err());
    }

    #[test]
    fn emit_spirv_rejects_stage_mismatched_sysvals_and_sample_tex2d() {
        for (stage, sv) in [
            (ShaderStage::Fragment, SysVal::VertexIndex),
            (ShaderStage::Fragment, SysVal::InstanceIndex),
            (ShaderStage::Vertex, SysVal::LocalInvocationId(0)),
            (ShaderStage::Fragment, SysVal::WorkgroupId(0)),
        ] {
            let mut p = IrProgram::new(stage);
            let b = p.new_block();
            let _ = p.emit(b, Some(IrType::U32), Inst::LoadSysVal(sv));
            let _ = p.emit(b, None, Inst::Return);
            assert!(
                emit_spirv(&p, &DeviceCaps::default()).is_err(),
                "expected stage error for {sv:?} in {stage:?}"
            );
        }
        let mut bad_tex = IrProgram::new(ShaderStage::Vertex);
        let tb = bad_tex.new_block();
        let f0 = bad_tex.emit(tb, Some(IrType::F32), Inst::ConstF32(0));
        let _ = bad_tex.emit(
            tb,
            Some(IrType::Vec4F32),
            Inst::SampleTex2d {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
                coord_u: f0,
                coord_v: f0,
            },
        );
        let _ = bad_tex.emit(tb, None, Inst::Return);
        let mut b_tex = IrPassBudget::new(16);
        collect_resources(&mut bad_tex, &mut b_tex).unwrap();
        assert!(emit_spirv(&bad_tex, &DeviceCaps::default()).is_err());

        // Distinct BuiltIn decorations for VertexIndex (42) vs InstanceIndex (43).
        let mut vi = IrProgram::new(ShaderStage::Vertex);
        let vb = vi.new_block();
        let _ = vi.emit(vb, Some(IrType::U32), Inst::LoadSysVal(SysVal::VertexIndex));
        let _ = vi.emit(vb, None, Inst::Return);
        let vi_words = emit_spirv(&vi, &DeviceCaps::default()).unwrap();
        let has_builtin = |words: &[u32], bi: u32| {
            words.windows(4).any(|w| {
                (w[0] & 0xFFFF) == u32::from(OP_DECORATE) && w[2] == DEC_BUILT_IN && w[3] == bi
            })
        };
        assert!(has_builtin(&vi_words, BUILTIN_VERTEX_INDEX));
        assert!(!has_builtin(&vi_words, BUILTIN_INSTANCE_INDEX));

        let mut ii = IrProgram::new(ShaderStage::Vertex);
        let ib = ii.new_block();
        let _ = ii.emit(
            ib,
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::InstanceIndex),
        );
        let _ = ii.emit(ib, None, Inst::Return);
        let ii_words = emit_spirv(&ii, &DeviceCaps::default()).unwrap();
        assert!(has_builtin(&ii_words, BUILTIN_INSTANCE_INDEX));
        assert!(!has_builtin(&ii_words, BUILTIN_VERTEX_INDEX));
    }

    #[test]
    fn emit_spirv_uses_stage_disjoint_cbuf_and_texture_bindings() {
        let has_binding = |words: &[u32], binding: u32| {
            words.windows(4).any(|w| {
                (w[0] & 0xFFFF) == u32::from(OP_DECORATE) && w[2] == DEC_BINDING && w[3] == binding
            })
        };

        let mut vs = IrProgram::new(ShaderStage::Vertex);
        let vb = vs.new_block();
        let _ = vs.emit(
            vb,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 0,
            },
        );
        let _ = vs.emit(vb, None, Inst::Return);
        let mut bv = IrPassBudget::new(16);
        collect_resources(&mut vs, &mut bv).unwrap();
        let vs_words = emit_spirv(&vs, &DeviceCaps::default()).unwrap();
        assert!(has_binding(&vs_words, 0));
        assert!(!has_binding(&vs_words, 512));

        let mut fs = IrProgram::new(ShaderStage::Fragment);
        let fb = fs.new_block();
        let _ = fs.emit(
            fb,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 0,
            },
        );
        let f0 = fs.emit(fb, Some(IrType::F32), Inst::ConstF32(0));
        let _ = fs.emit(
            fb,
            Some(IrType::Vec4F32),
            Inst::SampleTex2d {
                cbuf_binding: None,
                cbuf_byte_offset: 32,
                heap_handle: None,
                coord_u: f0,
                coord_v: f0,
            },
        );
        let _ = fs.emit(fb, None, Inst::Return);
        let mut bf = IrPassBudget::new(16);
        collect_resources(&mut fs, &mut bf).unwrap();
        let fs_words = emit_spirv(&fs, &DeviceCaps::default()).unwrap();
        assert!(has_binding(&fs_words, 1024));
        assert!(has_binding(&fs_words, 1120));
        assert!(!has_binding(&fs_words, 0));
        assert!(!has_binding(&fs_words, 96));
    }

    #[test]
    fn emit_spirv_rejects_oob_color_output_target() {
        let mut oob = IrProgram::new(ShaderStage::Fragment);
        let blk = oob.new_block();
        let v0 = oob.emit(blk, Some(IrType::F32), Inst::ConstF32(0));
        let _ = oob.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(8, 0),
                value: v0,
            },
        );
        let _ = oob.emit(blk, None, Inst::Return);
        let mut budget = IrPassBudget::new(16);
        collect_resources(&mut oob, &mut budget).unwrap();
        let err = emit_spirv(&oob, &DeviceCaps::default()).unwrap_err();
        assert_eq!(
            err,
            ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "color output target index out of range",
            }
        );
    }

    #[test]
    fn emit_spirv_typed_fragment_color_outputs_mixed_uint_sint_float() {
        // Mixed RTs: RT0 = Uint, RT1 = Sint, RT2 = Float (multiple components each to hit lazy caches).
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let fb = prog.new_block();
        let c0 = prog.emit(fb, Some(IrType::F32), Inst::ConstF32(42));
        let c1 = prog.emit(fb, Some(IrType::F32), Inst::ConstF32(0xFFFF_FFFF));
        for comp in 0..2 {
            let _ = prog.emit(
                fb,
                None,
                Inst::StoreAttr {
                    attr: AttrId::ColorTarget(0, comp),
                    value: c0,
                },
            );
            let _ = prog.emit(
                fb,
                None,
                Inst::StoreAttr {
                    attr: AttrId::ColorTarget(1, comp),
                    value: c1,
                },
            );
            let _ = prog.emit(
                fb,
                None,
                Inst::StoreAttr {
                    attr: AttrId::ColorTarget(2, comp),
                    value: c0,
                },
            );
        }
        let _ = prog.emit(fb, None, Inst::Return);
        let mut b2 = IrPassBudget::new(64);
        collect_resources(&mut prog, &mut b2).unwrap();

        let mut out_types = [ColorOutputType::Float; MAX_COLOR_OUTPUT_TARGETS];
        out_types[0] = ColorOutputType::Uint;
        out_types[1] = ColorOutputType::Sint;
        out_types[2] = ColorOutputType::Float;
        let spv = emit_spirv_with_outputs(&prog, &DeviceCaps::default(), &out_types).unwrap();
        validate_spirv_structure(&spv).unwrap();

        let insts = spv_insts(&spv);
        // Signed 32-bit int type (OpTypeInt id 32 1) is emitted once for Sint output.
        let i32_types: Vec<u32> = insts
            .iter()
            .filter(|&&(op, ops)| {
                op == OP_TYPE_INT && ops.len() == 3 && ops[1] == 32 && ops[2] == 1
            })
            .map(|&(_, ops)| ops[0])
            .collect();
        assert_eq!(i32_types.len(), 1);
        let signed_scalar = i32_types[0];

        // Vec4<i32> type emitted once.
        let vec4_i32_types: Vec<u32> = insts
            .iter()
            .filter(|&&(op, ops)| {
                op == OP_TYPE_VECTOR && ops.len() == 3 && ops[1] == signed_scalar && ops[2] == 4
            })
            .map(|&(_, ops)| ops[0])
            .collect();
        assert_eq!(vec4_i32_types.len(), 1);
        let signed_vec4 = vec4_i32_types[0];

        // Locate u32 and vec4<u32> types and assert all 4 Output pointer types are emitted and used.
        let unsigned_scalar = insts
            .iter()
            .find(|&&(op, ops)| op == OP_TYPE_INT && ops.len() == 3 && ops[1] == 32 && ops[2] == 0)
            .map(|&(_, ops)| ops[0])
            .unwrap();
        let unsigned_vec4 = insts
            .iter()
            .find(|&&(op, ops)| {
                op == OP_TYPE_VECTOR && ops.len() == 3 && ops[1] == unsigned_scalar && ops[2] == 4
            })
            .map(|&(_, ops)| ops[0])
            .unwrap();
        let find_out_ptr = |pointee: u32| -> u32 {
            let ptrs: Vec<u32> = insts
                .iter()
                .filter(|&&(op, ops)| {
                    op == OP_TYPE_POINTER
                        && ops.len() == 3
                        && ops[1] == STORAGE_OUTPUT
                        && ops[2] == pointee
                })
                .map(|&(_, ops)| ops[0])
                .collect();
            assert_eq!(ptrs.len(), 1);
            ptrs[0]
        };
        let ptr_unsigned_vec4 = find_out_ptr(unsigned_vec4);
        let ptr_unsigned_scalar = find_out_ptr(unsigned_scalar);
        let ptr_signed_vec4 = find_out_ptr(signed_vec4);
        let ptr_signed_scalar = find_out_ptr(signed_scalar);

        assert!(insts.iter().any(|&(op, ops)| {
            op == OP_VARIABLE
                && ops.len() == 3
                && ops[0] == ptr_unsigned_vec4
                && ops[2] == STORAGE_OUTPUT
        }));
        assert!(insts.iter().any(|&(op, ops)| {
            op == OP_VARIABLE
                && ops.len() == 3
                && ops[0] == ptr_signed_vec4
                && ops[2] == STORAGE_OUTPUT
        }));
        assert_eq!(
            insts
                .iter()
                .filter(|&&(op, ops)| {
                    op == OP_ACCESS_CHAIN && ops.first() == Some(&ptr_unsigned_scalar)
                })
                .count(),
            2
        );
        assert_eq!(
            insts
                .iter()
                .filter(|&&(op, ops)| {
                    op == OP_ACCESS_CHAIN && ops.first() == Some(&ptr_signed_scalar)
                })
                .count(),
            2
        );

        // 4 OpBitcast instructions: 2 for RT0 (Uint) + 2 for RT1 (Sint); 0 for RT2 (Float).
        let bitcast_count = insts.iter().filter(|&&(op, _)| op == OP_BITCAST).count();
        assert_eq!(bitcast_count, 4);

        // Default all-Float emission emits zero OpTypeInt signedness=1 and zero OpBitcast.
        let spv_float = emit_spirv(&prog, &DeviceCaps::default()).unwrap();
        validate_spirv_structure(&spv_float).unwrap();
        let insts_float = spv_insts(&spv_float);
        assert!(
            !insts_float
                .iter()
                .any(|&(op, ops)| op == OP_TYPE_INT && ops.len() == 3 && ops[2] == 1)
        );
        assert!(!insts_float.iter().any(|&(op, _)| op == OP_BITCAST));
    }

    #[test]
    fn emit_spirv_function_locals_loop_and_switch_plus_fail_closed_guards() {
        // 1. Valid program using U32, U1, F32 locals + LoopCondBranch + Switch.
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let l_u32 = prog.new_local(IrType::U32);
        let l_u32_b = prog.new_local(IrType::U32); // exercises ty_ptr_fn_u32 cache hit
        let l_bool = prog.new_local(IrType::U1);
        let loc_float = prog.new_local(IrType::F32);
        let entry = prog.new_block();
        let hdr = prog.new_block();
        let sw = prog.new_block();
        let def = prog.new_block();
        let case0 = prog.new_block();
        let sw_m = prog.new_block();
        let cont = prog.new_block();
        let merge = prog.new_block();

        let z = prog.emit(entry, Some(IrType::U32), Inst::ConstU32(0));
        let fb = prog.emit(entry, Some(IrType::U1), Inst::ConstBool(false));
        let zf = prog.emit(entry, Some(IrType::F32), Inst::ConstF32(0));
        let _ = prog.emit(
            entry,
            None,
            Inst::StoreLocal {
                local: l_u32,
                value: z,
            },
        );
        let _ = prog.emit(
            entry,
            None,
            Inst::StoreLocal {
                local: l_u32_b,
                value: z,
            },
        );
        let _ = prog.emit(
            entry,
            None,
            Inst::StoreLocal {
                local: l_bool,
                value: fb,
            },
        );
        let _ = prog.emit(
            entry,
            None,
            Inst::StoreLocal {
                local: loc_float,
                value: zf,
            },
        );
        let _ = prog.emit(entry, None, Inst::Branch(hdr));

        let pc = prog.emit(hdr, Some(IrType::U32), Inst::LoadLocal(l_u32));
        let _b = prog.emit(hdr, Some(IrType::U1), Inst::LoadLocal(l_bool));
        let _f = prog.emit(hdr, Some(IrType::F32), Inst::LoadLocal(loc_float));
        let sent = prog.emit(hdr, Some(IrType::U32), Inst::ConstU32(u32::MAX));
        let keep = prog.emit(
            hdr,
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                signed: false,
                lhs: pc,
                rhs: sent,
            },
        );
        let _ = prog.emit(
            hdr,
            None,
            Inst::LoopCondBranch {
                cond: keep,
                body_block: sw,
                merge_block: merge,
                continue_block: cont,
            },
        );
        let _ = prog.emit(
            sw,
            None,
            Inst::Switch {
                selector: pc,
                default_block: def,
                merge_block: sw_m,
                targets: vec![(0, case0)],
            },
        );
        let done = prog.emit(def, Some(IrType::U32), Inst::ConstU32(u32::MAX));
        let _ = prog.emit(
            def,
            None,
            Inst::StoreLocal {
                local: l_u32,
                value: done,
            },
        );
        let _ = prog.emit(def, None, Inst::Branch(sw_m));
        let done0 = prog.emit(case0, Some(IrType::U32), Inst::ConstU32(u32::MAX));
        let _ = prog.emit(
            case0,
            None,
            Inst::StoreLocal {
                local: l_u32,
                value: done0,
            },
        );
        let _ = prog.emit(case0, None, Inst::Branch(sw_m));
        let _ = prog.emit(sw_m, None, Inst::Branch(cont));
        let _ = prog.emit(cont, None, Inst::Branch(hdr));
        let _ = prog.emit(merge, None, Inst::Return);

        let spv = emit_spirv(&prog, &DeviceCaps::default()).unwrap();
        validate_spirv_structure(&spv).unwrap();
        let insts = spv_insts(&spv);
        assert!(insts.iter().any(|&(op, _)| op == OP_LOOP_MERGE));
        assert!(insts.iter().any(|&(op, _)| op == OP_SWITCH));
        assert_eq!(
            insts
                .iter()
                .filter(|&&(op, ops)| op == OP_VARIABLE && ops.get(2) == Some(&STORAGE_FUNCTION))
                .count(),
            4
        );
    }

    #[test]
    fn emit_spirv_function_locals_fail_closed_guards() {
        use crate::ir::{LocalId, LocalVar};

        // Fail-closed guards: locals with empty blocks, duplicate local ID, unsupported local type,
        // undeclared local in LoadLocal/StoreLocal.
        let mut no_blocks = IrProgram::new(ShaderStage::Fragment);
        let _ = no_blocks.new_local(IrType::U32);
        assert!(emit_spirv(&no_blocks, &DeviceCaps::default()).is_err());

        let mut dup_local = IrProgram::new(ShaderStage::Fragment);
        let b0 = dup_local.new_block();
        let _ = dup_local.emit(b0, None, Inst::Return);
        dup_local.locals.push(LocalVar {
            id: LocalId(0),
            ty: IrType::U32,
        });
        dup_local.locals.push(LocalVar {
            id: LocalId(0),
            ty: IrType::U32,
        });
        assert!(emit_spirv(&dup_local, &DeviceCaps::default()).is_err());

        let mut bad_ty = IrProgram::new(ShaderStage::Fragment);
        let b0 = bad_ty.new_block();
        let _ = bad_ty.new_local(IrType::Vec4F32);
        let _ = bad_ty.emit(b0, None, Inst::Return);
        assert!(emit_spirv(&bad_ty, &DeviceCaps::default()).is_err());

        let mut undecl_load = IrProgram::new(ShaderStage::Fragment);
        let b0 = undecl_load.new_block();
        let _ = undecl_load.emit(b0, Some(IrType::U32), Inst::LoadLocal(LocalId(9)));
        let _ = undecl_load.emit(b0, None, Inst::Return);
        assert!(emit_spirv(&undecl_load, &DeviceCaps::default()).is_err());

        let mut undecl_store = IrProgram::new(ShaderStage::Fragment);
        let b0 = undecl_store.new_block();
        let v0 = undecl_store.emit(b0, Some(IrType::U32), Inst::ConstU32(1));
        let _ = undecl_store.emit(
            b0,
            None,
            Inst::StoreLocal {
                local: LocalId(9),
                value: v0,
            },
        );
        let _ = undecl_store.emit(b0, None, Inst::Return);
        assert!(emit_spirv(&undecl_store, &DeviceCaps::default()).is_err());

        // QueryTex2dSize rejects component >= 2 and undeclared texture binding.
        let mut bad_q = IrProgram::new(ShaderStage::Fragment);
        let b0 = bad_q.new_block();
        let lod = bad_q.emit(b0, Some(IrType::U32), Inst::ConstU32(0));
        let _ = bad_q.emit(
            b0,
            Some(IrType::U32),
            Inst::QueryTex2dSize {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
                lod,
                component: 3,
            },
        );
        let _ = bad_q.emit(b0, None, Inst::Return);
        collect_resources(&mut bad_q, &mut IrPassBudget::new(1024)).unwrap();
        assert!(emit_spirv(&bad_q, &DeviceCaps::default()).is_err());
        assert_eq!(
            input_var_key(ShaderStage::Fragment, AttrId::PointCoord(2)),
            None
        );
        assert_eq!(
            input_var_key(ShaderStage::Fragment, AttrId::PointCoord(3)),
            None
        );
    }

    #[test]
    fn emit_spirv_dynamic_ldc_guards_oob_with_uless_than_and_zero_select() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let b0 = prog.new_block();
        let dyn_off = prog.emit(b0, Some(IrType::U32), Inst::ConstU32(0x1_0000));
        let loaded = prog.emit(
            b0,
            Some(IrType::U32),
            Inst::LoadCbufDynamic {
                binding: 0,
                byte_offset: dyn_off,
            },
        );
        let as_f = prog.emit(b0, Some(IrType::F32), Inst::BitcastU32ToF32(loaded));
        let _ = prog.emit(
            b0,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 0),
                value: as_f,
            },
        );
        let _ = prog.emit(b0, None, Inst::Return);
        collect_resources(&mut prog, &mut IrPassBudget::new(256)).unwrap();
        let spv = emit_spirv(&prog, &DeviceCaps::default()).unwrap();
        // Extract constants (ID -> u32 value) and verify OP_ULESS_THAN compares against vec4_count (4096)
        // and OP_SELECT uses that boolean to select loaded value vs 0.
        let mut consts: BTreeMap<u32, u32> = BTreeMap::new();
        let mut uless_res: Option<(u32, u32)> = None;
        let mut select_zero_ok = false;
        let mut i = 5usize;
        while i < spv.len() {
            let wc = usize::try_from(spv[i] >> 16).unwrap_or(1);
            let op = u16::try_from(spv[i] & 0xFFFF).unwrap_or(0);
            if op == OP_CONSTANT && wc == 4 {
                consts.insert(spv[i + 2], spv[i + 3]);
            } else if op == OP_ULESS_THAN && wc == 5 {
                uless_res = Some((spv[i + 2], spv[i + 4]));
            } else if op == OP_SELECT
                && wc == 6
                && let Some((cond_id, _)) = uless_res
                && spv[i + 3] == cond_id
                && consts.get(&spv[i + 5]) == Some(&0)
            {
                select_zero_ok = true;
            }
            i = i.saturating_add(wc.max(1));
        }
        let (_, rhs_id) = uless_res.expect("expected OP_ULESS_THAN for dynamic LDC OOB check");
        assert_eq!(consts.get(&rhs_id), Some(&4096));
        assert!(select_zero_ok, "expected OP_SELECT returning 0 when OOB");
    }

    fn build_frag_with_pos_locals_and_discard() -> IrProgram {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let loc_f = prog.new_local(IrType::F32);
        let b0 = prog.new_block();
        let b_kill = prog.new_block();
        let b_keep = prog.new_block();

        let px = prog.emit(
            b0,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Position(0),
            },
        );
        let pz = prog.emit(
            b0,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Position(2),
            },
        );
        let _ = prog.emit(
            b0,
            None,
            Inst::StoreLocal {
                local: loc_f,
                value: px,
            },
        );
        let half = prog.emit(b0, Some(IrType::F32), Inst::ConstF32(0.5_f32.to_bits()));
        let do_kill = prog.emit(
            b0,
            Some(IrType::U1),
            Inst::CmpF32 {
                op: CmpOp::Lt,
                ordered: true,
                lhs: pz,
                rhs: half,
            },
        );
        let _ = prog.emit(
            b0,
            None,
            Inst::CondBranch {
                cond: do_kill,
                true_block: b_kill,
                false_block: b_keep,
                merge_block: b_keep,
            },
        );
        let _ = prog.emit(b_kill, None, Inst::Discard);
        let loaded = prog.emit(b_keep, Some(IrType::F32), Inst::LoadLocal(loc_f));
        let _ = prog.emit(
            b_keep,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 0),
                value: loaded,
            },
        );
        let _ = prog.emit(b_keep, None, Inst::Return);
        collect_resources(&mut prog, &mut IrPassBudget::new(256)).unwrap();
        prog
    }

    #[test]
    fn emit_spirv_quantize_frag_depth_unorm24_emits_exact_guarded_prologue() {
        let prog = build_frag_with_pos_locals_and_discard();
        let cfg_on = TranslateConfig {
            quantize_frag_depth_unorm24: true,
            ..TranslateConfig::default()
        };
        let spv_on = emit_spirv_with_config(&prog, &DeviceCaps::default(), &cfg_on).unwrap();
        validate_spirv_structure(&spv_on).unwrap();
        let insts = spv_insts(&spv_on);

        // 1) OpExecutionMode %main DepthReplacing (12) present.
        assert!(
            insts
                .iter()
                .any(|&(op, ops)| op == OP_EXECUTION_MODE && ops.get(1) == Some(&12))
        );

        // 2) Exactly ONE BuiltIn FragCoord variable (reusing InputPosition) and ONE BuiltIn FragDepth.
        let builtin_vars = |bi: u32| -> Vec<u32> {
            insts
                .iter()
                .filter(|&&(op, ops)| {
                    op == OP_DECORATE && ops.len() == 3 && ops[1] == DEC_BUILT_IN && ops[2] == bi
                })
                .map(|&(_, ops)| ops[0])
                .collect()
        };
        let coord_vars = builtin_vars(BUILTIN_FRAG_COORD);
        let depth_vars = builtin_vars(BUILTIN_FRAG_DEPTH);
        assert_eq!(coord_vars.len(), 1);
        assert_eq!(depth_vars.len(), 1);
        let coord_var = coord_vars[0];
        let depth_var = depth_vars[0];
        assert!(insts.iter().any(|&(op, ops)| {
            op == OP_VARIABLE && ops.len() == 3 && ops[1] == depth_var && ops[2] == STORAGE_OUTPUT
        }));

        // Both FragCoord and FragDepth appear once each in OpEntryPoint interface list.
        let (_, ep_ops) = insts
            .iter()
            .copied()
            .find(|&(op, _)| op == OP_ENTRY_POINT)
            .unwrap();
        assert_eq!(ep_ops.iter().filter(|&&id| id == coord_var).count(), 1);
        assert_eq!(ep_ops.iter().filter(|&&id| id == depth_var).count(), 1);

        // 3) Collect scalar constants (id -> literal bits) and NoContraction targets.
        let consts: BTreeMap<u32, u32> = insts
            .iter()
            .filter(|&&(op, ops)| op == OP_CONSTANT && ops.len() == 3)
            .map(|&(_, ops)| (ops[1], ops[2]))
            .collect();
        let no_contraction: Vec<u32> = insts
            .iter()
            .filter(|&&(op, ops)| {
                op == OP_DECORATE && ops.len() == 2 && ops[1] == DEC_NO_CONTRACTION
            })
            .map(|&(_, ops)| ops[0])
            .collect();

        // 4) Entry block ordering: OpLabel -> all Function OpVariables -> UNORM24 FragDepth prologue.
        let first_label = insts.iter().position(|&(op, _)| op == OP_LABEL).unwrap();
        let after_label = &insts[first_label + 1..];
        assert_eq!(after_label[0].0, OP_VARIABLE);
        assert_eq!(after_label[0].1[2], STORAGE_FUNCTION);
        let prologue = &after_label[1..];

        // Exact 14-instruction prologue sequence:
        // [0] OpAccessChain %ptr_z = %coord_var[2]
        assert_eq!(prologue[0].0, OP_ACCESS_CHAIN);
        assert_eq!(prologue[0].1[2], coord_var);
        assert_eq!(consts.get(&prologue[0].1[3]), Some(&2));
        let ptr_z = prologue[0].1[1];
        // [1] OpLoad %raw_z = *%ptr_z
        assert_eq!(prologue[1].0, OP_LOAD);
        assert_eq!(prologue[1].1[2], ptr_z);
        let raw_z = prologue[1].1[1];
        // [2] OpBitcast %bits = u32(%raw_z)
        assert_eq!(prologue[2].0, OP_BITCAST);
        assert_eq!(prologue[2].1[2], raw_z);
        let bits = prologue[2].1[1];
        // [3] OpBitwiseAnd %abs_bits = %bits & 0x7FFF_FFFF
        assert_eq!(prologue[3].0, OP_BITWISE_AND);
        assert_eq!(prologue[3].1[2], bits);
        assert_eq!(consts.get(&prologue[3].1[3]), Some(&0x7FFF_FFFF));
        let abs_bits = prologue[3].1[1];
        // [4] OpUGreaterThanEqual %is_non_finite = %abs_bits >= 0x7F80_0000
        assert_eq!(prologue[4].0, OP_UGREATER_THAN_EQUAL);
        assert_eq!(prologue[4].1[2], abs_bits);
        assert_eq!(consts.get(&prologue[4].1[3]), Some(&0x7F80_0000));
        let is_non_finite = prologue[4].1[1];
        // [5] OpSelect %finite_z = %is_non_finite ? 0.0 : %raw_z
        assert_eq!(prologue[5].0, OP_SELECT);
        assert_eq!(prologue[5].1[2], is_non_finite);
        assert_eq!(consts.get(&prologue[5].1[3]), Some(&0.0_f32.to_bits()));
        assert_eq!(prologue[5].1[4], raw_z);
        let finite_z = prologue[5].1[1];
        // [6] GLSL FMax(%finite_z, 0.0) -> [7] GLSL FMin(%clamped_lo, 1.0)
        assert_eq!(prologue[6].0, OP_EXT_INST);
        assert_eq!(prologue[6].1[3], GLSL_FMAX);
        assert_eq!(prologue[6].1[4], finite_z);
        assert_eq!(consts.get(&prologue[6].1[5]), Some(&0.0_f32.to_bits()));
        let clamped_lo = prologue[6].1[1];
        assert_eq!(prologue[7].0, OP_EXT_INST);
        assert_eq!(prologue[7].1[3], GLSL_FMIN);
        assert_eq!(prologue[7].1[4], clamped_lo);
        assert_eq!(consts.get(&prologue[7].1[5]), Some(&1.0_f32.to_bits()));
        let clamped = prologue[7].1[1];
        // [8] OpFMul %scaled = %clamped * 16_777_215.0 (NoContraction)
        assert_eq!(prologue[8].0, OP_FMUL);
        assert_eq!(prologue[8].1[2], clamped);
        assert_eq!(
            consts.get(&prologue[8].1[3]),
            Some(&16_777_215.0_f32.to_bits())
        );
        let scaled = prologue[8].1[1];
        // [9] GLSL RoundEven(%scaled)
        assert_eq!(prologue[9].0, OP_EXT_INST);
        assert_eq!(prologue[9].1[3], GLSL_ROUND_EVEN);
        assert_eq!(prologue[9].1[4], scaled);
        let rounded = prologue[9].1[1];
        // [10] OpFMul %t = %rounded * 2^-24 (NoContraction)
        assert_eq!(prologue[10].0, OP_FMUL);
        assert_eq!(prologue[10].1[2], rounded);
        assert_eq!(consts.get(&prologue[10].1[3]), Some(&0x3380_0000));
        let t = prologue[10].1[1];
        // [11] OpFMul %t2 = %t * 2^-24 (NoContraction)
        assert_eq!(prologue[11].0, OP_FMUL);
        assert_eq!(prologue[11].1[2], t);
        assert_eq!(consts.get(&prologue[11].1[3]), Some(&0x3380_0000));
        let t2 = prologue[11].1[1];
        // [12] OpFAdd %q = %t + %t2 (NoContraction)
        assert_eq!(prologue[12].0, OP_FADD);
        assert_eq!(prologue[12].1[2], t);
        assert_eq!(prologue[12].1[3], t2);
        let q = prologue[12].1[1];
        // [13] OpStore %depth_var %q
        assert_eq!(prologue[13].0, OP_STORE);
        assert_eq!(prologue[13].1[0], depth_var);
        assert_eq!(prologue[13].1[1], q);

        assert_eq!(no_contraction, vec![scaled, t, t2, q]);
    }

    #[test]
    fn emit_spirv_quantize_frag_depth_unorm24_absent_when_disabled_and_non_fragment_invariant() {
        let prog = build_frag_with_pos_locals_and_discard();
        let spv_off =
            emit_spirv_with_config(&prog, &DeviceCaps::default(), &TranslateConfig::default())
                .unwrap();
        validate_spirv_structure(&spv_off).unwrap();
        let insts_off = spv_insts(&spv_off);
        assert!(
            !insts_off
                .iter()
                .any(|&(op, ops)| op == OP_EXECUTION_MODE && ops.get(1) == Some(&12))
        );
        assert!(!insts_off.iter().any(|&(op, ops)| {
            op == OP_DECORATE && ops.get(1) == Some(&DEC_BUILT_IN) && ops.get(2) == Some(&22)
        }));
        assert!(
            !insts_off
                .iter()
                .any(|&(op, ops)| op == OP_DECORATE && ops.get(1) == Some(&DEC_NO_CONTRACTION))
        );

        // Fragment shader that never explicitly reads Position still declares FragCoord once.
        let mut simple_fs = IrProgram::new(ShaderStage::Fragment);
        let b0 = simple_fs.new_block();
        let one = simple_fs.emit(b0, Some(IrType::F32), Inst::ConstF32(1.0_f32.to_bits()));
        let _ = simple_fs.emit(
            b0,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 0),
                value: one,
            },
        );
        let _ = simple_fs.emit(b0, None, Inst::Return);
        collect_resources(&mut simple_fs, &mut IrPassBudget::new(64)).unwrap();
        let cfg_on = TranslateConfig {
            quantize_frag_depth_unorm24: true,
            ..TranslateConfig::default()
        };
        let spv_simple =
            emit_spirv_with_config(&simple_fs, &DeviceCaps::default(), &cfg_on).unwrap();
        validate_spirv_structure(&spv_simple).unwrap();
        let simple_insts = spv_insts(&spv_simple);
        assert_eq!(
            simple_insts
                .iter()
                .filter(|&&(op, ops)| {
                    op == OP_DECORATE
                        && ops.len() == 3
                        && ops[1] == DEC_BUILT_IN
                        && ops[2] == BUILTIN_FRAG_COORD
                })
                .count(),
            1
        );

        // Vertex and Compute stages are completely invariant to quantize_frag_depth_unorm24.
        for stage in [ShaderStage::Vertex, ShaderStage::Compute] {
            let mut non_frag = IrProgram::new(stage);
            let blk = non_frag.new_block();
            let _ = non_frag.emit(blk, None, Inst::Return);
            let spv_a = emit_spirv_with_config(
                &non_frag,
                &DeviceCaps::default(),
                &TranslateConfig::default(),
            )
            .unwrap();
            let spv_b = emit_spirv_with_config(&non_frag, &DeviceCaps::default(), &cfg_on).unwrap();
            assert_eq!(spv_a, spv_b);
        }
    }

    #[test]
    fn emit_spirv_alpha_test_fails_closed_without_float_rt0() {
        use crate::{AlphaTestConfig, AlphaTestFunc};
        // Depth-only Fragment shader (no OutputColor(0)).
        let mut depth_only = IrProgram::new(ShaderStage::Fragment);
        let b0 = depth_only.new_block();
        let z = depth_only.emit(b0, Some(IrType::F32), Inst::ConstF32(0.5_f32.to_bits()));
        let _ = depth_only.emit(
            b0,
            None,
            Inst::StoreAttr {
                attr: AttrId::FragDepth,
                value: z,
            },
        );
        let _ = depth_only.emit(b0, None, Inst::Return);
        collect_resources(&mut depth_only, &mut IrPassBudget::new(64)).unwrap();

        // Func not in {Always, Never} with missing RT0 MUST fail closed (D-W19-3).
        let cfg_less = TranslateConfig {
            alpha_test: Some(AlphaTestConfig {
                func: AlphaTestFunc::Less,
                ref_bits: 0.5_f32.to_bits(),
            }),
            ..TranslateConfig::default()
        };
        assert_eq!(
            emit_spirv_with_config(&depth_only, &DeviceCaps::default(), &cfg_less),
            Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "alpha_test_missing_rt0",
            })
        );

        // Func == Never still emits OpKill even without RT0 or with non-float RT0.
        let mut cfg_never_uint = TranslateConfig {
            alpha_test: Some(AlphaTestConfig {
                func: AlphaTestFunc::Never,
                ref_bits: 0.5_f32.to_bits(),
            }),
            ..TranslateConfig::default()
        };
        cfg_never_uint.color_output_types[0] = ColorOutputType::Uint;
        let spv_never =
            emit_spirv_with_config(&depth_only, &DeviceCaps::default(), &cfg_never_uint).unwrap();
        validate_spirv_structure(&spv_never).unwrap();
        assert!(spv_insts(&spv_never).iter().any(|&(op, _)| op == OP_KILL));

        // Fragment shader with RT0 present, but non-float ColorOutputType[0] MUST fail closed.
        let mut color_fs = IrProgram::new(ShaderStage::Fragment);
        let b1 = color_fs.new_block();
        let one = color_fs.emit(b1, Some(IrType::F32), Inst::ConstF32(1.0_f32.to_bits()));
        for c in 0..4u8 {
            let _ = color_fs.emit(
                b1,
                None,
                Inst::StoreAttr {
                    attr: AttrId::ColorTarget(0, c),
                    value: one,
                },
            );
        }
        let _ = color_fs.emit(b1, None, Inst::Return);
        collect_resources(&mut color_fs, &mut IrPassBudget::new(64)).unwrap();

        for bad_ty in [ColorOutputType::Uint, ColorOutputType::Sint] {
            let mut cfg_bad = cfg_less.clone();
            cfg_bad.color_output_types[0] = bad_ty;
            assert_eq!(
                emit_spirv_with_config(&color_fs, &DeviceCaps::default(), &cfg_bad),
                Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "alpha_test_non_float_rt0",
                })
            );
        }

        // Always remains a valid no-op even on non-float RT0.
        let mut cfg_always_uint = TranslateConfig {
            alpha_test: Some(AlphaTestConfig {
                func: AlphaTestFunc::Always,
                ref_bits: 0.5_f32.to_bits(),
            }),
            ..TranslateConfig::default()
        };
        cfg_always_uint.color_output_types[0] = ColorOutputType::Uint;
        let spv_always =
            emit_spirv_with_config(&color_fs, &DeviceCaps::default(), &cfg_always_uint).unwrap();
        validate_spirv_structure(&spv_always).unwrap();
        assert!(!spv_insts(&spv_always).iter().any(|&(op, _)| op == OP_KILL));
    }

    #[test]
    fn emit_spirv_lower_left_frag_coord_y_emits_fsub_from_height() {
        let mut fs = IrProgram::new(ShaderStage::Fragment);
        let b0 = fs.new_block();
        let fx = fs.emit(
            b0,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Position(0),
            },
        );
        let fy = fs.emit(
            b0,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Position(1),
            },
        );
        let _ = fs.emit(
            b0,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 0),
                value: fx,
            },
        );
        let _ = fs.emit(
            b0,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 1),
                value: fy,
            },
        );
        let _ = fs.emit(b0, None, Inst::Return);
        collect_resources(&mut fs, &mut IrPassBudget::new(64)).unwrap();

        let spv_off =
            emit_spirv_with_config(&fs, &DeviceCaps::default(), &TranslateConfig::default())
                .unwrap();
        validate_spirv_structure(&spv_off).unwrap();
        assert!(!spv_insts(&spv_off).iter().any(|&(op, _)| op == OP_FSUB));

        let height_bits = 480.0_f32.to_bits();
        let cfg_on = TranslateConfig {
            lower_left_frag_coord_height_bits: Some(height_bits),
            ..TranslateConfig::default()
        };
        let spv_on = emit_spirv_with_config(&fs, &DeviceCaps::default(), &cfg_on).unwrap();
        validate_spirv_structure(&spv_on).unwrap();
        let insts = spv_insts(&spv_on);
        let height_const_id = insts
            .iter()
            .find_map(|&(op, ops)| {
                (op == OP_CONSTANT && ops.get(2) == Some(&height_bits)).then(|| ops[1])
            })
            .expect("height f32 constant must be emitted");
        let fsub_count = insts
            .iter()
            .filter(|&&(op, ops)| op == OP_FSUB && ops.get(2) == Some(&height_const_id))
            .count();
        assert_eq!(
            fsub_count, 1,
            "only FragCoord.y (Position(1)) must emit height - y"
        );

        // Vertex shaders loading Position(1) are invariant to lower_left_frag_coord_height_bits.
        let mut vs = IrProgram::new(ShaderStage::Vertex);
        let vb = vs.new_block();
        let vy = vs.emit(
            vb,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Generic(0, 1),
            },
        );
        let _ = vs.emit(
            vb,
            None,
            Inst::StoreAttr {
                attr: AttrId::Position(1),
                value: vy,
            },
        );
        let _ = vs.emit(vb, None, Inst::Return);
        collect_resources(&mut vs, &mut IrPassBudget::new(64)).unwrap();
        assert_eq!(
            emit_spirv_with_config(&vs, &DeviceCaps::default(), &TranslateConfig::default())
                .unwrap(),
            emit_spirv_with_config(&vs, &DeviceCaps::default(), &cfg_on).unwrap()
        );
    }

    #[test]
    fn emit_spirv_is_byte_identical_across_independent_instances() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        let loc_u32 = prog.new_local(IrType::U32);
        let lane = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId),
        );
        let c7 = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(7));
        let mul_hi = prog.emit(blk, Some(IrType::U32), Inst::UMulHi(lane, c7));
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreLocal {
                local: loc_u32,
                value: mul_hi,
            },
        );
        let loaded = prog.emit(blk, Some(IrType::U32), Inst::LoadLocal(loc_u32));
        let qsize = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::QueryTex2dSize {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
                lod: loaded,
                component: 0,
            },
        );
        let qlevels = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::QueryTex2dLevels {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
            },
        );
        let qsum = prog.emit(blk, Some(IrType::U32), Inst::IAdd(qsize, qlevels));
        let pc_x = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::PointCoord(0),
            },
        );
        let fval = prog.emit(blk, Some(IrType::F32), Inst::BitcastU32ToF32(qsum));
        let out_r = prog.emit(blk, Some(IrType::F32), Inst::FAdd(fval, pc_x));
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 0),
                value: out_r,
            },
        );
        let _ = prog.emit(blk, None, Inst::Return);
        collect_resources(&mut prog, &mut IrPassBudget::new(128)).unwrap();

        let mut cfg = TranslateConfig::default();
        cfg.color_output_types[0] = ColorOutputType::Sint;
        let baseline = emit_spirv_with_config(&prog, &DeviceCaps::default(), &cfg).unwrap();
        validate_spirv_structure(&baseline).unwrap();

        let insts = spv_insts(&baseline);
        assert!(insts.iter().any(|&(op, _)| op == OP_IMAGE_QUERY_LEVELS));
        let struct_ids: Vec<u32> = insts
            .iter()
            .filter(|&&(op, _)| op == OP_TYPE_STRUCT)
            .map(|&(_, ops)| ops[0])
            .collect();
        let umul_ty = insts
            .iter()
            .find_map(|&(op, ops)| (op == OP_UMUL_EXTENDED).then(|| ops[0]))
            .expect("OpUMulExtended must be emitted");
        assert!(struct_ids.contains(&umul_ty));
        let pc_var_id = insts
            .iter()
            .find_map(|&(op, ops)| {
                (op == OP_DECORATE
                    && ops.len() >= 3
                    && ops[1] == DEC_BUILT_IN
                    && ops[2] == BUILTIN_POINT_COORD)
                    .then(|| ops[0])
            })
            .expect("PointCoord variable must be decorated");
        let pc_ptr_ty = insts
            .iter()
            .find_map(|&(op, ops)| (op == OP_VARIABLE && ops[1] == pc_var_id).then(|| ops[0]))
            .expect("PointCoord OpVariable must exist");
        assert!(insts.iter().any(|&(op, ops)| op == OP_TYPE_POINTER
            && ops[0] == pc_ptr_ty
            && ops[1] == STORAGE_INPUT));

        for _ in 0..8 {
            let run = emit_spirv_with_config(&prog, &DeviceCaps::default(), &cfg).unwrap();
            assert_eq!(run, baseline);
        }
    }

    #[test]
    fn preregistered_hot_types_are_reused_by_intern_type() {
        let prog = IrProgram::new(ShaderStage::Fragment);
        let cfg = TranslateConfig::default();
        let mut b = SpirvBuilder::new(&prog, &cfg, DeviceCaps::default());
        let words_before = b.types_consts_vars.len();
        assert_eq!(
            b.intern_type(SpvTypeKey::Int {
                width: 32,
                signed: false
            }),
            b.ty_u32
        );
        assert_eq!(
            b.intern_type(SpvTypeKey::Vector {
                elem: b.ty_f32,
                count: 4
            }),
            b.ty_vec4_f32
        );
        assert_eq!(
            b.intern_type(SpvTypeKey::Vector {
                elem: b.ty_u32,
                count: 4
            }),
            b.ty_vec4_u32
        );
        assert_eq!(
            b.intern_type(SpvTypeKey::Pointer {
                storage: STORAGE_INPUT,
                pointee: b.ty_vec4_f32
            }),
            b.ty_ptr_in_vec4
        );
        assert_eq!(
            b.intern_type(SpvTypeKey::Pointer {
                storage: STORAGE_OUTPUT,
                pointee: b.ty_vec4_f32
            }),
            b.ty_ptr_out_vec4
        );
        assert_eq!(
            b.intern_type(SpvTypeKey::Pointer {
                storage: STORAGE_INPUT,
                pointee: b.ty_f32
            }),
            b.ty_ptr_in_f32
        );
        assert_eq!(
            b.intern_type(SpvTypeKey::Pointer {
                storage: STORAGE_OUTPUT,
                pointee: b.ty_f32
            }),
            b.ty_ptr_out_f32
        );
        assert_eq!(
            b.intern_type(SpvTypeKey::Pointer {
                storage: STORAGE_UNIFORM,
                pointee: b.ty_u32
            }),
            b.ty_ptr_uniform_u32
        );
        assert_eq!(b.types_consts_vars.len(), words_before);
    }

    #[test]
    fn emit_spirv_mandated_early_z_and_fixed_point_size_stage_guards() {
        let mut fs_prog = IrProgram::new(ShaderStage::Fragment);
        let fb = fs_prog.new_block();
        fs_prog.emit(fb, None, Inst::Return);
        let mut vs_prog = IrProgram::new(ShaderStage::Vertex);
        let vb = vs_prog.new_block();
        vs_prog.emit(vb, None, Inst::Return);

        let cfg_ez = TranslateConfig {
            mandated_early_z: true,
            fixed_state_point_size: Some(4.0f32.to_bits()),
            ..TranslateConfig::default()
        };
        let has_exec_mode = |words: &[u32], mode: u32| {
            let mut i = 5usize;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = (words[i] & 0xFFFF) as u16;
                if op == OP_EXECUTION_MODE && wc >= 3 && words[i + 2] == mode {
                    return true;
                }
                i += wc.max(1);
            }
            false
        };
        let has_builtin = |words: &[u32], bi: u32| {
            let mut i = 5usize;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = (words[i] & 0xFFFF) as u16;
                if op == OP_DECORATE
                    && wc >= 4
                    && words[i + 2] == DEC_BUILT_IN
                    && words[i + 3] == bi
                {
                    return true;
                }
                i += wc.max(1);
            }
            false
        };
        let fs_spv = emit_spirv_with_config(&fs_prog, &DeviceCaps::default(), &cfg_ez).unwrap();
        let vs_spv = emit_spirv_with_config(&vs_prog, &DeviceCaps::default(), &cfg_ez).unwrap();
        assert!(has_exec_mode(&fs_spv, EXEC_MODE_EARLY_FRAGMENT_TESTS));
        assert!(!has_exec_mode(&vs_spv, EXEC_MODE_EARLY_FRAGMENT_TESTS));
        assert!(has_builtin(&vs_spv, BUILTIN_POINT_SIZE));
        assert!(!has_builtin(&fs_spv, BUILTIN_POINT_SIZE));

        // mandated_early_z fails closed on quantize_frag_depth_unorm24 alone OR FragDepth write alone.
        let cfg_ez_q = TranslateConfig {
            mandated_early_z: true,
            quantize_frag_depth_unorm24: true,
            ..TranslateConfig::default()
        };
        assert!(emit_spirv_with_config(&fs_prog, &DeviceCaps::default(), &cfg_ez_q).is_err());

        let mut fs_depth = IrProgram::new(ShaderStage::Fragment);
        let db = fs_depth.new_block();
        let half = fs_depth.emit(db, Some(IrType::F32), Inst::ConstF32(0.5f32.to_bits()));
        fs_depth.emit(
            db,
            None,
            Inst::StoreAttr {
                attr: AttrId::FragDepth,
                value: half,
            },
        );
        fs_depth.emit(db, None, Inst::Return);
        let mut budget = IrPassBudget::new(1024);
        collect_resources(&mut fs_depth, &mut budget).unwrap();
        assert!(emit_spirv_with_config(&fs_depth, &DeviceCaps::default(), &cfg_ez).is_err());
    }

    #[test]
    fn emit_spirv_vertex_outputs_start_as_zero_zero_zero_one() {
        // A VS that writes only Position.xy (FE NX2 fullscreen composite) must still emit
        // w = 1: every vec4 Position/Generic output is stored as (0, 0, 0, 1) once, up front.
        let build = |stage: ShaderStage, attrs: &[AttrId]| {
            let mut prog = IrProgram::new(stage);
            let b = prog.new_block();
            let v = prog.emit(b, Some(IrType::F32), Inst::ConstF32(0.25f32.to_bits()));
            for &attr in attrs {
                prog.emit(b, None, Inst::StoreAttr { attr, value: v });
            }
            prog.emit(b, None, Inst::Return);
            let mut budget = IrPassBudget::new(1024);
            collect_resources(&mut prog, &mut budget).unwrap();
            emit_spirv_with_config(&prog, &DeviceCaps::default(), &TranslateConfig::default())
                .unwrap()
        };
        let default_vec4_stores = |words: &[u32]| {
            let insts = spv_insts(words);
            let f32_bits: BTreeMap<u32, u32> = insts
                .iter()
                .filter(|(op, a)| *op == OP_CONSTANT && a.len() == 3)
                .map(|(_, a)| (a[1], a[2]))
                .collect();
            let defaults: Vec<u32> = insts
                .iter()
                .filter(|(op, a)| {
                    *op == OP_CONSTANT_COMPOSITE
                        && a.len() == 6
                        && a[2..]
                            .iter()
                            .map(|id| f32_bits.get(id).copied())
                            .eq([0.0f32, 0.0, 0.0, 1.0].map(|f| Some(f.to_bits())))
                })
                .map(|(_, a)| a[1])
                .collect();
            insts
                .iter()
                .filter(|(op, a)| *op == OP_STORE && a.len() == 2 && defaults.contains(&a[1]))
                .count()
        };
        let vs = build(
            ShaderStage::Vertex,
            &[
                AttrId::Position(0),
                AttrId::Position(1),
                AttrId::Generic(0, 0),
                AttrId::PointSize,
            ],
        );
        assert_eq!(default_vec4_stores(&vs), 2);
        let fs = build(ShaderStage::Fragment, &[AttrId::ColorTarget(0, 0)]);
        assert_eq!(default_vec4_stores(&fs), 0);
    }

    #[test]
    fn emit_spirv_compute_local_size_demote_dual_source_and_vertex_tex_metadata() {
        // 1) Compute LocalSize X Y Z propagation
        let mut comp = IrProgram::new(ShaderStage::Compute);
        let cb = comp.new_block();
        comp.emit(cb, None, Inst::Return);
        let mut budget = IrPassBudget::new(1024);
        collect_resources(&mut comp, &mut budget).unwrap();
        let cfg_comp = TranslateConfig {
            compute_local_size: [8, 4, 2],
            ..TranslateConfig::default()
        };
        let spv_comp = emit_spirv_with_config(&comp, &DeviceCaps::default(), &cfg_comp).unwrap();
        validate_spirv_structure(&spv_comp).unwrap();
        assert!(spv_insts(&spv_comp).iter().any(|&(op, w)| {
            op == OP_EXECUTION_MODE && w.get(1..5) == Some(&[EXEC_MODE_LOCAL_SIZE, 8, 4, 2])
        }));

        // 2) demote_to_helper_invocation + dual_source_blend on Fragment
        let mut frag = IrProgram::new(ShaderStage::Fragment);
        let fb = frag.new_block();
        let b_disc = frag.new_block();
        let b_out = frag.new_block();
        let cond = frag.emit(fb, Some(IrType::U1), Inst::ConstBool(false));
        frag.emit(
            fb,
            None,
            Inst::CondBranch {
                cond,
                true_block: b_disc,
                false_block: b_out,
                merge_block: b_out,
            },
        );
        frag.emit(b_disc, None, Inst::Discard);
        frag.emit(b_disc, None, Inst::Branch(b_out));
        let one = frag.emit(b_out, Some(IrType::F32), Inst::ConstF32(1.0f32.to_bits()));
        frag.emit(
            b_out,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 0),
                value: one,
            },
        );
        frag.emit(
            b_out,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(1, 0),
                value: one,
            },
        );
        frag.emit(b_out, None, Inst::Return);
        let mut b2 = IrPassBudget::new(1024);
        collect_resources(&mut frag, &mut b2).unwrap();
        let cfg_frag = TranslateConfig {
            demote_to_helper_invocation: true,
            dual_source_blend: true,
            ..TranslateConfig::default()
        };
        assert!(matches!(
            emit_spirv_with_config(&frag, &DeviceCaps::default(), &cfg_frag),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        let demote_caps = DeviceCaps {
            supports_demote_to_helper_invocation: true,
            supports_dual_src_blend: true,
            ..DeviceCaps::default()
        };
        let spv_frag = emit_spirv_with_config(&frag, &demote_caps, &cfg_frag).unwrap();
        validate_spirv_structure(&spv_frag).unwrap();
        assert!(
            spv_insts(&spv_frag)
                .iter()
                .any(|&(op, _)| op == OP_DEMOTE_TO_HELPER_INVOCATION)
        );
        assert!(
            spv_insts(&spv_frag)
                .iter()
                .any(|&(op, w)| op == OP_DECORATE && w.get(1) == Some(&DEC_INDEX))
        );

        // 3) Vertex integer input + Integer/Buffer sampled texture metadata
        let mut vs = IrProgram::new(ShaderStage::Vertex);
        let vb = vs.new_block();
        let in0 = vs.emit(
            vb,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Generic(0, 0),
            },
        );
        vs.emit(
            vb,
            None,
            Inst::StoreAttr {
                attr: AttrId::Position(0),
                value: in0,
            },
        );
        vs.emit(vb, None, Inst::Return);
        let mut b3 = IrPassBudget::new(1024);
        collect_resources(&mut vs, &mut b3).unwrap();
        let mut cfg_vs = TranslateConfig::default();
        cfg_vs.vertex_input_types[0] = VertexInputType::Uint;
        let spv_vs = emit_spirv_with_config(&vs, &DeviceCaps::default(), &cfg_vs).unwrap();
        validate_spirv_structure(&spv_vs).unwrap();
    }

    #[test]
    fn emit_spirv_load_attr_indexed_supports_32_slots_and_sph_interp() {
        use crate::frontend::maxwell::pack_bundles;
        use crate::header::MaxwellHeader;
        use crate::translate_maxwell_to_spirv;

        let hdr_bytes = MaxwellHeader::synthetic_fragment(
            &[
                (20, [PixelImap::Constant; 4]),
                (21, [PixelImap::ScreenLinear; 4]),
                (31, [PixelImap::Perspective; 4]),
            ],
            0xF,
            false,
        );
        let pt = 7u64 << 16;
        let mov_r4 = (0x0100u64 << 48) | (0x1C0u64 << 20) | pt | (0x0Fu64 << 12) | 4;
        let ipa_idx = (0xE000u64 << 48) | (1u64 << 38) | (32u64 << 30) | pt | (4u64 << 8);
        let exit = (0xE300u64 << 48) | pt | 0x0F;
        let mut stream = hdr_bytes.to_vec();
        stream.extend_from_slice(&pack_bundles(&[mov_r4, ipa_idx, exit]));

        let res = translate_maxwell_to_spirv(&stream, &TranslateConfig::default()).unwrap();
        validate_spirv_structure(&res.spirv).unwrap();
        // All 32 generic attribute slots (0..32) are declared as inputs.
        assert_eq!(
            res.resources.input_generic_imap.get(&20),
            Some(&PixelImap::Constant)
        );
        assert_eq!(
            res.resources.input_generic_imap.get(&21),
            Some(&PixelImap::ScreenLinear)
        );
        let insts = spv_insts(&res.spirv);
        let loc_20 = insts
            .iter()
            .find_map(|&(op, w)| {
                (op == OP_DECORATE && w.get(1) == Some(&DEC_LOCATION) && w.get(2) == Some(&20))
                    .then(|| w[0])
            })
            .expect("Location 20 must be declared");
        let loc_21 = insts
            .iter()
            .find_map(|&(op, w)| {
                (op == OP_DECORATE && w.get(1) == Some(&DEC_LOCATION) && w.get(2) == Some(&21))
                    .then(|| w[0])
            })
            .expect("Location 21 must be declared");
        let loc_31 = insts
            .iter()
            .find_map(|&(op, w)| {
                (op == OP_DECORATE && w.get(1) == Some(&DEC_LOCATION) && w.get(2) == Some(&31))
                    .then(|| w[0])
            })
            .expect("Location 31 must be declared");
        assert_ne!(loc_31, 0);
        assert!(
            insts
                .iter()
                .any(|&(op, w)| op == OP_DECORATE && w == [loc_20, DEC_FLAT])
        );
        assert!(
            insts
                .iter()
                .any(|&(op, w)| op == OP_DECORATE && w == [loc_21, DEC_NO_PERSPECTIVE])
        );
    }

    #[test]
    fn emit_spirv_load_attr_indexed_only_declares_active_sph_slots() {
        use crate::frontend::maxwell::pack_bundles;
        use crate::header::MaxwellHeader;
        use crate::ir::AttrId;
        use crate::translate_maxwell_to_spirv;

        let hdr_bytes = MaxwellHeader::synthetic_fragment(
            &[
                (0, [PixelImap::Perspective; 4]),
                (3, [PixelImap::Constant; 4]),
            ],
            0xF,
            false,
        );
        let pt = 7u64 << 16;
        let mov_r4 = (0x0100u64 << 48) | (0x1C0u64 << 20) | pt | (0x0Fu64 << 12) | 4;
        let ipa_idx = (0xE000u64 << 48) | (1u64 << 38) | (32u64 << 30) | pt | (4u64 << 8);
        let exit = (0xE300u64 << 48) | pt | 0x0F;
        let mut stream = hdr_bytes.to_vec();
        stream.extend_from_slice(&pack_bundles(&[mov_r4, ipa_idx, exit]));

        let res = translate_maxwell_to_spirv(&stream, &TranslateConfig::default()).unwrap();
        validate_spirv_structure(&res.spirv).unwrap();

        let generic_inputs: Vec<(u8, u8)> = res
            .resources
            .input_attrs
            .iter()
            .filter_map(|a| match *a {
                AttrId::Generic(slot, comp) => Some((slot, comp)),
                _ => None,
            })
            .collect();
        assert_eq!(
            generic_inputs,
            vec![
                (0, 0),
                (0, 1),
                (0, 2),
                (0, 3),
                (3, 0),
                (3, 1),
                (3, 2),
                (3, 3),
            ]
        );

        let insts = spv_insts(&res.spirv);
        let mut declared_locs: Vec<u32> = insts
            .iter()
            .filter(|&&(op, w)| op == OP_DECORATE && w.get(1) == Some(&DEC_LOCATION))
            .map(|&(_, w)| w[2])
            .collect();
        declared_locs.sort_unstable();
        assert_eq!(declared_locs, vec![0, 0, 3]);
        // Inactive slots fall back to 0.0_f32 via OpSelect over active slots.
        assert!(
            insts
                .iter()
                .any(|&(op, w)| op == OP_CONSTANT && w.get(2) == Some(&0))
        );
        assert!(insts.iter().any(|&(op, _)| op == OP_SELECT));

        // Zero active generic slots in SPH -> zero generic input declarations, yields 0.0_f32.
        let empty_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
        let mut empty_stream = empty_hdr.to_vec();
        empty_stream.extend_from_slice(&pack_bundles(&[mov_r4, ipa_idx, exit]));
        let empty_res =
            translate_maxwell_to_spirv(&empty_stream, &TranslateConfig::default()).unwrap();
        validate_spirv_structure(&empty_res.spirv).unwrap();
        assert!(
            !empty_res
                .resources
                .input_attrs
                .iter()
                .any(|a| matches!(a, AttrId::Generic(_, _)))
        );
        let empty_insts = spv_insts(&empty_res.spirv);
        let empty_generic_locs: Vec<u32> = empty_insts
            .iter()
            .filter(|&&(op, w)| op == OP_DECORATE && w.get(1) == Some(&DEC_LOCATION))
            .map(|&(_, w)| w[2])
            .collect();
        assert_eq!(empty_generic_locs, vec![0]);
        assert!(
            empty_insts
                .iter()
                .any(|&(op, w)| op == OP_CONSTANT && w.get(2) == Some(&0))
        );
    }

    #[test]
    fn hw_fp32_denorm_flush_emits_execution_mode_and_elides_sw_ftz() {
        use crate::backend::spirv::ops::{CAP_DENORM_FLUSH_TO_ZERO, OP_CAPABILITY};
        use crate::frontend::maxwell::pack_bundles;
        use crate::header::MaxwellHeader;
        use crate::translate_maxwell_to_spirv;

        const PT: u64 = 7 << 16;
        const EXIT: u64 = (0xE300u64 << 48) | PT | 0x0F;
        // FADD.FTZ R0, R1, R2 (bit 44 = FTZ)
        let fadd_ftz = (0x5C58u64 << 48) | (1u64 << 44) | (2u64 << 20) | PT | (1u64 << 8);
        // FADD R0, R1, R2 (non-FTZ)
        let fadd_preserve = (0x5C58u64 << 48) | (2u64 << 20) | PT | (1u64 << 8);

        let hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
        let mut pure_ftz_stream = hdr.to_vec();
        pure_ftz_stream.extend_from_slice(&pack_bundles(&[fadd_ftz, EXIT]));
        let mut mixed_stream = hdr.to_vec();
        mixed_stream.extend_from_slice(&pack_bundles(&[fadd_ftz, fadd_preserve, EXIT]));

        let hw_cfg = TranslateConfig {
            device_caps: DeviceCaps {
                supports_fp32_denorm_flush: true,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };
        let sw_cfg = TranslateConfig::default();

        // Pure-FTZ shader with hardware FTZ support emits DenormFlushToZero 32 and drops SW FTZ.
        let hw_res = translate_maxwell_to_spirv(&pure_ftz_stream, &hw_cfg).unwrap();
        validate_spirv_structure(&hw_res.spirv).unwrap();
        let hw_insts = spv_insts(&hw_res.spirv);
        assert!(hw_insts.iter().any(|&(op, w)| {
            op == OP_CAPABILITY && w.first() == Some(&CAP_DENORM_FLUSH_TO_ZERO)
        }));
        assert!(hw_insts.iter().any(|&(op, w)| {
            op == OP_EXECUTION_MODE
                && w.get(1) == Some(&EXEC_MODE_DENORM_FLUSH_TO_ZERO)
                && w.get(2) == Some(&32)
        }));
        assert!(
            !hw_insts
                .iter()
                .any(|&(op, w)| op == OP_CONSTANT && w.get(2) == Some(&0x0080_0000))
        );

        // Default caps (no HW FTZ) keeps software FTZ without DenormFlushToZero execution mode.
        let sw_res = translate_maxwell_to_spirv(&pure_ftz_stream, &sw_cfg).unwrap();
        validate_spirv_structure(&sw_res.spirv).unwrap();
        let sw_insts = spv_insts(&sw_res.spirv);
        assert!(
            !sw_insts.iter().any(|&(op, w)| op == OP_EXECUTION_MODE
                && w.get(1) == Some(&EXEC_MODE_DENORM_FLUSH_TO_ZERO))
        );
        assert!(
            sw_insts
                .iter()
                .any(|&(op, w)| op == OP_CONSTANT && w.get(2) == Some(&0x0080_0000))
        );

        // Mixed FTZ + non-FTZ shader falls back to per-instruction software FTZ even on HW FTZ GPU.
        let mixed_res = translate_maxwell_to_spirv(&mixed_stream, &hw_cfg).unwrap();
        validate_spirv_structure(&mixed_res.spirv).unwrap();
        let mixed_insts = spv_insts(&mixed_res.spirv);
        assert!(
            !mixed_insts.iter().any(|&(op, w)| op == OP_EXECUTION_MODE
                && w.get(1) == Some(&EXEC_MODE_DENORM_FLUSH_TO_ZERO))
        );
        assert!(
            mixed_insts
                .iter()
                .any(|&(op, w)| op == OP_CONSTANT && w.get(2) == Some(&0x0080_0000))
        );
        assert_ne!(hw_res.cache_key, sw_res.cache_key);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one transform feedback program checked end to end"
    )]
    fn xfb_split_generic_outputs_emit_valid_spirv_and_distinct_cache_keys() {
        use std::sync::Arc;

        use crate::backend::spirv::ops::{
            CAP_TRANSFORM_FEEDBACK, DEC_COMPONENT, DEC_LOCATION, DEC_OFFSET, DEC_XFB_BUFFER,
            DEC_XFB_STRIDE, EXEC_MODE_XFB, OP_CAPABILITY, OP_DECORATE, OP_EXECUTION_MODE,
        };
        use crate::backend::spirv::validate::validate_spirv_structure;
        use crate::contract::{DeviceCaps, ShaderStage, TranslateConfig, XfbConfig, XfbVarying};
        use crate::ir::{AttrId, Inst, IrPassBudget, IrProgram, IrType, collect_resources};

        // Vertex shader writing Generic(0).xyz, Generic(1).x, Generic(2).x (skinning XFB pattern, no Position).
        let mut prog = IrProgram::new(ShaderStage::Vertex);
        let blk = prog.new_block();
        let v_x = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(1.0_f32.to_bits()));
        let v_y = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(2.0_f32.to_bits()));
        let v_z = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(3.0_f32.to_bits()));
        let v_n = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(4.0_f32.to_bits()));
        let v_t = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(5.0_f32.to_bits()));
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::Generic(0, 0),
                value: v_x,
            },
        );
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::Generic(0, 1),
                value: v_y,
            },
        );
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::Generic(0, 2),
                value: v_z,
            },
        );
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::Generic(1, 0),
                value: v_n,
            },
        );
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::Generic(2, 0),
                value: v_t,
            },
        );
        let _ = prog.emit(blk, None, Inst::Return);
        collect_resources(&mut prog, &mut IrPassBudget::new(64)).unwrap();

        let xfb = Arc::new(XfbConfig {
            varyings: vec![
                (
                    32,
                    XfbVarying {
                        buffer: 0,
                        stream: 0,
                        components: 3,
                        offset: 0,
                        stride: 20,
                    },
                ),
                (
                    36,
                    XfbVarying {
                        buffer: 0,
                        stream: 0,
                        components: 1,
                        offset: 12,
                        stride: 20,
                    },
                ),
                (
                    40,
                    XfbVarying {
                        buffer: 0,
                        stream: 0,
                        components: 1,
                        offset: 16,
                        stride: 20,
                    },
                ),
            ],
        });

        // Must fail closed when supports_transform_feedback == false.
        let no_cap_cfg = TranslateConfig {
            xfb: Some(Arc::clone(&xfb)),
            ..TranslateConfig::default()
        };
        assert!(emit_spirv_with_config(&prog, &DeviceCaps::default(), &no_cap_cfg).is_err());

        // Succeeds with supports_transform_feedback == true and emits exact Xfb decorations.
        let caps = DeviceCaps {
            supports_transform_feedback: true,
            ..DeviceCaps::default()
        };
        let cfg = TranslateConfig {
            device_caps: caps,
            xfb: Some(Arc::clone(&xfb)),
            ..TranslateConfig::default()
        };
        let spv = emit_spirv_with_config(&prog, &caps, &cfg).unwrap();
        validate_spirv_structure(&spv).unwrap();
        let insts = spv_insts(&spv);
        assert!(
            insts
                .iter()
                .any(|&(op, w)| op == OP_CAPABILITY && w.first() == Some(&CAP_TRANSFORM_FEEDBACK))
        );
        assert!(
            insts
                .iter()
                .any(|&(op, w)| op == OP_EXECUTION_MODE && w.get(1) == Some(&EXEC_MODE_XFB))
        );
        let xfb_offsets: Vec<u32> = insts
            .iter()
            .filter_map(|&(op, w)| {
                if op == OP_DECORATE && w.get(1) == Some(&DEC_OFFSET) {
                    w.get(2).copied()
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(xfb_offsets, vec![0, 12, 16]);
        assert_eq!(
            insts
                .iter()
                .filter(|&&(op, w)| op == OP_DECORATE && w.get(1) == Some(&DEC_XFB_BUFFER))
                .count(),
            3
        );
        assert_eq!(
            insts
                .iter()
                .filter(|&&(op, w)| op == OP_DECORATE
                    && w.get(1) == Some(&DEC_XFB_STRIDE)
                    && w.get(2) == Some(&20))
                .count(),
            3
        );
        // Uncaptured trailing components of Location 0 (.w -> Component 3), Location 1 (.yzw -> Component 1),
        // Location 2 (.yzw -> Component 1) must be decorated with Component.
        assert!(insts.iter().any(|&(op, w)| {
            op == OP_DECORATE && w.get(1) == Some(&DEC_COMPONENT) && w.get(2) == Some(&3)
        }));
        assert!(insts.iter().any(|&(op, w)| {
            op == OP_DECORATE && w.get(1) == Some(&DEC_LOCATION) && w.get(2) == Some(&2)
        }));

        // Cache key differs between XFB-enabled and non-XFB configs.
        let key_plain = crate::contract::ShaderCacheKey::compute_for_config(
            &[1, 2, 3, 4],
            ShaderStage::Vertex,
            &[0; 80],
            &TranslateConfig {
                device_caps: caps,
                ..TranslateConfig::default()
            },
        );
        let key_xfb = crate::contract::ShaderCacheKey::compute_for_config(
            &[1, 2, 3, 4],
            ShaderStage::Vertex,
            &[0; 80],
            &cfg,
        );
        assert_ne!(key_plain, key_xfb);
    }
}
