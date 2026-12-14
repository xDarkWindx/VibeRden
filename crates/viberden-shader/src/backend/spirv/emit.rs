//! Pure Rust SPIR-V 1.3 binary emitter (`Vec<u32>`).

use std::collections::BTreeMap;

use crate::backend::spirv::validate::{SPIRV_MAGIC, SPIRV_VERSION_1_3};
use crate::contract::{
    AlphaTestFunc, ColorOutputType, DeviceCaps, MAX_COLOR_OUTPUT_TARGETS, ShaderError, ShaderStage,
    TranslateConfig, cbuf_descriptor_binding,
};
use crate::header::PixelImap;
use crate::ir::{AttrId, BlockId, CmpOp, Inst, IrProgram, IrType, LocalId, SysVal, ValueId};

// SPIR-V 1.3 opcodes.
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE: u16 = 100;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_BITCAST: u16 = 124;
const OP_FNEGATE: u16 = 127;
const OP_IADD: u16 = 128;
const OP_FADD: u16 = 129;
const OP_ISUB: u16 = 130;
const OP_FSUB: u16 = 131;
const OP_IMUL: u16 = 132;
const OP_FMUL: u16 = 133;
const OP_FDIV: u16 = 136;
const OP_UMUL_EXTENDED: u16 = 151;
const OP_SMUL_EXTENDED: u16 = 152;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_IEQUAL: u16 = 170;
const OP_INOT_EQUAL: u16 = 171;
const OP_UGREATER_THAN: u16 = 172;
const OP_SGREATER_THAN: u16 = 173;
const OP_UGREATER_THAN_EQUAL: u16 = 174;
const OP_SGREATER_THAN_EQUAL: u16 = 175;
const OP_ULESS_THAN: u16 = 176;
const OP_SLESS_THAN: u16 = 177;
const OP_ULESS_THAN_EQUAL: u16 = 178;
const OP_SLESS_THAN_EQUAL: u16 = 179;
const OP_FORD_EQUAL: u16 = 180;
const OP_FUNORD_EQUAL: u16 = 181;
const OP_FORD_NOT_EQUAL: u16 = 182;
const OP_FUNORD_NOT_EQUAL: u16 = 183;
const OP_FORD_LESS_THAN: u16 = 184;
const OP_FUNORD_LESS_THAN: u16 = 185;
const OP_FORD_GREATER_THAN: u16 = 186;
const OP_FUNORD_GREATER_THAN: u16 = 187;
const OP_FORD_LESS_THAN_EQUAL: u16 = 188;
const OP_FUNORD_LESS_THAN_EQUAL: u16 = 189;
const OP_FORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_FUNORD_GREATER_THAN_EQUAL: u16 = 191;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
const OP_BITFIELD_INSERT: u16 = 201;
const OP_BITFIELD_S_EXTRACT: u16 = 202;
const OP_BITFIELD_U_EXTRACT: u16 = 203;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_KILL: u16 = 252;
const OP_RETURN: u16 = 253;

// Storage classes, capabilities, decorations, and GLSL.std.450 opcodes.
const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_INPUT: u32 = 1;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_OUTPUT: u32 = 3;
const STORAGE_FUNCTION: u32 = 7;
const CAP_SHADER: u32 = 1;
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILT_IN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const DEC_NO_CONTRACTION: u32 = 42;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_POINT_SIZE: u32 = 1;
const BUILTIN_FRAG_COORD: u32 = 15;
const BUILTIN_POINT_COORD: u32 = 16;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
const BUILTIN_VERTEX_INDEX: u32 = 42;
const BUILTIN_INSTANCE_INDEX: u32 = 43;
const IMAGE_OPERAND_LOD: u32 = 2;
const IMAGE_OPERAND_GRAD: u32 = 4;
const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_TRUNC: u32 = 3;
const GLSL_FABS: u32 = 4;
const GLSL_SABS: u32 = 5;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
const GLSL_FMAX: u32 = 40;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_FMA: u32 = 50;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_FIND_SMSB: u32 = 74;
const GLSL_FIND_UMSB: u32 = 75;

fn push_op(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = u32::try_from(operands.len().saturating_add(1)).unwrap_or(u32::MAX);
    out.push((word_count << 16).wrapping_add(u32::from(opcode)));
    out.extend_from_slice(operands);
}

fn encode_literal_string(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let total = bytes.len().saturating_add(1);
    let words = total.div_ceil(4);
    let mut out = Vec::with_capacity(words);
    for w in 0..words {
        let base = w.saturating_mul(4);
        let b0 = bytes.get(base).copied().unwrap_or(0);
        let b1 = bytes.get(base.saturating_add(1)).copied().unwrap_or(0);
        let b2 = bytes.get(base.saturating_add(2)).copied().unwrap_or(0);
        let b3 = bytes.get(base.saturating_add(3)).copied().unwrap_or(0);
        out.push(u32::from_le_bytes([b0, b1, b2, b3]));
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum VarKey {
    InputPosition,
    OutputPosition,
    OutputPointSize,
    InputPointCoord,
    InputGeneric(u8),
    OutputGeneric(u8),
    OutputColor(u8),
    OutputFragDepth,
    OutputSampleMask,
    InputVertexIndex,
    InputInstanceIndex,
    InputSubgroupLocalInvocationId,
    InputLocalInvocationId,
    InputWorkgroupId,
}

struct SpirvBuilder<'a> {
    stage: ShaderStage,
    input_generic_imap: &'a BTreeMap<u8, PixelImap>,
    config: &'a TranslateConfig,
    next_id: u32,
    annotations: Vec<u32>,
    types_consts_vars: Vec<u32>,
    body: Vec<u32>,
    ty_void: u32,
    ty_fn: u32,
    ty_bool: u32,
    ty_u32: u32,
    ty_f32: u32,
    ty_vec4_f32: u32,
    ty_vec4_u32: u32,
    ty_ptr_in_vec4: u32,
    ty_ptr_out_vec4: u32,
    ty_ptr_in_f32: u32,
    ty_ptr_out_f32: u32,
    ty_ptr_uniform_u32: u32,
    ty_i32: Option<u32>,
    ty_vec4_i32: Option<u32>,
    ty_ptr_out_vec4_u32: Option<u32>,
    ty_ptr_out_u32: Option<u32>,
    ty_ptr_out_vec4_i32: Option<u32>,
    ty_ptr_out_i32: Option<u32>,
    ty_ptr_fn_u32: Option<u32>,
    ty_ptr_fn_bool: Option<u32>,
    ty_ptr_fn_f32: Option<u32>,
    ty_struct_u32_pair: Option<u32>,
    ty_vec2_f32: Option<u32>,
    ty_ptr_in_vec2_f32: Option<u32>,
    ty_vec2_u32: Option<u32>,
    ty_vec3_u32: Option<u32>,
    ty_ptr_in_u32: Option<u32>,
    ty_ptr_in_vec3_u32: Option<u32>,
    ty_image_2d: Option<u32>,
    ty_sampled_image_2d: Option<u32>,
    ty_ptr_uc_sampled_image_2d: Option<u32>,
    glsl_ext_id: u32,
    needs_group_non_uniform: bool,
    needs_image_query: bool,
    const_true: Option<u32>,
    const_false: Option<u32>,
    consts_u32: BTreeMap<u32, u32>,
    consts_f32: BTreeMap<u32, u32>,
    io_vars: BTreeMap<VarKey, u32>,
    interface_order: Vec<u32>,
    cbuf_vars: BTreeMap<u32, (u32, u32)>,
    tex2d_vars: BTreeMap<(Option<u32>, u32), u32>,
}

impl<'a> SpirvBuilder<'a> {
    fn new(
        stage: ShaderStage,
        input_generic_imap: &'a BTreeMap<u8, PixelImap>,
        config: &'a TranslateConfig,
    ) -> Self {
        let mut b = Self {
            stage,
            input_generic_imap,
            config,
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
            ty_i32: None,
            ty_vec4_i32: None,
            ty_ptr_out_vec4_u32: None,
            ty_ptr_out_u32: None,
            ty_ptr_out_vec4_i32: None,
            ty_ptr_out_i32: None,
            ty_ptr_fn_u32: None,
            ty_ptr_fn_bool: None,
            ty_ptr_fn_f32: None,
            ty_struct_u32_pair: None,
            ty_vec2_f32: None,
            ty_ptr_in_vec2_f32: None,
            ty_vec2_u32: None,
            ty_vec3_u32: None,
            ty_ptr_in_u32: None,
            ty_ptr_in_vec3_u32: None,
            ty_image_2d: None,
            ty_sampled_image_2d: None,
            ty_ptr_uc_sampled_image_2d: None,
            glsl_ext_id: 0,
            needs_group_non_uniform: false,
            needs_image_query: false,
            const_true: None,
            const_false: None,
            consts_u32: BTreeMap::new(),
            consts_f32: BTreeMap::new(),
            io_vars: BTreeMap::new(),
            interface_order: Vec::new(),
            cbuf_vars: BTreeMap::new(),
            tex2d_vars: BTreeMap::new(),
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
        b
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn type_id(&self, ty: IrType) -> u32 {
        match ty {
            IrType::U1 => self.ty_bool,
            IrType::U32 | IrType::U64 => self.ty_u32,
            IrType::F32 => self.ty_f32,
            IrType::Vec4F32 => self.ty_vec4_f32,
        }
    }

    fn const_bool(&mut self, val: bool) -> u32 {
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

    fn const_u32(&mut self, val: u32) -> u32 {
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

    fn const_f32(&mut self, bits: u32) -> u32 {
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

    fn ty_struct_u32_pair(&mut self) -> u32 {
        if let Some(id) = self.ty_struct_u32_pair {
            return id;
        }
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_STRUCT,
            &[id, self.ty_u32, self.ty_u32],
        );
        self.ty_struct_u32_pair = Some(id);
        id
    }

    fn ty_vec2_f32(&mut self) -> u32 {
        if let Some(id) = self.ty_vec2_f32 {
            return id;
        }
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_VECTOR,
            &[id, self.ty_f32, 2],
        );
        self.ty_vec2_f32 = Some(id);
        id
    }

    fn ty_ptr_in_vec2_f32(&mut self) -> u32 {
        if let Some(id) = self.ty_ptr_in_vec2_f32 {
            return id;
        }
        let vec2 = self.ty_vec2_f32();
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_POINTER,
            &[id, STORAGE_INPUT, vec2],
        );
        self.ty_ptr_in_vec2_f32 = Some(id);
        id
    }

    fn ty_vec2_u32(&mut self) -> u32 {
        if let Some(id) = self.ty_vec2_u32 {
            return id;
        }
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_VECTOR,
            &[id, self.ty_u32, 2],
        );
        self.ty_vec2_u32 = Some(id);
        id
    }

    fn ty_vec3_u32(&mut self) -> u32 {
        if let Some(id) = self.ty_vec3_u32 {
            return id;
        }
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_VECTOR,
            &[id, self.ty_u32, 3],
        );
        self.ty_vec3_u32 = Some(id);
        id
    }

    fn ty_ptr_in_u32(&mut self) -> u32 {
        if let Some(id) = self.ty_ptr_in_u32 {
            return id;
        }
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_POINTER,
            &[id, STORAGE_INPUT, self.ty_u32],
        );
        self.ty_ptr_in_u32 = Some(id);
        id
    }

    fn ty_ptr_in_vec3_u32(&mut self) -> u32 {
        if let Some(id) = self.ty_ptr_in_vec3_u32 {
            return id;
        }
        let vec3 = self.ty_vec3_u32();
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_POINTER,
            &[id, STORAGE_INPUT, vec3],
        );
        self.ty_ptr_in_vec3_u32 = Some(id);
        id
    }

    fn ty_image_2d(&mut self) -> u32 {
        if let Some(id) = self.ty_image_2d {
            return id;
        }
        let id = self.alloc_id();
        // OpTypeImage: SampledType=f32, Dim=2D(1), Depth=0, Arrayed=0, MS=0, Sampled=1, Format=Unknown(0)
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_IMAGE,
            &[id, self.ty_f32, 1, 0, 0, 0, 1, 0],
        );
        self.ty_image_2d = Some(id);
        id
    }

    fn ty_sampled_image_2d(&mut self) -> u32 {
        if let Some(id) = self.ty_sampled_image_2d {
            return id;
        }
        let img = self.ty_image_2d();
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_SAMPLED_IMAGE,
            &[id, img],
        );
        self.ty_sampled_image_2d = Some(id);
        id
    }

    fn ty_ptr_uc_sampled_image_2d(&mut self) -> u32 {
        if let Some(id) = self.ty_ptr_uc_sampled_image_2d {
            return id;
        }
        let si = self.ty_sampled_image_2d();
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_POINTER,
            &[id, STORAGE_UNIFORM_CONSTANT, si],
        );
        self.ty_ptr_uc_sampled_image_2d = Some(id);
        id
    }

    fn ty_i32(&mut self) -> u32 {
        if let Some(id) = self.ty_i32 {
            return id;
        }
        let id = self.alloc_id();
        push_op(&mut self.types_consts_vars, OP_TYPE_INT, &[id, 32, 1]);
        self.ty_i32 = Some(id);
        id
    }

    fn ty_vec4_i32(&mut self) -> u32 {
        if let Some(id) = self.ty_vec4_i32 {
            return id;
        }
        let i32_ty = self.ty_i32();
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_VECTOR,
            &[id, i32_ty, 4],
        );
        self.ty_vec4_i32 = Some(id);
        id
    }

    fn ty_ptr_out_vec4_u32(&mut self) -> u32 {
        if let Some(id) = self.ty_ptr_out_vec4_u32 {
            return id;
        }
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_POINTER,
            &[id, STORAGE_OUTPUT, self.ty_vec4_u32],
        );
        self.ty_ptr_out_vec4_u32 = Some(id);
        id
    }

    fn ty_ptr_out_u32(&mut self) -> u32 {
        if let Some(id) = self.ty_ptr_out_u32 {
            return id;
        }
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_POINTER,
            &[id, STORAGE_OUTPUT, self.ty_u32],
        );
        self.ty_ptr_out_u32 = Some(id);
        id
    }

    fn ty_ptr_out_vec4_i32(&mut self) -> u32 {
        if let Some(id) = self.ty_ptr_out_vec4_i32 {
            return id;
        }
        let vec4_i32 = self.ty_vec4_i32();
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_POINTER,
            &[id, STORAGE_OUTPUT, vec4_i32],
        );
        self.ty_ptr_out_vec4_i32 = Some(id);
        id
    }

    fn ty_ptr_out_i32(&mut self) -> u32 {
        if let Some(id) = self.ty_ptr_out_i32 {
            return id;
        }
        let i32_ty = self.ty_i32();
        let id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_POINTER,
            &[id, STORAGE_OUTPUT, i32_ty],
        );
        self.ty_ptr_out_i32 = Some(id);
        id
    }

    fn ty_ptr_fn(&mut self, ty: IrType) -> Result<u32, ShaderError> {
        let (slot, pointee) = match ty {
            IrType::U32 => (&mut self.ty_ptr_fn_u32, self.ty_u32),
            IrType::U1 => (&mut self.ty_ptr_fn_bool, self.ty_bool),
            IrType::F32 => (&mut self.ty_ptr_fn_f32, self.ty_f32),
            IrType::U64 | IrType::Vec4F32 => {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "unsupported function local variable type",
                });
            }
        };
        if let Some(id) = *slot {
            return Ok(id);
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_POINTER,
            &[id, STORAGE_FUNCTION, pointee],
        );
        *slot = Some(id);
        Ok(id)
    }

    fn color_output_type(&self, rt: u8) -> Result<ColorOutputType, ShaderError> {
        self.config
            .color_output_types
            .get(usize::from(rt))
            .copied()
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "color output target index out of range",
            })
    }

    fn emit_builtin_var(&mut self, id: u32, builtin: u32, ptr_ty: u32, storage: u32, flat: bool) {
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

    fn declare_sample_mask_var(&mut self, id: u32) {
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

    fn declare_io_var(&mut self, key: VarKey) -> Result<u32, ShaderError> {
        if let Some(&id) = self.io_vars.get(&key) {
            return Ok(id);
        }
        let id = self.alloc_id();
        match key {
            VarKey::InputPosition => {
                self.emit_builtin_var(
                    id,
                    BUILTIN_FRAG_COORD,
                    self.ty_ptr_in_vec4,
                    STORAGE_INPUT,
                    false,
                );
            }
            VarKey::OutputPosition => {
                self.emit_builtin_var(
                    id,
                    BUILTIN_POSITION,
                    self.ty_ptr_out_vec4,
                    STORAGE_OUTPUT,
                    false,
                );
            }
            VarKey::OutputPointSize => {
                self.emit_builtin_var(
                    id,
                    BUILTIN_POINT_SIZE,
                    self.ty_ptr_out_f32,
                    STORAGE_OUTPUT,
                    false,
                );
            }
            VarKey::InputPointCoord => {
                let ptr_ty = self.ty_ptr_in_vec2_f32();
                self.emit_builtin_var(id, BUILTIN_POINT_COORD, ptr_ty, STORAGE_INPUT, false);
            }
            VarKey::InputGeneric(loc) => {
                push_op(
                    &mut self.annotations,
                    OP_DECORATE,
                    &[id, DEC_LOCATION, u32::from(loc)],
                );
                if self.stage == ShaderStage::Fragment {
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
                push_op(
                    &mut self.types_consts_vars,
                    OP_VARIABLE,
                    &[self.ty_ptr_in_vec4, id, STORAGE_INPUT],
                );
            }
            VarKey::OutputGeneric(loc) => {
                push_op(
                    &mut self.annotations,
                    OP_DECORATE,
                    &[id, DEC_LOCATION, u32::from(loc)],
                );
                push_op(
                    &mut self.types_consts_vars,
                    OP_VARIABLE,
                    &[self.ty_ptr_out_vec4, id, STORAGE_OUTPUT],
                );
            }
            VarKey::OutputColor(rt) => {
                let ptr_ty = match self.color_output_type(rt)? {
                    ColorOutputType::Float => self.ty_ptr_out_vec4,
                    ColorOutputType::Uint => self.ty_ptr_out_vec4_u32(),
                    ColorOutputType::Sint => self.ty_ptr_out_vec4_i32(),
                };
                push_op(
                    &mut self.annotations,
                    OP_DECORATE,
                    &[id, DEC_LOCATION, u32::from(rt)],
                );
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
            | VarKey::InputSubgroupLocalInvocationId => {
                let builtin = match key {
                    VarKey::InputVertexIndex => BUILTIN_VERTEX_INDEX,
                    VarKey::InputInstanceIndex => BUILTIN_INSTANCE_INDEX,
                    _ => {
                        self.needs_group_non_uniform = true;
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
        }
        self.io_vars.insert(key, id);
        self.interface_order.push(id);
        Ok(id)
    }

    fn declare_tex2d(&mut self, binding: u32, cbuf_binding: Option<u32>, cbuf_byte_offset: u32) {
        if self
            .tex2d_vars
            .contains_key(&(cbuf_binding, cbuf_byte_offset))
        {
            return;
        }
        let ptr_ty = self.ty_ptr_uc_sampled_image_2d();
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
            .insert((cbuf_binding, cbuf_byte_offset), var_id);
    }

    fn lookup_tex2d_var(
        &self,
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
    ) -> Result<u32, ShaderError> {
        self.tex2d_vars
            .get(&(cbuf_binding, cbuf_byte_offset))
            .copied()
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "undeclared 2D texture binding (run collect_resources first)",
            })
    }

    fn declare_cbuf(&mut self, guest_slot: u32, descriptor_binding: u32, max_byte_offset: u32) {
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
            &[ptr_ty, STORAGE_UNIFORM, struct_ty],
        );
        push_op(
            &mut self.types_consts_vars,
            OP_VARIABLE,
            &[ptr_ty, var_id, STORAGE_UNIFORM],
        );
        self.cbuf_vars.insert(guest_slot, (var_id, vec4_count));
    }
}

fn input_var_key(stage: ShaderStage, attr: AttrId) -> Option<(VarKey, u32)> {
    match (stage, attr) {
        (ShaderStage::Fragment, AttrId::Position(c)) if c < 4 => {
            Some((VarKey::InputPosition, u32::from(c)))
        }
        (ShaderStage::Fragment, AttrId::PointCoord(c)) if c < 2 => {
            Some((VarKey::InputPointCoord, u32::from(c)))
        }
        (ShaderStage::Vertex | ShaderStage::Fragment, AttrId::Generic(loc, c)) if c < 4 => {
            Some((VarKey::InputGeneric(loc), u32::from(c)))
        }
        _ => None,
    }
}

fn output_var_key(stage: ShaderStage, attr: AttrId) -> Option<(VarKey, u32)> {
    match (stage, attr) {
        (ShaderStage::Vertex, AttrId::Position(c)) if c < 4 => {
            Some((VarKey::OutputPosition, u32::from(c)))
        }
        (ShaderStage::Vertex, AttrId::PointSize) => Some((VarKey::OutputPointSize, 0)),
        (ShaderStage::Vertex, AttrId::Generic(loc, c)) if c < 4 => {
            Some((VarKey::OutputGeneric(loc), u32::from(c)))
        }
        (ShaderStage::Fragment, AttrId::ColorTarget(rt, c)) if c < 4 => {
            Some((VarKey::OutputColor(rt), u32::from(c)))
        }
        (ShaderStage::Fragment, AttrId::FragDepth) => Some((VarKey::OutputFragDepth, 0)),
        (ShaderStage::Fragment, AttrId::SampleMask) => Some((VarKey::OutputSampleMask, 0)),
        _ => None,
    }
}

fn lookup_val(v: ValueId, map: &BTreeMap<ValueId, u32>) -> Result<u32, ShaderError> {
    map.get(&v).copied().ok_or(ShaderError::InvalidSpirv {
        word_offset: 0,
        reason: "SSA value used before definition",
    })
}

fn emit_binary(
    b: &mut SpirvBuilder<'_>,
    op: u16,
    ty: u32,
    lhs: ValueId,
    rhs: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let la = lookup_val(lhs, val_map)?;
    let lb = lookup_val(rhs, val_map)?;
    let res = b.alloc_id();
    push_op(&mut b.body, op, &[ty, res, la, lb]);
    Ok(res)
}

fn emit_unary(
    b: &mut SpirvBuilder<'_>,
    op: u16,
    ty: u32,
    src: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let ls = lookup_val(src, val_map)?;
    let res = b.alloc_id();
    push_op(&mut b.body, op, &[ty, res, ls]);
    Ok(res)
}

const fn cmp_f32_opcode(op: CmpOp, ordered: bool) -> u16 {
    match (op, ordered) {
        (CmpOp::Eq, true) => OP_FORD_EQUAL,
        (CmpOp::Eq, false) => OP_FUNORD_EQUAL,
        (CmpOp::Ne, true) => OP_FORD_NOT_EQUAL,
        (CmpOp::Ne, false) => OP_FUNORD_NOT_EQUAL,
        (CmpOp::Lt, true) => OP_FORD_LESS_THAN,
        (CmpOp::Lt, false) => OP_FUNORD_LESS_THAN,
        (CmpOp::Le, true) => OP_FORD_LESS_THAN_EQUAL,
        (CmpOp::Le, false) => OP_FUNORD_LESS_THAN_EQUAL,
        (CmpOp::Gt, true) => OP_FORD_GREATER_THAN,
        (CmpOp::Gt, false) => OP_FUNORD_GREATER_THAN,
        (CmpOp::Ge, true) => OP_FORD_GREATER_THAN_EQUAL,
        (CmpOp::Ge, false) => OP_FUNORD_GREATER_THAN_EQUAL,
    }
}

fn emit_glsl_unary(
    b: &mut SpirvBuilder,
    ext_op: u32,
    ty: u32,
    src: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let ls = lookup_val(src, val_map)?;
    let res = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[ty, res, b.glsl_ext_id, ext_op, ls],
    );
    Ok(res)
}

fn emit_glsl_binary(
    b: &mut SpirvBuilder,
    ext_op: u32,
    ty: u32,
    lhs: ValueId,
    rhs: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let la = lookup_val(lhs, val_map)?;
    let lb = lookup_val(rhs, val_map)?;
    let res = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[ty, res, b.glsl_ext_id, ext_op, la, lb],
    );
    Ok(res)
}

fn emit_mul_hi(
    b: &mut SpirvBuilder<'_>,
    spv_op: u16,
    a: ValueId,
    c: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let (la, lc) = (lookup_val(a, val_map)?, lookup_val(c, val_map)?);
    let pair_ty = b.ty_struct_u32_pair();
    let pair_id = b.alloc_id();
    push_op(&mut b.body, spv_op, &[pair_ty, pair_id, la, lc]);
    let hi_id = b.alloc_id();
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[b.ty_u32, hi_id, pair_id, 1],
    );
    Ok(hi_id)
}

fn emit_alu_inst(
    b: &mut SpirvBuilder<'_>,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<Option<u32>, ShaderError> {
    let res = match *inst {
        Inst::FAdd(a, c) => emit_binary(b, OP_FADD, b.ty_f32, a, c, val_map)?,
        Inst::FMul(a, c) => emit_binary(b, OP_FMUL, b.ty_f32, a, c, val_map)?,
        Inst::FDiv(a, c) => emit_binary(b, OP_FDIV, b.ty_f32, a, c, val_map)?,
        Inst::FFma(a, m, c) => {
            let (la, lm, lc) = (
                lookup_val(a, val_map)?,
                lookup_val(m, val_map)?,
                lookup_val(c, val_map)?,
            );
            let id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_EXT_INST,
                &[b.ty_f32, id, b.glsl_ext_id, GLSL_FMA, la, lm, lc],
            );
            id
        }
        Inst::FNeg(a) => emit_unary(b, OP_FNEGATE, b.ty_f32, a, val_map)?,
        Inst::FAbs(a) => emit_glsl_unary(b, GLSL_FABS, b.ty_f32, a, val_map)?,
        Inst::FSqrt(a) => emit_glsl_unary(b, GLSL_SQRT, b.ty_f32, a, val_map)?,
        Inst::FInvSqrt(a) => emit_glsl_unary(b, GLSL_INVERSE_SQRT, b.ty_f32, a, val_map)?,
        Inst::FSin(a) => emit_glsl_unary(b, GLSL_SIN, b.ty_f32, a, val_map)?,
        Inst::FCos(a) => emit_glsl_unary(b, GLSL_COS, b.ty_f32, a, val_map)?,
        Inst::FExp2(a) => emit_glsl_unary(b, GLSL_EXP2, b.ty_f32, a, val_map)?,
        Inst::FLog2(a) => emit_glsl_unary(b, GLSL_LOG2, b.ty_f32, a, val_map)?,
        Inst::FMin(a, c) => emit_glsl_binary(b, GLSL_FMIN, b.ty_f32, a, c, val_map)?,
        Inst::FMax(a, c) => emit_glsl_binary(b, GLSL_FMAX, b.ty_f32, a, c, val_map)?,
        Inst::FRoundEven(a) => emit_glsl_unary(b, GLSL_ROUND_EVEN, b.ty_f32, a, val_map)?,
        Inst::FFloor(a) => emit_glsl_unary(b, GLSL_FLOOR, b.ty_f32, a, val_map)?,
        Inst::FCeil(a) => emit_glsl_unary(b, GLSL_CEIL, b.ty_f32, a, val_map)?,
        Inst::FTrunc(a) => emit_glsl_unary(b, GLSL_TRUNC, b.ty_f32, a, val_map)?,
        Inst::IAdd(a, c) => emit_binary(b, OP_IADD, b.ty_u32, a, c, val_map)?,
        Inst::ISub(a, c) => emit_binary(b, OP_ISUB, b.ty_u32, a, c, val_map)?,
        Inst::IMul(a, c) => emit_binary(b, OP_IMUL, b.ty_u32, a, c, val_map)?,
        Inst::UMulHi(a, c) => emit_mul_hi(b, OP_UMUL_EXTENDED, a, c, val_map)?,
        Inst::SMulHi(a, c) => emit_mul_hi(b, OP_SMUL_EXTENDED, a, c, val_map)?,
        Inst::SMin(a, c) => emit_glsl_binary(b, GLSL_SMIN, b.ty_u32, a, c, val_map)?,
        Inst::SMax(a, c) => emit_glsl_binary(b, GLSL_SMAX, b.ty_u32, a, c, val_map)?,
        Inst::UMin(a, c) => emit_glsl_binary(b, GLSL_UMIN, b.ty_u32, a, c, val_map)?,
        Inst::UMax(a, c) => emit_glsl_binary(b, GLSL_UMAX, b.ty_u32, a, c, val_map)?,
        Inst::SAbs(a) => emit_glsl_unary(b, GLSL_SABS, b.ty_u32, a, val_map)?,
        Inst::Shl(a, c) => emit_binary(b, OP_SHIFT_LEFT_LOGICAL, b.ty_u32, a, c, val_map)?,
        Inst::ShrU(a, c) => emit_binary(b, OP_SHIFT_RIGHT_LOGICAL, b.ty_u32, a, c, val_map)?,
        Inst::ShrS(a, c) => emit_binary(b, OP_SHIFT_RIGHT_ARITHMETIC, b.ty_u32, a, c, val_map)?,
        Inst::BitFieldExtract {
            base,
            offset,
            count,
            signed,
        } => {
            let (lb, lo, lc) = (
                lookup_val(base, val_map)?,
                lookup_val(offset, val_map)?,
                lookup_val(count, val_map)?,
            );
            let id = b.alloc_id();
            let op = if signed {
                OP_BITFIELD_S_EXTRACT
            } else {
                OP_BITFIELD_U_EXTRACT
            };
            push_op(&mut b.body, op, &[b.ty_u32, id, lb, lo, lc]);
            id
        }
        Inst::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => {
            let (lb, li, lo, lc) = (
                lookup_val(base, val_map)?,
                lookup_val(insert, val_map)?,
                lookup_val(offset, val_map)?,
                lookup_val(count, val_map)?,
            );
            let id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_BITFIELD_INSERT,
                &[b.ty_u32, id, lb, li, lo, lc],
            );
            id
        }
        Inst::ConvertSToF(src) => emit_unary(b, OP_CONVERT_S_TO_F, b.ty_f32, src, val_map)?,
        Inst::ConvertUToF(src) => emit_unary(b, OP_CONVERT_U_TO_F, b.ty_f32, src, val_map)?,
        Inst::ConvertFToS(src) => emit_unary(b, OP_CONVERT_F_TO_S, b.ty_u32, src, val_map)?,
        Inst::ConvertFToU(src) => emit_unary(b, OP_CONVERT_F_TO_U, b.ty_u32, src, val_map)?,
        Inst::PackHalf2x16(lo, hi) => emit_pack_half_2x16(b, lo, hi, val_map)?,
        Inst::UnpackHalf2x16 { packed, high } => emit_unpack_half_2x16(b, packed, high, val_map)?,
        Inst::BitAnd(a, c) => emit_binary(b, OP_BITWISE_AND, b.ty_u32, a, c, val_map)?,
        Inst::BitOr(a, c) => emit_binary(b, OP_BITWISE_OR, b.ty_u32, a, c, val_map)?,
        Inst::BitXor(a, c) => emit_binary(b, OP_BITWISE_XOR, b.ty_u32, a, c, val_map)?,
        Inst::BitNot(a) => emit_unary(b, OP_NOT, b.ty_u32, a, val_map)?,
        Inst::BitReverse(a) => emit_unary(b, OP_BIT_REVERSE, b.ty_u32, a, val_map)?,
        Inst::BitCount(a) => emit_unary(b, OP_BIT_COUNT, b.ty_u32, a, val_map)?,
        Inst::FindUMsb(a) => emit_glsl_unary(b, GLSL_FIND_UMSB, b.ty_u32, a, val_map)?,
        Inst::FindSMsb(a) => emit_glsl_unary(b, GLSL_FIND_SMSB, b.ty_u32, a, val_map)?,
        Inst::LogicalNot(a) => emit_unary(b, OP_LOGICAL_NOT, b.ty_bool, a, val_map)?,
        Inst::LogicalAnd(a, c) => emit_binary(b, OP_LOGICAL_AND, b.ty_bool, a, c, val_map)?,
        Inst::LogicalOr(a, c) => emit_binary(b, OP_LOGICAL_OR, b.ty_bool, a, c, val_map)?,
        Inst::LogicalXor(a, c) => emit_binary(b, OP_LOGICAL_NOT_EQUAL, b.ty_bool, a, c, val_map)?,
        Inst::Select {
            cond,
            if_true,
            if_false,
            ty,
        } => {
            let (lc, lt, lf) = (
                lookup_val(cond, val_map)?,
                lookup_val(if_true, val_map)?,
                lookup_val(if_false, val_map)?,
            );
            let id = b.alloc_id();
            let ty_id = b.type_id(ty);
            push_op(&mut b.body, OP_SELECT, &[ty_id, id, lc, lt, lf]);
            id
        }
        Inst::CmpF32 {
            op,
            ordered,
            lhs,
            rhs,
        } => emit_binary(b, cmp_f32_opcode(op, ordered), b.ty_bool, lhs, rhs, val_map)?,
        Inst::CmpU32 {
            op,
            signed,
            lhs,
            rhs,
        } => {
            let spv_op = match (op, signed) {
                (CmpOp::Eq, _) => OP_IEQUAL,
                (CmpOp::Ne, _) => OP_INOT_EQUAL,
                (CmpOp::Lt, false) => OP_ULESS_THAN,
                (CmpOp::Lt, true) => OP_SLESS_THAN,
                (CmpOp::Le, false) => OP_ULESS_THAN_EQUAL,
                (CmpOp::Le, true) => OP_SLESS_THAN_EQUAL,
                (CmpOp::Gt, false) => OP_UGREATER_THAN,
                (CmpOp::Gt, true) => OP_SGREATER_THAN,
                (CmpOp::Ge, false) => OP_UGREATER_THAN_EQUAL,
                (CmpOp::Ge, true) => OP_SGREATER_THAN_EQUAL,
            };
            emit_binary(b, spv_op, b.ty_bool, lhs, rhs, val_map)?
        }
        Inst::BitcastU32ToF32(src) => emit_unary(b, OP_BITCAST, b.ty_f32, src, val_map)?,
        Inst::BitcastF32ToU32(src) => emit_unary(b, OP_BITCAST, b.ty_u32, src, val_map)?,
        _ => return Ok(None),
    };
    Ok(Some(res))
}

fn emit_vertex_return_epilogue(b: &mut SpirvBuilder<'_>) -> Result<(), ShaderError> {
    let Some(&pos_var) = b.io_vars.get(&VarKey::OutputPosition) else {
        return Ok(());
    };
    if !b.config.viewport_swizzle.is_identity() {
        let lanes = b.config.viewport_swizzle.lanes();
        if lanes.iter().any(|&lane| lane >= 8) {
            return Err(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "viewport swizzle lane out of range (must be < 8)",
            });
        }
        let loaded_pos = b.alloc_id();
        push_op(&mut b.body, OP_LOAD, &[b.ty_vec4_f32, loaded_pos, pos_var]);
        let mut comps = [0u32; 4];
        for (dst, &lane) in comps.iter_mut().zip(lanes.iter()) {
            let src_idx = u32::from(lane >> 1);
            let extracted = b.alloc_id();
            push_op(
                &mut b.body,
                OP_COMPOSITE_EXTRACT,
                &[b.ty_f32, extracted, loaded_pos, src_idx],
            );
            *dst = if (lane & 1) != 0 {
                let neg = b.alloc_id();
                push_op(&mut b.body, OP_FNEGATE, &[b.ty_f32, neg, extracted]);
                neg
            } else {
                extracted
            };
        }
        let swizzled = b.alloc_id();
        push_op(
            &mut b.body,
            OP_COMPOSITE_CONSTRUCT,
            &[
                b.ty_vec4_f32,
                swizzled,
                comps[0],
                comps[1],
                comps[2],
                comps[3],
            ],
        );
        push_op(&mut b.body, OP_STORE, &[pos_var, swizzled]);
    }
    if b.config.convert_depth_mode_minus_one_to_one {
        let depth_pos = b.alloc_id();
        let z_val = b.alloc_id();
        let w_val = b.alloc_id();
        let sum_val = b.alloc_id();
        let half_val = b.const_f32(0.5_f32.to_bits());
        let scaled_z = b.alloc_id();
        let idx_z = b.const_u32(2);
        let ptr_z = b.alloc_id();
        push_op(&mut b.body, OP_LOAD, &[b.ty_vec4_f32, depth_pos, pos_var]);
        push_op(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[b.ty_f32, z_val, depth_pos, 2],
        );
        push_op(
            &mut b.body,
            OP_COMPOSITE_EXTRACT,
            &[b.ty_f32, w_val, depth_pos, 3],
        );
        push_op(&mut b.body, OP_FADD, &[b.ty_f32, sum_val, z_val, w_val]);
        push_op(
            &mut b.body,
            OP_FMUL,
            &[b.ty_f32, scaled_z, sum_val, half_val],
        );
        push_op(
            &mut b.body,
            OP_ACCESS_CHAIN,
            &[b.ty_ptr_out_f32, ptr_z, pos_var, idx_z],
        );
        push_op(&mut b.body, OP_STORE, &[ptr_z, scaled_z]);
    }
    Ok(())
}

fn emit_return_epilogue(b: &mut SpirvBuilder<'_>) -> Result<bool, ShaderError> {
    if b.stage == ShaderStage::Vertex {
        emit_vertex_return_epilogue(b)?;
        return Ok(false);
    }
    if b.stage != ShaderStage::Fragment {
        return Ok(false);
    }
    let Some(at) = b
        .config
        .alpha_test
        .filter(|a| a.func != AlphaTestFunc::Always)
    else {
        return Ok(false);
    };
    // `Never` always discards regardless of RT0 format or presence.
    if at.func == AlphaTestFunc::Never {
        push_op(&mut b.body, OP_KILL, &[]);
        return Ok(true);
    }
    if b.config.color_output_types[0] != ColorOutputType::Float {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "alpha_test_non_float_rt0",
        });
    }
    let Some(&color0_var) = b.io_vars.get(&VarKey::OutputColor(0)) else {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "alpha_test_missing_rt0",
        });
    };
    // NaN `ref` always fails ordered comparisons (including `OpFOrdNotEqual`); emit
    // unconditional `OpKill` without materializing NaN.
    if f32::from_bits(at.ref_bits).is_nan() {
        push_op(&mut b.body, OP_KILL, &[]);
        return Ok(true);
    }
    let cmp_op = match at.func {
        AlphaTestFunc::Less => OP_FORD_LESS_THAN,
        AlphaTestFunc::Equal => OP_FORD_EQUAL,
        AlphaTestFunc::LessOrEqual => OP_FORD_LESS_THAN_EQUAL,
        AlphaTestFunc::Greater => OP_FORD_GREATER_THAN,
        AlphaTestFunc::NotEqual => OP_FORD_NOT_EQUAL,
        AlphaTestFunc::GreaterOrEqual => OP_FORD_GREATER_THAN_EQUAL,
        AlphaTestFunc::Never | AlphaTestFunc::Always => return Ok(false),
    };
    let color_val = b.alloc_id();
    let alpha_val = b.alloc_id();
    let alpha_bits = b.alloc_id();
    let abs_mask = b.const_u32(F32_ABS_MASK);
    let abs_bits = b.alloc_id();
    let inf_bits = b.const_u32(F32_INF_EXP_BITS);
    let is_nan = b.alloc_id();
    let zero_f32 = b.const_f32(0.0_f32.to_bits());
    let safe_alpha = b.alloc_id();
    let ord_pass = b.alloc_id();
    let not_nan = b.alloc_id();
    let pass = b.alloc_id();
    let ref_id = b.const_f32(at.ref_bits);
    let keep_lbl = b.alloc_id();
    let kill_lbl = b.alloc_id();
    push_op(
        &mut b.body,
        OP_LOAD,
        &[b.ty_vec4_f32, color_val, color0_var],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[b.ty_f32, alpha_val, color_val, 3],
    );
    // IEEE-754 bitwise NaN guard keeps `OpFOrd*` immune to backend `nnan` fast-math (AMD LLPC):
    // NaN never enters the FP compare and always evaluates to discard.
    push_op(&mut b.body, OP_BITCAST, &[b.ty_u32, alpha_bits, alpha_val]);
    push_op(
        &mut b.body,
        OP_BITWISE_AND,
        &[b.ty_u32, abs_bits, alpha_bits, abs_mask],
    );
    push_op(
        &mut b.body,
        OP_UGREATER_THAN,
        &[b.ty_bool, is_nan, abs_bits, inf_bits],
    );
    push_op(
        &mut b.body,
        OP_SELECT,
        &[b.ty_f32, safe_alpha, is_nan, zero_f32, alpha_val],
    );
    push_op(
        &mut b.body,
        cmp_op,
        &[b.ty_bool, ord_pass, safe_alpha, ref_id],
    );
    push_op(&mut b.body, OP_LOGICAL_NOT, &[b.ty_bool, not_nan, is_nan]);
    push_op(
        &mut b.body,
        OP_LOGICAL_AND,
        &[b.ty_bool, pass, not_nan, ord_pass],
    );
    push_op(&mut b.body, OP_SELECTION_MERGE, &[keep_lbl, 0]);
    push_op(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[pass, keep_lbl, kill_lbl],
    );
    push_op(&mut b.body, OP_LABEL, &[kill_lbl]);
    push_op(&mut b.body, OP_KILL, &[]);
    push_op(&mut b.body, OP_LABEL, &[keep_lbl]);
    Ok(false)
}

fn emit_terminator_inst(
    b: &mut SpirvBuilder<'_>,
    inst: &Inst,
    block_labels: &BTreeMap<BlockId, u32>,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<bool, ShaderError> {
    match *inst {
        Inst::Discard => push_op(&mut b.body, OP_KILL, &[]),
        Inst::Return => {
            if !emit_return_epilogue(b)? {
                push_op(&mut b.body, OP_RETURN, &[]);
            }
        }
        Inst::Branch(target) => {
            let lbl = block_labels
                .get(&target)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing branch target label",
                })?;
            push_op(&mut b.body, OP_BRANCH, &[lbl]);
        }
        Inst::CondBranch {
            cond,
            true_block,
            false_block,
            merge_block,
        } => {
            let lc = lookup_val(cond, val_map)?;
            let tl = block_labels
                .get(&true_block)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing true branch label",
                })?;
            let fl = block_labels
                .get(&false_block)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing false branch label",
                })?;
            let ml = block_labels
                .get(&merge_block)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing merge block label",
                })?;
            push_op(&mut b.body, OP_SELECTION_MERGE, &[ml, 0]);
            push_op(&mut b.body, OP_BRANCH_CONDITIONAL, &[lc, tl, fl]);
        }
        Inst::LoopCondBranch {
            cond,
            body_block,
            merge_block,
            continue_block,
        } => {
            let lc = lookup_val(cond, val_map)?;
            let bl = block_labels
                .get(&body_block)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing loop body label",
                })?;
            let ml = block_labels
                .get(&merge_block)
                .copied()
                .ok_or(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "missing loop merge label",
                })?;
            let cl =
                block_labels
                    .get(&continue_block)
                    .copied()
                    .ok_or(ShaderError::InvalidSpirv {
                        word_offset: 0,
                        reason: "missing loop continue label",
                    })?;
            push_op(&mut b.body, OP_LOOP_MERGE, &[ml, cl, 0]);
            push_op(&mut b.body, OP_BRANCH_CONDITIONAL, &[lc, bl, ml]);
        }
        _ => return emit_switch_terminator(b, inst, block_labels, val_map),
    }
    Ok(true)
}

fn emit_switch_terminator(
    b: &mut SpirvBuilder<'_>,
    inst: &Inst,
    block_labels: &BTreeMap<BlockId, u32>,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<bool, ShaderError> {
    let Inst::Switch {
        selector,
        default_block,
        merge_block,
        targets,
    } = inst
    else {
        return Ok(false);
    };
    let sel = lookup_val(*selector, val_map)?;
    let dl = block_labels
        .get(default_block)
        .copied()
        .ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "missing switch default label",
        })?;
    let ml = block_labels
        .get(merge_block)
        .copied()
        .ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "missing switch merge label",
        })?;
    let mut ops = Vec::with_capacity(targets.len().saturating_mul(2).saturating_add(2));
    ops.push(sel);
    ops.push(dl);
    for &(lit, tgt) in targets {
        let tl = block_labels
            .get(&tgt)
            .copied()
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "missing switch target label",
            })?;
        ops.push(lit);
        ops.push(tl);
    }
    push_op(&mut b.body, OP_SELECTION_MERGE, &[ml, 0]);
    push_op(&mut b.body, OP_SWITCH, &ops);
    Ok(true)
}

fn emit_load_cbuf_dynamic(
    b: &mut SpirvBuilder,
    binding: u32,
    byte_offset: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let (var_id, vec4_count) =
        b.cbuf_vars
            .get(&binding)
            .copied()
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "undeclared cbuf binding (run collect_resources first)",
            })?;
    let off_id = lookup_val(byte_offset, val_map)?;
    let zero_id = b.const_u32(0);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let count_id = b.const_u32(vec4_count);
    let max_vec_id = b.const_u32(vec4_count.saturating_sub(1));
    let raw_vec_idx = b.alloc_id();
    let in_bounds = b.alloc_id();
    let vec_idx = b.alloc_id();
    let word_idx = b.alloc_id();
    let comp_idx = b.alloc_id();
    let ptr_id = b.alloc_id();
    let loaded_id = b.alloc_id();
    let res_id = b.alloc_id();
    push_op(
        &mut b.body,
        OP_SHIFT_RIGHT_LOGICAL,
        &[b.ty_u32, raw_vec_idx, off_id, c4],
    );
    push_op(
        &mut b.body,
        OP_ULESS_THAN,
        &[b.ty_bool, in_bounds, raw_vec_idx, count_id],
    );
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[
            b.ty_u32,
            vec_idx,
            b.glsl_ext_id,
            GLSL_UMIN,
            raw_vec_idx,
            max_vec_id,
        ],
    );
    push_op(
        &mut b.body,
        OP_SHIFT_RIGHT_LOGICAL,
        &[b.ty_u32, word_idx, off_id, c2],
    );
    push_op(
        &mut b.body,
        OP_BITWISE_AND,
        &[b.ty_u32, comp_idx, word_idx, c3],
    );
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[
            b.ty_ptr_uniform_u32,
            ptr_id,
            var_id,
            zero_id,
            vec_idx,
            comp_idx,
        ],
    );
    push_op(&mut b.body, OP_LOAD, &[b.ty_u32, loaded_id, ptr_id]);
    push_op(
        &mut b.body,
        OP_SELECT,
        &[b.ty_u32, res_id, in_bounds, loaded_id, zero_id],
    );
    Ok(res_id)
}

fn emit_sysval_inst(b: &mut SpirvBuilder, sv: SysVal) -> Result<u32, ShaderError> {
    let res_id = match sv {
        SysVal::VertexIndex | SysVal::InstanceIndex => {
            if b.stage != ShaderStage::Vertex {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "VertexIndex/InstanceIndex only valid in vertex stage",
                });
            }
            let key = if sv == SysVal::VertexIndex {
                VarKey::InputVertexIndex
            } else {
                VarKey::InputInstanceIndex
            };
            let var_id = b.declare_io_var(key)?;
            let id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[b.ty_u32, id, var_id]);
            id
        }
        SysVal::SubgroupLocalInvocationId => {
            let var_id = b.declare_io_var(VarKey::InputSubgroupLocalInvocationId)?;
            let id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[b.ty_u32, id, var_id]);
            id
        }
        SysVal::LocalInvocationId(comp) | SysVal::WorkgroupId(comp) => {
            if b.stage != ShaderStage::Compute {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "LocalInvocationId/WorkgroupId only valid in compute stage",
                });
            }
            if comp >= 3 {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "invalid compute sysval component",
                });
            }
            let key = if matches!(sv, SysVal::LocalInvocationId(_)) {
                VarKey::InputLocalInvocationId
            } else {
                VarKey::InputWorkgroupId
            };
            let var_id = b.declare_io_var(key)?;
            let ptr_ty = b.ty_ptr_in_u32();
            let idx_id = b.const_u32(u32::from(comp));
            let ptr_id = b.alloc_id();
            let id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_ACCESS_CHAIN,
                &[ptr_ty, ptr_id, var_id, idx_id],
            );
            push_op(&mut b.body, OP_LOAD, &[b.ty_u32, id, ptr_id]);
            id
        }
    };
    Ok(res_id)
}

fn emit_tex_inst(
    b: &mut SpirvBuilder,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<Option<u32>, ShaderError> {
    let res = match *inst {
        Inst::SampleTex2d {
            cbuf_binding,
            cbuf_byte_offset,
            coord_u,
            coord_v,
        } => {
            if b.stage != ShaderStage::Fragment {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "implicit-LOD SampleTex2d only valid in fragment stage",
                });
            }
            let var_id = b.lookup_tex2d_var(cbuf_binding, cbuf_byte_offset)?;
            let lu = lookup_val(coord_u, val_map)?;
            let lv = lookup_val(coord_v, val_map)?;
            let ty_si = b.ty_sampled_image_2d();
            let ty_v2f = b.ty_vec2_f32();
            let si_id = b.alloc_id();
            let coord_id = b.alloc_id();
            let res_id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[ty_si, si_id, var_id]);
            push_op(
                &mut b.body,
                OP_COMPOSITE_CONSTRUCT,
                &[ty_v2f, coord_id, lu, lv],
            );
            push_op(
                &mut b.body,
                OP_IMAGE_SAMPLE_IMPLICIT_LOD,
                &[b.ty_vec4_f32, res_id, si_id, coord_id],
            );
            res_id
        }
        Inst::FetchTex2d {
            cbuf_binding,
            cbuf_byte_offset,
            coord_x,
            coord_y,
            lod,
        } => {
            let var_id = b.lookup_tex2d_var(cbuf_binding, cbuf_byte_offset)?;
            let lx = lookup_val(coord_x, val_map)?;
            let ly = lookup_val(coord_y, val_map)?;
            let ll = lookup_val(lod, val_map)?;
            let ty_si = b.ty_sampled_image_2d();
            let ty_img = b.ty_image_2d();
            let ty_v2u = b.ty_vec2_u32();
            let si_id = b.alloc_id();
            let img_id = b.alloc_id();
            let coord_id = b.alloc_id();
            let res_id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[ty_si, si_id, var_id]);
            push_op(&mut b.body, OP_IMAGE, &[ty_img, img_id, si_id]);
            push_op(
                &mut b.body,
                OP_COMPOSITE_CONSTRUCT,
                &[ty_v2u, coord_id, lx, ly],
            );
            push_op(
                &mut b.body,
                OP_IMAGE_FETCH,
                &[
                    b.ty_vec4_f32,
                    res_id,
                    img_id,
                    coord_id,
                    IMAGE_OPERAND_LOD,
                    ll,
                ],
            );
            res_id
        }
        _ => return emit_tex_query_or_grad(b, inst, val_map),
    };
    Ok(Some(res))
}

fn emit_pack_half_2x16(
    b: &mut SpirvBuilder,
    lo: ValueId,
    hi: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let (llo, lhi) = (lookup_val(lo, val_map)?, lookup_val(hi, val_map)?);
    let ty_v2f = b.ty_vec2_f32();
    let vec_id = b.alloc_id();
    let res_id = b.alloc_id();
    push_op(
        &mut b.body,
        OP_COMPOSITE_CONSTRUCT,
        &[ty_v2f, vec_id, llo, lhi],
    );
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[b.ty_u32, res_id, b.glsl_ext_id, GLSL_PACK_HALF_2X16, vec_id],
    );
    Ok(res_id)
}

fn emit_unpack_half_2x16(
    b: &mut SpirvBuilder,
    packed: ValueId,
    high: bool,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let lp = lookup_val(packed, val_map)?;
    let ty_v2f = b.ty_vec2_f32();
    let vec_id = b.alloc_id();
    let res_id = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[ty_v2f, vec_id, b.glsl_ext_id, GLSL_UNPACK_HALF_2X16, lp],
    );
    push_op(
        &mut b.body,
        OP_COMPOSITE_EXTRACT,
        &[b.ty_f32, res_id, vec_id, u32::from(high)],
    );
    Ok(res_id)
}

fn emit_tex_query_or_grad(
    b: &mut SpirvBuilder,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<Option<u32>, ShaderError> {
    let res = match *inst {
        Inst::SampleTex2dGrad {
            cbuf_binding,
            cbuf_byte_offset,
            coord_u,
            coord_v,
            ddx_x,
            ddx_y,
            ddy_x,
            ddy_y,
        } => {
            let var_id = b.lookup_tex2d_var(cbuf_binding, cbuf_byte_offset)?;
            let (lu, lv) = (lookup_val(coord_u, val_map)?, lookup_val(coord_v, val_map)?);
            let horiz_0 = lookup_val(ddx_x, val_map)?;
            let horiz_1 = lookup_val(ddx_y, val_map)?;
            let vert_0 = lookup_val(ddy_x, val_map)?;
            let vert_1 = lookup_val(ddy_y, val_map)?;
            let ty_si = b.ty_sampled_image_2d();
            let ty_v2f = b.ty_vec2_f32();
            let si_id = b.alloc_id();
            let coord_id = b.alloc_id();
            let horiz_grad = b.alloc_id();
            let vert_grad = b.alloc_id();
            let res_id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[ty_si, si_id, var_id]);
            push_op(
                &mut b.body,
                OP_COMPOSITE_CONSTRUCT,
                &[ty_v2f, coord_id, lu, lv],
            );
            push_op(
                &mut b.body,
                OP_COMPOSITE_CONSTRUCT,
                &[ty_v2f, horiz_grad, horiz_0, horiz_1],
            );
            push_op(
                &mut b.body,
                OP_COMPOSITE_CONSTRUCT,
                &[ty_v2f, vert_grad, vert_0, vert_1],
            );
            push_op(
                &mut b.body,
                OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                &[
                    b.ty_vec4_f32,
                    res_id,
                    si_id,
                    coord_id,
                    IMAGE_OPERAND_GRAD,
                    horiz_grad,
                    vert_grad,
                ],
            );
            res_id
        }
        Inst::QueryTex2dSize {
            cbuf_binding,
            cbuf_byte_offset,
            lod,
            component,
        } => {
            if component >= 2 {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "invalid QueryTex2dSize component index",
                });
            }
            let var_id = b.lookup_tex2d_var(cbuf_binding, cbuf_byte_offset)?;
            let ll = lookup_val(lod, val_map)?;
            b.needs_image_query = true;
            let ty_si = b.ty_sampled_image_2d();
            let ty_img = b.ty_image_2d();
            let ty_v2u = b.ty_vec2_u32();
            let si_id = b.alloc_id();
            let img_id = b.alloc_id();
            let size_id = b.alloc_id();
            let res_id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[ty_si, si_id, var_id]);
            push_op(&mut b.body, OP_IMAGE, &[ty_img, img_id, si_id]);
            push_op(
                &mut b.body,
                OP_IMAGE_QUERY_SIZE_LOD,
                &[ty_v2u, size_id, img_id, ll],
            );
            push_op(
                &mut b.body,
                OP_COMPOSITE_EXTRACT,
                &[b.ty_u32, res_id, size_id, u32::from(component)],
            );
            res_id
        }
        Inst::QueryTex2dLevels {
            cbuf_binding,
            cbuf_byte_offset,
        } => {
            let var_id = b.lookup_tex2d_var(cbuf_binding, cbuf_byte_offset)?;
            b.needs_image_query = true;
            let ty_si = b.ty_sampled_image_2d();
            let ty_img = b.ty_image_2d();
            let si_id = b.alloc_id();
            let img_id = b.alloc_id();
            let res_id = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[ty_si, si_id, var_id]);
            push_op(&mut b.body, OP_IMAGE, &[ty_img, img_id, si_id]);
            push_op(
                &mut b.body,
                OP_IMAGE_QUERY_LEVELS,
                &[b.ty_u32, res_id, img_id],
            );
            res_id
        }
        Inst::Vec4ExtractF32 { vec, component } => {
            if component >= 4 {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: 0,
                    reason: "invalid Vec4F32 component index",
                });
            }
            let lv = lookup_val(vec, val_map)?;
            let res_id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_COMPOSITE_EXTRACT,
                &[b.ty_f32, res_id, lv, u32::from(component)],
            );
            res_id
        }
        _ => return Ok(None),
    };
    Ok(Some(res))
}

fn emit_store_attr_inst(
    b: &mut SpirvBuilder<'_>,
    attr: AttrId,
    value: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<(), ShaderError> {
    let (key, comp) = output_var_key(b.stage, attr).ok_or(ShaderError::InvalidSpirv {
        word_offset: 0,
        reason: "invalid output attribute for stage",
    })?;
    if key == VarKey::OutputPointSize {
        if b.config.fixed_state_point_size.is_some() {
            return Ok(());
        }
        let var_id = b.declare_io_var(key)?;
        let src_id = lookup_val(value, val_map)?;
        push_op(&mut b.body, OP_STORE, &[var_id, src_id]);
        return Ok(());
    }
    if key == VarKey::OutputFragDepth {
        let var_id = b.declare_io_var(key)?;
        let src_id = lookup_val(value, val_map)?;
        let out_id = if b.stage == ShaderStage::Fragment && b.config.quantize_frag_depth_unorm24 {
            emit_quantize_unorm24_value(b, src_id)
        } else {
            src_id
        };
        push_op(&mut b.body, OP_STORE, &[var_id, out_id]);
        return Ok(());
    }
    if key == VarKey::OutputSampleMask {
        let var_id = b.declare_io_var(key)?;
        let src_id = lookup_val(value, val_map)?;
        let idx_id = b.const_u32(0);
        let ptr_ty = b.ty_ptr_out_u32();
        let ptr_id = b.alloc_id();
        push_op(
            &mut b.body,
            OP_ACCESS_CHAIN,
            &[ptr_ty, ptr_id, var_id, idx_id],
        );
        push_op(&mut b.body, OP_STORE, &[ptr_id, src_id]);
        return Ok(());
    }
    let var_id = b.declare_io_var(key)?;
    let src_id = lookup_val(value, val_map)?;
    let idx_id = b.const_u32(comp);
    let out_ty = match key {
        VarKey::OutputColor(rt) => b.color_output_type(rt)?,
        _ => ColorOutputType::Float,
    };
    let (ptr_ty, store_val) = match out_ty {
        ColorOutputType::Float => (b.ty_ptr_out_f32, src_id),
        ColorOutputType::Uint => {
            let bc_id = b.alloc_id();
            push_op(&mut b.body, OP_BITCAST, &[b.ty_u32, bc_id, src_id]);
            (b.ty_ptr_out_u32(), bc_id)
        }
        ColorOutputType::Sint => {
            let ty_i32 = b.ty_i32();
            let bc_id = b.alloc_id();
            push_op(&mut b.body, OP_BITCAST, &[ty_i32, bc_id, src_id]);
            (b.ty_ptr_out_i32(), bc_id)
        }
    };
    let ptr_id = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[ptr_ty, ptr_id, var_id, idx_id],
    );
    push_op(&mut b.body, OP_STORE, &[ptr_id, store_val]);
    Ok(())
}

fn emit_block_inst(
    b: &mut SpirvBuilder<'_>,
    inst: &Inst,
    block_labels: &BTreeMap<BlockId, u32>,
    local_vars: &BTreeMap<LocalId, (u32, IrType)>,
    val_map: &BTreeMap<ValueId, u32>,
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
            push_op(&mut b.body, OP_LOAD, &[ty_id, res, var_id]);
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
            for &(pred_blk, val) in incoming {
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
            }
            push_op(&mut b.body, OP_PHI, &ops);
            Ok(Some(id))
        }
        &Inst::ConstU32(val) => Ok(Some(b.const_u32(val))),
        &Inst::ConstF32(bits) => Ok(Some(b.const_f32(bits))),
        &Inst::ConstBool(val) => Ok(Some(b.const_bool(val))),
        &Inst::LoadAttr { attr } => {
            let (key, comp) = input_var_key(b.stage, attr).ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "invalid input attribute for stage",
            })?;
            let var_id = b.declare_io_var(key)?;
            let idx_id = b.const_u32(comp);
            let ptr_id = b.alloc_id();
            let res_id = b.alloc_id();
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
                return Ok(Some(inv_id));
            }
            if b.stage == ShaderStage::Fragment
                && attr == AttrId::Position(1)
                && let Some(height_bits) = b.config.lower_left_frag_coord_height_bits
            {
                let height_id = b.const_f32(height_bits);
                let inv_id = b.alloc_id();
                push_op(&mut b.body, OP_FSUB, &[b.ty_f32, inv_id, height_id, res_id]);
                return Ok(Some(inv_id));
            }
            Ok(Some(res_id))
        }
        &Inst::StoreAttr { attr, value } => {
            emit_store_attr_inst(b, attr, value, val_map)?;
            Ok(None)
        }
        &Inst::LoadCbuf {
            binding,
            byte_offset,
        } => {
            let (var_id, _) =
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
                    b.ty_ptr_uniform_u32,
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
        _ => {
            if let Some(id) = emit_tex_inst(b, inst, val_map)? {
                Ok(Some(id))
            } else {
                emit_alu_inst(b, inst, val_map)
            }
        }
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

const Z24_MAX_F32_BITS: u32 = 16_777_215.0_f32.to_bits();
const POW2_NEG24_F32_BITS: u32 = 0x3380_0000;
const F32_ABS_MASK: u32 = 0x7FFF_FFFF;
const F32_INF_EXP_BITS: u32 = 0x7F80_0000;

/// Emits the entry-block Fragment prologue quantizing `gl_FragCoord.z` into `BuiltIn FragDepth`
/// with exact 24-bit UNORM spacing for host devices emulating `D24_UNORM_S8_UINT` via
/// `D32_SFLOAT_S8_UINT`.
///
/// Returns `true` when any block instruction explicitly stores `AttrId::FragDepth`.
fn ir_writes_frag_depth(program: &IrProgram) -> bool {
    program.blocks.iter().any(|blk| {
        blk.insts.iter().any(|n| {
            matches!(
                n.inst,
                Inst::StoreAttr {
                    attr: AttrId::FragDepth,
                    ..
                }
            )
        })
    })
}

/// Emits exact 24-bit UNORM quantization of an `f32` depth value `raw_z` (`D-Δ14-1` §2/§3.1),
/// guarding non-finite values bitwise and decorating all 4 FP ops with `NoContraction`.
fn emit_quantize_unorm24_value(b: &mut SpirvBuilder<'_>, raw_z: u32) -> u32 {
    // Bitwise non-finite guard ((bits & 0x7FFF_FFFF) >= 0x7F80_0000 -> 0.0) stays immune to
    // fast-math/nnan assumptions and aligns NaN / +/-Inf handling with CPU UNORM24 conversion.
    let abs_mask = b.const_u32(F32_ABS_MASK);
    let inf_exp = b.const_u32(F32_INF_EXP_BITS);
    let zero_f = b.const_f32(0.0_f32.to_bits());
    let one_f = b.const_f32(1.0_f32.to_bits());
    let z24_max_f = b.const_f32(Z24_MAX_F32_BITS);
    let pow2_neg24 = b.const_f32(POW2_NEG24_F32_BITS);

    let bits = b.alloc_id();
    push_op(&mut b.body, OP_BITCAST, &[b.ty_u32, bits, raw_z]);
    let abs_bits = b.alloc_id();
    push_op(
        &mut b.body,
        OP_BITWISE_AND,
        &[b.ty_u32, abs_bits, bits, abs_mask],
    );
    let is_non_finite = b.alloc_id();
    push_op(
        &mut b.body,
        OP_UGREATER_THAN_EQUAL,
        &[b.ty_bool, is_non_finite, abs_bits, inf_exp],
    );
    let finite_z = b.alloc_id();
    push_op(
        &mut b.body,
        OP_SELECT,
        &[b.ty_f32, finite_z, is_non_finite, zero_f, raw_z],
    );

    let clamped_lo = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[
            b.ty_f32,
            clamped_lo,
            b.glsl_ext_id,
            GLSL_FMAX,
            finite_z,
            zero_f,
        ],
    );
    let clamped = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[
            b.ty_f32,
            clamped,
            b.glsl_ext_id,
            GLSL_FMIN,
            clamped_lo,
            one_f,
        ],
    );

    // `NoContraction` prevents reassociation (e.g. AMD LLPC) from folding `t + (t * 2^-24)`
    // into `t * (1.0 + 2^-24) == t`, which would drop the low ULP across 2^24 values.
    let scaled = b.alloc_id();
    push_op(
        &mut b.annotations,
        OP_DECORATE,
        &[scaled, DEC_NO_CONTRACTION],
    );
    push_op(
        &mut b.body,
        OP_FMUL,
        &[b.ty_f32, scaled, clamped, z24_max_f],
    );

    let rounded = b.alloc_id();
    push_op(
        &mut b.body,
        OP_EXT_INST,
        &[b.ty_f32, rounded, b.glsl_ext_id, GLSL_ROUND_EVEN, scaled],
    );

    let t = b.alloc_id();
    push_op(&mut b.annotations, OP_DECORATE, &[t, DEC_NO_CONTRACTION]);
    push_op(&mut b.body, OP_FMUL, &[b.ty_f32, t, rounded, pow2_neg24]);

    let t2 = b.alloc_id();
    push_op(&mut b.annotations, OP_DECORATE, &[t2, DEC_NO_CONTRACTION]);
    push_op(&mut b.body, OP_FMUL, &[b.ty_f32, t2, t, pow2_neg24]);

    let quantized = b.alloc_id();
    push_op(
        &mut b.annotations,
        OP_DECORATE,
        &[quantized, DEC_NO_CONTRACTION],
    );
    push_op(&mut b.body, OP_FADD, &[b.ty_f32, quantized, t, t2]);
    quantized
}

/// Must run strictly after all `StorageClass Function` `OpVariable` declarations in `blk_idx == 0`
/// per SPIR-V §2.16.1.
fn emit_frag_depth_unorm24_prologue(
    b: &mut SpirvBuilder<'_>,
    frag_coord_var: u32,
    frag_depth_var: u32,
) {
    let idx_z = b.const_u32(2);
    let ptr_z = b.alloc_id();
    let raw_z = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[b.ty_ptr_in_f32, ptr_z, frag_coord_var, idx_z],
    );
    push_op(&mut b.body, OP_LOAD, &[b.ty_f32, raw_z, ptr_z]);
    let quantized = emit_quantize_unorm24_value(b, raw_z);
    push_op(&mut b.body, OP_STORE, &[frag_depth_var, quantized]);
}

fn assemble_spirv_module(
    b: &SpirvBuilder<'_>,
    stage: ShaderStage,
    exec_model: u32,
    main_fn_id: u32,
    quantize_frag_depth: bool,
) -> Vec<u32> {
    let mut words = vec![SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, b.next_id, 0];
    push_op(&mut words, OP_CAPABILITY, &[CAP_SHADER]);
    if b.needs_group_non_uniform {
        push_op(&mut words, OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
    }
    if b.needs_image_query {
        push_op(&mut words, OP_CAPABILITY, &[CAP_IMAGE_QUERY]);
    }

    let mut ext_ops = vec![b.glsl_ext_id];
    ext_ops.extend_from_slice(&encode_literal_string("GLSL.std.450"));
    push_op(&mut words, OP_EXT_INST_IMPORT, &ext_ops);

    push_op(&mut words, OP_MEMORY_MODEL, &[0, 1]);

    // List every declared Input/Output variable in OpEntryPoint (including any lazily declared
    // during body emission when emit_spirv is called directly without collect_resources).
    let mut ep_ops = vec![exec_model, main_fn_id];
    ep_ops.extend_from_slice(&encode_literal_string("main"));
    ep_ops.extend_from_slice(&b.interface_order);
    push_op(&mut words, OP_ENTRY_POINT, &ep_ops);

    if stage == ShaderStage::Fragment {
        push_op(
            &mut words,
            OP_EXECUTION_MODE,
            &[main_fn_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
        );
        if quantize_frag_depth {
            push_op(
                &mut words,
                OP_EXECUTION_MODE,
                &[main_fn_id, EXEC_MODE_DEPTH_REPLACING],
            );
        }
    } else if stage == ShaderStage::Compute {
        push_op(
            &mut words,
            OP_EXECUTION_MODE,
            &[main_fn_id, EXEC_MODE_LOCAL_SIZE, 1, 1, 1],
        );
    }

    words.extend_from_slice(&b.annotations);
    words.extend_from_slice(&b.types_consts_vars);
    words.extend_from_slice(&b.body);
    words
}

/// Emits a valid SPIR-V 1.3 binary (`Vec<u32>`) from an [`IrProgram`] using all stage-relevant
/// options in [`TranslateConfig`] (Fragment `color_output_types`, `invert_point_coord_y`,
/// `quantize_frag_depth_unorm24`, Vertex `fixed_state_point_size`).
pub fn emit_spirv_with_config(
    program: &IrProgram,
    _caps: &DeviceCaps,
    config: &TranslateConfig,
) -> Result<Vec<u32>, ShaderError> {
    let exec_model: u32 = match program.stage {
        ShaderStage::Vertex => 0,
        ShaderStage::Fragment => 4,
        ShaderStage::Compute => 5,
        other => return Err(ShaderError::UnsupportedStage(other)),
    };

    let mut b = SpirvBuilder::new(program.stage, &program.resources.input_generic_imap, config);
    let fixed_ps = if b.stage == ShaderStage::Vertex {
        b.config.fixed_state_point_size
    } else {
        None
    };
    let quantize_frag_depth =
        b.stage == ShaderStage::Fragment && b.config.quantize_frag_depth_unorm24;
    let main_fn_id = b.alloc_id();

    for &attr in &program.resources.input_attrs {
        let (key, _) = input_var_key(program.stage, attr).ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "invalid input attribute for stage",
        })?;
        let _ = b.declare_io_var(key)?;
    }
    for &attr in &program.resources.output_attrs {
        let (key, _) = output_var_key(program.stage, attr).ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "invalid output attribute for stage",
        })?;
        let _ = b.declare_io_var(key)?;
    }
    let fixed_ps_var = if fixed_ps.is_some() {
        Some(b.declare_io_var(VarKey::OutputPointSize)?)
    } else {
        None
    };
    let writes_frag_depth = ir_writes_frag_depth(program);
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
    for tex in &program.resources.textures_2d {
        b.declare_tex2d(tex.binding, tex.cbuf_binding, tex.cbuf_byte_offset);
    }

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

    push_op(
        &mut b.body,
        OP_FUNCTION,
        &[b.ty_void, main_fn_id, 0, b.ty_fn],
    );
    let mut val_map: BTreeMap<ValueId, u32> = BTreeMap::new();

    for (blk_idx, blk) in program.blocks.iter().enumerate() {
        let label = block_labels
            .get(&blk.id)
            .copied()
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "missing block label",
            })?;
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
            if let Some((frag_coord_var, frag_depth_var)) = frag_depth_vars {
                emit_frag_depth_unorm24_prologue(&mut b, frag_coord_var, frag_depth_var);
            }
        }

        for node in &blk.insts {
            if let Some(id) =
                emit_block_inst(&mut b, &node.inst, &block_labels, &local_vars, &val_map)?
            {
                val_map.insert(node.id, id);
            }
        }
    }
    push_op(&mut b.body, OP_FUNCTION_END, &[]);
    Ok(assemble_spirv_module(
        &b,
        program.stage,
        exec_model,
        main_fn_id,
        quantize_frag_depth || b.io_vars.contains_key(&VarKey::OutputFragDepth),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::spirv::validate::validate_spirv_structure;
    use crate::ir::IrPassBudget;
    use crate::ir::collect_resources;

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
            GLSL_FMIN,
            GLSL_FMAX,
            GLSL_SMIN,
            GLSL_SMAX,
            GLSL_UMIN,
            GLSL_UMAX,
            GLSL_SABS,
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
        assert_eq!(ep_word >> 16, 9);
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
                coord_u: f0,
                coord_v: f0,
            },
        );
        let _ = fs.emit(fb, None, Inst::Return);
        let mut bf = IrPassBudget::new(16);
        collect_resources(&mut fs, &mut bf).unwrap();
        let fs_words = emit_spirv(&fs, &DeviceCaps::default()).unwrap();
        assert!(has_binding(&fs_words, 512));
        assert!(has_binding(&fs_words, 544));
        assert!(!has_binding(&fs_words, 0));
        assert!(!has_binding(&fs_words, 32));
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
                lod,
                component: 2,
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
        let dyn_off = prog.emit(b0, Some(IrType::U32), Inst::ConstU32(0x4000));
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
        // Extract constants (ID -> u32 value) and verify OP_ULESS_THAN compares against vec4_count (1024)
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
        assert_eq!(consts.get(&rhs_id), Some(&1024));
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
            let mut cfg_bad = cfg_less;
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
}
