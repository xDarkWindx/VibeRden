//! Pure Rust SPIR-V 1.3 binary emitter (`Vec<u32>`).

use std::collections::BTreeMap;

use crate::backend::spirv::validate::{SPIRV_MAGIC, SPIRV_VERSION_1_3};
use crate::contract::{DeviceCaps, ShaderError, ShaderStage};
use crate::header::PixelImap;
use crate::ir::{AttrId, BlockId, CmpOp, Inst, IrProgram, IrType, ValueId};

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
const OP_BITCAST: u16 = 124;
const OP_FNEGATE: u16 = 127;
const OP_IADD: u16 = 128;
const OP_FADD: u16 = 129;
const OP_ISUB: u16 = 130;
const OP_IMUL: u16 = 132;
const OP_FMUL: u16 = 133;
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
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
const OP_PHI: u16 = 245;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_KILL: u16 = 252;
const OP_RETURN: u16 = 253;

// Storage classes, decorations, and GLSL.std.450 opcodes.
const STORAGE_INPUT: u32 = 1;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_OUTPUT: u32 = 3;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILT_IN: u32 = 11;
const DEC_NO_PERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_FRAG_COORD: u32 = 15;
const GLSL_FABS: u32 = 4;
const GLSL_FMA: u32 = 50;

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
    InputGeneric(u8),
    OutputGeneric(u8),
    OutputColor(u8),
}

struct SpirvBuilder<'a> {
    stage: ShaderStage,
    input_generic_imap: &'a BTreeMap<u8, PixelImap>,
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
    glsl_ext_id: u32,
    const_true: Option<u32>,
    const_false: Option<u32>,
    consts_u32: BTreeMap<u32, u32>,
    consts_f32: BTreeMap<u32, u32>,
    io_vars: BTreeMap<VarKey, u32>,
    cbuf_vars: BTreeMap<u32, u32>,
}

impl<'a> SpirvBuilder<'a> {
    fn new(stage: ShaderStage, input_generic_imap: &'a BTreeMap<u8, PixelImap>) -> Self {
        let mut b = Self {
            stage,
            input_generic_imap,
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
            glsl_ext_id: 0,
            const_true: None,
            const_false: None,
            consts_u32: BTreeMap::new(),
            consts_f32: BTreeMap::new(),
            io_vars: BTreeMap::new(),
            cbuf_vars: BTreeMap::new(),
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

    fn declare_io_var(&mut self, key: VarKey) -> Result<u32, ShaderError> {
        if let Some(&id) = self.io_vars.get(&key) {
            return Ok(id);
        }
        let id = self.alloc_id();
        match key {
            VarKey::InputPosition => {
                push_op(
                    &mut self.annotations,
                    OP_DECORATE,
                    &[id, DEC_BUILT_IN, BUILTIN_FRAG_COORD],
                );
                push_op(
                    &mut self.types_consts_vars,
                    OP_VARIABLE,
                    &[self.ty_ptr_in_vec4, id, STORAGE_INPUT],
                );
            }
            VarKey::OutputPosition => {
                push_op(
                    &mut self.annotations,
                    OP_DECORATE,
                    &[id, DEC_BUILT_IN, BUILTIN_POSITION],
                );
                push_op(
                    &mut self.types_consts_vars,
                    OP_VARIABLE,
                    &[self.ty_ptr_out_vec4, id, STORAGE_OUTPUT],
                );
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
            VarKey::OutputGeneric(loc) | VarKey::OutputColor(loc) => {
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
        }
        self.io_vars.insert(key, id);
        Ok(id)
    }

    fn declare_cbuf(&mut self, binding: u32, max_byte_offset: u32) {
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
            &[var_id, DEC_BINDING, binding],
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
        self.cbuf_vars.insert(binding, var_id);
    }
}

fn input_var_key(stage: ShaderStage, attr: AttrId) -> Option<(VarKey, u32)> {
    match (stage, attr) {
        (ShaderStage::Fragment, AttrId::Position(c)) if c < 4 => {
            Some((VarKey::InputPosition, u32::from(c)))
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
        (ShaderStage::Vertex, AttrId::Generic(loc, c)) if c < 4 => {
            Some((VarKey::OutputGeneric(loc), u32::from(c)))
        }
        (ShaderStage::Fragment, AttrId::ColorTarget(rt, c)) if c < 4 => {
            Some((VarKey::OutputColor(rt), u32::from(c)))
        }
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

fn emit_alu_inst(
    b: &mut SpirvBuilder<'_>,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<Option<u32>, ShaderError> {
    let res = match *inst {
        Inst::FAdd(a, c) => emit_binary(b, OP_FADD, b.ty_f32, a, c, val_map)?,
        Inst::FMul(a, c) => emit_binary(b, OP_FMUL, b.ty_f32, a, c, val_map)?,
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
        Inst::FAbs(a) => {
            let la = lookup_val(a, val_map)?;
            let id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_EXT_INST,
                &[b.ty_f32, id, b.glsl_ext_id, GLSL_FABS, la],
            );
            id
        }
        Inst::IAdd(a, c) => emit_binary(b, OP_IADD, b.ty_u32, a, c, val_map)?,
        Inst::ISub(a, c) => emit_binary(b, OP_ISUB, b.ty_u32, a, c, val_map)?,
        Inst::IMul(a, c) => emit_binary(b, OP_IMUL, b.ty_u32, a, c, val_map)?,
        Inst::BitAnd(a, c) => emit_binary(b, OP_BITWISE_AND, b.ty_u32, a, c, val_map)?,
        Inst::BitOr(a, c) => emit_binary(b, OP_BITWISE_OR, b.ty_u32, a, c, val_map)?,
        Inst::BitXor(a, c) => emit_binary(b, OP_BITWISE_XOR, b.ty_u32, a, c, val_map)?,
        Inst::BitNot(a) => emit_unary(b, OP_NOT, b.ty_u32, a, val_map)?,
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

fn emit_terminator_inst(
    b: &mut SpirvBuilder<'_>,
    inst: &Inst,
    block_labels: &BTreeMap<BlockId, u32>,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<bool, ShaderError> {
    match *inst {
        Inst::Discard => push_op(&mut b.body, OP_KILL, &[]),
        Inst::Return => push_op(&mut b.body, OP_RETURN, &[]),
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
        _ => return Ok(false),
    }
    Ok(true)
}

fn emit_block_inst(
    b: &mut SpirvBuilder<'_>,
    inst: &Inst,
    block_labels: &BTreeMap<BlockId, u32>,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<Option<u32>, ShaderError> {
    if emit_terminator_inst(b, inst, block_labels, val_map)? {
        return Ok(None);
    }
    match inst {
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
            Ok(Some(res_id))
        }
        &Inst::StoreAttr { attr, value } => {
            let (key, comp) = output_var_key(b.stage, attr).ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "invalid output attribute for stage",
            })?;
            let var_id = b.declare_io_var(key)?;
            let src_id = lookup_val(value, val_map)?;
            let idx_id = b.const_u32(comp);
            let ptr_id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_ACCESS_CHAIN,
                &[b.ty_ptr_out_f32, ptr_id, var_id, idx_id],
            );
            push_op(&mut b.body, OP_STORE, &[ptr_id, src_id]);
            Ok(None)
        }
        &Inst::LoadCbuf {
            binding,
            byte_offset,
        } => {
            let var_id = b
                .cbuf_vars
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
        _ => emit_alu_inst(b, inst, val_map),
    }
}

/// Emits a valid SPIR-V 1.3 binary (`Vec<u32>`) from an [`IrProgram`].
pub fn emit_spirv(program: &IrProgram, _caps: &DeviceCaps) -> Result<Vec<u32>, ShaderError> {
    let exec_model: u32 = match program.stage {
        ShaderStage::Vertex => 0,
        ShaderStage::Fragment => 4,
        other => return Err(ShaderError::UnsupportedStage(other)),
    };

    let mut b = SpirvBuilder::new(program.stage, &program.resources.input_generic_imap);
    let main_fn_id = b.alloc_id();

    let mut interface_ids = Vec::new();
    for &attr in &program.resources.input_attrs {
        let (key, _) = input_var_key(program.stage, attr).ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "invalid input attribute for stage",
        })?;
        let var_id = b.declare_io_var(key)?;
        if !interface_ids.contains(&var_id) {
            interface_ids.push(var_id);
        }
    }
    for &attr in &program.resources.output_attrs {
        let (key, _) = output_var_key(program.stage, attr).ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "invalid output attribute for stage",
        })?;
        let var_id = b.declare_io_var(key)?;
        if !interface_ids.contains(&var_id) {
            interface_ids.push(var_id);
        }
    }
    for cbuf in &program.resources.cbufs {
        b.declare_cbuf(cbuf.binding, cbuf.max_byte_offset);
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

    for blk in &program.blocks {
        let label = block_labels
            .get(&blk.id)
            .copied()
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "missing block label",
            })?;
        push_op(&mut b.body, OP_LABEL, &[label]);

        for node in &blk.insts {
            if let Some(id) = emit_block_inst(&mut b, &node.inst, &block_labels, &val_map)? {
                val_map.insert(node.id, id);
            }
        }
    }
    push_op(&mut b.body, OP_FUNCTION_END, &[]);

    let mut words = vec![SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, b.next_id, 0];
    push_op(&mut words, OP_CAPABILITY, &[1]);

    let mut ext_ops = vec![b.glsl_ext_id];
    ext_ops.extend_from_slice(&encode_literal_string("GLSL.std.450"));
    push_op(&mut words, OP_EXT_INST_IMPORT, &ext_ops);

    push_op(&mut words, OP_MEMORY_MODEL, &[0, 1]);

    let mut ep_ops = vec![exec_model, main_fn_id];
    ep_ops.extend_from_slice(&encode_literal_string("main"));
    ep_ops.extend_from_slice(&interface_ids);
    push_op(&mut words, OP_ENTRY_POINT, &ep_ops);

    if program.stage == ShaderStage::Fragment {
        push_op(&mut words, OP_EXECUTION_MODE, &[main_fn_id, 7]);
    }

    words.extend_from_slice(&b.annotations);
    words.extend_from_slice(&b.types_consts_vars);
    words.extend_from_slice(&b.body);
    Ok(words)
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
}
