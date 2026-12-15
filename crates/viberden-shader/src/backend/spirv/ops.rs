//! SPIR-V 1.3 opcode, decoration, builtin, and GLSL.std.450 encoding constants and helpers.

use crate::ir::CmpOp;

// SPIR-V 1.3 opcodes.
pub(super) const OP_EXTENSION: u16 = 10;
pub(super) const OP_EXT_INST_IMPORT: u16 = 11;
pub(super) const OP_EXT_INST: u16 = 12;
pub(super) const OP_MEMORY_MODEL: u16 = 14;
pub(super) const OP_ENTRY_POINT: u16 = 15;
pub(super) const OP_EXECUTION_MODE: u16 = 16;
pub(super) const OP_CAPABILITY: u16 = 17;
pub(super) const OP_TYPE_VOID: u16 = 19;
pub(super) const OP_TYPE_BOOL: u16 = 20;
pub(super) const OP_TYPE_INT: u16 = 21;
pub(super) const OP_TYPE_FLOAT: u16 = 22;
pub(super) const OP_TYPE_VECTOR: u16 = 23;
pub(super) const OP_TYPE_IMAGE: u16 = 25;
pub(super) const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
pub(super) const OP_TYPE_ARRAY: u16 = 28;
pub(super) const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub(super) const OP_TYPE_STRUCT: u16 = 30;
pub(super) const OP_TYPE_POINTER: u16 = 32;
pub(super) const OP_TYPE_FUNCTION: u16 = 33;
pub(super) const OP_CONSTANT_TRUE: u16 = 41;
pub(super) const OP_CONSTANT_FALSE: u16 = 42;
pub(super) const OP_CONSTANT: u16 = 43;
pub(super) const OP_CONSTANT_COMPOSITE: u16 = 44;
pub(super) const OP_FUNCTION: u16 = 54;
pub(super) const OP_FUNCTION_END: u16 = 56;
pub(super) const OP_VARIABLE: u16 = 59;
pub(super) const OP_LOAD: u16 = 61;
pub(super) const OP_STORE: u16 = 62;
pub(super) const OP_ACCESS_CHAIN: u16 = 65;
pub(super) const OP_DECORATE: u16 = 71;
pub(super) const OP_MEMBER_DECORATE: u16 = 72;
pub(super) const OP_COMPOSITE_CONSTRUCT: u16 = 80;
pub(super) const OP_COMPOSITE_EXTRACT: u16 = 81;
pub(super) const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
pub(super) const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
pub(super) const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
pub(super) const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
pub(super) const OP_IMAGE_FETCH: u16 = 95;
pub(super) const OP_IMAGE_GATHER: u16 = 96;
pub(super) const OP_IMAGE_DREF_GATHER: u16 = 97;
pub(super) const OP_IMAGE: u16 = 100;
pub(super) const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
pub(super) const OP_IMAGE_QUERY_SIZE: u16 = 104;
pub(super) const OP_IMAGE_QUERY_LEVELS: u16 = 106;
pub(super) const OP_CONVERT_F_TO_U: u16 = 109;
pub(super) const OP_CONVERT_F_TO_S: u16 = 110;
pub(super) const OP_CONVERT_S_TO_F: u16 = 111;
pub(super) const OP_CONVERT_U_TO_F: u16 = 112;
pub(super) const OP_BITCAST: u16 = 124;
pub(super) const OP_FNEGATE: u16 = 127;
pub(super) const OP_IADD: u16 = 128;
pub(super) const OP_FADD: u16 = 129;
pub(super) const OP_ISUB: u16 = 130;
pub(super) const OP_FSUB: u16 = 131;
pub(super) const OP_IMUL: u16 = 132;
pub(super) const OP_FMUL: u16 = 133;
pub(super) const OP_FDIV: u16 = 136;
pub(super) const OP_UMUL_EXTENDED: u16 = 151;
pub(super) const OP_SMUL_EXTENDED: u16 = 152;
pub(super) const OP_LOGICAL_NOT_EQUAL: u16 = 165;
pub(super) const OP_LOGICAL_OR: u16 = 166;
pub(super) const OP_LOGICAL_AND: u16 = 167;
pub(super) const OP_LOGICAL_NOT: u16 = 168;
pub(super) const OP_SELECT: u16 = 169;
pub(super) const OP_IEQUAL: u16 = 170;
pub(super) const OP_INOT_EQUAL: u16 = 171;
pub(super) const OP_UGREATER_THAN: u16 = 172;
pub(super) const OP_SGREATER_THAN: u16 = 173;
pub(super) const OP_UGREATER_THAN_EQUAL: u16 = 174;
pub(super) const OP_SGREATER_THAN_EQUAL: u16 = 175;
pub(super) const OP_ULESS_THAN: u16 = 176;
pub(super) const OP_SLESS_THAN: u16 = 177;
pub(super) const OP_ULESS_THAN_EQUAL: u16 = 178;
pub(super) const OP_SLESS_THAN_EQUAL: u16 = 179;
pub(super) const OP_FORD_EQUAL: u16 = 180;
pub(super) const OP_FUNORD_EQUAL: u16 = 181;
pub(super) const OP_FORD_NOT_EQUAL: u16 = 182;
pub(super) const OP_FUNORD_NOT_EQUAL: u16 = 183;
pub(super) const OP_FORD_LESS_THAN: u16 = 184;
pub(super) const OP_FUNORD_LESS_THAN: u16 = 185;
pub(super) const OP_FORD_GREATER_THAN: u16 = 186;
pub(super) const OP_FUNORD_GREATER_THAN: u16 = 187;
pub(super) const OP_FORD_LESS_THAN_EQUAL: u16 = 188;
pub(super) const OP_FUNORD_LESS_THAN_EQUAL: u16 = 189;
pub(super) const OP_FORD_GREATER_THAN_EQUAL: u16 = 190;
pub(super) const OP_FUNORD_GREATER_THAN_EQUAL: u16 = 191;
pub(super) const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
pub(super) const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
pub(super) const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
pub(super) const OP_BITWISE_OR: u16 = 197;
pub(super) const OP_BITWISE_XOR: u16 = 198;
pub(super) const OP_BITWISE_AND: u16 = 199;
pub(super) const OP_NOT: u16 = 200;
pub(super) const OP_BITFIELD_INSERT: u16 = 201;
pub(super) const OP_BITFIELD_S_EXTRACT: u16 = 202;
pub(super) const OP_BITFIELD_U_EXTRACT: u16 = 203;
pub(super) const OP_BIT_REVERSE: u16 = 204;
pub(super) const OP_BIT_COUNT: u16 = 205;
pub(super) const OP_CONTROL_BARRIER: u16 = 224;
pub(super) const OP_MEMORY_BARRIER: u16 = 225;
pub(super) const OP_ATOMIC_EXCHANGE: u16 = 229;
pub(super) const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
pub(super) const OP_ATOMIC_IADD: u16 = 234;
pub(super) const OP_ATOMIC_SMIN: u16 = 236;
pub(super) const OP_ATOMIC_UMIN: u16 = 237;
pub(super) const OP_ATOMIC_SMAX: u16 = 238;
pub(super) const OP_ATOMIC_UMAX: u16 = 239;
pub(super) const OP_ATOMIC_AND: u16 = 240;
pub(super) const OP_ATOMIC_OR: u16 = 241;
pub(super) const OP_ATOMIC_XOR: u16 = 242;
pub(super) const OP_PHI: u16 = 245;
pub(super) const OP_LOOP_MERGE: u16 = 246;
pub(super) const OP_SELECTION_MERGE: u16 = 247;
pub(super) const OP_LABEL: u16 = 248;
pub(super) const OP_BRANCH: u16 = 249;
pub(super) const OP_BRANCH_CONDITIONAL: u16 = 250;
pub(super) const OP_SWITCH: u16 = 251;
pub(super) const OP_KILL: u16 = 252;
pub(super) const OP_RETURN: u16 = 253;
pub(super) const OP_ARRAY_LENGTH: u16 = 68;
pub(super) const OP_ATOMIC_FADD_EXT: u16 = 6035;

// Storage classes, capabilities, decorations, and GLSL.std.450 opcodes.
pub(super) const STORAGE_UNIFORM_CONSTANT: u32 = 0;
pub(super) const STORAGE_INPUT: u32 = 1;
pub(super) const STORAGE_UNIFORM: u32 = 2;
pub(super) const STORAGE_OUTPUT: u32 = 3;
pub(super) const STORAGE_WORKGROUP: u32 = 4;
pub(super) const STORAGE_PRIVATE: u32 = 6;
pub(super) const STORAGE_FUNCTION: u32 = 7;
pub(super) const STORAGE_STORAGE_BUFFER: u32 = 12;
pub(super) const CAP_SHADER: u32 = 1;
pub(super) const CAP_GEOMETRY: u32 = 2;
pub(super) const CAP_IMAGE_GATHER_EXTENDED: u32 = 25;
pub(super) const CAP_CLIP_DISTANCE: u32 = 32;
pub(super) const CAP_SAMPLED_CUBE_ARRAY: u32 = 34;
pub(super) const CAP_SAMPLED_1D: u32 = 43;
pub(super) const CAP_IMAGE_QUERY: u32 = 50;
pub(super) const CAP_MULTI_VIEWPORT: u32 = 57;
pub(super) const CAP_GROUP_NON_UNIFORM: u32 = 61;
pub(super) const CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT: u32 = 5254;
pub(super) const CAP_ATOMIC_FLOAT32_ADD_EXT: u32 = 6033;
pub(super) const SCOPE_DEVICE: u32 = 1;
pub(super) const SCOPE_WORKGROUP: u32 = 2;
pub(super) const SEMANTICS_NONE: u32 = 0;
pub(super) const SEMANTICS_ACQ_REL_WORKGROUP: u32 = 0x0108; // AcquireRelease(0x8) | WorkgroupMemory(0x100)
pub(super) const SEMANTICS_ACQ_REL_ALL: u32 = 0x0148; // AcquireRelease | UniformMemory | WorkgroupMemory
pub(super) const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
pub(super) const EXEC_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
pub(super) const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
pub(super) const EXEC_MODE_LOCAL_SIZE: u32 = 17;
pub(super) const DEC_BLOCK: u32 = 2;
pub(super) const DEC_ARRAY_STRIDE: u32 = 6;
pub(super) const DEC_BUILT_IN: u32 = 11;
pub(super) const DEC_NO_PERSPECTIVE: u32 = 13;
pub(super) const DEC_FLAT: u32 = 14;
pub(super) const DEC_NON_WRITABLE: u32 = 24;
pub(super) const DEC_LOCATION: u32 = 30;
pub(super) const DEC_BINDING: u32 = 33;
pub(super) const DEC_DESCRIPTOR_SET: u32 = 34;
pub(super) const DEC_OFFSET: u32 = 35;
pub(super) const DEC_NO_CONTRACTION: u32 = 42;
pub(super) const BUILTIN_POSITION: u32 = 0;
pub(super) const BUILTIN_POINT_SIZE: u32 = 1;
pub(super) const BUILTIN_CLIP_DISTANCE: u32 = 3;
pub(super) const BUILTIN_LAYER: u32 = 9;
pub(super) const BUILTIN_VIEWPORT_INDEX: u32 = 10;
pub(super) const BUILTIN_FRAG_COORD: u32 = 15;
pub(super) const BUILTIN_POINT_COORD: u32 = 16;
pub(super) const BUILTIN_SAMPLE_MASK: u32 = 20;
pub(super) const BUILTIN_FRAG_DEPTH: u32 = 22;
pub(super) const BUILTIN_WORKGROUP_ID: u32 = 26;
pub(super) const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
pub(super) const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
pub(super) const BUILTIN_VERTEX_INDEX: u32 = 42;
pub(super) const BUILTIN_INSTANCE_INDEX: u32 = 43;
pub(super) const IMAGE_OPERAND_BIAS: u32 = 1;
pub(super) const IMAGE_OPERAND_LOD: u32 = 2;
pub(super) const IMAGE_OPERAND_GRAD: u32 = 4;
pub(super) const IMAGE_OPERAND_CONST_OFFSET: u32 = 8;
pub(super) const IMAGE_OPERAND_OFFSET: u32 = 16;
pub(super) const IMAGE_OPERAND_SAMPLE: u32 = 64;
pub(super) const GLSL_ROUND_EVEN: u32 = 2;
pub(super) const GLSL_TRUNC: u32 = 3;
pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_SABS: u32 = 5;
pub(super) const GLSL_FLOOR: u32 = 8;
pub(super) const GLSL_CEIL: u32 = 9;
pub(super) const GLSL_SIN: u32 = 13;
pub(super) const GLSL_COS: u32 = 14;
pub(super) const GLSL_EXP2: u32 = 29;
pub(super) const GLSL_LOG2: u32 = 30;
pub(super) const GLSL_SQRT: u32 = 31;
pub(super) const GLSL_INVERSE_SQRT: u32 = 32;
pub(super) const GLSL_FMIN: u32 = 37;
pub(super) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_FMAX: u32 = 40;
pub(super) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_SMAX: u32 = 42;
pub(super) const GLSL_FMA: u32 = 50;
pub(super) const GLSL_UNPACK_HALF_2X16: u32 = 62;
pub(super) const GLSL_FIND_SMSB: u32 = 74;
pub(super) const GLSL_FIND_UMSB: u32 = 75;

pub(super) fn push_op(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = u32::try_from(operands.len().saturating_add(1)).unwrap_or(u32::MAX);
    out.push((word_count << 16).wrapping_add(u32::from(opcode)));
    out.extend_from_slice(operands);
}

pub(super) fn encode_literal_string(s: &str) -> Vec<u32> {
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

pub(super) const fn cmp_f32_opcode(op: CmpOp, ordered: bool) -> u16 {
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
