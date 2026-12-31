//! Pure Rust structural SPIR-V binary validator (`#![forbid(unsafe_code)]`).
//!
//! Checks SPIR-V magic, version, schema, bound validity, instruction word alignment, required
//! header opcodes (`OpCapability`, `OpMemoryModel`, `OpEntryPoint`), SSA unique-definition &
//! def-before-use invariants, and basic-block termination invariants.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;

use crate::contract::ShaderError;

/// Standard SPIR-V binary magic number (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.3 version word (`0x00010300`).
pub const SPIRV_VERSION_1_3: u32 = 0x0001_0300;
/// SPIR-V 1.4 version word (`0x00010400`), the lowest `SPV_EXT_mesh_shader` accepts.
pub const SPIRV_VERSION_1_4: u32 = 0x0001_0400;

const OP_EXT_INST_IMPORT: u16 = 11;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_COPY_OBJECT: u16 = 83;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE: u16 = 100;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_F_CONVERT: u16 = 115;
const OP_BITFIELD_INSERT: u16 = 201;
const OP_BITFIELD_S_EXTRACT: u16 = 202;
const OP_BITFIELD_U_EXTRACT: u16 = 203;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_IADD: u16 = 234;
const OP_ATOMIC_SMIN: u16 = 236;
const OP_ATOMIC_UMIN: u16 = 237;
const OP_ATOMIC_SMAX: u16 = 238;
const OP_ATOMIC_UMAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_ATOMIC_FADD_EXT: u16 = 6035;
const OP_EXT_INST: u16 = 12;
const OP_PHI: u16 = 245;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_KILL: u16 = 252;
const OP_RETURN: u16 = 253;
const OP_RETURN_VALUE: u16 = 254;
const OP_UNREACHABLE: u16 = 255;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_VECTOR_EXTRACT_DYNAMIC: u16 = 77;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_ATOMIC_LOAD: u16 = 227;
const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;
const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;

fn result_id_offset(opcode: u16) -> Option<usize> {
    match opcode {
        // Result ID at operand word 1 (no result type)
        OP_EXT_INST_IMPORT
        | OP_TYPE_VOID
        | OP_TYPE_BOOL
        | OP_TYPE_INT
        | OP_TYPE_FLOAT
        | OP_TYPE_VECTOR
        | OP_TYPE_IMAGE
        | OP_TYPE_SAMPLER
        | OP_TYPE_SAMPLED_IMAGE
        | OP_TYPE_ARRAY
        | OP_TYPE_RUNTIME_ARRAY
        | OP_TYPE_STRUCT
        | OP_TYPE_POINTER
        | OP_TYPE_FUNCTION
        | OP_LABEL => Some(1),
        // Result ID at operand word 2 (after result type at word 1)
        OP_CONSTANT_TRUE
        | OP_CONSTANT_FALSE
        | OP_CONSTANT
        | OP_CONSTANT_COMPOSITE
        | OP_FUNCTION
        | OP_FUNCTION_PARAMETER
        | OP_FUNCTION_CALL
        | OP_VARIABLE
        | OP_LOAD
        | OP_ACCESS_CHAIN
        | OP_COPY_OBJECT
        | OP_IMAGE_TEXEL_POINTER
        | OP_COMPOSITE_CONSTRUCT
        | OP_COMPOSITE_EXTRACT
        | OP_SAMPLED_IMAGE
        | OP_IMAGE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_EXPLICIT_LOD
        | OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | OP_IMAGE_FETCH
        | OP_IMAGE_GATHER
        | OP_IMAGE_DREF_GATHER
        | OP_IMAGE_READ
        | OP_IMAGE
        | OP_IMAGE_QUERY_SIZE_LOD
        | OP_IMAGE_QUERY_SIZE
        | OP_IMAGE_QUERY_LEVELS
        | OP_IMAGE_QUERY_LOD
        | OP_VECTOR_EXTRACT_DYNAMIC
        | OP_ATOMIC_LOAD
        | OP_CONVERT_F_TO_U
        | OP_CONVERT_F_TO_S
        | OP_CONVERT_S_TO_F
        | OP_CONVERT_U_TO_F
        | OP_F_CONVERT
        | OP_EXT_INST
        | OP_PHI
        | 124..=200
        | OP_BITFIELD_INSERT
        | OP_BITFIELD_S_EXTRACT
        | OP_BITFIELD_U_EXTRACT
        | OP_BIT_REVERSE
        | OP_BIT_COUNT
        | OP_ATOMIC_EXCHANGE
        | OP_ATOMIC_COMPARE_EXCHANGE
        | OP_ATOMIC_IADD
        | OP_ATOMIC_SMIN
        | OP_ATOMIC_UMIN
        | OP_ATOMIC_SMAX
        | OP_ATOMIC_UMAX
        | OP_ATOMIC_AND
        | OP_ATOMIC_OR
        | OP_ATOMIC_XOR
        | OP_ARRAY_LENGTH
        | OP_DPDX_FINE
        | OP_DPDY_FINE
        | OP_GROUP_NON_UNIFORM_ALL
        | OP_GROUP_NON_UNIFORM_ANY
        | OP_GROUP_NON_UNIFORM_ALL_EQUAL
        | OP_GROUP_NON_UNIFORM_BALLOT
        | OP_GROUP_NON_UNIFORM_SHUFFLE
        | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
        | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
        | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
        | OP_IS_HELPER_INVOCATION_EXT
        | OP_ATOMIC_FADD_EXT => Some(2),
        _ => None,
    }
}

fn is_terminator(opcode: u16) -> bool {
    matches!(
        opcode,
        OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_KILL
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_EMIT_MESH_TASKS_EXT
    )
}

fn validate_header(words: &[u32]) -> Result<u32, ShaderError> {
    if words.len() < 5 {
        return Err(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "SPIR-V stream shorter than 5-word header",
        });
    }
    let magic = words.first().copied().unwrap_or(0);
    if magic != SPIRV_MAGIC {
        return Err(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "invalid SPIR-V magic number",
        });
    }
    let version = words.get(1).copied().unwrap_or(0);
    if !(0x0001_0000..=0x0001_0600).contains(&version) || (version & 0xFF) != 0 {
        return Err(ShaderError::InvalidSpirv {
            word_offset: 1,
            reason: "unsupported SPIR-V version",
        });
    }
    let bound = words.get(3).copied().unwrap_or(0);
    if bound < 2 {
        return Err(ShaderError::InvalidSpirv {
            word_offset: 3,
            reason: "SPIR-V ID bound must be >= 2",
        });
    }
    let schema = words.get(4).copied().unwrap_or(1);
    if schema != 0 {
        return Err(ShaderError::InvalidSpirv {
            word_offset: 4,
            reason: "SPIR-V schema word must be 0",
        });
    }
    Ok(bound)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum CfgPhase {
    #[default]
    TopLevel,
    InFunction,
    InBlock,
    BlockTerminated,
}

#[derive(Default)]
struct ValidateState {
    has_capability: bool,
    has_memory_model: bool,
    has_entry_point: bool,
    phase: CfgPhase,
    defined_ids: BTreeSet<u32>,
}

impl ValidateState {
    fn step_cfg(&mut self, opcode: u16, pos: usize) -> Result<(), ShaderError> {
        match opcode {
            OP_CAPABILITY => self.has_capability = true,
            OP_MEMORY_MODEL => self.has_memory_model = true,
            OP_ENTRY_POINT => self.has_entry_point = true,
            OP_FUNCTION => {
                if self.phase != CfgPhase::TopLevel {
                    return Err(ShaderError::InvalidSpirv {
                        word_offset: pos,
                        reason: "nested OpFunction",
                    });
                }
                self.phase = CfgPhase::InFunction;
            }
            OP_LABEL => match self.phase {
                CfgPhase::TopLevel => {
                    return Err(ShaderError::InvalidSpirv {
                        word_offset: pos,
                        reason: "OpLabel outside OpFunction",
                    });
                }
                CfgPhase::InBlock => {
                    return Err(ShaderError::InvalidSpirv {
                        word_offset: pos,
                        reason: "previous basic block missing terminator",
                    });
                }
                CfgPhase::InFunction | CfgPhase::BlockTerminated => {
                    self.phase = CfgPhase::InBlock;
                }
            },
            OP_FUNCTION_END => match self.phase {
                CfgPhase::TopLevel => {
                    return Err(ShaderError::InvalidSpirv {
                        word_offset: pos,
                        reason: "OpFunctionEnd without matching OpFunction",
                    });
                }
                CfgPhase::InBlock => {
                    return Err(ShaderError::InvalidSpirv {
                        word_offset: pos,
                        reason: "final basic block missing terminator before OpFunctionEnd",
                    });
                }
                CfgPhase::InFunction | CfgPhase::BlockTerminated => {
                    self.phase = CfgPhase::TopLevel;
                }
            },
            op if is_terminator(op) => {
                if self.phase != CfgPhase::InBlock {
                    return Err(ShaderError::InvalidSpirv {
                        word_offset: pos,
                        reason: "unexpected terminator outside active basic block",
                    });
                }
                self.phase = CfgPhase::BlockTerminated;
            }
            _ => {}
        }
        Ok(())
    }
}

/// Structurally validates a SPIR-V binary word stream without external tools.
pub fn validate_spirv_structure(words: &[u32]) -> Result<(), ShaderError> {
    let bound = validate_header(words)?;
    let mut state = ValidateState::default();

    let mut pos = 5usize;
    while pos < words.len() {
        let header = words.get(pos).copied().unwrap_or(0);
        let Some(wc) = NonZeroUsize::new(usize::try_from(header >> 16).unwrap_or(0)) else {
            return Err(ShaderError::InvalidSpirv {
                word_offset: pos,
                reason: "instruction with zero word count",
            });
        };
        let word_count = wc.get();
        let opcode = u16::try_from(header & 0xFFFF).unwrap_or(0);
        let next_pos = pos
            .checked_add(word_count)
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: pos,
                reason: "instruction length overflow",
            })?;
        if next_pos > words.len() {
            return Err(ShaderError::InvalidSpirv {
                word_offset: pos,
                reason: "instruction extends past end of SPIR-V stream",
            });
        }

        if let Some(res_off) = result_id_offset(opcode) {
            let res_id = words.get(pos.saturating_add(res_off)).copied().ok_or(
                ShaderError::InvalidSpirv {
                    word_offset: pos,
                    reason: "instruction missing result ID operand",
                },
            )?;
            if res_id == 0 || res_id >= bound {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: pos,
                    reason: "result ID out of bound",
                });
            }
            if !state.defined_ids.insert(res_id) {
                return Err(ShaderError::InvalidSpirv {
                    word_offset: pos,
                    reason: "duplicate SSA result ID definition",
                });
            }
        }

        if state.phase == CfgPhase::InBlock
            && matches!(
                opcode,
                OP_LOAD
                    | OP_STORE
                    | OP_ACCESS_CHAIN
                    | OP_COPY_OBJECT
                    | OP_IMAGE_TEXEL_POINTER
                    | OP_COMPOSITE_CONSTRUCT
                    | OP_SAMPLED_IMAGE
                    | OP_IMAGE_SAMPLE_IMPLICIT_LOD
                    | OP_IMAGE_READ
                    | OP_IMAGE_WRITE
                    | OP_IMAGE
                    | OP_IMAGE_QUERY_SIZE_LOD
                    | OP_IMAGE_QUERY_LEVELS
                    | OP_CONVERT_F_TO_U
                    | OP_CONVERT_F_TO_S
                    | OP_CONVERT_S_TO_F
                    | OP_CONVERT_U_TO_F
                    | OP_F_CONVERT
                    | 124
                    ..=200
                        | OP_BITFIELD_INSERT
                        | OP_BITFIELD_S_EXTRACT
                        | OP_BITFIELD_U_EXTRACT
                        | OP_BIT_REVERSE
                        | OP_BIT_COUNT
                        | OP_DPDX_FINE
                        | OP_DPDY_FINE
                        | OP_GROUP_NON_UNIFORM_ALL
                        | OP_GROUP_NON_UNIFORM_ANY
                        | OP_GROUP_NON_UNIFORM_ALL_EQUAL
                        | OP_GROUP_NON_UNIFORM_BALLOT
                        | OP_GROUP_NON_UNIFORM_SHUFFLE
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
            )
        {
            let first_val_operand = if opcode == OP_STORE || opcode == OP_IMAGE_WRITE {
                1
            } else {
                3
            };
            for op_idx in first_val_operand..word_count {
                let operand_id = words.get(pos.saturating_add(op_idx)).copied().unwrap_or(0);
                if !state.defined_ids.contains(&operand_id) {
                    return Err(ShaderError::InvalidSpirv {
                        word_offset: pos,
                        reason: "SSA operand used before definition or out of bound",
                    });
                }
            }
        }

        state.step_cfg(opcode, pos)?;
        pos = next_pos;
    }

    if state.phase != CfgPhase::TopLevel {
        return Err(ShaderError::InvalidSpirv {
            word_offset: pos,
            reason: "unterminated OpFunction at end of module",
        });
    }
    if !state.has_capability || !state.has_memory_model || !state.has_entry_point {
        return Err(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "missing required OpCapability, OpMemoryModel, or OpEntryPoint",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validator_rejects_malformed_headers_and_streams() {
        let op = |wc: u32, code: u16| (wc << 16) | u32::from(code);
        assert!(validate_spirv_structure(&[]).is_err());
        assert_eq!(
            validate_spirv_structure(&[SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, 2]),
            Err(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "SPIR-V stream shorter than 5-word header",
            })
        );
        assert!(validate_spirv_structure(&[0xDEAD_BEEF, SPIRV_VERSION_1_3, 0, 2, 0]).is_err());
        assert_eq!(
            validate_spirv_structure(&[SPIRV_MAGIC, 0x0009_0000, 0, 2, 0]),
            Err(ShaderError::InvalidSpirv {
                word_offset: 1,
                reason: "unsupported SPIR-V version",
            })
        );
        assert_eq!(
            validate_spirv_structure(&[SPIRV_MAGIC, 0x0001_0301, 0, 2, 0]),
            Err(ShaderError::InvalidSpirv {
                word_offset: 1,
                reason: "unsupported SPIR-V version",
            })
        );
        assert!(validate_spirv_structure(&[SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, 0, 0]).is_err());
        assert!(validate_spirv_structure(&[SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, 1, 0]).is_err());
        assert!(validate_spirv_structure(&[SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, 2, 1]).is_err());
        assert_eq!(
            validate_spirv_structure(&[SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, 2, 0]),
            Err(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "missing required OpCapability, OpMemoryModel, or OpEntryPoint",
            })
        );
        assert!(
            validate_spirv_structure(&[SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, 2, 0, 0x0011]).is_err()
        );
        assert!(
            validate_spirv_structure(&[
                SPIRV_MAGIC,
                SPIRV_VERSION_1_3,
                0,
                2,
                0,
                (4 << 16) | 0x0011
            ])
            .is_err()
        );
        // Missing each required header op individually (2 of 3 present)
        assert!(
            validate_spirv_structure(&[
                SPIRV_MAGIC,
                SPIRV_VERSION_1_3,
                0,
                2,
                0,
                op(3, OP_MEMORY_MODEL),
                0,
                1,
                op(4, OP_ENTRY_POINT),
                0,
                1,
                0x006E_6961,
            ])
            .is_err()
        );
        assert!(
            validate_spirv_structure(&[
                SPIRV_MAGIC,
                SPIRV_VERSION_1_3,
                0,
                2,
                0,
                op(2, OP_CAPABILITY),
                1,
                op(4, OP_ENTRY_POINT),
                0,
                1,
                0x006E_6961,
            ])
            .is_err()
        );
        assert!(
            validate_spirv_structure(&[
                SPIRV_MAGIC,
                SPIRV_VERSION_1_3,
                0,
                2,
                0,
                op(2, OP_CAPABILITY),
                1,
                op(3, OP_MEMORY_MODEL),
                0,
                1,
            ])
            .is_err()
        );
    }

    fn valid_prefix(bound: u32) -> Vec<u32> {
        let op = |wc: u32, code: u16| (wc << 16) | u32::from(code);
        vec![
            SPIRV_MAGIC,
            SPIRV_VERSION_1_3,
            0,
            bound,
            0,
            op(2, OP_CAPABILITY),
            1,
            op(3, OP_MEMORY_MODEL),
            0,
            1,
            op(4, OP_ENTRY_POINT),
            0,
            3,
            0x006E_6961,
            op(2, OP_TYPE_VOID),
            1,
            op(3, OP_TYPE_FUNCTION),
            2,
            1,
        ]
    }

    #[test]
    fn validator_accepts_valid_and_rejects_ssa_violations() {
        let op = |wc: u32, code: u16| (wc << 16) | u32::from(code);
        let mut valid = valid_prefix(5);
        valid.extend_from_slice(&[
            op(5, OP_FUNCTION),
            1,
            3,
            0,
            2,
            op(2, OP_LABEL),
            4,
            op(1, OP_RETURN),
            op(1, OP_FUNCTION_END),
        ]);
        assert_eq!(validate_spirv_structure(&valid), Ok(()));

        let mut dup = valid_prefix(5);
        dup.extend_from_slice(&[op(2, OP_TYPE_VOID), 1]);
        assert!(validate_spirv_structure(&dup).is_err());

        let mut oob = valid_prefix(4);
        oob.extend_from_slice(&[op(2, OP_TYPE_BOOL), 4]);
        assert!(validate_spirv_structure(&oob).is_err());

        // Minimal valid module with bound == 2 (kills bound < 2 -> bound <= 2).
        let minimal_b2 = [
            SPIRV_MAGIC,
            SPIRV_VERSION_1_3,
            0,
            2,
            0,
            op(2, OP_CAPABILITY),
            1,
            op(3, OP_MEMORY_MODEL),
            0,
            1,
            op(4, OP_ENTRY_POINT),
            0,
            1,
            0x006E_6961,
        ];
        assert_eq!(validate_spirv_structure(&minimal_b2), Ok(()));

        let mut use_before_def = valid_prefix(7);
        use_before_def.extend_from_slice(&[
            op(5, OP_FUNCTION),
            1,
            3,
            0,
            2,
            op(2, OP_LABEL),
            4,
            op(5, 128),
            1,
            5,
            6,
            6,
            op(1, OP_RETURN),
            op(1, OP_FUNCTION_END),
        ]);
        assert!(validate_spirv_structure(&use_before_def).is_err());
    }

    #[test]
    fn validator_rejects_bad_store_and_operand_bounds() {
        let op = |wc: u32, code: u16| (wc << 16) | u32::from(code);
        let bad_tails: &[&[u32]] = &[
            &[
                op(5, OP_FUNCTION),
                1,
                3,
                0,
                2,
                op(2, OP_LABEL),
                4,
                op(3, OP_STORE),
                6,
                1,
                op(1, OP_RETURN),
                op(1, OP_FUNCTION_END),
            ],
            &[
                op(5, OP_FUNCTION),
                1,
                3,
                0,
                2,
                op(2, OP_LABEL),
                4,
                op(5, 128),
                1,
                5,
                0,
                1,
                op(1, OP_RETURN),
                op(1, OP_FUNCTION_END),
            ],
            &[
                op(5, OP_FUNCTION),
                1,
                3,
                0,
                2,
                op(2, OP_LABEL),
                4,
                op(5, 128),
                1,
                5,
                9,
                1,
                op(1, OP_RETURN),
                op(1, OP_FUNCTION_END),
            ],
        ];
        for tail in bad_tails {
            let mut words = valid_prefix(7);
            words.extend_from_slice(tail);
            assert!(validate_spirv_structure(&words).is_err());
        }
    }

    #[test]
    fn validator_rejects_cfg_phase_violations() {
        let op = |wc: u32, code: u16| (wc << 16) | u32::from(code);
        let bad_tails: &[&[u32]] = &[
            &[
                op(5, OP_FUNCTION),
                1,
                3,
                0,
                2,
                op(5, OP_FUNCTION),
                1,
                4,
                0,
                2,
            ],
            &[op(2, OP_LABEL), 4],
            &[
                op(5, OP_FUNCTION),
                1,
                3,
                0,
                2,
                op(2, OP_LABEL),
                4,
                op(2, OP_LABEL),
                5,
                op(1, OP_RETURN),
                op(1, OP_FUNCTION_END),
            ],
            &[
                op(5, OP_FUNCTION),
                1,
                3,
                0,
                2,
                op(2, OP_LABEL),
                4,
                op(1, OP_FUNCTION_END),
            ],
            &[op(1, OP_FUNCTION_END)],
            &[op(1, OP_RETURN)],
            &[
                op(5, OP_FUNCTION),
                1,
                3,
                0,
                2,
                op(2, OP_LABEL),
                4,
                op(1, OP_RETURN),
            ],
        ];
        for tail in bad_tails {
            let mut words = valid_prefix(6);
            words.extend_from_slice(tail);
            assert!(validate_spirv_structure(&words).is_err());
        }
    }

    #[test]
    fn validator_accepts_function_locals_loop_merge_and_switch_and_rejects_unterminated_case() {
        let op = |wc: u32, code: u16| (wc << 16) | u32::from(code);
        let mut words = valid_prefix(14);
        // Types: %4 = u32, %5 = ptr Function u32, %6 = const u32 0.
        words.extend_from_slice(&[op(4, OP_TYPE_INT), 4, 32, 0]);
        words.extend_from_slice(&[op(4, OP_TYPE_POINTER), 5, 7, 4]);
        words.extend_from_slice(&[op(4, OP_CONSTANT), 4, 6, 0]);
        words.extend_from_slice(&[
            op(5, OP_FUNCTION),
            1,
            3,
            0,
            2,
            op(2, OP_LABEL),
            7,
            op(4, OP_VARIABLE),
            5,
            8,
            7,
            op(3, OP_STORE),
            8,
            6,
            op(4, OP_LOAD),
            4,
            9,
            8,
            op(4, 246), // OpLoopMerge %12 %11 None
            12,
            11,
            0,
            op(2, OP_BRANCH),
            10,
            op(2, OP_LABEL),
            10,
            op(3, 247), // OpSelectionMerge %11 None
            11,
            0,
            op(3, OP_SWITCH),
            9,
            11,
            op(2, OP_LABEL),
            11,
            op(2, OP_BRANCH),
            12,
            op(2, OP_LABEL),
            12,
            op(1, OP_RETURN),
            op(1, OP_FUNCTION_END),
        ]);
        assert!(validate_spirv_structure(&words).is_ok());

        // Missing terminator in block after OpSwitch (label %11 immediately followed by label %12).
        let mut bad = valid_prefix(14);
        bad.extend_from_slice(&[op(4, OP_TYPE_INT), 4, 32, 0]);
        bad.extend_from_slice(&[op(4, OP_CONSTANT), 4, 6, 0]);
        bad.extend_from_slice(&[
            op(5, OP_FUNCTION),
            1,
            3,
            0,
            2,
            op(2, OP_LABEL),
            7,
            op(3, OP_SWITCH),
            6,
            11,
            op(2, OP_LABEL),
            11,
            op(2, OP_LABEL),
            12,
            op(1, OP_RETURN),
            op(1, OP_FUNCTION_END),
        ]);
        assert!(validate_spirv_structure(&bad).is_err());

        // OpBitCount valid + undefined operand rejected.
        let mut bc_ok = valid_prefix(10);
        bc_ok.extend_from_slice(&[op(4, OP_TYPE_INT), 4, 32, 0]);
        bc_ok.extend_from_slice(&[op(4, OP_CONSTANT), 4, 5, 0xFF]);
        bc_ok.extend_from_slice(&[
            op(5, OP_FUNCTION),
            1,
            3,
            0,
            2,
            op(2, OP_LABEL),
            6,
            op(4, OP_BIT_COUNT),
            4,
            7,
            5,
            op(1, OP_RETURN),
            op(1, OP_FUNCTION_END),
        ]);
        assert!(validate_spirv_structure(&bc_ok).is_ok());

        let mut bc_bad = valid_prefix(10);
        bc_bad.extend_from_slice(&[op(4, OP_TYPE_INT), 4, 32, 0]);
        bc_bad.extend_from_slice(&[
            op(5, OP_FUNCTION),
            1,
            3,
            0,
            2,
            op(2, OP_LABEL),
            6,
            op(4, OP_BIT_COUNT),
            4,
            7,
            9, // undefined operand
            op(1, OP_RETURN),
            op(1, OP_FUNCTION_END),
        ]);
        assert!(validate_spirv_structure(&bc_bad).is_err());

        // OpBitReverse valid + undefined operand rejected.
        let mut rev_ok = valid_prefix(10);
        rev_ok.extend_from_slice(&[op(4, OP_TYPE_INT), 4, 32, 0]);
        rev_ok.extend_from_slice(&[op(4, OP_CONSTANT), 4, 5, 0xFF]);
        rev_ok.extend_from_slice(&[
            op(5, OP_FUNCTION),
            1,
            3,
            0,
            2,
            op(2, OP_LABEL),
            6,
            op(4, OP_BIT_REVERSE),
            4,
            7,
            5,
            op(1, OP_RETURN),
            op(1, OP_FUNCTION_END),
        ]);
        assert!(validate_spirv_structure(&rev_ok).is_ok());

        let mut rev_bad = valid_prefix(10);
        rev_bad.extend_from_slice(&[op(4, OP_TYPE_INT), 4, 32, 0]);
        rev_bad.extend_from_slice(&[
            op(5, OP_FUNCTION),
            1,
            3,
            0,
            2,
            op(2, OP_LABEL),
            6,
            op(4, OP_BIT_REVERSE),
            4,
            7,
            9, // undefined operand
            op(1, OP_RETURN),
            op(1, OP_FUNCTION_END),
        ]);
        assert!(validate_spirv_structure(&rev_bad).is_err());
    }

    #[test]
    fn validator_checks_op_image_write_first_operand() {
        let op = |wc: u16, code: u16| (u32::from(wc) << 16) | u32::from(code);
        // OP_IMAGE_WRITE must validate operand word 1 (image ID) for def-before-use.
        let mut img_write_bad = valid_prefix(12);
        img_write_bad.extend_from_slice(&[
            op(4, OP_TYPE_INT),
            4,
            32,
            0,
            op(4, OP_CONSTANT),
            4,
            5,
            0,
            op(5, OP_FUNCTION),
            1,
            3,
            0,
            2,
            op(2, OP_LABEL),
            6,
            op(4, OP_IMAGE_WRITE),
            9, // undefined image operand at word 1
            5,
            5,
            op(1, OP_RETURN),
            op(1, OP_FUNCTION_END),
        ]);
        assert!(validate_spirv_structure(&img_write_bad).is_err());
    }
}
