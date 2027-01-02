//! Pure Turing / Ampere Method Macro Expander (MME64, classes `0xC797` / `0xC7C0`) loader,
//! shareable TSG program store, and deterministic interpreter.
//!
//! Instruction decode and execution semantics verified against:
//! - Primary: `Vibeden/src/video_core/macro_turing.h:61-341` and `macro.h:230-280`.
//! - Hardware origin: Mesa `mme_tu104_sim.c` / `mme_tu104.c` (TU104/GA10x dual-issue VLIW MME64).

use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use viberden_state::{SaveState, StateError, StateReader, StateWriter};
use viberden_types::GpuVAddr;

use super::mme_turing_hle::{
    NativeMacroHleId, hash_turing_macro, match_turing_macro_hash, try_run_native_macro_hle,
};
use super::{
    GpuMemoryReader, LOAD_MME_INSTRUCTION_RAM, LOAD_MME_INSTRUCTION_RAM_POINTER,
    LOAD_MME_START_ADDRESS_RAM, LOAD_MME_START_ADDRESS_RAM_POINTER, MmeEmittedMethod,
    MmeRegisterFile,
};

/// Maximum 96-bit instructions held in Turing/Ampere MME64 instruction RAM (`0x1000`).
pub const TURING_MME_MAX_INSTRUCTIONS: usize = 0x1000;
/// Total 32-bit words in Turing/Ampere MME64 instruction RAM (`0x1000 * 3 = 0x3000`).
pub const TURING_MME_CODE_WORDS: usize = TURING_MME_MAX_INSTRUCTIONS * 3;
/// Number of Turing/Ampere MME64 macro entry-point slots (`128`).
pub const TURING_MME_MACRO_COUNT: usize = 0x80;
/// Capacity of Turing/Ampere MME64 Data RAM in 32-bit words (`0xC00` = 3072 words).
pub const TURING_MME_DRAM_WORDS: usize = 0x0C00;
/// Number of general-purpose 32-bit MME64 registers (`r0..r23`).
pub const TURING_MME_GPR_COUNT: usize = 24;
/// Maximum words buffered in a single MME64 FIFO DMA read (`1024` words).
pub const TURING_MME_DMA_FIFO_WORDS: usize = 1024;
/// Default maximum MME64 steps per macro invocation (`1_000_000`, matching `macro_turing.h:154`).
pub const TURING_MME_DEFAULT_MAX_STEPS: u32 = 1_000_000;
/// Default maximum GPU engine methods emitted per MME64 macro invocation.
pub const TURING_MME_DEFAULT_MAX_EMITTED_METHODS: usize = 65_536;

/// First engine method word offset reserved for macro calls/arguments.
const MME64_MACRO_REGISTERS_START: u16 = 0x0E00;
/// MME64 internal DMA address high method (`0x154`).
const MME64_DMA_ADDR_HIGH: u16 = 0x0154;
/// MME64 internal DMA address low method (`0x155`).
const MME64_DMA_ADDR_LOW: u16 = 0x0155;
/// MME64 internal DMA word count method (`0x158`).
const MME64_DMA_COUNT: u16 = 0x0158;

/// 16 Turing MME64 predicate mode patterns over `(alu0, alu1, out0, out1)` (`macro_turing.h:102`).
const PREDICATE_MODES: [[u8; 4]; 16] = [
    *b"UUUU", *b"TTTT", *b"FFFF", *b"TTUU", *b"FFUU", *b"TFUU", *b"TUUU", *b"FUUU", *b"UUTT",
    *b"UUTF", *b"UUTU", *b"UUFT", *b"UUFF", *b"UUFU", *b"UUUT", *b"UUUF",
];

/// Configurable execution ceilings preventing guest infinite loops and method floods in MME64.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TuringMmeLimits {
    /// Maximum 96-bit instructions executed in a single macro invocation.
    pub max_steps: u32,
    /// Maximum GPU engine methods emitted in a single macro invocation.
    pub max_emitted_methods: usize,
}

impl Default for TuringMmeLimits {
    fn default() -> Self {
        Self {
            max_steps: TURING_MME_DEFAULT_MAX_STEPS,
            max_emitted_methods: TURING_MME_DEFAULT_MAX_EMITTED_METHODS,
        }
    }
}

impl TuringMmeLimits {
    /// Validates that all MME64 ceilings are non-zero.
    pub const fn validate(self) -> Result<(), TuringMmeError> {
        if self.max_steps == 0 {
            return Err(TuringMmeError::InvalidLimit("max_steps must be > 0"));
        }
        if self.max_emitted_methods == 0 {
            return Err(TuringMmeError::InvalidLimit(
                "max_emitted_methods must be > 0",
            ));
        }
        Ok(())
    }
}

/// Deterministic execution and fault counters owned by [`TuringMmeInterpreter`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TuringMmeCounters {
    /// Successful MME64 macro invocations completed.
    pub macros_executed: u64,
    /// Total 96-bit MME64 instructions stepped.
    pub steps_executed: u64,
    /// Total GPU engine methods emitted.
    pub methods_emitted: u64,
    /// Total FIFO DMA reads (`op 7`, `x==0x1000 && y==1`) completed.
    pub fifo_dma_reads: u64,
    /// Invocations aborted due to exceeding [`TuringMmeLimits::max_steps`].
    pub step_budget_exceeded: u64,
    /// Invocations aborted due to exceeding [`TuringMmeLimits::max_emitted_methods`].
    pub emitted_method_budget_exceeded: u64,
    /// Total malformed uploads or execution faults rejected.
    pub errors_rejected: u64,
}

/// Fail-closed error returned by the Turing/Ampere MME64 loader and interpreter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TuringMmeError {
    /// Caller supplied an invalid [`TuringMmeLimits`] configuration.
    InvalidLimit(&'static str),
    /// Unrecognized upload method word offset (not one of `0x0045..=0x0048`).
    UnsupportedUploadMethod(u16),
    /// Instruction RAM pointer exceeded [`TURING_MME_MAX_INSTRUCTIONS`].
    InstructionRamOutOfBounds(usize),
    /// Macro slot index exceeded [`TURING_MME_MACRO_COUNT`].
    MacroIndexOutOfBounds(u16),
    /// Requested macro slot has no bound start PC.
    MacroNotLoaded(usize),
    /// The macro reads a register whose value is not known yet ([`MmeRegisterFile::is_known`]).
    ValueNotKnown {
        /// The register.
        method: u16,
    },
    /// Program counter fell outside uploaded instruction RAM.
    InstructionOutsideRam {
        /// Faulting program counter.
        pc: u32,
        /// Available instruction count.
        instruction_count: usize,
    },
    /// Macro attempted to pull more parameter words than available in the active FIFO.
    ParameterFifoUnderflow,
    /// Macro read a GPR (`r0..r23`) before writing it in the current invocation.
    UninitializedRegisterRead(u8),
    /// Source register index was `30` or `31`.
    InvalidSourceRegister(u8),
    /// Destination register index exceeded `24` (`0..24` = GPR, `24` = discard).
    InvalidDestinationRegister(u8),
    /// Output method/emit selector was reserved (`7` or `11..=15`).
    InvalidOutputSelector(u8),
    /// Extended operation (`op 7`) received unsupported `(x, y)` operands.
    UnsupportedExtendedOp {
        /// `src_a` operand value.
        x: u32,
        /// `src_b` operand value.
        y: u32,
    },
    /// FIFO DMA word count (`method 0x158`) exceeded [`TURING_MME_DMA_FIFO_WORDS`].
    FifoDmaLengthOutOfBounds(u32),
    /// FIFO DMA guest memory read failed or no [`GpuMemoryReader`] was attached.
    FifoDmaReadFailed {
        /// Target 40-bit GPU VA.
        address: u64,
        /// Word count requested.
        words: usize,
    },
    /// Unsupported internal MME64 DMA method (`0x156`, `0x157`, `0x159`, `0x15A`).
    UnsupportedDmaMethod(u16),
    /// `MERGE` (`op 16`) destination bit offset was `>= 32`.
    InvalidMergeDestination(u32),
    /// Nested `LOOP` or invalid loop body length (`imm < 2`).
    InvalidLoop {
        /// Active remaining loop iterations.
        loop_count: u32,
        /// Encoded loop immediate.
        imm: u32,
    },
    /// `DREAD` (`op 30`) or `DWRITE` (`op 31`) index exceeded [`TURING_MME_DRAM_WORDS`].
    DataRamOutOfBounds {
        /// Word index into Data RAM.
        index: u32,
        /// `true` for `DWRITE`, `false` for `DREAD`.
        is_write: bool,
    },
    /// Macro attempted to emit an engine method in the reserved macro range (`>= 0xE00`).
    UnsupportedEmittedMethod {
        /// Target method word offset.
        method: u16,
        /// Argument word.
        arg: u32,
    },
    /// Macro exceeded [`TuringMmeLimits::max_steps`].
    StepBudgetExceeded {
        /// Configured instruction ceiling.
        limit: u32,
    },
    /// Macro exceeded [`TuringMmeLimits::max_emitted_methods`].
    EmittedMethodBudgetExceeded {
        /// Configured emitted-method ceiling.
        limit: usize,
    },
}

impl fmt::Display for TuringMmeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimit(msg) => write!(f, "invalid Turing MME64 limit: {msg}"),
            Self::UnsupportedUploadMethod(m) => {
                write!(f, "unsupported Turing MME64 upload method 0x{m:04x}")
            }
            Self::InstructionRamOutOfBounds(idx) => {
                write!(f, "Turing MME64 instruction RAM index {idx} out of bounds")
            }
            Self::MacroIndexOutOfBounds(idx) => {
                write!(f, "Turing MME64 macro slot {idx} out of bounds")
            }
            Self::MacroNotLoaded(idx) => write!(f, "Turing MME64 macro slot {idx} is not loaded"),
            Self::ValueNotKnown { method } => {
                write!(
                    f,
                    "Turing MME64 reads register 0x{method:04x} before its value is known"
                )
            }
            Self::InstructionOutsideRam {
                pc,
                instruction_count,
            } => write!(
                f,
                "Turing MME64 pc 0x{pc:x} outside uploaded RAM ({instruction_count} instructions)"
            ),
            Self::ParameterFifoUnderflow => write!(f, "Turing MME64 parameter FIFO underflow"),
            Self::UninitializedRegisterRead(r) => {
                write!(f, "Turing MME64 uninitialized register r{r} read")
            }
            Self::InvalidSourceRegister(r) => write!(f, "Turing MME64 invalid source register {r}"),
            Self::InvalidDestinationRegister(r) => {
                write!(f, "Turing MME64 invalid destination register {r}")
            }
            Self::InvalidOutputSelector(sel) => {
                write!(f, "Turing MME64 invalid output selector {sel}")
            }
            Self::UnsupportedExtendedOp { x, y } => {
                write!(
                    f,
                    "Turing MME64 unsupported extended op x=0x{x:x}, y=0x{y:x}"
                )
            }
            Self::FifoDmaLengthOutOfBounds(len) => {
                write!(f, "Turing MME64 FIFO DMA length {len} out of bounds")
            }
            Self::FifoDmaReadFailed { address, words } => {
                write!(
                    f,
                    "Turing MME64 FIFO DMA read failed at va=0x{address:x} ({words} words)"
                )
            }
            Self::UnsupportedDmaMethod(m) => {
                write!(f, "Turing MME64 unsupported internal DMA method 0x{m:04x}")
            }
            Self::InvalidMergeDestination(dst) => {
                write!(f, "Turing MME64 invalid merge destination bit {dst}")
            }
            Self::InvalidLoop { loop_count, imm } => {
                write!(
                    f,
                    "Turing MME64 invalid loop (active_count={loop_count}, imm={imm})"
                )
            }
            Self::DataRamOutOfBounds { index, is_write } => {
                let kind = if *is_write { "write" } else { "read" };
                write!(
                    f,
                    "Turing MME64 Data RAM {kind} index {index} out of bounds"
                )
            }
            Self::UnsupportedEmittedMethod { method, arg } => {
                write!(
                    f,
                    "Turing MME64 unsupported emitted method 0x{method:04x} (arg=0x{arg:08x})"
                )
            }
            Self::StepBudgetExceeded { limit } => {
                write!(f, "Turing MME64 step budget exceeded (limit {limit})")
            }
            Self::EmittedMethodBudgetExceeded { limit } => {
                write!(
                    f,
                    "Turing MME64 emitted method budget exceeded (limit {limit})"
                )
            }
        }
    }
}

impl std::error::Error for TuringMmeError {}

/// Precomputed fast-path flags on a decoded [`TuringMmeInstruction`].
const FLAG_LANE0_ZERO_NOP: u8 = 1 << 0;
const FLAG_LANE1_ZERO_NOP: u8 = 1 << 1;
const FLAG_HAS_OUT0: u8 = 1 << 2;
const FLAG_HAS_OUT1: u8 = 1 << 3;
const FLAG_HAS_ANY_OUT: u8 = FLAG_HAS_OUT0 | FLAG_HAS_OUT1;

/// Decoded 96-bit Turing/Ampere MME64 dual-issue VLIW instruction (`macro_turing.h:73-123`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TuringMmeInstruction {
    /// 16-bit immediates for ALU lanes `[0, 1]`.
    pub imm: [u32; 2],
    /// Sign-extended 16-bit immediates for ALU lanes `[0, 1]`.
    pub imm_sext: [u32; 2],
    /// 5-bit ALU opcodes for lanes `[0, 1]`.
    pub op: [u8; 2],
    /// 5-bit destination registers (`0..24` = GPR, `24` = discard) for lanes `[0, 1]`.
    pub dst: [u8; 2],
    /// 5-bit `src_a` register/special selectors for lanes `[0, 1]`.
    pub src_a: [u8; 2],
    /// 5-bit `src_b` register/special selectors for lanes `[0, 1]`.
    pub src_b: [u8; 2],
    /// 3-bit method-address output selectors for output slots `[0, 1]`.
    pub out_method: [u8; 2],
    /// 4-bit emit-value output selectors for output slots `[0, 1]`.
    pub out_emit: [u8; 2],
    /// Precomputed 4-bit enable masks `[when_pred_zero, when_pred_nonzero]` over `(alu0, alu1, out0, out1)`.
    pub predicate_masks: [u8; 2],
    /// 5-bit predicate register selector.
    pub pred_reg: u8,
    /// 2-bit bitmask of parameter FIFO loads (`bit 0` => `load[0]`, `bit 1` => `load[1]`).
    pub load_mask: u8,
    /// Precomputed NOP/output fast-path flags (`FLAG_*`).
    pub flags: u8,
    /// `true` when predicate mode `!= 0`.
    pub predicated: bool,
    /// Delay-slot termination flag (`bit 0` of the 96-bit instruction).
    pub end_next: bool,
}

impl Default for TuringMmeInstruction {
    fn default() -> Self {
        Self::decode([0, 0, 0])
    }
}

/// Extracts `count` bits (`1..=16`) starting at bit `low` from a 96-bit big-word-ordered instruction.
const fn extract_bits_96(bits: [u32; 3], low: u32, count: u32) -> u32 {
    let word_idx = low / 32;
    let bit_off = low % 32;
    let value = match word_idx {
        0 => (bits[0] as u64) | ((bits[1] as u64) << 32),
        1 => (bits[1] as u64) | ((bits[2] as u64) << 32),
        _ => bits[2] as u64,
    };
    let mask = 1_u64.wrapping_shl(count).wrapping_sub(1);
    let extracted = value.wrapping_shr(bit_off) & mask;
    let [b0, b1, b2, b3, _, _, _, _] = extracted.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

const fn at2<T: Copy>(arr: [T; 2], lane: usize) -> T {
    if lane == 0 { arr[0] } else { arr[1] }
}

const fn predicate_mode_pattern(mode: u32) -> [u8; 4] {
    match mode {
        0 => PREDICATE_MODES[0],
        1 => PREDICATE_MODES[1],
        2 => PREDICATE_MODES[2],
        3 => PREDICATE_MODES[3],
        4 => PREDICATE_MODES[4],
        5 => PREDICATE_MODES[5],
        6 => PREDICATE_MODES[6],
        7 => PREDICATE_MODES[7],
        8 => PREDICATE_MODES[8],
        9 => PREDICATE_MODES[9],
        10 => PREDICATE_MODES[10],
        11 => PREDICATE_MODES[11],
        12 => PREDICATE_MODES[12],
        13 => PREDICATE_MODES[13],
        14 => PREDICATE_MODES[14],
        _ => PREDICATE_MODES[15],
    }
}

const fn at4(arr: [u8; 4], idx: usize) -> u8 {
    match idx {
        0 => arr[0],
        1 => arr[1],
        2 => arr[2],
        _ => arr[3],
    }
}

const fn u32_to_u8_low(val: u32) -> u8 {
    let [b0, _, _, _] = val.to_le_bytes();
    b0
}

const fn sign_extend_16(raw: u32) -> u32 {
    let [b0, b1, _, _] = raw.to_le_bytes();
    let signed = i16::from_le_bytes([b0, b1]) as i32;
    signed.cast_unsigned()
}

impl TuringMmeInstruction {
    /// Decodes a 96-bit Turing/Ampere MME64 instruction from 3 uploaded `u32` words
    /// (`[word0, word1, word2]` in big-word order: `word2` holds bits `[0..32)`, `word0` holds `[64..96)`).
    #[must_use]
    pub const fn decode(code: [u32; 3]) -> Self {
        let bits = [code[2], code[1], code[0]];
        let imm = [extract_bits_96(bits, 30, 16), extract_bits_96(bits, 66, 16)];
        let op = [
            u32_to_u8_low(extract_bits_96(bits, 10, 5)),
            u32_to_u8_low(extract_bits_96(bits, 46, 5)),
        ];
        let dst = [
            u32_to_u8_low(extract_bits_96(bits, 15, 5)),
            u32_to_u8_low(extract_bits_96(bits, 51, 5)),
        ];
        let src_a = [
            u32_to_u8_low(extract_bits_96(bits, 20, 5)),
            u32_to_u8_low(extract_bits_96(bits, 56, 5)),
        ];
        let src_b = [
            u32_to_u8_low(extract_bits_96(bits, 25, 5)),
            u32_to_u8_low(extract_bits_96(bits, 61, 5)),
        ];
        let out_method = [
            u32_to_u8_low(extract_bits_96(bits, 82, 3)),
            u32_to_u8_low(extract_bits_96(bits, 89, 3)),
        ];
        let out_emit = [
            u32_to_u8_low(extract_bits_96(bits, 85, 4)),
            u32_to_u8_low(extract_bits_96(bits, 92, 4)),
        ];
        let pred_reg = u32_to_u8_low(extract_bits_96(bits, 5, 5));
        let pred_mode = extract_bits_96(bits, 1, 4);
        let predicated = pred_mode != 0;
        let end_next = extract_bits_96(bits, 0, 1) != 0;

        let mode_pattern = predicate_mode_pattern(pred_mode);
        let mut mask_false = 0_u8;
        let mut mask_true = 0_u8;
        let mut lane = 0_usize;
        while lane < 4 {
            let ch = at4(mode_pattern, lane);
            if ch != b'F' {
                mask_false |= 1_u8 << lane;
            }
            if ch != b'T' {
                mask_true |= 1_u8 << lane;
            }
            lane = lane.wrapping_add(1);
        }

        let mut load_mask = 0_u8;
        let mut load_lane = 0_u8;
        while load_lane < 2 {
            let reg = 28_u8.wrapping_add(load_lane);
            let out = 3_u8.wrapping_add(load_lane);
            if pred_reg == reg
                || src_a[0] == reg
                || src_a[1] == reg
                || src_b[0] == reg
                || src_b[1] == reg
                || out_method[0] == out
                || out_method[1] == out
                || out_emit[0] == out
                || out_emit[1] == out
            {
                load_mask |= 1_u8 << load_lane;
            }
            load_lane = load_lane.wrapping_add(1);
        }

        let imm_sext = [sign_extend_16(imm[0]), sign_extend_16(imm[1])];
        let mut flags = 0_u8;
        if op[0] == 0 && src_a[0] == 24 && src_b[0] == 24 && dst[0] == 24 {
            flags |= FLAG_LANE0_ZERO_NOP;
        }
        if op[1] == 0 && src_a[1] == 24 && src_b[1] == 24 && dst[1] == 24 {
            flags |= FLAG_LANE1_ZERO_NOP;
        }
        if out_method[0] != 0 || out_emit[0] != 0 {
            flags |= FLAG_HAS_OUT0;
        }
        if out_method[1] != 0 || out_emit[1] != 0 {
            flags |= FLAG_HAS_OUT1;
        }

        Self {
            imm,
            imm_sext,
            op,
            dst,
            src_a,
            src_b,
            out_method,
            out_emit,
            predicate_masks: [mask_false, mask_true],
            pred_reg,
            load_mask,
            flags,
            predicated,
            end_next,
        }
    }
}

static NEXT_MME_SNAPSHOT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Default)]
struct GlobalTuringMmeDiag {
    hle_hits: u64,
    memo_hits: u64,
    bytecode_runs: u64,
    bytecode_steps: u64,
    /// `(bytecode_hash, start_pc) -> (calls, steps)` for unmatched Turing MME64 bytecode runs.
    by_hash: std::collections::HashMap<(u64, u32), (u64, u64)>,
}

static GLOBAL_TURING_MME_DIAG: std::sync::OnceLock<std::sync::Mutex<GlobalTuringMmeDiag>> =
    std::sync::OnceLock::new();

fn global_turing_mme_diag_lock() -> &'static std::sync::Mutex<GlobalTuringMmeDiag> {
    GLOBAL_TURING_MME_DIAG.get_or_init(|| std::sync::Mutex::new(GlobalTuringMmeDiag::default()))
}

/// Formats cumulative Turing MME64 HLE/memo/bytecode stats and top-8 bytecode-fallback macro hashes.
#[must_use]
pub fn format_global_turing_mme_diag() -> Option<String> {
    let guard = global_turing_mme_diag_lock().lock().ok()?;
    if guard.hle_hits == 0 && guard.memo_hits == 0 && guard.bytecode_runs == 0 {
        return None;
    }
    let mut top: Vec<(u64, u32, u64, u64)> = guard
        .by_hash
        .iter()
        .map(|(&(h, pc), &(c, s))| (h, pc, c, s))
        .collect();
    top.sort_unstable_by(|a, b| b.3.cmp(&a.3).then_with(|| b.2.cmp(&a.2)));
    let mut out = format!(
        "hle={} memo={} bc={} bc_steps={} top=[",
        guard.hle_hits, guard.memo_hits, guard.bytecode_runs, guard.bytecode_steps
    );
    for (i, (h, pc, c, s)) in top.into_iter().take(8).enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let avg = s.checked_div(c).unwrap_or(0);
        let _ = std::fmt::Write::write_fmt(
            &mut out,
            format_args!("0x{h:016x}@pc0x{pc:x}:{c}x/{s}st({avg})"),
        );
    }
    out.push(']');
    Some(out)
}

#[derive(Debug, Clone)]
struct TuringMmeLocalDiag {
    hle_hits: u64,
    memo_hits: u64,
    bytecode_runs: u64,
    bytecode_steps: u64,
    pending_flushes: u32,
    slot_calls: Box<[u64]>,
    slot_steps: Box<[u64]>,
    slot_hashes: Box<[u64]>,
    slot_pcs: Box<[u32]>,
}

impl Default for TuringMmeLocalDiag {
    fn default() -> Self {
        Self {
            hle_hits: 0,
            memo_hits: 0,
            bytecode_runs: 0,
            bytecode_steps: 0,
            pending_flushes: 0,
            slot_calls: vec![0_u64; TURING_MME_MACRO_COUNT].into_boxed_slice(),
            slot_steps: vec![0_u64; TURING_MME_MACRO_COUNT].into_boxed_slice(),
            slot_hashes: vec![0_u64; TURING_MME_MACRO_COUNT].into_boxed_slice(),
            slot_pcs: vec![0_u32; TURING_MME_MACRO_COUNT].into_boxed_slice(),
        }
    }
}

impl TuringMmeLocalDiag {
    #[cold]
    fn flush_to_global(&mut self) {
        if self.hle_hits == 0 && self.memo_hits == 0 && self.bytecode_runs == 0 {
            return;
        }
        if let Ok(mut g) = global_turing_mme_diag_lock().lock() {
            g.hle_hits = g.hle_hits.saturating_add(self.hle_hits);
            g.memo_hits = g.memo_hits.saturating_add(self.memo_hits);
            g.bytecode_runs = g.bytecode_runs.saturating_add(self.bytecode_runs);
            g.bytecode_steps = g.bytecode_steps.saturating_add(self.bytecode_steps);
            for i in 0..TURING_MME_MACRO_COUNT {
                let calls = self.slot_calls.get(i).copied().unwrap_or(0);
                if calls > 0 {
                    let steps = self.slot_steps.get(i).copied().unwrap_or(0);
                    let hash = self.slot_hashes.get(i).copied().unwrap_or(0);
                    let pc = self.slot_pcs.get(i).copied().unwrap_or(0);
                    let entry = g.by_hash.entry((hash, pc)).or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(calls);
                    entry.1 = entry.1.saturating_add(steps);
                    if let Some(s) = self.slot_calls.get_mut(i) {
                        *s = 0;
                    }
                    if let Some(s) = self.slot_steps.get_mut(i) {
                        *s = 0;
                    }
                }
            }
        }
        self.hle_hits = 0;
        self.memo_hits = 0;
        self.bytecode_runs = 0;
        self.bytecode_steps = 0;
        self.pending_flushes = 0;
    }

    #[inline]
    fn maybe_flush(&mut self) {
        self.pending_flushes = self.pending_flushes.wrapping_add(1);
        if self.pending_flushes >= 4096 {
            self.flush_to_global();
        }
    }

    #[inline]
    fn note_bytecode(&mut self, macro_index: usize, hash: u64, pc: u32, steps: u64) {
        self.bytecode_runs = self.bytecode_runs.saturating_add(1);
        self.bytecode_steps = self.bytecode_steps.saturating_add(steps);
        if let Some(c) = self.slot_calls.get_mut(macro_index) {
            *c = c.saturating_add(1);
        }
        if let Some(s) = self.slot_steps.get_mut(macro_index) {
            *s = s.saturating_add(steps);
        }
        if let Some(h) = self.slot_hashes.get_mut(macro_index) {
            *h = hash;
        }
        if let Some(p) = self.slot_pcs.get_mut(macro_index) {
            *p = pc;
        }
        self.maybe_flush();
    }
}

impl Drop for TuringMmeLocalDiag {
    fn drop(&mut self) {
        self.flush_to_global();
    }
}

/// Immutable snapshot of a [`TuringMmeProgramStore`] cached lock-free by engines.
#[derive(Debug)]
pub struct TuringMmeProgramSnapshot {
    snapshot_id: u64,
    decoded: Box<[TuringMmeInstruction]>,
    positions: [Option<u32>; TURING_MME_MACRO_COUNT],
    macro_has_state_read: [bool; TURING_MME_MACRO_COUNT],
    macro_has_dram_read: [bool; TURING_MME_MACRO_COUNT],
    macro_hle: [NativeMacroHleId; TURING_MME_MACRO_COUNT],
    macro_hashes: [u64; TURING_MME_MACRO_COUNT],
}

impl TuringMmeProgramSnapshot {
    #[inline]
    pub(crate) fn macro_hle(&self, macro_index: usize) -> NativeMacroHleId {
        self.macro_hle
            .get(macro_index)
            .copied()
            .unwrap_or(NativeMacroHleId::None)
    }

    #[inline]
    #[must_use]
    pub fn macro_start_pc(&self, macro_index: usize) -> Option<u32> {
        self.positions.get(macro_index).copied().flatten()
    }

    #[inline]
    #[must_use]
    pub fn decoded_instructions(&self) -> &[TuringMmeInstruction] {
        &self.decoded
    }

    /// Whether the macro may read a register of its engine.
    #[inline]
    pub(crate) fn macro_reads_state(&self, macro_index: usize) -> bool {
        self.macro_has_state_read
            .get(macro_index)
            .copied()
            .unwrap_or(true)
    }

    /// Whether the macro may read Turing MME64 Data RAM (`op == 30`, `DREAD`).
    #[inline]
    pub(crate) fn macro_reads_dram(&self, macro_index: usize) -> bool {
        self.macro_has_dram_read
            .get(macro_index)
            .copied()
            .unwrap_or(true)
    }

    fn from_store(store: &TuringMmeProgramStore) -> Self {
        let mut macro_has_state_read = [false; TURING_MME_MACRO_COUNT];
        let mut macro_has_dram_read = [false; TURING_MME_MACRO_COUNT];
        let mut macro_hle = [NativeMacroHleId::None; TURING_MME_MACRO_COUNT];
        let mut macro_hashes = [0_u64; TURING_MME_MACRO_COUNT];
        for (slot_idx, pos_opt) in store.positions.iter().enumerate() {
            if let Some(start_pc) = *pos_opt {
                let (reads_state, reads_dram) =
                    macro_reaches_reads(&store.decoded, start_pc, store.state_read_count > 0);
                if let Some(flag) = macro_has_state_read.get_mut(slot_idx) {
                    *flag = reads_state;
                }
                if let Some(flag) = macro_has_dram_read.get_mut(slot_idx) {
                    *flag = reads_dram;
                }
                let hash = hash_turing_macro(&store.code_ram, start_pc);
                if let Some(h_slot) = macro_hashes.get_mut(slot_idx) {
                    *h_slot = hash;
                }
                if let Some(hle_slot) = macro_hle.get_mut(slot_idx) {
                    *hle_slot = match_turing_macro_hash(hash);
                }
            }
        }
        Self {
            snapshot_id: NEXT_MME_SNAPSHOT_ID.fetch_add(1, Ordering::Relaxed),
            decoded: store.decoded.clone(),
            positions: store.positions,
            macro_has_state_read,
            macro_has_dram_read,
            macro_hle,
            macro_hashes,
        }
    }
}

/// Conservative reachability check for whether any instruction reachable from `start_pc`
/// executes `STATE` (`op == 22`) or `DREAD` (`op == 30`), accounting for branches, loops,
/// and delay slots.
fn macro_reaches_reads(
    instructions: &[TuringMmeInstruction],
    start_pc: u32,
    check_state: bool,
) -> (bool, bool) {
    const WORDS: usize = TURING_MME_MAX_INSTRUCTIONS / 64;
    let mut visited_normal = [0_u64; WORDS];
    let mut visited_delay = [0_u64; WORDS];
    let mut worklist: Vec<(u32, bool)> = Vec::with_capacity(32);
    let mut has_state = false;
    let mut has_dram = false;
    worklist.push((start_pc, false));
    while let Some((pc, is_delay)) = worklist.pop() {
        let idx = pc as usize;
        let Some(&inst) = instructions.get(idx) else {
            continue;
        };
        let word_idx = idx >> 6;
        let bit = 1_u64 << (idx & 63);
        let visited = if is_delay {
            &mut visited_delay
        } else {
            &mut visited_normal
        };
        let Some(slot) = visited.get_mut(word_idx) else {
            continue;
        };
        if (*slot & bit) != 0 {
            continue;
        }
        *slot |= bit;
        if check_state && (inst.op[0] == 22 || inst.op[1] == 22) {
            has_state = true;
        }
        if inst.op[0] == 30 || inst.op[1] == 30 {
            has_dram = true;
        }
        if (has_state || !check_state) && has_dram {
            return (has_state, has_dram);
        }
        if is_delay {
            continue;
        }
        let jump = |lane: usize| {
            let imm = at2(inst.imm, lane);
            let offset = (imm.wrapping_shl(19).cast_signed()) >> 19;
            let jumps = matches!(at2(inst.op, lane), 25..=29) && offset != -4096;
            jumps.then_some((offset, (imm & 0x4000) != 0))
        };
        // One lane may cancel the end and the other one tell where to go on.
        let goes_on = (0..2).any(|lane| jump(lane).is_some_and(|(_, cancels_end)| cancels_end));
        worklist.push((pc.wrapping_add(1), inst.end_next));
        let next_is_delay = inst.end_next && !goes_on;
        for lane in 0..2_usize {
            let op_l = at2(inst.op, lane);
            let imm_l = at2(inst.imm, lane);
            match op_l {
                23 => {
                    worklist.push((pc.wrapping_add(imm_l), next_is_delay));
                }
                24 => {
                    worklist.push((pc.wrapping_add(imm_l & 0x7FFF), next_is_delay));
                }
                _ => {
                    if let Some((offset, _)) = jump(lane) {
                        let target = pc.cast_signed().wrapping_add(offset).cast_unsigned();
                        worklist.push((target, next_is_delay));
                    }
                }
            }
        }
    }
    (has_state, has_dram)
}

/// Pure Turing/Ampere MME64 program RAM (`0x1000` 96-bit instructions) and macro entry-point table.
#[derive(Debug, Clone)]
pub struct TuringMmeProgramStore {
    code_ram: Box<[u32]>,
    decoded: Box<[TuringMmeInstruction]>,
    positions: [Option<u32>; TURING_MME_MACRO_COUNT],
    write_offset: usize,
    start_address_ptr: usize,
    code_generation: u64,
    state_read_count: usize,
    cached_snapshot: Option<Arc<TuringMmeProgramSnapshot>>,
}

impl Default for TuringMmeProgramStore {
    fn default() -> Self {
        Self::new()
    }
}

/// The program that the guest loaded, as words. The decoded form comes from them.
impl SaveState for TuringMmeProgramStore {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.code_ram.save(w)?;
        self.positions.save(w)?;
        self.write_offset.save(w)?;
        self.start_address_ptr.save(w)
    }

    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let mut store = Self::new();
        store.restore(r)?;
        Ok(store)
    }

    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        let words = Vec::<u32>::load(r)?;
        if words.len() != self.code_ram.len() {
            return Err(StateError::Value("macros of the engines of Ampere"));
        }
        self.write_offset = 0;
        for word in words {
            self.push_instruction_word(word)
                .map_err(|_| StateError::Value("macros of the engines of Ampere"))?;
        }
        self.positions.restore(r)?;
        self.write_offset.restore(r)?;
        self.start_address_ptr.restore(r)
    }
}

impl TuringMmeProgramStore {
    /// Creates a zeroed Turing MME64 instruction RAM and empty macro table.
    #[must_use]
    pub fn new() -> Self {
        Self {
            code_ram: vec![0_u32; TURING_MME_CODE_WORDS].into_boxed_slice(),
            decoded: vec![TuringMmeInstruction::default(); TURING_MME_MAX_INSTRUCTIONS]
                .into_boxed_slice(),
            positions: [None; TURING_MME_MACRO_COUNT],
            write_offset: 0,
            start_address_ptr: 0,
            code_generation: 0,
            state_read_count: 0,
            cached_snapshot: None,
        }
    }

    /// Returns a cached immutable snapshot of the decoded instructions and macro table.
    pub fn snapshot(&mut self) -> Arc<TuringMmeProgramSnapshot> {
        if let Some(ref snap) = self.cached_snapshot {
            return Arc::clone(snap);
        }
        let snap = Arc::new(TuringMmeProgramSnapshot::from_store(self));
        self.cached_snapshot = Some(Arc::clone(&snap));
        snap
    }

    /// Returns the monotonic generation bumped on every instruction word write.
    #[must_use]
    pub const fn code_generation(&self) -> u64 {
        self.code_generation
    }

    /// Returns the bound start instruction PC for `macro_index`, if loaded.
    #[must_use]
    pub fn macro_start_pc(&self, macro_index: usize) -> Option<u32> {
        self.positions.get(macro_index).copied().flatten()
    }

    /// Returns the decoded instruction slice (`TURING_MME_MAX_INSTRUCTIONS` entries).
    #[must_use]
    pub fn decoded_instructions(&self) -> &[TuringMmeInstruction] {
        &self.decoded
    }

    /// Processes one of the four `LOAD_MME_*` upload methods (`0x0045..=0x0048`).
    ///
    /// On Turing/Ampere, `LOAD_MME_INSTRUCTION_RAM_POINTER` (`0x0045`) specifies an instruction
    /// index (`0..0x1000`) which maps to word offset `arg * 3` (`macro.h:244`).
    pub fn write_upload_method(&mut self, method: u16, arg: u32) -> Result<(), TuringMmeError> {
        match method {
            LOAD_MME_INSTRUCTION_RAM_POINTER => self.set_instruction_ptr(arg),
            LOAD_MME_INSTRUCTION_RAM => self.push_instruction_word(arg),
            LOAD_MME_START_ADDRESS_RAM_POINTER => self.set_start_address_ptr(arg),
            LOAD_MME_START_ADDRESS_RAM => self.bind_start_address(arg),
            _ => Err(TuringMmeError::UnsupportedUploadMethod(method)),
        }
    }

    /// Sets the instruction upload cursor to instruction index `arg` (word offset `arg * 3`).
    pub fn set_instruction_ptr(&mut self, arg: u32) -> Result<(), TuringMmeError> {
        let inst_idx = usize::try_from(arg)
            .map_err(|_| TuringMmeError::InstructionRamOutOfBounds(usize::MAX))?;
        if inst_idx >= TURING_MME_MAX_INSTRUCTIONS {
            return Err(TuringMmeError::InstructionRamOutOfBounds(inst_idx));
        }
        self.write_offset = inst_idx.wrapping_mul(3);
        Ok(())
    }

    /// Appends one 32-bit word into MME64 instruction RAM and updates the decoded instruction cache.
    pub fn push_instruction_word(&mut self, arg: u32) -> Result<(), TuringMmeError> {
        let Some(slot) = self.code_ram.get_mut(self.write_offset) else {
            return Err(TuringMmeError::InstructionRamOutOfBounds(
                self.write_offset / 3,
            ));
        };
        let inst_idx = self.write_offset / 3;
        *slot = arg;
        self.write_offset = self.write_offset.saturating_add(1);

        let word_base = inst_idx.wrapping_mul(3);
        let triple = [
            self.code_ram.get(word_base).copied().unwrap_or(0),
            self.code_ram
                .get(word_base.wrapping_add(1))
                .copied()
                .unwrap_or(0),
            self.code_ram
                .get(word_base.wrapping_add(2))
                .copied()
                .unwrap_or(0),
        ];
        if let Some(decoded_slot) = self.decoded.get_mut(inst_idx) {
            let old_state_read = decoded_slot.op[0] == 22 || decoded_slot.op[1] == 22;
            let next_inst = TuringMmeInstruction::decode(triple);
            let new_state_read = next_inst.op[0] == 22 || next_inst.op[1] == 22;
            if old_state_read && !new_state_read {
                self.state_read_count = self.state_read_count.saturating_sub(1);
            } else if !old_state_read && new_state_read {
                self.state_read_count = self.state_read_count.saturating_add(1);
            }
            *decoded_slot = next_inst;
        }
        self.cached_snapshot = None;
        self.code_generation = self.code_generation.saturating_add(1);
        Ok(())
    }

    /// Sets the start-address RAM write cursor (`0..128`).
    pub fn set_start_address_ptr(&mut self, arg: u32) -> Result<(), TuringMmeError> {
        let idx = u16::try_from(arg).unwrap_or(u16::MAX);
        if usize::from(idx) >= TURING_MME_MACRO_COUNT {
            return Err(TuringMmeError::MacroIndexOutOfBounds(idx));
        }
        self.start_address_ptr = usize::from(idx);
        Ok(())
    }

    /// Binds instruction PC `arg` (`0..0x1000`) to the current start-address slot and advances cursor.
    pub fn bind_start_address(&mut self, arg: u32) -> Result<(), TuringMmeError> {
        let ptr_u16 = u16::try_from(self.start_address_ptr).unwrap_or(u16::MAX);
        let Some(slot) = self.positions.get_mut(self.start_address_ptr) else {
            return Err(TuringMmeError::MacroIndexOutOfBounds(ptr_u16));
        };
        let start = usize::try_from(arg)
            .map_err(|_| TuringMmeError::InstructionRamOutOfBounds(usize::MAX))?;
        if start >= TURING_MME_MAX_INSTRUCTIONS {
            return Err(TuringMmeError::InstructionRamOutOfBounds(start));
        }
        *slot = Some(arg);
        self.cached_snapshot = None;
        self.start_address_ptr = self.start_address_ptr.saturating_add(1);
        Ok(())
    }
}

/// Shareable TSG-scoped MME64 program RAM & start-address context shared between Ampere 3D
/// (`0xC797`) and Ampere Compute (`0xC7C0`) channels bound to the same TSG (`macro.h:270-280`).
///
/// Compute channels execute against the shared 3D program store until Compute explicitly uploads
/// its own macros (`0x0045` / `0x0047`), matching `Vibeden/src/video_core/engines/kepler_compute.cpp:206-210`.
#[derive(Debug)]
pub struct TuringMmeSharedContext {
    graphics: TuringMmeProgramStore,
    compute: TuringMmeProgramStore,
    compute_uploaded: bool,
    version: Arc<AtomicU64>,
}

impl Default for TuringMmeSharedContext {
    fn default() -> Self {
        Self::new()
    }
}

impl SaveState for TuringMmeSharedContext {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.graphics.save(w)?;
        self.compute.save(w)?;
        self.compute_uploaded.save(w)
    }

    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let mut context = Self::new();
        context.restore(r)?;
        Ok(context)
    }

    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        self.graphics.restore(r)?;
        self.compute.restore(r)?;
        self.compute_uploaded.restore(r)?;
        self.version.fetch_add(1, Ordering::Release);
        Ok(())
    }
}

impl TuringMmeSharedContext {
    /// Creates a new TSG-scoped shared MME64 context.
    #[must_use]
    pub fn new() -> Self {
        Self {
            graphics: TuringMmeProgramStore::new(),
            compute: TuringMmeProgramStore::new(),
            compute_uploaded: false,
            version: Arc::new(AtomicU64::new(1)),
        }
    }

    /// Creates a new `Arc<Mutex<TuringMmeSharedContext>>` ready to attach across channels in a TSG.
    #[must_use]
    pub fn new_shared() -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self::new()))
    }

    /// Returns the shared monotonic version counter bumped on any graphics or compute store write.
    #[must_use]
    pub fn version_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.version)
    }

    /// Returns the current store version and a cached immutable snapshot of the 3D store.
    pub fn graphics_snapshot(&mut self) -> (u64, Arc<TuringMmeProgramSnapshot>) {
        let ver = self.version.load(Ordering::Acquire);
        (ver, self.graphics.snapshot())
    }

    /// Returns the current store version and a cached immutable snapshot of the active Compute store.
    pub fn compute_snapshot(&mut self) -> (u64, Arc<TuringMmeProgramSnapshot>) {
        let ver = self.version.load(Ordering::Acquire);
        let snap = if self.compute_uploaded {
            self.compute.snapshot()
        } else {
            self.graphics.snapshot()
        };
        (ver, snap)
    }

    /// Returns a shared reference to the 3D (`0xC797`) MME64 program store.
    #[must_use]
    pub const fn graphics(&self) -> &TuringMmeProgramStore {
        &self.graphics
    }

    /// Returns a mutable reference to the 3D (`0xC797`) MME64 program store and bumps the shared version.
    pub fn graphics_mut(&mut self) -> &mut TuringMmeProgramStore {
        self.version.fetch_add(1, Ordering::Release);
        &mut self.graphics
    }

    /// Returns the active program store for Compute (`0xC7C0`): the dedicated compute store if
    /// Compute uploaded its own macros, otherwise the shared 3D (`0xC797`) store.
    #[must_use]
    pub const fn active_compute_store(&self) -> &TuringMmeProgramStore {
        if self.compute_uploaded {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// Applies an MME64 upload method (`0x0045..=0x0048`) originating from an Ampere Compute (`0xC7C0`) channel.
    pub fn write_compute_upload_method(
        &mut self,
        method: u16,
        arg: u32,
    ) -> Result<(), TuringMmeError> {
        if method == LOAD_MME_INSTRUCTION_RAM_POINTER
            || method == LOAD_MME_START_ADDRESS_RAM_POINTER
        {
            self.compute_uploaded = true;
        }
        self.version.fetch_add(1, Ordering::Release);
        self.compute.write_upload_method(method, arg)
    }

    /// Returns `true` if Compute (`0xC7C0`) has uploaded its own private macro table.
    #[must_use]
    pub const fn has_private_compute_macros(&self) -> bool {
        self.compute_uploaded
    }
}

/// Summary returned upon successful execution of a Turing MME64 macro invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TuringMmeExecReport {
    /// Final instruction PC where the macro stopped.
    pub pc: u32,
    /// Number of parameter FIFO words consumed across the macro.
    pub consumed_params: usize,
    /// Number of 96-bit instructions stepped.
    pub steps_executed: u32,
    /// Number of GPU engine methods emitted.
    pub methods_emitted: usize,
}

const MAX_MEMO_PARAMS: usize = 8;
const MAX_MEMO_DRAM_READS: usize = 32;
const MAX_MEMO_DRAM_WRITES: usize = 32;
const MAX_MEMO_METHODS: usize = 256;
const MAX_MEMO_ARENA_WORDS: usize = 262_144;
const MAX_MEMO_CHAIN_DEPTH: usize = 4;
const MEMO_HEADER_WORDS: usize = 9;

#[derive(Debug, Default, Clone)]
struct MemoHasher(u64);

impl Hasher for MemoHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(5) ^ u64::from(b);
            self.0 = self.0.wrapping_mul(0x517C_C1B7_2722_0A95);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
}

#[inline]
fn hash_memo_key(start_pc: u32, params: &[u32]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325_u64 ^ u64::from(start_pc);
    h = h.wrapping_mul(0x0000_0100_0000_01B3) ^ (params.len() as u64);
    for &w in params {
        h = (h ^ u64::from(w)).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Flat-arena memoization cache for pure (non-STATE, non-DMA) Turing MME64 macro invocations.
///
/// Every cached entry guards on exact `(start_pc, params, initial_dram_reads)` so replay is
/// bit-for-bit identical to running the interpreter, including across save-state restores.
#[derive(Debug, Clone)]
struct TuringMacroMemo {
    snapshot_id: u64,
    last_by_macro: [u32; TURING_MME_MACRO_COUNT],
    arena: Vec<u32>,
    buckets: HashMap<u64, u32, BuildHasherDefault<MemoHasher>>,
}

impl Default for TuringMacroMemo {
    fn default() -> Self {
        Self {
            snapshot_id: 0,
            last_by_macro: [u32::MAX; TURING_MME_MACRO_COUNT],
            arena: Vec::new(),
            buckets: HashMap::default(),
        }
    }
}

impl TuringMacroMemo {
    #[inline]
    fn sync_snapshot(&mut self, snapshot_id: u64) {
        if self.snapshot_id != snapshot_id {
            self.snapshot_id = snapshot_id;
            self.clear();
        }
    }

    fn clear(&mut self) {
        self.last_by_macro.fill(u32::MAX);
        self.arena.clear();
        self.buckets.clear();
    }

    #[inline]
    fn match_entry(&self, off: u32, start_pc: u32, params: &[u32], dram: &[u32]) -> Option<usize> {
        let base = off as usize;
        let hdr = self.arena.get(base..base.saturating_add(MEMO_HEADER_WORDS))?;
        if hdr[1] != start_pc || hdr[3] as usize != params.len() {
            return None;
        }
        let p_start = base.saturating_add(MEMO_HEADER_WORDS);
        let p_end = p_start.saturating_add(params.len());
        if self.arena.get(p_start..p_end)? != params {
            return None;
        }
        let read_count = hdr[6] as usize;
        let r_start = p_end;
        let r_end = r_start.saturating_add(read_count.saturating_mul(2));
        let reads = self.arena.get(r_start..r_end)?;
        for pair in reads.chunks_exact(2) {
            if dram.get(pair[0] as usize).copied() != Some(pair[1]) {
                return None;
            }
        }
        Some(base)
    }

    #[inline]
    fn lookup(
        &mut self,
        macro_index: usize,
        start_pc: u32,
        params: &[u32],
        dram: &[u32],
        limits: TuringMmeLimits,
    ) -> Option<(usize, u64)> {
        if let Some(&last_off) = self.last_by_macro.get(macro_index)
            && last_off != u32::MAX
            && let Some(base) = self.match_entry(last_off, start_pc, params, dram)
        {
            let hdr = self.arena.get(base..base.saturating_add(MEMO_HEADER_WORDS))?;
            if hdr[5] <= limits.max_steps && (hdr[8] as usize) <= limits.max_emitted_methods {
                return Some((base, 0));
            }
        }
        let key = hash_memo_key(start_pc, params);
        let mut cur = self.buckets.get(&key).copied().unwrap_or(u32::MAX);
        for _ in 0..MAX_MEMO_CHAIN_DEPTH {
            if cur == u32::MAX {
                break;
            }
            if let Some(base) = self.match_entry(cur, start_pc, params, dram) {
                let hdr = self.arena.get(base..base.saturating_add(MEMO_HEADER_WORDS))?;
                if hdr[5] <= limits.max_steps && (hdr[8] as usize) <= limits.max_emitted_methods {
                    if let Some(slot) = self.last_by_macro.get_mut(macro_index) {
                        *slot = cur;
                    }
                    return Some((base, key));
                }
            }
            cur = self.arena.get(cur as usize).copied().unwrap_or(u32::MAX);
        }
        None
    }

    #[inline]
    fn replay(
        &self,
        base: usize,
        dram: &mut [u32],
        out: &mut Vec<MmeEmittedMethod>,
    ) -> Option<TuringMmeExecReport> {
        let hdr = self.arena.get(base..base.saturating_add(MEMO_HEADER_WORDS))?;
        let end_pc = hdr[2];
        let param_count = hdr[3] as usize;
        let consumed_params = hdr[4] as usize;
        let steps_executed = hdr[5];
        let read_count = hdr[6] as usize;
        let write_count = hdr[7] as usize;
        let method_count = hdr[8] as usize;
        let w_start = base
            .saturating_add(MEMO_HEADER_WORDS)
            .saturating_add(param_count)
            .saturating_add(read_count.saturating_mul(2));
        let w_end = w_start.saturating_add(write_count.saturating_mul(2));
        let m_end = w_end.saturating_add(method_count.saturating_mul(2));
        let writes = self.arena.get(w_start..w_end)?;
        let methods = self.arena.get(w_end..m_end)?;
        for pair in writes.chunks_exact(2) {
            if let Some(slot) = dram.get_mut(pair[0] as usize) {
                *slot = pair[1];
            }
        }
        out.reserve(method_count);
        for pair in methods.chunks_exact(2) {
            let [m0, m1, _, _] = pair[0].to_le_bytes();
            out.push(MmeEmittedMethod {
                method: u16::from_le_bytes([m0, m1]),
                arg: pair[1],
            });
        }
        Some(TuringMmeExecReport {
            pc: end_pc,
            consumed_params,
            steps_executed,
            methods_emitted: method_count,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "inserts one flat memo entry into the arena without temporary Vecs"
    )]
    fn insert(
        &mut self,
        macro_index: usize,
        start_pc: u32,
        params: &[u32],
        report: TuringMmeExecReport,
        reads: &[(u32, u32)],
        writes: &[(u32, u32)],
        methods: &[MmeEmittedMethod],
    ) {
        let needed = MEMO_HEADER_WORDS
            .saturating_add(params.len())
            .saturating_add(reads.len().saturating_mul(2))
            .saturating_add(writes.len().saturating_mul(2))
            .saturating_add(methods.len().saturating_mul(2));
        if self.arena.len().saturating_add(needed) > MAX_MEMO_ARENA_WORDS {
            self.clear();
        }
        let Ok(off) = u32::try_from(self.arena.len()) else {
            return;
        };
        let key = hash_memo_key(start_pc, params);
        let prev_off = self.buckets.get(&key).copied().unwrap_or(u32::MAX);
        self.arena.reserve(needed);
        self.arena.push(prev_off);
        self.arena.push(start_pc);
        self.arena.push(report.pc);
        self.arena.push(u32::try_from(params.len()).unwrap_or(0));
        self.arena
            .push(u32::try_from(report.consumed_params).unwrap_or(0));
        self.arena.push(report.steps_executed);
        self.arena.push(u32::try_from(reads.len()).unwrap_or(0));
        self.arena.push(u32::try_from(writes.len()).unwrap_or(0));
        self.arena.push(u32::try_from(methods.len()).unwrap_or(0));
        self.arena.extend_from_slice(params);
        for &(idx, val) in reads {
            self.arena.push(idx);
            self.arena.push(val);
        }
        for &(idx, val) in writes {
            self.arena.push(idx);
            self.arena.push(val);
        }
        for m in methods {
            self.arena.push(u32::from(m.method));
            self.arena.push(m.arg);
        }
        self.buckets.insert(key, off);
        if let Some(slot) = self.last_by_macro.get_mut(macro_index) {
            *slot = off;
        }
    }
}

#[derive(Debug, Default, Clone)]
struct TuringMmeMemoRecorder {
    disabled: bool,
    reads: Vec<(u32, u32)>,
    writes: Vec<(u32, u32)>,
}

impl TuringMmeMemoRecorder {
    #[inline]
    fn reset(&mut self) {
        self.disabled = false;
        self.reads.clear();
        self.writes.clear();
    }

    #[inline]
    fn note_dram_read(&mut self, idx: u32, val: u32) {
        if self.disabled {
            return;
        }
        if self.writes.iter().any(|&(w, _)| w == idx) || self.reads.iter().any(|&(r, _)| r == idx) {
            return;
        }
        if self.reads.len() >= MAX_MEMO_DRAM_READS {
            self.disabled = true;
            return;
        }
        self.reads.push((idx, val));
    }

    #[inline]
    fn note_dram_write(&mut self, idx: u32, val: u32) {
        if self.disabled {
            return;
        }
        if let Some(slot) = self.writes.iter_mut().find(|(w, _)| *w == idx) {
            slot.1 = val;
            return;
        }
        if self.writes.len() >= MAX_MEMO_DRAM_WRITES {
            self.disabled = true;
            return;
        }
        self.writes.push((idx, val));
    }
}

/// Pure Turing/Ampere MME64 interpreter owning per-engine persistent Data RAM (`0xC00` words),
/// execution limits, and deterministic counters.
#[derive(Debug, Clone, viberden_state::SaveState)]
#[state(in_place)]
pub struct TuringMmeInterpreter {
    #[state(skip, reason = "a setting of the session")]
    limits: TuringMmeLimits,
    #[state(skip, reason = "only a report")]
    counters: TuringMmeCounters,
    dram: Box<[u32]>,
    #[state(skip, reason = "room for work")]
    dram_undo_scratch: Vec<(usize, u32)>,
    #[state(skip, reason = "room for work")]
    dma_fifo_scratch: Box<[u32]>,
    #[state(skip, reason = "room for work")]
    dma_raw_bytes_scratch: Vec<u8>,
    #[state(skip, reason = "derived pure macro memoization cache")]
    memo: TuringMacroMemo,
    #[state(skip, reason = "room for work")]
    memo_rec_scratch: TuringMmeMemoRecorder,
    #[state(skip, reason = "cold-path per-engine MME64 HLE/fallback diagnostic counters")]
    diag: Box<TuringMmeLocalDiag>,
}

impl Default for TuringMmeInterpreter {
    fn default() -> Self {
        Self {
            limits: TuringMmeLimits::default(),
            counters: TuringMmeCounters::default(),
            dram: vec![0_u32; TURING_MME_DRAM_WORDS].into_boxed_slice(),
            dram_undo_scratch: Vec::new(),
            dma_fifo_scratch: vec![0_u32; TURING_MME_DMA_FIFO_WORDS].into_boxed_slice(),
            dma_raw_bytes_scratch: Vec::new(),
            memo: TuringMacroMemo::default(),
            memo_rec_scratch: TuringMmeMemoRecorder::default(),
            diag: Box::default(),
        }
    }
}

impl TuringMmeInterpreter {
    /// Creates a clean Turing MME64 interpreter with validated execution ceilings.
    pub fn new(limits: TuringMmeLimits) -> Result<Self, TuringMmeError> {
        limits.validate()?;
        Ok(Self {
            limits,
            counters: TuringMmeCounters::default(),
            dram: vec![0_u32; TURING_MME_DRAM_WORDS].into_boxed_slice(),
            dram_undo_scratch: Vec::new(),
            dma_fifo_scratch: vec![0_u32; TURING_MME_DMA_FIFO_WORDS].into_boxed_slice(),
            dma_raw_bytes_scratch: Vec::new(),
            memo: TuringMacroMemo::default(),
            memo_rec_scratch: TuringMmeMemoRecorder::default(),
            diag: Box::default(),
        })
    }

    /// Returns the active MME64 execution ceilings.
    #[must_use]
    pub const fn limits(&self) -> TuringMmeLimits {
        self.limits
    }

    /// Returns a snapshot of deterministic MME64 counters.
    #[must_use]
    pub const fn counters(&self) -> TuringMmeCounters {
        self.counters
    }

    /// Returns the persistent `0xC00`-word Data RAM slice.
    #[must_use]
    pub fn data_ram(&self) -> &[u32] {
        &self.dram
    }

    #[inline]
    pub(crate) fn data_ram_mut(&mut self) -> &mut [u32] {
        &mut self.dram
    }

    #[inline]
    pub(crate) fn record_hle_execution(&mut self, methods_emitted: usize, fifo_dma_reads: u64) {
        self.counters.macros_executed = self.counters.macros_executed.saturating_add(1);
        self.counters.steps_executed = self.counters.steps_executed.saturating_add(1);
        self.counters.methods_emitted = self
            .counters
            .methods_emitted
            .saturating_add(u64::try_from(methods_emitted).unwrap_or(u64::MAX));
        self.counters.fifo_dma_reads = self.counters.fifo_dma_reads.saturating_add(fifo_dma_reads);
        self.diag.hle_hits = self.diag.hle_hits.saturating_add(1);
        self.diag.maybe_flush();
    }

    /// Executes the macro bound at `macro_index` in `store` with `params`, transactional register
    /// file `regs`, and optional [`GpuMemoryReader`] for FIFO DMA (`op 7`, `x==0x1000 && y==1`).
    ///
    /// On error, truncates `out` back to its starting length, rolls back both `regs` and any
    /// `DWRITE` mutations to Data RAM, and updates fault counters.
    pub fn execute_macro<R: MmeRegisterFile>(
        &mut self,
        store: &TuringMmeProgramStore,
        macro_index: usize,
        params: &[u32],
        regs: &mut R,
        bus: Option<&mut dyn GpuMemoryReader>,
        out: &mut Vec<MmeEmittedMethod>,
    ) -> Result<TuringMmeExecReport, TuringMmeError> {
        let Some(slot) = store.positions.get(macro_index) else {
            let idx = u16::try_from(macro_index).unwrap_or(u16::MAX);
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(TuringMmeError::MacroIndexOutOfBounds(idx));
        };
        let Some(start_pc) = *slot else {
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(TuringMmeError::MacroNotLoaded(macro_index));
        };
        self.execute_at_pc_inner(
            store.decoded_instructions(),
            start_pc,
            params,
            regs,
            bus,
            out,
            true,
            false,
        )
    }

    /// Executes `macro_index` from a lock-free [`TuringMmeProgramSnapshot`], skipping provisional
    /// register mirroring when the macro statically cannot reach any `STATE` (`op 22`) read.
    pub fn execute_snapshot<R: MmeRegisterFile>(
        &mut self,
        snap: &TuringMmeProgramSnapshot,
        macro_index: usize,
        params: &[u32],
        regs: &mut R,
        mut bus: Option<&mut (dyn GpuMemoryReader + '_)>,
        out: &mut Vec<MmeEmittedMethod>,
    ) -> Result<TuringMmeExecReport, TuringMmeError> {
        let Some(slot) = snap.positions.get(macro_index) else {
            let idx = u16::try_from(macro_index).unwrap_or(u16::MAX);
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(TuringMmeError::MacroIndexOutOfBounds(idx));
        };
        let Some(start_pc) = *slot else {
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(TuringMmeError::MacroNotLoaded(macro_index));
        };
        if let Some(hle_id) = snap.macro_hle.get(macro_index).copied()
            && hle_id != NativeMacroHleId::None
            && let Some(outcome) = try_run_native_macro_hle(
                hle_id,
                params,
                &mut self.dram,
                regs,
                bus.as_deref_mut(),
                self.limits.max_emitted_methods,
                out,
            )
        {
            self.counters.macros_executed = self.counters.macros_executed.saturating_add(1);
            self.counters.steps_executed = self.counters.steps_executed.saturating_add(1);
            self.counters.methods_emitted = self
                .counters
                .methods_emitted
                .saturating_add(u64::try_from(outcome.methods_emitted).unwrap_or(u64::MAX));
            self.counters.fifo_dma_reads = self
                .counters
                .fifo_dma_reads
                .saturating_add(outcome.fifo_dma_reads);
            self.diag.hle_hits = self.diag.hle_hits.saturating_add(1);
            self.diag.maybe_flush();
            return Ok(TuringMmeExecReport {
                pc: start_pc,
                consumed_params: outcome.consumed_params,
                steps_executed: 1,
                methods_emitted: outcome.methods_emitted,
            });
        }
        let macro_hash = snap.macro_hashes.get(macro_index).copied().unwrap_or(0);
        let track_provisional = snap.macro_reads_state(macro_index);
        let try_memo = !track_provisional && params.len() <= MAX_MEMO_PARAMS;
        if try_memo {
            self.memo.sync_snapshot(snap.snapshot_id);
            if let Some((base, _)) =
                self.memo
                    .lookup(macro_index, start_pc, params, &self.dram, self.limits)
                && let Some(report) = self.memo.replay(base, &mut self.dram, out)
            {
                self.counters.macros_executed = self.counters.macros_executed.saturating_add(1);
                self.counters.steps_executed = self
                    .counters
                    .steps_executed
                    .saturating_add(u64::from(report.steps_executed));
                self.counters.methods_emitted = self
                    .counters
                    .methods_emitted
                    .saturating_add(u64::try_from(report.methods_emitted).unwrap_or(u64::MAX));
                self.diag.memo_hits = self.diag.memo_hits.saturating_add(1);
                self.diag.maybe_flush();
                return Ok(report);
            }
            let start_out = out.len();
            self.memo_rec_scratch.reset();
            let res = self.execute_at_pc_inner(
                &snap.decoded,
                start_pc,
                params,
                regs,
                bus,
                out,
                false,
                true,
            );
            if let Ok(report) = res {
                self.diag.note_bytecode(
                    macro_index,
                    macro_hash,
                    start_pc,
                    u64::from(report.steps_executed),
                );
                if !self.memo_rec_scratch.disabled
                    && report.methods_emitted <= MAX_MEMO_METHODS
                    && let Some(emitted_slice) = out.get(start_out..)
                {
                    self.memo.insert(
                        macro_index,
                        start_pc,
                        params,
                        report,
                        &self.memo_rec_scratch.reads,
                        &self.memo_rec_scratch.writes,
                        emitted_slice,
                    );
                }
            }
            return res;
        }
        let res = self.execute_at_pc_inner(
            &snap.decoded,
            start_pc,
            params,
            regs,
            bus,
            out,
            track_provisional,
            false,
        );
        if let Ok(report) = res {
            self.diag.note_bytecode(
                macro_index,
                macro_hash,
                start_pc,
                u64::from(report.steps_executed),
            );
        }
        res
    }

    /// Executes decoded MME64 instructions starting at instruction PC `start_pc`.
    pub fn execute_at_pc<R: MmeRegisterFile>(
        &mut self,
        instructions: &[TuringMmeInstruction],
        start_pc: u32,
        params: &[u32],
        regs: &mut R,
        bus: Option<&mut dyn GpuMemoryReader>,
        out: &mut Vec<MmeEmittedMethod>,
    ) -> Result<TuringMmeExecReport, TuringMmeError> {
        self.execute_at_pc_inner(instructions, start_pc, params, regs, bus, out, true, false)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper forwarding execution state and provisional-mirror flag"
    )]
    fn execute_at_pc_inner<R: MmeRegisterFile>(
        &mut self,
        instructions: &[TuringMmeInstruction],
        start_pc: u32,
        params: &[u32],
        regs: &mut R,
        bus: Option<&mut (dyn GpuMemoryReader + '_)>,
        out: &mut Vec<MmeEmittedMethod>,
        track_provisional: bool,
        record_memo: bool,
    ) -> Result<TuringMmeExecReport, TuringMmeError> {
        let start_out_len = out.len();
        self.dram_undo_scratch.clear();
        let mut dma_reads_delta = 0_u64;
        let memo_rec = record_memo.then_some(&mut self.memo_rec_scratch);

        let result = execute_program(
            instructions,
            start_pc,
            params,
            self.limits,
            &mut self.dram,
            &mut self.dram_undo_scratch,
            &mut self.dma_fifo_scratch,
            &mut self.dma_raw_bytes_scratch,
            &mut dma_reads_delta,
            regs,
            bus,
            out,
            track_provisional,
            memo_rec,
        );

        match result {
            Ok(report) => {
                regs.commit();
                self.counters.macros_executed = self.counters.macros_executed.saturating_add(1);
                self.counters.steps_executed = self
                    .counters
                    .steps_executed
                    .saturating_add(u64::from(report.steps_executed));
                self.counters.methods_emitted = self
                    .counters
                    .methods_emitted
                    .saturating_add(u64::try_from(report.methods_emitted).unwrap_or(u64::MAX));
                self.counters.fifo_dma_reads =
                    self.counters.fifo_dma_reads.saturating_add(dma_reads_delta);
                Ok(report)
            }
            Err(err) => {
                // Roll back Data RAM writes in reverse order so state is atomically unchanged.
                for (idx, prev) in self.dram_undo_scratch.drain(..).rev() {
                    if let Some(slot) = self.dram.get_mut(idx) {
                        *slot = prev;
                    }
                }
                out.truncate(start_out_len);
                regs.rollback();
                if matches!(err, TuringMmeError::ValueNotKnown { .. }) {
                    return Err(err);
                }
                self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
                if matches!(err, TuringMmeError::StepBudgetExceeded { .. }) {
                    self.counters.step_budget_exceeded =
                        self.counters.step_budget_exceeded.saturating_add(1);
                } else if matches!(err, TuringMmeError::EmittedMethodBudgetExceeded { .. }) {
                    self.counters.emitted_method_budget_exceeded = self
                        .counters
                        .emitted_method_budget_exceeded
                        .saturating_add(1);
                }
                Err(err)
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-function TU104 MME64 VLIW execution loop mirrors macro_turing.h:143-337 without extra indirection"
)]
fn execute_program<R: MmeRegisterFile>(
    instructions: &[TuringMmeInstruction],
    start_pc: u32,
    initial_params: &[u32],
    limits: TuringMmeLimits,
    dram: &mut [u32],
    dram_undo: &mut Vec<(usize, u32)>,
    dma_fifo: &mut [u32],
    dma_raw_bytes: &mut Vec<u8>,
    dma_reads_delta: &mut u64,
    regs: &mut R,
    mut bus: Option<&mut (dyn GpuMemoryReader + '_)>,
    out: &mut Vec<MmeEmittedMethod>,
    track_provisional: bool,
    mut memo_rec: Option<&mut TuringMmeMemoRecorder>,
) -> Result<TuringMmeExecReport, TuringMmeError> {
    let mut gprs = [0_u32; TURING_MME_GPR_COUNT];
    let mut initialized = 0_u32;
    let mut carry = 0_u32;
    let mut method = 0_u32;
    let mut increment = 0_u32;

    let mut pc = start_pc;
    let mut loop_count = 0_u32;
    let mut loop_start = 0_u32;
    let mut loop_end = 0_u32;

    let mut consumed_params = 0_usize;
    let mut param_cursor = 0_usize;
    let mut using_dma_fifo = false;
    let mut dma_fifo_len = 0_usize;
    let mut dma_count = 0_usize;
    let mut address_high = 0_u32;
    let mut address_low = 0_u32;

    let mut end_next = false;
    let mut stopped = false;
    let mut methods_emitted = 0_usize;

    for step in 0..limits.max_steps {
        let Some(&inst) = instructions.get(pc as usize) else {
            return Err(TuringMmeError::InstructionOutsideRam {
                pc,
                instruction_count: instructions.len(),
            });
        };

        let mut load = [0_u32; 2];
        if inst.load_mask != 0 {
            let active_params: &[u32] = if using_dma_fifo {
                dma_fifo.get(..dma_fifo_len).unwrap_or(&[])
            } else {
                initial_params
            };
            if (inst.load_mask & 1) != 0 {
                let Some(&word) = active_params.get(param_cursor) else {
                    return Err(TuringMmeError::ParameterFifoUnderflow);
                };
                load[0] = word;
                param_cursor = param_cursor.saturating_add(1);
                consumed_params = consumed_params.saturating_add(1);
            }
            if (inst.load_mask & 2) != 0 {
                let Some(&word) = active_params.get(param_cursor) else {
                    return Err(TuringMmeError::ParameterFifoUnderflow);
                };
                load[1] = word;
                param_cursor = param_cursor.saturating_add(1);
                consumed_params = consumed_params.saturating_add(1);
            }
        }

        let mask = if inst.predicated {
            let pred_val = get_source(
                inst.pred_reg,
                0,
                &gprs,
                initialized,
                inst.imm,
                inst.imm_sext,
                load,
            )?;
            at2(inst.predicate_masks, usize::from(pred_val != 0))
        } else {
            15
        };

        let mut next_pc = pc.wrapping_add(1);
        let mut branch_cancels_end = false;
        let mut alu = [0_u32; 2];
        let exec0 = (mask & 1) != 0;
        let exec1 = (mask & 2) != 0;

        if exec0 {
            if (inst.flags & FLAG_LANE0_ZERO_NOP) != 0 {
                carry = 0;
            } else {
                let op_lane = inst.op[0];
                let dst_lane = inst.dst[0];
                let x = get_source(
                    inst.src_a[0],
                    0,
                    &gprs,
                    initialized,
                    inst.imm,
                    inst.imm_sext,
                    load,
                )?;
                let y = get_source(
                    inst.src_b[0],
                    0,
                    &gprs,
                    initialized,
                    inst.imm,
                    inst.imm_sext,
                    load,
                )?;
                alu[0] = exec_alu_op(
                    op_lane,
                    x,
                    y,
                    inst.imm[0],
                    pc,
                    &mut carry,
                    &mut next_pc,
                    &mut branch_cancels_end,
                    &mut stopped,
                    &mut loop_count,
                    &mut loop_start,
                    &mut loop_end,
                    dram,
                    dram_undo,
                    dma_fifo,
                    dma_raw_bytes,
                    dma_reads_delta,
                    &mut using_dma_fifo,
                    &mut dma_fifo_len,
                    &mut param_cursor,
                    &mut dma_count,
                    address_high,
                    address_low,
                    regs,
                    &mut bus,
                    memo_rec.as_deref_mut(),
                )?;
                if usize::from(dst_lane) > TURING_MME_GPR_COUNT {
                    return Err(TuringMmeError::InvalidDestinationRegister(dst_lane));
                }
            }
        }

        if exec1 {
            if (inst.flags & FLAG_LANE1_ZERO_NOP) != 0 {
                carry = 0;
            } else {
                let op_lane = inst.op[1];
                let dst_lane = inst.dst[1];
                let x = get_source(
                    inst.src_a[1],
                    1,
                    &gprs,
                    initialized,
                    inst.imm,
                    inst.imm_sext,
                    load,
                )?;
                let y = get_source(
                    inst.src_b[1],
                    1,
                    &gprs,
                    initialized,
                    inst.imm,
                    inst.imm_sext,
                    load,
                )?;
                alu[1] = exec_alu_op(
                    op_lane,
                    x,
                    y,
                    inst.imm[1],
                    pc,
                    &mut carry,
                    &mut next_pc,
                    &mut branch_cancels_end,
                    &mut stopped,
                    &mut loop_count,
                    &mut loop_start,
                    &mut loop_end,
                    dram,
                    dram_undo,
                    dma_fifo,
                    dma_raw_bytes,
                    dma_reads_delta,
                    &mut using_dma_fifo,
                    &mut dma_fifo_len,
                    &mut param_cursor,
                    &mut dma_count,
                    address_high,
                    address_low,
                    regs,
                    &mut bus,
                    memo_rec.as_deref_mut(),
                )?;
                if usize::from(dst_lane) > TURING_MME_GPR_COUNT {
                    return Err(TuringMmeError::InvalidDestinationRegister(dst_lane));
                }
            }
        }

        // Commit ALU results after both lanes read the pre-instruction register file.
        if exec0 {
            let dst_reg = usize::from(inst.dst[0]);
            if let Some(slot) = gprs.get_mut(dst_reg) {
                *slot = alu[0];
                initialized |= 1_u32 << dst_reg;
            }
        }
        if exec1 {
            let dst_reg = usize::from(inst.dst[1]);
            if let Some(slot) = gprs.get_mut(dst_reg) {
                *slot = alu[1];
                initialized |= 1_u32 << dst_reg;
            }
        }

        if (inst.flags & FLAG_HAS_ANY_OUT) != 0 {
            if (inst.flags & FLAG_HAS_OUT0) != 0 && (mask & 4) != 0 {
                if inst.out_method[0] != 0 {
                    let address = get_output(inst.out_method[0], alu, load, inst.imm)?;
                    method = address & 0x0FFF;
                    increment = address.wrapping_shr(12) & 0xF;
                }
                if inst.out_emit[0] != 0 {
                    let value = get_output(inst.out_emit[0], alu, load, inst.imm)?;
                    emit_mme64_value(
                        &mut method,
                        increment,
                        value,
                        limits.max_emitted_methods,
                        &mut address_high,
                        &mut address_low,
                        &mut dma_count,
                        &mut methods_emitted,
                        track_provisional,
                        regs,
                        out,
                        memo_rec.as_deref_mut(),
                    )?;
                }
            }
            if (inst.flags & FLAG_HAS_OUT1) != 0 && (mask & 8) != 0 {
                if inst.out_method[1] != 0 {
                    let address = get_output(inst.out_method[1], alu, load, inst.imm)?;
                    method = address & 0x0FFF;
                    increment = address.wrapping_shr(12) & 0xF;
                }
                if inst.out_emit[1] != 0 {
                    let value = get_output(inst.out_emit[1], alu, load, inst.imm)?;
                    emit_mme64_value(
                        &mut method,
                        increment,
                        value,
                        limits.max_emitted_methods,
                        &mut address_high,
                        &mut address_low,
                        &mut dma_count,
                        &mut methods_emitted,
                        track_provisional,
                        regs,
                        out,
                        memo_rec.as_deref_mut(),
                    )?;
                }
            }
        }

        if end_next || stopped {
            return Ok(TuringMmeExecReport {
                pc,
                consumed_params,
                steps_executed: step.saturating_add(1),
                methods_emitted,
            });
        }

        end_next = inst.end_next && !branch_cancels_end;
        if loop_count != 0 && pc == loop_end {
            loop_count = loop_count.wrapping_sub(1);
            next_pc = loop_start.wrapping_add(1);
        }
        pc = next_pc;
    }

    Err(TuringMmeError::StepBudgetExceeded {
        limit: limits.max_steps,
    })
}

#[expect(
    clippy::inline_always,
    reason = "part of the per-instruction dispatch loop, kept flattened"
)]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "inlined single-lane TU104 MME64 ALU executor avoids loop overhead while sharing op decode across lanes"
)]
fn exec_alu_op<R: MmeRegisterFile>(
    op_lane: u8,
    x: u32,
    y: u32,
    imm_lane: u32,
    pc: u32,
    carry: &mut u32,
    next_pc: &mut u32,
    branch_cancels_end: &mut bool,
    stopped: &mut bool,
    loop_count: &mut u32,
    loop_start: &mut u32,
    loop_end: &mut u32,
    dram: &mut [u32],
    dram_undo: &mut Vec<(usize, u32)>,
    dma_fifo: &mut [u32],
    dma_raw_bytes: &mut Vec<u8>,
    dma_reads_delta: &mut u64,
    using_dma_fifo: &mut bool,
    dma_fifo_len: &mut usize,
    param_cursor: &mut usize,
    dma_count: &mut usize,
    address_high: u32,
    address_low: u32,
    regs: &mut R,
    bus: &mut Option<&mut (dyn GpuMemoryReader + '_)>,
    memo_rec: Option<&mut TuringMmeMemoRecorder>,
) -> Result<u32, TuringMmeError> {
    let value = match op_lane {
        0 => {
            let (sum, ovf) = x.overflowing_add(y);
            *carry = u32::from(ovf);
            sum
        }
        1 => x.wrapping_add(y).wrapping_add(*carry),
        2 => {
            let (diff, borrow) = x.overflowing_sub(y);
            *carry = u32::from(borrow);
            diff
        }
        3 => x.wrapping_sub(y).wrapping_sub(*carry),
        4 | 6 => {
            let (a, b) = if op_lane == 4 {
                (
                    i64::from(x.cast_signed()).cast_unsigned(),
                    i64::from(y.cast_signed()).cast_unsigned(),
                )
            } else {
                (u64::from(x), u64::from(y))
            };
            let product = a.wrapping_mul(b);
            let [b0, b1, b2, b3, b4, b5, b6, b7] = product.to_le_bytes();
            *carry = u32::from_le_bytes([b4, b5, b6, b7]);
            u32::from_le_bytes([b0, b1, b2, b3])
        }
        5 => *carry,
        7 => {
            if let Some(rec) = memo_rec {
                rec.disabled = true;
            }
            if x != 0x1000 || y != 1 {
                return Err(TuringMmeError::UnsupportedExtendedOp { x, y });
            }
            if *dma_count != 0 {
                let count = *dma_count;
                let address = u64::from(address_high)
                    .wrapping_shl(32)
                    .wrapping_add(u64::from(address_low));
                let Some(bus_ref) = bus.as_deref_mut() else {
                    return Err(TuringMmeError::FifoDmaReadFailed {
                        address,
                        words: count,
                    });
                };
                let byte_len = count.wrapping_mul(4);
                dma_raw_bytes.resize(byte_len, 0_u8);
                let Some(raw_slice) = dma_raw_bytes.get_mut(..byte_len) else {
                    return Err(TuringMmeError::FifoDmaReadFailed {
                        address,
                        words: count,
                    });
                };
                if bus_ref.read_gpu(GpuVAddr::new(address), raw_slice).is_err() {
                    return Err(TuringMmeError::FifoDmaReadFailed {
                        address,
                        words: count,
                    });
                }
                let (chunks, _) = raw_slice.as_chunks::<4>();
                for (dst_slot, &chunk) in dma_fifo.iter_mut().take(count).zip(chunks) {
                    *dst_slot = u32::from_le_bytes(chunk);
                }
                *using_dma_fifo = true;
                *dma_fifo_len = count;
                *param_cursor = 0;
                *dma_count = 0;
                *dma_reads_delta = dma_reads_delta.saturating_add(1);
            }
            0
        }
        8 => x.leading_zeros(),
        9 => x.wrapping_shl(y & 31),
        10 => x.wrapping_shr(y & 31),
        11 => x.cast_signed().wrapping_shr(y & 31).cast_unsigned(),
        12 => x & y,
        13 => !(x & y),
        14 => x | y,
        15 => x ^ y,
        16 => {
            let dest = imm_lane.wrapping_shr(10) & 63;
            let count = imm_lane.wrapping_shr(5) & 31;
            let source = imm_lane & 31;
            if dest >= 32 {
                return Err(TuringMmeError::InvalidMergeDestination(dest));
            }
            let bits_mask = 1_u32.wrapping_shl(count).wrapping_sub(1);
            (x & !(bits_mask.wrapping_shl(dest)))
                | (y.wrapping_shr(source) & bits_mask).wrapping_shl(dest)
        }
        17..=21 => {
            if eval_condition(op_lane, x, y) {
                u32::MAX
            } else {
                0
            }
        }
        22 => {
            if let Some(rec) = memo_rec {
                rec.disabled = true;
            }
            let [b0, b1, _, _] = x.wrapping_add(y).to_le_bytes();
            let method = u16::from_le_bytes([b0, b1]);
            if !regs.is_known(method) {
                return Err(TuringMmeError::ValueNotKnown { method });
            }
            regs.read_reg(method)
        }
        23 => {
            if *loop_count != 0 || imm_lane < 2 {
                return Err(TuringMmeError::InvalidLoop {
                    loop_count: *loop_count,
                    imm: imm_lane,
                });
            }
            if x == 0 {
                *next_pc = pc.wrapping_add(imm_lane);
            } else {
                *loop_count = x.wrapping_sub(1);
                *loop_start = pc;
                *loop_end = pc.wrapping_add(imm_lane).wrapping_sub(1);
            }
            0
        }
        24 => {
            *next_pc = pc.wrapping_add(imm_lane & 0x7FFF);
            0
        }
        25..=29 => {
            let expect_true = (imm_lane & 0x8000) != 0;
            if eval_condition(op_lane, x, y) == expect_true {
                let offset = (imm_lane.wrapping_shl(19).cast_signed()) >> 19;
                if offset == -4096 {
                    *stopped = true;
                } else {
                    *next_pc = pc.cast_signed().wrapping_add(offset).cast_unsigned();
                    *branch_cancels_end = (imm_lane & 0x4000) != 0;
                }
            }
            0
        }
        30 => {
            let idx = x as usize;
            let Some(&word) = dram.get(idx) else {
                return Err(TuringMmeError::DataRamOutOfBounds {
                    index: x,
                    is_write: false,
                });
            };
            if let Some(rec) = memo_rec {
                rec.note_dram_read(x, word);
            }
            word
        }
        31 => {
            let idx = x as usize;
            let Some(slot) = dram.get_mut(idx) else {
                return Err(TuringMmeError::DataRamOutOfBounds {
                    index: x,
                    is_write: true,
                });
            };
            if let Some(rec) = memo_rec {
                rec.note_dram_write(x, y);
            }
            dram_undo.push((idx, *slot));
            *slot = y;
            0
        }
        _ => 0,
    };
    Ok(value)
}

#[expect(
    clippy::inline_always,
    reason = "part of the per-instruction dispatch loop, kept flattened"
)]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "inlined MME64 emit helper handling internal DMA methods and provisional register mirroring"
)]
fn emit_mme64_value<R: MmeRegisterFile>(
    method: &mut u32,
    increment: u32,
    value: u32,
    max_emitted_methods: usize,
    address_high: &mut u32,
    address_low: &mut u32,
    dma_count: &mut usize,
    methods_emitted: &mut usize,
    track_provisional: bool,
    regs: &mut R,
    out: &mut Vec<MmeEmittedMethod>,
    memo_rec: Option<&mut TuringMmeMemoRecorder>,
) -> Result<(), TuringMmeError> {
    let [m0, m1, _, _] = (*method).to_le_bytes();
    let method_u16 = u16::from_le_bytes([m0, m1]);
    match method_u16 {
        MME64_DMA_ADDR_HIGH => {
            if let Some(rec) = memo_rec {
                rec.disabled = true;
            }
            *address_high = value & 0xFF;
        }
        MME64_DMA_ADDR_LOW => {
            if let Some(rec) = memo_rec {
                rec.disabled = true;
            }
            *address_low = value;
        }
        MME64_DMA_COUNT => {
            if let Some(rec) = memo_rec {
                rec.disabled = true;
            }
            let cnt = usize::try_from(value)
                .map_err(|_| TuringMmeError::FifoDmaLengthOutOfBounds(value))?;
            if cnt > TURING_MME_DMA_FIFO_WORDS {
                return Err(TuringMmeError::FifoDmaLengthOutOfBounds(value));
            }
            *dma_count = cnt;
        }
        0x0156 | 0x0157 | 0x0159 | 0x015A => {
            return Err(TuringMmeError::UnsupportedDmaMethod(method_u16));
        }
        _ => {
            if method_u16 >= MME64_MACRO_REGISTERS_START {
                return Err(TuringMmeError::UnsupportedEmittedMethod {
                    method: method_u16,
                    arg: value,
                });
            }
            if *methods_emitted >= max_emitted_methods {
                return Err(TuringMmeError::EmittedMethodBudgetExceeded {
                    limit: max_emitted_methods,
                });
            }
            if track_provisional {
                regs.write_provisional(method_u16, value);
            }
            out.push(MmeEmittedMethod {
                method: method_u16,
                arg: value,
            });
            *methods_emitted = methods_emitted.saturating_add(1);
        }
    }
    *method = method.wrapping_add(increment);
    Ok(())
}

#[expect(
    clippy::inline_always,
    reason = "part of the per-instruction dispatch loop, kept flattened"
)]
#[inline(always)]
fn get_source(
    reg: u8,
    lane: usize,
    gprs: &[u32; TURING_MME_GPR_COUNT],
    initialized: u32,
    imm: [u32; 2],
    imm_sext: [u32; 2],
    load: [u32; 2],
) -> Result<u32, TuringMmeError> {
    let reg_idx = usize::from(reg);
    if let Some(&val) = gprs.get(reg_idx) {
        if (initialized & (1_u32 << reg_idx)) == 0 {
            return Err(TuringMmeError::UninitializedRegisterRead(reg));
        }
        return Ok(val);
    }
    match reg {
        24 => Ok(0),
        25 => Ok(at2(imm_sext, lane)),
        26 => Ok(at2(imm_sext, 1_usize.wrapping_sub(lane))),
        27 => Ok(imm[0].wrapping_shl(16) | (imm[1] & 0xFFFF)),
        28 => Ok(load[0]),
        29 => Ok(load[1]),
        _ => Err(TuringMmeError::InvalidSourceRegister(reg)),
    }
}

#[expect(
    clippy::inline_always,
    reason = "part of the per-instruction dispatch loop, kept flattened"
)]
#[inline(always)]
fn get_output(
    selector: u8,
    alu: [u32; 2],
    load: [u32; 2],
    imm: [u32; 2],
) -> Result<u32, TuringMmeError> {
    match selector {
        1 => Ok(alu[0]),
        2 => Ok(alu[1]),
        3 => Ok(load[0]),
        4 => Ok(load[1]),
        5 => Ok(imm[0]),
        6 => Ok(imm[1]),
        8 => Ok(imm[0].wrapping_shr(12)),
        9 => Ok(imm[1].wrapping_shr(12)),
        10 => Ok(imm[0].wrapping_shl(16) | (imm[1] & 0xFFFF)),
        _ => Err(TuringMmeError::InvalidOutputSelector(selector)),
    }
}

#[expect(
    clippy::inline_always,
    reason = "part of the per-instruction dispatch loop, kept flattened"
)]
#[inline(always)]
const fn eval_condition(comparison: u8, x: u32, y: u32) -> bool {
    match comparison {
        17 | 25 => x.cast_signed() < y.cast_signed(),
        18 | 26 => x < y,
        19 | 27 => x.cast_signed() <= y.cast_signed(),
        20 | 28 => x <= y,
        _ => x == y,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use viberden_types::{ByteLen, GpuVAddr};

    use super::{
        TURING_MME_DRAM_WORDS, TuringMmeError, TuringMmeInstruction, TuringMmeInterpreter,
        TuringMmeLimits, TuringMmeProgramStore, TuringMmeSharedContext,
    };
    use crate::maxwell::{
        GpuExecError, GpuMemoryBus, GpuMemoryReader, LOAD_MME_INSTRUCTION_RAM,
        LOAD_MME_INSTRUCTION_RAM_POINTER, LOAD_MME_START_ADDRESS_RAM,
        LOAD_MME_START_ADDRESS_RAM_POINTER, MmeEmittedMethod, MmeRegisterFile,
    };

    #[derive(Default)]
    struct TestRegs {
        committed: BTreeMap<u16, u32>,
        provisional: BTreeMap<u16, u32>,
    }

    impl MmeRegisterFile for TestRegs {
        fn read_reg(&mut self, method: u16) -> u32 {
            self.provisional
                .get(&method)
                .or_else(|| self.committed.get(&method))
                .copied()
                .unwrap_or(0)
        }

        fn write_provisional(&mut self, method: u16, arg: u32) {
            self.provisional.insert(method, arg);
        }

        fn commit(&mut self) {
            for (k, v) in std::mem::take(&mut self.provisional) {
                self.committed.insert(k, v);
            }
        }

        fn rollback(&mut self) {
            self.provisional.clear();
        }
    }

    #[derive(Default)]
    struct TestBus {
        mem: BTreeMap<u64, u8>,
    }

    impl TestBus {
        fn write_words(&mut self, va: u64, words: &[u32]) {
            for (i, &w) in words.iter().enumerate() {
                for (b, &byte) in w.to_le_bytes().iter().enumerate() {
                    let off = (i.wrapping_mul(4).wrapping_add(b)) as u64;
                    self.mem.insert(va.wrapping_add(off), byte);
                }
            }
        }
    }

    impl GpuMemoryReader for TestBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            let len = ByteLen::new(dst.len() as u64);
            for (i, slot) in dst.iter_mut().enumerate() {
                let addr = gpu_va.get().wrapping_add(i as u64);
                *slot = *self
                    .mem
                    .get(&addr)
                    .ok_or(GpuExecError::UnmappedGpuVa { gpu_va, len })?;
            }
            Ok(())
        }
    }

    impl GpuMemoryBus for TestBus {
        fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }

        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }

        fn gpu_ticks(&self) -> u64 {
            0
        }
    }

    #[derive(Default, Clone, Copy)]
    struct InstBuilder {
        end_next: bool,
        pred_mode: u8,
        pred_reg: u8,
        op: [u8; 2],
        dst: [u8; 2],
        src_a: [u8; 2],
        src_b: [u8; 2],
        imm: [u16; 2],
        out_method: [u8; 2],
        out_emit: [u8; 2],
    }

    impl InstBuilder {
        fn nop() -> Self {
            Self {
                dst: [24, 24],
                src_a: [24, 24],
                src_b: [24, 24],
                ..Self::default()
            }
        }

        fn encode(self) -> [u32; 3] {
            let mut bits = [0_u32; 3];
            let mut put = |low: u32, count: u32, val: u32| {
                let mask = 1_u64.wrapping_shl(count).wrapping_sub(1);
                let v = (u64::from(val) & mask).wrapping_shl(low % 32);
                let word_idx = (low / 32) as usize;
                let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
                bits[word_idx] |= u32::from_le_bytes([b0, b1, b2, b3]);
                if word_idx < 2 {
                    bits[word_idx.wrapping_add(1)] |= u32::from_le_bytes([b4, b5, b6, b7]);
                }
            };
            put(0, 1, u32::from(self.end_next));
            put(1, 4, u32::from(self.pred_mode));
            put(5, 5, u32::from(self.pred_reg));
            for lane in 0..2_u32 {
                let l = lane as usize;
                let base = lane.wrapping_mul(36);
                let out_base = lane.wrapping_mul(7);
                put(10_u32.wrapping_add(base), 5, u32::from(self.op[l]));
                put(15_u32.wrapping_add(base), 5, u32::from(self.dst[l]));
                put(20_u32.wrapping_add(base), 5, u32::from(self.src_a[l]));
                put(25_u32.wrapping_add(base), 5, u32::from(self.src_b[l]));
                put(30_u32.wrapping_add(base), 16, u32::from(self.imm[l]));
                put(
                    82_u32.wrapping_add(out_base),
                    3,
                    u32::from(self.out_method[l]),
                );
                put(
                    85_u32.wrapping_add(out_base),
                    4,
                    u32::from(self.out_emit[l]),
                );
            }
            // Big-word order: code[0] = bits[2], code[1] = bits[1], code[2] = bits[0].
            [bits[2], bits[1], bits[0]]
        }
    }

    fn upload_program(
        store: &mut TuringMmeProgramStore,
        macro_slot: u32,
        start_pc: u32,
        insts: &[[u32; 3]],
    ) {
        store
            .write_upload_method(LOAD_MME_INSTRUCTION_RAM_POINTER, start_pc)
            .unwrap();
        for triple in insts {
            for &word in triple {
                store
                    .write_upload_method(LOAD_MME_INSTRUCTION_RAM, word)
                    .unwrap();
            }
        }
        store
            .write_upload_method(LOAD_MME_START_ADDRESS_RAM_POINTER, macro_slot)
            .unwrap();
        store
            .write_upload_method(LOAD_MME_START_ADDRESS_RAM, start_pc)
            .unwrap();
    }

    #[test]
    fn a_state_read_is_found_after_two_lanes_that_jump_at_once() {
        const TAKEN: u16 = 0x8000;
        const CANCELS_END: u16 = 0x4000;
        const READ: u16 = 0x1234;
        let program = |cancels: u16| {
            let mut both = InstBuilder::nop();
            both.end_next = true;
            // `BEQ` of nothing with nothing to 5, and `JAL` to 2, which tells the place.
            both.op = [29, 24];
            both.imm = [TAKEN | cancels | 5, 2];
            let mut end = InstBuilder::nop();
            end.end_next = true;
            let mut read = end;
            read.op[0] = 22;
            read.src_a[0] = 25;
            read.imm[0] = READ;
            read.out_method[0] = 5;
            read.out_emit[0] = 1;
            let nop = InstBuilder::nop();
            let mut store = TuringMmeProgramStore::new();
            let all = [both, end, nop, read, nop, end, nop].map(InstBuilder::encode);
            upload_program(&mut store, 0, 0, &all);
            store
        };
        for (cancels, reads) in [(CANCELS_END, true), (0, false)] {
            let store = program(cancels);
            let mut regs = TestRegs::default();
            regs.committed.insert(READ, 7);
            let mut out = Vec::new();
            TuringMmeInterpreter::default()
                .execute_macro(&store, 0, &[], &mut regs, None, &mut out)
                .unwrap();
            assert_eq!(out.iter().any(|sent| sent.arg == 7), reads, "{out:?}");
            let snapshot = super::TuringMmeProgramSnapshot::from_store(&store);
            assert_eq!(snapshot.macro_reads_state(0), reads);
        }
    }

    #[test]
    fn decode_round_trip_and_vliw_alu_emit_with_delay_slot() {
        // Inst 0 (end_next=true):
        //   ALU0: r0 = load[0] + imm0(10) (op 0 ADD)
        //   ALU1: r1 = load[1] ^ imm1(0x55) (op 15 XOR)
        //   OUT0: method = imm0_method? Use out0 method = 5 (imm[0] = 0x1100 => method 0x100, inc 1),
        //         emit = 1 (alu[0])
        // Wait: imm[0] is shared with ALU0 if src_b[0]=25. Let's use src_b[0]=24 (0) and imm[0]=0x1100!
        let mut i0 = InstBuilder::nop();
        i0.end_next = true;
        i0.op = [0, 15]; // ADD, XOR
        i0.dst = [0, 1];
        i0.src_a = [28, 29]; // load[0], load[1]
        i0.src_b = [24, 25]; // 0, sign_ext(imm[1])
        i0.imm = [0x1100, 0x0055]; // method=0x100, inc=1; xor mask=0x55
        i0.out_method = [5, 0]; // imm[0] => method 0x100, inc 1
        i0.out_emit = [1, 2]; // emit alu[0] to 0x100, then alu[1] to 0x101

        // Inst 1 (delay slot executed because i0 had end_next=true):
        //   ALU0: r2 = r0 + r1 (reads r0, r1 written in i0)
        //   OUT0: emit alu[0] to 0x102
        let mut i1 = InstBuilder::nop();
        i1.op[0] = 0; // ADD
        i1.dst[0] = 2;
        i1.src_a[0] = 0;
        i1.src_b[0] = 1;
        i1.out_emit[0] = 1; // alu[0]

        let encoded0 = i0.encode();
        let decoded0 = TuringMmeInstruction::decode(encoded0);
        assert!(decoded0.end_next);
        assert_eq!(decoded0.load_mask, 0b11);
        assert_eq!(decoded0.op, [0, 15]);
        assert_eq!(decoded0.dst, [0, 1]);

        let mut store = TuringMmeProgramStore::new();
        upload_program(&mut store, 3, 4, &[encoded0, i1.encode()]);
        assert_eq!(store.macro_start_pc(3), Some(4));

        let mut interp = TuringMmeInterpreter::default();
        let mut regs = TestRegs::default();
        let mut out = Vec::new();
        let report = interp
            .execute_macro(&store, 3, &[0x1000, 0x00FF], &mut regs, None, &mut out)
            .unwrap();
        assert_eq!(report.steps_executed, 2);
        assert_eq!(report.consumed_params, 2);
        assert_eq!(report.methods_emitted, 3);
        assert_eq!(
            out,
            vec![
                MmeEmittedMethod {
                    method: 0x0100,
                    arg: 0x1000
                },
                MmeEmittedMethod {
                    method: 0x0101,
                    arg: 0x00AA
                },
                MmeEmittedMethod {
                    method: 0x0102,
                    arg: 0x10AA
                },
            ]
        );
        assert_eq!(interp.counters().macros_executed, 1);
    }

    #[test]
    fn predicates_dram_loop_and_fifo_dma_read_via_gpu_bus() {
        // Test FIFO DMA read (methods 0x154/0x155/0x158 + op 7 x=0x1000 y=1) + LOOP + DWRITE/DREAD + predicate!
        let mut bus = TestBus::default();
        let dma_va = 0x0001_0002_0000_u64; // 40-bit VA (high=0x01, low=0x0002_0000)
        bus.write_words(dma_va, &[0x1111_0001, 0x2222_0002, 0x3333_0003]);

        // i0: set 0x154 (addr_high) = load[0] (0x01), set 0x155 (addr_low) = load[1] (0x0002_0000)
        let mut i0 = InstBuilder::nop();
        i0.imm = [0x1154, 0x0000]; // method=0x154, inc=1
        i0.out_method = [5, 0];
        i0.out_emit = [3, 4]; // load[0] -> 0x154, load[1] -> 0x155

        // i1: set 0x158 (dma_count) = 3 (imm[1]), and store r0 = 3
        let mut i1 = InstBuilder::nop();
        i1.op[0] = 0; // r0 = 0 + 3
        i1.dst[0] = 0;
        i1.src_a[0] = 24;
        i1.src_b[0] = 26; // imm[1]
        i1.imm = [0x0158, 3];
        i1.out_method[0] = 5; // 0x158, inc=0
        i1.out_emit[0] = 6; // imm[1] = 3 -> 0x158

        // i2: op 7 EXTENDED with x=0x1000 (imm[0]), y=1 (imm[1]) -> triggers DMA read of 3 words!
        // Also set output method to 0x200 with inc 1 (using out1: wait imm[0]/imm[1] used, set in i3).
        let mut i2 = InstBuilder::nop();
        i2.op[0] = 7;
        i2.src_a[0] = 25; // imm[0] = 0x1000
        i2.src_b[0] = 26; // imm[1] = 1
        i2.imm = [0x1000, 1];

        // i3: LOOP r0 (=3) times over body of length 2 (imm[0]=2 -> body is i4), also set method=0x200 inc=1 via out0
        let mut i3 = InstBuilder::nop();
        i3.op[0] = 23; // LOOP
        i3.src_a[0] = 0; // r0 = 3
        i3.imm = [2, 0x1200]; // loop body len 2 (i3+1..=i3+1), method 0x200 inc 1
        i3.out_method[0] = 6; // imm[1] = 0x1200

        // i4: loop body: pull load[0] from DMA FIFO, DWRITE dram[10] = load[0], emit load[0]
        let mut i4 = InstBuilder::nop();
        i4.op[0] = 31; // DWRITE dram[x] = y
        i4.src_a[0] = 25; // imm[0] = 10
        i4.src_b[0] = 28; // load[0]
        i4.imm[0] = 10;
        i4.out_emit[0] = 3; // emit load[0]

        // i5: DREAD r1 = dram[10] (should be last word 0x3333_0003), predicated FUUU (mode 7) on r0 (non-zero -> executes!)
        let mut i5 = InstBuilder::nop();
        i5.end_next = true;
        i5.pred_mode = 7; // FUUU: alu0 disabled if pred==0, enabled if pred!=0
        i5.pred_reg = 0; // r0 == 3 (non-zero)
        i5.op[0] = 30; // DREAD
        i5.dst[0] = 1;
        i5.src_a[0] = 25; // imm[0] = 10
        i5.imm[0] = 10;
        i5.out_emit[0] = 1; // emit alu[0] to 0x203

        // i6: delay slot NOP
        let i6 = InstBuilder::nop();

        let shared = TuringMmeSharedContext::new_shared();
        {
            let mut ctx = shared.lock().unwrap();
            upload_program(
                ctx.graphics_mut(),
                0,
                0,
                &[
                    i0.encode(),
                    i1.encode(),
                    i2.encode(),
                    i3.encode(),
                    i4.encode(),
                    i5.encode(),
                    i6.encode(),
                ],
            );
            // Compute shares graphics store until compute uploads its own macros!
            assert!(!ctx.has_private_compute_macros());
            assert_eq!(ctx.active_compute_store().macro_start_pc(0), Some(0));
        }

        let mut interp = TuringMmeInterpreter::default();
        let mut regs = TestRegs::default();
        let mut out = Vec::new();
        {
            let ctx = shared.lock().unwrap();
            let report = interp
                .execute_macro(
                    ctx.active_compute_store(),
                    0,
                    &[0x0000_0001, 0x0002_0000],
                    &mut regs,
                    Some(&mut bus),
                    &mut out,
                )
                .unwrap();
            assert_eq!(report.methods_emitted, 4);
        }
        assert_eq!(interp.counters().fifo_dma_reads, 1);
        assert_eq!(interp.data_ram()[10], 0x3333_0003);
        assert_eq!(
            out,
            vec![
                MmeEmittedMethod {
                    method: 0x0200,
                    arg: 0x1111_0001
                },
                MmeEmittedMethod {
                    method: 0x0201,
                    arg: 0x2222_0002
                },
                MmeEmittedMethod {
                    method: 0x0202,
                    arg: 0x3333_0003
                },
                MmeEmittedMethod {
                    method: 0x0203,
                    arg: 0x3333_0003
                },
            ]
        );
    }

    #[test]
    fn bounded_step_guard_and_transactional_dram_rollback_on_fault() {
        // Infinite branch loop: i0 DWRITE dram[5]=0xBEEF, i1 BEQ 0==0 -> offset -1 (loops back to i0)
        let mut i0 = InstBuilder::nop();
        i0.op[0] = 31; // DWRITE
        i0.src_a[0] = 25;
        i0.src_b[0] = 26;
        i0.imm = [5, 0xBEEF];

        let mut i1 = InstBuilder::nop();
        i1.op[0] = 29; // BEQ
        i1.src_a[0] = 24;
        i1.src_b[0] = 24;
        // bit 15 = 1 (branch if equal), signed 13-bit offset = -1 (0x1FFF)
        i1.imm[0] = 0x8000 | 0x1FFF;

        let mut store = TuringMmeProgramStore::new();
        upload_program(&mut store, 1, 0, &[i0.encode(), i1.encode()]);

        let mut interp = TuringMmeInterpreter::new(TuringMmeLimits {
            max_steps: 32,
            max_emitted_methods: 16,
        })
        .unwrap();
        let mut regs = TestRegs::default();
        let mut out = Vec::new();
        let err = interp
            .execute_macro(&store, 1, &[], &mut regs, None, &mut out)
            .unwrap_err();
        assert_eq!(err, TuringMmeError::StepBudgetExceeded { limit: 32 });
        assert_eq!(interp.counters().step_budget_exceeded, 1);
        // Data RAM write at index 5 must be rolled back atomically!
        assert_eq!(interp.data_ram()[5], 0);
        assert_eq!(out, Vec::new());

        // Data RAM OOB rejected cleanly.
        let mut oob = InstBuilder::nop();
        oob.end_next = true;
        oob.op[0] = 30; // DREAD
        oob.src_a[0] = 25;
        oob.imm[0] = u16::try_from(TURING_MME_DRAM_WORDS).unwrap();
        upload_program(
            &mut store,
            2,
            10,
            &[oob.encode(), InstBuilder::nop().encode()],
        );
        let err = interp
            .execute_macro(&store, 2, &[], &mut regs, None, &mut out)
            .unwrap_err();
        assert_eq!(
            err,
            TuringMmeError::DataRamOutOfBounds {
                index: u32::try_from(TURING_MME_DRAM_WORDS).unwrap(),
                is_write: false,
            }
        );
    }
}
