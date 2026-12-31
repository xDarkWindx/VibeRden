//! Pure Maxwell Method Macro Expander (MME, class `0xB197`) loader and deterministic interpreter.
//!
//! Reference semantics verified against `Vibeden/src/video_core/macro.h` and `macro.cpp`
//! and `NVIDIA/open-gpu-doc/classes/3d/clb197.h` (`LOAD_MME_*` at `0x0114..=0x0120`).

use std::collections::BTreeMap;
use std::fmt;

use viberden_state::{SaveState, StateError, StateReader, StateWriter};

use crate::vrtrace::MacroPosition;

/// Maxwell 3D (`0xB197`) MME instruction RAM capacity in 32-bit words (`0x2000`).
pub const MME_CODE_WORDS: usize = 0x2000;
/// Number of Maxwell MME macro entry-point slots (`128`).
pub const MME_MACRO_COUNT: usize = 128;
/// Number of general-purpose 32-bit MME registers (`r0..r7`, with `r0` hardwired to `0`).
const MME_REGISTER_COUNT: usize = 8;

/// `NVB197_LOAD_MME_INSTRUCTION_RAM_POINTER` word offset (`0x0114 / 4`).
pub const LOAD_MME_INSTRUCTION_RAM_POINTER: u16 = 0x0045;
/// `NVB197_LOAD_MME_INSTRUCTION_RAM` word offset (`0x0118 / 4`).
pub const LOAD_MME_INSTRUCTION_RAM: u16 = 0x0046;
/// `NVB197_LOAD_MME_START_ADDRESS_RAM_POINTER` word offset (`0x011C / 4`).
pub const LOAD_MME_START_ADDRESS_RAM_POINTER: u16 = 0x0047;
/// `NVB197_LOAD_MME_START_ADDRESS_RAM` word offset (`0x0120 / 4`).
pub const LOAD_MME_START_ADDRESS_RAM: u16 = 0x0048;

/// First Maxwell 3D method word offset reserved for macro dispatch/arguments (`Regs::NUM_REGS`).
const MME_MACRO_REGISTERS_START: u16 = 0x0E00;
/// `NVB197_FALCON_FIRMWARE_CALL4` word offset (`0x2310 / 4`), sets `shadow_scratch[0] = 1`.
const MME_FALCON_FIRMWARE_CALL4: u16 = 0x08C4;
/// `NVB197_SET_CONSTANT_BUFFER_OFFSET` word offset (`0x238C / 4`).
const MME_CONST_BUFFER_OFFSET: u16 = 0x08E3;
/// First `NVB197_LOAD_CONSTANT_BUFFER_DATA` word offset (`0x2390 / 4`).
const MME_CONST_BUFFER_DATA_FIRST: u16 = 0x08E4;
/// Last `NVB197_LOAD_CONSTANT_BUFFER_DATA` word offset (`0x23CC / 4`).
const MME_CONST_BUFFER_DATA_LAST: u16 = 0x08F3;
/// `NVB197_SHADOW_SCRATCH[0]` word offset (`0x3400 / 4`).
const MME_SHADOW_SCRATCH_BASE: u16 = 0x0D00;

/// Configurable execution ceilings preventing guest infinite loops and method floods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MmeLimits {
    /// Maximum MME instructions executed in a single macro invocation (default: `1_000_000`).
    pub max_steps: u32,
    /// Maximum GPU engine methods emitted in a single macro invocation (default: `1_000_000`).
    pub max_emitted_methods: usize,
}

/// The MME itself has no such limits, and titles do run macros that emit tens of thousands of
/// methods: only a macro that would never end may reach this.
const DEFAULT_MAX_STEPS: u32 = 1_000_000;

impl Default for MmeLimits {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_MAX_STEPS,
            // An instruction emits one method at most.
            max_emitted_methods: DEFAULT_MAX_STEPS as usize,
        }
    }
}

impl MmeLimits {
    /// Validates that all MME ceilings are non-zero.
    pub const fn validate(self) -> Result<(), MmeError> {
        if self.max_steps == 0 {
            return Err(MmeError::InvalidLimit("max_steps must be > 0"));
        }
        if self.max_emitted_methods == 0 {
            return Err(MmeError::InvalidLimit("max_emitted_methods must be > 0"));
        }
        Ok(())
    }
}

/// Deterministic execution and fault counters owned by [`MaxwellMmeState`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MmeCounters {
    /// Successful macro invocations completed.
    pub macros_executed: u64,
    /// Total MME instructions executed (including delay slots).
    pub steps_executed: u64,
    /// Total GPU engine methods emitted by MME `Send` operations.
    pub methods_emitted: u64,
    /// Invocations aborted due to exceeding `MmeLimits::max_steps`.
    pub step_budget_exceeded: u64,
    /// Invocations aborted due to exceeding `MmeLimits::max_emitted_methods`.
    pub emitted_method_budget_exceeded: u64,
    /// Total malformed uploads or execution errors rejected.
    pub errors_rejected: u64,
    /// Reads in [`ProvisionalRegOverlay`] that observed a provisional in-macro write outside the
    /// four mirrored Maxwell 3D special side-effect registers (`0x08C4`/`0x0D00`, `0x08E3..=0x08F3`,
    /// `0x0045..=0x0046`, `0x0047..=0x0048`).
    pub provisional_non_special_reads: u64,
}

/// Decoded MME `MethodAddress` register (12-bit method offset + 6-bit auto-increment).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MmeMethodAddress {
    /// 12-bit target method word offset (`bits [0..12)`).
    pub address: u16,
    /// 6-bit auto-increment added to `address` after each `Send` (`bits [12..18)`).
    pub increment: u8,
}

impl MmeMethodAddress {
    /// Decodes a raw 32-bit MME method address word.
    #[must_use]
    pub const fn decode(raw: u32) -> Self {
        let [b0, b1, _, _] = (raw & 0x0FFF).to_le_bytes();
        let [inc, _, _, _] = (raw.wrapping_shr(12) & 0x3F).to_le_bytes();
        Self {
            address: u16::from_le_bytes([b0, b1]),
            increment: inc,
        }
    }

    fn advance(&mut self) {
        self.address = self.address.wrapping_add(u16::from(self.increment)) & 0x0FFF;
    }
}

/// One GPU engine method emitted by MME execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MmeEmittedMethod {
    /// 12-bit target method word offset.
    pub method: u16,
    /// 32-bit method argument word.
    pub arg: u32,
}

/// Transactional Maxwell 3D register file backing MME `Read` and `Send` provisional writes.
pub trait MmeRegisterFile {
    /// When `true`, `write_provisional` is observable only by `read_reg` within the same macro
    /// execution, so compiled macros containing no `Read` instructions may skip it.
    const PROVISIONAL_ONLY_FOR_READS: bool = false;

    /// Whether the value of the register is there. If not, a macro that reads it does nothing and
    /// is to be run again when it is.
    fn is_known(&self, _method: u16) -> bool {
        true
    }
    /// Reads the current 12-bit Maxwell 3D register value, observing provisional writes.
    fn read_reg(&mut self, method: u16) -> u32;
    /// Records a provisional register write (and register-visible side effects) emitted by `Send`.
    fn write_provisional(&mut self, method: u16, arg: u32);
    /// Commits provisional writes after successful macro completion.
    fn commit(&mut self);
    /// Discards provisional writes after a macro execution fault.
    fn rollback(&mut self);
}

struct NoopMmeRegisterFile;

impl MmeRegisterFile for NoopMmeRegisterFile {
    const PROVISIONAL_ONLY_FOR_READS: bool = true;

    #[expect(
        clippy::inline_always,
        reason = "part of the per-method dispatch loop, kept flattened"
    )]
    #[inline(always)]
    fn read_reg(&mut self, _method: u16) -> u32 {
        0
    }

    #[inline(always)]
    fn write_provisional(&mut self, _method: u16, _arg: u32) {}

    #[inline(always)]
    fn commit(&mut self) {}

    #[inline(always)]
    fn rollback(&mut self) {}
}

/// Returns `true` for Maxwell 3D registers participating in the four mirrored in-macro side effects.
const fn is_mirrored_special_reg(method: u16) -> bool {
    matches!(
        method,
        MME_FALCON_FIRMWARE_CALL4
            | MME_SHADOW_SCRATCH_BASE
            | MME_CONST_BUFFER_OFFSET
            | MME_CONST_BUFFER_DATA_FIRST
            ..=MME_CONST_BUFFER_DATA_LAST
                | LOAD_MME_INSTRUCTION_RAM_POINTER
                | LOAD_MME_INSTRUCTION_RAM
                | LOAD_MME_START_ADDRESS_RAM_POINTER
                | LOAD_MME_START_ADDRESS_RAM
    )
}

/// Read-callback overlay policy for [`MaxwellMmeState::execute_macro`].
///
/// Buffers provisional writes emitted by MME `Send` in `overrides` so subsequent MME `Read`
/// instructions within the same macro observe them without mutating caller state:
/// - Mirrors the four Maxwell 3D register-visible side effects:
///   1. `NVB197_FALCON_FIRMWARE_CALL4` (`0x08C4`) sets `shadow_scratch[0]` (`0x0D00`) to `1`.
///   2. `NVB197_LOAD_CONSTANT_BUFFER_DATA` (`0x08E4..=0x08F3`) advances `const_buffer.offset`
///      (`0x08E3`) by `4`.
///   3. `LOAD_MME_INSTRUCTION_RAM` (`0x0046`) increments `LOAD_MME_INSTRUCTION_RAM_POINTER`
///      (`0x0045`) by `1`.
///   4. `LOAD_MME_START_ADDRESS_RAM` (`0x0048`) increments `LOAD_MME_START_ADDRESS_RAM_POINTER`
///      (`0x0047`) by `1`.
/// - Transactional rollback on error: `overrides` is cleared on [`MmeRegisterFile::rollback`]
///   without touching the caller's underlying register state.
/// - Diagnostic accounting: reads hitting a provisional override outside the four mirrored
///   special side-effect groups increment [`MmeCounters::provisional_non_special_reads`].
struct ProvisionalRegOverlay<F> {
    read_base: F,
    overrides: BTreeMap<u16, u32>,
    provisional_non_special_reads: u64,
}

impl<F: FnMut(u16) -> u32> ProvisionalRegOverlay<F> {
    fn new(read_base: F) -> Self {
        Self {
            read_base,
            overrides: BTreeMap::new(),
            provisional_non_special_reads: 0,
        }
    }
}

impl<F: FnMut(u16) -> u32> MmeRegisterFile for ProvisionalRegOverlay<F> {
    const PROVISIONAL_ONLY_FOR_READS: bool = true;

    fn read_reg(&mut self, method: u16) -> u32 {
        if let Some(&value) = self.overrides.get(&method) {
            if !is_mirrored_special_reg(method) {
                self.provisional_non_special_reads =
                    self.provisional_non_special_reads.saturating_add(1);
            }
            return value;
        }
        (self.read_base)(method)
    }

    fn write_provisional(&mut self, method: u16, arg: u32) {
        if method >= MME_MACRO_REGISTERS_START {
            return;
        }
        self.overrides.insert(method, arg);
        match method {
            MME_FALCON_FIRMWARE_CALL4 => {
                self.overrides.insert(MME_SHADOW_SCRATCH_BASE, 1);
            }
            MME_CONST_BUFFER_DATA_FIRST..=MME_CONST_BUFFER_DATA_LAST => {
                let next = self.read_reg(MME_CONST_BUFFER_OFFSET).wrapping_add(4);
                self.overrides.insert(MME_CONST_BUFFER_OFFSET, next);
            }
            LOAD_MME_INSTRUCTION_RAM => {
                let next = self
                    .read_reg(LOAD_MME_INSTRUCTION_RAM_POINTER)
                    .wrapping_add(1);
                self.overrides
                    .insert(LOAD_MME_INSTRUCTION_RAM_POINTER, next);
            }
            LOAD_MME_START_ADDRESS_RAM => {
                let next = self
                    .read_reg(LOAD_MME_START_ADDRESS_RAM_POINTER)
                    .wrapping_add(1);
                self.overrides
                    .insert(LOAD_MME_START_ADDRESS_RAM_POINTER, next);
            }
            _ => {}
        }
    }

    fn commit(&mut self) {
        self.overrides.clear();
    }

    fn rollback(&mut self) {
        self.overrides.clear();
    }
}

/// Fail-closed error returned by [`MaxwellMmeState`] on malformed uploads or guest bytecode faults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MmeError {
    /// Caller supplied an invalid [`MmeLimits`] configuration.
    InvalidLimit(&'static str),
    /// Unrecognized upload method word offset (not one of `LOAD_MME_*`).
    UnsupportedUploadMethod(u16),
    /// Instruction RAM pointer or snapshot length exceeded [`MME_CODE_WORDS`].
    InstructionRamOutOfBounds(usize),
    /// Macro slot index exceeded [`MME_MACRO_COUNT`].
    MacroIndexOutOfBounds(u16),
    /// Duplicate macro slot index in an imported snapshot.
    DuplicateMacroPosition(u16),
    /// Requested macro slot has no start address bound.
    MacroNotLoaded(usize),
    /// Macro program counter landed outside instruction RAM bounds.
    ProgramCounterOutOfBounds(i64),
    /// Encoded opcode used reserved `Operation::Unused (6)`.
    InvalidOperation(u8),
    /// Encoded ALU opcode used a reserved ALU operation (`4..=7` or `>= 13`).
    InvalidAluOperation(u8),
    /// Guest placed a `Branch` instruction inside a delay slot.
    BranchInDelaySlot,
    /// Macro attempted to fetch more parameters than supplied by the invocation.
    ParameterUnderflow,
    /// Macro exceeded [`MmeLimits::max_steps`].
    StepBudgetExceeded {
        /// Configured instruction step ceiling.
        limit: u32,
    },
    /// Macro exceeded [`MmeLimits::max_emitted_methods`].
    EmittedMethodBudgetExceeded {
        /// Configured emitted-method ceiling.
        limit: usize,
    },
}

impl fmt::Display for MmeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimit(msg) => write!(f, "invalid MME limit: {msg}"),
            Self::UnsupportedUploadMethod(m) => {
                write!(f, "unsupported MME upload method 0x{m:04x}")
            }
            Self::InstructionRamOutOfBounds(idx) => {
                write!(f, "MME instruction RAM index {idx} out of bounds")
            }
            Self::MacroIndexOutOfBounds(idx) => {
                write!(f, "MME macro slot index {idx} out of bounds")
            }
            Self::DuplicateMacroPosition(idx) => {
                write!(f, "duplicate MME macro slot index {idx} in snapshot")
            }
            Self::MacroNotLoaded(idx) => write!(f, "MME macro slot {idx} is not loaded"),
            Self::ProgramCounterOutOfBounds(pc) => {
                write!(f, "MME program counter {pc} out of bounds")
            }
            Self::InvalidOperation(op) => write!(f, "invalid MME operation code {op}"),
            Self::InvalidAluOperation(op) => write!(f, "invalid MME ALU operation code {op}"),
            Self::BranchInDelaySlot => write!(f, "MME branch instruction in delay slot"),
            Self::ParameterUnderflow => write!(f, "MME macro parameter underflow"),
            Self::StepBudgetExceeded { limit } => {
                write!(f, "MME step budget exceeded (limit {limit})")
            }
            Self::EmittedMethodBudgetExceeded { limit } => {
                write!(f, "MME emitted method budget exceeded (limit {limit})")
            }
        }
    }
}

impl std::error::Error for MmeError {}

const MAX_COMPILED_MACRO_SPAN: usize = 256;

#[derive(Debug, Clone, Copy)]
enum StraightEmit {
    Const { method: u16, arg: u32 },
    Param { method: u16, param_idx: u16 },
}

#[derive(Debug, Clone)]
struct StraightTemplate {
    step_count: u32,
    min_params: usize,
    emits: Box<[StraightEmit]>,
}

const OP_KIND_ALU_BASE: u8 = 0; // 0..=12 match Maxwell ALU ops directly
const OP_KIND_ADD_IMM: u8 = 16;
const OP_KIND_EXTRACT_INSERT: u8 = 17;
const OP_KIND_EXTRACT_SHL_IMM: u8 = 18;
const OP_KIND_EXTRACT_SHL_REG: u8 = 19;
const OP_KIND_READ: u8 = 20;
const OP_KIND_BRANCH: u8 = 21;
const OP_KIND_NOP: u8 = 22;
const OP_KIND_SET_METHOD_CONST: u8 = 23;
const OP_KIND_SET_METHOD_SEND_PARAM: u8 = 24;
const OP_KIND_SET_METHOD_SEND_IMM: u8 = 25;
const OP_KIND_SEND_REG: u8 = 26;
const OP_KIND_SEND_IMM: u8 = 27;
const OP_KIND_FETCH_PARAM: u8 = 28;
const OP_KIND_FETCH_AND_SEND_REG: u8 = 29;

#[derive(Debug, Clone, Copy)]
struct PredecodedMmeInsn {
    kind: u8,
    res_op: u8,
    dst: u8,
    src_a: u8,
    src_b: u8,
    bf_src: u8,
    bf_dst: u8,
    is_exit: bool,
    arg_word: u32,
}

#[derive(Debug, Clone)]
struct FastVmMacro {
    insns: Box<[PredecodedMmeInsn]>,
    entry_rel: usize,
    reads_registers: bool,
}

#[derive(Debug, Clone)]
enum CompiledMmeMacro {
    Straight(Box<StraightTemplate>),
    FastVm(Box<FastVmMacro>),
    Fallback,
}

/// Pure Maxwell 3D (`0xB197`) MME instruction RAM, macro table, and deterministic interpreter.
#[derive(Debug, Clone)]
pub struct MaxwellMmeState {
    limits: MmeLimits,
    counters: MmeCounters,
    code_ram: Box<[u32]>,
    loaded_words: usize,
    positions: [Option<u32>; MME_MACRO_COUNT],
    compiled: Box<[Option<CompiledMmeMacro>]>,
    instruction_ptr: usize,
    start_address_ptr: usize,
}

/// The program that the guest loaded. What was compiled from it is made anew.
impl SaveState for MaxwellMmeState {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        let (ram, positions) = self.export_snapshot();
        ram.save(w)?;
        w.put_len(positions.len());
        for position in positions {
            position.index.save(w)?;
            position.start_word.save(w)?;
        }
        self.instruction_ptr.save(w)?;
        self.start_address_ptr.save(w)
    }

    fn load(_r: &mut StateReader<'_>) -> Result<Self, StateError> {
        Err(StateError::MissingHost("MaxwellMmeState"))
    }

    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        let ram = Vec::load(r)?;
        let mut positions = Vec::new();
        for _ in 0..r.get_len(6)? {
            let index = SaveState::load(r)?;
            let start_word = SaveState::load(r)?;
            positions.push(MacroPosition { index, start_word });
        }
        self.import_snapshot(&ram, &positions)
            .map_err(|_| StateError::Value("macros of the 3D engine"))?;
        self.instruction_ptr.restore(r)?;
        self.start_address_ptr.restore(r)
    }
}

impl MaxwellMmeState {
    /// Creates a zeroed MME state with validated execution ceilings.
    pub fn new(limits: MmeLimits) -> Result<Self, MmeError> {
        limits.validate()?;
        Ok(Self {
            limits,
            counters: MmeCounters::default(),
            code_ram: vec![0_u32; MME_CODE_WORDS].into_boxed_slice(),
            loaded_words: 0,
            positions: [None; MME_MACRO_COUNT],
            compiled: vec![None; MME_MACRO_COUNT].into_boxed_slice(),
            instruction_ptr: 0,
            start_address_ptr: 0,
        })
    }

    fn invalidate_compiled_all(&mut self) {
        for slot in &mut self.compiled {
            *slot = None;
        }
    }

    /// Returns the active MME execution limits.
    #[must_use]
    pub const fn limits(&self) -> MmeLimits {
        self.limits
    }

    /// Returns a snapshot of deterministic MME counters.
    #[must_use]
    pub const fn counters(&self) -> MmeCounters {
        self.counters
    }

    /// Returns the bound start word in instruction RAM for `macro_index`, if loaded.
    #[must_use]
    pub fn macro_start_word(&self, macro_index: usize) -> Option<u32> {
        self.positions.get(macro_index).copied().flatten()
    }

    /// Processes one of the four `LOAD_MME_*` upload methods (`0x0045..=0x0048`).
    pub fn write_upload_method(&mut self, method: u16, arg: u32) -> Result<(), MmeError> {
        let res = match method {
            LOAD_MME_INSTRUCTION_RAM_POINTER => self.set_instruction_ptr(arg),
            LOAD_MME_INSTRUCTION_RAM => self.push_instruction_word(arg),
            LOAD_MME_START_ADDRESS_RAM_POINTER => self.set_start_address_ptr(arg),
            LOAD_MME_START_ADDRESS_RAM => self.bind_start_address(arg),
            _ => Err(MmeError::UnsupportedUploadMethod(method)),
        };
        if res.is_err() {
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
        }
        res
    }

    fn set_instruction_ptr(&mut self, arg: u32) -> Result<(), MmeError> {
        let ptr =
            usize::try_from(arg).map_err(|_| MmeError::InstructionRamOutOfBounds(usize::MAX))?;
        if ptr >= MME_CODE_WORDS {
            return Err(MmeError::InstructionRamOutOfBounds(ptr));
        }
        self.instruction_ptr = ptr;
        Ok(())
    }

    fn push_instruction_word(&mut self, arg: u32) -> Result<(), MmeError> {
        let Some(slot) = self.code_ram.get_mut(self.instruction_ptr) else {
            return Err(MmeError::InstructionRamOutOfBounds(self.instruction_ptr));
        };
        let changed = *slot != arg;
        *slot = arg;
        self.instruction_ptr = self.instruction_ptr.saturating_add(1);
        self.loaded_words = self.loaded_words.max(self.instruction_ptr);
        if changed {
            self.invalidate_compiled_all();
        }
        Ok(())
    }

    fn set_start_address_ptr(&mut self, arg: u32) -> Result<(), MmeError> {
        let idx = u16::try_from(arg).unwrap_or(u16::MAX);
        if usize::from(idx) >= MME_MACRO_COUNT {
            return Err(MmeError::MacroIndexOutOfBounds(idx));
        }
        self.start_address_ptr = usize::from(idx);
        Ok(())
    }

    fn bind_start_address(&mut self, arg: u32) -> Result<(), MmeError> {
        let ptr_u16 = u16::try_from(self.start_address_ptr).unwrap_or(u16::MAX);
        let Some(slot) = self.positions.get_mut(self.start_address_ptr) else {
            return Err(MmeError::MacroIndexOutOfBounds(ptr_u16));
        };
        let start =
            usize::try_from(arg).map_err(|_| MmeError::InstructionRamOutOfBounds(usize::MAX))?;
        if start >= MME_CODE_WORDS {
            return Err(MmeError::InstructionRamOutOfBounds(start));
        }
        *slot = Some(arg);
        if let Some(c) = self.compiled.get_mut(self.start_address_ptr) {
            *c = None;
        }
        self.start_address_ptr = self.start_address_ptr.saturating_add(1);
        let needed_words = start.saturating_add(1);
        self.loaded_words = self.loaded_words.max(needed_words);
        Ok(())
    }

    /// Atomically imports instruction RAM and macro entry points from a `.vrtrace`
    /// [`crate::vrtrace::EngineState`] snapshot.
    pub fn import_snapshot(
        &mut self,
        macro_ram: &[u32],
        macro_positions: &[MacroPosition],
    ) -> Result<(), MmeError> {
        if macro_ram.len() > MME_CODE_WORDS {
            self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
            return Err(MmeError::InstructionRamOutOfBounds(macro_ram.len()));
        }
        let mut next_positions = [None; MME_MACRO_COUNT];
        for pos in macro_positions {
            let Some(slot) = next_positions.get_mut(usize::from(pos.index)) else {
                self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
                return Err(MmeError::MacroIndexOutOfBounds(pos.index));
            };
            if slot.is_some() {
                self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
                return Err(MmeError::DuplicateMacroPosition(pos.index));
            }
            let start = usize::try_from(pos.start_word).unwrap_or(usize::MAX);
            if start >= macro_ram.len() {
                self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
                return Err(MmeError::ProgramCounterOutOfBounds(i64::from(
                    pos.start_word,
                )));
            }
            *slot = Some(pos.start_word);
        }

        self.code_ram.fill(0);
        if let Some(dst) = self.code_ram.get_mut(..macro_ram.len()) {
            dst.copy_from_slice(macro_ram);
        }
        self.loaded_words = macro_ram.len();
        self.positions = next_positions;
        self.invalidate_compiled_all();
        self.instruction_ptr = 0;
        self.start_address_ptr = 0;
        Ok(())
    }

    /// Exports instruction RAM and bound macro entry points in `.vrtrace`
    /// [`crate::vrtrace::EngineState`] format (`macro_ram`, `macro_positions`).
    #[must_use]
    pub fn export_snapshot(&self) -> (Vec<u32>, Vec<MacroPosition>) {
        let ram = self
            .code_ram
            .get(..self.loaded_words)
            .map_or_else(Vec::new, <[u32]>::to_vec);
        let mut positions = Vec::new();
        for (idx, maybe_start) in self.positions.iter().enumerate() {
            if let Some(start_word) = *maybe_start
                && let Ok(index) = u16::try_from(idx)
            {
                positions.push(MacroPosition { index, start_word });
            }
        }
        (ram, positions)
    }

    /// Executes the macro bound at `macro_index` with `params`, reading engine registers via
    /// `read_reg` (overlaid with provisional in-macro writes) and appending emitted GPU methods
    /// into caller-owned `out`.
    ///
    /// On error, truncates `out` back to its initial length and increments fault counters.
    pub fn execute_macro<F>(
        &mut self,
        macro_index: usize,
        params: &[u32],
        read_reg: F,
        out: &mut Vec<MmeEmittedMethod>,
    ) -> Result<(), MmeError>
    where
        F: FnMut(u16) -> u32,
    {
        let mut overlay = ProvisionalRegOverlay::new(read_reg);
        let res = self.execute_macro_with_registers(macro_index, params, &mut overlay, out);
        self.counters.provisional_non_special_reads = self
            .counters
            .provisional_non_special_reads
            .saturating_add(overlay.provisional_non_special_reads);
        res
    }

    /// Executes the macro bound at `macro_index` with `params` against a transactional
    /// [`MmeRegisterFile`], appending emitted GPU methods into caller-owned `out`.
    ///
    /// On success, calls [`MmeRegisterFile::commit`]. On error, truncates `out` back to its
    /// initial length, calls [`MmeRegisterFile::rollback`], and increments fault counters.
    pub fn execute_macro_with_registers<R: MmeRegisterFile>(
        &mut self,
        macro_index: usize,
        params: &[u32],
        regs: &mut R,
        out: &mut Vec<MmeEmittedMethod>,
    ) -> Result<(), MmeError> {
        let start_out_len = out.len();
        let outcome = self.execute_macro_inner(macro_index, params, regs, out);
        match outcome {
            Ok(()) => {
                regs.commit();
                self.counters.macros_executed = self.counters.macros_executed.saturating_add(1);
                Ok(())
            }
            Err(err) => {
                out.truncate(start_out_len);
                regs.rollback();
                self.counters.errors_rejected = self.counters.errors_rejected.saturating_add(1);
                if matches!(err, MmeError::StepBudgetExceeded { .. }) {
                    self.counters.step_budget_exceeded =
                        self.counters.step_budget_exceeded.saturating_add(1);
                } else if matches!(err, MmeError::EmittedMethodBudgetExceeded { .. }) {
                    self.counters.emitted_method_budget_exceeded = self
                        .counters
                        .emitted_method_budget_exceeded
                        .saturating_add(1);
                }
                Err(err)
            }
        }
    }

    /// Hot-path macro entry point for [`super::Maxwell3dEngine`]: skips constructing
    /// [`super::reg_file::FastMaxwell3dProvisionalView`] (and resetting `ProvisionalRegScratch`)
    /// whenever the compiled macro contains no `Read` instructions.
    pub(crate) fn execute_macro_for_engine(
        &mut self,
        macro_index: usize,
        params: &[u32],
        bank: &super::RegisterBank<
            { super::MAXWELL_3D_REG_COUNT },
            { super::MAXWELL_3D_DIRTY_WORDS },
        >,
        scratch: &mut super::reg_file::ProvisionalRegScratch,
        out: &mut Vec<MmeEmittedMethod>,
    ) -> Result<(), MmeError> {
        if self.macro_needs_register_reads(macro_index)? {
            let mut provisional_view =
                super::reg_file::FastMaxwell3dProvisionalView::new(bank, scratch);
            self.execute_macro_with_registers(macro_index, params, &mut provisional_view, out)
        } else {
            let mut noop = NoopMmeRegisterFile;
            self.execute_macro_with_registers(macro_index, params, &mut noop, out)
        }
    }

    fn macro_needs_register_reads(&mut self, macro_index: usize) -> Result<bool, MmeError> {
        let Some(slot) = self.positions.get(macro_index) else {
            let idx = u16::try_from(macro_index).unwrap_or(u16::MAX);
            return Err(MmeError::MacroIndexOutOfBounds(idx));
        };
        let Some(start_word) = *slot else {
            return Err(MmeError::MacroNotLoaded(macro_index));
        };
        self.ensure_compiled(macro_index, start_word);
        match self.compiled.get(macro_index).and_then(Option::as_ref) {
            Some(CompiledMmeMacro::Straight(_)) => Ok(false),
            Some(CompiledMmeMacro::FastVm(vm)) => Ok(vm.reads_registers),
            Some(CompiledMmeMacro::Fallback) | None => Ok(true),
        }
    }

    fn ensure_compiled(&mut self, macro_index: usize, start_word: u32) {
        if self.compiled.get(macro_index).is_some_and(Option::is_some) {
            return;
        }
        let compiled = usize::try_from(start_word)
            .ok()
            .filter(|&pc| pc < MME_CODE_WORDS)
            .map_or(CompiledMmeMacro::Fallback, |pc| {
                compile_mme32_macro(&self.code_ram, pc)
            });
        if let Some(slot) = self.compiled.get_mut(macro_index) {
            *slot = Some(compiled);
        }
    }

    fn execute_macro_inner<R: MmeRegisterFile>(
        &mut self,
        macro_index: usize,
        params: &[u32],
        regs: &mut R,
        out: &mut Vec<MmeEmittedMethod>,
    ) -> Result<(), MmeError> {
        let Some(slot) = self.positions.get(macro_index) else {
            let idx = u16::try_from(macro_index).unwrap_or(u16::MAX);
            return Err(MmeError::MacroIndexOutOfBounds(idx));
        };
        let Some(start_word) = *slot else {
            return Err(MmeError::MacroNotLoaded(macro_index));
        };
        if params.is_empty() {
            return Err(MmeError::ParameterUnderflow);
        }
        self.ensure_compiled(macro_index, start_word);
        if let Some(compiled) = self.compiled.get(macro_index).and_then(Option::as_ref) {
            match compiled {
                CompiledMmeMacro::Straight(t)
                    if params.len() >= t.min_params
                        && t.step_count <= self.limits.max_steps
                        && t.emits.len() <= self.limits.max_emitted_methods =>
                {
                    out.reserve(t.emits.len());
                    for &emit in &t.emits {
                        let (method, arg) = match emit {
                            StraightEmit::Const { method, arg } => (method, arg),
                            StraightEmit::Param { method, param_idx } => (
                                method,
                                params.get(usize::from(param_idx)).copied().unwrap_or(0),
                            ),
                        };
                        out.push(MmeEmittedMethod { method, arg });
                        if !R::PROVISIONAL_ONLY_FOR_READS {
                            regs.write_provisional(method, arg);
                        }
                    }
                    self.counters.steps_executed = self
                        .counters
                        .steps_executed
                        .saturating_add(u64::from(t.step_count));
                    self.counters.methods_emitted = self
                        .counters
                        .methods_emitted
                        .saturating_add(u64::try_from(t.emits.len()).unwrap_or(u64::MAX));
                    return Ok(());
                }
                CompiledMmeMacro::Straight(_) | CompiledMmeMacro::Fallback => {}
                CompiledMmeMacro::FastVm(vm) => {
                    let (steps, emitted, outcome) =
                        if !vm.reads_registers && R::PROVISIONAL_ONLY_FOR_READS {
                            let mut noop = NoopMmeRegisterFile;
                            run_fast_vm(vm, self.limits, params, &mut noop, out)
                        } else {
                            run_fast_vm(vm, self.limits, params, regs, out)
                        };
                    self.counters.steps_executed = self
                        .counters
                        .steps_executed
                        .saturating_add(u64::from(steps));
                    self.counters.methods_emitted = self
                        .counters
                        .methods_emitted
                        .saturating_add(u64::try_from(emitted).unwrap_or(u64::MAX));
                    return outcome;
                }
            }
        }
        let Some(&first_param) = params.first() else {
            return Err(MmeError::ParameterUnderflow);
        };
        let start_pc = usize::try_from(start_word)
            .map_err(|_| MmeError::ProgramCounterOutOfBounds(i64::from(start_word)))?;
        let mut exec = MmeExecState {
            code_ram: &self.code_ram,
            limits: self.limits,
            registers: [0, first_param, 0, 0, 0, 0, 0, 0],
            params,
            next_param: 1,
            pc: start_pc,
            delayed_pc: None,
            method_address: MmeMethodAddress::default(),
            carry_flag: false,
            steps_executed: 0,
            methods_emitted: 0,
        };
        let run_res = exec.run(regs, out);
        self.counters.steps_executed = self
            .counters
            .steps_executed
            .saturating_add(u64::from(exec.steps_executed));
        self.counters.methods_emitted = self
            .counters
            .methods_emitted
            .saturating_add(u64::try_from(exec.methods_emitted).unwrap_or(u64::MAX));
        run_res
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "one arm per predecoded instruction kind"
)]
fn compile_mme32_macro(code_ram: &[u32], start_pc: usize) -> CompiledMmeMacro {
    let mut worklist: Vec<(usize, bool)> = Vec::with_capacity(32);
    let mut visited_normal: Vec<usize> = Vec::with_capacity(32);
    let mut visited_delay: Vec<usize> = Vec::with_capacity(16);
    worklist.push((start_pc, false));
    let mut min_pc = start_pc;
    let mut max_pc = start_pc;
    let mut reads_registers = false;
    let mut has_branch = false;

    while let Some((pc, is_delay_slot)) = worklist.pop() {
        if pc >= MME_CODE_WORDS {
            return CompiledMmeMacro::Fallback;
        }
        let seen = if is_delay_slot {
            &mut visited_delay
        } else {
            &mut visited_normal
        };
        if seen.contains(&pc) {
            continue;
        }
        seen.push(pc);
        min_pc = min_pc.min(pc);
        max_pc = max_pc.max(pc);
        if max_pc.saturating_sub(min_pc) >= MAX_COMPILED_MACRO_SPAN {
            return CompiledMmeMacro::Fallback;
        }
        let Some(&word) = code_ram.get(pc) else {
            return CompiledMmeMacro::Fallback;
        };
        let op = u8_low(word & 0x7);
        let is_exit = (word.wrapping_shr(7) & 1) != 0;
        match op {
            0 => {
                let alu_op = u8_low(word.wrapping_shr(17) & 0x1F);
                if !matches!(alu_op, 0..=3 | 8..=12) {
                    return CompiledMmeMacro::Fallback;
                }
            }
            1..=4 => {}
            5 => {
                reads_registers = true;
            }
            7 => {
                if is_delay_slot {
                    return CompiledMmeMacro::Fallback;
                }
                has_branch = true;
                let Ok(target) = compute_branch_target(pc, sign_extend_imm18(word)) else {
                    return CompiledMmeMacro::Fallback;
                };
                let annul = (word.wrapping_shr(5) & 1) != 0;
                let next_pc = pc.saturating_add(1);
                worklist.push((target, false));
                if !annul || is_exit {
                    worklist.push((next_pc, true));
                }
                if !is_exit {
                    worklist.push((next_pc, false));
                }
                continue;
            }
            _ => return CompiledMmeMacro::Fallback,
        }
        if !is_delay_slot {
            let next_pc = pc.saturating_add(1);
            if is_exit {
                worklist.push((next_pc, true));
            } else {
                worklist.push((next_pc, false));
            }
        }
    }

    let span = max_pc.saturating_sub(min_pc).saturating_add(1);
    let mut insns = Vec::with_capacity(span);
    for rel in 0..span {
        let abs_pc = min_pc.saturating_add(rel);
        let word = code_ram.get(abs_pc).copied().unwrap_or(0);
        let op = u8_low(word & 0x7);
        let res_op = u8_low(word.wrapping_shr(4) & 0x7);
        let is_exit = (word.wrapping_shr(7) & 1) != 0;
        let dst = u8_low(word.wrapping_shr(8) & 0x7);
        let src_a = u8_low(word.wrapping_shr(11) & 0x7);
        let src_b = u8_low(word.wrapping_shr(14) & 0x7);
        let bf_src = u8_low(word.wrapping_shr(17) & 0x1F);
        let bf_dst = u8_low(word.wrapping_shr(27) & 0x1F);
        let (kind, arg_word) = match op {
            0 => {
                let alu_op = u8_low(word.wrapping_shr(17) & 0x1F);
                (OP_KIND_ALU_BASE.wrapping_add(alu_op), 0)
            }
            1 => {
                let imm = sign_extend_imm18_u32(word);
                let fused = match res_op {
                    0 => OP_KIND_FETCH_PARAM,
                    1 if dst == 0 => OP_KIND_NOP,
                    2 if src_a == 0 && dst == 0 => OP_KIND_SET_METHOD_CONST,
                    3 if imm == 0 => OP_KIND_FETCH_AND_SEND_REG,
                    4 if dst == 0 && imm == 0 => OP_KIND_SEND_REG,
                    4 if dst == 0 && src_a == 0 => OP_KIND_SEND_IMM,
                    6 if src_a == 0 && dst == 0 => OP_KIND_SET_METHOD_SEND_PARAM,
                    7 if src_a == 0 && dst == 0 => OP_KIND_SET_METHOD_SEND_IMM,
                    _ => OP_KIND_ADD_IMM,
                };
                (fused, imm)
            }
            2 => (
                OP_KIND_EXTRACT_INSERT,
                bitfield_mask(word.wrapping_shr(22) & 0x1F),
            ),
            3 => (
                OP_KIND_EXTRACT_SHL_IMM,
                bitfield_mask(word.wrapping_shr(22) & 0x1F),
            ),
            4 => (
                OP_KIND_EXTRACT_SHL_REG,
                bitfield_mask(word.wrapping_shr(22) & 0x1F),
            ),
            5 => (OP_KIND_READ, sign_extend_imm18_u32(word)),
            7 => {
                let flags = u8_low(word.wrapping_shr(4) & 0x3);
                let target_abs =
                    compute_branch_target(abs_pc, sign_extend_imm18(word)).unwrap_or(abs_pc);
                let target_rel = target_abs.saturating_sub(min_pc);
                let target_u32 = u32::try_from(target_rel).unwrap_or(0);
                // Store branch flags (`bit 0 = cond_not_zero`, `bit 1 = annul`) in `res_op`.
                insns.push(PredecodedMmeInsn {
                    kind: OP_KIND_BRANCH,
                    res_op: flags,
                    dst,
                    src_a,
                    src_b,
                    bf_src: 0,
                    bf_dst: 0,
                    is_exit,
                    arg_word: target_u32,
                });
                continue;
            }
            _ => (OP_KIND_NOP, 0),
        };
        insns.push(PredecodedMmeInsn {
            kind,
            res_op,
            dst,
            src_a,
            src_b,
            bf_src,
            bf_dst,
            is_exit,
            arg_word,
        });
    }

    let entry_rel = start_pc.saturating_sub(min_pc);
    if !has_branch
        && !reads_registers
        && let Some(straight) = try_compile_straight_template(&insns, entry_rel)
    {
        return CompiledMmeMacro::Straight(Box::new(straight));
    }

    CompiledMmeMacro::FastVm(Box::new(FastVmMacro {
        insns: insns.into_boxed_slice(),
        entry_rel,
        reads_registers,
    }))
}

#[derive(Debug, Clone, Copy)]
enum SymVal {
    Const(u32),
    Param(u16),
    Dynamic,
}

fn emit_sym(
    method_known: bool,
    method_address: &mut MmeMethodAddress,
    emits: &mut Vec<StraightEmit>,
    val: SymVal,
) -> Option<()> {
    if !method_known {
        return None;
    }
    let method = method_address.address;
    match val {
        SymVal::Const(arg) => emits.push(StraightEmit::Const { method, arg }),
        SymVal::Param(param_idx) => emits.push(StraightEmit::Param { method, param_idx }),
        SymVal::Dynamic => return None,
    }
    method_address.advance();
    Some(())
}

#[expect(
    clippy::too_many_lines,
    reason = "one arm per instruction the straight-line template accepts"
)]
fn try_compile_straight_template(
    insns: &[PredecodedMmeInsn],
    entry_rel: usize,
) -> Option<StraightTemplate> {
    let mut regs = [SymVal::Const(0); MME_REGISTER_COUNT];
    regs[1] = SymVal::Param(0);
    let mut next_param: usize = 1;
    let mut min_params: usize = 1;
    let mut method_address = MmeMethodAddress::default();
    let mut method_known = true;
    let mut carry = false;
    let mut emits: Vec<StraightEmit> = Vec::new();
    let mut pc = entry_rel;
    let mut step_count: u32 = 0;
    let mut in_exit_delay = false;

    loop {
        let insn = *insns.get(pc)?;
        step_count = step_count.checked_add(1)?;
        let src_a = regs
            .get(usize::from(insn.src_a))
            .copied()
            .unwrap_or(SymVal::Const(0));
        let src_b = regs
            .get(usize::from(insn.src_b))
            .copied()
            .unwrap_or(SymVal::Const(0));

        let result = match insn.kind {
            OP_KIND_NOP | OP_KIND_FETCH_PARAM => SymVal::Const(0),
            OP_KIND_SET_METHOD_CONST
            | OP_KIND_SET_METHOD_SEND_PARAM
            | OP_KIND_SET_METHOD_SEND_IMM
            | OP_KIND_SEND_IMM => SymVal::Const(insn.arg_word),
            OP_KIND_SEND_REG | OP_KIND_FETCH_AND_SEND_REG => src_a,
            OP_KIND_ADD_IMM => match src_a {
                SymVal::Const(a) => SymVal::Const(a.wrapping_add(insn.arg_word)),
                SymVal::Param(p) if insn.arg_word == 0 => SymVal::Param(p),
                _ => SymVal::Dynamic,
            },
            0..=12 => match (insn.kind, src_a, src_b) {
                (0, SymVal::Const(a), SymVal::Const(b)) => {
                    let (r, c) = a.overflowing_add(b);
                    carry = c;
                    SymVal::Const(r)
                }
                (0, SymVal::Param(p), SymVal::Const(0))
                | (0, SymVal::Const(0), SymVal::Param(p)) => {
                    carry = false;
                    SymVal::Param(p)
                }
                (1, SymVal::Const(a), SymVal::Const(b)) => {
                    let (r1, c1) = a.overflowing_add(b);
                    let (r2, c2) = r1.overflowing_add(u32::from(carry));
                    carry = c1 || c2;
                    SymVal::Const(r2)
                }
                (2, SymVal::Const(a), SymVal::Const(b)) => {
                    let (r, borrow) = a.overflowing_sub(b);
                    carry = !borrow;
                    SymVal::Const(r)
                }
                (3, SymVal::Const(a), SymVal::Const(b)) => {
                    let (r1, b1) = a.overflowing_sub(b);
                    let (r2, b2) = r1.overflowing_sub(u32::from(!carry));
                    carry = !(b1 || b2);
                    SymVal::Const(r2)
                }
                (8, SymVal::Const(a), SymVal::Const(b)) => SymVal::Const(a ^ b),
                (8 | 9, SymVal::Param(p), SymVal::Const(0))
                | (8 | 9, SymVal::Const(0), SymVal::Param(p)) => SymVal::Param(p),
                (9, SymVal::Const(a), SymVal::Const(b)) => SymVal::Const(a | b),
                (10, SymVal::Const(a), SymVal::Const(b)) => SymVal::Const(a & b),
                (11, SymVal::Const(a), SymVal::Const(b)) => SymVal::Const(a & !b),
                (12, SymVal::Const(a), SymVal::Const(b)) => SymVal::Const(!(a & b)),
                (0..=3, _, _) => return None,
                _ => SymVal::Dynamic,
            },
            OP_KIND_EXTRACT_INSERT => match (src_a, src_b) {
                (SymVal::Const(a), SymVal::Const(b)) => {
                    let extracted = b.wrapping_shr(u32::from(insn.bf_src)) & insn.arg_word;
                    let cleared = a & !(insn.arg_word.wrapping_shl(u32::from(insn.bf_dst)));
                    SymVal::Const(
                        cleared.wrapping_add(extracted.wrapping_shl(u32::from(insn.bf_dst))),
                    )
                }
                _ => SymVal::Dynamic,
            },
            OP_KIND_EXTRACT_SHL_IMM => match (src_a, src_b) {
                (SymVal::Const(a), SymVal::Const(b)) => SymVal::Const(
                    (b.wrapping_shr(a) & insn.arg_word).wrapping_shl(u32::from(insn.bf_dst)),
                ),
                _ => SymVal::Dynamic,
            },
            OP_KIND_EXTRACT_SHL_REG => match (src_a, src_b) {
                (SymVal::Const(a), SymVal::Const(b)) => SymVal::Const(
                    (b.wrapping_shr(u32::from(insn.bf_src)) & insn.arg_word).wrapping_shl(a),
                ),
                _ => SymVal::Dynamic,
            },
            _ => return None,
        };

        let mut fetch_sym = || -> Option<SymVal> {
            let idx = u16::try_from(next_param).ok()?;
            next_param = next_param.checked_add(1)?;
            min_params = min_params.max(next_param);
            Some(SymVal::Param(idx))
        };

        let dst = usize::from(insn.dst);
        match insn.res_op {
            0 => {
                let p = fetch_sym()?;
                if dst != 0
                    && let Some(slot) = regs.get_mut(dst)
                {
                    *slot = p;
                }
            }
            1 => {
                if dst != 0
                    && let Some(slot) = regs.get_mut(dst)
                {
                    *slot = result;
                }
            }
            2 => {
                if dst != 0
                    && let Some(slot) = regs.get_mut(dst)
                {
                    *slot = result;
                }
                if let SymVal::Const(v) = result {
                    method_address = MmeMethodAddress::decode(v);
                    method_known = true;
                } else {
                    method_known = false;
                }
            }
            3 => {
                let p = fetch_sym()?;
                if dst != 0
                    && let Some(slot) = regs.get_mut(dst)
                {
                    *slot = p;
                }
                emit_sym(method_known, &mut method_address, &mut emits, result)?;
            }
            4 => {
                if dst != 0
                    && let Some(slot) = regs.get_mut(dst)
                {
                    *slot = result;
                }
                emit_sym(method_known, &mut method_address, &mut emits, result)?;
            }
            5 => {
                let p = fetch_sym()?;
                if dst != 0
                    && let Some(slot) = regs.get_mut(dst)
                {
                    *slot = p;
                }
                if let SymVal::Const(v) = result {
                    method_address = MmeMethodAddress::decode(v);
                    method_known = true;
                } else {
                    method_known = false;
                }
            }
            6 => {
                if dst != 0
                    && let Some(slot) = regs.get_mut(dst)
                {
                    *slot = result;
                }
                let SymVal::Const(v) = result else {
                    return None;
                };
                method_address = MmeMethodAddress::decode(v);
                method_known = true;
                let p = fetch_sym()?;
                emit_sym(method_known, &mut method_address, &mut emits, p)?;
            }
            _ => {
                if dst != 0
                    && let Some(slot) = regs.get_mut(dst)
                {
                    *slot = result;
                }
                let SymVal::Const(v) = result else {
                    return None;
                };
                method_address = MmeMethodAddress::decode(v);
                method_known = true;
                emit_sym(
                    method_known,
                    &mut method_address,
                    &mut emits,
                    SymVal::Const(v.wrapping_shr(12) & 0x3F),
                )?;
            }
        }

        if in_exit_delay {
            return Some(StraightTemplate {
                step_count,
                min_params,
                emits: emits.into_boxed_slice(),
            });
        }
        if insn.is_exit {
            in_exit_delay = true;
        }
        pc = pc.saturating_add(1);
    }
}

#[expect(
    clippy::inline_always,
    reason = "part of the per-method dispatch loop, kept flattened"
)]
#[inline(always)]
fn fast_get_reg(regs: &[u32; MME_REGISTER_COUNT], id: u8) -> u32 {
    regs.get(usize::from(id & 7)).copied().unwrap_or(0)
}

#[expect(
    clippy::inline_always,
    reason = "part of the per-method dispatch loop, kept flattened"
)]
#[inline(always)]
fn fast_set_reg(regs: &mut [u32; MME_REGISTER_COUNT], id: u8, val: u32) {
    if id != 0
        && let Some(slot) = regs.get_mut(usize::from(id & 7))
    {
        *slot = val;
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "flat pre-decoded MME32 VM loop avoids per-instruction recursion and bitfield re-decoding"
)]
fn run_fast_vm<R: MmeRegisterFile>(
    vm: &FastVmMacro,
    limits: MmeLimits,
    params: &[u32],
    reg_file: &mut R,
    out: &mut Vec<MmeEmittedMethod>,
) -> (u32, usize, Result<(), MmeError>) {
    let first_param = params.first().copied().unwrap_or(0);
    let mut registers: [u32; MME_REGISTER_COUNT] = [0, first_param, 0, 0, 0, 0, 0, 0];
    let mut next_param: usize = 1;
    let mut pc: usize = vm.entry_rel;
    let mut method_address = MmeMethodAddress::default();
    let mut carry_flag = false;
    let mut steps_executed: u32 = 0;
    let mut methods_emitted: usize = 0;
    let mut in_delay_slot = false;
    let mut exit_after_delay = false;
    let mut after_delay_pc: usize = 0;
    let insns = &vm.insns;
    let max_steps = limits.max_steps;
    let max_emitted = limits.max_emitted_methods;

    loop {
        if steps_executed >= max_steps {
            return (
                steps_executed,
                methods_emitted,
                Err(MmeError::StepBudgetExceeded { limit: max_steps }),
            );
        }
        let Some(&insn) = insns.get(pc) else {
            return (
                steps_executed,
                methods_emitted,
                Err(MmeError::ProgramCounterOutOfBounds(
                    i64::try_from(pc).unwrap_or(i64::MAX),
                )),
            );
        };
        steps_executed = steps_executed.saturating_add(1);
        let next_pc = pc.saturating_add(1);

        if insn.kind == OP_KIND_BRANCH {
            if in_delay_slot {
                return (
                    steps_executed,
                    methods_emitted,
                    Err(MmeError::BranchInDelaySlot),
                );
            }
            let src_a = fast_get_reg(&registers, insn.src_a);
            let cond_not_zero = (insn.res_op & 1) != 0;
            let taken = if cond_not_zero {
                src_a != 0
            } else {
                src_a == 0
            };
            if taken {
                let target = usize::try_from(insn.arg_word).unwrap_or(0);
                let annul = (insn.res_op & 2) != 0;
                if annul {
                    pc = target;
                } else {
                    in_delay_slot = true;
                    exit_after_delay = false;
                    after_delay_pc = target;
                    pc = next_pc;
                }
            } else if insn.is_exit {
                in_delay_slot = true;
                exit_after_delay = true;
                after_delay_pc = next_pc;
                pc = next_pc;
            } else {
                pc = next_pc;
            }
            continue;
        }

        // Fast fused single-match paths for the most common MME32 instructions.
        match insn.kind {
            OP_KIND_NOP => {}
            OP_KIND_FETCH_PARAM => {
                let Some(&p) = params.get(next_param) else {
                    return (
                        steps_executed,
                        methods_emitted,
                        Err(MmeError::ParameterUnderflow),
                    );
                };
                next_param = next_param.saturating_add(1);
                fast_set_reg(&mut registers, insn.dst, p);
            }
            OP_KIND_SET_METHOD_CONST => {
                method_address = MmeMethodAddress::decode(insn.arg_word);
            }
            OP_KIND_SET_METHOD_SEND_PARAM => {
                method_address = MmeMethodAddress::decode(insn.arg_word);
                let Some(&p) = params.get(next_param) else {
                    return (
                        steps_executed,
                        methods_emitted,
                        Err(MmeError::ParameterUnderflow),
                    );
                };
                next_param = next_param.saturating_add(1);
                if methods_emitted >= max_emitted {
                    return (
                        steps_executed,
                        methods_emitted,
                        Err(MmeError::EmittedMethodBudgetExceeded { limit: max_emitted }),
                    );
                }
                let method = method_address.address;
                out.push(MmeEmittedMethod { method, arg: p });
                if !R::PROVISIONAL_ONLY_FOR_READS || vm.reads_registers {
                    reg_file.write_provisional(method, p);
                }
                methods_emitted = methods_emitted.saturating_add(1);
                method_address.advance();
            }
            OP_KIND_SET_METHOD_SEND_IMM => {
                method_address = MmeMethodAddress::decode(insn.arg_word);
                if methods_emitted >= max_emitted {
                    return (
                        steps_executed,
                        methods_emitted,
                        Err(MmeError::EmittedMethodBudgetExceeded { limit: max_emitted }),
                    );
                }
                let arg = insn.arg_word.wrapping_shr(12) & 0x3F;
                let method = method_address.address;
                out.push(MmeEmittedMethod { method, arg });
                if !R::PROVISIONAL_ONLY_FOR_READS || vm.reads_registers {
                    reg_file.write_provisional(method, arg);
                }
                methods_emitted = methods_emitted.saturating_add(1);
                method_address.advance();
            }
            OP_KIND_SEND_REG => {
                if methods_emitted >= max_emitted {
                    return (
                        steps_executed,
                        methods_emitted,
                        Err(MmeError::EmittedMethodBudgetExceeded { limit: max_emitted }),
                    );
                }
                let arg = fast_get_reg(&registers, insn.src_a);
                let method = method_address.address;
                out.push(MmeEmittedMethod { method, arg });
                if !R::PROVISIONAL_ONLY_FOR_READS || vm.reads_registers {
                    reg_file.write_provisional(method, arg);
                }
                methods_emitted = methods_emitted.saturating_add(1);
                method_address.advance();
            }
            OP_KIND_SEND_IMM => {
                if methods_emitted >= max_emitted {
                    return (
                        steps_executed,
                        methods_emitted,
                        Err(MmeError::EmittedMethodBudgetExceeded { limit: max_emitted }),
                    );
                }
                let arg = insn.arg_word;
                let method = method_address.address;
                out.push(MmeEmittedMethod { method, arg });
                if !R::PROVISIONAL_ONLY_FOR_READS || vm.reads_registers {
                    reg_file.write_provisional(method, arg);
                }
                methods_emitted = methods_emitted.saturating_add(1);
                method_address.advance();
            }
            OP_KIND_FETCH_AND_SEND_REG => {
                let arg = fast_get_reg(&registers, insn.src_a);
                let Some(&p) = params.get(next_param) else {
                    return (
                        steps_executed,
                        methods_emitted,
                        Err(MmeError::ParameterUnderflow),
                    );
                };
                next_param = next_param.saturating_add(1);
                fast_set_reg(&mut registers, insn.dst, p);
                if methods_emitted >= max_emitted {
                    return (
                        steps_executed,
                        methods_emitted,
                        Err(MmeError::EmittedMethodBudgetExceeded { limit: max_emitted }),
                    );
                }
                let method = method_address.address;
                out.push(MmeEmittedMethod { method, arg });
                if !R::PROVISIONAL_ONLY_FOR_READS || vm.reads_registers {
                    reg_file.write_provisional(method, arg);
                }
                methods_emitted = methods_emitted.saturating_add(1);
                method_address.advance();
            }
            _ => {
                let src_a = fast_get_reg(&registers, insn.src_a);
                let src_b = fast_get_reg(&registers, insn.src_b);
                let result = match insn.kind {
                    0 => {
                        let (r, c) = src_a.overflowing_add(src_b);
                        carry_flag = c;
                        r
                    }
                    1 => {
                        let (r1, c1) = src_a.overflowing_add(src_b);
                        let (r2, c2) = r1.overflowing_add(u32::from(carry_flag));
                        carry_flag = c1 || c2;
                        r2
                    }
                    2 => {
                        let (r, borrow) = src_a.overflowing_sub(src_b);
                        carry_flag = !borrow;
                        r
                    }
                    3 => {
                        let (r1, b1) = src_a.overflowing_sub(src_b);
                        let (r2, b2) = r1.overflowing_sub(u32::from(!carry_flag));
                        carry_flag = !(b1 || b2);
                        r2
                    }
                    8 => src_a ^ src_b,
                    9 => src_a | src_b,
                    10 => src_a & src_b,
                    11 => src_a & !src_b,
                    12 => !(src_a & src_b),
                    OP_KIND_ADD_IMM => src_a.wrapping_add(insn.arg_word),
                    OP_KIND_EXTRACT_INSERT => {
                        let extracted = src_b.wrapping_shr(u32::from(insn.bf_src)) & insn.arg_word;
                        let cleared = src_a & !(insn.arg_word.wrapping_shl(u32::from(insn.bf_dst)));
                        cleared.wrapping_add(extracted.wrapping_shl(u32::from(insn.bf_dst)))
                    }
                    OP_KIND_EXTRACT_SHL_IMM => (src_b.wrapping_shr(src_a) & insn.arg_word)
                        .wrapping_shl(u32::from(insn.bf_dst)),
                    OP_KIND_EXTRACT_SHL_REG => (src_b.wrapping_shr(u32::from(insn.bf_src))
                        & insn.arg_word)
                        .wrapping_shl(src_a),
                    OP_KIND_READ => {
                        let addr = src_a.wrapping_add(insn.arg_word);
                        let [b0, b1, _, _] = (addr & 0x0FFF).to_le_bytes();
                        reg_file.read_reg(u16::from_le_bytes([b0, b1]))
                    }
                    _ => 0,
                };

                let mut send_arg: Option<u32> = None;
                match insn.res_op {
                    0 => {
                        let Some(&p) = params.get(next_param) else {
                            return (
                                steps_executed,
                                methods_emitted,
                                Err(MmeError::ParameterUnderflow),
                            );
                        };
                        next_param = next_param.saturating_add(1);
                        fast_set_reg(&mut registers, insn.dst, p);
                    }
                    1 => fast_set_reg(&mut registers, insn.dst, result),
                    2 => {
                        fast_set_reg(&mut registers, insn.dst, result);
                        method_address = MmeMethodAddress::decode(result);
                    }
                    3 => {
                        let Some(&p) = params.get(next_param) else {
                            return (
                                steps_executed,
                                methods_emitted,
                                Err(MmeError::ParameterUnderflow),
                            );
                        };
                        next_param = next_param.saturating_add(1);
                        fast_set_reg(&mut registers, insn.dst, p);
                        send_arg = Some(result);
                    }
                    4 => {
                        fast_set_reg(&mut registers, insn.dst, result);
                        send_arg = Some(result);
                    }
                    5 => {
                        let Some(&p) = params.get(next_param) else {
                            return (
                                steps_executed,
                                methods_emitted,
                                Err(MmeError::ParameterUnderflow),
                            );
                        };
                        next_param = next_param.saturating_add(1);
                        fast_set_reg(&mut registers, insn.dst, p);
                        method_address = MmeMethodAddress::decode(result);
                    }
                    6 => {
                        fast_set_reg(&mut registers, insn.dst, result);
                        method_address = MmeMethodAddress::decode(result);
                        let Some(&p) = params.get(next_param) else {
                            return (
                                steps_executed,
                                methods_emitted,
                                Err(MmeError::ParameterUnderflow),
                            );
                        };
                        next_param = next_param.saturating_add(1);
                        send_arg = Some(p);
                    }
                    _ => {
                        fast_set_reg(&mut registers, insn.dst, result);
                        method_address = MmeMethodAddress::decode(result);
                        send_arg = Some(result.wrapping_shr(12) & 0x3F);
                    }
                }
                if let Some(arg) = send_arg {
                    if methods_emitted >= max_emitted {
                        return (
                            steps_executed,
                            methods_emitted,
                            Err(MmeError::EmittedMethodBudgetExceeded { limit: max_emitted }),
                        );
                    }
                    let method = method_address.address;
                    out.push(MmeEmittedMethod { method, arg });
                    if !R::PROVISIONAL_ONLY_FOR_READS || vm.reads_registers {
                        reg_file.write_provisional(method, arg);
                    }
                    methods_emitted = methods_emitted.saturating_add(1);
                    method_address.advance();
                }
            }
        }

        if in_delay_slot {
            in_delay_slot = false;
            if exit_after_delay {
                return (steps_executed, methods_emitted, Ok(()));
            }
            pc = after_delay_pc;
        } else if insn.is_exit {
            in_delay_slot = true;
            exit_after_delay = true;
            after_delay_pc = next_pc;
            pc = next_pc;
        } else {
            pc = next_pc;
        }
    }
}

struct MmeExecState<'a> {
    code_ram: &'a [u32],
    limits: MmeLimits,
    registers: [u32; MME_REGISTER_COUNT],
    params: &'a [u32],
    next_param: usize,
    pc: usize,
    delayed_pc: Option<usize>,
    method_address: MmeMethodAddress,
    carry_flag: bool,
    steps_executed: u32,
    methods_emitted: usize,
}

impl MmeExecState<'_> {
    fn run<R: MmeRegisterFile>(
        &mut self,
        regs: &mut R,
        out: &mut Vec<MmeEmittedMethod>,
    ) -> Result<(), MmeError> {
        for _ in 0..self.limits.max_steps {
            if !self.step(false, regs, out)? {
                return Ok(());
            }
        }
        Err(MmeError::StepBudgetExceeded {
            limit: self.limits.max_steps,
        })
    }

    fn step<R: MmeRegisterFile>(
        &mut self,
        is_delay_slot: bool,
        regs: &mut R,
        out: &mut Vec<MmeEmittedMethod>,
    ) -> Result<bool, MmeError> {
        if self.steps_executed >= self.limits.max_steps {
            return Err(MmeError::StepBudgetExceeded {
                limit: self.limits.max_steps,
            });
        }
        let base_pc = self.pc;
        let pc_i64 = i64::try_from(base_pc).unwrap_or(i64::MAX);
        let word = self
            .code_ram
            .get(base_pc)
            .copied()
            .ok_or(MmeError::ProgramCounterOutOfBounds(pc_i64))?;
        self.steps_executed = self.steps_executed.saturating_add(1);
        self.pc = base_pc.saturating_add(1);
        if let Some(target) = self.delayed_pc.take() {
            self.pc = target;
        }

        let op = u8_low(word & 0x7);
        let res_op = u8_low(word.wrapping_shr(4) & 0x7);
        let is_exit = (word.wrapping_shr(7) & 1) != 0;
        let dst = usize::from(u8_low(word.wrapping_shr(8) & 0x7));
        let src_a = self.get_reg(usize::from(u8_low(word.wrapping_shr(11) & 0x7)));
        let src_b = self.get_reg(usize::from(u8_low(word.wrapping_shr(14) & 0x7)));

        match op {
            0 => {
                let alu_op = u8_low(word.wrapping_shr(17) & 0x1F);
                let result = self.eval_alu(alu_op, src_a, src_b)?;
                self.process_result(res_op, dst, result, regs, out)?;
            }
            1 => {
                let imm = sign_extend_imm18_u32(word);
                self.process_result(res_op, dst, src_a.wrapping_add(imm), regs, out)?;
            }
            2 => {
                let bf_src = word.wrapping_shr(17) & 0x1F;
                let mask = bitfield_mask(word.wrapping_shr(22) & 0x1F);
                let bf_dst = word.wrapping_shr(27) & 0x1F;
                let extracted = src_b.wrapping_shr(bf_src) & mask;
                let cleared = src_a & !(mask.wrapping_shl(bf_dst));
                // Cleared bits and shifted extracted bits are disjoint, so add == bitwise OR.
                let result = cleared.wrapping_add(extracted.wrapping_shl(bf_dst));
                self.process_result(res_op, dst, result, regs, out)?;
            }
            3 => {
                let mask = bitfield_mask(word.wrapping_shr(22) & 0x1F);
                let bf_dst = word.wrapping_shr(27) & 0x1F;
                let result = (src_b.wrapping_shr(src_a) & mask).wrapping_shl(bf_dst);
                self.process_result(res_op, dst, result, regs, out)?;
            }
            4 => {
                let bf_src = word.wrapping_shr(17) & 0x1F;
                let mask = bitfield_mask(word.wrapping_shr(22) & 0x1F);
                let result = (src_b.wrapping_shr(bf_src) & mask).wrapping_shl(src_a);
                self.process_result(res_op, dst, result, regs, out)?;
            }
            5 => {
                let addr = src_a.wrapping_add(sign_extend_imm18_u32(word));
                let [b0, b1, _, _] = (addr & 0x0FFF).to_le_bytes();
                let result = regs.read_reg(u16::from_le_bytes([b0, b1]));
                self.process_result(res_op, dst, result, regs, out)?;
            }
            7 => {
                if is_delay_slot {
                    return Err(MmeError::BranchInDelaySlot);
                }
                let cond_not_zero = (word.wrapping_shr(4) & 1) != 0;
                let taken = if cond_not_zero {
                    src_a != 0
                } else {
                    src_a == 0
                };
                if taken {
                    let target = compute_branch_target(base_pc, sign_extend_imm18(word))?;
                    let annul = (word.wrapping_shr(5) & 1) != 0;
                    if annul {
                        self.pc = target;
                        return Ok(true);
                    }
                    self.delayed_pc = Some(target);
                    return self.step(true, regs, out);
                }
            }
            _ => return Err(MmeError::InvalidOperation(op)),
        }

        if is_exit && !is_delay_slot {
            let _ = self.step(true, regs, out)?;
            return Ok(false);
        }
        Ok(true)
    }

    fn eval_alu(&mut self, alu_op: u8, src_a: u32, src_b: u32) -> Result<u32, MmeError> {
        let result = match alu_op {
            0 => {
                let (res, carry) = src_a.overflowing_add(src_b);
                self.carry_flag = carry;
                res
            }
            1 => {
                let (res1, c1) = src_a.overflowing_add(src_b);
                let (res2, c2) = res1.overflowing_add(u32::from(self.carry_flag));
                self.carry_flag = c1 || c2;
                res2
            }
            2 => {
                let (res, borrow) = src_a.overflowing_sub(src_b);
                self.carry_flag = !borrow;
                res
            }
            3 => {
                let (res1, b1) = src_a.overflowing_sub(src_b);
                let (res2, b2) = res1.overflowing_sub(u32::from(!self.carry_flag));
                self.carry_flag = !(b1 || b2);
                res2
            }
            8 => src_a ^ src_b,
            9 => src_a | src_b,
            10 => src_a & src_b,
            11 => src_a & !src_b,
            12 => !(src_a & src_b),
            _ => return Err(MmeError::InvalidAluOperation(alu_op)),
        };
        Ok(result)
    }

    fn process_result<R: MmeRegisterFile>(
        &mut self,
        res_op: u8,
        dst: usize,
        result: u32,
        regs: &mut R,
        out: &mut Vec<MmeEmittedMethod>,
    ) -> Result<(), MmeError> {
        match res_op {
            0 => {
                let param = self.fetch_param()?;
                self.set_reg(dst, param);
            }
            1 => self.set_reg(dst, result),
            2 => {
                self.set_reg(dst, result);
                self.method_address = MmeMethodAddress::decode(result);
            }
            3 => {
                let param = self.fetch_param()?;
                self.set_reg(dst, param);
                self.send(result, regs, out)?;
            }
            4 => {
                self.set_reg(dst, result);
                self.send(result, regs, out)?;
            }
            5 => {
                let param = self.fetch_param()?;
                self.set_reg(dst, param);
                self.method_address = MmeMethodAddress::decode(result);
            }
            6 => {
                self.set_reg(dst, result);
                self.method_address = MmeMethodAddress::decode(result);
                let param = self.fetch_param()?;
                self.send(param, regs, out)?;
            }
            _ => {
                self.set_reg(dst, result);
                self.method_address = MmeMethodAddress::decode(result);
                self.send(result.wrapping_shr(12) & 0x3F, regs, out)?;
            }
        }
        Ok(())
    }

    fn get_reg(&self, id: usize) -> u32 {
        if id == 0 {
            return 0;
        }
        self.registers.get(id).copied().unwrap_or(0)
    }

    fn set_reg(&mut self, id: usize, value: u32) {
        if id == 0 {
            return;
        }
        if let Some(slot) = self.registers.get_mut(id) {
            *slot = value;
        }
    }

    fn fetch_param(&mut self) -> Result<u32, MmeError> {
        let Some(&value) = self.params.get(self.next_param) else {
            return Err(MmeError::ParameterUnderflow);
        };
        self.next_param = self.next_param.saturating_add(1);
        Ok(value)
    }

    fn send<R: MmeRegisterFile>(
        &mut self,
        arg: u32,
        regs: &mut R,
        out: &mut Vec<MmeEmittedMethod>,
    ) -> Result<(), MmeError> {
        if self.methods_emitted >= self.limits.max_emitted_methods {
            return Err(MmeError::EmittedMethodBudgetExceeded {
                limit: self.limits.max_emitted_methods,
            });
        }
        let method = self.method_address.address;
        out.push(MmeEmittedMethod { method, arg });
        regs.write_provisional(method, arg);
        self.methods_emitted = self.methods_emitted.saturating_add(1);
        self.method_address.advance();
        Ok(())
    }
}

const fn u8_low(val: u32) -> u8 {
    let [b0, _, _, _] = val.to_le_bytes();
    b0
}

const fn bitfield_mask(size: u32) -> u32 {
    1_u32.wrapping_shl(size).wrapping_sub(1)
}

const fn sign_extend_imm18(word: u32) -> i32 {
    i32::from_le_bytes(word.to_le_bytes()).wrapping_shr(14)
}

const fn sign_extend_imm18_u32(word: u32) -> u32 {
    u32::from_le_bytes(sign_extend_imm18(word).to_le_bytes())
}

fn compute_branch_target(base_pc: usize, offset: i32) -> Result<usize, MmeError> {
    let base_i64 = i64::try_from(base_pc).unwrap_or(i64::MAX);
    let target_i64 = base_i64.saturating_add(i64::from(offset));
    let target =
        usize::try_from(target_i64).map_err(|_| MmeError::ProgramCounterOutOfBounds(target_i64))?;
    if target >= MME_CODE_WORDS {
        return Err(MmeError::ProgramCounterOutOfBounds(target_i64));
    }
    Ok(target)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::vrtrace::MacroPosition;

    use super::{
        LOAD_MME_INSTRUCTION_RAM, LOAD_MME_INSTRUCTION_RAM_POINTER, LOAD_MME_START_ADDRESS_RAM,
        LOAD_MME_START_ADDRESS_RAM_POINTER, MME_CODE_WORDS, MME_CONST_BUFFER_DATA_FIRST,
        MME_CONST_BUFFER_DATA_LAST, MME_CONST_BUFFER_OFFSET, MME_FALCON_FIRMWARE_CALL4,
        MME_MACRO_COUNT, MME_MACRO_REGISTERS_START, MME_SHADOW_SCRATCH_BASE, MaxwellMmeState,
        MmeCounters, MmeEmittedMethod, MmeError, MmeLimits, MmeMethodAddress, MmeRegisterFile,
        ProvisionalRegOverlay,
    };

    fn assert_send_sync<T: Send + Sync + 'static>() {}

    const fn enc_base(op: u32, res_op: u32, exit: bool, dst: u32, src_a: u32) -> u32 {
        (op & 0x7)
            | ((res_op & 0x7) << 4)
            | (if exit { 1 << 7 } else { 0 })
            | ((dst & 0x7) << 8)
            | ((src_a & 0x7) << 11)
    }

    const fn enc_alu(
        alu_op: u32,
        res_op: u32,
        exit: bool,
        dst: u32,
        src_a: u32,
        src_b: u32,
    ) -> u32 {
        enc_base(0, res_op, exit, dst, src_a) | ((src_b & 0x7) << 14) | ((alu_op & 0x1F) << 17)
    }

    const fn enc_addi(res_op: u32, exit: bool, dst: u32, src_a: u32, imm: i32) -> u32 {
        let imm_u32 = u32::from_le_bytes(imm.to_le_bytes());
        enc_base(1, res_op, exit, dst, src_a) | ((imm_u32 & 0x3_FFFF) << 14)
    }

    const fn enc_bf(
        op: u32,
        res_op: u32,
        exit: bool,
        dst: u32,
        src_a: u32,
        src_b: u32,
        bits: [u32; 3],
    ) -> u32 {
        enc_base(op, res_op, exit, dst, src_a)
            | ((src_b & 0x7) << 14)
            | ((bits[0] & 0x1F) << 17)
            | ((bits[1] & 0x1F) << 22)
            | ((bits[2] & 0x1F) << 27)
    }

    const fn enc_read(res_op: u32, exit: bool, dst: u32, src_a: u32, imm: i32) -> u32 {
        let imm_u32 = u32::from_le_bytes(imm.to_le_bytes());
        enc_base(5, res_op, exit, dst, src_a) | ((imm_u32 & 0x3_FFFF) << 14)
    }

    const fn enc_branch(not_zero: bool, annul: bool, exit: bool, src_a: u32, offset: i32) -> u32 {
        let off_u32 = u32::from_le_bytes(offset.to_le_bytes());
        7 | (if not_zero { 1 << 4 } else { 0 })
            | (if annul { 1 << 5 } else { 0 })
            | (if exit { 1 << 7 } else { 0 })
            | ((src_a & 0x7) << 11)
            | ((off_u32 & 0x3_FFFF) << 14)
    }

    fn nop_exit() -> u32 {
        enc_addi(1, true, 0, 0, 0)
    }

    fn nop() -> u32 {
        enc_addi(1, false, 0, 0, 0)
    }

    fn upload_macro(mme: &mut MaxwellMmeState, slot: u32, start: u32, words: &[u32]) {
        assert_eq!(
            mme.write_upload_method(LOAD_MME_INSTRUCTION_RAM_POINTER, start),
            Ok(())
        );
        for &w in words {
            assert_eq!(mme.write_upload_method(LOAD_MME_INSTRUCTION_RAM, w), Ok(()));
        }
        assert_eq!(
            mme.write_upload_method(LOAD_MME_START_ADDRESS_RAM_POINTER, slot),
            Ok(())
        );
        assert_eq!(
            mme.write_upload_method(LOAD_MME_START_ADDRESS_RAM, start),
            Ok(())
        );
    }

    #[test]
    fn limits_validation_and_loader_bounds() -> Result<(), MmeError> {
        assert_eq!(
            MaxwellMmeState::new(MmeLimits {
                max_steps: 0,
                max_emitted_methods: 1,
            })
            .err(),
            Some(MmeError::InvalidLimit("max_steps must be > 0"))
        );
        assert_eq!(
            MaxwellMmeState::new(MmeLimits {
                max_steps: 1,
                max_emitted_methods: 0,
            })
            .err(),
            Some(MmeError::InvalidLimit("max_emitted_methods must be > 0"))
        );

        let mut mme = MaxwellMmeState::new(MmeLimits::default())?;
        assert_eq!(mme.limits(), MmeLimits::default());
        assert_eq!(mme.macro_start_word(0), None);
        assert_eq!(mme.macro_start_word(MME_MACRO_COUNT), None);

        assert_eq!(
            mme.write_upload_method(0x0044, 0),
            Err(MmeError::UnsupportedUploadMethod(0x0044))
        );
        assert_eq!(
            mme.write_upload_method(
                LOAD_MME_INSTRUCTION_RAM_POINTER,
                u32::try_from(MME_CODE_WORDS).unwrap_or(0)
            ),
            Err(MmeError::InstructionRamOutOfBounds(MME_CODE_WORDS))
        );
        assert_eq!(
            mme.write_upload_method(
                LOAD_MME_START_ADDRESS_RAM_POINTER,
                u32::try_from(MME_MACRO_COUNT).unwrap_or(0)
            ),
            Err(MmeError::MacroIndexOutOfBounds(128))
        );
        assert_eq!(
            mme.write_upload_method(
                LOAD_MME_START_ADDRESS_RAM,
                u32::try_from(MME_CODE_WORDS).unwrap_or(0)
            ),
            Err(MmeError::InstructionRamOutOfBounds(MME_CODE_WORDS))
        );
        assert_eq!(mme.counters().errors_rejected, 4);

        // Filling the last instruction word works; writing one past the end fails closed.
        let last_word = u32::try_from(MME_CODE_WORDS - 1).unwrap_or(0);
        assert_eq!(
            mme.write_upload_method(LOAD_MME_INSTRUCTION_RAM_POINTER, last_word),
            Ok(())
        );
        assert_eq!(
            mme.write_upload_method(LOAD_MME_INSTRUCTION_RAM, nop_exit()),
            Ok(())
        );
        assert_eq!(
            mme.write_upload_method(LOAD_MME_INSTRUCTION_RAM, nop()),
            Err(MmeError::InstructionRamOutOfBounds(MME_CODE_WORDS))
        );

        // Binding the last macro slot works; binding one past the end fails closed.
        let last_slot = u32::try_from(MME_MACRO_COUNT - 1).unwrap_or(0);
        assert_eq!(
            mme.write_upload_method(LOAD_MME_START_ADDRESS_RAM_POINTER, last_slot),
            Ok(())
        );
        assert_eq!(
            mme.write_upload_method(LOAD_MME_START_ADDRESS_RAM, last_word),
            Ok(())
        );
        assert_eq!(mme.macro_start_word(MME_MACRO_COUNT - 1), Some(last_word));
        assert_eq!(
            mme.write_upload_method(LOAD_MME_START_ADDRESS_RAM, 0),
            Err(MmeError::MacroIndexOutOfBounds(128))
        );
        assert_eq!(mme.counters().errors_rejected, 6);
        Ok(())
    }

    #[test]
    fn all_nine_alu_ops_carry_borrow_and_r0_hardwired_zero() -> Result<(), MmeError> {
        let mut mme = MaxwellMmeState::new(MmeLimits::default())?;
        // Program tests all 9 ALU ops + carry/borrow propagation + r0 immutability.
        // Set method address = 0x100 with increment 1 -> emits consecutive results.
        let code = [
            // r2 = fetch(param1), r3 = fetch(param2), method = 0x100 inc 1
            enc_addi(0, false, 2, 0, 0),
            enc_addi(0, false, 3, 0, 0),
            enc_addi(2, false, 4, 0, 0x1100), // addr=0x100, inc=1
            // Attempt to write r0 via Move -> must remain 0.
            enc_addi(1, false, 0, 0, 0x1234),
            enc_addi(4, false, 5, 0, 0), // send r0 + 0 == 0
            // 0: Add (0xFFFF_FFFF + 2 = 1, carry = 1)
            enc_alu(0, 4, false, 5, 1, 2),
            // 1: AddWithCarry (10 + 20 + carry(1) = 31, carry = 0)
            enc_addi(1, false, 6, 0, 10),
            enc_addi(1, false, 7, 0, 20),
            enc_alu(1, 4, false, 5, 6, 7),
            // 1 again with carry = 0: AddWithCarry (10 + 20 + 0 = 30)
            enc_alu(1, 4, false, 5, 6, 7),
            // 1 carry propagation on c1 (0xFFFF_FFFF + 2 + 0 = 1, carry = 1)
            enc_alu(1, 4, false, 5, 1, 2),
            // 1 carry propagation on c2 (0xFFFF_FFFF + 0 + carry(1) = 0, carry = 1)
            enc_alu(1, 4, false, 5, 1, 0),
            // 1 confirm carry == 1 (0 + 0 + 1 = 1, carry = 0)
            enc_alu(1, 4, false, 5, 0, 0),
            // 2: Subtract (5 - 10 = -5 = 0xFFFF_FFFB, carry = 0 / borrow)
            enc_addi(1, false, 6, 0, 5),
            enc_addi(1, false, 7, 0, 10),
            enc_alu(2, 4, false, 5, 6, 7),
            // 3: SubtractWithBorrow b2 (0 - 0 - borrow(1) = 0xFFFF_FFFF, carry = 0 / borrow)
            enc_alu(3, 4, false, 5, 0, 0),
            // 3: SubtractWithBorrow b1 (5 - 10 - borrow(1) = 0xFFFF_FFFA, carry = 0 / borrow)
            enc_alu(3, 4, false, 5, 6, 7),
            // 3: SubtractWithBorrow (10 - 5 - borrow(1) = 4, carry = 1 / no borrow)
            enc_alu(3, 4, false, 5, 7, 6),
            // 3 again with carry = 1: SubtractWithBorrow (10 - 5 - 0 = 5, carry = 1)
            enc_alu(3, 4, false, 5, 7, 6),
            // 2: Subtract no borrow (10 - 10 = 0, carry = 1)
            enc_alu(2, 4, false, 5, 7, 7),
            // Bitwise ops on r2=0xF0F0, r3=0x0FF0
            enc_addi(1, false, 6, 0, 0x0F0F),
            // 8: Xor (0x0F0F ^ 0x00FF = 0x0FF0)
            enc_alu(8, 4, false, 5, 6, 3),
            // 9: Or (0x0F0F | 0x00FF = 0x0FFF)
            enc_alu(9, 4, false, 5, 6, 3),
            // 10: And (0x0F0F & 0x00FF = 0x000F)
            enc_alu(10, 4, false, 5, 6, 3),
            // 11: AndNot (0x0F0F & !0x00FF = 0x0F00)
            enc_alu(11, 4, false, 5, 6, 3),
            // 12: Nand (!(0x0F0F & 0x00FF) = 0xFFFF_FFF0), exit on this instruction
            enc_alu(12, 4, true, 5, 6, 3),
            // Delay slot: AddImmediate negative (-4) on r0 -> 0xFFFF_FFFC
            enc_addi(4, false, 5, 0, -4),
        ];
        upload_macro(&mut mme, 0, 0, &code);

        let mut out = Vec::new();
        assert_eq!(
            mme.execute_macro(0, &[0xFFFF_FFFF, 2, 0x00FF], |_| 0, &mut out),
            Ok(())
        );
        let expected: Vec<(u16, u32)> = vec![
            (0x100, 0),
            (0x101, 1),
            (0x102, 31),
            (0x103, 30),
            (0x104, 1),
            (0x105, 0),
            (0x106, 1),
            (0x107, 0xFFFF_FFFB),
            (0x108, 0xFFFF_FFFF),
            (0x109, 0xFFFF_FFFA),
            (0x10A, 4),
            (0x10B, 5),
            (0x10C, 0),
            (0x10D, 0x0FF0),
            (0x10E, 0x0FFF),
            (0x10F, 0x000F),
            (0x110, 0x0F00),
            (0x111, 0xFFFF_FFF0),
            (0x112, 0xFFFF_FFFC),
        ];
        let actual: Vec<(u16, u32)> = out.iter().map(|e| (e.method, e.arg)).collect();
        assert_eq!(actual, expected);
        assert_eq!(mme.counters().macros_executed, 1);
        assert_eq!(mme.counters().steps_executed, 28);
        assert_eq!(mme.counters().methods_emitted, 19);
        Ok(())
    }

    #[test]
    fn bitfield_ops_read_and_all_eight_result_operations() -> Result<(), MmeError> {
        let mut mme = MaxwellMmeState::new(MmeLimits::default())?;
        // params:
        // [0] -> r1 = 0xABCD_1234
        // [1] -> fetched by IgnoreAndFetch -> r2 = 0x1122_3344
        // [2] -> fetched by FetchAndSend -> r3 = 4 (shift amount)
        // [3] -> fetched by FetchAndSetMethod -> r4 = 0x200
        // [4] -> fetched by MoveAndSetMethodFetchAndSend -> sent to method 0x300
        let code = [
            // res_op 0: IgnoreAndFetch -> r2 = params[1]
            enc_addi(0, false, 2, 0, 999),
            // res_op 1: Move -> r5 = 0x2200 (method 0x200, inc 2)
            enc_addi(1, false, 5, 0, 0x2200),
            // res_op 2: MoveAndSetMethod -> r5 = 0x2200, method=0x200 inc=2
            enc_addi(2, false, 5, 5, 0),
            // op 2: ExtractInsert: extract bits [8..16) of r1 (0x12) into bits [16..24) of r2 (0x1122_3344 -> 0x1112_3344)
            // res_op 3: FetchAndSend -> r3 = params[2] (4), send 0x1112_3344 to 0x200 (advances to 0x202)
            enc_bf(2, 3, false, 3, 2, 1, [8, 8, 16]),
            // op 3: ExtractShiftLeftImmediate: ((r1 >> r3(4)) & 0xFF) << 8 = ((0x0ABC_D123) & 0xFF) << 8 = 0x2300
            // res_op 4: MoveAndSend -> r6 = 0x2300, send to 0x202 (advances to 0x204)
            enc_bf(3, 4, false, 6, 3, 1, [0, 8, 8]),
            // op 4: ExtractShiftLeftRegister: ((r1 >> 16) & 0xF) << r3(4) = 0xD << 4 = 0xD0
            // res_op 4: MoveAndSend -> r6 = 0xD0, send to 0x204 (advances to 0x206)
            enc_bf(4, 4, false, 6, 3, 1, [16, 4, 0]),
            // op 5: Read(r3(4) + 0x10 = 0x14) -> callback returns 0xCAFE_0014
            // res_op 4: MoveAndSend -> send 0xCAFE_0014 to 0x206
            enc_read(4, false, 7, 3, 0x10),
            // res_op 5: FetchAndSetMethod -> r4 = params[3] (0x99), method = 0x1300 (addr=0x300, inc=1)
            enc_addi(5, false, 4, 0, 0x1300),
            // Send r4 via MoveAndSend to 0x300 (advances to 0x301)
            enc_addi(4, false, 4, 4, 0),
            // res_op 6: MoveAndSetMethodFetchAndSend -> r5 = 0x1310 (addr=0x310, inc=1), send params[4] (0xDEAD_BEEF)
            enc_addi(6, false, 5, 0, 0x1310),
            // res_op 7: MoveAndSetMethodSend -> r5 = 0x5320 (addr=0x320, inc=5), send bits[12..18] == 5; EXIT!
            enc_addi(7, true, 5, 0, 0x5320),
            // Delay slot: send r5 to 0x325 (0x320 + 5)
            enc_addi(4, false, 0, 5, 0),
        ];
        upload_macro(&mut mme, 3, 16, &code);

        let mut out = Vec::new();
        let mut read_calls = Vec::new();
        assert_eq!(
            mme.execute_macro(
                3,
                &[0xABCD_1234, 0x1122_3344, 4, 0x99, 0xDEAD_BEEF],
                |reg| {
                    read_calls.push(reg);
                    0xCAFE_0000 | u32::from(reg)
                },
                &mut out,
            ),
            Ok(())
        );
        assert_eq!(read_calls, vec![0x14]);
        let expected = vec![
            MmeEmittedMethod {
                method: 0x200,
                arg: 0x1112_3344,
            },
            MmeEmittedMethod {
                method: 0x202,
                arg: 0x2300,
            },
            MmeEmittedMethod {
                method: 0x204,
                arg: 0xD0,
            },
            MmeEmittedMethod {
                method: 0x206,
                arg: 0xCAFE_0014,
            },
            MmeEmittedMethod {
                method: 0x300,
                arg: 0x99,
            },
            MmeEmittedMethod {
                method: 0x310,
                arg: 0xDEAD_BEEF,
            },
            MmeEmittedMethod {
                method: 0x320,
                arg: 5,
            },
            MmeEmittedMethod {
                method: 0x325,
                arg: 0x5320,
            },
        ];
        assert_eq!(out, expected);
        Ok(())
    }

    #[test]
    fn branch_zero_not_zero_delay_slot_and_annul_semantics() -> Result<(), MmeError> {
        let mut mme = MaxwellMmeState::new(MmeLimits::default())?;
        // Countdown loop with non-annulled branch delay slot + annulled branch skipping delay slot.
        // r1 = initial counter (3).
        let code = [
            // 0: set method = 0x400, inc = 1
            enc_addi(2, false, 2, 0, 0x1400),
            // 1 (loop): branch NotZero(r1) to +2 (addr 3) WITHOUT annul
            enc_branch(true, false, false, 1, 2),
            // 2 (delay slot of branch at 1): send r1 (executed even when taken!)
            enc_addi(4, false, 0, 1, 0),
            // 3: decrement r1 by 1
            enc_addi(1, false, 1, 1, -1),
            // 4: branch NotZero(r1) back to 1 (offset -3) WITH annul (skips 5 when taken!)
            enc_branch(true, true, false, 1, -3),
            // 5: reached only when loop finishes (r1 == 0); send 0xAA
            enc_addi(4, false, 0, 0, 0xAA),
            // 6: branch Zero(r1) to +2 (addr 8) WITH annul AND exit bit set -> annul suppresses exit!
            enc_branch(false, true, true, 1, 2),
            // 7: skipped because branch at 6 was annulled
            enc_addi(4, false, 0, 0, 0xEE),
            // 8: send 0xBB and exit
            enc_addi(4, true, 0, 0, 0xBB),
            // 9: exit delay slot -> send 0xCC (is_exit inside delay slot must not trigger another slot)
            enc_addi(4, true, 0, 0, 0xCC),
            // 10: must never execute
            enc_addi(4, false, 0, 0, 0xDD),
        ];
        upload_macro(&mut mme, 1, 0, &code);

        let mut out = Vec::new();
        assert_eq!(mme.execute_macro(1, &[3], |_| 0, &mut out), Ok(()));
        let args: Vec<u32> = out.iter().map(|m| m.arg).collect();
        // Loop sends 3, 2, 1; then 0xAA; then 0xBB; then 0xCC (never 0xEE or 0xDD).
        assert_eq!(args, vec![3, 2, 1, 0xAA, 0xBB, 0xCC]);

        // Also test non-taken Branch Zero (r1 = 1) falling through normally.
        let code_not_taken = [
            enc_addi(2, false, 2, 0, 0x1500),
            enc_branch(false, false, false, 1, 3), // not taken since r1 == 1
            enc_addi(4, true, 0, 0, 0x11),
            enc_addi(4, false, 0, 0, 0x22),
        ];
        upload_macro(&mut mme, 2, 32, &code_not_taken);
        out.clear();
        assert_eq!(mme.execute_macro(2, &[1], |_| 0, &mut out), Ok(()));
        assert_eq!(
            out,
            vec![
                MmeEmittedMethod {
                    method: 0x500,
                    arg: 0x11
                },
                MmeEmittedMethod {
                    method: 0x501,
                    arg: 0x22
                },
            ]
        );
        Ok(())
    }

    #[test]
    fn fail_closed_on_invalid_opcodes_budgets_underflow_and_oob() -> Result<(), MmeError> {
        let mut mme = MaxwellMmeState::new(MmeLimits {
            max_steps: 10,
            max_emitted_methods: 3,
        })?;
        let mut out = vec![MmeEmittedMethod {
            method: 0x1,
            arg: 0x2,
        }];

        // 1. MacroNotLoaded and MacroIndexOutOfBounds.
        assert_eq!(
            mme.execute_macro(0, &[1], |_| 0, &mut out),
            Err(MmeError::MacroNotLoaded(0))
        );
        assert_eq!(
            mme.execute_macro(MME_MACRO_COUNT, &[1], |_| 0, &mut out),
            Err(MmeError::MacroIndexOutOfBounds(128))
        );

        // 2. Empty params -> ParameterUnderflow.
        upload_macro(&mut mme, 0, 0, &[nop_exit(), nop()]);
        assert_eq!(
            mme.execute_macro(0, &[], |_| 0, &mut out),
            Err(MmeError::ParameterUnderflow)
        );

        // 3. Operation::Unused (6) fails closed.
        upload_macro(&mut mme, 1, 10, &[enc_base(6, 1, false, 1, 0)]);
        assert_eq!(
            mme.execute_macro(1, &[1], |_| 0, &mut out),
            Err(MmeError::InvalidOperation(6))
        );

        // 4. Invalid ALU operations (4..=7 and 13..=31) fail closed.
        for bad_alu in [4_u32, 5, 6, 7, 13, 31] {
            upload_macro(&mut mme, 2, 20, &[enc_alu(bad_alu, 1, false, 1, 1, 1)]);
            assert_eq!(
                mme.execute_macro(2, &[1], |_| 0, &mut out),
                Err(MmeError::InvalidAluOperation(
                    u8::try_from(bad_alu).unwrap_or(0)
                ))
            );
        }

        // 5. Branch in delay slot fails closed.
        upload_macro(
            &mut mme,
            3,
            30,
            &[
                enc_branch(false, false, false, 0, 2),
                enc_branch(false, false, false, 0, 2),
            ],
        );
        assert_eq!(
            mme.execute_macro(3, &[0], |_| 0, &mut out),
            Err(MmeError::BranchInDelaySlot)
        );

        // 6. Infinite loop hits StepBudgetExceeded and increments counter.
        Ok(())
    }

    #[test]
    fn the_default_limits_let_a_long_macro_finish() -> Result<(), MmeError> {
        const ROUNDS: u32 = 60_000;
        let mut mme = MaxwellMmeState::new(MmeLimits::default())?;
        // r1 rounds of: emit r1 to method 0x600, subtract one, again while not zero.
        upload_macro(
            &mut mme,
            4,
            40,
            &[
                enc_addi(2, false, 2, 0, 0x600),
                enc_addi(4, false, 0, 1, 0),
                enc_addi(1, false, 1, 1, -1),
                enc_branch(true, true, false, 1, -2),
                enc_addi(1, true, 0, 0, 0),
                nop(),
            ],
        );
        let mut out = Vec::new();
        mme.execute_macro(4, &[ROUNDS], |_| 0, &mut out)?;
        assert_eq!(out.len(), usize::try_from(ROUNDS).unwrap_or(0));
        assert_eq!(out.last().map(|m| (m.method, m.arg)), Some((0x600, 1)));
        Ok(())
    }

    #[test]
    fn fail_closed_on_budgets_and_pc_oob() -> Result<(), MmeError> {
        let mut mme = MaxwellMmeState::new(MmeLimits {
            max_steps: 10,
            max_emitted_methods: 3,
        })?;
        let mut out = vec![MmeEmittedMethod {
            method: 0x1,
            arg: 0x2,
        }];
        // Infinite loop hits StepBudgetExceeded and increments counter.
        upload_macro(&mut mme, 4, 40, &[enc_branch(false, true, false, 0, 0)]);
        assert_eq!(
            mme.execute_macro(4, &[0], |_| 0, &mut out),
            Err(MmeError::StepBudgetExceeded { limit: 10 })
        );
        assert_eq!(mme.counters().step_budget_exceeded, 1);

        // 7. Method flood hits EmittedMethodBudgetExceeded, increments counter, and truncates out.
        upload_macro(
            &mut mme,
            5,
            50,
            &[
                enc_addi(2, false, 2, 0, 0x1600),
                enc_addi(4, false, 0, 0, 1),
                enc_addi(4, false, 0, 0, 2),
                enc_addi(4, false, 0, 0, 3),
                enc_addi(4, true, 0, 0, 4),
                nop(),
            ],
        );
        assert_eq!(
            mme.execute_macro(5, &[0], |_| 0, &mut out),
            Err(MmeError::EmittedMethodBudgetExceeded { limit: 3 })
        );
        assert_eq!(mme.counters().emitted_method_budget_exceeded, 1);
        // Existing element in `out` preserved, partial emitted methods rolled back.
        assert_eq!(
            out,
            vec![MmeEmittedMethod {
                method: 0x1,
                arg: 0x2
            }]
        );

        // 8. Negative and upper-bound branch targets out of bounds fail closed.
        upload_macro(&mut mme, 6, 0, &[enc_branch(false, true, false, 0, -1)]);
        assert_eq!(
            mme.execute_macro(6, &[0], |_| 0, &mut out),
            Err(MmeError::ProgramCounterOutOfBounds(-1))
        );
        let last = u32::try_from(MME_CODE_WORDS - 1).unwrap_or(0);
        upload_macro(&mut mme, 9, last, &[enc_branch(false, true, false, 0, 1)]);
        assert_eq!(
            mme.execute_macro(9, &[0], |_| 0, &mut out),
            Err(MmeError::ProgramCounterOutOfBounds(
                i64::try_from(MME_CODE_WORDS).unwrap_or(0)
            ))
        );

        // 9. Running off the end of instruction RAM fails closed.
        upload_macro(&mut mme, 7, last, &[nop()]);
        assert_eq!(
            mme.execute_macro(7, &[0], |_| 0, &mut out),
            Err(MmeError::ProgramCounterOutOfBounds(
                i64::try_from(MME_CODE_WORDS).unwrap_or(0)
            ))
        );

        // 10. ParameterUnderflow when fetching past params.len().
        upload_macro(&mut mme, 8, 70, &[enc_addi(0, true, 2, 0, 0), nop()]);
        assert_eq!(
            mme.execute_macro(8, &[42], |_| 0, &mut out),
            Err(MmeError::ParameterUnderflow)
        );
        Ok(())
    }

    #[test]
    fn snapshot_import_export_round_trip_and_atomicity() -> Result<(), MmeError> {
        let mut src = MaxwellMmeState::new(MmeLimits::default())?;
        let code = [
            enc_addi(2, false, 2, 0, 0x1700),
            enc_addi(4, true, 0, 1, 5),
            nop(),
        ];
        upload_macro(&mut src, 4, 2, &code);
        let (ram, positions) = src.export_snapshot();
        assert_eq!(ram.len(), 5);
        assert_eq!(
            positions,
            vec![MacroPosition {
                index: 4,
                start_word: 2,
            }]
        );

        let mut dst = MaxwellMmeState::new(MmeLimits::default())?;
        assert_eq!(dst.import_snapshot(&ram, &positions), Ok(()));
        assert_eq!(dst.export_snapshot(), (ram.clone(), positions.clone()));

        let mut out = Vec::new();
        assert_eq!(dst.execute_macro(4, &[10], |_| 0, &mut out), Ok(()));
        assert_eq!(
            out,
            vec![MmeEmittedMethod {
                method: 0x700,
                arg: 15,
            }]
        );

        // Invalid imports fail closed atomically without corrupting existing state.
        let oversized = vec![0_u32; MME_CODE_WORDS + 1];
        assert_eq!(
            dst.import_snapshot(&oversized, &[]),
            Err(MmeError::InstructionRamOutOfBounds(MME_CODE_WORDS + 1))
        );
        assert_eq!(
            dst.import_snapshot(
                &[0_u32; 4],
                &[MacroPosition {
                    index: 128,
                    start_word: 0,
                }]
            ),
            Err(MmeError::MacroIndexOutOfBounds(128))
        );
        assert_eq!(
            dst.import_snapshot(
                &[0_u32; 4],
                &[
                    MacroPosition {
                        index: 1,
                        start_word: 0,
                    },
                    MacroPosition {
                        index: 1,
                        start_word: 1,
                    },
                ]
            ),
            Err(MmeError::DuplicateMacroPosition(1))
        );
        assert_eq!(
            dst.import_snapshot(
                &[0_u32; 4],
                &[MacroPosition {
                    index: 1,
                    start_word: 4,
                }]
            ),
            Err(MmeError::ProgramCounterOutOfBounds(4))
        );
        // State remained intact after all rejected imports.
        assert_eq!(dst.export_snapshot(), (ram, positions));

        // Exact MME_CODE_WORDS snapshot succeeds, and bind_start_address expands loaded_words.
        let full_ram = vec![nop_exit(); MME_CODE_WORDS];
        let mut full = MaxwellMmeState::new(MmeLimits::default())?;
        assert_eq!(
            full.import_snapshot(
                &full_ram,
                &[MacroPosition {
                    index: 0,
                    start_word: u32::try_from(MME_CODE_WORDS - 1).unwrap_or(0),
                }]
            ),
            Ok(())
        );
        assert_eq!(full.export_snapshot().0.len(), MME_CODE_WORDS);

        let mut sparse = MaxwellMmeState::new(MmeLimits::default())?;
        assert_eq!(
            sparse.write_upload_method(LOAD_MME_START_ADDRESS_RAM_POINTER, 0),
            Ok(())
        );
        assert_eq!(
            sparse.write_upload_method(LOAD_MME_START_ADDRESS_RAM, 5),
            Ok(())
        );
        assert_eq!(sparse.export_snapshot().0.len(), 6);
        Ok(())
    }

    #[test]
    fn send_sync_method_address_and_error_display() {
        assert_send_sync::<MaxwellMmeState>();
        assert_send_sync::<MmeLimits>();
        assert_send_sync::<MmeCounters>();
        assert_send_sync::<MmeMethodAddress>();
        assert_send_sync::<MmeEmittedMethod>();
        assert_send_sync::<MmeError>();

        let mut addr = MmeMethodAddress::decode(0x0003_FFFF);
        assert_eq!(addr.address, 0x0FFF);
        assert_eq!(addr.increment, 0x3F);
        addr.advance();
        assert_eq!(addr.address, 0x003E);

        let errors = [
            MmeError::InvalidLimit("x"),
            MmeError::UnsupportedUploadMethod(1),
            MmeError::InstructionRamOutOfBounds(9),
            MmeError::MacroIndexOutOfBounds(9),
            MmeError::DuplicateMacroPosition(2),
            MmeError::MacroNotLoaded(3),
            MmeError::ProgramCounterOutOfBounds(-1),
            MmeError::InvalidOperation(6),
            MmeError::InvalidAluOperation(5),
            MmeError::BranchInDelaySlot,
            MmeError::ParameterUnderflow,
            MmeError::StepBudgetExceeded { limit: 10 },
            MmeError::EmittedMethodBudgetExceeded { limit: 4 },
        ];
        for err in errors {
            assert_ne!(err.to_string(), "");
        }
    }

    #[test]
    fn read_after_provisional_write_b3_repro() -> Result<(), MmeError> {
        let mut mme = MaxwellMmeState::new(MmeLimits::default())?;
        let words = [
            (0x0D00 << 14) | 0x21,
            (42 << 14) | 0x41,
            (0x0D00 << 14) | 0xC5,
            0x11,
        ];
        upload_macro(&mut mme, 0, 0, &words);

        let mut out = Vec::new();
        assert_eq!(mme.execute_macro(0, &[0], |_| 0, &mut out), Ok(()));
        assert_eq!(
            out,
            vec![
                MmeEmittedMethod {
                    method: 0x0D00,
                    arg: 42,
                },
                MmeEmittedMethod {
                    method: 0x0D00,
                    arg: 42,
                },
            ]
        );
        Ok(())
    }

    #[test]
    fn provisional_writes_rollback_on_invalid_op_and_step_budget() -> Result<(), MmeError> {
        let mut mme = MaxwellMmeState::new(MmeLimits {
            max_steps: 8,
            max_emitted_methods: 16,
        })?;
        // Slot 0: write 42 to 0x0D00, then fault with InvalidOperation(6).
        upload_macro(
            &mut mme,
            0,
            0,
            &[
                enc_addi(2, false, 0, 0, i32::from(MME_SHADOW_SCRATCH_BASE)),
                enc_addi(4, false, 0, 0, 42),
                enc_base(6, 1, false, 1, 0),
            ],
        );
        // Slot 1: write 42 to 0x0D00, then spin forever -> StepBudgetExceeded.
        upload_macro(
            &mut mme,
            1,
            16,
            &[
                enc_addi(2, false, 0, 0, i32::from(MME_SHADOW_SCRATCH_BASE)),
                enc_addi(4, false, 0, 0, 42),
                enc_branch(false, true, false, 0, 0),
            ],
        );
        // Slot 2: read 0x0D00 and emit it.
        upload_macro(
            &mut mme,
            2,
            32,
            &[
                enc_addi(2, false, 0, 0, i32::from(MME_SHADOW_SCRATCH_BASE)),
                enc_read(4, true, 0, 0, i32::from(MME_SHADOW_SCRATCH_BASE)),
                nop(),
            ],
        );

        let sentinel = MmeEmittedMethod {
            method: 0x0001,
            arg: 0xBEEF,
        };
        let mut out = vec![sentinel];
        assert_eq!(
            mme.execute_macro(0, &[0], |_| 0, &mut out),
            Err(MmeError::InvalidOperation(6))
        );
        assert_eq!(out, vec![sentinel]);

        assert_eq!(
            mme.execute_macro(1, &[0], |_| 0, &mut out),
            Err(MmeError::StepBudgetExceeded { limit: 8 })
        );
        assert_eq!(out, vec![sentinel]);

        out.clear();
        assert_eq!(mme.execute_macro(2, &[0], |_| 0, &mut out), Ok(()));
        assert_eq!(
            out,
            vec![MmeEmittedMethod {
                method: MME_SHADOW_SCRATCH_BASE,
                arg: 0,
            }]
        );
        Ok(())
    }

    #[test]
    fn special_effect_methods_macro_space_exclusion_and_12bit_read_mask() -> Result<(), MmeError> {
        let mut mme = MaxwellMmeState::new(MmeLimits::default())?;
        let code = [
            // 1. falcon[4] (0x08C4) sets shadow_scratch[0] (0x0D00) = 1.
            enc_addi(2, false, 0, 0, i32::from(MME_FALCON_FIRMWARE_CALL4)),
            enc_addi(4, false, 0, 0, 0x1234),
            enc_addi(2, false, 0, 0, 0x1100), // output sink addr=0x100, inc=1
            enc_read(4, false, 0, 0, i32::from(MME_SHADOW_SCRATCH_BASE)), // [0] -> 1
            // 2. const_buffer.buffer first (0x08E4) increments 0x08E3 from base (16) -> 20.
            enc_addi(2, false, 0, 0, i32::from(MME_CONST_BUFFER_DATA_FIRST)),
            enc_addi(4, false, 0, 0, 0xAA),
            enc_addi(2, false, 0, 0, 0x1101),
            enc_read(4, false, 0, 0, i32::from(MME_CONST_BUFFER_OFFSET)), // [1] -> 20
            // 3. Provisional write to 0x08E3 = 100, then write to 0x08F3 (last) -> 104.
            enc_addi(2, false, 0, 0, i32::from(MME_CONST_BUFFER_OFFSET)),
            enc_addi(4, false, 0, 0, 100),
            enc_addi(2, false, 0, 0, i32::from(MME_CONST_BUFFER_DATA_LAST)),
            enc_addi(4, false, 0, 0, 0xBB),
            // Writing 0x08F4 (just past range) must NOT increment 0x08E3.
            enc_addi(2, false, 0, 0, i32::from(MME_CONST_BUFFER_DATA_LAST) + 1),
            enc_addi(4, false, 0, 0, 0xCC),
            enc_addi(2, false, 0, 0, 0x1102),
            enc_read(4, false, 0, 0, i32::from(MME_CONST_BUFFER_OFFSET)), // [2] -> 104
            // 4. load_mme.instruction (0x0046) increments 0x0045 from base (7) -> 8.
            enc_addi(2, false, 0, 0, i32::from(LOAD_MME_INSTRUCTION_RAM)),
            enc_addi(4, false, 0, 0, 0x11),
            enc_addi(2, false, 0, 0, 0x1103),
            enc_read(4, false, 0, 0, i32::from(LOAD_MME_INSTRUCTION_RAM_POINTER)), // [3] -> 8
            // 5. load_mme.start_address (0x0048) increments 0x0047 from base (3) -> 4.
            enc_addi(2, false, 0, 0, i32::from(LOAD_MME_START_ADDRESS_RAM)),
            enc_addi(4, false, 0, 0, 0x22),
            enc_addi(2, false, 0, 0, 0x1104),
            enc_read(
                4,
                false,
                0,
                0,
                i32::from(LOAD_MME_START_ADDRESS_RAM_POINTER),
            ), // [4] -> 4
            // 6. 0x0DFF IS shadowed; 0x0E00 and 0x0E01 are NOT shadowed.
            enc_addi(2, false, 0, 0, i32::from(MME_MACRO_REGISTERS_START - 1)),
            enc_addi(4, false, 0, 0, 0x777),
            enc_addi(2, false, 0, 0, i32::from(MME_MACRO_REGISTERS_START)),
            enc_addi(4, false, 0, 0, 0x888),
            enc_addi(2, false, 0, 0, i32::from(MME_MACRO_REGISTERS_START + 1)),
            enc_addi(4, false, 0, 0, 0x999),
            enc_addi(2, false, 0, 0, 0x1105),
            enc_read(4, false, 0, 0, i32::from(MME_MACRO_REGISTERS_START - 1)), // [5] -> 0x777
            enc_read(4, false, 0, 0, i32::from(MME_MACRO_REGISTERS_START)), // [6] -> base 0xE000
            enc_read(4, false, 0, 0, i32::from(MME_MACRO_REGISTERS_START + 1)), // [7] -> base 0xE001
            // 7. 12-bit READ mask: 0x1D00 reads 0x0D00 (currently 1 from falcon[4]).
            enc_read(4, true, 0, 0, 0x1D00), // [8] -> 1
            nop(),
        ];
        upload_macro(&mut mme, 0, 0, &code);

        let mut out = Vec::new();
        let read_base = |reg: u16| match reg {
            MME_SHADOW_SCRATCH_BASE => 0x99,
            MME_CONST_BUFFER_OFFSET => 16,
            LOAD_MME_INSTRUCTION_RAM_POINTER => 7,
            LOAD_MME_START_ADDRESS_RAM_POINTER => 3,
            0x0E00 => 0xE000,
            0x0E01 => 0xE001,
            _ => 0,
        };
        assert_eq!(mme.execute_macro(0, &[0], read_base, &mut out), Ok(()));

        let reads: Vec<(u16, u32)> = out
            .iter()
            .filter(|m| (0x100..=0x108).contains(&m.method))
            .map(|m| (m.method, m.arg))
            .collect();
        assert_eq!(
            reads,
            vec![
                (0x100, 1),
                (0x101, 20),
                (0x102, 104),
                (0x103, 8),
                (0x104, 4),
                (0x105, 0x777),
                (0x106, 0xE000),
                (0x107, 0xE001),
                (0x108, 1),
            ]
        );
        Ok(())
    }

    #[derive(Default)]
    struct TrackingRegisterFile {
        committed: BTreeMap<u16, u32>,
        staged: BTreeMap<u16, u32>,
        commits: usize,
        rollbacks: usize,
    }

    impl MmeRegisterFile for TrackingRegisterFile {
        fn read_reg(&mut self, method: u16) -> u32 {
            self.staged
                .get(&method)
                .or_else(|| self.committed.get(&method))
                .copied()
                .unwrap_or(0)
        }

        fn write_provisional(&mut self, method: u16, arg: u32) {
            self.staged.insert(method, arg);
        }

        fn commit(&mut self) {
            self.commits = self.commits.saturating_add(1);
            for (k, v) in std::mem::take(&mut self.staged) {
                self.committed.insert(k, v);
            }
        }

        fn rollback(&mut self) {
            self.rollbacks = self.rollbacks.saturating_add(1);
            self.staged.clear();
        }
    }

    #[test]
    fn execute_macro_with_registers_commits_on_ok_and_rolls_back_on_err() -> Result<(), MmeError> {
        let mut mme = MaxwellMmeState::new(MmeLimits::default())?;
        // Slot 0: write 55 to 0x0D00, read it back, exit cleanly.
        upload_macro(
            &mut mme,
            0,
            0,
            &[
                enc_addi(2, false, 0, 0, i32::from(MME_SHADOW_SCRATCH_BASE)),
                enc_addi(4, false, 0, 0, 55),
                enc_read(4, true, 0, 0, i32::from(MME_SHADOW_SCRATCH_BASE)),
                nop(),
            ],
        );
        // Slot 1: write 99 to 0x0D00, then hit InvalidOperation(6).
        upload_macro(
            &mut mme,
            1,
            16,
            &[
                enc_addi(2, false, 0, 0, i32::from(MME_SHADOW_SCRATCH_BASE)),
                enc_addi(4, false, 0, 0, 99),
                enc_base(6, 1, false, 1, 0),
            ],
        );

        let mut regs = TrackingRegisterFile::default();
        let mut out = Vec::new();
        assert_eq!(
            mme.execute_macro_with_registers(0, &[0], &mut regs, &mut out),
            Ok(())
        );
        assert_eq!(regs.commits, 1);
        assert_eq!(regs.rollbacks, 0);
        assert_eq!(regs.read_reg(MME_SHADOW_SCRATCH_BASE), 55);
        assert_eq!(out.len(), 2);

        let ok_len = out.len();
        assert_eq!(
            mme.execute_macro_with_registers(1, &[0], &mut regs, &mut out),
            Err(MmeError::InvalidOperation(6))
        );
        assert_eq!(regs.commits, 1);
        assert_eq!(regs.rollbacks, 1);
        assert_eq!(out.len(), ok_len);
        assert_eq!(regs.read_reg(MME_SHADOW_SCRATCH_BASE), 55);

        // Directly verify ProvisionalRegOverlay commit/rollback clear overrides.
        let mut overlay = ProvisionalRegOverlay::new(|_| 7);
        overlay.write_provisional(MME_SHADOW_SCRATCH_BASE, 123);
        assert_eq!(overlay.read_reg(MME_SHADOW_SCRATCH_BASE), 123);
        overlay.commit();
        assert_eq!(overlay.read_reg(MME_SHADOW_SCRATCH_BASE), 7);

        overlay.write_provisional(MME_SHADOW_SCRATCH_BASE, 456);
        assert_eq!(overlay.read_reg(MME_SHADOW_SCRATCH_BASE), 456);
        overlay.rollback();
        assert_eq!(overlay.read_reg(MME_SHADOW_SCRATCH_BASE), 7);
        Ok(())
    }

    #[test]
    fn provisional_non_special_reads_counter_distinguishes_normal_from_special_and_base()
    -> Result<(), MmeError> {
        let mut mme = MaxwellMmeState::new(MmeLimits::default())?;
        // Slot 0:
        // 1) Read unwritten normal reg 0x0200 (base read -> counter stays 0).
        // 2) Send 0x123 to normal reg 0x0200, then read 0x0200 (provisional non-special -> +1).
        // 3) Trigger FALCON_FIRMWARE_CALL4 (0x08C4) and read shadow_scratch[0] (0x0D00)
        //    (mirrored special -> counter stays 1).
        // 4) Write CB_DATA (0x08E4) and read CB_OFFSET (0x08E3) (mirrored special -> counter stays 1).
        // 5) Write LOAD_MME_INSTRUCTION_RAM (0x0046) and read pointer (0x0045) (special -> stays 1).
        // 6) Write LOAD_MME_START_ADDRESS_RAM (0x0048) and read pointer (0x0047) (special -> stays 1).
        upload_macro(
            &mut mme,
            0,
            0,
            &[
                enc_read(1, false, 2, 0, 0x0200),
                enc_addi(2, false, 0, 0, 0x0200),
                enc_addi(4, false, 0, 0, 0x123),
                enc_read(1, false, 3, 0, 0x0200),
                enc_addi(2, false, 0, 0, i32::from(MME_FALCON_FIRMWARE_CALL4)),
                enc_addi(4, false, 0, 0, 0),
                enc_read(1, false, 4, 0, i32::from(MME_SHADOW_SCRATCH_BASE)),
                enc_addi(2, false, 0, 0, i32::from(MME_CONST_BUFFER_DATA_FIRST)),
                enc_addi(4, false, 0, 0, 9),
                enc_read(1, false, 5, 0, i32::from(MME_CONST_BUFFER_OFFSET)),
                enc_addi(2, false, 0, 0, i32::from(LOAD_MME_INSTRUCTION_RAM)),
                enc_addi(4, false, 0, 0, 1),
                enc_read(1, false, 6, 0, i32::from(LOAD_MME_INSTRUCTION_RAM_POINTER)),
                enc_addi(2, false, 0, 0, i32::from(LOAD_MME_START_ADDRESS_RAM)),
                enc_addi(4, false, 0, 0, 1),
                enc_read(1, true, 7, 0, i32::from(LOAD_MME_START_ADDRESS_RAM_POINTER)),
                nop(),
            ],
        );

        let mut out = Vec::new();
        mme.execute_macro(0, &[0], |_| 0, &mut out)?;
        assert_eq!(mme.counters().provisional_non_special_reads, 1);

        // Also verify direct reads of the special trigger registers themselves do not count.
        let mut overlay = ProvisionalRegOverlay::new(|_| 0);
        for special in [
            MME_FALCON_FIRMWARE_CALL4,
            MME_CONST_BUFFER_DATA_FIRST,
            MME_CONST_BUFFER_DATA_LAST,
            LOAD_MME_INSTRUCTION_RAM,
            LOAD_MME_START_ADDRESS_RAM,
        ] {
            overlay.write_provisional(special, 77);
            assert_eq!(overlay.read_reg(special), 77);
        }
        assert_eq!(overlay.provisional_non_special_reads, 0);

        overlay.write_provisional(0x0201, 88);
        assert_eq!(overlay.read_reg(0x0201), 88);
        assert_eq!(overlay.provisional_non_special_reads, 1);
        Ok(())
    }
}
