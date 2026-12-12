//! Differential CPU verification harness (`DifferentialHarness`) and comparison policy
//! (`ComparePolicy`) over `CpuCore<OracleEnv>`.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use viberden_cpu_interp::InterpA64;
use viberden_types::addr::GuestVAddr;
use viberden_types::cpu::{CpuContext, CpuCore, CpuEnv, CpuStateError, HaltReason};

use crate::memory::{OracleEnv, OracleMemory};

/// Executable `FPCR` bitmask preserved by the x64 Dynarmic backend (`[D1]`,
/// `A64JitState::SetFpcr`).
pub const FPCR_X64_MASK: u32 = 0x07C8_9F00;

/// Executable `FPSR` bitmask preserved by the x64 Dynarmic backend (`[D1]`,
/// `A64JitState::SetFpsr`: `QC` bit 27 + `IDC|IXC|UFC|OFC|DZC|IOC` bits `7,4..0`).
pub const FPSR_X64_MASK: u32 = 0x0800_009F;

/// Explicit declaration of an architectural field or bit-range excluded from differential
/// comparison, together with the exact rationale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NotComparedEntry {
    /// Field or bit-range identifier.
    pub field: &'static str,
    /// Documented rationale for excluding this field from differential comparison.
    pub reason: &'static str,
}

/// Default table of fields explicitly excluded from differential comparison.
pub const DEFAULT_NOT_COMPARED: &[NotComparedEntry] = &[
    NotComparedEntry {
        field: "PSTATE[27:0]",
        reason: "only Pstate::nzcv_bits() (bits 31..28) are uniformly materialized across EL0 backends",
    },
    NotComparedEntry {
        field: "FPCR & !0x07C8_9F00",
        reason: "non-executable reserved FPCR bits masked by x64 Dynarmic ([D1])",
    },
    NotComparedEntry {
        field: "FPSR & !0x0800_009F",
        reason: "non-cumulative reserved FPSR bits masked by x64 Dynarmic ([D1])",
    },
    NotComparedEntry {
        field: "FPSR[7,4:0] (opt-in narrowing on non-FRINT FP ops)",
        reason: "ComparePolicy::x64_verify() keeps FPSR_X64_MASK enabled by default (covering QC, FRINTX IXC, and FRINT* sNaN IOC); tests exercising non-FRINT FP ops (FADD/FSUB/FMUL/FDIV/FMADD/FSQRT/FCVT) narrow fpsr_mask explicitly via opt-in until InterpA64 accumulates their IEEE-754 flags ([D55], owner: Frente A / viberden-cpu-interp, expiry: Fase 1 before Degrau 1B / amberlith)",
    },
    NotComparedEntry {
        field: "ticks_remaining (on synchronous traps)",
        reason: "trap halts (SVC/BRK/Undefined/Unsupported/MemoryFault) exclude tick comparison",
    },
    NotComparedEntry {
        field: "exclusive_granule",
        reason: "OracleEnv invalidates on any overlapping store whereas Dynarmic global monitor compares value on STXR",
    },
    NotComparedEntry {
        field: "ic_ops",
        reason: "instruction cache notifications are verified via explicit drain_ic_ops() assertions",
    },
];

/// Policy defining the exact comparable domain for [`DifferentialHarness`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ComparePolicy {
    /// Bitmask applied to `FPCR` before comparing reference and candidate.
    pub fpcr_mask: u32,
    /// Bitmask applied to `FPSR` before comparing reference and candidate.
    pub fpsr_mask: u32,
    /// Whether to compare `ticks_remaining` on non-trap `step_once` completions.
    pub compare_ticks_on_step: bool,
}

impl Default for ComparePolicy {
    fn default() -> Self {
        Self::x64_verify()
    }
}

impl ComparePolicy {
    /// Standard differential verification policy for `DynarmicA64` (x64) vs `InterpA64`.
    #[must_use]
    pub const fn x64_verify() -> Self {
        Self {
            fpcr_mask: FPCR_X64_MASK,
            fpsr_mask: FPSR_X64_MASK,
            compare_ticks_on_step: true,
        }
    }

    /// Returns the explicit table of non-compared fields and their rationales.
    #[must_use]
    pub const fn not_compared(&self) -> &'static [NotComparedEntry] {
        DEFAULT_NOT_COMPARED
    }

    /// Returns `true` for synchronous trap halts where tick comparison is explicitly excluded.
    #[must_use]
    pub const fn is_trap_halt(halt: HaltReason) -> bool {
        matches!(
            halt,
            HaltReason::Svc { .. }
                | HaltReason::Breakpoint { .. }
                | HaltReason::UndefinedInstruction { .. }
                | HaltReason::UnsupportedInstruction { .. }
                | HaltReason::MemoryFault { .. }
        )
    }
}

/// Single architectural or memory mismatch observed between reference and candidate cores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateMismatch {
    /// `HaltReason` differed between reference and candidate.
    HaltReason {
        /// Reference core halt reason.
        reference: HaltReason,
        /// Candidate core halt reason.
        candidate: HaltReason,
    },
    /// General-purpose register `X[reg]` differed.
    Gpr {
        /// Register index (`0..=30`).
        reg: u8,
        /// Reference value.
        reference: u64,
        /// Candidate value.
        candidate: u64,
    },
    /// Stack pointer (`SP`) differed.
    Sp {
        /// Reference value.
        reference: u64,
        /// Candidate value.
        candidate: u64,
    },
    /// Program counter (`PC`) differed.
    Pc {
        /// Reference PC.
        reference: GuestVAddr,
        /// Candidate PC.
        candidate: GuestVAddr,
    },
    /// `Pstate::nzcv_bits()` differed.
    PstateNzcv {
        /// Reference NZCV bits.
        reference: u32,
        /// Candidate NZCV bits.
        candidate: u32,
    },
    /// 128-bit SIMD/FP vector register `V[reg]` differed.
    Simd {
        /// Register index (`0..=31`).
        reg: u8,
        /// Reference value.
        reference: u128,
        /// Candidate value.
        candidate: u128,
    },
    /// Masked `FPCR` differed.
    Fpcr {
        /// Policy mask applied.
        mask: u32,
        /// Masked reference `FPCR`.
        reference: u32,
        /// Masked candidate `FPCR`.
        candidate: u32,
    },
    /// Masked `FPSR` differed.
    Fpsr {
        /// Policy mask applied.
        mask: u32,
        /// Masked reference `FPSR`.
        reference: u32,
        /// Masked candidate `FPSR`.
        candidate: u32,
    },
    /// `TPIDR_EL0` differed.
    TpidrEl0 {
        /// Reference value.
        reference: u64,
        /// Candidate value.
        candidate: u64,
    },
    /// `TPIDRRO_EL0` differed.
    TpidrroEl0 {
        /// Reference value.
        reference: u64,
        /// Candidate value.
        candidate: u64,
    },
    /// `ticks_remaining` differed on a non-trap halt.
    TicksRemaining {
        /// Reference remaining ticks.
        reference: u64,
        /// Candidate remaining ticks.
        candidate: u64,
    },
    /// A guest RAM byte written during the current step or slice differed in presence or value.
    RamByte {
        /// Guest virtual address of the diverging byte.
        addr: GuestVAddr,
        /// Byte value written by the reference core in this step (`None` if not written in this step).
        reference: Option<u8>,
        /// Byte value written by the candidate core in this step (`None` if not written in this step).
        candidate: Option<u8>,
    },
}

impl fmt::Display for StateMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HaltReason {
                reference,
                candidate,
            } => write!(f, "HaltReason: ref={reference} cand={candidate}"),
            Self::Gpr {
                reg,
                reference,
                candidate,
            } => write!(f, "X{reg}: ref=0x{reference:016x} cand=0x{candidate:016x}"),
            Self::Sp {
                reference,
                candidate,
            } => write!(f, "SP: ref=0x{reference:016x} cand=0x{candidate:016x}"),
            Self::Pc {
                reference,
                candidate,
            } => write!(f, "PC: ref={reference} cand={candidate}"),
            Self::PstateNzcv {
                reference,
                candidate,
            } => write!(
                f,
                "PSTATE.NZCV: ref=0x{reference:08x} cand=0x{candidate:08x}"
            ),
            Self::Simd {
                reg,
                reference,
                candidate,
            } => write!(f, "V{reg}: ref=0x{reference:032x} cand=0x{candidate:032x}"),
            Self::Fpcr {
                mask,
                reference,
                candidate,
            } => write!(
                f,
                "FPCR(mask=0x{mask:08x}): ref=0x{reference:08x} cand=0x{candidate:08x}"
            ),
            Self::Fpsr {
                mask,
                reference,
                candidate,
            } => write!(
                f,
                "FPSR(mask=0x{mask:08x}): ref=0x{reference:08x} cand=0x{candidate:08x}"
            ),
            Self::TpidrEl0 {
                reference,
                candidate,
            } => write!(
                f,
                "TPIDR_EL0: ref=0x{reference:016x} cand=0x{candidate:016x}"
            ),
            Self::TpidrroEl0 {
                reference,
                candidate,
            } => write!(
                f,
                "TPIDRRO_EL0: ref=0x{reference:016x} cand=0x{candidate:016x}"
            ),
            Self::TicksRemaining {
                reference,
                candidate,
            } => write!(f, "ticks_remaining: ref={reference} cand={candidate}"),
            Self::RamByte {
                addr,
                reference,
                candidate,
            } => write!(f, "RAM[{addr}]: ref={reference:?} cand={candidate:?}"),
        }
    }
}

/// Structured report emitted on the first architectural or RAM divergence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DivergenceReport {
    /// 1-based step or run-slice index where the divergence occurred.
    pub step_index: u64,
    /// Halt reason returned by the reference core.
    pub ref_halt: HaltReason,
    /// Halt reason returned by the candidate core.
    pub cand_halt: HaltReason,
    /// Program counter of the reference core after execution.
    pub ref_pc: GuestVAddr,
    /// Program counter of the candidate core after execution.
    pub cand_pc: GuestVAddr,
    /// All field and RAM mismatches collected at this comparison point.
    pub mismatches: Vec<StateMismatch>,
}

impl fmt::Display for DivergenceReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "divergence at step {} (ref_pc={}, cand_pc={}, {} mismatches): ",
            self.step_index,
            self.ref_pc,
            self.cand_pc,
            self.mismatches.len()
        )?;
        for (idx, m) in self.mismatches.iter().enumerate() {
            if idx > 0 {
                f.write_str("; ")?;
            }
            write!(f, "{m}")?;
        }
        Ok(())
    }
}

/// Summary returned when a differential run completes with zero divergences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OracleRunSummary {
    /// Total number of compared steps or run slices (`> 0`).
    pub compared_steps: u64,
    /// Final `HaltReason` agreed upon by both cores.
    pub final_halt: HaltReason,
    /// Final `PC` agreed upon by both cores.
    pub final_pc: GuestVAddr,
}

/// Error returned by [`DifferentialHarness`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OracleError {
    /// Zero steps or slices were compared (`compared_steps == 0` floor violation).
    ZeroStepsCompared,
    /// Reference core returned a [`CpuStateError`] while reading or writing architectural state.
    ReferenceState(CpuStateError),
    /// Candidate core returned a [`CpuStateError`] while reading or writing architectural state.
    CandidateState(CpuStateError),
    /// First architectural or memory divergence between reference and candidate.
    Divergence(Box<DivergenceReport>),
}

impl fmt::Display for OracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroStepsCompared => f.write_str("oracle compared zero steps"),
            Self::ReferenceState(err) => write!(f, "reference core state error: {err}"),
            Self::CandidateState(err) => write!(f, "candidate core state error: {err}"),
            Self::Divergence(report) => write!(f, "{report}"),
        }
    }
}

impl Error for OracleError {}

/// Lock-step differential harness comparing a reference core `R` against a candidate core `C`
/// over identical [`OracleEnv`] instances.
#[derive(Debug)]
pub struct DifferentialHarness<R, C> {
    reference: R,
    candidate: C,
    ref_env: OracleEnv,
    cand_env: OracleEnv,
    policy: ComparePolicy,
    compared_steps: u64,
}

/// Convenience alias for comparing a candidate core `C` against [`InterpA64`].
pub type InterpOracleHarness<C> = DifferentialHarness<InterpA64, C>;

impl<C> DifferentialHarness<InterpA64, C>
where
    C: CpuCore<OracleEnv>,
{
    /// Constructs a differential harness using a fresh [`InterpA64`] as the reference core.
    pub fn with_interp(
        candidate: C,
        memory: OracleMemory,
        initial_ctx: &CpuContext,
        ticks: u64,
        policy: ComparePolicy,
    ) -> Result<Self, OracleError> {
        Self::new(
            InterpA64::new(),
            candidate,
            memory,
            initial_ctx,
            ticks,
            policy,
        )
    }
}

impl<R, C> DifferentialHarness<R, C>
where
    R: CpuCore<OracleEnv>,
    C: CpuCore<OracleEnv>,
{
    /// Constructs a new harness, seeding both cores with `initial_ctx` and identical clones of
    /// `memory` and `ticks`.
    pub fn new(
        mut reference: R,
        mut candidate: C,
        memory: OracleMemory,
        initial_ctx: &CpuContext,
        ticks: u64,
        policy: ComparePolicy,
    ) -> Result<Self, OracleError> {
        reference
            .set_context(initial_ctx)
            .map_err(OracleError::ReferenceState)?;
        candidate
            .set_context(initial_ctx)
            .map_err(OracleError::CandidateState)?;
        let cand_mem = memory.clone();
        Ok(Self {
            reference,
            candidate,
            ref_env: OracleEnv::new(memory, ticks),
            cand_env: OracleEnv::new(cand_mem, ticks),
            policy,
            compared_steps: 0,
        })
    }

    /// Executes one architectural instruction via `step()` on both cores and compares full
    /// architectural state, `HaltReason`, and guest RAM writes.
    pub fn step_once(&mut self) -> Result<HaltReason, OracleError> {
        self.ref_env.memory_mut().clear_step_write_log();
        self.cand_env.memory_mut().clear_step_write_log();
        let ref_halt = self.reference.step(&mut self.ref_env);
        let cand_halt = self.candidate.step(&mut self.cand_env);
        self.compared_steps = self.compared_steps.saturating_add(1);
        let compare_ticks =
            self.policy.compare_ticks_on_step && !ComparePolicy::is_trap_halt(ref_halt);
        self.compare_state(ref_halt, cand_halt, compare_ticks)?;
        Ok(ref_halt)
    }

    /// Runs up to `max_steps` lock-step instructions, stopping early on any non-`StepComplete`
    /// halt. Fails with [`OracleError::ZeroStepsCompared`] if `max_steps == 0`.
    pub fn run_steps(&mut self, max_steps: u64) -> Result<OracleRunSummary, OracleError> {
        self.run_until_halt(max_steps, |_| false)
    }

    /// Runs up to `max_steps` lock-step instructions, stopping early as soon as `stop_on(halt)`
    /// returns `true` or any halt other than [`HaltReason::StepComplete`] occurs.
    ///
    /// Fails with [`OracleError::ZeroStepsCompared`] if `max_steps == 0`.
    pub fn run_until_halt(
        &mut self,
        max_steps: u64,
        stop_on: impl Fn(HaltReason) -> bool,
    ) -> Result<OracleRunSummary, OracleError> {
        if max_steps == 0 {
            return Err(OracleError::ZeroStepsCompared);
        }
        let mut last_halt = HaltReason::StepComplete;
        for _ in 0..max_steps {
            last_halt = self.step_once()?;
            if stop_on(last_halt) || last_halt != HaltReason::StepComplete {
                break;
            }
        }
        let ctx = self
            .reference
            .context()
            .map_err(OracleError::ReferenceState)?;
        Ok(OracleRunSummary {
            compared_steps: self.compared_steps,
            final_halt: last_halt,
            final_pc: ctx.pc,
        })
    }

    /// Executes a `run()` slice with `budget` ticks on both cores and compares full architectural
    /// state, `HaltReason`, and guest RAM writes. Fails with [`OracleError::ZeroStepsCompared`]
    /// if `budget == 0`.
    pub fn run_budget(&mut self, budget: u64) -> Result<OracleRunSummary, OracleError> {
        if budget == 0 {
            return Err(OracleError::ZeroStepsCompared);
        }
        self.ref_env.memory_mut().clear_step_write_log();
        self.cand_env.memory_mut().clear_step_write_log();
        self.ref_env.set_ticks_remaining(budget);
        self.cand_env.set_ticks_remaining(budget);
        let ref_halt = self.reference.run(&mut self.ref_env);
        let cand_halt = self.candidate.run(&mut self.cand_env);
        self.compared_steps = self.compared_steps.saturating_add(1);
        self.compare_state(ref_halt, cand_halt, false)?;
        let ctx = self
            .reference
            .context()
            .map_err(OracleError::ReferenceState)?;
        Ok(OracleRunSummary {
            compared_steps: self.compared_steps,
            final_halt: ref_halt,
            final_pc: ctx.pc,
        })
    }

    /// Returns the total number of compared steps/slices executed so far.
    #[must_use]
    pub const fn compared_steps(&self) -> u64 {
        self.compared_steps
    }

    /// Returns the active [`ComparePolicy`].
    #[must_use]
    pub const fn policy(&self) -> &ComparePolicy {
        &self.policy
    }

    /// Returns a shared reference to the reference core.
    #[must_use]
    pub const fn reference(&self) -> &R {
        &self.reference
    }

    /// Returns a mutable reference to the reference core.
    pub const fn reference_mut(&mut self) -> &mut R {
        &mut self.reference
    }

    /// Returns a shared reference to the candidate core.
    #[must_use]
    pub const fn candidate(&self) -> &C {
        &self.candidate
    }

    /// Returns a mutable reference to the candidate core.
    pub const fn candidate_mut(&mut self) -> &mut C {
        &mut self.candidate
    }

    /// Returns a shared reference to the reference [`OracleEnv`].
    #[must_use]
    pub const fn ref_env(&self) -> &OracleEnv {
        &self.ref_env
    }

    /// Returns a mutable reference to the reference [`OracleEnv`].
    pub const fn ref_env_mut(&mut self) -> &mut OracleEnv {
        &mut self.ref_env
    }

    /// Returns a shared reference to the candidate [`OracleEnv`].
    #[must_use]
    pub const fn cand_env(&self) -> &OracleEnv {
        &self.cand_env
    }

    /// Returns a mutable reference to the candidate [`OracleEnv`].
    pub const fn cand_env_mut(&mut self) -> &mut OracleEnv {
        &mut self.cand_env
    }

    fn compare_state(
        &self,
        ref_halt: HaltReason,
        cand_halt: HaltReason,
        compare_ticks: bool,
    ) -> Result<(), OracleError> {
        let ref_ctx = self
            .reference
            .context()
            .map_err(OracleError::ReferenceState)?;
        let cand_ctx = self
            .candidate
            .context()
            .map_err(OracleError::CandidateState)?;

        let mut mismatches = Vec::new();
        if ref_halt != cand_halt {
            mismatches.push(StateMismatch::HaltReason {
                reference: ref_halt,
                candidate: cand_halt,
            });
        }

        compare_contexts(&ref_ctx, &cand_ctx, self.policy, &mut mismatches);

        if compare_ticks && self.ref_env.ticks_remaining() != self.cand_env.ticks_remaining() {
            mismatches.push(StateMismatch::TicksRemaining {
                reference: self.ref_env.ticks_remaining(),
                candidate: self.cand_env.ticks_remaining(),
            });
        }

        compare_ram_byte_maps(
            self.ref_env.memory().step_written_bytes(),
            self.cand_env.memory().step_written_bytes(),
            &mut mismatches,
        );

        if mismatches.is_empty() {
            Ok(())
        } else {
            Err(OracleError::Divergence(Box::new(DivergenceReport {
                step_index: self.compared_steps,
                ref_halt,
                cand_halt,
                ref_pc: ref_ctx.pc,
                cand_pc: cand_ctx.pc,
                mismatches,
            })))
        }
    }
}

fn compare_contexts(
    ref_ctx: &CpuContext,
    cand_ctx: &CpuContext,
    policy: ComparePolicy,
    mismatches: &mut Vec<StateMismatch>,
) {
    for (idx, (&r, &c)) in ref_ctx.x.iter().zip(cand_ctx.x.iter()).enumerate() {
        if r != c {
            mismatches.push(StateMismatch::Gpr {
                reg: u8::try_from(idx).unwrap_or(0),
                reference: r,
                candidate: c,
            });
        }
    }
    if ref_ctx.sp != cand_ctx.sp {
        mismatches.push(StateMismatch::Sp {
            reference: ref_ctx.sp,
            candidate: cand_ctx.sp,
        });
    }
    if ref_ctx.pc != cand_ctx.pc {
        mismatches.push(StateMismatch::Pc {
            reference: ref_ctx.pc,
            candidate: cand_ctx.pc,
        });
    }
    let ref_nzcv = ref_ctx.pstate.nzcv_bits();
    let cand_nzcv = cand_ctx.pstate.nzcv_bits();
    if ref_nzcv != cand_nzcv {
        mismatches.push(StateMismatch::PstateNzcv {
            reference: ref_nzcv,
            candidate: cand_nzcv,
        });
    }
    for (idx, (&r, &c)) in ref_ctx.v.iter().zip(cand_ctx.v.iter()).enumerate() {
        if r != c {
            mismatches.push(StateMismatch::Simd {
                reg: u8::try_from(idx).unwrap_or(0),
                reference: r,
                candidate: c,
            });
        }
    }
    let ref_fp_ctrl = ref_ctx.fpcr.raw() & policy.fpcr_mask;
    let cand_fp_ctrl = cand_ctx.fpcr.raw() & policy.fpcr_mask;
    if ref_fp_ctrl != cand_fp_ctrl {
        mismatches.push(StateMismatch::Fpcr {
            mask: policy.fpcr_mask,
            reference: ref_fp_ctrl,
            candidate: cand_fp_ctrl,
        });
    }
    let ref_fp_status = ref_ctx.fpsr.raw() & policy.fpsr_mask;
    let cand_fp_status = cand_ctx.fpsr.raw() & policy.fpsr_mask;
    if ref_fp_status != cand_fp_status {
        mismatches.push(StateMismatch::Fpsr {
            mask: policy.fpsr_mask,
            reference: ref_fp_status,
            candidate: cand_fp_status,
        });
    }
    if ref_ctx.tpidr_el0 != cand_ctx.tpidr_el0 {
        mismatches.push(StateMismatch::TpidrEl0 {
            reference: ref_ctx.tpidr_el0,
            candidate: cand_ctx.tpidr_el0,
        });
    }
    if ref_ctx.tpidrro_el0 != cand_ctx.tpidrro_el0 {
        mismatches.push(StateMismatch::TpidrroEl0 {
            reference: ref_ctx.tpidrro_el0,
            candidate: cand_ctx.tpidrro_el0,
        });
    }
}

/// Runs the same guest program in lock-step (`run_until_halt`) and in a single `run_budget` slice,
/// verifying that both harnesses agree internally and converge to the exact same final
/// `HaltReason`, `PC`, architectural state, and cumulative guest RAM writes.
///
/// The comparison policy of `step_harness` is used for architectural masking. On divergence
/// between the lock-step and budget executions, returns [`OracleError::Divergence`] with the
/// lock-step state as `reference` and the budget state as `candidate`.
pub fn verify_step_vs_budget_equivalence<R1, C1, R2, C2>(
    step_harness: &mut DifferentialHarness<R1, C1>,
    budget_harness: &mut DifferentialHarness<R2, C2>,
    max_steps: u64,
    budget: u64,
    stop_on: impl Fn(HaltReason) -> bool,
) -> Result<(OracleRunSummary, OracleRunSummary), OracleError>
where
    R1: CpuCore<OracleEnv>,
    C1: CpuCore<OracleEnv>,
    R2: CpuCore<OracleEnv>,
    C2: CpuCore<OracleEnv>,
{
    let step_summary = step_harness.run_until_halt(max_steps, stop_on)?;
    let budget_summary = budget_harness.run_budget(budget)?;

    let step_ctx = step_harness
        .candidate()
        .context()
        .map_err(OracleError::ReferenceState)?;
    let budget_ctx = budget_harness
        .candidate()
        .context()
        .map_err(OracleError::CandidateState)?;

    let mut mismatches = Vec::new();
    if step_summary.final_halt != budget_summary.final_halt {
        mismatches.push(StateMismatch::HaltReason {
            reference: step_summary.final_halt,
            candidate: budget_summary.final_halt,
        });
    }

    compare_contexts(
        &step_ctx,
        &budget_ctx,
        *step_harness.policy(),
        &mut mismatches,
    );
    compare_ram_byte_maps(
        step_harness.cand_env().memory().written_bytes(),
        budget_harness.cand_env().memory().written_bytes(),
        &mut mismatches,
    );

    if mismatches.is_empty() {
        Ok((step_summary, budget_summary))
    } else {
        Err(OracleError::Divergence(Box::new(DivergenceReport {
            step_index: step_summary.compared_steps,
            ref_halt: step_summary.final_halt,
            cand_halt: budget_summary.final_halt,
            ref_pc: step_ctx.pc,
            cand_pc: budget_ctx.pc,
            mismatches,
        })))
    }
}

fn compare_ram_byte_maps(
    ref_writes: &BTreeMap<u64, u8>,
    cand_writes: &BTreeMap<u64, u8>,
    mismatches: &mut Vec<StateMismatch>,
) {
    let mut touched = BTreeSet::new();
    touched.extend(ref_writes.keys().copied());
    touched.extend(cand_writes.keys().copied());
    for va in touched {
        let r = ref_writes.get(&va).copied();
        let c = cand_writes.get(&va).copied();
        if r != c {
            mismatches.push(StateMismatch::RamByte {
                addr: GuestVAddr::new(va),
                reference: r,
                candidate: c,
            });
        }
    }
}
