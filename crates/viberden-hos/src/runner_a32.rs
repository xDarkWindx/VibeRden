//! Pure Layer 1 multi-thread `AArch32` guest execution loop ([`GuestMachineA32`]) and normative
//! §6.4.3 A32 initial thread context builder ([`build_initial_cpu_context_a32`]).
//!
//! Static dispatch (`C: CpuCoreA32<E>`, `E: GuestRunnerEnv`, `P: MappingPublisher`, `I: IpcBridge`)
//! with zero `dyn CpuCoreA32` on the hot path (`D-A32-5`).

use std::collections::BTreeMap;

use viberden_memory_model::KernelZeroKind;
use viberden_types::{
    ByteLen, Cpsr, CpuContextA32, CpuCoreA32, Fpscr, GuestPAddr, GuestVAddr, HaltReason,
    InterruptMask, KernelObjectHandle, WriterId,
};

use crate::ipc::IpcBridge;
use crate::kernel_objects::{KObject, ThreadState};
use crate::page_table::ZeroedPhysicalReceipt;
use crate::published_table::MappingChangeBatch;
use crate::result::ResultCode;
use crate::runner::{
    GuestRunnerEnv, IcacheDrain, MappingPublisher, PendingSvcWriteback, RunReport, RunnerConfig,
    RunnerError, StopReason,
};
use crate::svc::KernelState;
use crate::svc_abi::{SvcHostOps, SvcOutcome, TlsSlotAllocator, handle_svc_a32};
use crate::svc_table::apply_pending_writeback_a32;

/// Truncates a 64-bit value to its low 32 bits cleanly without `as` casts.
const fn trunc_u32(val: u64) -> u32 {
    let [b0, b1, b2, b3, ..] = val.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

/// Builds the normative A32 EL0 User initial thread context (`docs/architecture.md` §6.4.3,
/// `#245 [B2]`):
/// - `r[0] = arg as u32`, `r[1..=12] = 0`, `r[13] = stack_top as u32`, `r[14] = 0`,
///   `r[15] = (entry & !1) as u32`
/// - `ext_regs = [0; 64]`, `fpscr = 0`, `tpidr_urw = 0`, `tpidr_uro = tls_va as u32`
/// - `cpsr = 0x10 | ((entry & 1) << 5)` (User EL0 + Thumb bit `T` when `entry` is odd).
#[must_use]
pub const fn build_initial_cpu_context_a32(
    entry: GuestVAddr,
    arg: u64,
    stack_top: GuestVAddr,
    tls_va: GuestVAddr,
) -> CpuContextA32 {
    let entry_u32 = trunc_u32(entry.get());
    let is_thumb = (entry_u32 & 1) != 0;
    let cpsr_raw = if is_thumb { 0x30 } else { 0x10 };
    let mut r = [0_u32; 16];
    r[0] = trunc_u32(arg);
    r[13] = trunc_u32(stack_top.get());
    r[15] = entry_u32 & !1;
    CpuContextA32 {
        r,
        ext_regs: [0_u32; 64],
        cpsr: Cpsr::from_raw(cpsr_raw),
        fpscr: Fpscr::from_raw(0),
        tpidr_urw: 0,
        tpidr_uro: trunc_u32(tls_va.get()),
    }
}

/// Per-thread A32 architectural execution state owned by [`GuestMachineA32`].
#[derive(Debug, Clone)]
pub struct ThreadExecStateA32 {
    /// Saved `AArch32` register context.
    pub ctx: CpuContextA32,
    /// Thread-local storage (`TPIDRURO`) virtual address (`0x200`-byte slot).
    pub tls_va: GuestVAddr,
    /// Deferred SVC wakeup register writeback (`WaitSync` -> `(r0, r1)`, `ResultOnly` -> `r0`).
    pub pending_writeback: PendingSvcWriteback,
    /// Remaining ticks in the thread's current scheduling quantum.
    pub remaining_quantum: u64,
}

struct RunnerSvcHostA32<'a, C, E, P> {
    core: &'a mut C,
    publisher: &'a mut P,
    _env: std::marker::PhantomData<fn(&mut E)>,
}

impl<C, E, P> SvcHostOps for RunnerSvcHostA32<'_, C, E, P>
where
    C: CpuCoreA32<E>,
    E: GuestRunnerEnv,
    P: MappingPublisher,
{
    type Error = RunnerError;

    fn publish_batch(&mut self, batch: &MappingChangeBatch) -> Result<(), Self::Error> {
        self.publisher.publish_batch(batch)
    }

    fn alloc_physical(&mut self, len: ByteLen) -> Option<GuestPAddr> {
        self.publisher.alloc_physical(len)
    }

    fn zero_physical(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        kind: KernelZeroKind,
    ) -> Result<ZeroedPhysicalReceipt, Self::Error> {
        self.publisher.zero_physical(paddr, len, kind)
    }

    fn write_physical(
        &mut self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
    ) -> Result<(), Self::Error> {
        self.publisher.write_physical(paddr, src, writer)
    }

    fn invalidate_icache_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
    ) -> Result<(), Self::Error> {
        self.core
            .invalidate_cache_range(addr, len)
            .map_err(RunnerError::from)
    }
}

/// Pure Layer 1 multi-thread `AArch32` guest execution loop with static dispatch.
pub struct GuestMachineA32<C, E, P, I>
where
    C: CpuCoreA32<E>,
    E: GuestRunnerEnv,
    P: MappingPublisher,
    I: IpcBridge,
{
    core: C,
    env: E,
    kernel: KernelState,
    publisher: P,
    ipc: I,
    tls_allocator: TlsSlotAllocator,
    config: RunnerConfig,
    threads: BTreeMap<KernelObjectHandle, ThreadExecStateA32>,
    active_thread: Option<KernelObjectHandle>,
    next_core_cursor: u8,
}

impl<C, E, P, I> std::fmt::Debug for GuestMachineA32<C, E, P, I>
where
    C: CpuCoreA32<E>,
    E: GuestRunnerEnv,
    P: MappingPublisher,
    I: IpcBridge,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuestMachineA32")
            .field("active_thread", &self.active_thread)
            .field("thread_count", &self.threads.len())
            .finish_non_exhaustive()
    }
}

impl<C, E, P, I> GuestMachineA32<C, E, P, I>
where
    C: CpuCoreA32<E>,
    E: GuestRunnerEnv,
    P: MappingPublisher,
    I: IpcBridge,
{
    /// Constructs a new [`GuestMachineA32`] bound to `main_thread`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors GuestMachine::new separating core, env, kernel, publisher, ipc, main thread, and config"
    )]
    pub fn new(
        core: C,
        env: E,
        kernel: KernelState,
        publisher: P,
        ipc: I,
        main_thread: KernelObjectHandle,
        main_ctx: CpuContextA32,
        main_tls_va: GuestVAddr,
        config: RunnerConfig,
    ) -> Result<Self, RunnerError> {
        if config.quantum_ticks == 0 {
            return Err(RunnerError::InvalidConfig("quantum_ticks must be >= 1"));
        }
        let mut threads = BTreeMap::new();
        threads.insert(
            main_thread,
            ThreadExecStateA32 {
                ctx: main_ctx,
                tls_va: main_tls_va,
                pending_writeback: PendingSvcWriteback::None,
                remaining_quantum: config.quantum_ticks,
            },
        );
        Ok(Self {
            core,
            env,
            kernel,
            publisher,
            ipc,
            tls_allocator: TlsSlotAllocator::with_initial_page(main_tls_va, 1),
            config,
            threads,
            active_thread: None,
            next_core_cursor: 0,
        })
    }

    /// Returns a shared reference to the kernel state.
    #[must_use]
    pub const fn kernel(&self) -> &KernelState {
        &self.kernel
    }

    /// Returns a shared reference to the execution environment.
    #[must_use]
    pub const fn env(&self) -> &E {
        &self.env
    }

    /// Returns the saved context for `thread`, if present.
    #[must_use]
    pub fn thread_context(&self, thread: KernelObjectHandle) -> Option<&CpuContextA32> {
        self.threads.get(&thread).map(|ts| &ts.ctx)
    }

    /// Executes the A32 guest until a terminal [`StopReason`] or `max_steps` is reached.
    pub fn run_until_stop(&mut self, max_steps: u64) -> Result<RunReport, RunnerError> {
        let mut total_steps = 0_u64;
        let core_count = self.kernel.platform().application_cores;

        loop {
            if self.kernel.is_process_exited() {
                return Ok(self.build_report(StopReason::ProcessExited, total_steps));
            }
            if self.threads.is_empty() {
                return Ok(self.build_report(StopReason::AllThreadsExited, total_steps));
            }

            let Some((selected_core, thread_handle)) = self.select_runnable_thread(core_count)
            else {
                let blocked = self.count_blocked_threads();
                if blocked == 0 {
                    return Ok(self.build_report(StopReason::AllThreadsExited, total_steps));
                }
                let now_tick = self.kernel.system_tick();
                let kernel_wake = self.kernel.next_wake_tick();
                let periodic_wake = self
                    .ipc
                    .next_periodic_event_tick(now_tick)
                    .filter(|&t| t > now_tick);
                let next_deadline = match (kernel_wake, periodic_wake) {
                    (Some(kw), Some(pw)) => Some(kw.min(pw)),
                    (Some(kw), None) => Some(kw),
                    (None, Some(pw)) => Some(pw),
                    (None, None) => None,
                };
                if let Some(deadline) = next_deadline {
                    let _ = self.kernel.set_system_tick(deadline);
                    self.ipc
                        .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
                    if self.select_runnable_thread(core_count).is_some() {
                        continue;
                    }
                    if let Some(kw) = kernel_wake {
                        let _ = self.kernel.set_system_tick(kw);
                        self.ipc
                            .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
                        if self.select_runnable_thread(core_count).is_some() {
                            continue;
                        }
                    }
                }
                let _ = self.ipc.gaps_mut().mark_last_causal();
                return Ok(self.build_report(
                    StopReason::Deadlock {
                        blocked_threads: blocked,
                    },
                    total_steps,
                ));
            };

            if total_steps >= max_steps {
                return Ok(self.build_report(StopReason::StepLimitReached, total_steps));
            }

            self.switch_and_apply_writeback(thread_handle)?;

            let remaining_quantum = self
                .threads
                .get(&thread_handle)
                .map_or(self.config.quantum_ticks, |t| t.remaining_quantum)
                .max(1);
            let steps_left = max_steps.saturating_sub(total_steps);
            let use_step = self.config.single_step
                || steps_left <= self.config.max_run_overshoot_guard
                || remaining_quantum == 1;
            let budget = if use_step {
                1
            } else {
                remaining_quantum
                    .min(steps_left.saturating_sub(self.config.max_run_overshoot_guard))
                    .max(1)
            };

            self.env.set_cntpct_el0(self.kernel.system_tick());
            self.env.set_ticks_remaining(budget);
            let halt = if use_step {
                self.core.step(&mut self.env)
            } else {
                self.core.run(&mut self.env)
            };

            let executed = self.env.ticks_executed();
            total_steps = total_steps.saturating_add(executed);
            let tick_delta = executed.saturating_mul(self.config.ticks_per_step);
            if tick_delta != 0 {
                let _ = self.kernel.advance_ticks(tick_delta);
                self.ipc
                    .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
            }

            self.drain_icache()?;

            if let Some(stop) = self.dispatch_halt(halt, thread_handle)? {
                return Ok(self.build_report(stop, total_steps));
            }

            if let Some(ts) = self.threads.get_mut(&thread_handle) {
                ts.remaining_quantum = ts.remaining_quantum.saturating_sub(executed);
                if ts.remaining_quantum == 0 {
                    ts.remaining_quantum = self.config.quantum_ticks;
                }
            }
            if let Some(next_cursor) = selected_core.wrapping_add(1).checked_rem(core_count) {
                self.next_core_cursor = next_cursor;
            }
        }
    }

    fn select_runnable_thread(&mut self, core_count: u8) -> Option<(u8, KernelObjectHandle)> {
        for offset in 0..core_count {
            let core_id = self
                .next_core_cursor
                .wrapping_add(offset)
                .checked_rem(core_count)?;
            if let Some(handle) = self.kernel.scheduler().running_thread(core_id) {
                return Some((core_id, handle));
            }
        }
        None
    }

    fn count_blocked_threads(&self) -> usize {
        self.threads
            .keys()
            .filter(|&&h| {
                self.kernel
                    .objects()
                    .get(h)
                    .ok()
                    .and_then(KObject::as_thread)
                    .is_some_and(|t| {
                        matches!(
                            t.state,
                            ThreadState::WaitingSync
                                | ThreadState::WaitingMutex
                                | ThreadState::WaitingCondVar
                                | ThreadState::Sleeping
                        )
                    })
            })
            .count()
    }

    fn switch_and_apply_writeback(
        &mut self,
        next_handle: KernelObjectHandle,
    ) -> Result<(), RunnerError> {
        let switching = self.active_thread != Some(next_handle);
        if switching {
            if let Some(prev_handle) = self.active_thread
                && let Some(prev_state) = self.threads.get_mut(&prev_handle)
            {
                prev_state.ctx = self.core.context()?;
            }
            self.core.clear_exclusive_state(&mut self.env)?;
        }

        let pending = self
            .threads
            .get(&next_handle)
            .ok_or(RunnerError::MissingThread(next_handle))?
            .pending_writeback;

        let mut need_load_ctx = switching;
        if pending != PendingSvcWriteback::None {
            let (wait_result, wait_index) = self
                .kernel
                .objects()
                .get(next_handle)
                .ok()
                .and_then(KObject::as_thread)
                .map_or((ResultCode::SUCCESS, None), |t| {
                    (t.wait_result, t.wait_index)
                });
            if let Some(ts) = self.threads.get_mut(&next_handle) {
                apply_pending_writeback_a32(&mut ts.ctx, pending, wait_result, wait_index);
                ts.pending_writeback = PendingSvcWriteback::None;
            }
            need_load_ctx = true;
        }

        if need_load_ctx {
            let ts = self
                .threads
                .get(&next_handle)
                .ok_or(RunnerError::MissingThread(next_handle))?;
            self.core.set_context(&ts.ctx)?;
            self.core.set_tpidruro(trunc_u32(ts.tls_va.get()))?;
            self.active_thread = Some(next_handle);
        }

        Ok(())
    }

    fn drain_icache(&mut self) -> Result<(), RunnerError> {
        match self.env.drain_icache_invalidation() {
            IcacheDrain::None => Ok(()),
            IcacheDrain::Ranges(ranges) => {
                for (addr, len) in ranges {
                    self.core.invalidate_cache_range(addr, len)?;
                }
                Ok(())
            }
            IcacheDrain::ClearAll => {
                self.core.clear_cache()?;
                Ok(())
            }
        }
    }

    fn dispatch_halt(
        &mut self,
        halt: HaltReason,
        caller: KernelObjectHandle,
    ) -> Result<Option<StopReason>, RunnerError> {
        match halt {
            HaltReason::TicksExhausted | HaltReason::StepComplete => Ok(None),
            HaltReason::Svc { imm } => self.handle_svc_halt(imm, caller),
            HaltReason::Breakpoint { pc, imm } => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::Breakpoint { pc, imm }))
            }
            HaltReason::MemoryFault { pc, fault } => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::MemoryFault { pc, fault }))
            }
            HaltReason::UndefinedInstruction { pc, opcode } => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::UndefinedInstruction { pc, opcode }))
            }
            HaltReason::UnsupportedInstruction { pc, opcode } => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::UnsupportedInstruction { pc, opcode }))
            }
            HaltReason::InternalFault(kind) => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::InternalFault(kind)))
            }
            HaltReason::Interrupt(active) => {
                if active.contains(InterruptMask::STOP) {
                    return Ok(Some(StopReason::Interrupted(active)));
                }
                let edge = active
                    .mask()
                    .difference(InterruptMask::PAUSE)
                    .difference(InterruptMask::STOP);
                if !edge.is_empty() {
                    let _ = self.core.take_interrupt(edge)?;
                }
                if active.contains(InterruptMask::PAUSE) {
                    return Ok(Some(StopReason::Interrupted(active)));
                }
                Ok(None)
            }
        }
    }

    fn handle_svc_halt(
        &mut self,
        imm: u16,
        caller: KernelObjectHandle,
    ) -> Result<Option<StopReason>, RunnerError> {
        self.core.clear_exclusive_state(&mut self.env)?;

        let caller_core = self
            .kernel
            .objects()
            .get(caller)
            .ok()
            .and_then(KObject::as_thread)
            .and_then(|t| t.current_core);

        let mut ctx = self.core.context()?;
        let tls_va = self
            .threads
            .get(&caller)
            .ok_or(RunnerError::MissingThread(caller))?
            .tls_va;

        let outcome = {
            let mut host = RunnerSvcHostA32 {
                core: &mut self.core,
                publisher: &mut self.publisher,
                _env: std::marker::PhantomData,
            };
            handle_svc_a32(
                imm,
                caller,
                tls_va,
                &mut ctx,
                &mut self.kernel,
                self.env.hle_memory(),
                &mut host,
                &mut self.ipc,
                &mut self.tls_allocator,
                self.config.halt_on_unimplemented_svc,
            )?
        };

        if let Some(ts) = self.threads.get_mut(&caller) {
            ts.ctx = ctx;
        }

        match outcome {
            SvcOutcome::ProcessExited => return Ok(Some(StopReason::ProcessExited)),
            SvcOutcome::GuestBreak(ev) => return Ok(Some(StopReason::GuestBreak(ev))),
            SvcOutcome::UnimplementedSvc { imm: raw_imm } => {
                return Ok(Some(StopReason::UnimplementedSvc { imm: raw_imm }));
            }
            SvcOutcome::ThreadCreated {
                thread_handle,
                entry,
                arg,
                stack_top,
                tls_va: child_tls,
            } => {
                let child_ctx = build_initial_cpu_context_a32(entry, arg, stack_top, child_tls);
                self.threads.insert(
                    thread_handle,
                    ThreadExecStateA32 {
                        ctx: child_ctx,
                        tls_va: child_tls,
                        pending_writeback: PendingSvcWriteback::None,
                        remaining_quantum: self.config.quantum_ticks,
                    },
                );
            }
            SvcOutcome::ThreadReclaimed { thread } | SvcOutcome::ThreadExited { thread } => {
                if let Some(exec) = self.threads.remove(&thread) {
                    self.tls_allocator.release_slot(exec.tls_va);
                }
            }
            SvcOutcome::Continue => {}
        }

        let current_state = self
            .kernel
            .objects()
            .get(caller)
            .ok()
            .and_then(KObject::as_thread)
            .map(|t| t.state);

        let still_on_selected_core = caller_core
            .is_some_and(|core| self.kernel.scheduler().running_thread(core) == Some(caller));

        if still_on_selected_core {
            self.core.set_context(&ctx)?;
        } else {
            self.active_thread = None;
            let writeback = match current_state {
                Some(ThreadState::WaitingSync) => PendingSvcWriteback::WaitSync,
                Some(ThreadState::WaitingMutex | ThreadState::WaitingCondVar) => {
                    PendingSvcWriteback::ResultOnly
                }
                _ => PendingSvcWriteback::None,
            };
            if let Some(ts) = self.threads.get_mut(&caller) {
                ts.pending_writeback = writeback;
            }
        }

        Ok(None)
    }

    fn build_report(&self, stop_reason: StopReason, total_steps: u64) -> RunReport {
        let mut svc_histogram = BTreeMap::new();
        for (imm_idx, &count) in self.kernel.svc_counts().iter().enumerate() {
            if count > 0
                && let Ok(imm) = u8::try_from(imm_idx)
            {
                svc_histogram.insert(imm, count);
            }
        }
        RunReport {
            stop_reason,
            total_steps,
            total_ticks: self.kernel.system_tick(),
            svc_histogram,
            debug_strings: self.kernel.debug_log().to_vec(),
            break_events: self.kernel.break_events().to_vec(),
            service_gaps: self.ipc.gaps().clone(),
            gpu_counters: self.ipc.gpu_counters(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_a32_context_matches_normative_table_arm_and_thumb() {
        let arm_ctx = build_initial_cpu_context_a32(
            GuestVAddr::new(0x0020_0000),
            0xDEAD_BEEF,
            GuestVAddr::new(0x0100_0000),
            GuestVAddr::new(0x0200_0200),
        );
        assert_eq!(arm_ctx.r[0], 0xDEAD_BEEF);
        assert_eq!(&arm_ctx.r[1..=12], &[0_u32; 12]);
        assert_eq!(arm_ctx.sp(), 0x0100_0000);
        assert_eq!(arm_ctx.lr(), 0);
        assert_eq!(arm_ctx.pc(), 0x0020_0000);
        assert_eq!(arm_ctx.cpsr.raw(), 0x10);
        assert!(!arm_ctx.cpsr.t());
        assert_eq!(arm_ctx.fpscr.raw(), 0);
        assert_eq!(arm_ctx.ext_regs, [0_u32; 64]);
        assert_eq!(arm_ctx.tpidr_urw, 0);
        assert_eq!(arm_ctx.tpidr_uro, 0x0200_0200);

        let thumb_ctx = build_initial_cpu_context_a32(
            GuestVAddr::new(0x0020_0101),
            0x1234,
            GuestVAddr::new(0x0100_0000),
            GuestVAddr::new(0x0200_0400),
        );
        assert_eq!(thumb_ctx.pc(), 0x0020_0100);
        assert_eq!(thumb_ctx.cpsr.raw(), 0x30);
        assert!(thumb_ctx.cpsr.t());
        assert_eq!(thumb_ctx.tpidr_uro, 0x0200_0400);
    }
}
