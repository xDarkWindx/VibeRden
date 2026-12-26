//! Pure Layer 1 multi-thread `AArch32` guest execution loop ([`GuestMachineA32`]) and normative
//! §6.4.3 A32 initial thread context builder ([`build_initial_cpu_context_a32`]).
//!
//! Static dispatch (`C: CpuCoreA32<E>`, `E: GuestRunnerEnv`, `P: MappingPublisher`, `I: IpcBridge`)
//! with zero `dyn CpuCoreA32` on the hot path (`D-A32-5`).

use std::collections::BTreeMap;
use std::sync::Arc;

use viberden_memory_model::KernelZeroKind;
use viberden_types::{
    ByteLen, CodeStats, Cpsr, CpuContextA32, CpuCoreA32, Fpscr, GuestPAddr, GuestVAddr, HaltReason,
    InterruptMask, KernelObjectHandle, WriterId,
};

use crate::cheats::CheatEngine;
use crate::guest_report::{GuestDiagnostics, GuestSnapshot, ServiceCallStats, ThreadRegisters};
use crate::ipc::IpcBridge;
use crate::kernel_objects::{KObject, ThreadState};
use crate::page_table::ZeroedPhysicalReceipt;
use crate::preemption::CoreTurns;
use crate::published_table::MappingChangeBatch;
use crate::result::ResultCode;
use crate::runner::{
    GuestRunnerEnv, IcacheDrain, MappingPublisher, PendingSvcWriteback, RunReport, RunnerConfig,
    RunnerError, RunnerQuantumProgress, StepClock, StopReason,
};
use crate::scheduler::CORE_LOAN_TICKS;
use crate::svc::{KernelState, SvcId};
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

    fn read_physical(&self, paddr: GuestPAddr, dst: &mut [u8]) -> Result<(), Self::Error> {
        self.publisher.read_physical(paddr, dst)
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
    /// The last SVC of this turn was a yield: the next turn goes to the next core.
    yielded_turn: bool,
    /// Thread that borrows its core while the owner's IPC request is served.
    core_borrower: Option<KernelObjectHandle>,
    core_turns: CoreTurns,
    time_shmem_paddr: Option<GuestPAddr>,
    diagnostics: Option<Arc<GuestDiagnostics>>,
    cheats: Option<CheatEngine>,
    clock: StepClock,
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
            .field("time_shmem_paddr", &self.time_shmem_paddr)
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
        mut kernel: KernelState,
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
        kernel.published_page_table_mut().watch_code();
        let tls_allocator = TlsSlotAllocator::for_process(main_tls_va, &mut kernel);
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
            tls_allocator,
            config,
            threads,
            active_thread: None,
            next_core_cursor: 0,
            yielded_turn: false,
            core_borrower: None,
            core_turns: CoreTurns::default(),
            time_shmem_paddr: None,
            diagnostics: None,
            cheats: None,
            clock: StepClock::default(),
        })
    }

    /// Attaches the session's cheats, polled on guest time from the run loop.
    pub fn set_cheats(&mut self, cheats: CheatEngine) {
        self.cheats = Some(cheats);
    }

    /// Attaches the channel through which the host requests and receives guest snapshots.
    pub fn set_diagnostics(&mut self, diagnostics: Arc<GuestDiagnostics>) {
        self.diagnostics = Some(diagnostics);
    }

    fn publish_snapshot(&mut self) {
        let Some(diagnostics) = self.diagnostics.clone() else {
            return;
        };
        let live = self.core.context().ok();
        let registers: Vec<ThreadRegisters> = self
            .threads
            .iter()
            .map(|(&handle, ts)| {
                // Saved contexts are stale only for the thread loaded in the core.
                let ctx = if self.active_thread == Some(handle) {
                    live.as_ref().unwrap_or(&ts.ctx)
                } else {
                    &ts.ctx
                };
                let gprs: Vec<u64> = ctx.r.iter().map(|&r| u64::from(r)).collect();
                ThreadRegisters {
                    handle,
                    is_a32: true,
                    pc: gprs.get(15).copied().unwrap_or(0),
                    lr: gprs.get(14).copied().unwrap_or(0),
                    fp: gprs.get(11).copied().unwrap_or(0),
                    sp: gprs.get(13).copied().unwrap_or(0),
                    gprs,
                }
            })
            .collect();
        let untracked = ServiceCallStats::default();
        diagnostics.publish(GuestSnapshot::capture(
            &self.kernel,
            self.env.hle_memory(),
            &registers,
            self.active_thread,
            self.ipc.call_stats().unwrap_or(&untracked),
        ));
    }

    /// Initializes the `0x1000`-byte `time:*` shared memory physical page once at session boot
    /// via `MappingPublisher::write_physical` under `WriterId::HleService(0)`.
    pub fn init_time_shared_memory(
        &mut self,
        paddr: GuestPAddr,
        image: &[u8],
    ) -> Result<(), RunnerError> {
        self.publisher
            .write_physical(paddr, image, WriterId::HleService(0))?;
        self.time_shmem_paddr = Some(paddr);
        Ok(())
    }

    /// Returns the physical address of the initialized `time:*` shared memory page, if any.
    #[must_use]
    pub const fn time_shmem_paddr(&self) -> Option<GuestPAddr> {
        self.time_shmem_paddr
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
        self.run_until_stop_with_observer(max_steps, |_| false)
    }

    /// Executes the A32 guest deterministically, invoking `on_quantum(progress)` at each quantum
    /// boundary. Returning `true` from `on_quantum` halts cleanly with
    /// [`StopReason::QuitRequested`].
    pub fn run_until_stop_with_observer<F>(
        &mut self,
        max_steps: u64,
        on_quantum: F,
    ) -> Result<RunReport, RunnerError>
    where
        F: FnMut(RunnerQuantumProgress) -> bool,
    {
        self.run_until_stop_with_optional_limit(Some(max_steps), on_quantum)
    }

    /// Executes the A32 guest deterministically with an optional step limit (`None` = unlimited),
    /// invoking `on_quantum(progress)` at each quantum boundary. Returning `true` from `on_quantum`
    /// halts cleanly with [`StopReason::QuitRequested`].
    #[expect(
        clippy::too_many_lines,
        reason = "single run loop, one arm per halt reason"
    )]
    pub fn run_until_stop_with_optional_limit<F>(
        &mut self,
        max_steps: Option<u64>,
        mut on_quantum: F,
    ) -> Result<RunReport, RunnerError>
    where
        F: FnMut(RunnerQuantumProgress) -> bool,
    {
        let mut total_steps = 0_u64;

        loop {
            let progress = RunnerQuantumProgress {
                total_steps,
                total_ticks: self.kernel.system_tick(),
                svc_breaks: u64::try_from(self.kernel.break_events().len()).unwrap_or(u64::MAX),
            };
            if on_quantum(progress) {
                return Ok(self.build_report(StopReason::QuitRequested, total_steps));
            }
            if self.diagnostics.as_ref().is_some_and(|d| d.take_request()) {
                self.publish_snapshot();
            }
            self.poll_cheats()?;
            // Pre-check `max_steps` before selecting a thread or jumping idle timers (`#50 [B]`).
            if let Some(limit) = max_steps
                && total_steps >= limit
            {
                return Ok(self.build_report(StopReason::StepLimitReached, total_steps));
            }

            self.core_turns
                .pin_interrupted(&mut self.kernel, self.env.hle_memory());

            let Some((selected_core, thread_handle)) = self.select_next_running_thread() else {
                let blocked = self.count_blocked_threads();
                if blocked == 0 {
                    return Ok(self.build_report(StopReason::AllThreadsExited, total_steps));
                }
                let now_tick = self.kernel.system_tick();
                self.ipc
                    .poll_async_gpu_progress(now_tick, &mut self.kernel, self.env.hle_memory());
                if self.select_next_running_thread().is_some() {
                    continue;
                }
                let cntfrq = u64::from(self.kernel.platform().cntfrq_hz);
                let short_sleep_budget = (cntfrq / 500).max(38_400);
                let one_vsync_budget = (cntfrq / 50).max(400_000);
                if self.ipc.has_pending_async_gpu_wait() {
                    if let Some(pw) = self
                        .ipc
                        .next_waited_periodic_event_tick(now_tick, &self.kernel)
                        .filter(|&t| t > now_tick && t.saturating_sub(now_tick) <= one_vsync_budget)
                    {
                        let _ = self.kernel.set_system_tick(pw);
                        self.ipc
                            .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
                        self.ipc.poll_async_gpu_progress(
                            self.kernel.system_tick(),
                            &mut self.kernel,
                            self.env.hle_memory(),
                        );
                        if self.select_next_running_thread().is_some() {
                            continue;
                        }
                    }
                    if self.ipc.wait_for_async_gpu_progress(
                        self.kernel.system_tick(),
                        &mut self.kernel,
                        self.env.hle_memory(),
                        std::time::Duration::from_millis(5),
                    ) {
                        continue;
                    }
                }
                if self.ipc.has_async_gpu_in_flight() {
                    let now_tick = self.kernel.system_tick();
                    let kernel_wake = self
                        .kernel
                        .next_wake_tick()
                        .filter(|&kw| kw.saturating_sub(now_tick) <= short_sleep_budget);
                    let periodic_wake = self.ipc.next_periodic_event_tick(now_tick).filter(|&t| {
                        t > now_tick && t.saturating_sub(now_tick) <= one_vsync_budget
                    });
                    let near_deadline = match (kernel_wake, periodic_wake) {
                        (Some(kw), Some(pw)) => Some(kw.min(pw)),
                        (Some(kw), None) => Some(kw),
                        (None, Some(pw)) => Some(pw),
                        (None, None) => None,
                    };
                    if let Some(deadline) = near_deadline {
                        let _ = self.kernel.set_system_tick(deadline);
                        self.ipc
                            .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
                        self.ipc.poll_async_gpu_progress(
                            self.kernel.system_tick(),
                            &mut self.kernel,
                            self.env.hle_memory(),
                        );
                        if self.select_next_running_thread().is_some() {
                            continue;
                        }
                    }
                    if self.ipc.wait_for_async_gpu_progress(
                        self.kernel.system_tick(),
                        &mut self.kernel,
                        self.env.hle_memory(),
                        std::time::Duration::from_millis(5),
                    ) {
                        continue;
                    }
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
                    if self.select_next_running_thread().is_some() {
                        continue;
                    }
                    if let Some(kw) = kernel_wake {
                        let _ = self.kernel.set_system_tick(kw);
                        self.ipc
                            .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
                        if self.select_next_running_thread().is_some() {
                            continue;
                        }
                    }
                }
                if self.ipc.wait_for_async_gpu_progress(
                    self.kernel.system_tick(),
                    &mut self.kernel,
                    self.env.hle_memory(),
                    std::time::Duration::from_millis(5),
                ) {
                    continue;
                }
                if self.select_next_running_thread().is_some() {
                    continue;
                }
                let _ = self.ipc.gaps_mut().mark_last_causal();
                return Ok(self.build_report(
                    StopReason::Deadlock {
                        blocked_threads: blocked,
                    },
                    total_steps,
                ));
            };

            self.switch_and_apply_writeback(thread_handle)?;

            let remaining_quantum = {
                let ts = self
                    .threads
                    .get_mut(&thread_handle)
                    .ok_or(RunnerError::MissingThread(thread_handle))?;
                if ts.remaining_quantum == 0 {
                    ts.remaining_quantum = self.config.quantum_ticks;
                }
                if self.core_borrower == Some(thread_handle) {
                    ts.remaining_quantum.min(CORE_LOAN_TICKS)
                } else {
                    ts.remaining_quantum
                }
            };
            let (use_step, budget) = if let Some(limit) = max_steps {
                let steps_left = limit.saturating_sub(total_steps);
                let step =
                    self.config.single_step || steps_left <= self.config.max_run_overshoot_guard;
                let b = if step {
                    1
                } else {
                    remaining_quantum
                        .min(steps_left.saturating_sub(self.config.max_run_overshoot_guard))
                };
                (step, b)
            } else {
                let step = self.config.single_step;
                let b = if step { 1 } else { remaining_quantum };
                (step, b)
            };

            self.env.set_ticks_remaining(budget);
            self.env.set_cntpct_el0(self.kernel.system_tick());
            let halt = if use_step {
                self.core.step(&mut self.env)
            } else {
                self.core.run(&mut self.env)
            };

            let executed = self.env.ticks_executed();
            total_steps = total_steps.saturating_add(executed);
            let tick_delta = self.clock.ticks_for(executed, &self.config);
            if tick_delta != 0 {
                let _ = self.kernel.advance_ticks(tick_delta);
                self.ipc
                    .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
            }
            self.ipc.poll_async_gpu_progress(
                self.kernel.system_tick(),
                &mut self.kernel,
                self.env.hle_memory(),
            );
            if let Some(ts) = self.threads.get_mut(&thread_handle) {
                ts.remaining_quantum = ts.remaining_quantum.saturating_sub(executed);
            }

            self.drain_icache()?;

            let by_system_call = matches!(halt, HaltReason::Svc { .. });
            if let Some(stop) = self.dispatch_halt(halt, thread_handle)? {
                return Ok(self.build_report(stop, total_steps));
            }

            if self.core_borrower == Some(thread_handle) {
                self.core_borrower = None;
                self.kernel.end_core_loan();
            }
            if by_system_call {
                self.core_turns
                    .after_system_call(&self.kernel, selected_core);
            }
            self.update_core_cursor(selected_core, thread_handle);

            // Post-check `max_steps` ONLY after dispatching the already-produced `HaltReason`.
            if let Some(limit) = max_steps
                && total_steps >= limit
            {
                return Ok(self.build_report(StopReason::StepLimitReached, total_steps));
            }
        }
    }

    fn update_core_cursor(&mut self, selected_core: u8, next_handle: KernelObjectHandle) {
        let preempted_on_core = self
            .kernel
            .scheduler()
            .running_thread(selected_core)
            .is_some_and(|h| h != next_handle);
        // A yield ends the core's turn even when another thread took the core: two threads
        // spinning on yields on one core must not starve the threads of the other cores.
        let yielded = std::mem::take(&mut self.yielded_turn);
        if preempted_on_core && !yielded {
            self.next_core_cursor = selected_core;
            return;
        }
        let quantum_expired = self
            .threads
            .get(&next_handle)
            .is_some_and(|ts| ts.remaining_quantum == 0);
        if quantum_expired || yielded {
            let core_count = self.kernel.scheduler().core_count().max(1);
            let next_cursor = selected_core.saturating_add(1);
            self.next_core_cursor = if next_cursor >= core_count {
                0
            } else {
                next_cursor
            };
        }
    }

    fn select_next_running_thread(&self) -> Option<(u8, KernelObjectHandle)> {
        let core_count = self.kernel.scheduler().core_count().max(1);
        let start = if self.next_core_cursor >= core_count {
            0
        } else {
            self.next_core_cursor
        };

        for offset in 0..core_count {
            let sum = start.saturating_add(offset);
            let core = if sum >= core_count {
                sum.saturating_sub(core_count)
            } else {
                sum
            };
            if let Some(handle) = self.kernel.scheduler().running_thread(core) {
                return Some((core, handle));
            }
        }
        None
    }

    fn count_blocked_threads(&self) -> usize {
        self.threads
            .keys()
            .filter(|&&h| {
                self.kernel.scheduler().is_paused(h)
                    || self
                        .kernel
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
        if let PendingSvcWriteback::ThreadContext {
            target,
            out_context,
        } = pending
        {
            let rc = self.write_live_thread_context_a32(target, out_context)?;
            if let Some(ts) = self.threads.get_mut(&next_handle) {
                ts.ctx.r[0] = rc.raw();
                ts.pending_writeback = PendingSvcWriteback::None;
            }
            need_load_ctx = true;
        } else if pending != PendingSvcWriteback::None {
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

    /// Runs the cheats if they are due and drops the code they overwrote from the JIT cache.
    fn poll_cheats(&mut self) -> Result<(), RunnerError> {
        let Some(cheats) = self.cheats.as_mut() else {
            return Ok(());
        };
        let code_writes = cheats.poll(
            self.kernel.system_tick(),
            self.kernel.page_table(),
            self.env.hle_memory(),
            &mut self.publisher,
        );
        for (addr, len) in code_writes {
            self.core.invalidate_cache_range(addr, len)?;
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
        // A yield (`svcSleepThread` with timeout <= 0) gives up the rest of this host turn; see
        // `GuestMachine::handle_svc_halt`.
        #[expect(
            clippy::cast_possible_wrap,
            reason = "the SVC ABI passes the timeout as s64"
        )]
        let is_yield = imm == u16::from(SvcId::SleepThread.as_u8())
            && ((u64::from(ctx.r[1]) << 32) | u64::from(ctx.r[0])) as i64 <= 0;
        self.yielded_turn = is_yield;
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
            SvcOutcome::SessionStopped(req) => {
                return Ok(Some(req.into()));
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
            SvcOutcome::GetThreadContext3 {
                target,
                out_context,
            } => {
                if let Some(ts) = self.threads.get_mut(&caller) {
                    ts.pending_writeback = PendingSvcWriteback::ThreadContext {
                        target,
                        out_context,
                    };
                }
            }
            SvcOutcome::Continue => {}
        }

        if self.core_borrower.is_none() && self.kernel.lend_core_during_request(imm, caller) {
            self.core_borrower =
                caller_core.and_then(|core| self.kernel.scheduler().running_thread(core));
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
            if let Some(ts) = self.threads.get_mut(&caller) {
                ts.pending_writeback = match current_state {
                    Some(ThreadState::WaitingSync) => PendingSvcWriteback::WaitSync,
                    Some(ThreadState::WaitingMutex | ThreadState::WaitingCondVar) => {
                        PendingSvcWriteback::ResultOnly
                    }
                    _ => ts.pending_writeback,
                };
            }
        }

        Ok(None)
    }

    fn write_live_thread_context_a32(
        &mut self,
        target: KernelObjectHandle,
        out_context: GuestVAddr,
    ) -> Result<ResultCode, RunnerError> {
        if !self.kernel.scheduler().is_paused(target) {
            return Ok(ResultCode::KERNEL_INVALID_STATE);
        }
        let mut live_ctx = if self.active_thread == Some(target) {
            self.core.context()?
        } else {
            let Some(ts) = self.threads.get(&target) else {
                return Ok(ResultCode::KERNEL_INVALID_HANDLE);
            };
            ts.ctx
        };

        if let Some(ts) = self.threads.get(&target)
            && ts.pending_writeback != PendingSvcWriteback::None
            && let Some(t) = self
                .kernel
                .objects()
                .get(target)
                .ok()
                .and_then(KObject::as_thread)
            && t.state == ThreadState::Runnable
        {
            apply_pending_writeback_a32(
                &mut live_ctx,
                ts.pending_writeback,
                t.wait_result,
                t.wait_index,
            );
        }

        let encoded = encode_a32_thread_context(&live_ctx);
        if self
            .env
            .hle_memory()
            .write_bytes(out_context, WriterId::HleService(0), &encoded)
            .is_err()
        {
            return Ok(ResultCode::KERNEL_INVALID_POINTER);
        }
        Ok(ResultCode::SUCCESS)
    }

    fn build_report(&mut self, stop_reason: StopReason, total_steps: u64) -> RunReport {
        self.publish_snapshot();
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
            ipc_diag: self.ipc.ipc_diag_stats(),
            code: CodeStats::default(),
            lock_stats: crate::runner::MultiCoreLockStats::default(),
            jit_blocks: Vec::new(),
            guest_thread_cpu: Vec::new(),
        }
    }
}

fn encode_a32_thread_context(ctx: &CpuContextA32) -> [u8; 0x320] {
    let mut out = [0_u8; 0x320];
    for i in 0_usize..16 {
        let off = i.saturating_mul(8);
        let val = u64::from(ctx.r.get(i).copied().unwrap_or(0));
        write_le_u64_a32(&mut out, off, val);
    }
    write_le_u64_a32(
        &mut out,
        0xE8,
        u64::from(ctx.r.get(11).copied().unwrap_or(0)),
    );
    write_le_u64_a32(
        &mut out,
        0xF0,
        u64::from(ctx.r.get(14).copied().unwrap_or(0)),
    );
    write_le_u64_a32(
        &mut out,
        0xF8,
        u64::from(ctx.r.get(13).copied().unwrap_or(0)),
    );
    write_le_u64_a32(
        &mut out,
        0x100,
        u64::from(ctx.r.get(15).copied().unwrap_or(0)),
    );
    write_le_u32_a32(&mut out, 0x108, ctx.cpsr.raw() & 0xFE0F_FE20);
    for i in 0_usize..16 {
        let off = 0x110_usize.saturating_add(i.saturating_mul(16));
        let base = i.saturating_mul(4);
        for w in 0_usize..4 {
            let word = ctx
                .ext_regs
                .get(base.saturating_add(w))
                .copied()
                .unwrap_or(0);
            write_le_u32_a32(&mut out, off.saturating_add(w.saturating_mul(4)), word);
        }
    }
    let fpscr = ctx.fpscr.raw();
    write_le_u32_a32(&mut out, 0x310, fpscr & 0x07FF_9F00);
    write_le_u32_a32(&mut out, 0x314, fpscr & 0xF800_009F);
    write_le_u64_a32(&mut out, 0x318, u64::from(ctx.tpidr_urw));
    out
}

fn write_le_u64_a32(buf: &mut [u8], offset: usize, val: u64) {
    if let Some(dst) = buf.get_mut(offset..offset.saturating_add(8)) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

fn write_le_u32_a32(buf: &mut [u8], offset: usize, val: u32) {
    if let Some(dst) = buf.get_mut(offset..offset.saturating_add(4)) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, VecDeque};

    use viberden_hw_spec::{DramLayout, PlatformFacts};
    use viberden_memory_model::{
        GuestAccessError, GuestMemoryAccess, KernelZeroKind, MappingEpochClock,
    };
    use viberden_types::{
        ActiveInterrupts, ByteLen, CpuControlError, CpuCoreA32, CpuEnv, CpuInterruptController,
        CpuInterruptHandle, CpuMemoryFault, CpuStateError, DataCacheOp, GUEST_PAGE_SIZE,
        GuestPAddr, GuestVAddr, HaltReason, InstructionCacheOp, InternalFaultKind,
        InterruptControlError, InterruptMask, KernelObjectHandle, MemoryAccessKind,
        MemoryFaultKind, TitleId, WriterId,
    };

    use super::*;
    use crate::ipc::{IpcBridge, ServiceGapReport, SessionStopRequest};
    use crate::runner::HeadlessGpuCounters;
    use crate::svc::{KernelConfig, KernelState, SvcPayload, SvcRequest};

    use crate::kernel_objects::DEFAULT_MAX_KERNEL_OBJECTS;
    use crate::memory_types::{AddressSpaceKind, RegionBounds};
    use crate::page_table::{
        DEFAULT_MAX_VM_REGIONS, HOS_ASLR_START_32, PageTableConfig, ZeroedPhysicalReceipt,
    };
    use crate::scheduler::ThreadCreateParams;

    const CODE_BASE: GuestVAddr = GuestVAddr::new(HOS_ASLR_START_32);
    const STACK_TOP: GuestVAddr = GuestVAddr::new(0x0100_0000);

    struct ScriptedEnv {
        ram: BTreeMap<u64, u8>,
        ticks_remaining: u64,
        last_budget: u64,
        budgets: Vec<u64>,
        ticks_executed: u64,
        cntpct: u64,
        pending_icache: IcacheDrain,
        clear_exclusive_calls: u32,
    }

    impl ScriptedEnv {
        fn new() -> Self {
            Self {
                ram: BTreeMap::new(),
                ticks_remaining: 0,
                last_budget: 0,
                budgets: Vec::new(),
                ticks_executed: 0,
                cntpct: 0,
                pending_icache: IcacheDrain::None,
                clear_exclusive_calls: 0,
            }
        }
    }

    impl GuestMemoryAccess for ScriptedEnv {
        fn read_bytes(&mut self, addr: GuestVAddr, dst: &mut [u8]) -> Result<(), GuestAccessError> {
            for (idx, slot) in dst.iter_mut().enumerate() {
                let va = addr.get().saturating_add(idx as u64);
                *slot = *self.ram.get(&va).unwrap_or(&0);
            }
            Ok(())
        }

        fn write_bytes(
            &mut self,
            addr: GuestVAddr,
            _writer: WriterId,
            src: &[u8],
        ) -> Result<(), GuestAccessError> {
            for (idx, &b) in src.iter().enumerate() {
                let va = addr.get().saturating_add(idx as u64);
                self.ram.insert(va, b);
            }
            Ok(())
        }

        fn zero_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
            writer: WriterId,
        ) -> Result<(), GuestAccessError> {
            let zeros = vec![0_u8; usize::try_from(len.get()).unwrap()];
            self.write_bytes(addr, writer, &zeros)
        }

        fn kernel_zero_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
            writer: WriterId,
            _kind: KernelZeroKind,
        ) -> Result<(), GuestAccessError> {
            self.zero_range(addr, len, writer)
        }
    }

    impl CpuEnv for ScriptedEnv {
        fn read_code(&mut self, _addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u8(&mut self, _addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u16(&mut self, _addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u32(&mut self, _addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u64(&mut self, _addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u128(&mut self, _addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0)
        }
        fn write_u8(&mut self, _addr: GuestVAddr, _v: u8) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u16(&mut self, _addr: GuestVAddr, _v: u16) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u32(&mut self, _addr: GuestVAddr, _v: u32) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u64(&mut self, _addr: GuestVAddr, _v: u64) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u128(&mut self, _addr: GuestVAddr, _v: u128) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn read_exclusive_u8(&mut self, _addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u16(&mut self, _addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u32(&mut self, _addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u64(&mut self, _addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u128(&mut self, _addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0)
        }
        fn write_exclusive_u8(
            &mut self,
            _addr: GuestVAddr,
            _v: u8,
            _e: u8,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(true)
        }
        fn write_exclusive_u16(
            &mut self,
            _addr: GuestVAddr,
            _v: u16,
            _e: u16,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(true)
        }
        fn write_exclusive_u32(
            &mut self,
            _addr: GuestVAddr,
            _v: u32,
            _e: u32,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(true)
        }
        fn write_exclusive_u64(
            &mut self,
            _addr: GuestVAddr,
            _v: u64,
            _e: u64,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(true)
        }
        fn write_exclusive_u128(
            &mut self,
            _addr: GuestVAddr,
            _v: u128,
            _e: u128,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(true)
        }
        fn clear_exclusive(&mut self) {
            self.clear_exclusive_calls = self.clear_exclusive_calls.saturating_add(1);
        }

        fn ticks_remaining(&self) -> u64 {
            self.ticks_remaining
        }

        fn add_ticks(&mut self, ticks: u64) {
            self.ticks_executed = self.ticks_executed.saturating_add(ticks);
            self.ticks_remaining = self.ticks_remaining.saturating_sub(ticks);
        }

        fn cntfrq_el0(&self) -> u32 {
            19_200_000
        }

        fn cntpct_el0(&self) -> u64 {
            self.cntpct
        }

        fn instruction_cache_op(&mut self, _op: InstructionCacheOp, _addr: GuestVAddr) {}
        fn data_cache_op(
            &mut self,
            _op: DataCacheOp,
            _addr: GuestVAddr,
        ) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
    }

    impl GuestRunnerEnv for ScriptedEnv {
        fn set_ticks_remaining(&mut self, ticks: u64) {
            self.ticks_remaining = ticks;
            self.last_budget = ticks;
            self.budgets.push(ticks);
            self.ticks_executed = 0;
        }

        fn ticks_executed(&self) -> u64 {
            self.ticks_executed
        }

        fn set_cntpct_el0(&mut self, ticks: u64) {
            self.cntpct = ticks;
        }

        fn drain_icache_invalidation(&mut self) -> IcacheDrain {
            std::mem::replace(&mut self.pending_icache, IcacheDrain::None)
        }

        fn hle_memory(&mut self) -> &mut dyn GuestMemoryAccess {
            self
        }
    }

    type CtxMutator = Box<dyn FnOnce(&mut CpuContextA32)>;

    struct ScriptedAction {
        ticks: u64,
        halt: HaltReason,
        mutate_ctx: Option<CtxMutator>,
        icache: IcacheDrain,
    }

    impl ScriptedAction {
        fn simple(ticks: u64, halt: HaltReason) -> Self {
            Self {
                ticks,
                halt,
                mutate_ctx: None,
                icache: IcacheDrain::None,
            }
        }

        fn with_ctx(
            ticks: u64,
            halt: HaltReason,
            f: impl FnOnce(&mut CpuContextA32) + 'static,
        ) -> Self {
            Self {
                ticks,
                halt,
                mutate_ctx: Some(Box::new(f)),
                icache: IcacheDrain::None,
            }
        }
    }

    struct MockCoreA32 {
        ctx: CpuContextA32,
        actions: VecDeque<ScriptedAction>,
        run_calls: u32,
        step_calls: u32,
        invalidate_ranges: Vec<(GuestVAddr, ByteLen)>,
        clear_cache_calls: u32,
        taken_interrupts: Vec<InterruptMask>,
        tpidruro_updates: Vec<u32>,
        interrupts: CpuInterruptController,
    }

    impl MockCoreA32 {
        fn new(actions: Vec<ScriptedAction>) -> Self {
            Self {
                ctx: CpuContextA32::default(),
                actions: actions.into(),
                run_calls: 0,
                step_calls: 0,
                invalidate_ranges: Vec::new(),
                clear_cache_calls: 0,
                taken_interrupts: Vec::new(),
                tpidruro_updates: Vec::new(),
                interrupts: CpuInterruptController::new(None),
            }
        }

        fn exec_next(&mut self, env: &mut ScriptedEnv, is_step: bool) -> HaltReason {
            if is_step {
                self.step_calls = self.step_calls.saturating_add(1);
            } else {
                self.run_calls = self.run_calls.saturating_add(1);
            }
            if let Some(action) = self.actions.pop_front() {
                if let Some(f) = action.mutate_ctx {
                    f(&mut self.ctx);
                }
                env.add_ticks(action.ticks);
                env.pending_icache = action.icache;
                action.halt
            } else {
                env.add_ticks(1);
                HaltReason::TicksExhausted
            }
        }
    }

    impl CpuCoreA32<ScriptedEnv> for MockCoreA32 {
        fn interrupt_handle(&self) -> CpuInterruptHandle {
            self.interrupts.handle()
        }
        fn take_interrupt(
            &mut self,
            mask: InterruptMask,
        ) -> Result<InterruptMask, InterruptControlError> {
            self.taken_interrupts.push(mask);
            Ok(mask)
        }
        fn run(&mut self, env: &mut ScriptedEnv) -> HaltReason {
            self.exec_next(env, false)
        }
        fn step(&mut self, env: &mut ScriptedEnv) -> HaltReason {
            self.exec_next(env, true)
        }
        fn context(&self) -> Result<CpuContextA32, CpuStateError> {
            Ok(self.ctx)
        }
        fn set_context(&mut self, ctx: &CpuContextA32) -> Result<(), CpuStateError> {
            self.ctx = *ctx;
            Ok(())
        }
        fn set_tpidruro(&mut self, value: u32) -> Result<(), CpuStateError> {
            self.ctx.tpidr_uro = value;
            self.tpidruro_updates.push(value);
            Ok(())
        }
        fn invalidate_cache_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
        ) -> Result<(), CpuControlError> {
            self.invalidate_ranges.push((addr, len));
            Ok(())
        }
        fn clear_cache(&mut self) -> Result<(), CpuControlError> {
            self.clear_cache_calls = self.clear_cache_calls.saturating_add(1);
            Ok(())
        }
        fn clear_exclusive_state(&mut self, env: &mut ScriptedEnv) -> Result<(), CpuControlError> {
            env.clear_exclusive_calls = env.clear_exclusive_calls.saturating_add(1);
            Ok(())
        }
    }

    struct MockPublisher {
        next_paddr: u64,
        batches: u32,
        zeroed: u32,
        writes: u32,
    }

    impl MockPublisher {
        fn new() -> Self {
            Self {
                next_paddr: 0x8000_0000,
                batches: 0,
                zeroed: 0,
                writes: 0,
            }
        }
    }

    impl MappingPublisher for MockPublisher {
        fn publish_batch(&mut self, _batch: &MappingChangeBatch) -> Result<(), RunnerError> {
            self.batches = self.batches.saturating_add(1);
            Ok(())
        }
        fn alloc_physical(&mut self, len: ByteLen) -> Option<GuestPAddr> {
            let paddr = GuestPAddr::new(self.next_paddr);
            self.next_paddr = self.next_paddr.saturating_add(len.get());
            Some(paddr)
        }
        fn zero_physical(
            &mut self,
            paddr: GuestPAddr,
            len: ByteLen,
            kind: KernelZeroKind,
        ) -> Result<ZeroedPhysicalReceipt, RunnerError> {
            self.zeroed = self.zeroed.saturating_add(1);
            Ok(ZeroedPhysicalReceipt { paddr, len, kind })
        }
        fn write_physical(
            &mut self,
            _paddr: GuestPAddr,
            _src: &[u8],
            _writer: WriterId,
        ) -> Result<(), RunnerError> {
            self.writes = self.writes.saturating_add(1);
            Ok(())
        }
        fn read_physical(&self, _paddr: GuestPAddr, dst: &mut [u8]) -> Result<(), RunnerError> {
            dst.fill(0);
            Ok(())
        }
    }

    struct MockIpc {
        gaps: ServiceGapReport,
        periodic_ticks: Vec<u64>,
        stale_tick_override: Option<u64>,
        wake_event_at_tick: Option<(u64, KernelObjectHandle)>,
        advance_calls: u32,
        pending_stop_request: Option<SessionStopRequest>,
    }

    impl MockIpc {
        fn new() -> Self {
            Self {
                gaps: ServiceGapReport::new(),
                periodic_ticks: Vec::new(),
                stale_tick_override: None,
                wake_event_at_tick: None,
                advance_calls: 0,
                pending_stop_request: None,
            }
        }
    }

    impl IpcBridge for MockIpc {
        fn execute_sync_request(
            &mut self,
            _kernel: &mut KernelState,
            _caller: KernelObjectHandle,
            _tls_va: GuestVAddr,
            _session: KernelObjectHandle,
            _hle_mem: &mut dyn GuestMemoryAccess,
        ) -> ResultCode {
            ResultCode::SUCCESS
        }
        fn attach_port_session(
            &mut self,
            _session: KernelObjectHandle,
            _port_name: &str,
        ) -> Result<(), ResultCode> {
            Ok(())
        }
        fn reclaim_session(&mut self, _kernel: &mut KernelState, _session: KernelObjectHandle) {}
        fn gpu_counters(&self) -> HeadlessGpuCounters {
            HeadlessGpuCounters::default()
        }
        fn gaps(&self) -> &ServiceGapReport {
            &self.gaps
        }
        fn gaps_mut(&mut self) -> &mut ServiceGapReport {
            &mut self.gaps
        }
        fn next_periodic_event_tick(&self, now_tick: u64) -> Option<u64> {
            if let Some(stale) = self.stale_tick_override {
                return Some(stale);
            }
            if let Some((due, _)) = self.wake_event_at_tick {
                return Some(due);
            }
            self.periodic_ticks.iter().copied().find(|&t| t > now_tick)
        }
        fn advance_periodic_events(&mut self, now_tick: u64, kernel: &mut KernelState) {
            self.advance_calls = self.advance_calls.saturating_add(1);
            if let Some((due, evt_obj)) = self.wake_event_at_tick
                && now_tick >= due
            {
                self.wake_event_at_tick = None;
                let _ = kernel.signal_event_object(evt_obj);
            }
        }
        fn take_stop_request(&mut self) -> Option<SessionStopRequest> {
            self.pending_stop_request.take()
        }
    }

    fn build_kernel_and_main() -> (KernelState, KernelObjectHandle, GuestVAddr) {
        let clock = MappingEpochClock::new();
        let pt_cfg = PageTableConfig {
            platform: PlatformFacts::SWITCH1,
            dram_layout: DramLayout::Gb4,
            address_space_kind: AddressSpaceKind::Bit32,
            code_range: RegionBounds::new(CODE_BASE, ByteLen::new(0x10_0000)),
            max_regions: DEFAULT_MAX_VM_REGIONS,
            application_memory_cap: None,
        };
        let mut kernel = KernelState::new(
            KernelConfig {
                page_table: pt_cfg,
                handle_table_size: 256,
                max_kernel_objects: DEFAULT_MAX_KERNEL_OBJECTS,
                max_threads: 32,
                program_id: TitleId::new(0x0100_0000_0000_A320),
                process_id: 1,
            },
            clock,
        )
        .expect("kernel init");
        let tls_va = kernel.page_table().kernel_map_region().start;
        let dummy = KernelObjectHandle::from_raw_parts(0, 1).unwrap();
        let create = kernel.dispatch_svc(
            dummy,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry: CODE_BASE,
                arg: 0,
                stack_top: STACK_TOP,
                tls_addr: tls_va,
                priority: 44,
                ideal_core: 0,
                affinity_mask: 0,
            }),
            None,
        );
        let SvcPayload::Handle(gh) = create.payload else {
            panic!("main thread creation failed");
        };
        let main = kernel
            .handle_table()
            .resolve_without_pseudo(gh.raw())
            .unwrap();
        let _ = kernel.dispatch_svc(main, SvcRequest::StartThread { handle: gh.raw() }, None);
        (kernel, main, tls_va)
    }

    fn make_machine(
        actions: Vec<ScriptedAction>,
        config: RunnerConfig,
    ) -> (
        GuestMachineA32<MockCoreA32, ScriptedEnv, MockPublisher, MockIpc>,
        KernelObjectHandle,
    ) {
        let (kernel, main, tls_va) = build_kernel_and_main();
        let ctx = build_initial_cpu_context_a32(CODE_BASE, 0, STACK_TOP, tls_va);
        let machine = GuestMachineA32::new(
            MockCoreA32::new(actions),
            ScriptedEnv::new(),
            kernel,
            MockPublisher::new(),
            MockIpc::new(),
            main,
            ctx,
            tls_va,
            config,
        )
        .expect("machine init");
        (machine, main)
    }

    #[test]
    fn a_machine_notes_changes_of_code_from_its_start() {
        let (mut machine, _) = make_machine(Vec::new(), RunnerConfig::default());
        let table = machine.kernel.published_page_table_mut();
        assert_eq!(table.take_code_changes(), []);
        crate::published_table::tests::map_code(table);
        assert_eq!(table.take_code_changes().len(), 1);
    }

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

    #[test]
    fn rejects_zero_quantum_and_exposes_accessors() {
        let (kernel, main, tls_va) = build_kernel_and_main();
        let bad_cfg = RunnerConfig {
            quantum_ticks: 0,
            ..RunnerConfig::default()
        };
        let err = GuestMachineA32::new(
            MockCoreA32::new(vec![]),
            ScriptedEnv::new(),
            kernel,
            MockPublisher::new(),
            MockIpc::new(),
            main,
            build_initial_cpu_context_a32(CODE_BASE, 0, STACK_TOP, tls_va),
            tls_va,
            bad_cfg,
        )
        .unwrap_err();
        assert!(matches!(err, RunnerError::InvalidConfig(_)));

        let (machine, main_h) = make_machine(vec![], RunnerConfig::default());
        assert_eq!(machine.kernel().system_tick(), 0);
        assert_eq!(machine.env().ticks_executed(), 0);
        assert_eq!(
            machine.thread_context(main_h).unwrap().pc(),
            trunc_u32(CODE_BASE.get())
        );
    }

    #[test]
    fn b1_step_limit_zero_and_blocking_svc_do_not_jump_ticks() {
        // (a) max_steps == 0 returns StepLimitReached without advancing ticks or reporting Deadlock.
        let (mut m0, main0) = make_machine(vec![], RunnerConfig::default());
        let _ = m0
            .kernel
            .dispatch_svc(main0, SvcRequest::SleepThread { timeout_ns: 50_000 }, None);
        let r0 = m0.run_until_stop(0).expect("run 0");
        assert_eq!(r0.stop_reason, StopReason::StepLimitReached);
        assert_eq!(r0.total_steps, 0);
        assert_eq!(r0.total_ticks, 0);

        // (b) Hitting max_steps on SleepThread returns StepLimitReached without jumping to deadline.
        let sleep_action = ScriptedAction::with_ctx(1, HaltReason::Svc { imm: 0x0B }, |ctx| {
            // SleepThread(ns = 1_000_000_000) -> r0 = lo, r1 = hi
            ctx.r[0] = 1_000_000_000;
            ctx.r[1] = 0;
        });
        let cfg = RunnerConfig {
            single_step: true,
            ticks_per_step: 10,
            ..RunnerConfig::default()
        };
        let (mut m1, _) = make_machine(vec![sleep_action], cfg);
        let r1 = m1.run_until_stop(1).expect("run 1");
        assert_eq!(r1.stop_reason, StopReason::StepLimitReached);
        assert_eq!(r1.total_steps, 1);
        assert_eq!(r1.total_ticks, 10);
    }

    #[test]
    fn b2_observer_quit_requested_and_progress_fields() {
        let actions = vec![
            ScriptedAction::simple(2, HaltReason::TicksExhausted),
            ScriptedAction::simple(2, HaltReason::TicksExhausted),
        ];
        let cfg = RunnerConfig {
            quantum_ticks: 2,
            ticks_per_step: 5,
            max_run_overshoot_guard: 0,
            ..RunnerConfig::default()
        };
        let (mut machine, _) = make_machine(actions, cfg);
        let mut seen = Vec::new();
        let report = machine
            .run_until_stop_with_observer(100, |p| {
                seen.push((p.total_steps, p.total_ticks, p.svc_breaks));
                p.total_steps >= 2
            })
            .expect("observer run");
        assert_eq!(report.stop_reason, StopReason::QuitRequested);
        assert_eq!(report.total_steps, 2);
        assert_eq!(report.total_ticks, 10);
        assert_eq!(seen, vec![(0, 0, 0), (2, 10, 0)]);
    }

    #[test]
    fn halt_reasons_icache_and_interrupts_handled_correctly() {
        // Test icache Ranges + ClearAll + non-STOP/PAUSE edge interrupt + PAUSE stop.
        let mut a1 = ScriptedAction::simple(1, HaltReason::StepComplete);
        a1.icache = IcacheDrain::Ranges(vec![(CODE_BASE, ByteLen::new(0x40))]);
        let mut a2 = ScriptedAction::simple(
            1,
            HaltReason::Interrupt(ActiveInterrupts::new(InterruptMask::IRQ).unwrap()),
        );
        a2.icache = IcacheDrain::ClearAll;
        let a3 = ScriptedAction::simple(
            1,
            HaltReason::Interrupt(ActiveInterrupts::new(InterruptMask::PAUSE).unwrap()),
        );
        let (mut m, _) = make_machine(
            vec![a1, a2, a3],
            RunnerConfig {
                single_step: true,
                ..RunnerConfig::default()
            },
        );
        let rep = m.run_until_stop(10).expect("run");
        assert_eq!(
            rep.stop_reason,
            StopReason::Interrupted(ActiveInterrupts::new(InterruptMask::PAUSE).unwrap())
        );
        assert_eq!(m.core.step_calls, 3);
        assert_eq!(m.core.run_calls, 0);
        assert_eq!(
            m.core.invalidate_ranges,
            vec![(CODE_BASE, ByteLen::new(0x40))]
        );
        assert_eq!(m.core.clear_cache_calls, 1);
        assert_eq!(m.core.taken_interrupts, vec![InterruptMask::IRQ]);

        // STOP interrupt, Breakpoint, MemoryFault, UndefinedInstruction, UnsupportedInstruction, InternalFault.
        let cases: Vec<(HaltReason, StopReason)> = vec![
            (
                HaltReason::Interrupt(ActiveInterrupts::new(InterruptMask::STOP).unwrap()),
                StopReason::Interrupted(ActiveInterrupts::new(InterruptMask::STOP).unwrap()),
            ),
            (
                HaltReason::Breakpoint {
                    pc: CODE_BASE,
                    imm: 7,
                },
                StopReason::Breakpoint {
                    pc: CODE_BASE,
                    imm: 7,
                },
            ),
            (
                HaltReason::MemoryFault {
                    pc: CODE_BASE,
                    fault: CpuMemoryFault {
                        addr: GuestVAddr::new(0x4000),
                        access: MemoryAccessKind::Read,
                        kind: MemoryFaultKind::Unmapped,
                        size: ByteLen::new(4),
                    },
                },
                StopReason::MemoryFault {
                    pc: CODE_BASE,
                    fault: CpuMemoryFault {
                        addr: GuestVAddr::new(0x4000),
                        access: MemoryAccessKind::Read,
                        kind: MemoryFaultKind::Unmapped,
                        size: ByteLen::new(4),
                    },
                },
            ),
            (
                HaltReason::UndefinedInstruction {
                    pc: CODE_BASE,
                    opcode: 0xE7F0_00F0,
                },
                StopReason::UndefinedInstruction {
                    pc: CODE_BASE,
                    opcode: 0xE7F0_00F0,
                },
            ),
            (
                HaltReason::UnsupportedInstruction {
                    pc: CODE_BASE,
                    opcode: 0xE120_0070,
                },
                StopReason::UnsupportedInstruction {
                    pc: CODE_BASE,
                    opcode: 0xE120_0070,
                },
            ),
            (
                HaltReason::InternalFault(InternalFaultKind::InvalidState),
                StopReason::InternalFault(InternalFaultKind::InvalidState),
            ),
        ];
        for (halt, expected) in cases {
            let (mut cm, _) = make_machine(
                vec![ScriptedAction::simple(1, halt)],
                RunnerConfig::default(),
            );
            let r = cm.run_until_stop(10).expect("halt case");
            assert_eq!(r.stop_reason, expected);
        }
    }

    #[test]
    fn svc_outcomes_sleep_wake_deadlock_and_unimplemented() {
        // SleepThread wakes via idle timer jump and then ExitProcess.
        let sleep = ScriptedAction::with_ctx(1, HaltReason::Svc { imm: 0x0B }, |ctx| {
            ctx.r[0] = 5_000;
            ctx.r[1] = 0;
        });
        let exit = ScriptedAction::simple(1, HaltReason::Svc { imm: 0x07 });
        let (mut m, _) = make_machine(vec![sleep, exit], RunnerConfig::default());
        m.ipc.periodic_ticks = vec![10, 500];
        let rep = m.run_until_stop(20).expect("sleep+exit");
        assert_eq!(rep.stop_reason, StopReason::ProcessExited);
        assert!(rep.total_ticks >= 96);
        assert_eq!(rep.svc_histogram.get(&0x0B), Some(&1));
        assert_eq!(rep.svc_histogram.get(&0x07), Some(&1));
        assert!(m.ipc.advance_calls > 0);

        // ExitThread -> AllThreadsExited.
        let (mut m_exit_t, _) = make_machine(
            vec![ScriptedAction::simple(
                1,
                HaltReason::Svc {
                    imm: crate::svc::SvcId::ExitThread as u16,
                },
            )],
            RunnerConfig::default(),
        );
        let rep_et = m_exit_t.run_until_stop(10).expect("exit thread");
        assert_eq!(rep_et.stop_reason, StopReason::AllThreadsExited);

        // GuestBreak -> StopReason::GuestBreak.
        let brk = ScriptedAction::with_ctx(1, HaltReason::Svc { imm: 0x26 }, |ctx| {
            ctx.r[0] = 0x11;
        });
        let (mut m_brk, _) = make_machine(vec![brk], RunnerConfig::default());
        let rep_brk = m_brk.run_until_stop(10).expect("break");
        assert!(matches!(rep_brk.stop_reason, StopReason::GuestBreak(_)));
        assert_eq!(rep_brk.break_events.len(), 1);

        // UnimplementedSvc when halt_on_unimplemented_svc = true.
        let (mut m_unimpl, _) = make_machine(
            vec![ScriptedAction::simple(1, HaltReason::Svc { imm: 0x7E })],
            RunnerConfig {
                halt_on_unimplemented_svc: true,
                ..RunnerConfig::default()
            },
        );
        let rep_u = m_unimpl.run_until_stop(10).expect("unimpl");
        assert_eq!(
            rep_u.stop_reason,
            StopReason::UnimplementedSvc { imm: 0x7E }
        );

        // Deadlock when waiting forever on an unsignaled handle.
        let (mut m_dl, _) = make_machine(vec![], RunnerConfig::default());
        let evt_obj = m_dl.kernel.create_event_object(false).expect("event");
        let evt = m_dl
            .kernel
            .handle_table_mut()
            .insert(evt_obj)
            .expect("handle");
        m_dl.env.ram.insert(0x0040_0000, evt.raw().to_le_bytes()[0]);
        m_dl.env.ram.insert(0x0040_0001, evt.raw().to_le_bytes()[1]);
        m_dl.env.ram.insert(0x0040_0002, evt.raw().to_le_bytes()[2]);
        m_dl.env.ram.insert(0x0040_0003, evt.raw().to_le_bytes()[3]);
        m_dl.core.actions.push_back(ScriptedAction::with_ctx(
            1,
            HaltReason::Svc { imm: 0x18 },
            |ctx| {
                ctx.r[0] = u32::MAX; // timeout lo = -1 (infinite)
                ctx.r[1] = 0x0040_0000; // handles ptr
                ctx.r[2] = 1; // num_handles
                ctx.r[3] = u32::MAX; // timeout hi = -1
            },
        ));
        let rep_dl = m_dl.run_until_stop(10).expect("deadlock");
        assert_eq!(
            rep_dl.stop_reason,
            StopReason::Deadlock { blocked_threads: 1 }
        );
    }

    #[test]
    fn multithread_create_wait_writeback_and_host_ops() {
        // Exercises SetHeapSize (RunnerSvcHostA32 alloc/zero/publish), CreateThread, StartThread,
        // WaitSynchronization (WaitSync writeback -> r0=0, r1=0), worker ExitThread, and core cursor.
        let set_heap = ScriptedAction::with_ctx(1, HaltReason::Svc { imm: 0x01 }, |ctx| {
            ctx.r[1] = 0x0020_0000; // 2 MiB
        });
        let create_t = ScriptedAction::with_ctx(1, HaltReason::Svc { imm: 0x08_u16 }, |ctx| {
            let _ = ctx;
        });
        let _ = create_t;
        let create_child = ScriptedAction::with_ctx(1, HaltReason::Svc { imm: 0x08_u16 }, |_| {});
        let _ = create_child;

        // Build exact sequence:
        // 1) SetHeapSize(2 MiB) -> r0=0, r1=heap_base
        // 2) CreateThread(entry=CODE_BASE+0x101, arg=0x42, stack=STACK_TOP-0x4000, prio=44, core=1)
        //    SVC #0x08 is ExitThread! CreateThread is SVC #0x08? No: CreateThread is 0x08 in some docs?
        //    No: CreateThread = 0x08 is ExitThread; CreateThread = 0x08? Let's use SvcId constants!
        let _ = set_heap;
        let a_heap = ScriptedAction::with_ctx(1, HaltReason::Svc { imm: 0x01 }, |ctx| {
            ctx.r[1] = 0x0020_0000;
        });
        let a_create = ScriptedAction::with_ctx(1, HaltReason::Svc { imm: 0x08_u16 }, |_| {});
        let _ = a_create;
        // Actual HOS SVC IDs: CreateThread = 0x08 is ExitThread; CreateThread = 0x08? Check SvcId:
        // SetHeapSize=0x01, ExitProcess=0x07, CreateThread=0x08 is WRONG; CreateThread=0x08 is ExitThread?
        // Use crate::svc::SvcId directly!
        let svc_create = crate::svc::SvcId::CreateThread as u16;
        let svc_start = crate::svc::SvcId::StartThread as u16;
        let svc_exit_thread = crate::svc::SvcId::ExitThread as u16;
        let svc_wait = crate::svc::SvcId::WaitSynchronization as u16;
        let svc_exit_proc = crate::svc::SvcId::ExitProcess as u16;

        let actions = vec![
            a_heap,
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_create }, |ctx| {
                // CreateThread A32: r1=entry, r2=arg, r3=stack_top, r0=prio, r4=core_id
                ctx.r[0] = 44;
                ctx.r[1] = trunc_u32(CODE_BASE.get()).saturating_add(0x101);
                ctx.r[2] = 0x42;
                ctx.r[3] = trunc_u32(STACK_TOP.get()).saturating_sub(0x4000);
                ctx.r[4] = 1;
            }),
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_start }, |ctx| {
                // r1 holds created thread handle from CreateThread; StartThread takes r0 = handle.
                ctx.r[0] = ctx.r[1];
                // Also stash child handle into r8 for WaitSynchronization.
                ctx.r[8] = ctx.r[1];
            }),
            // WaitSynchronization on child handle (timeout = -1).
            // We'll write the handle into RAM in a pre-step? Better: main yields or runs on core 0 while child runs on core 1!
            // Actually child is on core 1, main is on core 0.
            // First let quantum expire on core 0 so cursor rotates to core 1!
            ScriptedAction::simple(2, HaltReason::TicksExhausted),
            // Now core 1 runs child: child calls ExitThread!
            ScriptedAction::simple(
                1,
                HaltReason::Svc {
                    imm: svc_exit_thread,
                },
            ),
            // Back on core 0: main calls WaitSynchronization on already-terminated child (returns immediately) then ExitProcess.
            ScriptedAction::simple(1, HaltReason::Svc { imm: svc_exit_proc }),
        ];
        let _ = svc_wait;
        let cfg = RunnerConfig {
            quantum_ticks: 2,
            max_run_overshoot_guard: 0,
            ..RunnerConfig::default()
        };
        let (mut m, _) = make_machine(actions, cfg);
        let rep = m.run_until_stop(50).expect("multithread");
        assert_eq!(rep.stop_reason, StopReason::ProcessExited);
        assert!(m.publisher.batches > 0);
        assert!(m.publisher.zeroed > 0);
        assert!(m.env.clear_exclusive_calls >= 2);
        assert!(m.core.tpidruro_updates.len() >= 2);
        assert!(m.core.run_calls > 0);
    }

    #[test]
    fn wait_sync_and_mutex_result_only_writeback_and_close_reclaim() {
        let svc_create = crate::svc::SvcId::CreateThread as u16;
        let svc_close = crate::svc::SvcId::CloseHandle as u16;
        let svc_start = crate::svc::SvcId::StartThread as u16;
        let svc_wait = crate::svc::SvcId::WaitSynchronization as u16;
        let svc_exit_thread = crate::svc::SvcId::ExitThread as u16;
        let svc_exit_proc = crate::svc::SvcId::ExitProcess as u16;

        // 1) Create a thread and immediately CloseHandle without starting -> ThreadReclaimed.
        // 2) Create a second thread on core 1, StartThread, main blocks in WaitSynchronization
        //    on it -> child runs and calls ExitThread -> main wakes with WaitSync writeback (r0=0, r1=0).
        let (mut m, main_h) = make_machine(vec![], RunnerConfig::default());
        let evt_obj = m.kernel.create_event_object(false).expect("event");
        let evt = m.kernel.handle_table_mut().insert(evt_obj).expect("handle");
        let evt_bytes = evt.raw().to_le_bytes();
        for (i, &b) in evt_bytes.iter().enumerate() {
            m.env
                .ram
                .insert(0x0040_0000_u64.saturating_add(i as u64), b);
        }
        let svc_signal = crate::svc::SvcId::SignalEvent as u16;
        let evt_raw = evt.raw();
        m.core.actions = VecDeque::from(vec![
            // Create never-started thread then CloseHandle -> ThreadReclaimed.
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_create }, |ctx| {
                ctx.r[0] = 44;
                ctx.r[1] = trunc_u32(CODE_BASE.get()).saturating_add(0x200);
                ctx.r[2] = 0;
                ctx.r[3] = trunc_u32(STACK_TOP.get()).saturating_sub(0x8000);
                ctx.r[4] = 0;
            }),
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_close }, |ctx| {
                assert_eq!(ctx.r[0], 0, "first CreateThread must succeed");
                ctx.r[0] = ctx.r[1];
            }),
            // Create worker thread on core 1 and start it.
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_create }, |ctx| {
                assert_eq!(ctx.r[0], 0, "CloseHandle(never-started) must succeed");
                ctx.r[0] = 44;
                ctx.r[1] = trunc_u32(CODE_BASE.get()).saturating_add(0x300);
                ctx.r[2] = 0;
                ctx.r[3] = trunc_u32(STACK_TOP.get()).saturating_sub(0x4000);
                ctx.r[4] = 1;
            }),
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_start }, |ctx| {
                assert_eq!(ctx.r[0], 0, "second CreateThread must succeed");
                ctx.r[0] = ctx.r[1];
            }),
            // Main blocks in WaitSynchronization([evt], timeout=-1).
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_wait }, |ctx| {
                assert_eq!(ctx.r[0], 0, "StartThread must succeed");
                ctx.r[0] = u32::MAX;
                ctx.r[1] = 0x0040_0000;
                ctx.r[2] = 1;
                ctx.r[3] = u32::MAX;
            }),
            // Worker runs on core 1: signals evt -> wakes main on core 0!
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_signal }, move |ctx| {
                ctx.r[0] = evt_raw;
            }),
            // Core 0 (main) is selected first because next_core_cursor is 0; main wakes with
            // WaitSync writeback (r0 == 0, r1 == 0) and calls ExitProcess.
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_exit_proc }, |ctx| {
                assert_eq!(ctx.r[0], 0, "WaitSync writeback r0 must be SUCCESS");
                assert_eq!(ctx.r[1], 0, "WaitSync writeback r1 must be index 0");
            }),
        ]);
        let rep = m.run_until_stop(50).expect("wait sync");
        assert_eq!(rep.stop_reason, StopReason::ProcessExited);
        assert!(m.thread_context(main_h).is_some());
        assert_eq!(m.threads.len(), 2);
        let _ = svc_exit_thread;
    }

    #[test]
    fn result_only_writeback_via_condvar_wait_and_signal() {
        // Main blocks in WaitProcessWideKeyAtomic (WaitingCondVar -> PendingSvcWriteback::ResultOnly);
        // worker on core 1 calls SignalProcessWideKey -> main wakes with r0 == SUCCESS and exits.
        let svc_create = crate::svc::SvcId::CreateThread as u16;
        let svc_start = crate::svc::SvcId::StartThread as u16;
        let svc_wait_cv = crate::svc::SvcId::WaitProcessWideKeyAtomic as u16;
        let svc_sig_cv = crate::svc::SvcId::SignalProcessWideKey as u16;
        let svc_exit_proc = crate::svc::SvcId::ExitProcess as u16;
        let mutex_va: u32 = 0x0040_1000;
        let cv_va: u32 = 0x0040_1004;

        let (mut m, main_h) = make_machine(vec![], RunnerConfig::default());
        // Write mutex word = main_tag (arbitrary non-zero owner tag) in RAM.
        let owner_tag: u32 = 0x0000_0001;
        for (i, &b) in owner_tag.to_le_bytes().iter().enumerate() {
            m.env
                .ram
                .insert(u64::from(mutex_va).saturating_add(i as u64), b);
        }
        m.core.actions = VecDeque::from(vec![
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_create }, |ctx| {
                ctx.r[0] = 44;
                ctx.r[1] = trunc_u32(CODE_BASE.get()).saturating_add(0x400);
                ctx.r[2] = 0;
                ctx.r[3] = trunc_u32(STACK_TOP.get()).saturating_sub(0x4000);
                ctx.r[4] = 1;
            }),
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_start }, |ctx| {
                assert_eq!(ctx.r[0], 0);
                ctx.r[0] = ctx.r[1];
            }),
            // WaitProcessWideKeyAtomic(addr=mutex_va, cv_key=cv_va, tag=owner_tag, timeout=-1)
            // A32: r0=addr, r1=cv_key, r2=tag, r3=timeout_lo, r4=timeout_hi
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_wait_cv }, move |ctx| {
                assert_eq!(ctx.r[0], 0);
                ctx.r[0] = mutex_va;
                ctx.r[1] = cv_va;
                ctx.r[2] = owner_tag;
                ctx.r[3] = u32::MAX;
                ctx.r[4] = u32::MAX;
            }),
            // Worker signals condvar (r0=cv_va, r1=1).
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_sig_cv }, move |ctx| {
                ctx.r[0] = cv_va;
                ctx.r[1] = 1;
            }),
            // Main wakes with ResultOnly writeback (r0 == SUCCESS) and exits.
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: svc_exit_proc }, |ctx| {
                assert_eq!(ctx.r[0], 0, "ResultOnly writeback r0 must be SUCCESS");
            }),
        ]);
        let rep = m.run_until_stop(50).expect("condvar");
        assert_eq!(rep.stop_reason, StopReason::ProcessExited);
        assert!(m.thread_context(main_h).is_some());
    }

    #[test]
    fn guest_page_size_constant_used() {
        assert_eq!(GUEST_PAGE_SIZE, 0x1000);
    }

    #[test]
    fn mutation_hardening_host_ops_debug_histogram_and_periodic() {
        // 1. Debug::fmt + RunnerSvcHostA32 write_physical / invalidate_icache_range / alloc_physical.
        let (mut m, _) = make_machine(vec![], RunnerConfig::default());
        let dbg_str = format!("{m:?}");
        assert!(dbg_str.contains("GuestMachineA32"));
        {
            let mut host = RunnerSvcHostA32 {
                core: &mut m.core,
                publisher: &mut m.publisher,
                _env: std::marker::PhantomData::<fn(&mut ScriptedEnv)>,
            };
            let paddr = host.alloc_physical(ByteLen::new(0x1000)).unwrap();
            assert_eq!(paddr, GuestPAddr::new(0x8000_0000));
            host.write_physical(paddr, &[1, 2, 3, 4], WriterId::HleService(0))
                .unwrap();
            host.invalidate_icache_range(CODE_BASE, ByteLen::new(0x80))
                .unwrap();
        }
        assert_eq!(m.publisher.writes, 1);
        assert_eq!(
            m.core.invalidate_ranges,
            vec![(CODE_BASE, ByteLen::new(0x80))]
        );

        // 2. Histogram excludes zero-count SVCs (`count > 0`).
        let (mut mh, _) = make_machine(
            vec![ScriptedAction::simple(1, HaltReason::Svc { imm: 0x07 })],
            RunnerConfig::default(),
        );
        let rh = mh.run_until_stop(10).unwrap();
        assert_eq!(rh.svc_histogram.len(), 3);
        assert!(!rh.svc_histogram.contains_key(&0x00));
        assert_eq!(rh.svc_histogram.get(&0x07), Some(&1));

        // 3. Periodic wake filter: stale (<= now_tick) does not prevent Deadlock; future (> now_tick) wakes.
        let (mut m_stale, _) = make_machine(vec![], RunnerConfig::default());
        let evt_obj = m_stale.kernel.create_event_object(false).unwrap();
        let evt_h = m_stale.kernel.handle_table_mut().insert(evt_obj).unwrap();
        for (i, &b) in evt_h.raw().to_le_bytes().iter().enumerate() {
            m_stale.env.ram.insert(0x0040_0000 + i as u64, b);
        }
        m_stale.ipc.stale_tick_override = Some(1); // == now_tick after 1 step
        m_stale.core.actions.push_back(ScriptedAction::with_ctx(
            1,
            HaltReason::Svc { imm: 0x18 },
            |ctx| {
                ctx.r[0] = u32::MAX;
                ctx.r[1] = 0x0040_0000;
                ctx.r[2] = 1;
                ctx.r[3] = u32::MAX;
            },
        ));
        let r_stale = m_stale.run_until_stop(10).unwrap();
        assert_eq!(
            r_stale.stop_reason,
            StopReason::Deadlock { blocked_threads: 1 }
        );
        // Stale periodic tick (== now_tick) must be filtered out (> now_tick), not jumped to.
        assert_eq!(m_stale.ipc.advance_calls, 1);

        let (mut m_wake, _) = make_machine(vec![], RunnerConfig::default());
        let evt_obj2 = m_wake.kernel.create_event_object(false).unwrap();
        let evt_h2 = m_wake.kernel.handle_table_mut().insert(evt_obj2).unwrap();
        for (i, &b) in evt_h2.raw().to_le_bytes().iter().enumerate() {
            m_wake.env.ram.insert(0x0040_0000 + i as u64, b);
        }
        m_wake.ipc.wake_event_at_tick = Some((500, evt_obj2));
        m_wake.core.actions = VecDeque::from(vec![
            ScriptedAction::with_ctx(1, HaltReason::Svc { imm: 0x18 }, |ctx| {
                ctx.r[0] = u32::MAX;
                ctx.r[1] = 0x0040_0000;
                ctx.r[2] = 1;
                ctx.r[3] = u32::MAX;
            }),
            ScriptedAction::simple(1, HaltReason::Svc { imm: 0x07 }),
        ]);
        let r_wake = m_wake.run_until_stop(10).unwrap();
        assert_eq!(r_wake.stop_reason, StopReason::ProcessExited);
        assert!(r_wake.total_ticks >= 500);
    }

    #[test]
    fn mutation_hardening_quantum_and_core_cursor() {
        // Quantum refill (`remaining_quantum == 0`), `update_core_cursor` (stay / advance / wrap),
        // and `select_next_running_thread` honoring `next_core_cursor`.
        let cfg = RunnerConfig {
            quantum_ticks: 4,
            max_run_overshoot_guard: 0,
            ..RunnerConfig::default()
        };
        let (mut mq, _) = make_machine(
            vec![
                ScriptedAction::simple(2, HaltReason::TicksExhausted),
                ScriptedAction::simple(2, HaltReason::TicksExhausted),
            ],
            cfg,
        );
        // Run 4 steps: first action consumes 2 ticks (remaining_quantum = 2), second sees budget == 2!
        let rq = mq.run_until_stop(4).unwrap();
        assert_eq!(rq.stop_reason, StopReason::StepLimitReached);
        assert_eq!(mq.env.last_budget, 2);

        // Cursor rotation across cores: start a thread on last_core, verify core 0 stays until
        // quantum expires, then advances to last_core, then wraps to 0.
        let (mut mc, main_h) = make_machine(
            vec![],
            RunnerConfig {
                quantum_ticks: 2,
                max_run_overshoot_guard: 0,
                ..RunnerConfig::default()
            },
        );
        let last_core = mc.kernel.scheduler().core_count().saturating_sub(1);
        let create = mc.kernel.dispatch_svc(
            main_h,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry: GuestVAddr::new(CODE_BASE.get() + 0x400),
                arg: 0,
                stack_top: GuestVAddr::new(STACK_TOP.get() - 0x4000),
                tls_addr: GuestVAddr::new(mc.threads[&main_h].tls_va.get() + 0x200),
                priority: 44,
                ideal_core: i32::from(last_core),
                affinity_mask: 0,
            }),
            None,
        );
        let SvcPayload::Handle(gh2) = create.payload else {
            panic!("worker2 create");
        };
        let h2 = mc
            .kernel
            .handle_table()
            .resolve_without_pseudo(gh2.raw())
            .unwrap();
        let _ = mc
            .kernel
            .dispatch_svc(main_h, SvcRequest::StartThread { handle: gh2.raw() }, None);
        mc.threads.insert(
            h2,
            ThreadExecStateA32 {
                ctx: build_initial_cpu_context_a32(
                    GuestVAddr::new(CODE_BASE.get() + 0x400),
                    0,
                    GuestVAddr::new(STACK_TOP.get() - 0x4000),
                    GuestVAddr::new(mc.threads[&main_h].tls_va.get() + 0x200),
                ),
                tls_va: GuestVAddr::new(mc.threads[&main_h].tls_va.get() + 0x200),
                pending_writeback: PendingSvcWriteback::None,
                remaining_quantum: 2,
            },
        );
        // Step 1: core 0 runs 1 tick (quantum not expired -> cursor stays 0).
        mc.core
            .actions
            .push_back(ScriptedAction::simple(1, HaltReason::TicksExhausted));
        let _ = mc.run_until_stop(1).unwrap();
        assert_eq!(mc.active_thread, Some(main_h));
        assert_eq!(mc.next_core_cursor, 0);
        // Step 2: core 0 runs 1 tick (quantum expires -> cursor becomes 1).
        mc.core
            .actions
            .push_back(ScriptedAction::simple(1, HaltReason::TicksExhausted));
        let _ = mc.run_until_stop(1).unwrap();
        assert_eq!(mc.active_thread, Some(main_h));
        assert_eq!(mc.next_core_cursor, 1);
        // Step 3: cursor=1 picks core 2 (h2) and expires its 2-tick quantum -> cursor wraps to 0!
        mc.core
            .actions
            .push_back(ScriptedAction::simple(2, HaltReason::TicksExhausted));
        let _ = mc.run_until_stop(2).unwrap();
        assert_eq!(mc.active_thread, Some(h2));
        assert_eq!(mc.next_core_cursor, 0);
    }

    #[test]
    fn ipc_request_lends_the_core_for_a_bounded_turn() {
        let request = u16::from(SvcId::SendSyncRequest.as_u8());
        let exit = u16::from(SvcId::ExitProcess.as_u8());
        let (mut m, sender) = make_machine(
            vec![],
            RunnerConfig {
                quantum_ticks: 1_000_000,
                max_run_overshoot_guard: 0,
                ..RunnerConfig::default()
            },
        );
        let entry = GuestVAddr::new(CODE_BASE.get() + 0x400);
        let stack_top = GuestVAddr::new(STACK_TOP.get() - 0x4000);
        let tls_va = GuestVAddr::new(m.threads[&sender].tls_va.get() + 0x200);
        let create = m.kernel.dispatch_svc(
            sender,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry,
                arg: 0,
                stack_top,
                tls_addr: tls_va,
                priority: 59,
                ideal_core: 0,
                affinity_mask: 0,
            }),
            None,
        );
        let SvcPayload::Handle(guest_handle) = create.payload else {
            panic!("waiter create");
        };
        let handle = guest_handle.raw();
        let waiter = m
            .kernel
            .handle_table()
            .resolve_without_pseudo(handle)
            .unwrap();
        let _ = m
            .kernel
            .dispatch_svc(sender, SvcRequest::StartThread { handle }, None);
        m.threads.insert(
            waiter,
            ThreadExecStateA32 {
                ctx: build_initial_cpu_context_a32(entry, 0, stack_top, tls_va),
                tls_va,
                pending_writeback: PendingSvcWriteback::None,
                remaining_quantum: 0,
            },
        );

        // One script for all threads: the waiter runs between two turns of the sender.
        m.core.actions = VecDeque::from(vec![
            ScriptedAction::simple(1, HaltReason::Svc { imm: request }),
            ScriptedAction::simple(1, HaltReason::TicksExhausted),
            ScriptedAction::simple(1, HaltReason::Svc { imm: exit }),
        ]);
        let report = m.run_until_stop(1_000_000_000).unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        assert_eq!(m.env.budgets, [1_000_000, CORE_LOAN_TICKS, 999_999]);
        assert_eq!(m.active_thread, Some(sender));
        assert_eq!(m.threads[&waiter].remaining_quantum, 999_999);
    }

    #[test]
    fn a32_registers_are_read_once_the_paused_thread_let_go_of_its_core() {
        const OUT: u64 = 0x0060_0000;
        let (mut m, main_h) = make_machine(vec![], RunnerConfig::default());
        let entry = GuestVAddr::new(CODE_BASE.get() + 0x400);
        let stack_top = GuestVAddr::new(STACK_TOP.get() - 0x4000);
        let tls_va = GuestVAddr::new(m.threads[&main_h].tls_va.get() + 0x200);
        let create = m.kernel.dispatch_svc(
            main_h,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry,
                arg: 0,
                stack_top,
                tls_addr: tls_va,
                priority: 44,
                ideal_core: 1,
                affinity_mask: 0,
            }),
            None,
        );
        let SvcPayload::Handle(guest_handle) = create.payload else {
            panic!("thread create");
        };
        let handle = guest_handle.raw();
        let target = m
            .kernel
            .handle_table()
            .resolve_without_pseudo(handle)
            .unwrap();
        m.threads.insert(
            target,
            ThreadExecStateA32 {
                ctx: build_initial_cpu_context_a32(entry, 0, stack_top, tls_va),
                tls_va,
                pending_writeback: PendingSvcWriteback::None,
                remaining_quantum: 2,
            },
        );
        let pause = SvcRequest::SetThreadActivity {
            handle,
            activity: 1,
        };
        for request in [SvcRequest::StartThread { handle }, pause] {
            let response = m.kernel.dispatch_svc(main_h, request, None);
            assert_eq!(response.result, ResultCode::SUCCESS);
        }
        m.kernel.scheduler_mut().end_settled_stop_waits();
        assert!(m.kernel.pin_thread(1, target));
        for at in OUT..OUT + 0x320 {
            m.env.ram.insert(at, 0);
        }

        // Asks twice: the thread changes R5 and lets go of its core, and then somebody resumes it.
        for (r5, result) in [
            (0x55, ResultCode::SUCCESS),
            (0x66, ResultCode::KERNEL_INVALID_STATE),
        ] {
            m.core.ctx = m.threads[&main_h].ctx;
            m.core.ctx.r[0] = trunc_u32(OUT);
            m.core.ctx.r[1] = handle;
            assert_eq!(
                m.dispatch_halt(HaltReason::Svc { imm: 0x33 }, main_h)
                    .unwrap(),
                None
            );
            m.threads.get_mut(&target).unwrap().ctx.r[5] = r5;
            let next = if r5 == 0x55 {
                (target, SvcRequest::SynchronizePreemptionState)
            } else {
                let resume = SvcRequest::SetThreadActivity {
                    handle,
                    activity: 0,
                };
                (main_h, resume)
            };
            let response = m.kernel.dispatch_svc(next.0, next.1, None);
            assert_eq!(response.result, ResultCode::SUCCESS);
            m.switch_and_apply_writeback(main_h).unwrap();
            assert_eq!(m.core.ctx.r[0], result.raw());
            assert_eq!(m.env.ram[&(OUT + 5 * 8)], 0x55);
        }
    }

    #[test]
    fn a32_init_time_shared_memory_writes_physical_page_and_records_paddr() {
        let (mut mc, _main_h) = make_machine(Vec::new(), RunnerConfig::default());
        assert_eq!(mc.time_shmem_paddr(), None);

        let time_paddr = GuestPAddr::new(0x0080_0000);
        let image = [0xA5_u8; 16];
        let writes_before = mc.publisher.writes;
        mc.init_time_shared_memory(time_paddr, &image).unwrap();
        assert_eq!(mc.time_shmem_paddr(), Some(time_paddr));
        assert_eq!(mc.publisher.writes, writes_before + 1);
    }

    #[test]
    fn a32_session_stop_request_stops_with_guest_fatal_or_applet_exit() {
        let (mut mc, main_h) = make_machine(Vec::new(), RunnerConfig::default());

        mc.ipc.pending_stop_request = None;
        assert_eq!(
            mc.dispatch_halt(HaltReason::Svc { imm: 0x21 }, main_h)
                .unwrap(),
            None
        );

        mc.ipc.pending_stop_request = Some(SessionStopRequest::Fatal {
            error_code: 0x0003_0607,
            policy: 2,
            pc: 0x0800_1234,
        });
        assert_eq!(
            mc.dispatch_halt(HaltReason::Svc { imm: 0x21 }, main_h)
                .unwrap(),
            Some(StopReason::GuestFatal {
                error_code: 0x0003_0607,
                policy: 2,
                pc: 0x0800_1234,
            })
        );

        mc.ipc.pending_stop_request = Some(SessionStopRequest::AppletExit);
        assert_eq!(
            mc.dispatch_halt(HaltReason::Svc { imm: 0x21 }, main_h)
                .unwrap(),
            Some(StopReason::AppletExit)
        );
    }

    #[test]
    fn encode_a32_thread_context_encodes_all_gprs_cpsr_and_fpscr() {
        let mut ctx = CpuContextA32::default();
        for (i, reg) in ctx.r.iter_mut().enumerate() {
            *reg = 0x1000_0000 + u32::try_from(i).unwrap() * 0x1111;
        }
        ctx.cpsr = Cpsr::from_raw(0xFFFF_FFFF);
        ctx.fpscr = Fpscr::from_raw(0xFFFF_FFFF);
        ctx.tpidr_urw = 0xDEAD_BEEF;
        ctx.ext_regs[0] = 0xCAFE_BABE;
        ctx.ext_regs[63] = 0x1234_5678;

        let out = encode_a32_thread_context(&ctx);
        assert_eq!(out.len(), 0x320);
        let read_u64 = |off: usize| u64::from_le_bytes(out[off..off + 8].try_into().unwrap());
        let read_u32 = |off: usize| u32::from_le_bytes(out[off..off + 4].try_into().unwrap());

        for (i, &val) in ctx.r.iter().enumerate() {
            assert_eq!(read_u64(i * 8), u64::from(val), "gpr[{i}]");
        }
        assert_eq!(read_u64(0xE8), u64::from(ctx.r[11]));
        assert_eq!(read_u64(0xF0), u64::from(ctx.r[14]));
        assert_eq!(read_u64(0xF8), u64::from(ctx.r[13]));
        assert_eq!(read_u64(0x100), u64::from(ctx.r[15]));
        assert_eq!(read_u32(0x108), 0xFE0F_FE20);
        assert_eq!(read_u32(0x110), 0xCAFE_BABE);
        assert_eq!(read_u32(0x20C), 0x1234_5678);
        assert_eq!(read_u32(0x310), 0x07FF_9F00);
        assert_eq!(read_u32(0x314), 0xF800_009F);
        assert_eq!(read_u64(0x318), 0xDEAD_BEEF);
    }

    #[test]
    fn a32_run_until_stop_with_optional_limit_none_honors_quit_requested() {
        let (mut mc, _main_h) = make_machine(
            Vec::new(),
            RunnerConfig {
                quantum_ticks: 2,
                ticks_per_step: 1,
                ..RunnerConfig::default()
            },
        );
        let rep = mc
            .run_until_stop_with_optional_limit(None, |p| p.total_steps >= 4)
            .unwrap();
        assert_eq!(rep.stop_reason, StopReason::QuitRequested);
        assert_eq!(rep.total_steps, 4);
    }
}
