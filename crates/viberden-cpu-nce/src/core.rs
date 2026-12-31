//! [`NceA64`]: a guest core that is a host core.

use std::fmt;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use viberden_cpu_interp::InterpA64;
use viberden_host_mem::{FastmemArena, OsVmError};
use viberden_types::cpu::{
    CpuContext, CpuControlError, CpuCore, CpuEnv, CpuInterruptController, CpuInterruptHandle,
    CpuMemoryFault, CpuStateError, HaltReason, InternalFaultKind, InterruptControlError,
    InterruptMask, InterruptWake,
};
use viberden_types::{ByteLen, GuestVAddr};

use crate::host_thread::HostThread;
use crate::patch::{self, Exclusive};
use crate::sys::{self, Stop};

/// Bytes of code that the core prepares at once. Every piece is a mapping of its own, and Linux
/// allows a process some 65 thousand.
const CODE_PIECE: u64 = 64 * 1024;

/// After so many stops at one exclusive access in a row the interpreter runs it.
const EXCLUSIVE_TRIES: u32 = 16;

/// The thread that a core runs the guest on, zero while the guest does not run.
#[derive(Debug, Default)]
struct RunningOn(AtomicI32);

impl InterruptWake for RunningOn {
    fn wake_core(&self, _mask: InterruptMask) {
        // Pairs with the store in `NceA64::run`: either the core sees the request before it goes
        // in, or this sees the core.
        let thread = self.0.load(Ordering::SeqCst);
        if thread != 0 {
            sys::call_out(thread);
        }
    }
}

/// What stopped a core, by how often. Written by the core alone.
#[derive(Debug, Default)]
pub struct NceCounters {
    /// Times the guest went in.
    entries: AtomicU64,
    /// Pieces of code prepared.
    code_pieces: AtomicU64,
    /// Calls and system registers.
    traps: AtomicU64,
    /// Accesses to memory that the host had closed.
    accesses: AtomicU64,
    /// Exclusive accesses among them.
    exclusives: AtomicU64,
    /// Calls from other threads.
    calls: AtomicU64,
    /// The thread that ran the core first.
    host_thread: OnceLock<HostThread>,
}

/// The [`NceCounters`] of a core at one moment, or of several together.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NceStats {
    pub entries: u64,
    pub code_pieces: u64,
    pub traps: u64,
    pub accesses: u64,
    pub exclusives: u64,
    pub calls: u64,
}

impl NceCounters {
    /// How the host treats the thread of this core, `None` as long as it has not run.
    #[must_use]
    pub fn host_thread(&self) -> Option<HostThread> {
        self.host_thread.get().copied()
    }

    #[must_use]
    pub fn stats(&self) -> NceStats {
        // Each is right by itself; together they may be from different moments.
        let read = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        NceStats {
            entries: read(&self.entries),
            code_pieces: read(&self.code_pieces),
            traps: read(&self.traps),
            accesses: read(&self.accesses),
            exclusives: read(&self.exclusives),
            calls: read(&self.calls),
        }
    }
}

impl std::iter::Sum for NceStats {
    fn sum<I: Iterator<Item = Self>>(all: I) -> Self {
        all.fold(Self::default(), |a, b| Self {
            entries: a.entries.saturating_add(b.entries),
            code_pieces: a.code_pieces.saturating_add(b.code_pieces),
            traps: a.traps.saturating_add(b.traps),
            accesses: a.accesses.saturating_add(b.accesses),
            exclusives: a.exclusives.saturating_add(b.exclusives),
            calls: a.calls.saturating_add(b.calls),
        })
    }
}

fn count(counter: &AtomicU64) {
    let _ = counter.fetch_add(1, Ordering::Relaxed);
}

/// Runs the guest on the host core that calls [`CpuCore::run`], and one instruction at a time in the
/// interpreter where the host cannot go on.
pub struct NceA64<E: CpuEnv> {
    ctx: CpuContext,
    interp: InterpA64,
    arena: Arc<FastmemArena>,
    interrupts: CpuInterruptController,
    running_on: Arc<RunningOn>,
    poisoned: Option<InternalFaultKind>,
    /// Address of the last exclusive access that stopped the guest, and how often it did in a row.
    stuck_exclusive: (GuestVAddr, u32),
    counters: Arc<NceCounters>,
    _env: PhantomData<fn(&mut E)>,
}

impl<E: CpuEnv> fmt::Debug for NceA64<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NceA64")
            .field("pc", &self.ctx.pc)
            .field("poisoned", &self.poisoned)
            .field("stats", &self.counters.stats())
            .finish_non_exhaustive()
    }
}

impl<E: CpuEnv> NceA64<E> {
    /// A core for the guest whose memory is mapped in `arena`, which has to come from
    /// [`viberden_host_mem::DeviceMemory::new_shared_for_native_code`].
    #[must_use]
    pub fn new(arena: Arc<FastmemArena>) -> Self {
        let running_on = Arc::new(RunningOn::default());
        let wake: Arc<dyn InterruptWake> = running_on.clone();
        Self {
            ctx: CpuContext::default(),
            interp: InterpA64::new(),
            arena,
            interrupts: CpuInterruptController::new(Some(wake)),
            running_on,
            poisoned: None,
            stuck_exclusive: (GuestVAddr::new(0), 0),
            counters: Arc::default(),
            _env: PhantomData,
        }
    }

    /// The counters of this core, which outlive it.
    #[must_use]
    pub fn counters(&self) -> Arc<NceCounters> {
        Arc::clone(&self.counters)
    }

    fn poison(&mut self) -> HaltReason {
        self.poisoned = Some(InternalFaultKind::BackendError);
        HaltReason::InternalFault(InternalFaultKind::BackendError)
    }

    /// Runs the instruction at `PC` in the interpreter.
    fn step_in_interpreter(&mut self, env: &mut E) -> HaltReason {
        self.interp.take_over(&self.ctx);
        let halt = self.interp.step(env);
        self.ctx.clone_from(self.interp.registers());
        halt
    }

    /// Has the host run the code around `PC`. `false` if there is none that the guest may run.
    fn prepare_code(&mut self, env: &mut E) -> Result<bool, OsVmError> {
        let pc = self.ctx.pc.get();
        let page = self.arena.host_page_size().get();
        let piece = CODE_PIECE.max(page);
        let own = pc & !page.wrapping_sub(1);
        // Code that changes while this reads it is hidden again afterwards, and `show_code` knows.
        let version = self.arena.code_version();
        if self.arena.shows_code(own) {
            // Another core was faster.
            return Ok(true);
        }
        let mut code = Vec::new();
        if !read_code_page(env, own, page, &mut code) {
            return Ok(false);
        }
        let mut start = own;
        let first = own & !piece.wrapping_sub(1);
        while start > first {
            let before = start.saturating_sub(page);
            let mut words = Vec::new();
            if self.arena.shows_code(before) || !read_code_page(env, before, page, &mut words) {
                break;
            }
            words.append(&mut code);
            code = words;
            start = before;
        }
        let mut end = own.saturating_add(page);
        while end < first.saturating_add(piece)
            && !self.arena.shows_code(end)
            && read_code_page(env, end, page, &mut code)
        {
            end = end.saturating_add(page);
        }
        // If the code changed meanwhile the guest stops here again and it is read anew.
        let _ = self.arena.show_code(start, &code, version)?;
        count(&self.counters.code_pieces);
        Ok(true)
    }

    /// Opens the memory of an exclusive access and has the guest try it again. The interpreter could
    /// run the access, but the other half of the pair runs on the host, whose reservation it does
    /// not share: a loop of the two would never end.
    fn open_exclusive(&mut self, env: &mut E, access: Exclusive) -> Result<(), CpuMemoryFault> {
        let base = if access.base == 31 {
            self.ctx.sp
        } else {
            self.ctx.gpr(access.base).unwrap_or(0)
        };
        let addr = GuestVAddr::new(base);
        macro_rules! open {
            ($read:ident, $write:ident) => {{
                let mut value = env.$read(addr)?;
                // Writes what is there already, unless it changes in between.
                while access.is_store && !env.$write(addr, value, value)? {
                    value = env.$read(addr)?;
                }
            }};
        }
        match access.bytes {
            1 => open!(read_u8, write_exclusive_u8),
            2 => open!(read_u16, write_exclusive_u16),
            4 => open!(read_u32, write_exclusive_u32),
            8 => open!(read_u64, write_exclusive_u64),
            _ => open!(read_u128, write_exclusive_u128),
        }
        Ok(())
    }

    /// After a stop at an access to memory.
    fn after_access(&mut self, env: &mut E) -> HaltReason {
        count(&self.counters.accesses);
        let pc = self.ctx.pc;
        let access = env.read_code(pc).ok().and_then(patch::exclusive);
        let Some(access) = access else {
            return self.step_in_interpreter(env);
        };
        count(&self.counters.exclusives);
        let (last, tries) = self.stuck_exclusive;
        let tries = if last == pc { tries } else { 0 };
        self.stuck_exclusive = (pc, tries.saturating_add(1));
        if tries >= EXCLUSIVE_TRIES {
            self.stuck_exclusive.1 = 0;
            return self.step_in_interpreter(env);
        }
        match self.open_exclusive(env, access) {
            Ok(()) => HaltReason::StepComplete,
            // The interpreter reports the fault with the details of the instruction.
            Err(_) => self.step_in_interpreter(env),
        }
    }
}

/// Appends the code of the page at `start` as the host runs it. `false`, with nothing appended, if
/// the guest may not run that page.
fn read_code_page(env: &mut impl CpuEnv, start: u64, page: u64, code: &mut Vec<u8>) -> bool {
    let len = code.len();
    for offset in (0..page).step_by(4) {
        let Ok(word) = env.read_code(GuestVAddr::new(start.saturating_add(offset))) else {
            code.truncate(len);
            return false;
        };
        let word = patch::replacement(word).unwrap_or(word);
        code.extend_from_slice(&word.to_le_bytes());
    }
    true
}

impl<E: CpuEnv> CpuCore<E> for NceA64<E> {
    fn run(&mut self, env: &mut E) -> HaltReason {
        if let Some(kind) = self.poisoned {
            return HaltReason::InternalFault(kind);
        }
        loop {
            if let Some(active) = self.interrupts.active() {
                return HaltReason::Interrupt(active);
            }
            if env.ticks_remaining() == 0 {
                return HaltReason::TicksExhausted;
            }
            let stop = sys::with_guest_thread(|thread| {
                self.running_on.0.store(thread.id(), Ordering::SeqCst);
                let stop = if self.interrupts.active().is_some() {
                    Stop::Called
                } else {
                    count(&self.counters.entries);
                    (self.counters.host_thread).get_or_init(|| thread.host_thread());
                    thread.enter(&mut self.ctx)
                };
                self.running_on.0.store(0, Ordering::SeqCst);
                stop
            });
            let halt = match stop {
                None => return self.poison(),
                Some(Stop::Called) => {
                    count(&self.counters.calls);
                    continue;
                }
                Some(Stop::NoCode) => match self.prepare_code(env) {
                    Ok(true) => continue,
                    // The interpreter reports the fault.
                    Ok(false) => self.step_in_interpreter(env),
                    Err(_) => return self.poison(),
                },
                Some(Stop::Access) => self.after_access(env),
                Some(Stop::Instruction) => {
                    count(&self.counters.traps);
                    self.step_in_interpreter(env)
                }
            };
            if halt != HaltReason::StepComplete {
                return halt;
            }
        }
    }

    fn step(&mut self, env: &mut E) -> HaltReason {
        if let Some(kind) = self.poisoned {
            return HaltReason::InternalFault(kind);
        }
        if let Some(active) = self.interrupts.active() {
            return HaltReason::Interrupt(active);
        }
        self.step_in_interpreter(env)
    }

    fn context(&self) -> Result<CpuContext, CpuStateError> {
        Ok(self.ctx.clone())
    }

    fn set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError> {
        self.ctx.clone_from(ctx);
        Ok(())
    }

    fn set_tpidrro_el0(&mut self, val: u64) -> Result<(), CpuStateError> {
        self.ctx.tpidrro_el0 = val;
        Ok(())
    }

    fn interrupt_handle(&self) -> CpuInterruptHandle {
        self.interrupts.handle()
    }

    fn take_interrupt(
        &mut self,
        mask: InterruptMask,
    ) -> Result<InterruptMask, InterruptControlError> {
        self.interrupts.take(mask)
    }

    fn invalidate_cache_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
    ) -> Result<(), CpuControlError> {
        if self.poisoned.is_some() {
            return Err(CpuControlError::InvalidState);
        }
        if self.arena.hide_code(addr.get(), len.get()).is_err() {
            let _ = self.poison();
            return Err(CpuControlError::BackendFailure { code: 0 });
        }
        Ok(())
    }

    fn clear_cache(&mut self) -> Result<(), CpuControlError> {
        self.invalidate_cache_range(GuestVAddr::new(0), ByteLen::new(u64::MAX))
    }

    fn clear_exclusive_state(&mut self, env: &mut E) -> Result<(), CpuControlError> {
        // The host drops the reservation of its core on every way out of the guest.
        env.clear_exclusive();
        if self.poisoned.is_some() {
            return Err(CpuControlError::InvalidState);
        }
        CpuCore::<E>::clear_exclusive_state(&mut self.interp, env)
    }
}
