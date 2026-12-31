//! The way into the guest and back out, through the signals of Linux.
//!
//! Into it: `rt_sigreturn` on a frame written here. It is the one call that sets every register and
//! the signal mask at once, so nothing of the guest has to be given up for a jump, and a signal
//! that another thread sent before is delivered in the guest at once and not lost.
//!
//! Out of it: a signal. The handler puts the registers of the guest away, rewrites its frame so that
//! it returns to the caller of [`GuestThread::enter`], and does nothing else.

use std::cell::RefCell;
use std::ffi::{c_int, c_long, c_void};
use std::fmt;
use std::mem::{offset_of, size_of};
use std::ptr::{self, NonNull};
use std::sync::OnceLock;

use viberden_types::cpu::{CpuContext, Fpcr, Fpsr, Pstate};

use crate::host_thread::HostThread;

const SYS_SIGALTSTACK: c_long = 132;
const SYS_RT_SIGACTION: c_long = 134;
const SYS_RT_SIGPROCMASK: c_long = 135;
const SYS_TGKILL: c_long = 131;
const SYS_GETPID: c_long = 172;
const SYS_GETTID: c_long = 178;

const SIGILL: c_int = 4;
const SIGTRAP: c_int = 5;
const SIGBUS: c_int = 7;
const SIGFPE: c_int = 8;
const SIGSEGV: c_int = 11;
/// Calls a core out of the guest. `Vibeden` uses the same one.
const SIGUSR2: c_int = 12;

/// The signals that end the guest's turn.
const HANDLED: [c_int; 6] = [SIGILL, SIGTRAP, SIGBUS, SIGFPE, SIGSEGV, SIGUSR2];

const SA_SIGINFO: u64 = 0x4;
const SA_ONSTACK: u64 = 0x0800_0000;
const SA_RESTART: u64 = 0x1000_0000;
const SIG_SETMASK: c_int = 2;
const SS_DISABLE: c_int = 2;

const PROT_READ_WRITE: c_int = 3;
const MAP_PRIVATE_ANONYMOUS: c_int = 0x22;

unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: isize,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;

    fn viberden_nce_enter(area: *mut Area);
    fn viberden_nce_back();
    fn viberden_nce_on_signal();
}

/// Bit of `signal` in a mask of the kernel.
const fn mask_bit(signal: c_int) -> u64 {
    1_u64.rotate_left(signal.unsigned_abs().wrapping_sub(1))
}

/// What a thread that runs the guest never gets on its host side: everything, except what a defect
/// of the program itself raises.
const HOST_MASK: u64 = !(mask_bit(SIGILL)
    | mask_bit(SIGTRAP)
    | mask_bit(SIGBUS)
    | mask_bit(SIGFPE)
    | mask_bit(SIGSEGV));
const GUEST_MASK: u64 = HOST_MASK & !mask_bit(SIGUSR2);

#[repr(C)]
#[derive(Clone, Copy)]
struct AltStack {
    start: *mut c_void,
    flags: c_int,
    len: usize,
}

impl AltStack {
    const NONE: Self = Self {
        start: ptr::null_mut(),
        flags: SS_DISABLE,
        len: 0,
    };
}

/// `struct sigaction` of the kernel, which is not the one of the C library.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct KernelSigaction {
    handler: usize,
    flags: u64,
    restorer: usize,
    mask: u64,
}

#[repr(C)]
struct FpsimdRecord {
    magic: u32,
    size: u32,
    fpsr: u32,
    fpcr: u32,
    v: [u128; 32],
}

const FPSIMD_MAGIC: u32 = 0x4650_8001;
const FPSIMD_SIZE: u32 = 528;
const ESR_MAGIC: u32 = 0x4553_5201;
const _: () = assert!(size_of::<FpsimdRecord>() == 528);

/// Room for records in units of their alignment.
const RECORD_UNITS: usize = 256;

/// `struct sigcontext`.
#[repr(C, align(16))]
struct MachineContext {
    fault_address: u64,
    x: [u64; 31],
    sp: u64,
    pc: u64,
    pstate: u64,
    records: Records,
}

#[repr(C, align(16))]
struct Records([u128; RECORD_UNITS]);

/// `struct ucontext`.
#[repr(C)]
struct UserContext {
    flags: u64,
    link: u64,
    stack: AltStack,
    mask: u64,
    unused: [u8; 120],
    machine: MachineContext,
}

const _: () = assert!(offset_of!(UserContext, stack) == 16);
const _: () = assert!(offset_of!(UserContext, mask) == 40);
const _: () = assert!(offset_of!(UserContext, machine) == 176);
const _: () = assert!(offset_of!(MachineContext, pc) == 264);
const _: () = assert!(offset_of!(MachineContext, records) == 288);

/// What `rt_sigreturn` reads at the stack pointer.
#[repr(C, align(16))]
struct SignalFrame {
    info: [u64; 16],
    context: UserContext,
}

/// The registers that a call has to give back.
#[repr(C)]
struct HostRegisters {
    /// `X19` to `X30`.
    x: [u64; 12],
    sp: u64,
    /// The lower halves of `V8` to `V15`.
    d: [u64; 8],
    fpcr: u64,
}

/// What the assembly below and the handler know about a thread, at the start of its signal stack:
/// the kernel hands the handler that address, while no register and no thread-local variable is the
/// host's yet.
#[repr(C)]
struct Area {
    magic: u64,
    host_tpidr: u64,
    host_x18: u64,
    in_guest: u64,
    host: HostRegisters,
    guest_tpidr: u64,
    signal: u64,
    fault_address: u64,
    /// `ESR_EL1` of the fault, zero if the kernel gave none.
    syndrome: u64,
    frame: SignalFrame,
}

const AREA_MAGIC: u64 = 0x5669_6265_4E43_4531;

const _: () = assert!(offset_of!(Area, host_tpidr) == 8);
const _: () = assert!(offset_of!(Area, host_x18) == 16);
const _: () = assert!(offset_of!(Area, in_guest) == 24);
const _: () = assert!(offset_of!(Area, host) == 32);
const _: () = assert!(offset_of!(HostRegisters, sp) == 96);
const _: () = assert!(offset_of!(HostRegisters, d) == 104);
const _: () = assert!(offset_of!(HostRegisters, fpcr) == 168);
const _: () = assert!(offset_of!(Area, guest_tpidr) == 208);
const _: () = assert!(offset_of!(Area, frame) == 240);
const _: () = assert!(size_of::<HostRegisters>() == 176);

core::arch::global_asm!(
    ".text",
    ".p2align 4",
    ".hidden viberden_nce_enter",
    ".global viberden_nce_enter",
    ".type viberden_nce_enter, %function",
    "viberden_nce_enter:",
    "stp x19, x20, [x0, #32]",
    "stp x21, x22, [x0, #48]",
    "stp x23, x24, [x0, #64]",
    "stp x25, x26, [x0, #80]",
    "stp x27, x28, [x0, #96]",
    "stp x29, x30, [x0, #112]",
    "mov x9, sp",
    "str x9, [x0, #128]",
    "stp d8, d9, [x0, #136]",
    "stp d10, d11, [x0, #152]",
    "stp d12, d13, [x0, #168]",
    "stp d14, d15, [x0, #184]",
    "mrs x9, fpcr",
    "str x9, [x0, #200]",
    "mrs x9, tpidr_el0",
    "str x9, [x0, #8]",
    // Android keeps the shadow call stack there; the guest has it for itself.
    "str x18, [x0, #16]",
    "ldr x9, [x0, #208]",
    "add x10, x0, #240",
    "mov x8, #139",
    "mov x11, #1",
    // From here on a signal finds the guest running. All that could come are blocked until the
    // call below lets them in.
    "str x11, [x0, #24]",
    "msr tpidr_el0, x9",
    "mov sp, x10",
    "svc #0",
    "brk #1",
    ".size viberden_nce_enter, . - viberden_nce_enter",
    // The handler returns to here with the registers of the caller of `viberden_nce_enter`.
    ".p2align 4",
    ".hidden viberden_nce_back",
    ".global viberden_nce_back",
    ".type viberden_nce_back, %function",
    "viberden_nce_back:",
    "ret",
    ".size viberden_nce_back, . - viberden_nce_back",
    // (signal, info, context). `context.stack.start` is the area of the thread, if it has one.
    ".p2align 4",
    ".hidden viberden_nce_on_signal",
    ".global viberden_nce_on_signal",
    ".type viberden_nce_on_signal, %function",
    "viberden_nce_on_signal:",
    "ldr x9, [x2, #16]",
    "cbz x9, 1f",
    "ldr x10, [x9]",
    "movz x11, #0x4531",
    "movk x11, #0x4E43, lsl #16",
    "movk x11, #0x6265, lsl #32",
    "movk x11, #0x5669, lsl #48",
    "cmp x10, x11",
    "b.ne 1f",
    "ldr x10, [x9, #24]",
    "cbz x10, 1f",
    "ldr x10, [x9, #8]",
    "msr tpidr_el0, x10",
    "ldr x18, [x9, #16]",
    "mov x3, x9",
    "b {leave_guest}",
    "1:",
    "b {pass_on}",
    ".size viberden_nce_on_signal, . - viberden_nce_on_signal",
    leave_guest = sym leave_guest,
    pass_on = sym pass_on,
);

/// The start of the record with `magic` among those of `records`.
fn find_record(records: *mut Records, magic: u32) -> Option<*mut u128> {
    let start = records.cast::<u128>();
    let mut unit = 0_usize;
    while unit < RECORD_UNITS {
        // SAFETY: `unit` stays inside the frame.
        let record = unsafe { start.add(unit) };
        // SAFETY: Every record starts with these two words, and so does the end of the list.
        let [found, size] = unsafe { record.cast::<[u32; 2]>().read() };
        if found == magic {
            return Some(record);
        }
        if size == 0 {
            return None;
        }
        unit = unit.saturating_add(usize::try_from(size.div_ceil(16)).unwrap_or(RECORD_UNITS));
    }
    None
}

/// Ends the turn of the guest: keeps its registers in the frame of the area and has the signal
/// return to the caller of [`GuestThread::enter`]. Runs with the thread pointer of the host.
///
/// # Safety
/// Called by `viberden_nce_on_signal` alone, with the frame of the kernel and the area whose
/// `viberden_nce_enter` started the guest on this thread.
unsafe extern "C" fn leave_guest(
    signal: c_int,
    info: *const [u64; 16],
    context: *mut UserContext,
    area: *mut Area,
) {
    // SAFETY: By contract it is live and exclusive to this handler.
    let context = unsafe { &mut *context };
    // SAFETY: The same: the host side of this thread waits in `viberden_nce_enter`.
    let area = unsafe { &mut *area };
    context.mask = HOST_MASK;
    let from = &mut context.machine;
    area.in_guest = 0;
    area.signal = u64::from(signal.unsigned_abs());
    // SAFETY: `siginfo_t` is 16 words. The third is the address of a fault; for a signal that another
    // thread sent it is the sender, which nobody reads.
    [_, _, area.fault_address, ..] = unsafe { info.read() };
    area.syndrome = find_record(&raw mut from.records, ESR_MAGIC).map_or(0, |record| {
        // SAFETY: `struct esr_context` is a header of eight bytes and the syndrome.
        let [_, syndrome] = unsafe { record.cast::<[u64; 2]>().read() };
        syndrome
    });

    let to = &mut area.frame.context.machine;
    to.x = from.x;
    to.sp = from.sp;
    to.pc = from.pc;
    to.pstate = from.pstate;
    if let Some(record) = find_record(&raw mut from.records, FPSIMD_MAGIC) {
        let kept = (&raw mut to.records).cast::<FpsimdRecord>();
        let record = record.cast::<FpsimdRecord>();
        // SAFETY: Both are whole records of this type, in different frames, aligned to 16.
        unsafe { ptr::copy_nonoverlapping(record, kept, 1) };
        // SAFETY: The frame of the kernel is exclusive to this handler.
        let vectors = unsafe { &mut *record };
        for (v, &d) in vectors.v.iter_mut().skip(8).zip(&area.host.d) {
            *v = u128::from(d);
        }
        vectors.fpcr = u32::try_from(area.host.fpcr).unwrap_or(0);
    }
    for (x, &host) in from.x.iter_mut().skip(19).zip(&area.host.x) {
        *x = host;
    }
    if let Some(x18) = from.x.get_mut(18) {
        *x18 = area.host_x18;
    }
    from.sp = area.host.sp;
    from.pc = u64::try_from(viberden_nce_back as *const () as usize).unwrap_or(0);
    from.pstate = 0;
}

/// Who handled the signals before, in the order of [`HANDLED`].
static BEFORE: OnceLock<[KernelSigaction; HANDLED.len()]> = OnceLock::new();

/// A signal that has nothing to do with the guest goes to whoever handled it before.
///
/// # Safety
/// Called by `viberden_nce_on_signal` alone, with what the kernel passed.
unsafe extern "C" fn pass_on(signal: c_int, info: *mut c_void, context: *mut c_void) {
    if signal == SIGUSR2 {
        // One that came too late: the core had left the guest by itself.
        return;
    }
    let before = BEFORE.get().and_then(|all| {
        let index = HANDLED.iter().position(|&handled| handled == signal)?;
        all.get(index)
    });
    let Some(&before) = before else {
        return;
    };
    if before.handler <= 1 {
        // Nobody did. With the default back in place the instruction faults again and ends the
        // process, which is what it would have done.
        set_action(signal, &before, None);
        return;
    }
    // SAFETY: A handler that was registered for this signal. One without `SA_SIGINFO` ignores the
    // other two arguments, which are in registers.
    let handler = unsafe {
        std::mem::transmute::<usize, unsafe extern "C" fn(c_int, *mut c_void, *mut c_void)>(
            before.handler,
        )
    };
    // SAFETY: Called as the kernel would have, on the same stack.
    unsafe { handler(signal, info, context) };
}

/// Sets the action of `signal`, by the call to the kernel itself: in an app the C function belongs
/// to the runtime, which would run its own handlers first, with the thread pointer of the guest.
fn set_action(
    signal: c_int,
    action: &KernelSigaction,
    before: Option<&mut KernelSigaction>,
) -> bool {
    let before = before.map_or(ptr::null_mut(), ptr::from_mut);
    // SAFETY: Both pointers are valid for the size of the kernel's mask, or null.
    let result = unsafe {
        syscall(
            SYS_RT_SIGACTION,
            signal,
            ptr::from_ref(action),
            before,
            size_of::<u64>(),
        )
    };
    result == 0
}

/// Registers the handler, once for the process.
fn register_handlers() -> bool {
    BEFORE.get_or_init(|| {
        HANDLED.map(|signal| {
            let action = KernelSigaction {
                handler: viberden_nce_on_signal as *const () as usize,
                flags: SA_SIGINFO | SA_ONSTACK | SA_RESTART,
                restorer: 0,
                mask: u64::MAX,
            };
            let mut before = KernelSigaction {
                handler: usize::MAX,
                flags: 0,
                restorer: 0,
                mask: 0,
            };
            let _ = set_action(signal, &action, Some(&mut before));
            before
        })
    });
    // The kernel never reports this handler, so it stands for a call that failed.
    let failed = |before: &KernelSigaction| before.handler == usize::MAX;
    BEFORE.get().is_some_and(|all| !all.iter().any(failed))
}

/// The number that the kernel has for this thread.
fn thread_id() -> i32 {
    // SAFETY: Takes no arguments and cannot fail.
    i32::try_from(unsafe { syscall(SYS_GETTID) }).unwrap_or(0)
}

/// Calls `thread` out of the guest, now or as soon as it goes in.
pub(crate) fn call_out(thread: i32) {
    // SAFETY: Takes no arguments and cannot fail.
    let process = unsafe { syscall(SYS_GETPID) };
    // SAFETY: Sends a signal that this process handles to one of its own threads. One that ended
    // meanwhile gets nothing.
    let _ = unsafe { syscall(SYS_TGKILL, process, thread, SIGUSR2) };
}

/// Exception class of an instruction fetch from a lower level.
const FETCH: u64 = 0x20;

/// Why the guest stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stop {
    /// Another thread asked for it.
    Called,
    /// It jumped to a page without code that the host may run.
    NoCode,
    /// It accessed memory that the host has closed, or that is not there.
    Access,
    /// An instruction that the host does not run, or a misaligned address.
    Instruction,
}

const SIGNAL_STACK: usize = 64 * 1024;

/// The signal stack and the frame of this thread, for as long as the thread lives.
pub(crate) struct GuestThread {
    area: NonNull<Area>,
    id: i32,
    mask_before: u64,
    host_thread: HostThread,
}

impl fmt::Debug for GuestThread {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (f.debug_struct("GuestThread").field("id", &self.id)).finish_non_exhaustive()
    }
}

impl GuestThread {
    fn new() -> Option<Self> {
        if !register_handlers() {
            return None;
        }
        // SAFETY: A fresh private mapping.
        let start = unsafe {
            mmap(
                ptr::null_mut(),
                SIGNAL_STACK,
                PROT_READ_WRITE,
                MAP_PRIVATE_ANONYMOUS,
                -1,
                0,
            )
        };
        if start.addr() == usize::MAX {
            return None;
        }
        let area = NonNull::new(start.cast::<Area>())?;
        let mut thread = Self {
            area,
            id: thread_id(),
            mask_before: 0,
            host_thread: HostThread::of_this_core(),
        };
        let stack = AltStack {
            start,
            flags: 0,
            len: SIGNAL_STACK,
        };
        let area = thread.area();
        area.magic = AREA_MAGIC;
        area.frame.context.stack = stack;
        area.frame.context.mask = GUEST_MASK;
        let records = (&raw mut area.frame.context.machine.records).cast::<FpsimdRecord>();
        // SAFETY: The records are aligned to 16 and larger than this one, and what follows it is
        // zero, which ends the list.
        let vectors = unsafe { &mut *records };
        vectors.magic = FPSIMD_MAGIC;
        vectors.size = FPSIMD_SIZE;
        if !set_signal_stack(&stack) {
            return None;
        }
        thread.mask_before = set_mask(HOST_MASK)?;
        Some(thread)
    }

    const fn area(&mut self) -> &mut Area {
        // SAFETY: The mapping is owned by `self`, zeroed (which every field allows) and used by
        // this thread alone.
        unsafe { self.area.as_mut() }
    }

    pub(crate) const fn id(&self) -> i32 {
        self.id
    }

    pub(crate) const fn host_thread(&self) -> HostThread {
        self.host_thread
    }

    /// Runs the guest from the registers in `ctx` until something stops it, and leaves them there.
    pub(crate) fn enter(&mut self, ctx: &mut CpuContext) -> Stop {
        let area = self.area();
        area.guest_tpidr = ctx.tpidrro_el0;
        let machine = &mut area.frame.context.machine;
        machine.x = ctx.x;
        machine.sp = ctx.sp;
        machine.pc = ctx.pc.get();
        machine.pstate = u64::from(ctx.pstate.nzcv_bits());
        // SAFETY: `Self::new` put the record there, and the handler only copies another over it.
        let vectors = unsafe { &mut *(&raw mut machine.records).cast::<FpsimdRecord>() };
        vectors.fpsr = ctx.fpsr.raw();
        vectors.fpcr = ctx.fpcr.raw();
        vectors.v = ctx.v;

        // SAFETY: The area is the one of this thread, which is not in the guest, with a whole frame.
        // The guest runs in the addresses of its arena; what it can reach outside is the same that
        // any native execution gives it (`docs/architecture.md` §6.5).
        unsafe { viberden_nce_enter(self.area.as_ptr()) };

        let area = self.area();
        let machine = &mut area.frame.context.machine;
        ctx.x = machine.x;
        ctx.sp = machine.sp;
        ctx.pc = viberden_types::GuestVAddr::new(machine.pc);
        let pstate = Pstate::new(u32::try_from(machine.pstate).unwrap_or(0));
        ctx.pstate = Pstate::new(pstate.nzcv_bits());
        // SAFETY: As above.
        let vectors = unsafe { &*(&raw const machine.records).cast::<FpsimdRecord>() };
        ctx.fpsr = Fpsr::new(vectors.fpsr);
        ctx.fpcr = Fpcr::new(vectors.fpcr);
        ctx.v = vectors.v;

        match c_int::try_from(area.signal).unwrap_or(0) {
            SIGUSR2 => Stop::Called,
            SIGSEGV if area.syndrome >> 26 == FETCH || area.fault_address == machine.pc => {
                Stop::NoCode
            }
            SIGSEGV => Stop::Access,
            _ => Stop::Instruction,
        }
    }
}

impl Drop for GuestThread {
    fn drop(&mut self) {
        // The stack that was there before belongs to the standard library, which takes it away
        // around this time.
        let _ = set_signal_stack(&AltStack::NONE);
        let _ = set_mask(self.mask_before);
        // SAFETY: The mapping of `Self::new`, no longer a signal stack and with no references left.
        let _ = unsafe { munmap(self.area.as_ptr().cast(), SIGNAL_STACK) };
    }
}

fn set_signal_stack(stack: &AltStack) -> bool {
    let none = ptr::null_mut::<AltStack>();
    // SAFETY: The kernel reads one `stack_t`.
    unsafe { syscall(SYS_SIGALTSTACK, ptr::from_ref(stack), none) == 0 }
}

/// Sets the signal mask of this thread and returns the one before.
fn set_mask(mask: u64) -> Option<u64> {
    let mut before = 0_u64;
    // SAFETY: Both pointers are valid for the size of the kernel's mask.
    let result = unsafe {
        syscall(
            SYS_RT_SIGPROCMASK,
            SIG_SETMASK,
            &raw const mask,
            &raw mut before,
            size_of::<u64>(),
        )
    };
    (result == 0).then_some(before)
}

thread_local! {
    static THREAD: RefCell<Option<GuestThread>> = const { RefCell::new(None) };
}

/// Calls `use_it` with what this thread needs to run the guest, `None` if the system refuses it.
pub(crate) fn with_guest_thread<R>(use_it: impl FnOnce(&mut GuestThread) -> R) -> Option<R> {
    THREAD.with(|slot| {
        let mut slot = slot.try_borrow_mut().ok()?;
        if slot.is_none() {
            *slot = GuestThread::new();
        }
        slot.as_mut().map(use_it)
    })
}
