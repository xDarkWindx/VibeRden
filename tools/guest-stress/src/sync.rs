//! The locks, conditions and semaphores that games carry in their own code (`nn::os`), written with
//! the same exclusive instructions, so the emulator sees the same patterns.

use core::arch::asm;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU16, AtomicU32, Ordering::*, compiler_fence};

use crate::svc;

const HAS_WAITERS: u32 = 0x4000_0000;
/// Offset, inside the thread's block, of the count that asks the kernel not to take the core away.
const DISABLE_COUNT: u64 = 0x100;
const INTERRUPT_FLAG: u64 = 0x102;

#[inline(always)]
pub fn load_exclusive(p: *const u32) -> u32 {
    let v: u32;
    // SAFETY: `p` is a valid, aligned word.
    unsafe { asm!("ldaxr {v:w}, [{p}]", v = out(reg) v, p = in(reg) p, options(nostack)) };
    v
}

#[inline(always)]
pub fn store_exclusive(p: *const u32, v: u32) -> bool {
    let failed: u32;
    // SAFETY: `p` is a valid, aligned word.
    unsafe {
        asm!("stlxr {f:w}, {v:w}, [{p}]", f = out(reg) failed, v = in(reg) v, p = in(reg) p, options(nostack));
    }
    failed == 0
}

#[inline(always)]
pub fn clear_exclusive() {
    // SAFETY: only drops the reservation of this core.
    unsafe { asm!("clrex", options(nostack)) };
}

/// `nn::os::SdkMutex`: the owner's handle and a bit that says somebody waits in the kernel.
pub struct Mutex(AtomicU32);

impl Mutex {
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    pub fn lock(&self, me: u32) {
        let p = self.0.as_ptr();
        loop {
            let v = load_exclusive(p);
            if v == 0 {
                if store_exclusive(p, me) {
                    return;
                }
                continue;
            }
            if v & HAS_WAITERS == 0 {
                if !store_exclusive(p, v | HAS_WAITERS) {
                    continue;
                }
            } else {
                clear_exclusive();
            }
            let rc = svc::arbitrate_lock((v & !HAS_WAITERS).into(), p as u64, me.into());
            if rc != 0 {
                crate::fail("arbitrate_lock", rc.into(), v.into());
            }
            if self.0.load(Acquire) & !HAS_WAITERS == me {
                return;
            }
        }
    }

    pub fn try_lock(&self, me: u32) -> bool {
        self.0.compare_exchange(0, me, Acquire, Relaxed).is_ok()
    }

    pub fn unlock(&self, me: u32) {
        let p = self.0.as_ptr();
        loop {
            let v = load_exclusive(p);
            if v != me {
                clear_exclusive();
                if v & !HAS_WAITERS != me {
                    crate::fail("unlock of a mutex of another thread", v.into(), me.into());
                }
                let rc = svc::arbitrate_unlock(p as u64);
                if rc != 0 {
                    crate::fail("arbitrate_unlock", rc.into(), v.into());
                }
                return;
            }
            if store_exclusive(p, 0) {
                return;
            }
        }
    }

    pub fn raw(&self) -> u32 {
        self.0.load(Relaxed)
    }
}

/// `nn::os::SdkConditionVariable`. The kernel keeps the word at 1 while somebody waits, and the
/// SDK does not call it when the word is 0.
pub struct Condvar(AtomicU32);

impl Condvar {
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    /// Returns false when the time ended first. The mutex is held again either way.
    pub fn wait(&self, m: &Mutex, me: u32, timeout: i64) -> bool {
        let rc = svc::wait_process_wide_key(
            m.0.as_ptr() as u64,
            self.0.as_ptr() as u64,
            me.into(),
            timeout as u64,
        );
        if rc == svc::TIMED_OUT {
            m.lock(me);
            return false;
        }
        if rc != 0 {
            crate::fail("wait_process_wide_key", rc.into(), 0);
        }
        true
    }

    pub fn signal(&self, count: i32) {
        // SAFETY: a full barrier, as the SDK does before it looks at the word.
        unsafe { asm!("dmb ish", options(nostack)) };
        if self.0.load(Relaxed) != 0 {
            svc::signal_process_wide_key(self.0.as_ptr() as u64, count as u32 as u64);
        }
    }

    pub fn raw(&self) -> u32 {
        self.0.load(Relaxed)
    }
}

/// Three-state lock over the address arbiter (0 free, 1 held, 2 held and wanted).
pub struct LightLock(AtomicU32);

impl LightLock {
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    pub fn lock(&self) {
        if self.0.compare_exchange(0, 1, Acquire, Relaxed).is_ok() {
            return;
        }
        while self.0.swap(2, Acquire) != 0 {
            let rc = svc::wait_for_address(self.0.as_ptr() as u64, 2, 2, u64::MAX);
            if rc != 0 && rc != svc::INVALID_STATE {
                crate::fail("wait_for_address equal", rc.into(), 0);
            }
        }
    }

    pub fn unlock(&self) {
        if self.0.swap(0, Release) == 2 {
            svc::signal_to_address(self.0.as_ptr() as u64, 0, 0, 1);
        }
    }
}

/// Semaphore whose count the kernel itself lowers (`DecrementAndWaitIfLessThan`): below zero it is
/// the number of threads that wait.
pub struct Semaphore(AtomicU32);

impl Semaphore {
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    pub fn reset(&self, value: i32) {
        self.0.store(value as u32, SeqCst);
    }

    pub fn value(&self) -> i32 {
        self.0.load(SeqCst) as i32
    }

    /// Takes one, or returns false when the time ended first.
    pub fn take(&self, timeout: i64) -> bool {
        loop {
            let v = self.0.load(Relaxed) as i32;
            if v > 0 {
                if self
                    .0
                    .compare_exchange(v as u32, (v - 1) as u32, Acquire, Relaxed)
                    .is_ok()
                {
                    return true;
                }
                continue;
            }
            // WaitIfLessThan: sleeps while the count is below one.
            let rc = svc::wait_for_address(self.0.as_ptr() as u64, 0, 1, timeout as u64);
            match rc {
                0 | svc::INVALID_STATE => {}
                svc::TIMED_OUT => return false,
                _ => crate::fail("wait_for_address less", rc.into(), v as u64),
            }
        }
    }

    pub fn give(&self) {
        self.0.fetch_add(1, Release);
        svc::signal_to_address(self.0.as_ptr() as u64, 0, 0, 1);
    }
}

/// `nn::os` busy lock: spins, so its owner asks the kernel not to take the core away.
pub struct SpinLock(AtomicU32);

impl SpinLock {
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    pub fn lock(&self) {
        loop {
            disable_dispatch();
            for _ in 0..200 {
                if load_exclusive(self.0.as_ptr()) == 0 {
                    if store_exclusive(self.0.as_ptr(), 1) {
                        return;
                    }
                } else {
                    clear_exclusive();
                }
                // SAFETY: a hint to the core.
                unsafe { asm!("yield", options(nostack, nomem)) };
            }
            enable_dispatch();
            svc::sleep(0);
        }
    }

    pub fn unlock(&self) {
        self.0.store(0, Release);
        enable_dispatch();
    }
}

fn tls_u16(offset: u64) -> &'static AtomicU16 {
    // SAFETY: both halfwords live in the block of the calling thread as long as it runs.
    unsafe { &*((svc::tls() + offset) as *const AtomicU16) }
}

pub fn disable_dispatch() {
    let count = tls_u16(DISABLE_COUNT);
    count.store(count.load(Relaxed) + 1, Relaxed);
    compiler_fence(SeqCst);
}

pub fn enable_dispatch() {
    compiler_fence(SeqCst);
    let count = tls_u16(DISABLE_COUNT);
    let left = count.load(Relaxed) - 1;
    count.store(left, Relaxed);
    compiler_fence(SeqCst);
    if left == 0 && tls_u16(INTERRUPT_FLAG).load(Relaxed) != 0 {
        svc::synchronize_preemption_state();
    }
}

/// A plain value that several threads change; whether that is right is what each test checks.
pub struct Shared<T>(UnsafeCell<T>);

// SAFETY: the point of the program: only locks or the kernel's rules keep the accesses apart.
unsafe impl<T> Sync for Shared<T> {}

impl<T: Copy> Shared<T> {
    pub const fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }

    #[inline(always)]
    pub fn get(&self) -> T {
        // SAFETY: volatile read of a valid cell.
        unsafe { self.0.get().read_volatile() }
    }

    #[inline(always)]
    pub fn set(&self, v: T) {
        // SAFETY: volatile write of a valid cell.
        unsafe { self.0.get().write_volatile(v) }
    }

    pub fn ptr(&self) -> *mut T {
        self.0.get()
    }
}
