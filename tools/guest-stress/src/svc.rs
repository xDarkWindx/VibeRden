//! Kernel calls, clock and thread-local block of the guest, as the console's own programs use them.

use core::arch::asm;

pub const TIMED_OUT: u32 = 0xEA01;
pub const CANCELLED: u32 = 0xEC01;
pub const INVALID_STATE: u32 = 0xFA01;
pub const HANDLE_SELF_THREAD: u32 = 0xFFFF_8000;
pub const HANDLE_SELF_PROCESS: u32 = 0xFFFF_8001;

/// One kernel call with up to eight words in and four words out.
///
/// # Safety
/// The words must be what call `N` expects; calls that change memory may take it from under Rust.
#[inline(always)]
pub unsafe fn call<const N: u16>(a: [u64; 6]) -> [u64; 4] {
    let mut r = [a[0], a[1], a[2], a[3]];
    // SAFETY: the kernel keeps x19-x30 and sp; everything it may change is listed.
    unsafe {
        asm!("svc #{n}", n = const N,
            inout("x0") r[0], inout("x1") r[1], inout("x2") r[2], inout("x3") r[3],
            inout("x4") a[4] => _, inout("x5") a[5] => _, out("x6") _, out("x7") _,
            out("x8") _, out("x9") _, out("x10") _, out("x11") _, out("x12") _, out("x13") _,
            out("x14") _, out("x15") _, out("x16") _, out("x17") _);
    }
    r
}

macro_rules! simple_calls {
    ($($name:ident = $n:literal ($($arg:ident),*);)*) => {$(
        pub fn $name($($arg: u64),*) -> u32 {
            let given: &[u64] = &[$($arg),*];
            let mut a = [0u64; 6];
            a[..given.len()].copy_from_slice(given);
            // SAFETY: the callers in this program own every handle and address they pass.
            unsafe { call::<$n>(a)[0] as u32 }
        }
    )*};
}

simple_calls! {
    set_memory_permission = 0x02 (addr, size, perm);
    set_memory_attribute = 0x03 (addr, size, mask, value);
    map_memory = 0x04 (dst, src, size);
    unmap_memory = 0x05 (dst, src, size);
    start_thread = 0x09 (handle);
    set_thread_priority = 0x0D (handle, priority);
    set_thread_core_mask = 0x0F (handle, core, mask);
    signal_event = 0x11 (handle);
    close_handle = 0x16 (handle);
    reset_signal = 0x17 (handle);
    cancel_synchronization = 0x19 (handle);
    arbitrate_lock = 0x1A (owner, addr, tag);
    arbitrate_unlock = 0x1B (addr);
    wait_process_wide_key = 0x1C (addr, key, tag, timeout);
    signal_process_wide_key = 0x1D (key, count);
    send_sync_request = 0x21 (handle);
    set_thread_activity = 0x32 (handle, paused);
    get_thread_context = 0x33 (out, handle);
    wait_for_address = 0x34 (addr, kind, value, timeout);
    signal_to_address = 0x35 (addr, kind, value, count);
    synchronize_preemption_state = 0x36 ();
}

pub fn exit_process() -> ! {
    // SAFETY: ends the program.
    unsafe { call::<0x07>([0; 6]) };
    loop {}
}

pub fn exit_thread() -> ! {
    // SAFETY: ends the calling thread; nothing on its stack is used again.
    unsafe { call::<0x0A>([0; 6]) };
    loop {}
}

pub fn break_(reason: u64, a: u64, b: u64) {
    // SAFETY: tells the host that the program failed.
    unsafe { call::<0x26>([reason, a, b, 0, 0, 0]) };
}

pub fn debug_line(text: &[u8]) {
    // SAFETY: the bytes stay valid during the call.
    unsafe { call::<0x27>([text.as_ptr() as u64, text.len() as u64, 0, 0, 0, 0]) };
}

pub fn set_heap_size(size: u64) -> Result<u64, u32> {
    // SAFETY: only `main` sets the heap, before any thread uses it.
    let r = unsafe { call::<0x01>([0, size, 0, 0, 0, 0]) };
    if r[0] as u32 == 0 {
        Ok(r[1])
    } else {
        Err(r[0] as u32)
    }
}

pub fn create_thread(entry: u64, arg: u64, sp: u64, prio: u32, core: i32) -> Result<u32, u32> {
    // SAFETY: the stack belongs to the slot of the new thread.
    let r = unsafe { call::<0x08>([0, entry, arg, sp, prio.into(), core as u32 as u64]) };
    if r[0] as u32 == 0 {
        Ok(r[1] as u32)
    } else {
        Err(r[0] as u32)
    }
}

/// Positive: nanoseconds. 0, -1 and -2 are the three ways to yield.
pub fn sleep(ns: i64) {
    // SAFETY: no memory involved.
    unsafe { call::<0x0B>([ns as u64, 0, 0, 0, 0, 0]) };
}

pub fn current_core() -> u32 {
    // SAFETY: no memory involved.
    unsafe { call::<0x10>([0; 6])[0] as u32 }
}

pub fn create_event() -> Result<(u32, u32), u32> {
    // SAFETY: no memory involved.
    let r = unsafe { call::<0x45>([0; 6]) };
    if r[0] as u32 == 0 {
        Ok((r[1] as u32, r[2] as u32))
    } else {
        Err(r[0] as u32)
    }
}

pub fn wait_synchronization(handles: &[u32], timeout: i64) -> (u32, i32) {
    // SAFETY: the list stays valid during the call.
    let r = unsafe {
        call::<0x18>([
            0,
            handles.as_ptr() as u64,
            handles.len() as u64,
            timeout as u64,
            0,
            0,
        ])
    };
    (r[0] as u32, r[1] as i32)
}

pub fn connect_to_named_port(name: &[u8; 8]) -> Result<u32, u32> {
    // SAFETY: the name stays valid during the call.
    let r = unsafe { call::<0x1F>([0, name.as_ptr() as u64, 0, 0, 0, 0]) };
    if r[0] as u32 == 0 {
        Ok(r[1] as u32)
    } else {
        Err(r[0] as u32)
    }
}

pub fn get_info(kind: u64) -> u64 {
    // SAFETY: no memory involved.
    let r = unsafe { call::<0x29>([0, kind, HANDLE_SELF_PROCESS.into(), 0, 0, 0]) };
    if r[0] as u32 == 0 { r[1] } else { 0 }
}

#[inline(always)]
pub fn ticks() -> u64 {
    let v: u64;
    // SAFETY: reads the counter; the barrier keeps it in program order.
    unsafe { asm!("isb", "mrs {v}, cntpct_el0", v = out(reg) v, options(nostack)) };
    v
}

pub fn ticks_to_us(t: u64) -> u64 {
    t * 10 / 192
}

pub fn us_to_ticks(us: u64) -> u64 {
    us * 192 / 10
}

pub fn spin_us(us: u64) {
    let end = ticks() + us_to_ticks(us);
    while ticks() < end {}
}

/// The thread's own 0x200 bytes given by the kernel.
#[inline(always)]
pub fn tls() -> u64 {
    let v: u64;
    // SAFETY: reads the register that holds the address of the block.
    unsafe { asm!("mrs {v}, tpidrro_el0", v = out(reg) v, options(nostack, nomem)) };
    v
}
