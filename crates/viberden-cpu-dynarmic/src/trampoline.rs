//! Non-unwinding `extern "C"` callback trampolines monomorphized directly over `E: CpuEnv`.
//!
//! Each `DynarmicA64<E>::run` / `DynarmicA64<E>::step` call passes `ptr::from_mut(env).cast::<c_void>()`
//! directly as `call_user_data`. Trampolines recover `&mut E` / `&E` without `dyn CpuEnv` virtual
//! dispatch on hot memory callbacks (`docs/architecture.md:105-106`) and eliminate type-confusion UB
//! at compile time (`R1`, `[D-1.0.3c]`). Every trampoline catches Rust panics via `catch_unwind`
//! and explicitly zero-initializes all out-parameters via `ptr::write` on `VIBERDEN_CB_FAULT` and
//! `VIBERDEN_CB_PANIC` (`[B5]`, `[D3]`).

use std::any::Any;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

use viberden_types::addr::GuestVAddr;
use viberden_types::cpu::{CpuEnv, CpuMemoryFault, u128_from_le_u64_pair, u128_to_le_u64_pair};

use crate::abi::{
    ExclusiveStoreFn, VIBERDEN_CB_FAULT, VIBERDEN_CB_OK, VIBERDEN_CB_PANIC,
    VIBERDEN_DYNARMIC_ABI_VERSION, ViberdenDynarmicCallbacks, ViberdenMemoryFaultOut,
};
use crate::convert::{data_cache_op_from_raw, instruction_cache_op_from_raw};

/// Initializes `ptr` with `value` via `ptr::write` if `ptr` is non-null (`[D3]`).
///
/// # Safety
/// If `ptr` is non-null, it must be valid, properly aligned, and exclusively writable for `T`.
unsafe fn write_if_non_null<T: Copy>(ptr: *mut T, value: T) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees `ptr` is valid, aligned, and writable when non-null;
        // `ptr.write` avoids reading/dropping potentially uninitialized C out-param storage.
        unsafe {
            ptr.write(value);
        }
    }
}

/// Calls `call` with `store` as a callback for the exclusive store of a block that the interpreter
/// runs. A panic of `store` goes on once `call` has returned: the library holds a lock around it.
pub(crate) fn with_store_callback<F: FnMut(u128) -> bool>(
    store: F,
    call: impl FnOnce(ExclusiveStoreFn, *mut c_void),
) {
    struct Store<F> {
        store: F,
        panic: Option<Box<dyn Any + Send>>,
    }

    unsafe extern "C" fn callback<F: FnMut(u128) -> bool>(
        data: *mut c_void,
        expected_lo: u64,
        expected_hi: u64,
    ) -> u32 {
        // SAFETY: `data` is the `Store<F>` below, which nobody else uses until `call` returns.
        let store = unsafe { &mut *data.cast::<Store<F>>() };
        let expected = u128_from_le_u64_pair([expected_lo, expected_hi]);
        let stored = catch_unwind(AssertUnwindSafe(|| (store.store)(expected)));
        u32::from(stored.unwrap_or_else(|panic| {
            store.panic = Some(panic);
            false
        }))
    }

    let mut store = Store { store, panic: None };
    call(callback::<F>, (&raw mut store).cast());
    if let Some(panic) = store.panic {
        resume_unwind(panic);
    }
}

/// Runs a fallible read-like trampoline returning `T`, zeroing `out_val` on fault/panic and
/// zeroing `out_fault` on panic (`[B5]`).
unsafe fn run_read_scalar<E: CpuEnv, T: Copy + Default, F>(
    user_data: *mut c_void,
    out_val: *mut T,
    out_fault: *mut ViberdenMemoryFaultOut,
    op: F,
) -> u32
where
    F: FnOnce(&mut E) -> Result<T, CpuMemoryFault>,
{
    if user_data.is_null() || out_val.is_null() || out_fault.is_null() {
        // SAFETY: Any non-null out-pointer provided by the C caller is valid and writable.
        unsafe { write_if_non_null(out_val, T::default()) };
        // SAFETY: Any non-null out-pointer provided by the C caller is valid and writable.
        unsafe { write_if_non_null(out_fault, ViberdenMemoryFaultOut::default()) };
        return VIBERDEN_CB_PANIC;
    }

    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user_data` is non-null and points to the active `&mut E` passed by
        // `DynarmicA64::<E>::execute_loop` for the duration of this C ABI call.
        let env = unsafe { &mut *user_data.cast::<E>() };
        op(env)
    }));

    match result {
        Ok(Ok(val)) => {
            // SAFETY: `out_val` was checked non-null and is valid for the duration of the callback.
            unsafe { out_val.write(val) };
            VIBERDEN_CB_OK
        }
        Ok(Err(fault)) => {
            // SAFETY: `out_val` was checked non-null; zero-initialize on fault ([B5]).
            unsafe { out_val.write(T::default()) };
            // SAFETY: `out_fault` was checked non-null.
            unsafe { out_fault.write(ViberdenMemoryFaultOut::from(&fault)) };
            VIBERDEN_CB_FAULT
        }
        Err(_) => {
            // SAFETY: `out_val` was checked non-null; zero-initialize on panic ([B5]).
            unsafe { out_val.write(T::default()) };
            // SAFETY: `out_fault` was checked non-null; zero-initialize on panic ([B5]).
            unsafe { out_fault.write(ViberdenMemoryFaultOut::default()) };
            VIBERDEN_CB_PANIC
        }
    }
}

/// Runs a fallible 128-bit read trampoline, zeroing `out_lo`/`out_hi` on fault/panic and
/// `out_fault` on panic (`[B5]`).
unsafe fn run_read_128<E: CpuEnv, F>(
    user_data: *mut c_void,
    out_lo: *mut u64,
    out_hi: *mut u64,
    out_fault: *mut ViberdenMemoryFaultOut,
    op: F,
) -> u32
where
    F: FnOnce(&mut E) -> Result<u128, CpuMemoryFault>,
{
    if user_data.is_null() || out_lo.is_null() || out_hi.is_null() || out_fault.is_null() {
        // SAFETY: Any non-null out-pointer provided by the C caller is valid and writable.
        unsafe { write_if_non_null(out_lo, 0) };
        // SAFETY: Any non-null out-pointer provided by the C caller is valid and writable.
        unsafe { write_if_non_null(out_hi, 0) };
        // SAFETY: Any non-null out-pointer provided by the C caller is valid and writable.
        unsafe { write_if_non_null(out_fault, ViberdenMemoryFaultOut::default()) };
        return VIBERDEN_CB_PANIC;
    }

    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user_data` is non-null and points to the active `&mut E`.
        let env = unsafe { &mut *user_data.cast::<E>() };
        op(env)
    }));

    match result {
        Ok(Ok(val)) => {
            let [lo, hi] = u128_to_le_u64_pair(val);
            // SAFETY: `out_lo` was checked non-null.
            unsafe { out_lo.write(lo) };
            // SAFETY: `out_hi` was checked non-null.
            unsafe { out_hi.write(hi) };
            VIBERDEN_CB_OK
        }
        Ok(Err(fault)) => {
            // SAFETY: `out_lo` was checked non-null; zero-initialize on fault ([B5]).
            unsafe { out_lo.write(0) };
            // SAFETY: `out_hi` was checked non-null; zero-initialize on fault ([B5]).
            unsafe { out_hi.write(0) };
            // SAFETY: `out_fault` was checked non-null.
            unsafe { out_fault.write(ViberdenMemoryFaultOut::from(&fault)) };
            VIBERDEN_CB_FAULT
        }
        Err(_) => {
            // SAFETY: `out_lo` was checked non-null; zero-initialize on panic ([B5]).
            unsafe { out_lo.write(0) };
            // SAFETY: `out_hi` was checked non-null; zero-initialize on panic ([B5]).
            unsafe { out_hi.write(0) };
            // SAFETY: `out_fault` was checked non-null; zero-initialize on panic ([B5]).
            unsafe { out_fault.write(ViberdenMemoryFaultOut::default()) };
            VIBERDEN_CB_PANIC
        }
    }
}

/// Runs a fallible write-like trampoline, zeroing `out_fault` on panic (`[B5]`).
unsafe fn run_write_op<E: CpuEnv, F>(
    user_data: *mut c_void,
    out_fault: *mut ViberdenMemoryFaultOut,
    op: F,
) -> u32
where
    F: FnOnce(&mut E) -> Result<(), CpuMemoryFault>,
{
    if user_data.is_null() || out_fault.is_null() {
        // SAFETY: Any non-null out-pointer provided by the C caller is valid and writable.
        unsafe { write_if_non_null(out_fault, ViberdenMemoryFaultOut::default()) };
        return VIBERDEN_CB_PANIC;
    }

    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user_data` is non-null and points to the active `&mut E`.
        let env = unsafe { &mut *user_data.cast::<E>() };
        op(env)
    }));

    match result {
        Ok(Ok(())) => VIBERDEN_CB_OK,
        Ok(Err(fault)) => {
            // SAFETY: `out_fault` was checked non-null.
            unsafe { out_fault.write(ViberdenMemoryFaultOut::from(&fault)) };
            VIBERDEN_CB_FAULT
        }
        Err(_) => {
            // SAFETY: `out_fault` was checked non-null; zero-initialize on panic ([B5]).
            unsafe { out_fault.write(ViberdenMemoryFaultOut::default()) };
            VIBERDEN_CB_PANIC
        }
    }
}

/// Runs a fallible exclusive-write trampoline, zeroing `out_ok` on fault/panic and `out_fault` on
/// panic (`[B5]`).
unsafe fn run_write_exclusive<E: CpuEnv, F>(
    user_data: *mut c_void,
    out_ok: *mut u8,
    out_fault: *mut ViberdenMemoryFaultOut,
    op: F,
) -> u32
where
    F: FnOnce(&mut E) -> Result<bool, CpuMemoryFault>,
{
    // SAFETY: Delegates directly to `run_read_scalar` with `u8::from(committed)` (`0` or `1`).
    unsafe { run_read_scalar::<E, _, _>(user_data, out_ok, out_fault, |env| op(env).map(u8::from)) }
}

/// Runs an infallible query trampoline writing `T`, zeroing `out_val` on panic (`[B5]`).
unsafe fn run_query<E: CpuEnv, T: Copy + Default, F>(
    user_data: *mut c_void,
    out_val: *mut T,
    op: F,
) -> u32
where
    F: FnOnce(&E) -> T,
{
    if user_data.is_null() || out_val.is_null() {
        // SAFETY: Any non-null out-pointer provided by the C caller is valid and writable.
        unsafe { write_if_non_null(out_val, T::default()) };
        return VIBERDEN_CB_PANIC;
    }

    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user_data` is non-null and points to the active `&mut E`.
        let env = unsafe { &*user_data.cast::<E>() };
        op(env)
    }));

    if let Ok(val) = result {
        // SAFETY: `out_val` was checked non-null.
        unsafe { out_val.write(val) };
        VIBERDEN_CB_OK
    } else {
        // SAFETY: `out_val` was checked non-null; zero-initialize on panic ([B5]).
        unsafe { out_val.write(T::default()) };
        VIBERDEN_CB_PANIC
    }
}

/// Runs an infallible void trampoline catching panics (`[B5]`).
unsafe fn run_void<E: CpuEnv, F>(user_data: *mut c_void, op: F) -> u32
where
    F: FnOnce(&mut E),
{
    if user_data.is_null() {
        return VIBERDEN_CB_PANIC;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user_data` is non-null and points to the active `&mut E`.
        let env = unsafe { &mut *user_data.cast::<E>() };
        op(env);
    }));
    match result {
        Ok(()) => VIBERDEN_CB_OK,
        Err(_) => VIBERDEN_CB_PANIC,
    }
}

unsafe extern "C" fn cb_read_8<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    out_val: *mut u8,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts for `user_data`, `out_val`, `out_fault`.
    unsafe {
        run_read_scalar::<E, _, _>(user_data, out_val, out_fault, |e| {
            e.read_u8(GuestVAddr::new(vaddr))
        })
    }
}

unsafe extern "C" fn cb_read_16<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    out_val: *mut u16,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_read_scalar::<E, _, _>(user_data, out_val, out_fault, |e| {
            e.read_u16(GuestVAddr::new(vaddr))
        })
    }
}

unsafe extern "C" fn cb_read_32<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    out_val: *mut u32,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_read_scalar::<E, _, _>(user_data, out_val, out_fault, |e| {
            e.read_u32(GuestVAddr::new(vaddr))
        })
    }
}

unsafe extern "C" fn cb_read_64<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    out_val: *mut u64,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_read_scalar::<E, _, _>(user_data, out_val, out_fault, |e| {
            e.read_u64(GuestVAddr::new(vaddr))
        })
    }
}

unsafe extern "C" fn cb_read_128<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    out_lo: *mut u64,
    out_hi: *mut u64,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_read_128::<E, _>(user_data, out_lo, out_hi, out_fault, |e| {
            e.read_u128(GuestVAddr::new(vaddr))
        })
    }
}

unsafe extern "C" fn cb_read_code<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    out_opcode: *mut u32,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_read_scalar::<E, _, _>(user_data, out_opcode, out_fault, |e| {
            e.read_code(GuestVAddr::new(vaddr))
        })
    }
}

unsafe extern "C" fn cb_read_exclusive_8<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    out_val: *mut u8,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_read_scalar::<E, _, _>(user_data, out_val, out_fault, |e| {
            e.read_exclusive_u8(GuestVAddr::new(vaddr))
        })
    }
}

unsafe extern "C" fn cb_read_exclusive_16<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    out_val: *mut u16,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_read_scalar::<E, _, _>(user_data, out_val, out_fault, |e| {
            e.read_exclusive_u16(GuestVAddr::new(vaddr))
        })
    }
}

unsafe extern "C" fn cb_read_exclusive_32<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    out_val: *mut u32,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_read_scalar::<E, _, _>(user_data, out_val, out_fault, |e| {
            e.read_exclusive_u32(GuestVAddr::new(vaddr))
        })
    }
}

unsafe extern "C" fn cb_read_exclusive_64<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    out_val: *mut u64,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_read_scalar::<E, _, _>(user_data, out_val, out_fault, |e| {
            e.read_exclusive_u64(GuestVAddr::new(vaddr))
        })
    }
}

unsafe extern "C" fn cb_read_exclusive_128<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    out_lo: *mut u64,
    out_hi: *mut u64,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_read_128::<E, _>(user_data, out_lo, out_hi, out_fault, |e| {
            e.read_exclusive_u128(GuestVAddr::new(vaddr))
        })
    }
}

unsafe extern "C" fn cb_write_8<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    val: u8,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_write_op::<E, _>(user_data, out_fault, |e| {
            e.write_u8(GuestVAddr::new(vaddr), val)
        })
    }
}

unsafe extern "C" fn cb_write_16<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    val: u16,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_write_op::<E, _>(user_data, out_fault, |e| {
            e.write_u16(GuestVAddr::new(vaddr), val)
        })
    }
}

unsafe extern "C" fn cb_write_32<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    val: u32,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_write_op::<E, _>(user_data, out_fault, |e| {
            e.write_u32(GuestVAddr::new(vaddr), val)
        })
    }
}

unsafe extern "C" fn cb_write_64<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    val: u64,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_write_op::<E, _>(user_data, out_fault, |e| {
            e.write_u64(GuestVAddr::new(vaddr), val)
        })
    }
}

unsafe extern "C" fn cb_write_128<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    lo: u64,
    hi: u64,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    let val = u128_from_le_u64_pair([lo, hi]);
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_write_op::<E, _>(user_data, out_fault, |e| {
            e.write_u128(GuestVAddr::new(vaddr), val)
        })
    }
}

unsafe extern "C" fn cb_write_exclusive_8<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    val: u8,
    expected: u8,
    out_ok: *mut u8,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_write_exclusive::<E, _>(user_data, out_ok, out_fault, |e| {
            e.write_exclusive_u8(GuestVAddr::new(vaddr), val, expected)
        })
    }
}

unsafe extern "C" fn cb_write_exclusive_16<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    val: u16,
    expected: u16,
    out_ok: *mut u8,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_write_exclusive::<E, _>(user_data, out_ok, out_fault, |e| {
            e.write_exclusive_u16(GuestVAddr::new(vaddr), val, expected)
        })
    }
}

unsafe extern "C" fn cb_write_exclusive_32<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    val: u32,
    expected: u32,
    out_ok: *mut u8,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_write_exclusive::<E, _>(user_data, out_ok, out_fault, |e| {
            e.write_exclusive_u32(GuestVAddr::new(vaddr), val, expected)
        })
    }
}

unsafe extern "C" fn cb_write_exclusive_64<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    val: u64,
    expected: u64,
    out_ok: *mut u8,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_write_exclusive::<E, _>(user_data, out_ok, out_fault, |e| {
            e.write_exclusive_u64(GuestVAddr::new(vaddr), val, expected)
        })
    }
}

unsafe extern "C" fn cb_write_exclusive_128<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    val_lo: u64,
    val_hi: u64,
    exp_lo: u64,
    exp_hi: u64,
    out_ok: *mut u8,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    let val = u128_from_le_u64_pair([val_lo, val_hi]);
    let expected = u128_from_le_u64_pair([exp_lo, exp_hi]);
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_write_exclusive::<E, _>(user_data, out_ok, out_fault, |e| {
            e.write_exclusive_u128(GuestVAddr::new(vaddr), val, expected)
        })
    }
}

unsafe extern "C" fn cb_clear_exclusive<E: CpuEnv>(user_data: *mut c_void) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe { run_void::<E, _>(user_data, CpuEnv::clear_exclusive) }
}

unsafe extern "C" fn cb_is_read_only_memory<E: CpuEnv>(
    user_data: *mut c_void,
    vaddr: u64,
    out_is_ro: *mut u8,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_query::<E, _, _>(user_data, out_is_ro, |e| {
            u8::from(e.is_read_only_memory(GuestVAddr::new(vaddr)))
        })
    }
}

unsafe extern "C" fn cb_data_cache_op<E: CpuEnv>(
    user_data: *mut c_void,
    raw_op: u32,
    value: u64,
    out_fault: *mut ViberdenMemoryFaultOut,
) -> u32 {
    let Ok(op) = data_cache_op_from_raw(raw_op) else {
        // SAFETY: Any non-null `out_fault` provided by the C caller is valid and writable.
        unsafe { write_if_non_null(out_fault, ViberdenMemoryFaultOut::default()) };
        return VIBERDEN_CB_PANIC;
    };
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_write_op::<E, _>(user_data, out_fault, |e| {
            e.data_cache_op(op, GuestVAddr::new(value))
        })
    }
}

unsafe extern "C" fn cb_instruction_cache_op<E: CpuEnv>(
    user_data: *mut c_void,
    raw_op: u32,
    value: u64,
) -> u32 {
    let Ok(op) = instruction_cache_op_from_raw(raw_op) else {
        return VIBERDEN_CB_PANIC;
    };
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe {
        run_void::<E, _>(user_data, |e| {
            e.instruction_cache_op(op, GuestVAddr::new(value));
        })
    }
}

unsafe extern "C" fn cb_isb_raised<E: CpuEnv>(user_data: *mut c_void) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe { run_void::<E, _>(user_data, CpuEnv::instruction_barrier) }
}

unsafe extern "C" fn cb_add_ticks<E: CpuEnv>(user_data: *mut c_void, ticks: u64) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe { run_void::<E, _>(user_data, |e| e.add_ticks(ticks)) }
}

unsafe extern "C" fn cb_get_ticks_remaining<E: CpuEnv>(
    user_data: *mut c_void,
    out_ticks: *mut u64,
) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe { run_query::<E, _, _>(user_data, out_ticks, CpuEnv::ticks_remaining) }
}

unsafe extern "C" fn cb_get_cntpct<E: CpuEnv>(user_data: *mut c_void, out_cntpct: *mut u64) -> u32 {
    // SAFETY: Caller upholds C ABI v1 pointer contracts.
    unsafe { run_query::<E, _, _>(user_data, out_cntpct, CpuEnv::cntpct_el0) }
}

/// Builds the complete 29-callback `ViberdenDynarmicCallbacks` table monomorphized directly to
/// concrete environment `E: CpuEnv` with zero `dyn CpuEnv` dispatch (`R1`, `[D-1.0.3c]`).
#[must_use]
pub fn build_callbacks<E: CpuEnv>() -> ViberdenDynarmicCallbacks {
    ViberdenDynarmicCallbacks {
        abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
        struct_size: 240,
        memory_read_8: Some(cb_read_8::<E>),
        memory_read_16: Some(cb_read_16::<E>),
        memory_read_32: Some(cb_read_32::<E>),
        memory_read_64: Some(cb_read_64::<E>),
        memory_read_128: Some(cb_read_128::<E>),
        memory_read_code: Some(cb_read_code::<E>),
        memory_read_exclusive_8: Some(cb_read_exclusive_8::<E>),
        memory_read_exclusive_16: Some(cb_read_exclusive_16::<E>),
        memory_read_exclusive_32: Some(cb_read_exclusive_32::<E>),
        memory_read_exclusive_64: Some(cb_read_exclusive_64::<E>),
        memory_read_exclusive_128: Some(cb_read_exclusive_128::<E>),
        memory_write_8: Some(cb_write_8::<E>),
        memory_write_16: Some(cb_write_16::<E>),
        memory_write_32: Some(cb_write_32::<E>),
        memory_write_64: Some(cb_write_64::<E>),
        memory_write_128: Some(cb_write_128::<E>),
        memory_write_exclusive_8: Some(cb_write_exclusive_8::<E>),
        memory_write_exclusive_16: Some(cb_write_exclusive_16::<E>),
        memory_write_exclusive_32: Some(cb_write_exclusive_32::<E>),
        memory_write_exclusive_64: Some(cb_write_exclusive_64::<E>),
        memory_write_exclusive_128: Some(cb_write_exclusive_128::<E>),
        memory_clear_exclusive: Some(cb_clear_exclusive::<E>),
        is_read_only_memory: Some(cb_is_read_only_memory::<E>),
        data_cache_op: Some(cb_data_cache_op::<E>),
        instruction_cache_op: Some(cb_instruction_cache_op::<E>),
        isb_raised: Some(cb_isb_raised::<E>),
        add_ticks: Some(cb_add_ticks::<E>),
        get_ticks_remaining: Some(cb_get_ticks_remaining::<E>),
        get_cntpct: Some(cb_get_cntpct::<E>),
    }
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use viberden_types::addr::ByteLen;
    use viberden_types::cpu::{DataCacheOp, InstructionCacheOp, MemoryAccessKind, MemoryFaultKind};

    use super::*;
    use crate::abi::{
        VIBERDEN_DC_ZERO_BY_VA, VIBERDEN_IC_INVALIDATE_BY_VA_TO_POU, validate_callbacks,
    };

    #[derive(Default)]
    struct TestEnv {
        fail_with: Option<CpuMemoryFault>,
        panic_on_call: bool,
        last_written_u128: u128,
        exclusive_armed: bool,
        clear_exclusive_count: u32,
        isb_count: u32,
        ticks_added: u64,
        ticks_remaining: u64,
        cntpct: u64,
        read_only: bool,
        last_dc: Option<(DataCacheOp, GuestVAddr)>,
        last_ic: Option<(InstructionCacheOp, GuestVAddr)>,
    }

    impl TestEnv {
        fn check_mode(&self) -> Result<(), CpuMemoryFault> {
            assert!(!self.panic_on_call, "simulated CpuEnv panic");
            if let Some(fault) = self.fail_with {
                return Err(fault);
            }
            Ok(())
        }
    }

    impl CpuEnv for TestEnv {
        fn read_code(&mut self, _: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.check_mode()?;
            Ok(0xD503_201F)
        }
        fn read_u8(&mut self, _: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            self.check_mode()?;
            Ok(0xAB)
        }
        fn read_u16(&mut self, _: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            self.check_mode()?;
            Ok(0xBEEF)
        }
        fn read_u32(&mut self, _: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.check_mode()?;
            Ok(0xCAFE_BABE)
        }
        fn read_u64(&mut self, _: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            self.check_mode()?;
            Ok(0x0123_4567_89AB_CDEF)
        }
        fn read_u128(&mut self, _: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            self.check_mode()?;
            Ok((0xFEDC_BA98_7654_3210_u128 << 64) | 0x0123_4567_89AB_CDEF_u128)
        }
        fn write_u8(&mut self, _: GuestVAddr, val: u8) -> Result<(), CpuMemoryFault> {
            self.check_mode()?;
            self.last_written_u128 = u128::from(val);
            Ok(())
        }
        fn write_u16(&mut self, _: GuestVAddr, val: u16) -> Result<(), CpuMemoryFault> {
            self.check_mode()?;
            self.last_written_u128 = u128::from(val);
            Ok(())
        }
        fn write_u32(&mut self, _: GuestVAddr, val: u32) -> Result<(), CpuMemoryFault> {
            self.check_mode()?;
            self.last_written_u128 = u128::from(val);
            Ok(())
        }
        fn write_u64(&mut self, _: GuestVAddr, val: u64) -> Result<(), CpuMemoryFault> {
            self.check_mode()?;
            self.last_written_u128 = u128::from(val);
            Ok(())
        }
        fn write_u128(&mut self, _: GuestVAddr, val: u128) -> Result<(), CpuMemoryFault> {
            self.check_mode()?;
            self.last_written_u128 = val;
            Ok(())
        }
        fn read_exclusive_u8(&mut self, a: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            self.exclusive_armed = true;
            self.read_u8(a)
        }
        fn read_exclusive_u16(&mut self, a: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            self.exclusive_armed = true;
            self.read_u16(a)
        }
        fn read_exclusive_u32(&mut self, a: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.exclusive_armed = true;
            self.read_u32(a)
        }
        fn read_exclusive_u64(&mut self, a: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            self.exclusive_armed = true;
            self.read_u64(a)
        }
        fn read_exclusive_u128(&mut self, a: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            self.exclusive_armed = true;
            self.read_u128(a)
        }
        fn write_exclusive_u8(
            &mut self,
            _: GuestVAddr,
            val: u8,
            expected: u8,
        ) -> Result<bool, CpuMemoryFault> {
            self.check_mode()?;
            if !self.exclusive_armed || expected != 0xAB {
                return Ok(false);
            }
            self.last_written_u128 = u128::from(val);
            Ok(true)
        }
        fn write_exclusive_u16(
            &mut self,
            _: GuestVAddr,
            val: u16,
            expected: u16,
        ) -> Result<bool, CpuMemoryFault> {
            self.check_mode()?;
            if !self.exclusive_armed || expected != 0xBEEF {
                return Ok(false);
            }
            self.last_written_u128 = u128::from(val);
            Ok(true)
        }
        fn write_exclusive_u32(
            &mut self,
            _: GuestVAddr,
            val: u32,
            expected: u32,
        ) -> Result<bool, CpuMemoryFault> {
            self.check_mode()?;
            if !self.exclusive_armed || expected != 0xCAFE_BABE {
                return Ok(false);
            }
            self.last_written_u128 = u128::from(val);
            Ok(true)
        }
        fn write_exclusive_u64(
            &mut self,
            _: GuestVAddr,
            val: u64,
            expected: u64,
        ) -> Result<bool, CpuMemoryFault> {
            self.check_mode()?;
            if !self.exclusive_armed || expected != 0x0123_4567_89AB_CDEF {
                return Ok(false);
            }
            self.last_written_u128 = u128::from(val);
            Ok(true)
        }
        fn write_exclusive_u128(
            &mut self,
            _: GuestVAddr,
            val: u128,
            expected: u128,
        ) -> Result<bool, CpuMemoryFault> {
            self.check_mode()?;
            let want = (0xFEDC_BA98_7654_3210_u128 << 64) | 0x0123_4567_89AB_CDEF_u128;
            if !self.exclusive_armed || expected != want {
                return Ok(false);
            }
            self.last_written_u128 = val;
            Ok(true)
        }
        fn clear_exclusive(&mut self) {
            assert!(!self.panic_on_call, "simulated clear_exclusive panic");
            self.exclusive_armed = false;
            self.clear_exclusive_count = self.clear_exclusive_count.saturating_add(1);
        }
        fn instruction_barrier(&mut self) {
            assert!(!self.panic_on_call, "simulated isb panic");
            self.isb_count = self.isb_count.saturating_add(1);
        }
        fn data_cache_op(
            &mut self,
            op: DataCacheOp,
            addr: GuestVAddr,
        ) -> Result<(), CpuMemoryFault> {
            self.check_mode()?;
            self.last_dc = Some((op, addr));
            Ok(())
        }
        fn instruction_cache_op(&mut self, op: InstructionCacheOp, addr: GuestVAddr) {
            assert!(!self.panic_on_call, "simulated ic panic");
            self.last_ic = Some((op, addr));
        }
        fn add_ticks(&mut self, ticks: u64) {
            assert!(!self.panic_on_call, "simulated add_ticks panic");
            self.ticks_added = self.ticks_added.saturating_add(ticks);
        }
        fn ticks_remaining(&self) -> u64 {
            assert!(!self.panic_on_call, "simulated ticks_remaining panic");
            self.ticks_remaining
        }
        fn cntpct_el0(&self) -> u64 {
            assert!(!self.panic_on_call, "simulated cntpct panic");
            self.cntpct
        }
        fn cntfrq_el0(&self) -> u32 {
            19_200_000
        }
        fn is_read_only_memory(&self, _: GuestVAddr) -> bool {
            assert!(!self.panic_on_call, "simulated is_ro panic");
            self.read_only
        }
    }

    #[test]
    fn build_callbacks_passes_validation_and_dispatches_reads_and_writes() {
        let cb = build_callbacks::<TestEnv>();
        assert_eq!(validate_callbacks(&cb), Ok(()));

        let mut env = TestEnv::default();
        let ud = ptr::from_mut(&mut env).cast::<c_void>();
        let mut fault = ViberdenMemoryFaultOut::default();

        let (mut v8, mut v16, mut v32, mut v64, mut lo, mut hi, mut code) =
            (0_u8, 0_u16, 0_u32, 0_u64, 0_u64, 0_u64, 0_u32);
        // SAFETY: Valid pointers to stack variables and live `&mut TestEnv`.
        let r8 = unsafe { (cb.memory_read_8.unwrap())(ud, 0x10, &raw mut v8, &raw mut fault) };
        // SAFETY: Valid pointers.
        let r16 = unsafe { (cb.memory_read_16.unwrap())(ud, 0x10, &raw mut v16, &raw mut fault) };
        // SAFETY: Valid pointers.
        let r32 = unsafe { (cb.memory_read_32.unwrap())(ud, 0x10, &raw mut v32, &raw mut fault) };
        // SAFETY: Valid pointers.
        let r64 = unsafe { (cb.memory_read_64.unwrap())(ud, 0x10, &raw mut v64, &raw mut fault) };
        // SAFETY: Valid pointers.
        let r128 = unsafe {
            (cb.memory_read_128.unwrap())(ud, 0x10, &raw mut lo, &raw mut hi, &raw mut fault)
        };
        // SAFETY: Valid pointers.
        let rc = unsafe { (cb.memory_read_code.unwrap())(ud, 0x10, &raw mut code, &raw mut fault) };
        assert_eq!([r8, r16, r32, r64, r128, rc], [VIBERDEN_CB_OK; 6]);
        assert_eq!(
            (v8, v16, v32, v64, code),
            (
                0xAB,
                0xBEEF,
                0xCAFE_BABE,
                0x0123_4567_89AB_CDEF,
                0xD503_201F
            )
        );
        assert_eq!((lo, hi), (0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210));

        // SAFETY: Valid pointers.
        let w8 = unsafe { (cb.memory_write_8.unwrap())(ud, 0x20, 0x11, &raw mut fault) };
        // SAFETY: Valid pointers.
        let w16 = unsafe { (cb.memory_write_16.unwrap())(ud, 0x20, 0x2233, &raw mut fault) };
        // SAFETY: Valid pointers.
        let w32 = unsafe { (cb.memory_write_32.unwrap())(ud, 0x20, 0x4455_6677, &raw mut fault) };
        // SAFETY: Valid pointers.
        let w64 = unsafe { (cb.memory_write_64.unwrap())(ud, 0x20, 0x8899_AABB, &raw mut fault) };
        // SAFETY: Valid pointers.
        let w128 = unsafe { (cb.memory_write_128.unwrap())(ud, 0x20, 1, 2, &raw mut fault) };
        assert_eq!([w8, w16, w32, w64, w128], [VIBERDEN_CB_OK; 5]);
        assert_eq!(env.last_written_u128, (2_u128 << 64) | 1_u128);
    }

    #[test]
    fn callbacks_dispatch_cache_ops_timers_and_read_only_hint() {
        let cb = build_callbacks::<TestEnv>();
        let mut env = TestEnv {
            ticks_remaining: 42,
            cntpct: 9001,
            read_only: true,
            ..TestEnv::default()
        };
        let ud = ptr::from_mut(&mut env).cast::<c_void>();
        let mut fault = ViberdenMemoryFaultOut::default();
        let (mut is_ro, mut ticks, mut cnt) = (0_u8, 0_u64, 0_u64);

        // SAFETY: Valid pointers.
        let s1 = unsafe { (cb.is_read_only_memory.unwrap())(ud, 0x10, &raw mut is_ro) };
        // SAFETY: Valid pointers.
        let s2 = unsafe {
            (cb.data_cache_op.unwrap())(ud, VIBERDEN_DC_ZERO_BY_VA, 0x400, &raw mut fault)
        };
        // SAFETY: Valid pointers.
        let s3 = unsafe {
            (cb.instruction_cache_op.unwrap())(ud, VIBERDEN_IC_INVALIDATE_BY_VA_TO_POU, 0x800)
        };
        // SAFETY: Valid pointers.
        let s4 = unsafe { (cb.isb_raised.unwrap())(ud) };
        // SAFETY: Valid pointers.
        let s5 = unsafe { (cb.add_ticks.unwrap())(ud, 7) };
        // SAFETY: Valid pointers.
        let s6 = unsafe { (cb.get_ticks_remaining.unwrap())(ud, &raw mut ticks) };
        // SAFETY: Valid pointers.
        let s7 = unsafe { (cb.get_cntpct.unwrap())(ud, &raw mut cnt) };
        assert_eq!([s1, s2, s3, s4, s5, s6, s7], [VIBERDEN_CB_OK; 7]);
        assert_eq!((is_ro, ticks, cnt), (1, 42, 9001));
        assert_eq!(
            env.last_dc,
            Some((DataCacheOp::ZeroByVa, GuestVAddr::new(0x400)))
        );
        assert_eq!(
            env.last_ic,
            Some((
                InstructionCacheOp::InvalidateByVaToPoU,
                GuestVAddr::new(0x800)
            ))
        );
        assert_eq!(env.isb_count, 1);
        assert_eq!(env.ticks_added, 7);
    }

    #[test]
    fn exclusive_callbacks_delegate_reads_writes_and_clear() {
        let cb = build_callbacks::<TestEnv>();
        let mut env = TestEnv::default();
        let ud = ptr::from_mut(&mut env).cast::<c_void>();
        let mut fault = ViberdenMemoryFaultOut::default();

        let (mut v8, mut v16, mut v32, mut v64, mut lo, mut hi, mut ok) =
            (0_u8, 0_u16, 0_u32, 0_u64, 0_u64, 0_u64, 0_u8);
        // SAFETY: Valid pointers.
        let r8 =
            unsafe { (cb.memory_read_exclusive_8.unwrap())(ud, 0, &raw mut v8, &raw mut fault) };
        // SAFETY: Valid pointers.
        let r16 =
            unsafe { (cb.memory_read_exclusive_16.unwrap())(ud, 0, &raw mut v16, &raw mut fault) };
        // SAFETY: Valid pointers.
        let r32 =
            unsafe { (cb.memory_read_exclusive_32.unwrap())(ud, 0, &raw mut v32, &raw mut fault) };
        // SAFETY: Valid pointers.
        let r64 =
            unsafe { (cb.memory_read_exclusive_64.unwrap())(ud, 0, &raw mut v64, &raw mut fault) };
        // SAFETY: Valid pointers.
        let r128 = unsafe {
            (cb.memory_read_exclusive_128.unwrap())(ud, 0, &raw mut lo, &raw mut hi, &raw mut fault)
        };
        assert_eq!([r8, r16, r32, r64, r128], [VIBERDEN_CB_OK; 5]);
        assert_eq!(
            (v8, v16, v32, v64),
            (0xAB, 0xBEEF, 0xCAFE_BABE, 0x0123_4567_89AB_CDEF)
        );
        assert_eq!((lo, hi), (0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210));

        // SAFETY: Valid pointers.
        let w8 = unsafe {
            (cb.memory_write_exclusive_8.unwrap())(ud, 0, 1, 0xAB, &raw mut ok, &raw mut fault)
        };
        assert_eq!((w8, ok), (VIBERDEN_CB_OK, 1));
        // SAFETY: Valid pointers.
        let w16 = unsafe {
            (cb.memory_write_exclusive_16.unwrap())(ud, 0, 2, 0xBEEF, &raw mut ok, &raw mut fault)
        };
        assert_eq!((w16, ok), (VIBERDEN_CB_OK, 1));
        // SAFETY: Valid pointers.
        let w32 = unsafe {
            (cb.memory_write_exclusive_32.unwrap())(
                ud,
                0,
                3,
                0xCAFE_BABE,
                &raw mut ok,
                &raw mut fault,
            )
        };
        assert_eq!((w32, ok), (VIBERDEN_CB_OK, 1));
        // SAFETY: Valid pointers.
        let w64 = unsafe {
            (cb.memory_write_exclusive_64.unwrap())(
                ud,
                0,
                4,
                0x0123_4567_89AB_CDEF,
                &raw mut ok,
                &raw mut fault,
            )
        };
        assert_eq!((w64, ok), (VIBERDEN_CB_OK, 1));
        // SAFETY: Valid pointers.
        let w128 = unsafe {
            (cb.memory_write_exclusive_128.unwrap())(
                ud,
                0,
                5,
                6,
                0x0123_4567_89AB_CDEF,
                0xFEDC_BA98_7654_3210,
                &raw mut ok,
                &raw mut fault,
            )
        };
        assert_eq!((w128, ok), (VIBERDEN_CB_OK, 1));

        // CLREX disarms reservation so subsequent write_exclusive returns ok = 0.
        // SAFETY: Valid pointers.
        let clr = unsafe { (cb.memory_clear_exclusive.unwrap())(ud) };
        // SAFETY: Valid pointers.
        let after = unsafe {
            (cb.memory_write_exclusive_8.unwrap())(ud, 0, 9, 0xAB, &raw mut ok, &raw mut fault)
        };
        assert_eq!((clr, after, ok), (VIBERDEN_CB_OK, VIBERDEN_CB_OK, 0));
        assert_eq!(env.clear_exclusive_count, 1);
    }

    #[test]
    fn fault_zeros_value_out_params_and_populates_fault() {
        let cb = build_callbacks::<TestEnv>();
        let expected_fault = CpuMemoryFault {
            addr: GuestVAddr::new(0x5000),
            size: ByteLen::new(8),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Unmapped,
        };
        let mut env = TestEnv {
            fail_with: Some(expected_fault),
            ..TestEnv::default()
        };
        let ud = ptr::from_mut(&mut env).cast::<c_void>();

        let mut out_val = 0xDEAD_BEEF_CAFE_BABE_u64;
        let mut out_lo = 0xAAAA_u64;
        let mut out_hi = 0xBBBB_u64;
        let mut out_ok = 0xFF_u8;
        let mut out_fault = ViberdenMemoryFaultOut::default();

        // SAFETY: Valid pointers.
        let s1 = unsafe {
            (cb.memory_read_64.unwrap())(ud, 0x5000, &raw mut out_val, &raw mut out_fault)
        };
        assert_eq!((s1, out_val), (VIBERDEN_CB_FAULT, 0));
        assert_eq!(CpuMemoryFault::try_from(&out_fault), Ok(expected_fault));

        // SAFETY: Valid pointers.
        let s2 = unsafe {
            (cb.memory_read_128.unwrap())(
                ud,
                0x5000,
                &raw mut out_lo,
                &raw mut out_hi,
                &raw mut out_fault,
            )
        };
        assert_eq!((s2, out_lo, out_hi), (VIBERDEN_CB_FAULT, 0, 0));

        // SAFETY: Valid pointers.
        let s3 = unsafe {
            (cb.memory_write_exclusive_8.unwrap())(
                ud,
                0x5000,
                1,
                2,
                &raw mut out_ok,
                &raw mut out_fault,
            )
        };
        assert_eq!((s3, out_ok), (VIBERDEN_CB_FAULT, 0));

        // SAFETY: Valid pointers.
        let s4 = unsafe { (cb.memory_write_64.unwrap())(ud, 0x5000, 1, &raw mut out_fault) };
        assert_eq!(s4, VIBERDEN_CB_FAULT);
        assert_eq!(CpuMemoryFault::try_from(&out_fault), Ok(expected_fault));
    }

    #[test]
    fn panic_null_and_invalid_enum_zero_all_out_params_and_never_unwind() {
        let cb = build_callbacks::<TestEnv>();
        let expected_fault = CpuMemoryFault {
            addr: GuestVAddr::new(0x5000),
            size: ByteLen::new(8),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Unmapped,
        };
        let mut env = TestEnv {
            panic_on_call: true,
            ..TestEnv::default()
        };
        let ud = ptr::from_mut(&mut env).cast::<c_void>();

        let mut out_val = 0x1111_u64;
        let mut out_lo = 0x2222_u64;
        let mut out_hi = 0x3333_u64;
        let mut out_ticks = 0x5555_u64;
        let mut out_fault = ViberdenMemoryFaultOut::from(&expected_fault);

        // SAFETY: Valid pointers; panic inside CpuEnv is caught by catch_unwind.
        let p1 =
            unsafe { (cb.memory_read_64.unwrap())(ud, 0, &raw mut out_val, &raw mut out_fault) };
        assert_eq!(
            (p1, out_val, out_fault),
            (VIBERDEN_CB_PANIC, 0, ViberdenMemoryFaultOut::default())
        );

        out_fault = ViberdenMemoryFaultOut::from(&expected_fault);
        // SAFETY: Valid pointers.
        let p2 = unsafe {
            (cb.memory_read_128.unwrap())(
                ud,
                0,
                &raw mut out_lo,
                &raw mut out_hi,
                &raw mut out_fault,
            )
        };
        assert_eq!(
            (p2, out_lo, out_hi, out_fault),
            (VIBERDEN_CB_PANIC, 0, 0, ViberdenMemoryFaultOut::default())
        );

        out_fault = ViberdenMemoryFaultOut::from(&expected_fault);
        // SAFETY: Valid pointers.
        let p3 = unsafe { (cb.memory_write_64.unwrap())(ud, 0, 1, &raw mut out_fault) };
        assert_eq!(
            (p3, out_fault),
            (VIBERDEN_CB_PANIC, ViberdenMemoryFaultOut::default())
        );

        // SAFETY: Valid pointers.
        let p4 = unsafe { (cb.get_ticks_remaining.unwrap())(ud, &raw mut out_ticks) };
        // SAFETY: Valid pointers.
        let p5 = unsafe { (cb.isb_raised.unwrap())(ud) };
        assert_eq!(
            (p4, out_ticks, p5),
            (VIBERDEN_CB_PANIC, 0, VIBERDEN_CB_PANIC)
        );

        // Null user_data and invalid cache-op enums fail closed with zeroed out-params.
        out_val = 0x9999;
        out_fault = ViberdenMemoryFaultOut::from(&expected_fault);
        // SAFETY: Null user_data intentionally tested.
        let n1 = unsafe {
            (cb.memory_read_64.unwrap())(ptr::null_mut(), 0, &raw mut out_val, &raw mut out_fault)
        };
        assert_eq!(
            (n1, out_val, out_fault),
            (VIBERDEN_CB_PANIC, 0, ViberdenMemoryFaultOut::default())
        );

        out_lo = 7;
        out_hi = 8;
        out_fault = ViberdenMemoryFaultOut::from(&expected_fault);
        // SAFETY: Null user_data intentionally tested.
        let n2 = unsafe {
            (cb.memory_read_128.unwrap())(
                ptr::null_mut(),
                0,
                &raw mut out_lo,
                &raw mut out_hi,
                &raw mut out_fault,
            )
        };
        assert_eq!(
            (n2, out_lo, out_hi, out_fault),
            (VIBERDEN_CB_PANIC, 0, 0, ViberdenMemoryFaultOut::default())
        );

        out_fault = ViberdenMemoryFaultOut::from(&expected_fault);
        // SAFETY: Null user_data intentionally tested.
        let n3 = unsafe { (cb.memory_write_8.unwrap())(ptr::null_mut(), 0, 1, &raw mut out_fault) };
        assert_eq!(
            (n3, out_fault),
            (VIBERDEN_CB_PANIC, ViberdenMemoryFaultOut::default())
        );

        out_ticks = 99;
        // SAFETY: Null user_data intentionally tested.
        let n4 = unsafe { (cb.get_ticks_remaining.unwrap())(ptr::null_mut(), &raw mut out_ticks) };
        // SAFETY: Null user_data intentionally tested.
        let n5 = unsafe { (cb.isb_raised.unwrap())(ptr::null_mut()) };
        assert_eq!(
            (n4, out_ticks, n5),
            (VIBERDEN_CB_PANIC, 0, VIBERDEN_CB_PANIC)
        );

        out_fault = ViberdenMemoryFaultOut::from(&expected_fault);
        // SAFETY: Invalid raw DataCacheOp (0) intentionally tested.
        let e1 = unsafe { (cb.data_cache_op.unwrap())(ud, 0, 0, &raw mut out_fault) };
        // SAFETY: Invalid raw InstructionCacheOp (99) intentionally tested.
        let e2 = unsafe { (cb.instruction_cache_op.unwrap())(ud, 99, 0) };
        assert_eq!(
            (e1, out_fault, e2),
            (
                VIBERDEN_CB_PANIC,
                ViberdenMemoryFaultOut::default(),
                VIBERDEN_CB_PANIC
            )
        );
    }
}
