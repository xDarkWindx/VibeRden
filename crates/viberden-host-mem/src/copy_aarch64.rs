//! The accesses of the host to guest memory on `AArch64`.
//!
//! As on x86-64, one of a register's width is a single instruction, so nobody sees half of a value,
//! and it keeps its place among the others: whoever sees a semaphore that the host wrote also sees
//! what the host wrote before it. The processor gives neither for copies byte by byte.

use std::arch::asm;
use std::sync::atomic::AtomicU8;

/// Reads `len` bytes of guest memory at `src`.
///
/// # Safety
/// `src` is valid for reads and `dst` for writes of `len` bytes, and they do not overlap. No
/// reference to the bytes at `src` promises that they stay as they are.
pub(crate) unsafe fn read(src: *const u8, dst: *mut u8, len: usize) {
    macro_rules! one {
        ($load:literal, $store:literal, $value:literal) => {
            // SAFETY: By contract, for the size of the register.
            unsafe {
                asm!(
                    concat!($load, " ", $value, ", [{src}]"),
                    "dmb ishld",
                    concat!($store, " ", $value, ", [{dst}]"),
                    src = in(reg) src,
                    dst = in(reg) dst,
                    value = out(reg) _,
                    options(nostack, preserves_flags),
                );
            }
        };
    }
    match len {
        1 => one!("ldrb", "strb", "{value:w}"),
        2 => one!("ldrh", "strh", "{value:w}"),
        4 => one!("ldr", "str", "{value:w}"),
        8 => one!("ldr", "str", "{value:x}"),
        // SAFETY: The same contract.
        _ => unsafe { copy(src, dst, len) },
    }
}

/// Writes `len` bytes to guest memory at `dst`.
///
/// # Safety
/// As for [`read`], with `dst` in guest memory.
pub(crate) unsafe fn write(src: *const u8, dst: *mut u8, len: usize) {
    macro_rules! one {
        ($load:literal, $store:literal, $value:literal) => {
            // SAFETY: By contract, for the size of the register.
            unsafe {
                asm!(
                    concat!($load, " ", $value, ", [{src}]"),
                    "dmb ish",
                    concat!($store, " ", $value, ", [{dst}]"),
                    src = in(reg) src,
                    dst = in(reg) dst,
                    value = out(reg) _,
                    options(nostack, preserves_flags),
                );
            }
        };
    }
    match len {
        1 => one!("ldrb", "strb", "{value:w}"),
        2 => one!("ldrh", "strh", "{value:w}"),
        4 => one!("ldr", "str", "{value:w}"),
        8 => one!("ldr", "str", "{value:x}"),
        // SAFETY: The same contract.
        _ => unsafe { copy(src, dst, len) },
    }
}

/// # Safety
/// As for [`read`], with either side in guest memory.
unsafe fn copy(src: *const u8, dst: *mut u8, len: usize) {
    // SAFETY: By contract; every byte is read and written once.
    unsafe {
        asm!(
            "subs {len}, {len}, #64",
            "b.lo 3f",
            "2:",
            "ldp {a:q}, {b:q}, [{src}], #32",
            "ldp {c:q}, {d:q}, [{src}], #32",
            "stp {a:q}, {b:q}, [{dst}], #32",
            "stp {c:q}, {d:q}, [{dst}], #32",
            "subs {len}, {len}, #64",
            "b.hs 2b",
            // What is left is in the low bits.
            "3:",
            "tbz {len}, #5, 4f",
            "ldp {a:q}, {b:q}, [{src}], #32",
            "stp {a:q}, {b:q}, [{dst}], #32",
            "4:",
            "tbz {len}, #4, 5f",
            "ldr {a:q}, [{src}], #16",
            "str {a:q}, [{dst}], #16",
            "5:",
            "tbz {len}, #3, 6f",
            "ldr {a:d}, [{src}], #8",
            "str {a:d}, [{dst}], #8",
            "6:",
            "tbz {len}, #2, 7f",
            "ldr {a:s}, [{src}], #4",
            "str {a:s}, [{dst}], #4",
            "7:",
            "tbz {len}, #1, 8f",
            "ldr {a:h}, [{src}], #2",
            "str {a:h}, [{dst}], #2",
            "8:",
            "tbz {len}, #0, 9f",
            "ldr {a:b}, [{src}]",
            "str {a:b}, [{dst}]",
            "9:",
            src = inout(reg) src => _,
            dst = inout(reg) dst => _,
            len = inout(reg) len => _,
            a = out(vreg) _,
            b = out(vreg) _,
            c = out(vreg) _,
            d = out(vreg) _,
            options(nostack),
        );
    }
}

/// Exchanges the 16 bytes at `at` for `desired` if they are `expected`, in one step. `false` may
/// also mean that they changed at that moment.
///
/// # Safety
/// `at` is aligned to 16 bytes and valid for reads and writes of as many.
pub(crate) unsafe fn compare_exchange_16(
    at: *const AtomicU8,
    expected: [u8; 16],
    desired: [u8; 16],
) -> bool {
    let ([expected_low, expected_high], [low, high]) = (halves(expected), halves(desired));
    let failed: u32;
    // SAFETY: By contract. The pair is written only if nobody wrote there since it was read.
    unsafe {
        asm!(
            "2:",
            "ldaxp {old_low}, {old_high}, [{at}]",
            "mov {failed:w}, #1",
            "cmp {old_low}, {expected_low}",
            "ccmp {old_high}, {expected_high}, #0, eq",
            "b.ne 3f",
            "stlxp {failed:w}, {low}, {high}, [{at}]",
            "cbnz {failed:w}, 2b",
            "3:",
            "clrex",
            at = in(reg) at,
            expected_low = in(reg) expected_low,
            expected_high = in(reg) expected_high,
            low = in(reg) low,
            high = in(reg) high,
            old_low = out(reg) _,
            old_high = out(reg) _,
            failed = out(reg) failed,
            options(nostack),
        );
    }
    failed == 0
}

/// The halves of 16 bytes, in the order of their addresses.
fn halves(bytes: [u8; 16]) -> [u64; 2] {
    let (halves, _) = bytes.as_chunks::<8>();
    let half = |at: usize| (halves.get(at)).map_or(0, |half| u64::from_ne_bytes(*half));
    [half(0), half(1)]
}
