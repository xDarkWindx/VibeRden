//! Real-JIT (`viberden_dynarmic_base`) integration and regression proofs (`1.2.1b`).
//!
//! All tests load `viberden_dynarmic_base` exclusively through [`crate::process_image_registry()`]
//! (`[D3]`) so the real JIT image (with OS exception/signal tables) remains mapped for process life.

use std::collections::BTreeMap;

use viberden_types::addr::{ByteLen, GuestVAddr};
use viberden_types::cpu::{
    ActiveInterrupts, CpuContext, CpuCore, CpuEnv, CpuInterruptHandle, CpuMemoryFault, DataCacheOp,
    Fpcr, Fpsr, HaltReason, InstructionCacheOp, InternalFaultKind, InterruptMask, MemoryAccessKind,
    MemoryFaultKind,
};

#[cfg(windows)]
use crate::abi::FastmemFaultSiteMode;
use crate::abi::{
    CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD, CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS,
    CONFIG_FLAG_HOOK_DATA_CACHE_OPS, CoreExecutionMode, DynarmicImageKind,
    VIBERDEN_DYNARMIC_ABI_VERSION, ViberdenCpuConfig,
};
use crate::{
    DynarmicA64, DynarmicCoreError, ExclusiveMonitor, LoadedDynarmicImage, base_library_path,
    process_image_registry,
};

mod cold_blocks;
#[cfg(windows)]
mod copy_faults;
#[cfg(windows)]
mod guest_ram;

const CNTFRQ_DEFAULT: u32 = 19_200_000;
const HOST_FEATURE_AVX512F: u64 = 1 << 5;
const HOST_FEATURE_FMA: u64 = 1 << 14;

fn load_real_base_image() -> LoadedDynarmicImage {
    process_image_registry()
        .load_from_path(DynarmicImageKind::Base, base_library_path())
        .expect("viberden_dynarmic_base must load and pass C ABI v1 handshake")
}

/// The process registry holds one kind of image, the base one in these tests.
fn load_real_fast_image() -> LoadedDynarmicImage {
    static FAST_IMAGE: crate::ImageRegistry = crate::ImageRegistry::new();
    FAST_IMAGE
        .load_from_path(DynarmicImageKind::Fast, crate::fast_library_path())
        .expect("viberden_dynarmic_fast must load and pass C ABI v1 handshake")
}

fn base_config(monitor: &ExclusiveMonitor, extra_flags: u32) -> ViberdenCpuConfig {
    ViberdenCpuConfig {
        abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
        struct_size: 80,
        cntfrq_el0: CNTFRQ_DEFAULT,
        address_space_bits: 36,
        fastmem_address_space_bits: 0,
        code_cache_size: 16 * 1024 * 1024,
        processor_id: 0,
        processor_count: monitor.processor_count(),
        exclusive_monitor: monitor.raw_ptr(),
        fastmem_arena_ptr: std::ptr::null_mut(),
        fastmem_arena_size: 0,
        cpu_jit_off_mask: 0,
        host_feature_mask: 0,
        enable_cycle_counting: 1,
        check_halt_on_memory_access: 1,
        detect_misaligned_vaddr: 0,
        fastmem_fault_site_mode: 0,
        config_flags: CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD | extra_flags,
    }
}

#[derive(Clone, Copy)]
struct PagePerms {
    read: bool,
    write: bool,
    exec: bool,
}

impl PagePerms {
    const RWX: Self = Self {
        read: true,
        write: true,
        exec: true,
    };
    const RW: Self = Self {
        read: true,
        write: true,
        exec: false,
    };
    const RO: Self = Self {
        read: true,
        write: false,
        exec: false,
    };
}

struct Page {
    perms: PagePerms,
    data: [u8; 4096],
}

impl Page {
    fn new(perms: PagePerms) -> Self {
        Self {
            perms,
            data: [0; 4096],
        }
    }
}

struct TestJitEnv {
    pages: BTreeMap<u64, Page>,
    ticks_remaining: u64,
    ticks_added: u64,
    panic_on_read_addr: Option<u64>,
    panic_on_dc_zva: bool,
    exclusive_reservation: Option<(u64, u64)>,
    fail_next_write_exclusives: u32,
    write_exclusive_attempts: u32,
    interrupt_after_write_exclusive_attempts: Option<(u32, CpuInterruptHandle, InterruptMask)>,
    clear_exclusive_calls: u32,
    write_u128_calls: u64,
    ic_ops: Vec<(InstructionCacheOp, GuestVAddr)>,
    cntpct_value: u64,
}

impl TestJitEnv {
    fn new(ticks: u64) -> Self {
        Self {
            pages: BTreeMap::new(),
            ticks_remaining: ticks,
            ticks_added: 0,
            panic_on_read_addr: None,
            panic_on_dc_zva: false,
            exclusive_reservation: None,
            fail_next_write_exclusives: 0,
            write_exclusive_attempts: 0,
            interrupt_after_write_exclusive_attempts: None,
            clear_exclusive_calls: 0,
            write_u128_calls: 0,
            ic_ops: Vec::new(),
            cntpct_value: 0,
        }
    }

    fn map_page(&mut self, page_base: u64, perms: PagePerms) {
        self.pages.insert(page_base & !0xFFF, Page::new(perms));
    }

    fn set_perms(&mut self, page_base: u64, perms: PagePerms) {
        if let Some(p) = self.pages.get_mut(&(page_base & !0xFFF)) {
            p.perms = perms;
        }
    }

    fn write_insns(&mut self, start_va: u64, insns: &[u32]) {
        for (i, &word) in insns.iter().enumerate() {
            let va = start_va.wrapping_add((i as u64).wrapping_mul(4));
            self.write_raw_bytes(va, &word.to_le_bytes());
        }
    }

    fn write_raw_bytes(&mut self, va: u64, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            let addr = va.wrapping_add(i as u64);
            let page_base = addr & !0xFFF;
            let off = usize::try_from(addr & 0xFFF).unwrap();
            let page = self
                .pages
                .get_mut(&page_base)
                .expect("write_raw_bytes target page must be mapped");
            page.data[off] = b;
        }
    }

    fn read_raw_u64(&self, va: u64) -> u64 {
        let mut buf = [0_u8; 8];
        for (i, slot) in buf.iter_mut().enumerate() {
            let addr = va.wrapping_add(i as u64);
            let page = self.pages.get(&(addr & !0xFFF)).unwrap();
            *slot = page.data[usize::try_from(addr & 0xFFF).unwrap()];
        }
        u64::from_le_bytes(buf)
    }

    fn read_checked(
        &self,
        addr: GuestVAddr,
        len: usize,
        exec: bool,
    ) -> Result<Vec<u8>, CpuMemoryFault> {
        let access = if exec {
            MemoryAccessKind::Execute
        } else {
            MemoryAccessKind::Read
        };
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let va = addr.get().wrapping_add(i as u64);
            let Some(page) = self.pages.get(&(va & !0xFFF)) else {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(len as u64),
                    access,
                    kind: MemoryFaultKind::Unmapped,
                });
            };
            let allowed = if exec {
                page.perms.exec
            } else {
                page.perms.read
            };
            if !allowed {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(len as u64),
                    access,
                    kind: MemoryFaultKind::PermissionDenied,
                });
            }
            out.push(page.data[usize::try_from(va & 0xFFF).unwrap()]);
        }
        Ok(out)
    }

    fn write_checked(&mut self, addr: GuestVAddr, bytes: &[u8]) -> Result<(), CpuMemoryFault> {
        // Validate all bytes before mutating so faults are atomic.
        for i in 0..bytes.len() {
            let va = addr.get().wrapping_add(i as u64);
            let Some(page) = self.pages.get(&(va & !0xFFF)) else {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(bytes.len() as u64),
                    access: MemoryAccessKind::Write,
                    kind: MemoryFaultKind::Unmapped,
                });
            };
            if !page.perms.write {
                return Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(bytes.len() as u64),
                    access: MemoryAccessKind::Write,
                    kind: MemoryFaultKind::PermissionDenied,
                });
            }
        }
        for (i, &b) in bytes.iter().enumerate() {
            let va = addr.get().wrapping_add(i as u64);
            let page = self.pages.get_mut(&(va & !0xFFF)).unwrap();
            page.data[usize::try_from(va & 0xFFF).unwrap()] = b;
        }
        Ok(())
    }
}

impl CpuEnv for TestJitEnv {
    fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        let b = self.read_checked(addr, 4, true)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        assert!(
            self.panic_on_read_addr != Some(addr.get()),
            "injected panic on read_u8"
        );
        Ok(self.read_checked(addr, 1, false)?[0])
    }

    fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        assert!(
            self.panic_on_read_addr != Some(addr.get()),
            "injected panic on read_u16"
        );
        let b = self.read_checked(addr, 2, false)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        assert!(
            self.panic_on_read_addr != Some(addr.get()),
            "injected panic on read_u32"
        );
        let b = self.read_checked(addr, 4, false)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        assert!(
            self.panic_on_read_addr != Some(addr.get()),
            "injected panic on read_u64"
        );
        let b = self.read_checked(addr, 8, false)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        let b = self.read_checked(addr, 16, false)?;
        Ok(u128::from_le_bytes(b.try_into().unwrap()))
    }

    fn write_u8(&mut self, addr: GuestVAddr, val: u8) -> Result<(), CpuMemoryFault> {
        self.write_checked(addr, &[val])
    }

    fn write_u16(&mut self, addr: GuestVAddr, val: u16) -> Result<(), CpuMemoryFault> {
        self.write_checked(addr, &val.to_le_bytes())
    }

    fn write_u32(&mut self, addr: GuestVAddr, val: u32) -> Result<(), CpuMemoryFault> {
        self.write_checked(addr, &val.to_le_bytes())
    }

    fn write_u64(&mut self, addr: GuestVAddr, val: u64) -> Result<(), CpuMemoryFault> {
        self.write_checked(addr, &val.to_le_bytes())
    }

    fn write_u128(&mut self, addr: GuestVAddr, val: u128) -> Result<(), CpuMemoryFault> {
        self.write_u128_calls = self.write_u128_calls.saturating_add(1);
        self.write_checked(addr, &val.to_le_bytes())
    }

    fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        let v = self.read_u8(addr)?;
        self.exclusive_reservation = Some((addr.get(), 1));
        Ok(v)
    }

    fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        CpuMemoryFault::check_atomic(addr, 2, MemoryAccessKind::Read)?;
        let v = self.read_u16(addr)?;
        self.exclusive_reservation = Some((addr.get(), 2));
        Ok(v)
    }

    fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        CpuMemoryFault::check_atomic(addr, 4, MemoryAccessKind::Read)?;
        let v = self.read_u32(addr)?;
        self.exclusive_reservation = Some((addr.get(), 4));
        Ok(v)
    }

    fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        CpuMemoryFault::check_atomic(addr, 8, MemoryAccessKind::Read)?;
        let v = self.read_u64(addr)?;
        self.exclusive_reservation = Some((addr.get(), 8));
        Ok(v)
    }

    fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        CpuMemoryFault::check_atomic(addr, 16, MemoryAccessKind::Read)?;
        let v = self.read_u128(addr)?;
        self.exclusive_reservation = Some((addr.get(), 16));
        Ok(v)
    }

    fn write_exclusive_u8(
        &mut self,
        addr: GuestVAddr,
        val: u8,
        expected: u8,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_attempts = self.write_exclusive_attempts.saturating_add(1);
        let res = self.exclusive_reservation.take();
        if self.fail_next_write_exclusives > 0 {
            self.fail_next_write_exclusives = self.fail_next_write_exclusives.saturating_sub(1);
            return Ok(false);
        }
        if res != Some((addr.get(), 1)) || self.read_u8(addr)? != expected {
            return Ok(false);
        }
        self.write_u8(addr, val)?;
        Ok(true)
    }

    fn write_exclusive_u16(
        &mut self,
        addr: GuestVAddr,
        val: u16,
        expected: u16,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_attempts = self.write_exclusive_attempts.saturating_add(1);
        let res = self.exclusive_reservation.take();
        if self.fail_next_write_exclusives > 0 {
            self.fail_next_write_exclusives = self.fail_next_write_exclusives.saturating_sub(1);
            return Ok(false);
        }
        if res != Some((addr.get(), 2)) || self.read_u16(addr)? != expected {
            return Ok(false);
        }
        self.write_u16(addr, val)?;
        Ok(true)
    }

    fn write_exclusive_u32(
        &mut self,
        addr: GuestVAddr,
        val: u32,
        expected: u32,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_attempts = self.write_exclusive_attempts.saturating_add(1);
        let res = self.exclusive_reservation.take();
        if self.fail_next_write_exclusives > 0 {
            self.fail_next_write_exclusives = self.fail_next_write_exclusives.saturating_sub(1);
            return Ok(false);
        }
        if res != Some((addr.get(), 4)) || self.read_u32(addr)? != expected {
            return Ok(false);
        }
        self.write_u32(addr, val)?;
        Ok(true)
    }

    fn write_exclusive_u64(
        &mut self,
        addr: GuestVAddr,
        val: u64,
        expected: u64,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_attempts = self.write_exclusive_attempts.saturating_add(1);
        if let Some((threshold, ref handle, mask)) = self.interrupt_after_write_exclusive_attempts
            && self.write_exclusive_attempts >= threshold
        {
            handle.request(mask);
        }
        let res = self.exclusive_reservation.take();
        if self.fail_next_write_exclusives > 0 {
            self.fail_next_write_exclusives = self.fail_next_write_exclusives.saturating_sub(1);
            return Ok(false);
        }
        if res != Some((addr.get(), 8)) || self.read_u64(addr)? != expected {
            return Ok(false);
        }
        self.write_u64(addr, val)?;
        Ok(true)
    }

    fn write_exclusive_u128(
        &mut self,
        addr: GuestVAddr,
        val: u128,
        expected: u128,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_exclusive_attempts = self.write_exclusive_attempts.saturating_add(1);
        let res = self.exclusive_reservation.take();
        if self.fail_next_write_exclusives > 0 {
            self.fail_next_write_exclusives = self.fail_next_write_exclusives.saturating_sub(1);
            return Ok(false);
        }
        if res != Some((addr.get(), 16)) || self.read_u128(addr)? != expected {
            return Ok(false);
        }
        self.write_u128(addr, val)?;
        Ok(true)
    }

    fn clear_exclusive(&mut self) {
        self.exclusive_reservation = None;
        self.clear_exclusive_calls = self.clear_exclusive_calls.saturating_add(1);
    }

    fn instruction_barrier(&mut self) {}

    fn data_cache_op(&mut self, op: DataCacheOp, addr: GuestVAddr) -> Result<(), CpuMemoryFault> {
        if op == DataCacheOp::ZeroByVa {
            assert!(!self.panic_on_dc_zva, "injected panic on DC ZVA");
            let aligned = GuestVAddr::new(addr.get() & !63);
            self.write_checked(aligned, &[0_u8; 64])?;
        }
        Ok(())
    }

    fn instruction_cache_op(&mut self, op: InstructionCacheOp, addr: GuestVAddr) {
        self.ic_ops.push((op, addr));
    }

    fn add_ticks(&mut self, ticks: u64) {
        self.ticks_added = self.ticks_added.saturating_add(ticks);
        self.ticks_remaining = self.ticks_remaining.saturating_sub(ticks);
    }

    fn ticks_remaining(&self) -> u64 {
        self.ticks_remaining
    }

    fn cntpct_el0(&self) -> u64 {
        self.cntpct_value
    }

    fn cntfrq_el0(&self) -> u32 {
        CNTFRQ_DEFAULT
    }
}

#[test]
fn real_jit_smoke_add_sub_svc_brk_undefined_and_build_id() {
    let img = load_real_base_image();
    let build_id_str = std::str::from_utf8(
        &img.abi_info().build_id[..img
            .abi_info()
            .build_id
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(64)],
    )
    .unwrap();
    assert!(
        build_id_str.starts_with("dynarmic-base/"),
        "build_id must identify dynarmic-base + compiler, got `{build_id_str}`"
    );

    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let mut env = TestJitEnv::new(100);
    env.map_page(0x1000, PagePerms::RWX);
    // 0x1000: ADD X0, X1, #7
    // 0x1004: SUB X2, X0, #3
    // 0x1008: SVC #0x21
    // 0x100C: BRK #0x1234
    // 0x1010: UDF #0 (0x0000_0000)
    env.write_insns(
        0x1000,
        &[
            0x9100_1C20,
            0xD100_0C02,
            0xD400_0421,
            0xD422_4680,
            0x0000_0000,
        ],
    );

    let mut ctx = CpuContext {
        pc: GuestVAddr::new(0x1000),
        ..CpuContext::default()
    };
    ctx.x[1] = 100;
    core.set_context(&ctx).unwrap();

    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x21 });
    let after_svc = core.context().unwrap();
    assert_eq!(after_svc.x[0], 107);
    assert_eq!(after_svc.x[2], 104);
    assert_eq!(after_svc.pc, GuestVAddr::new(0x100C));

    assert_eq!(
        core.run(&mut env),
        HaltReason::Breakpoint {
            pc: GuestVAddr::new(0x100C),
            imm: 0x1234,
        }
    );

    // Advance past BRK to UDF #0.
    let mut ctx2 = core.context().unwrap();
    ctx2.pc = GuestVAddr::new(0x1010);
    core.set_context(&ctx2).unwrap();
    assert_eq!(
        core.run(&mut env),
        HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(0x1010),
            opcode: 0x0000_0000,
        }
    );
}

#[test]
fn real_jit_b3_b5_precise_memory_fault_and_callback_panic_never_execute_sentinel_store() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let mut env = TestJitEnv::new(100);
    env.map_page(0x1000, PagePerms::RWX);
    env.map_page(0x4000, PagePerms::RW);
    let sentinel_va = 0x4000_u64;
    env.write_raw_bytes(sentinel_va, &0xAAAA_BBBB_CCCC_DDDD_u64.to_le_bytes());

    // 0x1000: ADD X0, X0, #1
    // 0x1004: LDR X4, [X1]   <-- faults (unmapped) or panics
    // 0x1008: STR X2, [X3]   <-- sentinel store, MUST NOT execute!
    env.write_insns(0x1000, &[0x9100_0400, 0xF940_0024, 0xF900_0062]);

    // 1. [B3] Precise mid-block MemoryFault: fault_pc == 0x1004, sentinel untouched.
    let mut ctx = CpuContext {
        pc: GuestVAddr::new(0x1000),
        ..CpuContext::default()
    };
    ctx.x[1] = 0x9000; // unmapped
    ctx.x[2] = 0x1111_2222_3333_4444;
    ctx.x[3] = sentinel_va;
    core.set_context(&ctx).unwrap();

    assert_eq!(
        core.run(&mut env),
        HaltReason::MemoryFault {
            pc: GuestVAddr::new(0x1004),
            fault: CpuMemoryFault {
                addr: GuestVAddr::new(0x9000),
                size: ByteLen::new(8),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            },
        }
    );
    assert_eq!(core.context().unwrap().x[0], 1);
    assert_eq!(env.read_raw_u64(sentinel_va), 0xAAAA_BBBB_CCCC_DDDD);

    // 2. [B5] Callback panic on LDR + STR [sentinel]: returns FfiCallbackPanic, sentinel untouched.
    env.map_page(0x5000, PagePerms::RW);
    env.panic_on_read_addr = Some(0x5000);
    ctx.x[0] = 0;
    ctx.x[1] = 0x5000;
    core.set_context(&ctx).unwrap();

    assert_eq!(
        core.run(&mut env),
        HaltReason::InternalFault(InternalFaultKind::FfiCallbackPanic)
    );
    assert_eq!(env.read_raw_u64(sentinel_va), 0xAAAA_BBBB_CCCC_DDDD);
}

#[test]
fn real_jit_b7_page_boundary_nx_unmapped_cold_hot_and_grant_exec_invalidation() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let mut env = TestJitEnv::new(100);
    env.map_page(0x1000, PagePerms::RWX);
    // 0x1FFC: ADD X0, X0, #1
    env.write_insns(0x1FFC, &[0x9100_0400]);

    // 1. Cold cache: 0x2000 is Unmapped.
    let mut ctx = CpuContext {
        pc: GuestVAddr::new(0x1FFC),
        ..CpuContext::default()
    };
    core.set_context(&ctx).unwrap();
    assert_eq!(
        core.run(&mut env),
        HaltReason::MemoryFault {
            pc: GuestVAddr::new(0x2000),
            fault: CpuMemoryFault {
                addr: GuestVAddr::new(0x2000),
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            },
        }
    );
    assert_eq!(core.context().unwrap().x[0], 1);

    // 2. Hot cache with 0x2000 mapped RW (NX -> PermissionDenied): non-speculative re-query reports PermissionDenied!
    env.map_page(0x2000, PagePerms::RW);
    env.write_insns(0x2000, &[0x9100_0400, 0xD400_0421]); // ADD X0, X0, #1; SVC #0x21
    ctx.pc = GuestVAddr::new(0x1FFC);
    ctx.x[0] = 10;
    core.set_context(&ctx).unwrap();
    assert_eq!(
        core.run(&mut env),
        HaltReason::MemoryFault {
            pc: GuestVAddr::new(0x2000),
            fault: CpuMemoryFault {
                addr: GuestVAddr::new(0x2000),
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::PermissionDenied,
            },
        }
    );
    assert_eq!(core.context().unwrap().x[0], 11);

    // 3. Grant Execute permission on 0x2000 + invalidate_cache_range -> executes cleanly!
    env.set_perms(0x2000, PagePerms::RWX);
    core.invalidate_cache_range(GuestVAddr::new(0x1FFC), ByteLen::new(16))
        .unwrap();
    ctx.pc = GuestVAddr::new(0x1FFC);
    ctx.x[0] = 20;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x21 });
    assert_eq!(core.context().unwrap().x[0], 22);
}

#[test]
fn real_jit_b8_dc_zva_ro_fault_panic_and_64b_zeroing_success() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, CONFIG_FLAG_HOOK_DATA_CACHE_OPS);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let mut env = TestJitEnv::new(100);
    env.map_page(0x1000, PagePerms::RWX);
    env.map_page(0x3000, PagePerms::RO);
    env.map_page(0x4000, PagePerms::RW);
    let sentinel_va = 0x4100_u64;
    env.write_raw_bytes(sentinel_va, &0xDEAD_BEEF_CAFE_BABE_u64.to_le_bytes());

    // 0x1000: DC ZVA, X1
    // 0x1004: STR X2, [X3]   (sentinel)
    // 0x1008: SVC #0x55
    env.write_insns(0x1000, &[0xD50B_7421, 0xF900_0062, 0xD400_0AA1]);

    // 1. RO fault on DC ZVA: precise fault_pc == 0x1000, sentinel untouched.
    let mut ctx = CpuContext {
        pc: GuestVAddr::new(0x1000),
        ..CpuContext::default()
    };
    ctx.x[1] = 0x3000;
    ctx.x[2] = 0x1234_5678_9ABC_DEF0;
    ctx.x[3] = sentinel_va;
    core.set_context(&ctx).unwrap();
    assert_eq!(
        core.run(&mut env),
        HaltReason::MemoryFault {
            pc: GuestVAddr::new(0x1000),
            fault: CpuMemoryFault {
                addr: GuestVAddr::new(0x3000),
                size: ByteLen::new(64),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            },
        }
    );
    assert_eq!(env.read_raw_u64(sentinel_va), 0xDEAD_BEEF_CAFE_BABE);

    // 2. Callback panic on DC ZVA: sentinel untouched.
    env.panic_on_dc_zva = true;
    ctx.x[1] = 0x4000;
    core.set_context(&ctx).unwrap();
    assert_eq!(
        core.run(&mut env),
        HaltReason::InternalFault(InternalFaultKind::FfiCallbackPanic)
    );
    assert_eq!(env.read_raw_u64(sentinel_va), 0xDEAD_BEEF_CAFE_BABE);

    // 3. Success: zeroes 64 bytes at 0x4000..0x4040 and executes STR + SVC.
    env.panic_on_dc_zva = false;
    env.write_raw_bytes(0x4000, &[0xFF_u8; 72]);
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x55 });
    for off in (0..64).step_by(8) {
        assert_eq!(env.read_raw_u64(0x4000 + off), 0);
    }
    // Bytes past 64B line untouched.
    assert_eq!(env.read_raw_u64(0x4040), u64::MAX);
    assert_eq!(env.read_raw_u64(sentinel_va), 0x1234_5678_9ABC_DEF0);
}

#[test]
fn real_jit_b2_exclusives_ldxr_stxr_ldxp_stxp_clrex_on_nonzero_values() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let mut env = TestJitEnv::new(200);
    env.map_page(0x1000, PagePerms::RWX);
    env.map_page(0x4000, PagePerms::RW);

    // 1. LDXR X0, [X1]; STXR W4, X2, [X1]; SVC #1
    env.write_raw_bytes(0x4000, &0x1122_3344_5566_7788_u64.to_le_bytes());
    env.write_insns(0x1000, &[0xC85F_7C20, 0xC804_7C22, 0xD400_0021]);
    let mut ctx = CpuContext {
        pc: GuestVAddr::new(0x1000),
        ..CpuContext::default()
    };
    ctx.x[1] = 0x4000;
    ctx.x[2] = 0x99AA_BBCC_DDEE_FF00;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 1 });
    let after = core.context().unwrap();
    assert_eq!(after.x[0], 0x1122_3344_5566_7788);
    assert_eq!(
        after.x[4], 0,
        "STXR with matching non-zero expected must succeed"
    );
    assert_eq!(env.read_raw_u64(0x4000), 0x99AA_BBCC_DDEE_FF00);

    // 2. LDXR X0, [X1] (step), then concurrent external write mutates memory, then STXR fails (W4 == 1).
    ctx.pc = GuestVAddr::new(0x1000);
    ctx.x[2] = 0xDEAD_DEAD_DEAD_DEAD;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    // Simulate concurrent core mutating [0x4000] between LDXR and STXR.
    env.write_raw_bytes(0x4000, &0x5555_6666_7777_8888_u64.to_le_bytes());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(
        core.context().unwrap().x[4],
        1,
        "STXR must fail when expected diverges"
    );
    assert_eq!(env.read_raw_u64(0x4000), 0x5555_6666_7777_8888);

    // 3. LDXR X0, [X1]; CLREX; STXR W4, X2, [X1]; SVC #2 -> W4 == 1 and memory unchanged.
    env.write_insns(
        0x1100,
        &[0xC85F_7C20, 0xD503_3F5F, 0xC804_7C22, 0xD400_0041],
    );
    ctx.pc = GuestVAddr::new(0x1100);
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 2 });
    assert_eq!(
        core.context().unwrap().x[4],
        1,
        "STXR after CLREX must fail"
    );
    assert!(env.clear_exclusive_calls >= 1);
    assert_eq!(env.read_raw_u64(0x4000), 0x5555_6666_7777_8888);

    // 4. 128-bit LDXP X0, X2, [X1]; STXP W4, X5, X6, [X1]; SVC #3 on non-zero 128-bit value.
    env.write_raw_bytes(0x4010, &0x0102_0304_0506_0708_u64.to_le_bytes());
    env.write_raw_bytes(0x4018, &0x090A_0B0C_0D0E_0F10_u64.to_le_bytes());
    env.write_insns(0x1200, &[0xC87F_0820, 0xC824_1825, 0xD400_0061]);
    ctx.pc = GuestVAddr::new(0x1200);
    ctx.x[1] = 0x4010;
    ctx.x[5] = 0xAAAA_BBBB_CCCC_DDDD;
    ctx.x[6] = 0xEEEE_FFFF_1111_2222;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 3 });
    let after128 = core.context().unwrap();
    assert_eq!(after128.x[0], 0x0102_0304_0506_0708);
    assert_eq!(after128.x[2], 0x090A_0B0C_0D0E_0F10);
    assert_eq!(
        after128.x[4], 0,
        "STXP with matching non-zero 128-bit expected must succeed"
    );
    assert_eq!(env.read_raw_u64(0x4010), 0xAAAA_BBBB_CCCC_DDDD);
    assert_eq!(env.read_raw_u64(0x4018), 0xEEEE_FFFF_1111_2222);
}

#[test]
fn real_jit_d5_block_linking_cycle_budget_boundary() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let mut env = TestJitEnv::new(5);
    env.map_page(0x1000, PagePerms::RWX);
    // 4-instruction linked loop:
    // 0x1000: ADD X0, X0, #1
    // 0x1004: ADD X0, X0, #1
    // 0x1008: ADD X0, X0, #1
    // 0x100C: B 0x1000 (offset -3 words = 0x17FF_FFFD)
    env.write_insns(
        0x1000,
        &[0x9100_0400, 0x9100_0400, 0x9100_0400, 0x17FF_FFFD],
    );

    let ctx = CpuContext {
        pc: GuestVAddr::new(0x1000),
        ..CpuContext::default()
    };
    core.set_context(&ctx).unwrap();

    // Budget = 5, block_len = 4: runs 2 iterations (8 ticks <= budget(5) + block_len(4) = 9) and halts.
    assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
    assert!(
        env.ticks_added <= 5 + 4,
        "ticks_added={} exceeded budget+block_len (9)",
        env.ticks_added
    );
    assert!(env.ticks_added >= 4);

    // Budget < block_len (budget = 2, block_len = 4): runs exactly 1 block (4 ticks) and halts.
    env.ticks_remaining = 2;
    env.ticks_added = 0;
    assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
    assert_eq!(env.ticks_added, 4);
}

#[test]
fn real_jit_d7_lse_retry_vs_self_branch_under_step() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let mut env = TestJitEnv::new(100);
    env.map_page(0x1000, PagePerms::RWX);
    env.map_page(0x4000, PagePerms::RW);

    // 1. LSE LDADD X0, X2, [X1] with 1 transient write_exclusive contention failure:
    //    under Step(), retries internally and completes atomically with PC = 0x1004!
    env.write_raw_bytes(0x4000, &40_u64.to_le_bytes());
    env.write_insns(0x1000, &[0xF820_0022]); // LDADD X0, X2, [X1]
    env.fail_next_write_exclusives = 1;
    let mut ctx = CpuContext {
        pc: GuestVAddr::new(0x1000),
        ..CpuContext::default()
    };
    ctx.x[0] = 2;
    ctx.x[1] = 0x4000;
    core.set_context(&ctx).unwrap();

    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    let after_lse = core.context().unwrap();
    assert_eq!(
        after_lse.pc,
        GuestVAddr::new(0x1004),
        "LSE must complete and advance PC"
    );
    assert_eq!(after_lse.x[2], 40, "LDADD must return prior memory value");
    assert_eq!(
        env.read_raw_u64(0x4000),
        42,
        "LDADD must atomically add operand"
    );
    assert_eq!(
        env.write_exclusive_attempts, 2,
        "must have retried once after transient contention"
    );

    // 2. LSE CAS X0, X2, [X1] with 1 transient write_exclusive contention failure:
    //    under Step(), retries internally and completes atomically with PC = 0x1008!
    env.write_insns(0x1004, &[0xC8A0_7C22]); // CAS X0, X2, [X1]
    env.write_exclusive_attempts = 0;
    env.fail_next_write_exclusives = 1;
    ctx.pc = GuestVAddr::new(0x1004);
    ctx.x[0] = 42; // expected
    ctx.x[1] = 0x4000;
    ctx.x[2] = 99; // desired
    core.set_context(&ctx).unwrap();

    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    let after_cas = core.context().unwrap();
    assert_eq!(
        after_cas.pc,
        GuestVAddr::new(0x1008),
        "CAS must complete and advance PC"
    );
    assert_eq!(after_cas.x[0], 42, "CAS must return observed memory value");
    assert_eq!(env.read_raw_u64(0x4000), 99, "CAS must store desired value");
    assert_eq!(
        env.write_exclusive_attempts, 2,
        "CAS must have retried once after transient contention"
    );

    // 3. Architectural self-branch `B .` at 0x1010 under Step():
    //    executes once and returns StepComplete with PC == 0x1010!
    env.write_insns(0x1010, &[0x1400_0000]); // B .
    ctx.pc = GuestVAddr::new(0x1010);
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().pc, GuestVAddr::new(0x1010));
}

#[test]
fn real_jit_b1_conditional_self_branch_and_interrupted_lse_retry_under_step() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let mut env = TestJitEnv::new(100);
    env.map_page(0x1000, PagePerms::RWX);
    env.map_page(0x4000, PagePerms::RW);

    // 1. [B1] Conditional self-branch `CBNZ X0, .` (`0xB500_0000`) at 0x1000 under Step():
    //    must NOT be misclassified as an LSE retry.
    env.write_insns(0x1000, &[0xB500_0000]); // CBNZ X0, .
    let mut ctx = CpuContext {
        pc: GuestVAddr::new(0x1000),
        ..CpuContext::default()
    };
    ctx.x[0] = 1; // taken -> PC stays 0x1000 with StepComplete (no watchdog/interrupt needed)
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().pc, GuestVAddr::new(0x1000));

    ctx.pc = GuestVAddr::new(0x1000);
    ctx.x[0] = 0; // not taken -> PC advances to 0x1004 with StepComplete
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().pc, GuestVAddr::new(0x1004));

    // 2. [B1] Conditional self-branch `TBZ X0, #0, .` (`0x3600_0000`) at 0x1000 under Step():
    //    must NOT be misclassified as an LSE retry.
    env.write_insns(0x1000, &[0x3600_0000]); // TBZ X0, #0, .
    core.invalidate_cache_range(GuestVAddr::new(0x1000), ByteLen::new(4))
        .unwrap();
    ctx.pc = GuestVAddr::new(0x1000);
    ctx.x[0] = 0; // taken -> PC stays 0x1000 with StepComplete
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().pc, GuestVAddr::new(0x1000));

    ctx.pc = GuestVAddr::new(0x1000);
    ctx.x[0] = 1; // not taken -> PC advances to 0x1004 with StepComplete
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().pc, GuestVAddr::new(0x1004));

    // 3. [B1] LSE LDADD under perpetual contention interrupted during Step():
    //    abort_retry atomically clears HaltReason::Step so step() returns Interrupt (NOT StepComplete),
    //    with PC == initial_pc and RAM/destination register untouched.
    env.write_raw_bytes(0x4000, &99_u64.to_le_bytes());
    env.write_insns(0x1010, &[0xF820_0022]); // LDADD X0, X2, [X1]
    let irq_handle = core.interrupt_handle();
    env.write_exclusive_attempts = 0;
    env.fail_next_write_exclusives = u32::MAX;
    env.interrupt_after_write_exclusive_attempts = Some((3, irq_handle, InterruptMask::IRQ));
    ctx.pc = GuestVAddr::new(0x1010);
    ctx.x[0] = 5;
    ctx.x[1] = 0x4000;
    ctx.x[2] = 0xDEAD_BEEF;
    core.set_context(&ctx).unwrap();

    assert_eq!(
        core.step(&mut env),
        HaltReason::Interrupt(ActiveInterrupts::new(InterruptMask::IRQ).unwrap()),
        "interrupted LSE retry before retirement must report ExternalInterrupt, not StepComplete"
    );
    let after_abort = core.context().unwrap();
    assert_eq!(
        after_abort.pc,
        GuestVAddr::new(0x1010),
        "interrupted LSE retry must preserve initial PC"
    );
    assert_eq!(
        after_abort.x[2], 0xDEAD_BEEF,
        "interrupted LSE retry must not clobber destination register"
    );
    assert_eq!(
        env.read_raw_u64(0x4000),
        99,
        "interrupted LSE retry must leave RAM untouched"
    );
    assert!(
        env.write_exclusive_attempts >= 3,
        "must have retried before external interrupt aborted the loop"
    );
}

#[test]
fn real_jit_d1_fpcr_fpsr_x64_masking_and_b6_ucvtf_without_avx512f() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let mut cfg = base_config(&mon, 0);
    // Disable AVX512F to force the non-AVX512F branch path in EmitFPFixedU64ToSingle (`[B6]`).
    cfg.host_feature_mask = HOST_FEATURE_AVX512F;
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Verify).unwrap();

    // [D1] FPCR / FPSR x64 masking round-trip.
    let ctx = CpuContext {
        pc: GuestVAddr::new(0x1000),
        fpcr: Fpcr::new(0xFFFF_FFFF),
        fpsr: Fpsr::new(0xFFFF_FFFF),
        ..CpuContext::default()
    };
    core.set_context(&ctx).unwrap();
    let got = core.context().unwrap();
    assert_eq!(got.fpcr.raw(), 0x07C8_9F00, "x64 dynarmic FPCR mask");
    assert_eq!(got.fpsr.raw(), 0x0800_009F, "x64 dynarmic FPSR mask");

    // [B6] UCVTF S0, X0 with bit 63 = 0 and bit 63 = 1 under RegAlloc branch guard + !AVX512F.
    let mut env = TestJitEnv::new(100);
    env.map_page(0x1000, PagePerms::RWX);
    // 0x1000: UCVTF S0, X0 (0x9E23_0000); UCVTF S1, X1 (0x9E23_0021); SVC #0x77
    env.write_insns(0x1000, &[0x9E23_0000, 0x9E23_0021, 0xD400_0EE1]);

    let mut ctx_fp = CpuContext {
        pc: GuestVAddr::new(0x1000),
        ..CpuContext::default()
    };
    ctx_fp.x[0] = 123_456_789_u64; // bit 63 == 0
    ctx_fp.x[1] = 0x8000_0000_0000_0100_u64; // bit 63 == 1
    core.set_context(&ctx_fp).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x77 });

    let after = core.context().unwrap();
    let s0_bits = u32::try_from(after.v[0] & 0xFFFF_FFFF).unwrap();
    let s1_bits = u32::try_from(after.v[1] & 0xFFFF_FFFF).unwrap();
    #[expect(
        clippy::cast_precision_loss,
        reason = "UCVTF S, X intentionally converts u64 to nearest IEEE-754 f32"
    )]
    let expected_s0 = (123_456_789_u64 as f32).to_bits();
    #[expect(
        clippy::cast_precision_loss,
        reason = "UCVTF S, X intentionally converts bit-63-set u64 to nearest IEEE-754 f32"
    )]
    let expected_s1 = (0x8000_0000_0000_0100_u64 as f32).to_bits();
    assert_eq!(s0_bits, expected_s0);
    assert_eq!(s1_bits, expected_s1);
}

#[test]
fn real_jit_r5_validation_proofs_on_real_base_image() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();

    // Exact rejects check_halt_on_memory_access == 0.
    let mut bad = base_config(&mon, 0);
    bad.check_halt_on_memory_access = 0;
    assert!(matches!(
        DynarmicA64::<TestJitEnv>::new(img.clone(), &mon, &bad, CoreExecutionMode::Exact),
        Err(DynarmicCoreError::Validation(_))
    ));

    // Verify rejects enable_cycle_counting == 0.
    let mut bad_cycles = base_config(&mon, 0);
    bad_cycles.enable_cycle_counting = 0;
    assert!(matches!(
        DynarmicA64::<TestJitEnv>::new(img.clone(), &mon, &bad_cycles, CoreExecutionMode::Verify),
        Err(DynarmicCoreError::Validation(_))
    ));

    // Fast rejects FASTMEM_EXCLUSIVE_ACCESS with null fastmem_arena_ptr.
    let bad_fastmem = base_config(&mon, CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS);
    assert!(matches!(
        DynarmicA64::<TestJitEnv>::new(img, &mon, &bad_fastmem, CoreExecutionMode::Fast),
        Err(DynarmicCoreError::Validation(_))
    ));
}

fn exec_fault(addr: u64, kind: MemoryFaultKind) -> HaltReason {
    HaltReason::MemoryFault {
        pc: GuestVAddr::new(addr),
        fault: CpuMemoryFault {
            addr: GuestVAddr::new(addr),
            size: ByteLen::new(4),
            access: MemoryAccessKind::Execute,
            kind,
        },
    }
}

#[test]
fn real_jit_b5_misaligned_pc_fetch_cold_run_and_step() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();
    let mut env = TestJitEnv::new(200);
    env.map_page(0x1000, PagePerms::RWX);
    // 0x1000: BR X0
    env.write_insns(0x1000, &[0xD61F_0000]);
    // 0x1010: ADD X1, X1, #1; SVC #0x11
    env.write_insns(0x1010, &[0x9100_0421, 0xD400_0221]);
    // 0x1021: unaligned ADD X1, X1, #1; SVC #0x11
    env.write_raw_bytes(0x1021, &0x9100_0421_u32.to_le_bytes());
    env.write_raw_bytes(0x1025, &0xD400_0221_u32.to_le_bytes());

    for target in [0x1011_u64, 0x1021_u64] {
        let expected = exec_fault(target, MemoryFaultKind::Alignment);
        let mut ctx = CpuContext {
            pc: GuestVAddr::new(0x1000),
            ..CpuContext::default()
        };
        ctx.x[0] = target;
        ctx.x[1] = 42;
        core.set_context(&ctx).unwrap();
        assert_eq!(core.run(&mut env), expected);
        let after_run = core.context().unwrap();
        assert_eq!(after_run.pc, GuestVAddr::new(target));
        assert_eq!(after_run.x[1], 42, "ADD must not retire on misaligned PC");

        core.set_context(&ctx).unwrap();
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.context().unwrap().pc, GuestVAddr::new(target));
        assert_eq!(core.step(&mut env), expected);
        let after_step = core.context().unwrap();
        assert_eq!(after_step.pc, GuestVAddr::new(target));
        assert_eq!(
            after_step.x[1], 42,
            "ADD must not retire on misaligned step"
        );
    }
}

#[test]
fn real_jit_b5_misaligned_pc_fetch_hot_run_and_step() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();
    let mut env = TestJitEnv::new(400);
    env.map_page(0x1000, PagePerms::RWX);
    // 0x1000: BR X0; 0x100C: BL 0x1020 (pushes 0x1010 onto RSB)
    env.write_insns(0x1000, &[0xD61F_0000]);
    env.write_insns(0x100C, &[0x9400_0005]);
    // 0x1010: ADD X1, X1, #1; SVC #0x11
    env.write_insns(0x1010, &[0x9100_0421, 0xD400_0221]);
    // 0x1020: MOV X30, X0; RET
    env.write_insns(0x1020, &[0xAA00_03FE, 0xD65F_03C0]);
    // 0x1030: ADD X1, X1, #1; SVC #0x11 (aligned control)
    env.write_insns(0x1030, &[0x9100_0421, 0xD400_0221]);

    // Warm 0x1000 -> 0x1010, 0x1000 -> 0x1030 (FastDispatch), and BL/RET -> 0x1010 (RSB).
    let mut ctx = CpuContext {
        pc: GuestVAddr::new(0x1000),
        ..CpuContext::default()
    };
    ctx.x[0] = 0x1010;
    ctx.x[1] = 10;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x11 });
    assert_eq!(core.context().unwrap().x[1], 11);

    ctx.x[0] = 0x1030;
    ctx.x[1] = 20;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x11 });
    assert_eq!(core.context().unwrap().x[1], 21);

    ctx.pc = GuestVAddr::new(0x100C);
    ctx.x[0] = 0x1010;
    ctx.x[1] = 30;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x11 });
    assert_eq!(core.context().unwrap().x[1], 31);

    let expected = exec_fault(0x1011, MemoryFaultKind::Alignment);

    // Hot run() via BR X0 (FastDispatch).
    ctx.pc = GuestVAddr::new(0x1000);
    ctx.x[0] = 0x1011;
    ctx.x[1] = 77;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), expected);
    assert_eq!(core.context().unwrap().pc, GuestVAddr::new(0x1011));
    assert_eq!(core.context().unwrap().x[1], 77);

    // Hot run() via BL/RET (RSB).
    ctx.pc = GuestVAddr::new(0x100C);
    ctx.x[0] = 0x1011;
    ctx.x[1] = 88;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), expected);
    assert_eq!(core.context().unwrap().pc, GuestVAddr::new(0x1011));
    assert_eq!(core.context().unwrap().x[1], 88);

    // Hot step() via BR X0.
    ctx.pc = GuestVAddr::new(0x1000);
    ctx.x[0] = 0x1011;
    ctx.x[1] = 99;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().pc, GuestVAddr::new(0x1011));
    assert_eq!(core.step(&mut env), expected);
    assert_eq!(core.context().unwrap().pc, GuestVAddr::new(0x1011));
    assert_eq!(core.context().unwrap().x[1], 99);

    // Aligned control 0x1030 still executes cleanly after misaligned faults.
    ctx.pc = GuestVAddr::new(0x1000);
    ctx.x[0] = 0x1030;
    ctx.x[1] = 100;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x11 });
    assert_eq!(core.context().unwrap().x[1], 101);
}

#[test]
fn real_jit_b6_high_byte_pc_cold_run_and_step() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();
    let mut env = TestJitEnv::new(200);
    env.map_page(0x1000, PagePerms::RWX);
    // 0x1000: BR X0; 0x1010: ADD X1, X1, #1; SVC #0x11
    env.write_insns(0x1000, &[0xD61F_0000]);
    env.write_insns(0x1010, &[0x9100_0421, 0xD400_0221]);

    let hi_aligned: u64 = 0x0100_0000_0000_1010;
    let hi_misaligned: u64 = 0x0100_0000_0000_1011;
    let cases = [
        (
            hi_aligned,
            exec_fault(hi_aligned, MemoryFaultKind::Unmapped),
        ),
        (
            hi_misaligned,
            exec_fault(hi_misaligned, MemoryFaultKind::Alignment),
        ),
    ];

    for (target, expected) in cases {
        let mut ctx = CpuContext {
            pc: GuestVAddr::new(0x1000),
            ..CpuContext::default()
        };
        ctx.x[0] = target;
        ctx.x[1] = 55;
        core.set_context(&ctx).unwrap();
        assert_eq!(core.run(&mut env), expected);
        assert_eq!(core.context().unwrap().pc, GuestVAddr::new(target));
        assert_eq!(core.context().unwrap().x[1], 55);

        core.set_context(&ctx).unwrap();
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.context().unwrap().pc, GuestVAddr::new(target));
        assert_eq!(core.step(&mut env), expected);
        assert_eq!(core.context().unwrap().pc, GuestVAddr::new(target));
        assert_eq!(core.context().unwrap().x[1], 55);
    }
}

#[test]
fn real_jit_b6_high_byte_pc_hot_run_and_step() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();
    let mut env = TestJitEnv::new(400);
    env.map_page(0x1000, PagePerms::RWX);
    // 0x1000: BR X0; 0x100C: BL 0x1020 (pushes 0x1010 onto RSB)
    env.write_insns(0x1000, &[0xD61F_0000]);
    env.write_insns(0x100C, &[0x9400_0005]);
    // 0x1010: ADD X1, X1, #1; SVC #0x11
    env.write_insns(0x1010, &[0x9100_0421, 0xD400_0221]);
    // 0x1020: MOV X30, X0; RET
    env.write_insns(0x1020, &[0xAA00_03FE, 0xD65F_03C0]);

    // Warm 0x1010 into block cache, FastDispatch, and RSB.
    let mut ctx = CpuContext {
        pc: GuestVAddr::new(0x1000),
        ..CpuContext::default()
    };
    ctx.x[0] = 0x1010;
    ctx.x[1] = 1;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x11 });
    assert_eq!(core.context().unwrap().x[1], 2);

    ctx.pc = GuestVAddr::new(0x100C);
    ctx.x[0] = 0x1010;
    ctx.x[1] = 10;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x11 });
    assert_eq!(core.context().unwrap().x[1], 11);

    let hi_aligned: u64 = 0x0100_0000_0000_1010;
    let hi_misaligned: u64 = 0x0100_0000_0000_1011;
    let cases = [
        (
            hi_aligned,
            exec_fault(hi_aligned, MemoryFaultKind::Unmapped),
        ),
        (
            hi_misaligned,
            exec_fault(hi_misaligned, MemoryFaultKind::Alignment),
        ),
    ];

    for (target, expected) in cases {
        // Hot run() via BR X0 (FastDispatch).
        ctx.pc = GuestVAddr::new(0x1000);
        ctx.x[0] = target;
        ctx.x[1] = 70;
        core.set_context(&ctx).unwrap();
        assert_eq!(core.run(&mut env), expected);
        assert_eq!(core.context().unwrap().pc, GuestVAddr::new(target));
        assert_eq!(core.context().unwrap().x[1], 70);

        // Hot run() via BL/RET (RSB).
        ctx.pc = GuestVAddr::new(0x100C);
        ctx.x[0] = target;
        ctx.x[1] = 80;
        core.set_context(&ctx).unwrap();
        assert_eq!(core.run(&mut env), expected);
        assert_eq!(core.context().unwrap().pc, GuestVAddr::new(target));
        assert_eq!(core.context().unwrap().x[1], 80);

        // Hot step() via BR X0.
        ctx.pc = GuestVAddr::new(0x1000);
        ctx.x[0] = target;
        ctx.x[1] = 90;
        core.set_context(&ctx).unwrap();
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.context().unwrap().pc, GuestVAddr::new(target));
        assert_eq!(core.step(&mut env), expected);
        assert_eq!(core.context().unwrap().pc, GuestVAddr::new(target));
        assert_eq!(core.context().unwrap().x[1], 90);
    }

    // Direct entry to run() with high-byte PC while 0x1010 is hot.
    ctx.pc = GuestVAddr::new(hi_aligned);
    ctx.x[1] = 123;
    core.set_context(&ctx).unwrap();
    assert_eq!(
        core.run(&mut env),
        exec_fault(hi_aligned, MemoryFaultKind::Unmapped)
    );
    assert_eq!(core.context().unwrap().pc, GuestVAddr::new(hi_aligned));
    assert_eq!(core.context().unwrap().x[1], 123);

    // 0x1010 still executes cleanly (FastDispatch / RSB were not polluted).
    ctx.pc = GuestVAddr::new(0x1000);
    ctx.x[0] = 0x1010;
    ctx.x[1] = 200;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x11 });
    assert_eq!(core.context().unwrap().x[1], 201);
}

#[test]
fn real_jit_d3_self_modifying_code_ic_ivau_recompiles_in_run_and_step() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, CONFIG_FLAG_HOOK_DATA_CACHE_OPS);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();
    let mut env = TestJitEnv::new(200);
    env.map_page(0x1000, PagePerms::RWX);

    // Hot target at 0x1100:
    //   0x1100: ADD X0, X0, #1
    //   0x1104: SVC #0x33
    env.write_insns(0x1100, &[0x9100_0400, 0xD400_0661]);

    // Self-modifying sequence at 0x1000:
    //   0x1000: STR W2, [X1]
    //   0x1004: DC CVAU, X1
    //   0x1008: IC IVAU, X1
    //   0x100C: ISB
    //   0x1010: BR X1
    env.write_insns(
        0x1000,
        &[
            0xB900_0022,
            0xD50B_7B21,
            0xD50B_7521,
            0xD503_3FDF,
            0xD61F_0020,
        ],
    );

    // 1. Warm 0x1100 in the JIT cache first.
    let mut ctx = CpuContext {
        pc: GuestVAddr::new(0x1100),
        ..CpuContext::default()
    };
    ctx.x[0] = 10;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x33 });
    assert_eq!(core.context().unwrap().x[0], 11);

    // 2. Patch 0x1100 -> `ADD X0, X0, #9` (0x9100_2400) and branch to it inside a SINGLE run().
    ctx.pc = GuestVAddr::new(0x1000);
    ctx.x[0] = 100;
    ctx.x[1] = 0x1100;
    ctx.x[2] = 0x9100_2400;
    core.set_context(&ctx).unwrap();
    assert_eq!(
        core.run(&mut env),
        HaltReason::Svc { imm: 0x33 },
        "IC IVAU inside run() must recompile and continue without spurious TicksExhausted"
    );
    assert_eq!(core.context().unwrap().x[0], 109);
    assert_eq!(
        env.ic_ops,
        vec![(
            InstructionCacheOp::InvalidateByVaToPoU,
            GuestVAddr::new(0x1100)
        )]
    );

    // 3. Patch 0x1100 -> `ADD X0, X0, #17` (0x9100_4400) via step() and verify new instruction runs.
    env.ic_ops.clear();
    ctx.pc = GuestVAddr::new(0x1000);
    ctx.x[0] = 200;
    ctx.x[1] = 0x1100;
    ctx.x[2] = 0x9100_4400;
    core.set_context(&ctx).unwrap();
    // 5 steps: STR, DC CVAU, IC IVAU, ISB, BR X1 -> lands at 0x1100.
    for _ in 0..5 {
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    }
    assert_eq!(core.context().unwrap().pc, GuestVAddr::new(0x1100));
    // 6th step executes patched `ADD X0, X0, #17`.
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().x[0], 217);
    // 7th step executes `SVC #0x33`.
    assert_eq!(core.step(&mut env), HaltReason::Svc { imm: 0x33 });
    assert_eq!(
        env.ic_ops,
        vec![(
            InstructionCacheOp::InvalidateByVaToPoU,
            GuestVAddr::new(0x1100)
        )]
    );
}

#[test]
fn real_jit_b1_ordered_and_lse_alignment_faults() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let mut env = TestJitEnv::new(200);
    env.map_page(0x1000, PagePerms::RWX);
    env.map_page(0x2000, PagePerms::RW);
    env.write_raw_bytes(0x2000, &0xAAAA_BBBB_CCCC_DDDD_u64.to_le_bytes());
    env.write_raw_bytes(0x2008, &0x1111_2222_3333_4444_u64.to_le_bytes());

    // 1. STLR X0, [X1] (0xC89F_FC20) at X1 = 0x2009 -> MemoryFault(Alignment, Write), PC intact, 0 bytes written.
    env.write_insns(0x1000, &[0xC89F_FC20]);
    let mut ctx = CpuContext {
        pc: GuestVAddr::new(0x1000),
        ..CpuContext::default()
    };
    ctx.x[0] = 42;
    ctx.x[1] = 0x2009;
    core.set_context(&ctx).unwrap();
    assert_eq!(
        core.step(&mut env),
        HaltReason::MemoryFault {
            pc: GuestVAddr::new(0x1000),
            fault: CpuMemoryFault {
                addr: GuestVAddr::new(0x2009),
                size: ByteLen::new(8),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Alignment,
            },
        }
    );
    assert_eq!(core.context().unwrap().pc, GuestVAddr::new(0x1000));
    assert_eq!(env.read_raw_u64(0x2000), 0xAAAA_BBBB_CCCC_DDDD);
    assert_eq!(env.read_raw_u64(0x2008), 0x1111_2222_3333_4444);

    // 2. LDAR X0, [X1] (0xC8DF_FC20) at X1 = 0x2009 -> MemoryFault(Alignment, Read), PC and X0 intact.
    env.write_insns(0x1010, &[0xC8DF_FC20]);
    ctx.pc = GuestVAddr::new(0x1010);
    ctx.x[0] = 42;
    ctx.x[1] = 0x2009;
    core.set_context(&ctx).unwrap();
    assert_eq!(
        core.step(&mut env),
        HaltReason::MemoryFault {
            pc: GuestVAddr::new(0x1010),
            fault: CpuMemoryFault {
                addr: GuestVAddr::new(0x2009),
                size: ByteLen::new(8),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Alignment,
            },
        }
    );
    let after_ldar = core.context().unwrap();
    assert_eq!(after_ldar.pc, GuestVAddr::new(0x1010));
    assert_eq!(after_ldar.x[0], 42);

    // 3. LDADD X0, X2, [X1] (0xF820_0022) at X1 = 0x2009 -> MemoryFault(Alignment, Read), PC intact, 0 bytes written.
    env.write_insns(0x1020, &[0xF820_0022]);
    ctx.pc = GuestVAddr::new(0x1020);
    ctx.x[0] = 7;
    ctx.x[1] = 0x2009;
    ctx.x[2] = 99;
    core.set_context(&ctx).unwrap();
    assert_eq!(
        core.step(&mut env),
        HaltReason::MemoryFault {
            pc: GuestVAddr::new(0x1020),
            fault: CpuMemoryFault {
                addr: GuestVAddr::new(0x2009),
                size: ByteLen::new(8),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Alignment,
            },
        }
    );
    let after_ldadd = core.context().unwrap();
    assert_eq!(after_ldadd.pc, GuestVAddr::new(0x1020));
    assert_eq!(after_ldadd.x[2], 99);
    assert_eq!(env.read_raw_u64(0x2000), 0xAAAA_BBBB_CCCC_DDDD);
    assert_eq!(env.read_raw_u64(0x2008), 0x1111_2222_3333_4444);

    // 4. All three do their work at X1 = 0x2001: the bytes are in one aligned block of 16.
    env.write_insns(0x1030, &[0xC89F_FC20, 0xF820_0022, 0xC8DF_FC20]);
    ctx.pc = GuestVAddr::new(0x1030);
    ctx.x[0] = 7;
    ctx.x[1] = 0x2001;
    core.set_context(&ctx).unwrap();
    for _ in 0..3 {
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    }
    let after = core.context().unwrap();
    assert_eq!((after.x[0], after.x[2]), (14, 7));
    assert_eq!(env.read_raw_u64(0x2000), 0x0EDD);
    assert_eq!(env.read_raw_u64(0x2008), 0x1111_2222_3333_4400);
}

#[test]
fn real_jit_fp_simd_regalloc_guard_and_host_feature_mask_1_2_1d() {
    let img = load_real_base_image();
    let supported = img.abi_info().supported_host_feature_mask;
    let disable_avx512_fma = (HOST_FEATURE_AVX512F | HOST_FEATURE_FMA) & supported;
    assert_eq!(
        disable_avx512_fma,
        HOST_FEATURE_AVX512F | HOST_FEATURE_FMA,
        "dynarmic-base must advertise both AVX512F and FMA bits in supported_host_feature_mask"
    );

    #[rustfmt::skip]
    let insns: [u32; 17] = [
        0x9E22_0000, // SCVTF  S0, X0                 (-12.0_f32)
        0x9E23_0021, // UCVTF  S1, X1                 (20.0_f32)
        0x1E21_2802, // FADD   S2, S0, S1             (8.0_f32)
        0x1E20_3823, // FSUB   S3, S1, S0             (32.0_f32)
        0x1E23_0844, // FMUL   S4, S2, S3             (256.0_f32)
        0x1E22_1885, // FDIV   S5, S4, S2             (32.0_f32)
        0x1F05_0446, // FMADD  S6, S2, S5, S1         (276.0_f32)
        0x1E21_2000, // FCMP   S0, S1                 (-12.0 < 20.0 -> N=1)
        0x9E38_0002, // FCVTZS X2, S0                 (-12)
        0x9E39_00C3, // FCVTZU X3, S6                 (276)
        0x4E01_0C8A, // DUP    V10.16B, W4            (0x5A * 16)
        0x4E20_594B, // CNT    V11.16B, V10.16B       (0x04 * 16)
        0x4C40_70AC, // LD1    {V12.16B}, [X5]
        0x4E0B_018D, // TBL    V13.16B, {V12.16B}, V11.16B (0x44 * 16)
        0x6E0D_218E, // EXT    V14.16B, V12.16B, V13.16B, #4
        0x4C00_70CE, // ST1    {V14.16B}, [X6]
        0xD400_1101, // SVC    #0x88
    ];

    let src_bytes: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE,
        0xFF,
    ];
    let expected_v14_bytes: [u8; 16] = [
        0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x44, 0x44, 0x44,
        0x44,
    ];
    let expected_v14 = u128::from_le_bytes(expected_v14_bytes);

    for host_feature_mask in [0_u64, disable_avx512_fma] {
        let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
        let mut cfg = base_config(&mon, 0);
        cfg.host_feature_mask = host_feature_mask;
        assert_ne!(
            cfg.config_flags & CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD,
            0
        );

        let mut core =
            DynarmicA64::<TestJitEnv>::new(img.clone(), &mon, &cfg, CoreExecutionMode::Verify)
                .unwrap();

        let mut env = TestJitEnv::new(500);
        env.map_page(0x1000, PagePerms::RWX);
        env.map_page(0x4000, PagePerms::RW);
        env.write_insns(0x1000, &insns);
        env.write_raw_bytes(0x4000, &src_bytes);

        let mut ctx = CpuContext {
            pc: GuestVAddr::new(0x1000),
            ..CpuContext::default()
        };
        ctx.x[0] = (-12_i64).cast_unsigned();
        ctx.x[1] = 20;
        ctx.x[4] = 0x5A;
        ctx.x[5] = 0x4000;
        ctx.x[6] = 0x4020;
        core.set_context(&ctx).unwrap();

        assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x88 });

        let after = core.context().unwrap();
        assert_eq!(after.v[0], u128::from((-12.0_f32).to_bits()));
        assert_eq!(after.v[1], u128::from(20.0_f32.to_bits()));
        assert_eq!(after.v[2], u128::from(8.0_f32.to_bits()));
        assert_eq!(after.v[3], u128::from(32.0_f32.to_bits()));
        assert_eq!(after.v[4], u128::from(256.0_f32.to_bits()));
        assert_eq!(after.v[5], u128::from(32.0_f32.to_bits()));
        assert_eq!(after.v[6], u128::from(276.0_f32.to_bits()));
        assert_eq!(after.pstate.nzcv_bits(), 0x8000_0000);
        assert_eq!(after.x[2], (-12_i64).cast_unsigned());
        assert_eq!(after.x[3], 276);
        assert_eq!(after.v[10], u128::from_le_bytes([0x5A; 16]));
        assert_eq!(after.v[11], u128::from_le_bytes([0x04; 16]));
        assert_eq!(after.v[12], u128::from_le_bytes(src_bytes));
        assert_eq!(after.v[13], u128::from_le_bytes([0x44; 16]));
        assert_eq!(after.v[14], expected_v14);
        assert_eq!(
            env.read_raw_u64(0x4020),
            u64::from_le_bytes(expected_v14_bytes[..8].try_into().unwrap())
        );
        assert_eq!(
            env.read_raw_u64(0x4028),
            u64::from_le_bytes(expected_v14_bytes[8..].try_into().unwrap())
        );
    }
}

fn run_frint_step(
    core: &mut DynarmicA64<TestJitEnv>,
    env: &mut TestJitEnv,
    pc: u64,
    fpcr: u32,
    v1: u128,
) -> CpuContext {
    let mut ctx = CpuContext {
        pc: GuestVAddr::new(pc),
        fpcr: Fpcr::new(fpcr),
        fpsr: Fpsr::new(0),
        ..CpuContext::default()
    };
    ctx.v[1] = v1;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(env), HaltReason::StepComplete);
    core.context().unwrap()
}

fn assert_frintx_rmodes(core: &mut DynarmicA64<TestJitEnv>, env: &mut TestJitEnv) {
    let rmode_cases: [(u32, [(f64, f64); 4]); 4] = [
        (
            0x0000_0000,
            [(1.25, 1.0), (1.75, 2.0), (-1.25, -1.0), (-1.75, -2.0)],
        ), // RN
        (
            0x0040_0000,
            [(1.25, 2.0), (1.75, 2.0), (-1.25, -1.0), (-1.75, -1.0)],
        ), // RP
        (
            0x0080_0000,
            [(1.25, 1.0), (1.75, 1.0), (-1.25, -2.0), (-1.75, -2.0)],
        ), // RM
        (
            0x00C0_0000,
            [(1.25, 1.0), (1.75, 1.0), (-1.25, -1.0), (-1.75, -1.0)],
        ), // RZ
    ];
    for (fpcr_rmode, samples) in rmode_cases {
        for (input, expected) in samples {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "test inputs are exact binary fractions representable in f32"
            )]
            let input_f32 = input as f32;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "test expected integers are exact in f32"
            )]
            let expected_f32 = expected as f32;

            let after_s = run_frint_step(
                core,
                env,
                0x1008,
                fpcr_rmode,
                u128::from(input_f32.to_bits()),
            );
            assert_eq!(after_s.v[0], u128::from(expected_f32.to_bits()));
            assert_eq!(after_s.fpsr.raw() & Fpsr::IXC_BIT, Fpsr::IXC_BIT);

            let after_d =
                run_frint_step(core, env, 0x100C, fpcr_rmode, u128::from(input.to_bits()));
            assert_eq!(after_d.v[0], u128::from(expected.to_bits()));
            assert_eq!(after_d.fpsr.raw() & Fpsr::IXC_BIT, Fpsr::IXC_BIT);
        }

        // Exact integer 2.0 must not raise IXC in any rounding mode.
        let exact_s = run_frint_step(core, env, 0x1008, fpcr_rmode, u128::from(2.0_f32.to_bits()));
        assert_eq!(exact_s.v[0], u128::from(2.0_f32.to_bits()));
        assert_eq!(exact_s.fpsr.raw() & Fpsr::IXC_BIT, 0);

        let exact_d = run_frint_step(core, env, 0x100C, fpcr_rmode, u128::from(2.0_f64.to_bits()));
        assert_eq!(exact_d.v[0], u128::from(2.0_f64.to_bits()));
        assert_eq!(exact_d.fpsr.raw() & Fpsr::IXC_BIT, 0);
    }
}

#[test]
fn real_jit_b7_d50_frint_rounding_and_inexact_flag() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let mut env = TestJitEnv::new(500);
    env.map_page(0x1000, PagePerms::RWX);
    #[rustfmt::skip]
    let insns: [u32; 7] = [
        0x1E26_4020, // 0x1000: FRINTA S0, S1
        0x1E66_4020, // 0x1004: FRINTA D0, D1
        0x1E27_4020, // 0x1008: FRINTX S0, S1
        0x1E67_4020, // 0x100C: FRINTX D0, D1
        0x1E24_4020, // 0x1010: FRINTN S0, S1
        0x1E64_4020, // 0x1014: FRINTN D0, D1
        0x4E21_8820, // 0x1018: FRINTN V0.4S, V1.4S
    ];
    env.write_insns(0x1000, &insns);

    // 1. [B7] FRINTA S/D: tie away from zero with FPSR.IXC == 0.
    let frinta_cases: [(f64, f64); 4] = [(2.5, 3.0), (-2.5, -3.0), (1.5, 2.0), (-1.5, -2.0)];
    for (input, expected) in frinta_cases {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "test inputs are exact binary fractions representable in f32"
        )]
        let input_f32 = input as f32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "test expected integers are exact in f32"
        )]
        let expected_f32 = expected as f32;

        let after_s = run_frint_step(
            &mut core,
            &mut env,
            0x1000,
            0,
            u128::from(input_f32.to_bits()),
        );
        assert_eq!(after_s.v[0], u128::from(expected_f32.to_bits()));
        assert_eq!(after_s.fpsr.raw() & Fpsr::IXC_BIT, 0);

        let after_d = run_frint_step(&mut core, &mut env, 0x1004, 0, u128::from(input.to_bits()));
        assert_eq!(after_d.v[0], u128::from(expected.to_bits()));
        assert_eq!(after_d.fpsr.raw() & Fpsr::IXC_BIT, 0);
    }

    // 2. [B7] FRINTX S/D across all 4 FPCR.RMode (RN, RP, RM, RZ):
    //    inexact inputs set FPSR.IXC == 0x10; exact integer 2.0 leaves FPSR.IXC == 0.
    assert_frintx_rmodes(&mut core, &mut env);

    // 3. [D50] Non-exact SSE4.1 fast paths (FRINTN S/D and vector FRINTN V0.4S, V1.4S)
    //    must suppress host precision exception (_MM_FROUND_NO_EXC) so FPSR.IXC stays 0.
    let after_frintn_s = run_frint_step(
        &mut core,
        &mut env,
        0x1010,
        0,
        u128::from(2.5_f32.to_bits()),
    );
    assert_eq!(after_frintn_s.v[0], u128::from(2.0_f32.to_bits()));
    assert_eq!(after_frintn_s.fpsr.raw() & Fpsr::IXC_BIT, 0);

    let after_frintn_d = run_frint_step(
        &mut core,
        &mut env,
        0x1014,
        0,
        u128::from(2.5_f64.to_bits()),
    );
    assert_eq!(after_frintn_d.v[0], u128::from(2.0_f64.to_bits()));
    assert_eq!(after_frintn_d.fpsr.raw() & Fpsr::IXC_BIT, 0);

    let mut vec_in_bytes = [0_u8; 16];
    let vec_in = [2.5_f32, -2.5_f32, 1.5_f32, -1.5_f32];
    for (lane, val) in vec_in.iter().enumerate() {
        vec_in_bytes[lane * 4..(lane + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let mut vec_expected_bytes = [0_u8; 16];
    let vec_expected = [2.0_f32, -2.0_f32, 2.0_f32, -2.0_f32];
    for (lane, val) in vec_expected.iter().enumerate() {
        vec_expected_bytes[lane * 4..(lane + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let after_frintn_v = run_frint_step(
        &mut core,
        &mut env,
        0x1018,
        0,
        u128::from_le_bytes(vec_in_bytes),
    );
    assert_eq!(after_frintn_v.v[0], u128::from_le_bytes(vec_expected_bytes));
    assert_eq!(after_frintn_v.fpsr.raw() & Fpsr::IXC_BIT, 0);
}

#[test]
fn real_jit_b3_basic_block_upper_bound_caps_straight_line_nops_at_64() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let base = 0x1000_u64;
    let mut env = TestJitEnv::new(1);
    env.map_page(base, PagePerms::RWX);

    // 80 straight-line NOPs followed by BRK #0x77.
    let mut insns = vec![0xD503_201F_u32; 80];
    insns.push(0xD420_0EE0_u32);
    env.write_insns(base, &insns);

    let ctx = CpuContext {
        pc: GuestVAddr::new(base),
        ..CpuContext::default()
    };
    core.set_context(&ctx).unwrap();

    let halt = core.run(&mut env);
    assert_eq!(halt, HaltReason::TicksExhausted);

    let after = core.context().unwrap();
    assert_eq!(
        after.pc,
        GuestVAddr::new(base + crate::DYNARMIC_MAX_BLOCK_INSTRUCTIONS * 4)
    );
    assert_eq!(env.ticks_added, crate::DYNARMIC_MAX_BLOCK_INSTRUCTIONS);
    assert_eq!(env.ticks_remaining, 0);
}

fn pack_u32x4(w0: u32, w1: u32, w2: u32, w3: u32) -> u128 {
    u128::from(w0) | (u128::from(w1) << 32) | (u128::from(w2) << 64) | (u128::from(w3) << 96)
}

fn pack_u64x2(lo: u64, hi: u64) -> u128 {
    u128::from(lo) | (u128::from(hi) << 64)
}

fn run_single_insn_with_ctx(insn: u32, init: CpuContext) -> (HaltReason, CpuContext) {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let base = 0x1000_u64;
    let mut env = TestJitEnv::new(100);
    env.map_page(base, PagePerms::RWX);
    // Execute the target instruction followed by SVC #0.
    env.write_insns(base, &[insn, 0xD400_0001_u32]);

    let mut ctx = init;
    ctx.pc = GuestVAddr::new(base);
    core.set_context(&ctx).unwrap();

    let halt = core.run(&mut env);
    let after = core.context().unwrap();
    (halt, after)
}

#[test]
fn real_jit_amberlith_sdiv32_zero_and_int_min() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let base = 0x1000_u64;
    let mut env = TestJitEnv::new(100);
    env.map_page(base, PagePerms::RWX);
    // SDIV W0, W1, W2; SVC #0
    env.write_insns(base, &[0x1AC2_0C20_u32, 0xD400_0001_u32]);

    let cases: [(u32, u32, u32); 4] = [
        (0x1234_5678, 0, 0),
        (0x8000_0000, 0, 0),
        (0x8000_0000, 0xFFFF_FFFF, 0x8000_0000),
        (0xFFFF_FFF9, 2, 0xFFFF_FFFD), // -7 / 2 == -3
    ];

    for (lhs, rhs, expected) in cases {
        let mut ctx = CpuContext {
            pc: GuestVAddr::new(base),
            ..CpuContext::default()
        };
        ctx.x[0] = 0xDEAD_BEEF;
        ctx.x[1] = u64::from(lhs);
        ctx.x[2] = u64::from(rhs);
        core.set_context(&ctx).unwrap();
        env.ticks_remaining = 100;

        let halt = core.run(&mut env);
        assert_eq!(halt, HaltReason::Svc { imm: 0 });
        let after = core.context().unwrap();
        assert_eq!(after.x[0], u64::from(expected));
    }
}

struct FastmemJitTestEnv {
    code_base: u64,
    code_words: Vec<u32>,
    ticks_remaining: u64,
    read_u64_callbacks: Vec<u64>,
    write_u64_callbacks: Vec<(u64, u64)>,
}

impl CpuEnv for FastmemJitTestEnv {
    fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        let off = addr
            .get()
            .checked_sub(self.code_base)
            .ok_or(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            })?;
        let idx = usize::try_from(off / 4).unwrap_or(usize::MAX);
        self.code_words.get(idx).copied().ok_or(CpuMemoryFault {
            addr,
            size: ByteLen::new(4),
            access: MemoryAccessKind::Execute,
            kind: MemoryFaultKind::Unmapped,
        })
    }

    fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(1),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Unmapped,
        })
    }
    fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(2),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Unmapped,
        })
    }
    fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(4),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Unmapped,
        })
    }
    fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        self.read_u64_callbacks.push(addr.get());
        Ok(0xDEAD_BEEF_CAFE_BABE)
    }
    fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(16),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Unmapped,
        })
    }
    fn write_u8(&mut self, addr: GuestVAddr, _v: u8) -> Result<(), CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(1),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::PermissionDenied,
        })
    }
    fn write_u16(&mut self, addr: GuestVAddr, _v: u16) -> Result<(), CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(2),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::PermissionDenied,
        })
    }
    fn write_u32(&mut self, addr: GuestVAddr, _v: u32) -> Result<(), CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(4),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::PermissionDenied,
        })
    }
    fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault> {
        self.write_u64_callbacks.push((addr.get(), value));
        Ok(())
    }
    fn write_u128(&mut self, addr: GuestVAddr, _v: u128) -> Result<(), CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(16),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::PermissionDenied,
        })
    }
    fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        self.read_u8(addr)
    }
    fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        self.read_u16(addr)
    }
    fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        self.read_u32(addr)
    }
    fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        self.read_u64(addr)
    }
    fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        self.read_u128(addr)
    }
    fn write_exclusive_u8(
        &mut self,
        addr: GuestVAddr,
        v: u8,
        _e: u8,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_u8(addr, v).map(|()| true)
    }
    fn write_exclusive_u16(
        &mut self,
        addr: GuestVAddr,
        v: u16,
        _e: u16,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_u16(addr, v).map(|()| true)
    }
    fn write_exclusive_u32(
        &mut self,
        addr: GuestVAddr,
        v: u32,
        _e: u32,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_u32(addr, v).map(|()| true)
    }
    fn write_exclusive_u64(
        &mut self,
        addr: GuestVAddr,
        v: u64,
        _e: u64,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_u64(addr, v).map(|()| true)
    }
    fn write_exclusive_u128(
        &mut self,
        addr: GuestVAddr,
        v: u128,
        _e: u128,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_u128(addr, v).map(|()| true)
    }
    fn clear_exclusive(&mut self) {}
    fn data_cache_op(&mut self, _op: DataCacheOp, _addr: GuestVAddr) -> Result<(), CpuMemoryFault> {
        Ok(())
    }
    fn instruction_cache_op(&mut self, _op: InstructionCacheOp, _addr: GuestVAddr) {}
    fn add_ticks(&mut self, ticks: u64) {
        self.ticks_remaining = self.ticks_remaining.saturating_sub(ticks);
    }
    fn ticks_remaining(&self) -> u64 {
        self.ticks_remaining
    }
    fn cntpct_el0(&self) -> u64 {
        0
    }
    fn cntfrq_el0(&self) -> u32 {
        CNTFRQ_DEFAULT
    }
}

#[test]
fn real_jit_amberlith_sm4ekey_and_sm4e_worked_example() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut key_core =
        DynarmicA64::<TestJitEnv>::new(img.clone(), &mon, &cfg, CoreExecutionMode::Exact).unwrap();
    let mut enc_core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let base = 0x1000_u64;
    let mut key_env = TestJitEnv::new(100);
    key_env.map_page(base, PagePerms::RWX);
    // SM4EKEY V0.4S, V1.4S, V2.4S; SVC #0
    key_env.write_insns(base, &[0xCE62_C820_u32, 0xD400_0001_u32]);

    let mut enc_env = TestJitEnv::new(100);
    enc_env.map_page(base, PagePerms::RWX);
    // SM4E V0.4S, V1.4S; SVC #0
    enc_env.write_insns(base, &[0xCEC0_8420_u32, 0xD400_0001_u32]);

    // GM/T 0002-2012 SM4 worked example: K0..K3 = MK ^ FK, CK0..CK3 -> rk0..rk3.
    let k_init = pack_u32x4(0xA292_FFA1, 0xDF01_FEBF, 0x99A1_2B0F, 0xC424_10CC);
    let ck: [[u32; 4]; 8] = [
        [0x0007_0E15, 0x1C23_2A31, 0x383F_464D, 0x545B_6269],
        [0x7077_7E85, 0x8C93_9AA1, 0xA8AF_B6BD, 0xC4CB_D2D9],
        [0xE0E7_EEF5, 0xFC03_0A11, 0x181F_262D, 0x343B_4249],
        [0x5057_5E65, 0x6C73_7A81, 0x888F_969D, 0xA4AB_B2B9],
        [0xC0C7_CED5, 0xDCE3_EAF1, 0xF8FF_060D, 0x141B_2229],
        [0x3037_3E45, 0x4C53_5A61, 0x686F_767D, 0x848B_9299],
        [0xA0A7_AEB5, 0xBCC3_CAD1, 0xD8DF_E6ED, 0xF4FB_0209],
        [0x1017_1E25, 0x2C33_3A41, 0x484F_565D, 0x646B_7279],
    ];

    let mut key_state = k_init;
    let mut block = pack_u32x4(0x0123_4567, 0x89AB_CDEF, 0xFEDC_BA98, 0x7654_3210);

    for (round, round_ck) in ck.iter().enumerate() {
        let mut kctx = CpuContext {
            pc: GuestVAddr::new(base),
            ..CpuContext::default()
        };
        kctx.v[1] = key_state;
        kctx.v[2] = pack_u32x4(round_ck[0], round_ck[1], round_ck[2], round_ck[3]);
        key_core.set_context(&kctx).unwrap();
        key_env.ticks_remaining = 100;
        assert_eq!(key_core.run(&mut key_env), HaltReason::Svc { imm: 0 });
        key_state = key_core.context().unwrap().v[0];
        if round == 0 {
            assert_eq!(
                key_state,
                pack_u32x4(0xF121_86F9, 0x4166_2B61, 0x5A6A_B19A, 0x7BA9_2077)
            );
        }

        let mut ectx = CpuContext {
            pc: GuestVAddr::new(base),
            ..CpuContext::default()
        };
        ectx.v[0] = block;
        ectx.v[1] = key_state;
        enc_core.set_context(&ectx).unwrap();
        enc_env.ticks_remaining = 100;
        assert_eq!(enc_core.run(&mut enc_env), HaltReason::Svc { imm: 0 });
        block = enc_core.context().unwrap().v[0];
    }

    // Reverse final 4 words per SM4 specification: ciphertext is 681edf34 d206965e 86b3e94f 536e4246.
    assert_eq!(
        block,
        pack_u32x4(0x536E_4246, 0x86B3_E94F, 0xD206_965E, 0x681E_DF34)
    );
}

#[test]
fn real_jit_amberlith_sqshlu_8_16_64_bit_lanes_and_qc() {
    const QC_BIT: u32 = 1 << 27;

    // SQSHLU V0.8B, V1.8B, #1 (0x2F09_6420): negative -> 0 (QC=1), 0x7F<<1 -> 0xFE (no sat).
    let mut ctx = CpuContext::default();
    ctx.v[1] = pack_u64x2(0xFE3F_0001_FF80_7F40, 0);
    let (halt, after) = run_single_insn_with_ctx(0x2F09_6420, ctx);
    assert_eq!(halt, HaltReason::Svc { imm: 0 });
    assert_eq!(after.v[0], pack_u64x2(0x007E_0002_0000_FE80, 0));
    assert_ne!(after.fpsr.raw() & QC_BIT, 0);

    let mut ctx = CpuContext::default();
    ctx.v[1] = pack_u64x2(0x7F40_2010_0804_0201, 0);
    let (halt, after) = run_single_insn_with_ctx(0x2F09_6420, ctx);
    assert_eq!(halt, HaltReason::Svc { imm: 0 });
    assert_eq!(after.v[0], pack_u64x2(0xFE80_4020_1008_0402, 0));
    assert_eq!(after.fpsr.raw() & QC_BIT, 0);

    // SQSHLU V0.4H, V1.4H, #2 (0x2F12_6420): 0x4000<<2 -> 0xFFFF (sat), 0x3FFF<<2 -> 0xFFFC, neg -> 0.
    let mut ctx = CpuContext::default();
    ctx.v[1] = pack_u64x2(0xFFFF_8000_3FFF_4000, 0);
    let (halt, after) = run_single_insn_with_ctx(0x2F12_6420, ctx);
    assert_eq!(halt, HaltReason::Svc { imm: 0 });
    assert_eq!(after.v[0], pack_u64x2(0x0000_0000_FFFC_FFFF, 0));
    assert_ne!(after.fpsr.raw() & QC_BIT, 0);

    // SQSHLU V0.2D, V1.2D, #1 (0x6F41_6420): high-32-bit values must not truncate to 32-bit int.
    let mut ctx = CpuContext::default();
    ctx.v[1] = pack_u64x2(0x0000_0001_0000_0000, 0x4000_0000_0000_0000);
    let (halt, after) = run_single_insn_with_ctx(0x6F41_6420, ctx);
    assert_eq!(halt, HaltReason::Svc { imm: 0 });
    assert_eq!(
        after.v[0],
        pack_u64x2(0x0000_0002_0000_0000, 0x8000_0000_0000_0000)
    );
    assert_eq!(after.fpsr.raw() & QC_BIT, 0);
}

#[test]
fn real_jit_amberlith_frint_and_frsqrte_preserve_ixc_and_edge_cases() {
    let run_fp = |insn: u32, v1: u128, init_fpsr: u32| -> CpuContext {
        let mut ctx = CpuContext {
            fpcr: Fpcr::new(0),
            fpsr: Fpsr::new(init_fpsr),
            ..CpuContext::default()
        };
        ctx.v[1] = v1;
        let (halt, after) = run_single_insn_with_ctx(insn, ctx);
        assert_eq!(halt, HaltReason::Svc { imm: 0 });
        after
    };

    // Scalar non-exact FRINTN / FRINTP / FRINTM / FRINTZ (S0, S1):
    // FPSR.IXC must stay 0 when previously 0, and stay 1 when previously 1.
    let scalar_frint_cases: [(u32, f32, f32); 4] = [
        (0x1E24_4020, 1.5_f32, 2.0_f32),    // FRINTN S0, S1
        (0x1E24_C020, 1.25_f32, 2.0_f32),   // FRINTP S0, S1
        (0x1E25_4020, 1.75_f32, 1.0_f32),   // FRINTM S0, S1
        (0x1E25_C020, -1.75_f32, -1.0_f32), // FRINTZ S0, S1
    ];
    for (insn, input, expected) in scalar_frint_cases {
        let after_clear = run_fp(insn, u128::from(input.to_bits()), 0);
        assert_eq!(after_clear.v[0], u128::from(expected.to_bits()));
        assert_eq!(after_clear.fpsr.raw() & 0x1F, 0);

        let after_sticky = run_fp(insn, u128::from(input.to_bits()), Fpsr::IXC_BIT);
        assert_eq!(after_sticky.v[0], u128::from(expected.to_bits()));
        assert_eq!(after_sticky.fpsr.raw() & Fpsr::IXC_BIT, Fpsr::IXC_BIT);
    }

    // Vector non-exact FRINTN / FRINTP / FRINTM / FRINTZ (V0.4S, V1.4S).
    let vec_in = pack_u32x4(
        1.25_f32.to_bits(),
        2.5_f32.to_bits(),
        (-1.75_f32).to_bits(),
        3.1_f32.to_bits(),
    );
    let vec_frint_cases: [(u32, [f32; 4]); 4] = [
        (0x4E21_8820, [1.0, 2.0, -2.0, 3.0]), // FRINTN V0.4S, V1.4S
        (0x4EA1_8820, [2.0, 3.0, -1.0, 4.0]), // FRINTP V0.4S, V1.4S
        (0x4E21_9820, [1.0, 2.0, -2.0, 3.0]), // FRINTM V0.4S, V1.4S
        (0x4EA1_9820, [1.0, 2.0, -1.0, 3.0]), // FRINTZ V0.4S, V1.4S
    ];
    for (insn, expected) in vec_frint_cases {
        let exp_v = pack_u32x4(
            expected[0].to_bits(),
            expected[1].to_bits(),
            expected[2].to_bits(),
            expected[3].to_bits(),
        );
        let after_clear = run_fp(insn, vec_in, 0);
        assert_eq!(after_clear.v[0], exp_v);
        assert_eq!(after_clear.fpsr.raw() & 0x1F, 0);

        let after_sticky = run_fp(insn, vec_in, Fpsr::IXC_BIT);
        assert_eq!(after_sticky.v[0], exp_v);
        assert_eq!(after_sticky.fpsr.raw() & Fpsr::IXC_BIT, Fpsr::IXC_BIT);
    }

    // Scalar FRSQRTE S0, S1 (0x7EA1_D820):
    // - normal input: IXC stays 0 when clear, stays 1 when sticky.
    let rsq_norm_clear = run_fp(0x7EA1_D820, u128::from(2.0_f32.to_bits()), 0);
    assert_eq!(rsq_norm_clear.fpsr.raw() & 0x1F, 0);
    let rsq_norm_sticky = run_fp(0x7EA1_D820, u128::from(2.0_f32.to_bits()), Fpsr::IXC_BIT);
    assert_eq!(rsq_norm_sticky.fpsr.raw() & Fpsr::IXC_BIT, Fpsr::IXC_BIT);

    // - edge case 0.0 -> +inf, DZC (0x02) only, no IXC.
    let rsq_zero = run_fp(0x7EA1_D820, u128::from(0.0_f32.to_bits()), 0);
    assert_eq!(rsq_zero.v[0], u128::from(0x7F80_0000_u32));
    assert_eq!(rsq_zero.fpsr.raw() & 0x1F, 0x02);

    // - edge case -1.0 -> IOC (0x01) only, no IXC.
    let rsq_neg = run_fp(0x7EA1_D820, u128::from((-1.0_f32).to_bits()), 0);
    assert_eq!(rsq_neg.fpsr.raw() & 0x1F, 0x01);

    // Vector FRSQRTE V0.4S, V1.4S (0x6EA1_D820): normal inputs preserve IXC (both 0 and 1).
    let rsq_vec_in = pack_u32x4(
        2.0_f32.to_bits(),
        3.0_f32.to_bits(),
        4.0_f32.to_bits(),
        5.0_f32.to_bits(),
    );
    let rsq_vec_clear = run_fp(0x6EA1_D820, rsq_vec_in, 0);
    assert_eq!(rsq_vec_clear.fpsr.raw() & 0x1F, 0);
    let rsq_vec_sticky = run_fp(0x6EA1_D820, rsq_vec_in, Fpsr::IXC_BIT);
    assert_eq!(rsq_vec_sticky.fpsr.raw() & Fpsr::IXC_BIT, Fpsr::IXC_BIT);
}

#[test]
fn real_jit_amberlith_mrs_cntvct_daif_and_unknown_unallocated() {
    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let mut core =
        DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();

    let base = 0x1000_u64;
    let mut env = TestJitEnv::new(100);
    env.cntpct_value = 0x1234_5678_9ABC_DEF0;
    env.map_page(base, PagePerms::RWX);
    // MRS X0, CNTVCT_EL0; MRS X1, DAIF; SVC #0
    env.write_insns(base, &[0xD53B_E040_u32, 0xD53B_4221_u32, 0xD400_0001_u32]);

    let mut ctx = CpuContext {
        pc: GuestVAddr::new(base),
        ..CpuContext::default()
    };
    ctx.x[1] = 0xCAFE_BABE;
    core.set_context(&ctx).unwrap();

    let halt = core.run(&mut env);
    assert_eq!(halt, HaltReason::Svc { imm: 0 });
    let after = core.context().unwrap();
    assert_eq!(after.x[0], 0x1234_5678_9ABC_DEF0);
    assert_eq!(after.x[1], 0);

    // Unknown MRS (MRS X2, MIDR_EL1 = 0xD538_0002) must return UndefinedInstruction, not abort.
    let (undef_halt, _) = run_single_insn_with_ctx(0xD538_0002, CpuContext::default());
    assert_eq!(
        undef_halt,
        HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(base),
            opcode: 0xD538_0002,
        }
    );

    // Unknown MSR (MSR MIDR_EL1, X0 = 0xD518_0000) must also return UndefinedInstruction, not abort.
    let (msr_undef_halt, _) = run_single_insn_with_ctx(0xD518_0000, CpuContext::default());
    assert_eq!(
        msr_undef_halt,
        HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(base),
            opcode: 0xD518_0000,
        }
    );
}

#[test]
fn real_jit_amberlith_sqrshl_uqrshl_sqdmlal_sqdmlsl_sqdmull_and_scalar_sqrshrn() {
    const QC_BIT: u32 = 1 << 27;

    let run_v3 = |insn: u32, v0: u128, v1: u128, v2: u128| -> CpuContext {
        let mut ctx = CpuContext {
            fpsr: Fpsr::new(0),
            ..CpuContext::default()
        };
        ctx.v[0] = v0;
        ctx.v[1] = v1;
        ctx.v[2] = v2;
        let (halt, after) = run_single_insn_with_ctx(insn, ctx);
        assert_eq!(halt, HaltReason::Svc { imm: 0 });
        after
    };

    // Scalar SQRSHL S0, S1, S2 (0x5EA2_5C20): saturate left + rounding right shift.
    let after = run_v3(0x5EA2_5C20, 0, u128::from(0x4000_0000_u32), 2);
    assert_eq!(after.v[0], u128::from(0x7FFF_FFFF_u32));
    assert_ne!(after.fpsr.raw() & QC_BIT, 0);

    let after = run_v3(0x5EA2_5C20, 0, 5, 0xFF); // shift = -1 -> round(5/2) = 3
    assert_eq!(after.v[0], 3);
    assert_eq!(after.fpsr.raw() & QC_BIT, 0);

    // Scalar UQRSHL S0, S1, S2 (0x7EA2_5C20): saturate left + rounding right shift.
    let after = run_v3(0x7EA2_5C20, 0, u128::from(0x8000_0000_u32), 1);
    assert_eq!(after.v[0], u128::from(0xFFFF_FFFF_u32));
    assert_ne!(after.fpsr.raw() & QC_BIT, 0);

    let after = run_v3(0x7EA2_5C20, 0, 7, 0xFF); // shift = -1 -> round(7/2) = 4
    assert_eq!(after.v[0], 4);
    assert_eq!(after.fpsr.raw() & QC_BIT, 0);

    // Vector SQRSHL V0.4S, V1.4S, V2.4S (0x4EA2_5C20): lane0 sat left, lane1 rounding right (5 >> 1 -> 3).
    let after = run_v3(
        0x4EA2_5C20,
        0,
        pack_u32x4(0x4000_0000, 5, 0, 0),
        pack_u32x4(2, 0xFF, 0, 0),
    );
    assert_eq!(after.v[0], pack_u32x4(0x7FFF_FFFF, 3, 0, 0));
    assert_ne!(after.fpsr.raw() & QC_BIT, 0);

    // Vector UQRSHL V0.4S, V1.4S, V2.4S (0x6EA2_5C20): lane0 sat left, lane1 rounding right (7 >> 1 -> 4).
    let after = run_v3(
        0x6EA2_5C20,
        0,
        pack_u32x4(0x8000_0000, 7, 0, 0),
        pack_u32x4(1, 0xFF, 0, 0),
    );
    assert_eq!(after.v[0], pack_u32x4(0xFFFF_FFFF, 4, 0, 0));
    assert_ne!(after.fpsr.raw() & QC_BIT, 0);

    // Vector SQDMLAL V2.4S, V0.4H, V1.4H (0x0E61_9002): INT16_MIN * INT16_MIN saturates 2*a*b -> INT32_MAX
    // BEFORE saturating add with INT32_MIN, giving INT32_MAX + INT32_MIN == -1 (0xFFFFFFFF) and QC=1.
    let after = run_v3(
        0x0E61_9002,
        pack_u64x2(0x0003_8000, 0),
        pack_u64x2(0x0004_8000, 0),
        pack_u64x2(0x0000_000A_8000_0000, 0),
    );
    assert_eq!(after.v[2], pack_u32x4(0xFFFF_FFFF, 34, 0, 0));
    assert_ne!(after.fpsr.raw() & QC_BIT, 0);

    // Scalar SQDMLAL S2, H0, H1 (0x5E61_9002): INT16_MIN * INT16_MIN + INT32_MIN -> -1, QC=1.
    let after = run_v3(0x5E61_9002, 0x8000, 0x8000, u128::from(0x8000_0000_u32));
    assert_eq!(after.v[2], u128::from(0xFFFF_FFFF_u32));
    assert_ne!(after.fpsr.raw() & QC_BIT, 0);

    // Scalar SQDMLSL S2, H0, H1 (0x5E61_B002): 10 - 2*3*4 = -14 (0xFFFFFFF2).
    let after = run_v3(0x5E61_B002, 3, 4, 10);
    assert_eq!(after.v[2], u128::from(0xFFFF_FFF2_u32));
    assert_eq!(after.fpsr.raw() & QC_BIT, 0);

    // Scalar SQDMULL S2, H0, H1 (0x5E61_D002): INT16_MIN * INT16_MIN -> 0x7FFFFFFF, QC=1.
    let after = run_v3(0x5E61_D002, 0x8000, 0x8000, 0);
    assert_eq!(after.v[2], u128::from(0x7FFF_FFFF_u32));
    assert_ne!(after.fpsr.raw() & QC_BIT, 0);

    // Scalar indexed SQDMLAL S2, H0, V1.H[2] (0x5F61_3002): 100 + 2 * 5 * 7 = 170.
    let after = run_v3(0x5F61_3002, 5, pack_u64x2(0x0000_0007_0000_0000, 0), 100);
    assert_eq!(after.v[2], 170);
    assert_eq!(after.fpsr.raw() & QC_BIT, 0);

    // Vector indexed SQDMLSL V2.4S, V0.4H, V1.H[1] (0x0F51_7002): lane0 50 - 2*3*6 = 14.
    let after = run_v3(0x0F51_7002, 3, pack_u64x2(0x0006_0000, 0), 50);
    assert_eq!(after.v[2], pack_u32x4(14, 0, 0, 0));
    assert_eq!(after.fpsr.raw() & QC_BIT, 0);

    // Scalar SQRSHRN H0, S1, #4 (0x5F1C_9C20): (0x108 + 8) >> 4 = 0x11; overflow -> 0x7FFF (QC=1).
    let after = run_v3(0x5F1C_9C20, 0, 0x108, 0);
    assert_eq!(after.v[0], 0x11);
    assert_eq!(after.fpsr.raw() & QC_BIT, 0);
    let after = run_v3(0x5F1C_9C20, 0, 0x7FFF_FF00, 0);
    assert_eq!(after.v[0], 0x7FFF);
    assert_ne!(after.fpsr.raw() & QC_BIT, 0);

    // Scalar SQRSHRUN H0, S1, #4 (0x7F1C_8C20): (-16+8)>>4 = -1 -> 0 (QC=1), pos overflow -> 0xFFFF (QC=1).
    let after = run_v3(0x7F1C_8C20, 0, u128::from(0xFFFF_FFF0_u32), 0);
    assert_eq!(after.v[0], 0);
    assert_ne!(after.fpsr.raw() & QC_BIT, 0);
    let after = run_v3(0x7F1C_8C20, 0, 0x0010_0008, 0);
    assert_eq!(after.v[0], 0xFFFF);
    assert_ne!(after.fpsr.raw() & QC_BIT, 0);

    // Scalar UQRSHRN H0, S1, #4 (0x7F1C_9C20): (0x108 + 8) >> 4 = 0x11; overflow -> 0xFFFF (QC=1).
    let after = run_v3(0x7F1C_9C20, 0, 0x108, 0);
    assert_eq!(after.v[0], 0x11);
    assert_eq!(after.fpsr.raw() & QC_BIT, 0);
    let after = run_v3(0x7F1C_9C20, 0, 0x0010_0000, 0);
    assert_eq!(after.v[0], 0xFFFF);
    assert_ne!(after.fpsr.raw() & QC_BIT, 0);
}

#[test]
fn real_jit_w5b_shared_physical_fastmem_direct_rw_and_ro_noaccess_traps() {
    use std::sync::Arc;
    use viberden_host_mem::{
        DeviceMemory, FastmemArena, FlatGuestMap, HostMemory, HostMemoryConfig, NoopProducerLander,
        VmProtect, probe_allocation_granularity, probe_host_page_size,
    };
    use viberden_types::addr::GuestPAddr;

    // Standalone `ProtectionMirrorOnly` arena must fail closed.
    let standalone = Arc::new(FastmemArena::new(24).unwrap());
    assert!(matches!(
        crate::fastmem_arena_owner(standalone),
        Err(DynarmicCoreError::Validation(_))
    ));

    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(gran.saturating_mul(4));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 36).unwrap();

    let writable_va = gran;
    let readonly_va = gran.saturating_mul(2);
    let no_access_va = gran.saturating_mul(3);

    arena
        .map_physical_range(writable_va, 0, gran, VmProtect::ReadWrite)
        .unwrap();
    arena
        .map_physical_range(readonly_va, gran, gran, VmProtect::ReadOnly)
        .unwrap();

    let host_cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: viberden_memory_model::PageRewatchConfig::Always,
        read_trap_mode: viberden_memory_model::ReadTrapMode::Owner,
        write_log_max_writers: 2,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        host_cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    let seed_val: u64 = 0x1122_3344_5566_7788;
    let store_val: u64 = 0xCAFE_F00D_1234_5678;
    arena
        .write_committed(writable_va, &seed_val.to_le_bytes())
        .unwrap();

    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg = base_config(&mon, 0);
    let owner = crate::fastmem_arena_owner(Arc::clone(&arena)).unwrap();
    let mut core = DynarmicA64::<FastmemJitTestEnv>::new_with_fastmem(
        img,
        &mon,
        &cfg,
        CoreExecutionMode::Exact,
        owner,
    )
    .unwrap();

    let code_base = 0x1000_u64;
    let mut env = FastmemJitTestEnv {
        code_base,
        code_words: vec![
            0xF940_0001, // LDR X1, [X0]       (fastmem RW direct read)
            0xF900_0402, // STR X2, [X0, #8]   (fastmem RW direct write)
            0xF900_0062, // STR X2, [X3]       (RO fastmem trap -> Rust write_u64 callback)
            0xF940_00A4, // LDR X4, [X5]       (NoAccess fastmem trap -> Rust read_u64 callback)
            0xD420_0840, // BRK #0x42
        ],
        ticks_remaining: 100,
        read_u64_callbacks: Vec::new(),
        write_u64_callbacks: Vec::new(),
    };

    let mut ctx = CpuContext {
        pc: GuestVAddr::new(code_base),
        ..CpuContext::default()
    };
    ctx.x[0] = writable_va;
    ctx.x[2] = store_val;
    ctx.x[3] = readonly_va;
    ctx.x[5] = no_access_va;
    core.set_context(&ctx).unwrap();

    let halt = core.run(&mut env);
    assert_eq!(
        halt,
        HaltReason::Breakpoint {
            imm: 0x42,
            pc: GuestVAddr::new(code_base + 16),
        }
    );

    let after = core.context().unwrap();
    // Direct fastmem load matched `seed_val` without invoking `read_u64`.
    assert_eq!(after.x[1], seed_val);
    // Direct fastmem store is visible in `DeviceMemory` at `paddr = 8` without invoking `write_u64`.
    let mut phys_bytes = [0_u8; 8];
    host.read_physical_bytes(GuestPAddr::new(8), &mut phys_bytes)
        .unwrap();
    assert_eq!(u64::from_le_bytes(phys_bytes), store_val);
    // RO store trapped to `write_u64` callback at `readonly_va` ONLY (not `writable_va + 8`!).
    assert_eq!(env.write_u64_callbacks, vec![(readonly_va, store_val)]);
    // NoAccess load trapped to `read_u64` callback at `no_access_va` ONLY (not `writable_va`!).
    assert_eq!(env.read_u64_callbacks, vec![no_access_va]);
    assert_eq!(after.x[4], 0xDEAD_BEEF_CAFE_BABE);
}

/// `#84 [B1]`: Real-JIT shared-physical fastmem exclusive reservation write-watch vs callback-only
/// reference across all 7 architectural cases + `ReadWrite` restoration on primary & alias VAs.
#[expect(
    clippy::too_many_lines,
    reason = "Tests all 7 exclusive fastmem vs callback-only cases and all 5 ReadWrite restoration paths end-to-end on the real Dynarmic JIT."
)]
#[test]
fn real_jit_w5d_exclusive_fastmem_write_watch_all_7_cases_and_rw_restoration() {
    use std::ops::ControlFlow;
    use std::sync::Arc;
    use viberden_host_mem::{
        DeviceMemory, FlatGuestMap, GuestPagePerms, HostCpuMemoryAdapter, HostMemory,
        HostMemoryConfig, NoopProducerLander, OsVmError, VaBackingUpdate,
        probe_allocation_granularity, probe_host_page_size,
    };
    use viberden_types::addr::GuestPAddr;
    use viberden_types::{GUEST_PAGE_SIZE, MappingEpoch, WriterId};

    const INSN_LDAXR_W2_X1: u32 = 0x885F_FC22;
    const INSN_STLXR_W0_W3_X1: u32 = 0x8800_FC23;
    const INSN_STR_WZR_X1: u32 = 0xB900_003F;
    const INSN_STR_W4_X1: u32 = 0xB900_0024;
    const INSN_STR_W4_X1_4: u32 = 0xB900_0424;
    const INSN_STR_WZR_X5: u32 = 0xB900_00BF;
    const INSN_STR_W4_X1_64: u32 = 0xB900_4024;
    const INSN_STR_W4_X6: u32 = 0xB900_00C4;
    const INSN_CLREX: u32 = 0xD503_3F5F;
    const INSN_BRK_42: u32 = 0xD420_0840;

    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(gran.saturating_mul(4));
    let pages_per_gran = gran / GUEST_PAGE_SIZE;

    let pa_code = GuestPAddr::new(0);
    let pa_data = GuestPAddr::new(gran);
    let pa_other = GuestPAddr::new(gran.saturating_mul(2));

    let va_code = GuestVAddr::new(gran);
    let va_primary = GuestVAddr::new(gran.saturating_mul(2));
    let va_alias = GuestVAddr::new(gran.saturating_mul(3));
    let va_other = GuestVAddr::new(gran.saturating_mul(4));

    let host_cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: viberden_memory_model::PageRewatchConfig::Always,
        read_trap_mode: viberden_memory_model::ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 256,
        max_land_revalidation_retries: 4,
    };

    // Fastmem host + arena.
    let (dev_mem_fm, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 36).unwrap();
    let host_fm = HostMemory::with_fastmem(
        host_cfg,
        dev_mem_fm,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    // Callback-only reference host (no fastmem).
    let host_cb = HostMemory::new(host_cfg, FlatGuestMap::new(), NoopProducerLander).unwrap();

    let cpu_writer = WriterId::CpuCore(0);
    let hle_writer = WriterId::HleService(0);
    for host in [&host_fm, &host_cb] {
        host.register_writer(cpu_writer).unwrap();
        host.register_writer(hle_writer).unwrap();
        let mappings = [
            (va_code, pa_code, GuestPagePerms::READ_EXECUTE),
            (va_primary, pa_data, GuestPagePerms::READ_WRITE),
            (va_alias, pa_data, GuestPagePerms::READ_WRITE),
            (va_other, pa_other, GuestPagePerms::READ_WRITE),
        ];
        for (idx, (va, pa, perms)) in mappings.into_iter().enumerate() {
            host.apply_va_backing_change(
                &[(pa, ByteLen::new(gran))],
                &[VaBackingUpdate {
                    va_start: va,
                    len: ByteLen::new(gran),
                    mapping: Some((pa, perms)),
                }],
                MappingEpoch::new(u64::try_from(idx + 1).unwrap()),
                |tr| tr.prepare_map_pages(va, pa, pages_per_gran, perms),
                |_, prep| {
                    let _ = prep.commit();
                },
            )
            .unwrap();
        }
    }

    let img = load_real_base_image();
    let mon_fm = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg_fm = base_config(&mon_fm, 0);
    let owner = crate::fastmem_arena_owner(Arc::clone(&arena)).unwrap();
    let mut core_fm = DynarmicA64::<HostCpuMemoryAdapter<'_, FlatGuestMap, NoopProducerLander>>::new_with_fastmem(
        img.clone(),
        &mon_fm,
        &cfg_fm,
        CoreExecutionMode::Exact,
        owner,
    )
    .unwrap();

    let mon_cb = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let cfg_cb = base_config(&mon_cb, 0);
    let mut core_cb =
        DynarmicA64::<HostCpuMemoryAdapter<'_, FlatGuestMap, NoopProducerLander>>::new(
            img,
            &mon_cb,
            &cfg_cb,
            CoreExecutionMode::Exact,
        )
        .unwrap();

    let mut env_fm = HostCpuMemoryAdapter::new(&host_fm, 0, 1000, CNTFRQ_DEFAULT).unwrap();
    let mut env_cb = HostCpuMemoryAdapter::new(&host_cb, 0, 1000, CNTFRQ_DEFAULT).unwrap();

    let assert_rw_restored = |label: &str| {
        assert_eq!(
            arena.write_committed(va_primary.get() + 256, &0_u32.to_le_bytes()),
            Ok(()),
            "primary VA must be ReadWrite after {label}"
        );
        assert_eq!(
            arena.write_committed(va_alias.get() + 256, &0_u32.to_le_bytes()),
            Ok(()),
            "alias VA must be ReadWrite after {label}"
        );
    };

    let cases: [(&str, &[u32], u64, u32); 7] = [
        (
            "1: control LDAXR -> STLXR",
            &[INSN_LDAXR_W2_X1, INSN_STLXR_W0_W3_X1, INSN_BRK_42],
            0,
            42,
        ),
        (
            "2: same-value STR WZR, [X1]",
            &[
                INSN_LDAXR_W2_X1,
                INSN_STR_WZR_X1,
                INSN_STLXR_W0_W3_X1,
                INSN_BRK_42,
            ],
            1,
            0,
        ),
        (
            "3: ABA STR W4, [X1]; STR WZR, [X1]",
            &[
                INSN_LDAXR_W2_X1,
                INSN_STR_W4_X1,
                INSN_STR_WZR_X1,
                INSN_STLXR_W0_W3_X1,
                INSN_BRK_42,
            ],
            1,
            0,
        ),
        (
            "4: same-64B-granule STR W4, [X1, #4]",
            &[
                INSN_LDAXR_W2_X1,
                INSN_STR_W4_X1_4,
                INSN_STLXR_W0_W3_X1,
                INSN_BRK_42,
            ],
            1,
            0,
        ),
        (
            "5: physical-alias STR WZR, [alias_va]",
            &[
                INSN_LDAXR_W2_X1,
                INSN_STR_WZR_X5,
                INSN_STLXR_W0_W3_X1,
                INSN_BRK_42,
            ],
            1,
            0,
        ),
        (
            "6: out-of-granule control STR W4, [X1, #64]",
            &[
                INSN_LDAXR_W2_X1,
                INSN_STR_W4_X1_64,
                INSN_STLXR_W0_W3_X1,
                INSN_BRK_42,
            ],
            0,
            42,
        ),
        (
            "7: out-of-page control STR W4, [other_page_va]",
            &[
                INSN_LDAXR_W2_X1,
                INSN_STR_W4_X6,
                INSN_STLXR_W0_W3_X1,
                INSN_BRK_42,
            ],
            0,
            42,
        ),
    ];

    for (name, insns, expected_w0, expected_mem) in cases {
        let mut code_bytes = Vec::with_capacity(insns.len() * 4);
        for &word in insns {
            code_bytes.extend_from_slice(&word.to_le_bytes());
        }
        let zero_block = [0_u8; 128];

        let mut ctx = CpuContext {
            pc: va_code,
            ..CpuContext::default()
        };
        ctx.x[0] = 0xFFFF;
        ctx.x[1] = va_primary.get();
        ctx.x[3] = 42;
        ctx.x[4] = 0x77;
        ctx.x[5] = va_alias.get();
        ctx.x[6] = va_other.get();

        // Prepare both hosts cleanly.
        for host in [&host_fm, &host_cb] {
            let _ = host.drain_write_log(|_| ControlFlow::Continue(()));
            host.write_physical_bytes(pa_code, &code_bytes, hle_writer)
                .unwrap();
            host.write_physical_bytes(pa_data, &zero_block, hle_writer)
                .unwrap();
            host.write_physical_bytes(pa_other, &zero_block, hle_writer)
                .unwrap();
        }
        core_fm.clear_cache().unwrap();
        core_fm.clear_exclusive_state(&mut env_fm).unwrap();
        env_fm.set_ticks_remaining(1000);
        core_fm.set_context(&ctx).unwrap();

        core_cb.clear_cache().unwrap();
        core_cb.clear_exclusive_state(&mut env_cb).unwrap();
        env_cb.set_ticks_remaining(1000);
        core_cb.set_context(&ctx).unwrap();

        let halt_fm = core_fm.run(&mut env_fm);
        let halt_cb = core_cb.run(&mut env_cb);
        assert!(
            matches!(halt_fm, HaltReason::Breakpoint { imm: 0x42, .. }),
            "fastmem halt mismatch on {name}: {halt_fm:?}"
        );
        assert_eq!(halt_fm, halt_cb, "halt mismatch on {name}");

        let w0_fm = core_fm.context().unwrap().x[0];
        let w0_cb = core_cb.context().unwrap().x[0];
        let mut mem_fm_bytes = [0_u8; 4];
        let mut mem_cb_bytes = [0_u8; 4];
        host_fm
            .read_physical_bytes(pa_data, &mut mem_fm_bytes)
            .unwrap();
        host_cb
            .read_physical_bytes(pa_data, &mut mem_cb_bytes)
            .unwrap();
        let mem_fm = u32::from_le_bytes(mem_fm_bytes);
        let mem_cb = u32::from_le_bytes(mem_cb_bytes);

        assert_eq!(w0_fm, expected_w0, "fastmem W0 mismatch on {name}");
        assert_eq!(w0_cb, expected_w0, "callback W0 mismatch on {name}");
        assert_eq!(w0_fm, w0_cb, "fastmem vs callback W0 diverged on {name}");
        assert_eq!(mem_fm, expected_mem, "fastmem mem mismatch on {name}");
        assert_eq!(mem_cb, expected_mem, "callback mem mismatch on {name}");
        assert_eq!(mem_fm, mem_cb, "fastmem vs callback mem diverged on {name}");

        // Normal ReadWrite protection MUST be restored on both primary VA and alias VA
        // after both STLXR commit (cases 1, 6, 7) and STLXR fail (cases 2, 3, 4, 5)!
        assert_rw_restored(name);
    }

    // Restoration check A: CLREX restores ReadWrite on primary & alias VAs.
    {
        let _ = host_fm.drain_write_log(|_| ControlFlow::Continue(()));
        let insns = [INSN_LDAXR_W2_X1, INSN_CLREX, INSN_BRK_42];
        let code_bytes: Vec<u8> = insns.iter().flat_map(|w| w.to_le_bytes()).collect();
        host_fm
            .write_physical_bytes(pa_code, &code_bytes, hle_writer)
            .unwrap();
        core_fm.clear_cache().unwrap();
        core_fm.clear_exclusive_state(&mut env_fm).unwrap();
        env_fm.set_ticks_remaining(1000);
        let mut ctx = CpuContext {
            pc: va_code,
            ..CpuContext::default()
        };
        ctx.x[1] = va_primary.get();
        core_fm.set_context(&ctx).unwrap();
        assert!(matches!(
            core_fm.run(&mut env_fm),
            HaltReason::Breakpoint { imm: 0x42, .. }
        ));
        assert_rw_restored("CLREX");
    }

    // Restoration check B: active reservation arms ReadOnly on both primary & alias VAs,
    // and context-switch `clear_exclusive_state` + `clear_exclusive` restores ReadWrite.
    {
        let _ = host_fm.drain_write_log(|_| ControlFlow::Continue(()));
        let insns = [INSN_LDAXR_W2_X1, INSN_BRK_42];
        let code_bytes: Vec<u8> = insns.iter().flat_map(|w| w.to_le_bytes()).collect();
        host_fm
            .write_physical_bytes(pa_code, &code_bytes, hle_writer)
            .unwrap();
        core_fm.clear_cache().unwrap();
        core_fm.clear_exclusive_state(&mut env_fm).unwrap();
        env_fm.set_ticks_remaining(1000);
        let mut ctx = CpuContext {
            pc: va_code,
            ..CpuContext::default()
        };
        ctx.x[1] = va_primary.get();
        core_fm.set_context(&ctx).unwrap();
        assert!(matches!(
            core_fm.run(&mut env_fm),
            HaltReason::Breakpoint { imm: 0x42, .. }
        ));
        // While reservation is active, both primary & alias VAs MUST reject writes as ReadOnly.
        assert!(matches!(
            arena.write_committed(va_primary.get() + 256, &0_u32.to_le_bytes()),
            Err(OsVmError::ProtectionViolation { .. })
        ));
        assert!(matches!(
            arena.write_committed(va_alias.get() + 256, &0_u32.to_le_bytes()),
            Err(OsVmError::ProtectionViolation { .. })
        ));
        core_fm.clear_exclusive_state(&mut env_fm).unwrap();
        assert_rw_restored("clear_exclusive_state (context switch)");
    }

    // Restoration check C: invalidating STR (without STLXR) restores ReadWrite on both VAs.
    {
        let _ = host_fm.drain_write_log(|_| ControlFlow::Continue(()));
        let insns = [INSN_LDAXR_W2_X1, INSN_STR_W4_X1, INSN_BRK_42];
        let code_bytes: Vec<u8> = insns.iter().flat_map(|w| w.to_le_bytes()).collect();
        host_fm
            .write_physical_bytes(pa_code, &code_bytes, hle_writer)
            .unwrap();
        core_fm.clear_cache().unwrap();
        core_fm.clear_exclusive_state(&mut env_fm).unwrap();
        env_fm.set_ticks_remaining(1000);
        let mut ctx = CpuContext {
            pc: va_code,
            ..CpuContext::default()
        };
        ctx.x[1] = va_primary.get();
        ctx.x[4] = 0x55;
        core_fm.set_context(&ctx).unwrap();
        assert!(matches!(
            core_fm.run(&mut env_fm),
            HaltReason::Breakpoint { imm: 0x42, .. }
        ));
        assert_rw_restored("invalidating STR");
    }

    drop(env_fm);
    drop(env_cb);
    drop(core_fm);
    drop(core_cb);
    for host in [&host_fm, &host_cb] {
        let _ = host.drain_write_log(|_| ControlFlow::Continue(()));
        host.unregister_writer(cpu_writer).unwrap();
        host.unregister_writer(hle_writer).unwrap();
        host.begin_shutdown();
        host.drain_and_close();
    }
}

/// Takes the watch off `disarm_va` when the core writes there, and notes what does not go through fastmem.
#[cfg(windows)]
struct ByCauseTestEnv {
    code_base: u64,
    code_words: Vec<u32>,
    ticks_remaining: u64,
    arena: std::sync::Arc<viberden_host_mem::FastmemArena>,
    disarm_va: u64,
    disarm_len: u64,
    read_u64_callbacks: Vec<u64>,
    write_u64_callbacks: Vec<(u64, u64)>,
}

#[cfg(windows)]
impl CpuEnv for ByCauseTestEnv {
    fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        let off = addr
            .get()
            .checked_sub(self.code_base)
            .ok_or(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            })?;
        let idx = usize::try_from(off / 4).unwrap_or(usize::MAX);
        self.code_words.get(idx).copied().ok_or(CpuMemoryFault {
            addr,
            size: ByteLen::new(4),
            access: MemoryAccessKind::Execute,
            kind: MemoryFaultKind::Unmapped,
        })
    }

    fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(1),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Unmapped,
        })
    }
    fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(2),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Unmapped,
        })
    }
    fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(4),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Unmapped,
        })
    }
    fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        self.read_u64_callbacks.push(addr.get());
        Ok(0xDEAD_BEEF_CAFE_BABE)
    }
    fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(16),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Unmapped,
        })
    }
    fn write_u8(&mut self, addr: GuestVAddr, _v: u8) -> Result<(), CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(1),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::PermissionDenied,
        })
    }
    fn write_u16(&mut self, addr: GuestVAddr, _v: u16) -> Result<(), CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(2),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::PermissionDenied,
        })
    }
    fn write_u32(&mut self, addr: GuestVAddr, _v: u32) -> Result<(), CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(4),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::PermissionDenied,
        })
    }
    fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault> {
        self.write_u64_callbacks.push((addr.get(), value));
        if addr.get() == self.disarm_va {
            self.arena
                .protect_range(
                    self.disarm_va,
                    self.disarm_len,
                    viberden_host_mem::VmProtect::ReadWrite,
                )
                .unwrap();
            self.arena
                .write_committed(self.disarm_va, &value.to_le_bytes())
                .unwrap();
        }
        Ok(())
    }
    fn write_u128(&mut self, addr: GuestVAddr, _v: u128) -> Result<(), CpuMemoryFault> {
        Err(CpuMemoryFault {
            addr,
            size: ByteLen::new(16),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::PermissionDenied,
        })
    }
    fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        self.read_u8(addr)
    }
    fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        self.read_u16(addr)
    }
    fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        self.read_u32(addr)
    }
    fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        self.read_u64(addr)
    }
    fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        self.read_u128(addr)
    }
    fn write_exclusive_u8(
        &mut self,
        addr: GuestVAddr,
        _value: u8,
        _expected: u8,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_u8(addr, 0)?;
        Ok(false)
    }
    fn write_exclusive_u16(
        &mut self,
        addr: GuestVAddr,
        _value: u16,
        _expected: u16,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_u16(addr, 0)?;
        Ok(false)
    }
    fn write_exclusive_u32(
        &mut self,
        addr: GuestVAddr,
        _value: u32,
        _expected: u32,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_u32(addr, 0)?;
        Ok(false)
    }
    fn write_exclusive_u64(
        &mut self,
        addr: GuestVAddr,
        _value: u64,
        _expected: u64,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_u64(addr, 0)?;
        Ok(false)
    }
    fn write_exclusive_u128(
        &mut self,
        addr: GuestVAddr,
        _value: u128,
        _expected: u128,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_u128(addr, 0)?;
        Ok(false)
    }
    fn clear_exclusive(&mut self) {}
    fn data_cache_op(&mut self, _op: DataCacheOp, _addr: GuestVAddr) -> Result<(), CpuMemoryFault> {
        Ok(())
    }
    fn instruction_cache_op(&mut self, _op: InstructionCacheOp, _addr: GuestVAddr) {}
    fn add_ticks(&mut self, ticks: u64) {
        self.ticks_remaining = self.ticks_remaining.saturating_sub(ticks);
    }
    fn ticks_remaining(&self) -> u64 {
        self.ticks_remaining
    }
    fn cntpct_el0(&self) -> u64 {
        0
    }
    fn cntfrq_el0(&self) -> u32 {
        CNTFRQ_DEFAULT
    }
}

#[cfg(windows)]
#[test]
#[expect(clippy::too_many_lines, reason = "end-to-end JIT fastmem ByCause test")]
fn real_jit_fastmem_fault_by_cause_keeps_ro_sites_and_marks_unmapped_sites() {
    use std::sync::Arc;
    use viberden_host_mem::{
        DeviceMemory, FlatGuestMap, HostMemory, HostMemoryConfig, NoopProducerLander, VmProtect,
        probe_allocation_granularity, probe_host_page_size,
    };
    use viberden_types::addr::GuestPAddr;

    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(gran.saturating_mul(3));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 36).unwrap();

    let readonly_va = gran;
    let no_access_va = gran.saturating_mul(2);

    arena
        .map_physical_range(readonly_va, 0, gran, VmProtect::ReadOnly)
        .unwrap();
    arena.enable_page_table().unwrap();

    let host_cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: viberden_memory_model::PageRewatchConfig::Always,
        read_trap_mode: viberden_memory_model::ReadTrapMode::Owner,
        write_log_max_writers: 2,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        host_cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();

    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let mut cfg = base_config(&mon, 0);
    cfg.fastmem_fault_site_mode = FastmemFaultSiteMode::ByCause as u8;
    let owner = crate::fastmem_arena_owner(Arc::clone(&arena)).unwrap();
    let mut core = DynarmicA64::<ByCauseTestEnv>::new_with_fastmem(
        img,
        &mon,
        &cfg,
        CoreExecutionMode::Exact,
        owner,
    )
    .unwrap();

    let code_base = 0x1000_u64;
    let mut env = ByCauseTestEnv {
        code_base,
        code_words: vec![
            0xF900_0062, // STR X2, [X3]   (RO fastmem fault -> disarm to RW, must NOT mark do_not_fastmem)
            0xF940_00A4, // LDR X4, [X5]   (NOACCESS fastmem fault -> MUST mark do_not_fastmem)
            0xD420_0840, // BRK #0x42
        ],
        ticks_remaining: 100,
        arena: Arc::clone(&arena),
        disarm_va: readonly_va,
        disarm_len: gran,
        read_u64_callbacks: Vec::new(),
        write_u64_callbacks: Vec::new(),
    };

    let val1: u64 = 0x1122_3344_5566_7788;
    let mut ctx = CpuContext {
        pc: GuestVAddr::new(code_base),
        ..CpuContext::default()
    };
    ctx.x[2] = val1;
    ctx.x[3] = readonly_va;
    ctx.x[5] = no_access_va;
    core.set_context(&ctx).unwrap();

    assert_eq!(
        core.run(&mut env),
        HaltReason::Breakpoint {
            imm: 0x42,
            pc: GuestVAddr::new(code_base + 8),
        }
    );
    assert_eq!(env.write_u64_callbacks, vec![(readonly_va, val1)]);
    assert_eq!(env.read_u64_callbacks, vec![no_access_va]);

    // Map `no_access_va` with a sentinel value before the second run, and watch it: the page table
    // leaves out a page that is ReadOnly.
    // Because `LDR X4, [X5]` faulted on an unmapped page, it was marked `do_not_fastmem`
    // and recompiled to the page table, so it must still invoke `read_u64` and return
    // `0xDEAD_BEEF_CAFE_BABE` rather than reading the newly-mapped sentinel.
    // Meanwhile `STR X2, [X3]` faulted on a `PAGE_READONLY` page, so it was NOT marked
    // `do_not_fastmem` and must execute via fastmem directly without invoking `write_u64`.
    arena
        .map_physical_range(no_access_va, gran, gran, VmProtect::ReadWrite)
        .unwrap();
    arena
        .write_committed(no_access_va, &0x1111_2222_3333_4444_u64.to_le_bytes())
        .unwrap();
    arena
        .protect_range(no_access_va, gran, VmProtect::ReadOnly)
        .unwrap();

    env.write_u64_callbacks.clear();
    env.read_u64_callbacks.clear();
    env.ticks_remaining = 100;

    let val2: u64 = 0xCAFE_F00D_1234_5678;
    ctx.x[2] = val2;
    core.set_context(&ctx).unwrap();

    assert_eq!(
        core.run(&mut env),
        HaltReason::Breakpoint {
            imm: 0x42,
            pc: GuestVAddr::new(code_base + 8),
        }
    );
    assert!(
        env.write_u64_callbacks.is_empty(),
        "RO fastmem site should remain fastmem after disarming, got callbacks: {:?}",
        env.write_u64_callbacks
    );
    let mut phys_bytes = [0_u8; 8];
    host.read_physical_bytes(GuestPAddr::new(0), &mut phys_bytes)
        .unwrap();
    assert_eq!(u64::from_le_bytes(phys_bytes), val2);

    assert_eq!(env.read_u64_callbacks, vec![no_access_va]);
    let after = core.context().unwrap();
    assert_eq!(after.x[4], 0xDEAD_BEEF_CAFE_BABE);
}

/// The 32-bit core has no page table in its code, but the tables tell it why a place faulted.
#[cfg(windows)]
#[test]
fn a32_fault_by_cause_keeps_ro_sites_and_marks_unmapped_sites() {
    use std::sync::Arc;
    use viberden_host_mem::{
        DeviceMemory, VmProtect, probe_allocation_granularity, probe_host_page_size,
    };
    use viberden_types::cpu::{CpuContextA32, CpuCoreA32};

    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let (readonly_va, no_access_va) = (gran, gran * 2);
    let code_base = 0x1000_u32;
    for image in [load_real_base_image(), load_real_fast_image()] {
        let kind = image.kind();
        let (_dram, arena) =
            DeviceMemory::new_shared_with_fastmem(ByteLen::new(gran * 2), hp, 32).unwrap();
        arena
            .map_physical_range(readonly_va, 0, gran, VmProtect::ReadOnly)
            .unwrap();
        arena.enable_page_table().unwrap();

        let monitor = ExclusiveMonitor::new(image.clone(), 1).unwrap();
        let config = ViberdenCpuConfig {
            address_space_bits: 32,
            fastmem_fault_site_mode: FastmemFaultSiteMode::ByCause as u8,
            ..base_config(&monitor, 0)
        };
        let mut core = crate::DynarmicA32::<ByCauseTestEnv>::new_with_fastmem(
            image,
            &monitor,
            &config,
            CoreExecutionMode::Fast,
            crate::fastmem_arena_owner(Arc::clone(&arena)).unwrap(),
        )
        .unwrap();
        let mut env = ByCauseTestEnv {
            code_base: u64::from(code_base),
            code_words: vec![
                0xE1C4_20F0, // STRD r2, r3, [r4]   (ReadOnly: stays in fastmem)
                0xE1C5_60D0, // LDRD r6, r7, [r5]   (not mapped: leaves it)
                0xEF00_0001, // SVC #1
            ],
            ticks_remaining: 0,
            arena: Arc::clone(&arena),
            disarm_va: readonly_va,
            disarm_len: gran,
            read_u64_callbacks: Vec::new(),
            write_u64_callbacks: Vec::new(),
        };
        let mut run = |env: &mut ByCauseTestEnv, low: u32| {
            let mut ctx = CpuContextA32::default();
            ctx.set_pc(code_base);
            (ctx.r[2], ctx.r[3]) = (low, 0x1122_3344);
            ctx.r[4] = u32::try_from(readonly_va).unwrap();
            ctx.r[5] = u32::try_from(no_access_va).unwrap();
            core.set_context(&ctx).unwrap();
            env.ticks_remaining = 100;
            env.read_u64_callbacks.clear();
            env.write_u64_callbacks.clear();
            assert_eq!(core.run(env), HaltReason::Svc { imm: 1 }, "{kind}");
            let after = core.context().unwrap();
            assert_eq!(
                (after.r[6], after.r[7]),
                (0xCAFE_BABE, 0xDEAD_BEEF),
                "{kind}"
            );
        };

        run(&mut env, 0x5566_7788);
        assert_eq!(
            env.write_u64_callbacks,
            [(readonly_va, 0x1122_3344_5566_7788)],
            "{kind}"
        );
        assert_eq!(env.read_u64_callbacks, [no_access_va], "{kind}");

        arena
            .map_physical_range(no_access_va, gran, gran, VmProtect::ReadWrite)
            .unwrap();
        run(&mut env, 0x99AA_BBCC);
        assert_eq!(
            env.write_u64_callbacks,
            [],
            "{kind}: the write left fastmem"
        );
        assert_eq!(env.read_u64_callbacks, [no_access_va], "{kind}");
        let mut written = [0_u8; 8];
        arena.read_committed(readonly_va, &mut written).unwrap();
        assert_eq!(u64::from_le_bytes(written), 0x1122_3344_99AA_BBCC, "{kind}");
    }
}

#[cfg(windows)]
#[test]
#[expect(clippy::too_many_lines, reason = "end-to-end JIT fastmem RW-race test")]
fn real_jit_fastmem_fault_by_cause_keeps_rw_raced_sites() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use std::thread;
    use viberden_host_mem::{
        DeviceMemory, FlatGuestMap, HostMemory, HostMemoryConfig, NoopProducerLander, VmProtect,
        probe_allocation_granularity, probe_host_page_size,
    };
    use viberden_types::addr::GuestPAddr;

    struct ByCauseRwRaceEnv {
        code_base: u64,
        code_words: Vec<u32>,
        ticks_remaining: u64,
        write_u64_callbacks: Vec<(u64, u64)>,
    }

    impl CpuEnv for ByCauseRwRaceEnv {
        fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            let off = addr
                .get()
                .checked_sub(self.code_base)
                .ok_or(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(4),
                    access: MemoryAccessKind::Execute,
                    kind: MemoryFaultKind::Unmapped,
                })?;
            let idx = usize::try_from(off / 4).unwrap_or(usize::MAX);
            self.code_words.get(idx).copied().ok_or(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            })
        }

        fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(2),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(8),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(16),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_u8(&mut self, addr: GuestVAddr, _v: u8) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            })
        }
        fn write_u16(&mut self, addr: GuestVAddr, _v: u16) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(2),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            })
        }
        fn write_u32(&mut self, addr: GuestVAddr, _v: u32) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            })
        }
        fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault> {
            self.write_u64_callbacks.push((addr.get(), value));
            Ok(())
        }
        fn write_u128(&mut self, addr: GuestVAddr, _v: u128) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(16),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            })
        }
        fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            self.read_u8(addr)
        }
        fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            self.read_u16(addr)
        }
        fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.read_u32(addr)
        }
        fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            self.read_u64(addr)
        }
        fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            self.read_u128(addr)
        }
        fn write_exclusive_u8(
            &mut self,
            addr: GuestVAddr,
            _value: u8,
            _expected: u8,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u8(addr, 0)?;
            Ok(false)
        }
        fn write_exclusive_u16(
            &mut self,
            addr: GuestVAddr,
            _value: u16,
            _expected: u16,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u16(addr, 0)?;
            Ok(false)
        }
        fn write_exclusive_u32(
            &mut self,
            addr: GuestVAddr,
            _value: u32,
            _expected: u32,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u32(addr, 0)?;
            Ok(false)
        }
        fn write_exclusive_u64(
            &mut self,
            addr: GuestVAddr,
            _value: u64,
            _expected: u64,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u64(addr, 0)?;
            Ok(false)
        }
        fn write_exclusive_u128(
            &mut self,
            addr: GuestVAddr,
            _value: u128,
            _expected: u128,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u128(addr, 0)?;
            Ok(false)
        }
        fn clear_exclusive(&mut self) {}
        fn data_cache_op(
            &mut self,
            _op: DataCacheOp,
            _addr: GuestVAddr,
        ) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn instruction_cache_op(&mut self, _op: InstructionCacheOp, _addr: GuestVAddr) {}
        fn add_ticks(&mut self, ticks: u64) {
            self.ticks_remaining = self.ticks_remaining.saturating_sub(ticks);
        }
        fn ticks_remaining(&self) -> u64 {
            self.ticks_remaining
        }
        fn cntpct_el0(&self) -> u64 {
            0
        }
        fn cntfrq_el0(&self) -> u32 {
            CNTFRQ_DEFAULT
        }
    }

    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(gran.saturating_mul(2));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 36).unwrap();

    let raced_va = gran;
    arena
        .map_physical_range(raced_va, 0, gran, VmProtect::ReadOnly)
        .unwrap();
    arena.enable_page_table().unwrap();

    let host_cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: viberden_memory_model::PageRewatchConfig::Always,
        read_trap_mode: viberden_memory_model::ReadTrapMode::Owner,
        write_log_max_writers: 2,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        host_cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();

    let img = load_real_base_image();
    let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
    let mut cfg = base_config(&mon, 0);
    cfg.fastmem_fault_site_mode = FastmemFaultSiteMode::ByCause as u8;
    let owner = crate::fastmem_arena_owner(Arc::clone(&arena)).unwrap();
    let mut core = DynarmicA64::<ByCauseRwRaceEnv>::new_with_fastmem(
        img,
        &mon,
        &cfg,
        CoreExecutionMode::Exact,
        owner,
    )
    .unwrap();

    let code_base = 0x1000_u64;
    let mut env = ByCauseRwRaceEnv {
        code_base,
        code_words: vec![
            0xF900_0062, // STR X2, [X3]
            0xD420_0840, // BRK #0x42
        ],
        ticks_remaining: 100,
        write_u64_callbacks: Vec::new(),
    };

    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let arena_bg = Arc::clone(&arena);
    let racer = thread::spawn(move || {
        let mut rw = true;
        while !stop_bg.load(Ordering::Relaxed) {
            let prot = if rw {
                VmProtect::ReadWrite
            } else {
                VmProtect::ReadOnly
            };
            let _ = arena_bg.protect_range(raced_va, gran, prot);
            rw = !rw;
        }
    });

    let mut ctx = CpuContext {
        pc: GuestVAddr::new(code_base),
        ..CpuContext::default()
    };
    ctx.x[2] = 0x1122_3344_5566_7788;
    ctx.x[3] = raced_va;
    for _ in 0..128 {
        env.ticks_remaining = 100;
        core.set_context(&ctx).unwrap();
        assert_eq!(
            core.run(&mut env),
            HaltReason::Breakpoint {
                imm: 0x42,
                pc: GuestVAddr::new(code_base + 4),
            }
        );
    }

    stop.store(true, Ordering::Release);
    racer.join().unwrap();

    arena
        .protect_range(raced_va, gran, VmProtect::ReadWrite)
        .unwrap();
    env.write_u64_callbacks.clear();
    env.ticks_remaining = 100;
    let val2: u64 = 0xCAFE_F00D_1234_5678;
    ctx.x[2] = val2;
    core.set_context(&ctx).unwrap();
    assert_eq!(
        core.run(&mut env),
        HaltReason::Breakpoint {
            imm: 0x42,
            pc: GuestVAddr::new(code_base + 4),
        }
    );
    assert!(
        env.write_u64_callbacks.is_empty(),
        "PAGE_READWRITE raced fastmem site should remain fastmem under ByCause, got callbacks: {:?}",
        env.write_u64_callbacks
    );
    let mut phys_bytes = [0_u8; 8];
    host.read_physical_bytes(GuestPAddr::new(0), &mut phys_bytes)
        .unwrap();
    assert_eq!(u64::from_le_bytes(phys_bytes), val2);
}

/// The bytes that the copy loops start from.
fn copy_pattern() -> Vec<u8> {
    (0..4096_u32)
        .map(|i| {
            let [low, high, ..] = i.wrapping_mul(167).to_le_bytes();
            low >> 3 | high << 5
        })
        .collect()
}

/// `ldrb w9, [x1], #step; subs x2, x2, #1; strb w9, [x8], #step; b.ne; svc #0` on the fast image.
struct ByteCopy {
    core: DynarmicA64<TestJitEnv>,
    env: TestJitEnv,
}

impl ByteCopy {
    const TEXT: u64 = 0x1000;
    const DATA: u64 = 0x4000;

    fn new(step: i64, jit_off_mask: u64) -> Self {
        let img = load_real_fast_image();
        let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
        let mut cfg = base_config(&mon, 0);
        cfg.cpu_jit_off_mask = jit_off_mask;
        let core =
            DynarmicA64::<TestJitEnv>::new(img, &mon, &cfg, CoreExecutionMode::Exact).unwrap();
        let mut env = TestJitEnv::new(0);
        env.map_page(Self::TEXT, PagePerms::RWX);
        env.map_page(Self::DATA, PagePerms::RW);
        let imm9 = (u32::from_le_bytes(i32::try_from(step).unwrap().to_le_bytes()) & 0x1FF) << 12;
        env.write_insns(
            Self::TEXT,
            &[
                0x3840_0400 | imm9 | (1 << 5) | 9,
                0xF100_0400 | (2 << 5) | 2,
                0x3800_0400 | imm9 | (8 << 5) | 9,
                0x54FF_FFA1,
                0xD400_0001,
            ],
        );
        Self { core, env }
    }

    /// The memory page and the context after a copy, and how many 16-byte stores it made.
    fn run(&mut self, source: u64, destination: u64, count: u64) -> (Vec<u8>, CpuContext, u64) {
        self.env.write_raw_bytes(Self::DATA, &copy_pattern());
        self.env.ticks_remaining = 1_000_000;
        self.env.write_u128_calls = 0;
        let mut ctx = CpuContext {
            pc: GuestVAddr::new(Self::TEXT),
            ..CpuContext::default()
        };
        ctx.x[1] = Self::DATA.wrapping_add(source);
        ctx.x[2] = count;
        ctx.x[8] = Self::DATA.wrapping_add(destination);
        self.core.set_context(&ctx).unwrap();
        assert_eq!(self.core.run(&mut self.env), HaltReason::Svc { imm: 0 });
        let page = self.env.pages[&Self::DATA].data.to_vec();
        (
            page,
            self.core.context().unwrap(),
            self.env.write_u128_calls,
        )
    }
}

#[test]
fn real_jit_wide_byte_copy_matches_the_loop_as_written() {
    const BYTE_COPY_OFF: u64 = 1 << 24;
    let pattern = copy_pattern();
    for step in [1_i64, -1] {
        // Side by side: the switch belongs to one core.
        let mut wide_copy = ByteCopy::new(step, 0);
        let mut plain_copy = ByteCopy::new(step, BYTE_COPY_OFF);
        // A store that a later load reads back must be seen by it, so the distance matters both ways.
        for distance in [-300_i64, -17, -16, -15, -2, -1, 0, 1, 2, 15, 16, 17, 300] {
            for count in [1_u64, 2, 15, 16, 17, 18, 31, 32, 33, 34, 100, 257] {
                let source = 1000_u64;
                let destination = source.checked_add_signed(distance).unwrap();
                let mut expected = pattern.clone();
                for i in 0..i64::try_from(count).unwrap() {
                    let at = |base: u64| {
                        usize::try_from(base.checked_add_signed(i * step).unwrap()).unwrap()
                    };
                    expected[at(destination)] = expected[at(source)];
                }
                let case = format!("step {step}, distance {distance}, count {count}");
                let (page, ctx, wide) = wide_copy.run(source, destination, count);
                assert!(page == expected, "{case}: wrong bytes");
                let ahead = distance * step;
                let safe = !(0..16).contains(&ahead);
                let wide_expected = if safe { (count - 1) / 16 } else { 0 };
                assert_eq!(wide, wide_expected, "{case}: 16-byte stores");
                let (page, as_written, wide) = plain_copy.run(source, destination, count);
                assert!(
                    page == expected,
                    "{case}: wrong bytes with the optimization off"
                );
                assert_eq!(ctx, as_written, "{case}: registers or flags differ");
                assert_eq!(wide, 0, "{case}: the switch did not turn it off");
            }
        }
    }
}

#[cfg(windows)]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one sequence of steps over the same state, in the order that they happen"
)]
fn by_cause_recompiles_committed_noaccess_to_page_table_keeping_rw_inline() {
    use std::sync::Arc;
    use viberden_host_mem::{
        DeviceMemory, FlatGuestMap, HostMemory, HostMemoryConfig, NoopProducerLander, VmProtect,
        probe_allocation_granularity, probe_host_page_size,
    };
    use viberden_types::addr::GuestPAddr;

    struct PtEnv {
        code_base: u64,
        code_words: Vec<u32>,
        ticks_remaining: u64,
        write_u64_callbacks: Vec<(u64, u64)>,
    }

    impl CpuEnv for PtEnv {
        fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            let off = addr
                .get()
                .checked_sub(self.code_base)
                .ok_or(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(4),
                    access: MemoryAccessKind::Execute,
                    kind: MemoryFaultKind::Unmapped,
                })?;
            let idx = usize::try_from(off / 4).unwrap_or(usize::MAX);
            self.code_words.get(idx).copied().ok_or(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(2),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(8),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(16),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_u8(&mut self, addr: GuestVAddr, _: u8) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            })
        }
        fn write_u16(&mut self, addr: GuestVAddr, _: u16) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(2),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            })
        }
        fn write_u32(&mut self, addr: GuestVAddr, _: u32) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            })
        }
        fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault> {
            self.write_u64_callbacks.push((addr.get(), value));
            Ok(())
        }
        fn write_u128(&mut self, addr: GuestVAddr, _: u128) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(16),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            })
        }
        fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            self.read_u8(addr)
        }
        fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            self.read_u16(addr)
        }
        fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.read_u32(addr)
        }
        fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            self.read_u64(addr)
        }
        fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            self.read_u128(addr)
        }
        fn write_exclusive_u8(
            &mut self,
            addr: GuestVAddr,
            _: u8,
            _: u8,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u8(addr, 0)?;
            Ok(false)
        }
        fn write_exclusive_u16(
            &mut self,
            addr: GuestVAddr,
            _: u16,
            _: u16,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u16(addr, 0)?;
            Ok(false)
        }
        fn write_exclusive_u32(
            &mut self,
            addr: GuestVAddr,
            _: u32,
            _: u32,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u32(addr, 0)?;
            Ok(false)
        }
        fn write_exclusive_u64(
            &mut self,
            addr: GuestVAddr,
            _: u64,
            _: u64,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u64(addr, 0)?;
            Ok(false)
        }
        fn write_exclusive_u128(
            &mut self,
            addr: GuestVAddr,
            _: u128,
            _: u128,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u128(addr, 0)?;
            Ok(false)
        }
        fn clear_exclusive(&mut self) {}
        fn data_cache_op(&mut self, _: DataCacheOp, _: GuestVAddr) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn instruction_cache_op(&mut self, _: InstructionCacheOp, _: GuestVAddr) {}
        fn add_ticks(&mut self, ticks: u64) {
            self.ticks_remaining = self.ticks_remaining.saturating_sub(ticks);
        }
        fn ticks_remaining(&self) -> u64 {
            self.ticks_remaining
        }
        fn cntpct_el0(&self) -> u64 {
            0
        }
        fn cntfrq_el0(&self) -> u32 {
            CNTFRQ_DEFAULT
        }
    }

    for img in [load_real_base_image(), load_real_fast_image()] {
        let hp = probe_host_page_size().unwrap();
        let gran = probe_allocation_granularity().unwrap();
        let dram_bytes = ByteLen::new(gran.saturating_mul(2));
        let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
        let rw_va = gran;
        let prod_va = gran.saturating_mul(2);
        arena
            .map_physical_range(rw_va, 0, gran, VmProtect::ReadWrite)
            .unwrap();
        arena
            .map_physical_range(prod_va, gran, gran, VmProtect::NoAccess)
            .unwrap();
        arena.enable_page_table().unwrap();

        let host_cfg = HostMemoryConfig {
            dram_bytes,
            host_page_size: hp,
            rewatch: viberden_memory_model::PageRewatchConfig::Always,
            read_trap_mode: viberden_memory_model::ReadTrapMode::Owner,
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 64,
            max_land_revalidation_retries: 4,
        };
        let host = HostMemory::with_fastmem(
            host_cfg,
            dev_mem,
            FlatGuestMap::new(),
            NoopProducerLander,
            Arc::clone(&arena),
        )
        .unwrap();

        let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
        let mut cfg = base_config(&mon, 0);
        cfg.address_space_bits = 24;
        cfg.fastmem_fault_site_mode = FastmemFaultSiteMode::ByCause as u8;
        let owner = crate::fastmem_arena_owner(Arc::clone(&arena)).unwrap();
        let mut core = DynarmicA64::<PtEnv>::new_with_fastmem(
            img,
            &mon,
            &cfg,
            CoreExecutionMode::Exact,
            owner,
        )
        .unwrap();

        let code_base = 0x1000_u64;
        let mut env = PtEnv {
            code_base,
            code_words: vec![
                0xF900_0062, // STR X2, [X3]
                0xD420_0840, // BRK #0x42
            ],
            ticks_remaining: 100,
            write_u64_callbacks: Vec::new(),
        };
        let mut ctx = CpuContext {
            pc: GuestVAddr::new(code_base),
            ..CpuContext::default()
        };
        // First hit committed PAGE_NOACCESS (Producer): ByCause MUST recompile to page_table.
        ctx.x[2] = 0x1111_2222_3333_4444;
        ctx.x[3] = prod_va;
        core.set_context(&ctx).unwrap();
        assert_eq!(
            core.run(&mut env),
            HaltReason::Breakpoint {
                imm: 0x42,
                pc: GuestVAddr::new(code_base + 4),
            }
        );
        assert_eq!(
            env.write_u64_callbacks,
            vec![(prod_va, 0x1111_2222_3333_4444)]
        );

        // Now hit normal RW RAM with the recompiled site: page_table MUST perform the store inline
        // with zero callbacks.
        env.write_u64_callbacks.clear();
        env.ticks_remaining = 100;
        let rw_val = 0xCAFE_BABE_DEAD_BEEF_u64;
        ctx.x[2] = rw_val;
        ctx.x[3] = rw_va;
        core.set_context(&ctx).unwrap();
        assert_eq!(
            core.run(&mut env),
            HaltReason::Breakpoint {
                imm: 0x42,
                pc: GuestVAddr::new(code_base + 4),
            }
        );
        assert!(
            env.write_u64_callbacks.is_empty(),
            "recompiled page_table store to RW RAM must stay inline with zero callbacks"
        );
        let mut phys_bytes = [0_u8; 8];
        host.read_physical_bytes(GuestPAddr::new(0), &mut phys_bytes)
            .unwrap();
        assert_eq!(u64::from_le_bytes(phys_bytes), rw_val);

        // Repeat hit to `prod_va`: page_table entry is 0, so it routes cleanly to callback with no
        // OS page fault or crash.
        env.ticks_remaining = 100;
        ctx.x[2] = 0x9999_8888_7777_6666;
        ctx.x[3] = prod_va;
        core.set_context(&ctx).unwrap();
        assert_eq!(
            core.run(&mut env),
            HaltReason::Breakpoint {
                imm: 0x42,
                pc: GuestVAddr::new(code_base + 4),
            }
        );
        assert_eq!(
            env.write_u64_callbacks,
            vec![(prod_va, 0x9999_8888_7777_6666)]
        );
    }
}

#[cfg(windows)]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one sequence of steps over the same state, in the order that they happen"
)]
fn page_table_concurrent_protect_race_recovers_via_patch() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use std::thread;
    use viberden_host_mem::{
        DeviceMemory, FlatGuestMap, HostMemory, HostMemoryConfig, NoopProducerLander, VmProtect,
        probe_allocation_granularity, probe_host_page_size,
    };
    use viberden_types::WriterId;
    use viberden_types::addr::GuestPAddr;

    struct PtRaceEnv {
        code_base: u64,
        code_words: Vec<u32>,
        ticks_remaining: u64,
        host: HostMemory<FlatGuestMap, NoopProducerLander>,
        raced_va: u64,
        prod_va: u64,
        callbacks: u64,
    }

    impl CpuEnv for PtRaceEnv {
        fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            let off = addr
                .get()
                .checked_sub(self.code_base)
                .ok_or(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(4),
                    access: MemoryAccessKind::Execute,
                    kind: MemoryFaultKind::Unmapped,
                })?;
            let idx = usize::try_from(off / 4).unwrap_or(usize::MAX);
            self.code_words.get(idx).copied().ok_or(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(2),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            self.callbacks = self.callbacks.saturating_add(1);
            if addr.get() == self.raced_va {
                let mut buf = [0_u8; 8];
                self.host
                    .read_physical_bytes(GuestPAddr::new(0), &mut buf)
                    .unwrap();
                Ok(u64::from_le_bytes(buf))
            } else if addr.get() == self.prod_va {
                Ok(0xAAAA_BBBB_CCCC_DDDD)
            } else {
                Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(8),
                    access: MemoryAccessKind::Read,
                    kind: MemoryFaultKind::Unmapped,
                })
            }
        }
        fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(16),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn write_u8(&mut self, addr: GuestVAddr, _: u8) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            })
        }
        fn write_u16(&mut self, addr: GuestVAddr, _: u16) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(2),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            })
        }
        fn write_u32(&mut self, addr: GuestVAddr, _: u32) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            })
        }
        fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault> {
            self.callbacks = self.callbacks.saturating_add(1);
            if addr.get() == self.raced_va {
                self.host
                    .write_physical_bytes(
                        GuestPAddr::new(0),
                        &value.to_le_bytes(),
                        WriterId::CpuCore(0),
                    )
                    .unwrap();
                Ok(())
            } else if addr.get() == self.prod_va {
                Ok(())
            } else {
                Err(CpuMemoryFault {
                    addr,
                    size: ByteLen::new(8),
                    access: MemoryAccessKind::Write,
                    kind: MemoryFaultKind::PermissionDenied,
                })
            }
        }
        fn write_u128(&mut self, addr: GuestVAddr, _: u128) -> Result<(), CpuMemoryFault> {
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(16),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            })
        }
        fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            self.read_u8(addr)
        }
        fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            self.read_u16(addr)
        }
        fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.read_u32(addr)
        }
        fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            self.read_u64(addr)
        }
        fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            self.read_u128(addr)
        }
        fn write_exclusive_u8(
            &mut self,
            addr: GuestVAddr,
            _: u8,
            _: u8,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u8(addr, 0)?;
            Ok(false)
        }
        fn write_exclusive_u16(
            &mut self,
            addr: GuestVAddr,
            _: u16,
            _: u16,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u16(addr, 0)?;
            Ok(false)
        }
        fn write_exclusive_u32(
            &mut self,
            addr: GuestVAddr,
            _: u32,
            _: u32,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u32(addr, 0)?;
            Ok(false)
        }
        fn write_exclusive_u64(
            &mut self,
            addr: GuestVAddr,
            _: u64,
            _: u64,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u64(addr, 0)?;
            Ok(false)
        }
        fn write_exclusive_u128(
            &mut self,
            addr: GuestVAddr,
            _: u128,
            _: u128,
        ) -> Result<bool, CpuMemoryFault> {
            self.write_u128(addr, 0)?;
            Ok(false)
        }
        fn clear_exclusive(&mut self) {}
        fn data_cache_op(&mut self, _: DataCacheOp, _: GuestVAddr) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn instruction_cache_op(&mut self, _: InstructionCacheOp, _: GuestVAddr) {}
        fn add_ticks(&mut self, ticks: u64) {
            self.ticks_remaining = self.ticks_remaining.saturating_sub(ticks);
        }
        fn ticks_remaining(&self) -> u64 {
            self.ticks_remaining
        }
        fn cntpct_el0(&self) -> u64 {
            0
        }
        fn cntfrq_el0(&self) -> u32 {
            CNTFRQ_DEFAULT
        }
    }

    for img in [load_real_base_image(), load_real_fast_image()] {
        let hp = probe_host_page_size().unwrap();
        let gran = probe_allocation_granularity().unwrap();
        let dram_bytes = ByteLen::new(gran.saturating_mul(2));
        let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
        let raced_va = gran;
        let prod_va = gran.saturating_mul(2);
        arena
            .map_physical_range(raced_va, 0, gran, VmProtect::ReadWrite)
            .unwrap();
        arena
            .map_physical_range(prod_va, gran, gran, VmProtect::NoAccess)
            .unwrap();
        arena.enable_page_table().unwrap();

        let host_cfg = HostMemoryConfig {
            dram_bytes,
            host_page_size: hp,
            rewatch: viberden_memory_model::PageRewatchConfig::Always,
            read_trap_mode: viberden_memory_model::ReadTrapMode::Owner,
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 64,
            max_land_revalidation_retries: 4,
        };
        let host = HostMemory::with_fastmem(
            host_cfg,
            dev_mem,
            FlatGuestMap::new(),
            NoopProducerLander,
            Arc::clone(&arena),
        )
        .unwrap();
        host.register_writer(WriterId::CpuCore(0)).unwrap();
        host.set_write_log_discard(true);

        let mon = ExclusiveMonitor::new(img.clone(), 1).unwrap();
        let mut cfg = base_config(&mon, 0);
        cfg.address_space_bits = 24;
        cfg.fastmem_fault_site_mode = FastmemFaultSiteMode::ByCause as u8;
        let owner = crate::fastmem_arena_owner(Arc::clone(&arena)).unwrap();
        let mut core = DynarmicA64::<PtRaceEnv>::new_with_fastmem(
            img,
            &mon,
            &cfg,
            CoreExecutionMode::Exact,
            owner,
        )
        .unwrap();

        let code_base = 0x1000_u64;
        let mut env = PtRaceEnv {
            code_base,
            code_words: vec![
                0xF900_0062, // STR X2, [X3]
                0xF940_0064, // LDR X4, [X3]
                0xD420_0840, // BRK #0x42
            ],
            ticks_remaining: 100,
            host,
            raced_va,
            prod_va,
            callbacks: 0,
        };
        let mut ctx = CpuContext {
            pc: GuestVAddr::new(code_base),
            ..CpuContext::default()
        };
        // Recompile both STR and LDR sites onto the page_table branch via PAGE_NOACCESS.
        ctx.x[2] = 1;
        ctx.x[3] = prod_va;
        core.set_context(&ctx).unwrap();
        assert_eq!(
            core.run(&mut env),
            HaltReason::Breakpoint {
                imm: 0x42,
                pc: GuestVAddr::new(code_base + 8),
            }
        );

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let arena_bg = Arc::clone(&arena);
        let racer = thread::spawn(move || {
            let mut rw = true;
            while !stop_bg.load(Ordering::Relaxed) {
                let prot = if rw {
                    VmProtect::ReadWrite
                } else {
                    VmProtect::NoAccess
                };
                let _ = arena_bg.protect_range(raced_va, gran, prot);
                rw = !rw;
            }
        });

        ctx.x[3] = raced_va;
        for i in 0..2048_u64 {
            let val = 0x5566_7788_0000_0000_u64 | i;
            ctx.x[2] = val;
            env.ticks_remaining = 100;
            core.set_context(&ctx).unwrap();
            assert_eq!(
                core.run(&mut env),
                HaltReason::Breakpoint {
                    imm: 0x42,
                    pc: GuestVAddr::new(code_base + 8),
                }
            );
            assert_eq!(core.context().unwrap().x[4], val);
        }

        stop.store(true, Ordering::Release);
        racer.join().unwrap();
    }
}
